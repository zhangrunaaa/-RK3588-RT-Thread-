"""
GPS 导航 + 视频推流 + AI 分析 — Flask 服务器
============================================
部署位置: 云服务器 www.xinxun.online
运行方式: gunicorn -w 4 -b 0.0.0.0:5000 app:app

API 端点:
  POST /api/gps         ← 机器人上报 GPS
  GET  /api/gps/latest  → 网页获取最新位置
  POST /api/target      ← 网页设置目标点
  GET  /api/target      → 机器人获取目标点
  DELETE /api/target    ← 机器人到达后清除
  POST /upload          ← 机器人上传摄像头帧 (JPEG)
  GET  /video_feed      → 网页获取 MJPEG 视频流
  POST /ai/start        ← 网页/本地代理：启动 AI 分析
  POST /ai/stop         ← 网页/本地代理：停止 AI 分析
  GET  /ai/result       → 网页/本地代理：获取 AI 分析结果
  GET  /                → 前端页面 (地图 + 视频)
"""

import time
import math
import logging
import threading
import json
import asyncio
import os
import sys
import sqlite3
from flask import Flask, request, jsonify, render_template, Response, abort, g

# ── 认证 & AI 分析 ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baidu_client import analyze_image
from auth_service import AuthService

auth_svc = AuthService(db_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'auth.db'))

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# ====================================================================
# 统一认证中间件 — 对敏感 API 接口进行 Token 鉴权
# ====================================================================

# 无需认证的 API 路径（支持 HTTP 方法限定，如 "/api/target:POST"）
_PUBLIC_ROUTES = {
    # 认证端点
    '/api/login', '/api/verify', '/api/logout',
    # 机器人上报数据（GPS + 视频帧）
    '/api/gps', '/api/gps/latest',
    '/upload',
    # 机器人读取目标点/路线（到达后自行清除）
    '/api/target', '/api/target:GET', '/api/target:DELETE',
    '/api/route', '/api/route:GET', '/api/route:DELETE',
    # 视频流、AI 分析（只读/控制开放）
    '/video_feed',
    '/ai/start', '/ai/stop', '/ai/result', '/ai/history', '/ai/history:GET',
    # 前端页面
    '/robot', '/',
}

# 需要认证的接口（用于校验规则，便于阅读）
_PROTECTED_PREFIXES = {
    '/api/arm/',
    '/api/reports',
}


def _is_public_route(path, method):
    """判断请求是否属于公开路径"""
    # CORS 预检请求始终放行
    if method == 'OPTIONS':
        return True
    # 静态资源（Nginx 处理，到达 Flask 说明有兜底）
    if path.startswith('/assets/'):
        return True
    # 精确匹配路径
    if path in _PUBLIC_ROUTES:
        return True
    # 路径 + 方法限定
    if f'{path}:{method}' in _PUBLIC_ROUTES:
        return True
    return False


def _extract_token(req):
    """从请求中提取 token（支持三种传递方式）"""
    # 1. Authorization: Bearer <token>（标准方式）
    auth = req.headers.get('Authorization', '')
    if auth.startswith('Bearer '):
        return auth[7:]
    # 2. JSON body 中的 token 字段（前端已有模式：/api/reports）
    if req.method in ('POST', 'PUT', 'PATCH', 'DELETE'):
        try:
            data = req.get_json(silent=True, force=True)
            if data and isinstance(data, dict) and data.get('token'):
                return data['token']
        except Exception:
            pass
    # 3. URL query 参数（GET 请求）
    token = req.args.get('token')
    if token:
        return token
    return None


@app.before_request
def auth_middleware():
    """所有 API 请求的统一鉴权过滤"""
    # 公开路径直接放行
    if _is_public_route(request.path, request.method):
        return None

    # 仅对 /api/ 下的路径进行鉴权
    if not request.path.startswith('/api/'):
        return None

    # 提取并校验 token
    token = _extract_token(request)
    if not token:
        app.logger.warning(f'[AUTH] 拒绝未授权请求: {request.method} {request.path} from {request.remote_addr}')
        return jsonify({"ok": False, "msg": "未授权访问，请先登录"}), 401

    user = auth_svc.verify_token(token)
    if not user:
        app.logger.warning(f'[AUTH] 拒绝无效 Token: {request.method} {request.path} from {request.remote_addr}')
        return jsonify({"ok": False, "msg": "登录凭证已失效，请重新登录"}), 401

    # 将用户信息注入请求上下文
    g.current_user = user
    app.logger.debug(f'[AUTH] 通过: {user.get("username")} → {request.method} {request.path}')
    return None

# ====================================================================
# 坐标转换: WGS84 ↔ GCJ-02 (火星坐标系)
# ====================================================================
_A = 6378245.0  # 地球半长轴
_EE = 0.00669342162296594323  # 偏心率平方


def _transform_lat(x: float, y: float) -> float:
    ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(y * math.pi) + 40.0 * math.sin(y / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (160.0 * math.sin(y / 12.0 * math.pi) + 320.0 * math.sin(y * math.pi / 30.0)) * 2.0 / 3.0
    return ret


def _transform_lng(x: float, y: float) -> float:
    ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(x * math.pi) + 40.0 * math.sin(x / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (150.0 * math.sin(x / 12.0 * math.pi) + 300.0 * math.sin(x * math.pi / 30.0)) * 2.0 / 3.0
    return ret


def wgs84_to_gcj02(lat: float, lng: float):
    """WGS-84 → GCJ-02 (火星坐标系), 用于高德地图显示"""
    dlat = _transform_lat(lng - 105.0, lat - 35.0)
    dlng = _transform_lng(lng - 105.0, lat - 35.0)
    radlat = lat / 180.0 * math.pi
    magic = math.sin(radlat)
    magic = 1 - _EE * magic * magic
    sqrtmagic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((_A * (1 - _EE)) / (magic * sqrtmagic) * math.pi)
    dlng = (dlng * 180.0) / (_A / sqrtmagic * math.cos(radlat) * math.pi)
    return lat + dlat, lng + dlng


_GCJ_OFFSET_CACHE = {}  # 简单缓存，减少重复计算


def gcj02_to_wgs84(lat: float, lng: float):
    """GCJ-02 → WGS-84, 用于将高德地图目标点转回 GPS 坐标给机器人"""
    key = f"{lat:.6f},{lng:.6f}"
    if key in _GCJ_OFFSET_CACHE:
        return _GCJ_OFFSET_CACHE[key]
    # 迭代逼近法
    wgs_lat, wgs_lng = lat, lng
    for _ in range(5):
        gcj_lat, gcj_lng = wgs84_to_gcj02(wgs_lat, wgs_lng)
        wgs_lat += lat - gcj_lat
        wgs_lng += lng - gcj_lng
    _GCJ_OFFSET_CACHE[key] = (wgs_lat, wgs_lng)
    return wgs_lat, wgs_lng


# ====================================================================
# GPS 数据
# ====================================================================
latest_gps = {
    "lat": None, "lng": None,          # GCJ-02 (高德地图用)
    "lat_raw": None, "lng_raw": None,  # WGS-84 (原始 GPS)
    "heading": None, "speed": None,
    "timestamp": None,
}
current_target = None
current_route = None  # [[lng, lat], ...] WGS-84 路径点列表

# ====================================================================
# 视频数据：最新一帧 JPEG 字节
# ====================================================================
_latest_frame: bytes = None
_frame_lock = False  # 简单防并发

# ====================================================================
# AI 分析 + 持久化存储
# ====================================================================
_analysis_enabled = False   # Start/Stop 开关
_latest_analysis = None     # {"text": str, "ok": bool, "timestamp": float}
_analysis_lock = threading.Lock()
_analysis_thread_started = False

# ── AI 分析结果持久化 ──
_AI_DB = None  # lazy init
_AI_DB_LOCK = threading.Lock()


def _get_ai_db():
    global _AI_DB
    if _AI_DB is not None:
        return _AI_DB
    with _AI_DB_LOCK:
        if _AI_DB is not None:
            return _AI_DB
        db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ai_analysis.db')
        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.execute('''
            CREATE TABLE IF NOT EXISTS analysis_history (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   REAL    NOT NULL,
                time_str    TEXT    NOT NULL,
                text        TEXT    NOT NULL,
                ok          INTEGER NOT NULL DEFAULT 1,
                is_safe     INTEGER NOT NULL DEFAULT 1,
                location_desc TEXT DEFAULT '',
                frame_width  INTEGER DEFAULT 0,
                frame_height INTEGER DEFAULT 0,
                raw_result  TEXT    DEFAULT ''
            )
        ''')
        conn.commit()
        _AI_DB = conn
        return _AI_DB


def _save_analysis_to_db(text, ok, is_safe, location_desc="", raw_result=""):
    """将 AI 分析结果保存到 SQLite"""
    try:
        db = _get_ai_db()
        now = time.time()
        time_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now))
        db.execute(
            'INSERT INTO analysis_history (timestamp, time_str, text, ok, is_safe, location_desc, raw_result) VALUES (?,?,?,?,?,?,?)',
            (now, time_str, text, 1 if ok else 0, 1 if is_safe else 0, location_desc, raw_result)
        )
        db.commit()
        # 保留最近 500 条
        db.execute(
            'DELETE FROM analysis_history WHERE id NOT IN (SELECT id FROM analysis_history ORDER BY id DESC LIMIT 500)'
        )
        db.commit()
    except Exception as e:
        app.logger.warning(f"[AI] 保存分析结果失败: {e}")


# ── 校园地标坐标 (GCJ-02) 用于位置转义 ──
_CAMPUS_LANDMARKS = [
    {"name": "教学楼A区", "lat": 39.9095, "lng": 116.3975},
    {"name": "实验楼B区", "lat": 39.9090, "lng": 116.3980},
    {"name": "图书馆C区", "lat": 39.9098, "lng": 116.3985},
    {"name": "食堂",     "lat": 39.9092, "lng": 116.3968},
    {"name": "宿舍楼D栋", "lat": 39.9085, "lng": 116.3975},
    {"name": "行政楼E区", "lat": 39.9097, "lng": 116.3970},
    {"name": "体育馆",   "lat": 39.9088, "lng": 116.3985},
    {"name": "北门",     "lat": 39.9105, "lng": 116.3975},
    {"name": "南门",     "lat": 39.9080, "lng": 116.3975},
    {"name": "操场",     "lat": 39.9090, "lng": 116.3990},
    {"name": "停车场",   "lat": 39.9085, "lng": 116.3968},
]


def _coords_to_human_readable(lat, lng):
    """将 GPS 坐标转换为人类可读的位置描述"""
    if lat is None or lng is None:
        return "未知位置"

    def haversine(lat1, lng1, lat2, lng2):
        R = 6371000
        dlat = math.radians(lat2 - lat1)
        dlng = math.radians(lng2 - lng1)
        a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlng / 2) ** 2
        return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    def bearing(lat1, lng1, lat2, lng2):
        dlat = math.radians(lat2 - lat1)
        dlng = math.radians(lng2 - lng1)
        y = math.sin(dlng) * math.cos(math.radians(lat2))
        x = math.cos(math.radians(lat1)) * math.sin(math.radians(lat2)) - math.sin(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.cos(dlng)
        brng = math.degrees(math.atan2(y, x))
        return (brng + 360) % 360

    dir_names = {
        "北": (337.5, 22.5), "东北": (22.5, 67.5), "东": (67.5, 112.5),
        "东南": (112.5, 157.5), "南": (157.5, 202.5), "西南": (202.5, 247.5),
        "西": (247.5, 292.5), "西北": (292.5, 337.5),
    }

    def dir_name(brng):
        for name, (lo, hi) in dir_names.items():
            if lo <= brng < hi or (lo > hi and (brng >= lo or brng < hi)):
                return name
        return "北"

    # 找最近的地标
    nearest = None
    nearest_dist = float('inf')
    nearest_bearing = 0

    for landmark in _CAMPUS_LANDMARKS:
        dist = haversine(lat, lng, landmark["lat"], landmark["lng"])
        if dist < nearest_dist:
            nearest_dist = dist
            nearest = landmark
            nearest_bearing = bearing(lat, lng, landmark["lat"], landmark["lng"])

    if nearest is None or nearest_dist > 500:
        # 超出地标范围，用经纬度大致描述
        return f"校园内 (经度:{lng:.4f}, 纬度:{lat:.4f})"

    # 相对于最近地标的描述
    b = dir_name(nearest_bearing)

    if nearest_dist < 10:
        return f"{nearest['name']}附近"
    elif nearest_dist < 50:
        return f"{nearest['name']}{b}侧约{int(nearest_dist)}m"
    else:
        return f"{nearest['name']}{b}{int(nearest_dist)}m处"


def _detect_danger_in_result(text):
    """分析 AI 返回结果是否包含危险信息"""
    if not text:
        return False
    # 安全否定词 — 含这些前缀的就不算危险
    safe_prefixes = ["无", "未", "没有", "不存", "已排除", "已处置", "已处理", "已解决"]
    # 先用标点/空格分词，检查每个子句
    import re
    clauses = re.split(r'[，。！？,\.!?;；]', text)
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        danger_keywords = ["危险", "不安全", "可疑", "入侵", "火灾", "烟雾",
                           "告警", "异常行为", "闯入", "破坏", "损坏", "倒地", "摔倒",
                           "打架", "斗殴", "聚集", "持械", "暴力", "入侵检测",
                           "存在危险", "安全隐患", "火情", "明火", "火源", "爆炸"]
        # 检查该子句中是否包含安全否定词开头
        has_safe_prefix = False
        for sp in safe_prefixes:
            if clause.startswith(sp):
                has_safe_prefix = True
                break
        if has_safe_prefix:
            continue
        for kw in danger_keywords:
            if kw in clause:
                return True
    return False


def _analysis_worker():
    """后台线程：每 5 秒分析一帧（仅在 _analysis_enabled=True 时消耗 Baidu API）"""
    global _latest_analysis
    app.logger.info("[AI] 分析后台线程已启动")
    while True:
        time.sleep(5)
        if not _analysis_enabled:
            continue
        frame = _latest_frame
        if frame is None:
            continue
        try:
            result = asyncio.run(analyze_image(frame))
            is_danger = _detect_danger_in_result(result)

            # 获取当前位置
            cur_lat = latest_gps.get("lat") if latest_gps else None
            cur_lng = latest_gps.get("lng") if latest_gps else None
            location_desc = ""
            if is_danger and cur_lat and cur_lng:
                location_desc = _coords_to_human_readable(cur_lat, cur_lng)

            with _analysis_lock:
                _latest_analysis = {
                    "text": result,
                    "ok": True,
                    "timestamp": time.time(),
                    "is_safe": not is_danger,
                    "location_desc": location_desc,
                }

            # 持久化保存
            _save_analysis_to_db(
                text=result[:200] if result else "",
                ok=True,
                is_safe=not is_danger,
                location_desc=location_desc,
                raw_result=result,
            )

            app.logger.info(f"[AI] 分析完成: {'不安全' if is_danger else '安全'} | {result[:60]}...")
        except Exception as e:
            with _analysis_lock:
                _latest_analysis = {
                    "text": str(e),
                    "ok": False,
                    "timestamp": time.time(),
                    "is_safe": True,
                    "location_desc": "",
                }
            app.logger.warning(f"[AI] 分析失败: {e}")


# ====================================================================
# API: 机器人上报 GPS 位置
# ====================================================================
@app.route("/api/gps", methods=["POST"])
def api_gps_post():
    global latest_gps
    data = request.get_json(force=True)
    if not data:
        return jsonify({"status": "error", "message": "empty body"}), 400
    lat = data.get("lat")
    lng = data.get("lng")
    if lat is None or lng is None:
        return jsonify({"status": "error", "message": "lat/lng required"}), 400
    # WGS-84 → GCJ-02 (高德地图显示用)
    gcj_lat, gcj_lng = wgs84_to_gcj02(float(lat), float(lng))
    latest_gps = {
        "lat": gcj_lat, "lng": gcj_lng,
        "lat_raw": float(lat), "lng_raw": float(lng),
        "heading": float(data.get("heading", 0)),
        "speed": float(data.get("speed", 0)),
        "timestamp": time.time(),
    }
    app.logger.info(
        f"[GPS] WGS84=({lat:.6f},{lng:.6f}) → "
        f"GCJ02=({gcj_lat:.6f},{gcj_lng:.6f}) "
        f"heading={data.get('heading',0)}°"
    )
    return jsonify({"status": "ok"})


@app.route("/api/gps/latest", methods=["GET"])
def api_gps_latest():
    if latest_gps["lat"] is None:
        return jsonify({"exists": False})
    age = time.time() - latest_gps["timestamp"]
    return jsonify({
        "exists": True,
        "lat": latest_gps["lat"], "lng": latest_gps["lng"],
        "heading": latest_gps["heading"], "speed": latest_gps["speed"],
        "timestamp": latest_gps["timestamp"], "stale": age > 300.0,
    })


# ====================================================================
# API: 目标点
# ====================================================================
@app.route("/api/target", methods=["POST"])
def api_target_post():
    global current_target
    data = request.get_json(force=True)
    if not data:
        return jsonify({"status": "error", "message": "empty body"}), 400
    lat, lng = data.get("lat"), data.get("lng")
    if lat is None or lng is None:
        return jsonify({"status": "error", "message": "lat/lng required"}), 400
    # 前端高德点击是 GCJ-02 → 转回 WGS-84 给机器人
    wgs_lat, wgs_lng = gcj02_to_wgs84(float(lat), float(lng))
    current_target = {"lat": wgs_lat, "lng": wgs_lng, "timestamp": time.time()}
    app.logger.info(
        f"[TARGET] SET GCJ02=({lat:.6f},{lng:.6f}) → "
        f"WGS84=({wgs_lat:.6f},{wgs_lng:.6f})"
    )
    return jsonify({"status": "ok", "timestamp": current_target["timestamp"]})


@app.route("/api/target", methods=["GET"])
def api_target_get():
    if current_target is None:
        return jsonify({"exists": False})
    return jsonify({"exists": True, "lat": current_target["lat"],
                    "lng": current_target["lng"], "timestamp": current_target["timestamp"]})


@app.route("/api/target", methods=["DELETE"])
def api_target_delete():
    global current_target
    current_target = None
    return jsonify({"status": "ok", "cleared": True})


# ====================================================================
# API: 路径规划点 (前端高德 → 机器人)
# ====================================================================
@app.route("/api/route", methods=["POST"])
def api_route_post():
    """前端上传高德规划的驾车路径坐标点 (GCJ-02 → 转 WGS-84 给机器人)"""
    global current_route
    data = request.get_json(force=True)
    if not data or "route" not in data:
        return jsonify({"status": "error", "message": "route required"}), 400
    route_gcj = data["route"]  # [[lng, lat], ...] GCJ-02
    if not isinstance(route_gcj, list) or len(route_gcj) < 2:
        return jsonify({"status": "error", "message": "route too short"}), 400
    # GCJ-02 → WGS-84
    route_wgs = []
    for i, pt in enumerate(route_gcj):
        wgs_lat, wgs_lng = gcj02_to_wgs84(pt[1], pt[0])
        route_wgs.append([round(wgs_lng, 6), round(wgs_lat, 6)])
    current_route = route_wgs
    app.logger.info(f"[ROUTE] 收到路径 GCJ02={len(route_gcj)} → WGS84={len(route_wgs)} 点")
    return jsonify({"status": "ok", "count": len(route_wgs)})


@app.route("/api/route", methods=["GET"])
def api_route_get():
    """机器人获取路径点列表"""
    if current_route is None:
        return jsonify({"exists": False})
    return jsonify({"exists": True, "route": current_route, "count": len(current_route)})


@app.route("/api/route", methods=["DELETE"])
def api_route_delete():
    """机器人到达后清除路径"""
    global current_route
    current_route = None
    return jsonify({"status": "ok", "cleared": True})


# ====================================================================
# API: 摄像头帧上传 (机器人 → 服务器)
# 机器人用 requests.post 把 JPEG 字节流 POST 到这里
# ====================================================================
@app.route("/upload", methods=["POST"])
def upload_frame():
    global _latest_frame, _frame_lock
    if _frame_lock:
        return jsonify({"status": "busy"}), 429
    _frame_lock = True
    try:
        body = request.get_data()
        if not body or len(body) < 100:
            return jsonify({"status": "error", "message": "bad frame"}), 400
        _latest_frame = body
        return jsonify({"status": "ok", "bytes": len(body)})
    finally:
        _frame_lock = False


# ====================================================================
# API: MJPEG 视频流 (服务器 → 网页)
# 浏览器用 <img src="/video_feed"> 直接显示
# ====================================================================
@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            frame = _latest_frame
            if frame:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n"
                       b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n" +
                       frame + b"\r\n")
            else:
                # 无帧时返回 1x1 透明像素占位
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" +
                       _PLACEHOLDER + b"\r\n")
            time.sleep(0.05)  # 20 FPS 上限
    return Response(generate(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


# 1x1 透明 JPEG 占位图
_PLACEHOLDER = (
    b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n"
    b"\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d"
    b"\x1a\x1c\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\xff\xc0\x00\x0b"
    b"\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xc4\x00\x1f\x00\x00\x01\x05"
    b"\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04"
    b"\x05\x06\x07\x08\t\n\x0b\xff\xc4\x00\xb5\x10\x00\x02\x01\x03\x03\x02"
    b"\x04\x03\x05\x05\x04\x04\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x11"
    b"\x04\x12!1A\x06\x13Qa\x07\"q\x142\x81\x91\xa1\x08#B\xb1\xc1\x15R"
    b"\xd1\xf0$3br\x82\t\n\x16\x17\x18\x1a%&'()*456789:CDEFGHIJSTUVWXYZ"
    b"cdefghijstuvwxyz\x83\x84\x85\x86\x87\x88\x89\x8a\x92\x93\x94\x95\x96"
    b"\x97\x98\x99\x9a\xa2\xa3\xa4\xa5\xa6\xa7\xa8\xa9\xaa\xb2\xb3\xb4\xb5"
    b"\xb6\xb7\xb8\xb9\xba\xc2\xc3\xc4\xc5\xc6\xc7\xc8\xc9\xca\xd2\xd3\xd4"
    b"\xd5\xd6\xd7\xd8\xd9\xda\xe1\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9\xea\xf1"
    b"\xf2\xf3\xf4\xf5\xf6\xf7\xf8\xf9\xfa\xff\xc0\x00\x0b\x08\x00\x01\x00"
    b"\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x02"
    b"\x03\x04\x05\x06\x07\x08\t\n\x0b\xff\xc4\x00\x1f\x01\x01\x01\x01\x01"
    b"\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06"
    b"\x07\x08\t\n\x0b\xff\xc4\x00\xb5\x11\x00\x02\x01\x02\x04\x04\x03\x04"
    b"\x07\x05\x04\x04\x00\x01\x02w\x00\x01\x02\x03\x04\x11\x05\x12!1\x06"
    b"\x13AQ\x07aq\x13\"2\x81\x08\x14B\x91\xa1\xb1\xc1\t#3R\x15\x16\x17"
    b"\x18\x19\x1a$%&'()*456789:CDEFGHIJSTUVWXYZcdefghijstuvwxyz\x82\x83"
    b"\x84\x85\x86\x87\x88\x89\x8a\x92\x93\x94\x95\x96\x97\x98\x99\x9a\xa2"
    b"\xa3\xa4\xa5\xa6\xa7\xa8\xa9\xaa\xb2\xb3\xb4\xb5\xb6\xb7\xb8\xb9\xba"
    b"\xc2\xc3\xc4\xc5\xc6\xc7\xc8\xc9\xca\xd2\xd3\xd4\xd5\xd6\xd7\xd8\xd9"
    b"\xda\xe1\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9\xea\xf2\xf3\xf4\xf5\xf6\xf7"
    b"\xf8\xf9\xfa\xff\xd9"
)


# ====================================================================
# API: AI 分析控制（新增）
# ====================================================================

@app.route("/ai/start", methods=["POST"])
def ai_start():
    """启动 AI 分析 → 开始消耗 Baidu API"""
    global _analysis_enabled
    _analysis_enabled = True
    app.logger.info("[AI] 分析已启动")
    return jsonify({"status": "ok", "enabled": True})


@app.route("/ai/stop", methods=["POST"])
def ai_stop():
    """停止 AI 分析 → 不再消耗 Baidu API"""
    global _analysis_enabled
    _analysis_enabled = False
    app.logger.info("[AI] 分析已停止")
    return jsonify({"status": "ok", "enabled": False})


@app.route("/ai/result", methods=["GET"])
def ai_result():
    """获取最新 AI 分析结果（增强版，含位置和安全判断）"""
    with _analysis_lock:
        if _latest_analysis is None:
            return jsonify({
                "result": None,
                "text": "等待第一帧分析...",
                "ok": None,
                "enabled": _analysis_enabled,
                "is_safe": True,
                "location_desc": "",
            })
        return jsonify({
            "result": _latest_analysis["text"],
            "ok": _latest_analysis["ok"],
            "enabled": _analysis_enabled,
            "is_safe": _latest_analysis.get("is_safe", True),
            "location_desc": _latest_analysis.get("location_desc", ""),
        })


@app.route("/ai/history", methods=["GET"])
def ai_history():
    """获取 AI 分析历史记录（持久化存储）"""
    limit = request.args.get("limit", 50, type=int)
    try:
        db = _get_ai_db()
        rows = db.execute(
            'SELECT id, timestamp, time_str, text, ok, is_safe, location_desc, raw_result FROM analysis_history ORDER BY id DESC LIMIT ?',
            (limit,)
        ).fetchall()
        history = []
        for row in rows:
            history.append({
                "id": row[0],
                "timestamp": row[1],
                "time_str": row[2],
                "text": row[3],
                "ok": bool(row[4]),
                "is_safe": bool(row[5]),
                "location_desc": row[6] or "",
                "raw_result": row[7] or "",
            })
        return jsonify({"ok": True, "history": history, "count": len(history)})
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500


@app.route("/ai/history/clear", methods=["POST"])
def ai_history_clear():
    """清空 AI 分析历史"""
    try:
        db = _get_ai_db()
        db.execute('DELETE FROM analysis_history')
        db.commit()
        return jsonify({"ok": True, "msg": "已清空"})
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500


# ====================================================================
# API: 工作总结报告（SQLite 持久化 + CRUD）
# ====================================================================

_REPORTS_DB = None
_REPORTS_DB_LOCK = threading.Lock()


def _get_reports_db():
    global _REPORTS_DB
    if _REPORTS_DB is not None:
        return _REPORTS_DB
    with _REPORTS_DB_LOCK:
        if _REPORTS_DB is not None:
            return _REPORTS_DB
        db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reports.db')
        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.execute('''
            CREATE TABLE IF NOT EXISTS reports (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                created   TEXT    NOT NULL,
                type      TEXT    NOT NULL DEFAULT 'hourly_check',
                title     TEXT    NOT NULL DEFAULT '',
                detail    TEXT    NOT NULL DEFAULT '',
                level     TEXT    NOT NULL DEFAULT 'normal'
            )
        ''')
        conn.commit()

        # 初次创建时插入示例数据
        count = conn.execute('SELECT COUNT(*) FROM reports').fetchone()[0]
        if count == 0:
            _seed_reports(conn)
            conn.commit()

        _REPORTS_DB = conn
        return _REPORTS_DB


def _seed_reports(conn):
    """插入初始化示例工作总结数据"""
    day1 = [
        ("07:03:00", "hourly_check", "定时巡检", "教学楼 A 区 1-3 层巡检完成，所有门窗正常，消防设备完好", "normal"),
        ("08:15:00", "hourly_check", "定时巡检", "实验楼 B 区巡检，设备运行正常，温度 24°C，湿度 55%", "normal"),
        ("09:00:00", "daily_summary", "早间巡查总结", "校园东区巡查完毕，操场设施完好，绿化区无异常", "normal"),
        ("10:30:00", "hourly_check", "定时巡检", "图书馆 C 区巡检，自习室秩序良好，通道畅通", "normal"),
        ("11:45:00", "alert", "烟雾告警", "食堂二楼烟感报警，经确认为厨房油烟过大，已及时处置", "warning"),
        ("13:20:00", "hourly_check", "定时巡检", "宿舍楼 D 栋巡检，公共区域卫生良好，照明正常", "normal"),
        ("14:50:00", "hourly_check", "定时巡检", "行政楼 E 区巡检，办公区域正常，停车场秩序良好", "normal"),
        ("15:30:00", "alert", "门磁异常告警", "体育馆侧门磁状态异常，经检查为维修工人进出，已登记", "warning"),
        ("16:40:00", "hourly_check", "定时巡检", "校园周界西段巡检，围栏完好，监控设备运行正常", "normal"),
        ("18:00:00", "daily_summary", "日间工作总结", "今日累计巡检 12 次，发现并处理 2 项异常，整体校园安全稳定", "normal"),
        ("19:30:00", "hourly_check", "夜间巡检", "教学楼关窗检查，所有教室门窗已关闭，电源已切断", "normal"),
        ("21:00:00", "hourly_check", "夜间巡检", "宿舍楼晚归巡查，无异常情况，学生按时归寝", "normal"),
        ("22:15:00", "alert", "入侵检测告警", "北门红外检测触发，经调取录像确认为野猫经过，已复位", "warning"),
        ("23:30:00", "daily_summary", "今日总结", "2026-07-03 全天平稳运行，共处置 3 项告警，系统正常", "normal"),
    ]
    day2 = [
        ("06:30:00", "hourly_check", "定时巡检", "晨间校园巡查，主干道畅通，环境整洁，无异常", "normal"),
        ("07:20:00", "daily_summary", "早间巡检报告", "今日重点关注教学楼通风情况，各楼层窗户已开启", "normal"),
        ("08:45:00", "hourly_check", "定时巡检", "教学楼 A 区巡检，教室设备运行正常，多媒体系统良好", "normal"),
        ("09:30:00", "alert", "温度异常告警", "服务器机房温度升至 32°C，已通知运维人员处理", "critical"),
        ("10:00:00", "hourly_check", "定时巡检", "机房复查，温度已恢复至 24°C，空调系统运行正常", "normal"),
        ("10:50:00", "hourly_check", "定时巡检", "实验楼 B 区设备巡检，仪器设备状态良好，无异常", "normal"),
        ("11:30:00", "alert", "水浸告警", "地下室水泵房水浸传感器触发，确认为管道冷凝水，已清理", "warning"),
        ("13:00:00", "hourly_check", "定时巡检", "食堂卫生检查，操作间整洁，食材储存合规", "normal"),
        ("14:15:00", "hourly_check", "定时巡检", "图书馆自习区巡查，上座率约 60%，秩序良好", "normal"),
        ("15:20:00", "alert", "可疑人员告警", "操场监控识别到可疑人员在围栏附近逗留，已提醒安保前往查看", "warning"),
        ("16:30:00", "hourly_check", "定时巡检", "校园周界全程巡检，所有监控点工作正常，围栏无破损", "normal"),
        ("17:00:00", "daily_summary", "下午巡查总结", "校园整体有序，各项指标正常，无重大安全隐患", "normal"),
        ("18:30:00", "hourly_check", "夜间巡检", "教学楼清场检查，无滞留人员，全部区域已锁定", "normal"),
        ("20:00:00", "hourly_check", "定时巡检", "校园路灯及照明系统检查，全部正常运行", "normal"),
        ("21:45:00", "alert", "紧急按钮触发", "宿舍楼 D-302 紧急按钮触发，经确认为学生误触，已复位", "warning"),
        ("23:00:00", "daily_summary", "全天工作总结", "2026-07-04 工作完成，处理 4 起告警事件，系统运行稳定", "normal"),
    ]
    for day_idx, day_data in enumerate([day1, day2]):
        day_date = f"2026-07-{0o3 + day_idx:02d}"
        for tm, typ, title, detail, level in day_data:
            conn.execute(
                'INSERT INTO reports (created, type, title, detail, level) VALUES (?,?,?,?,?)',
                (f"{day_date} {tm}", typ, title, detail, level)
            )


@app.route("/api/reports", methods=["POST"])
def api_reports():
    """获取工作总结列表（支持过滤）"""
    db = _get_reports_db()
    data = request.get_json(force=True) or {}
    since = data.get("since")
    level = data.get("level")
    limit = min(data.get("limit", 200), 1000)
    page = data.get("page", 1)
    offset = (page - 1) * limit

    query = 'SELECT id, created, type, title, detail, level FROM reports WHERE 1=1'
    params = []

    if since:
        query += ' AND created >= ?'
        params.append(since)
    if level:
        query += ' AND level = ?'
        params.append(level)

    # 先查总数
    count_row = db.execute(query.replace('SELECT id, created, type, title, detail, level', 'SELECT COUNT(*)'), params).fetchone()
    total = count_row[0] if count_row else 0

    query += ' ORDER BY created DESC LIMIT ? OFFSET ?'
    params.extend([limit, offset])

    rows = db.execute(query, params).fetchall()
    reports = []
    for row in rows:
        reports.append({
            "id": row[0],
            "created": row[1],
            "type": row[2],
            "title": row[3],
            "detail": row[4],
            "level": row[5],
        })

    return jsonify({"ok": True, "reports": reports, "total": total})


@app.route("/api/reports/add", methods=["POST"])
def api_reports_add():
    """新增工作总结记录"""
    db = _get_reports_db()
    data = request.get_json(force=True) or {}
    title = (data.get("title") or "").strip()
    detail = (data.get("detail") or "").strip()
    rtype = data.get("type", "hourly_check")
    level = data.get("level", "normal")
    now = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())

    if not title:
        return jsonify({"ok": False, "msg": "标题不能为空"}), 400

    cursor = db.execute(
        'INSERT INTO reports (created, type, title, detail, level) VALUES (?,?,?,?,?)',
        (now, rtype, title, detail, level)
    )
    db.commit()
    new_id = cursor.lastrowid

    return jsonify({
        "ok": True,
        "msg": "添加成功",
        "report": {
            "id": new_id,
            "created": now,
            "type": rtype,
            "title": title,
            "detail": detail,
            "level": level,
        }
    })


@app.route("/api/reports/update", methods=["POST"])
def api_reports_update():
    """修改工作总结记录"""
    db = _get_reports_db()
    data = request.get_json(force=True) or {}
    report_id = data.get("id")
    if not report_id:
        return jsonify({"ok": False, "msg": "缺少记录ID"}), 400

    # 检查是否存在
    row = db.execute('SELECT id FROM reports WHERE id=?', (report_id,)).fetchone()
    if not row:
        return jsonify({"ok": False, "msg": "记录不存在"}), 404

    fields = {}
    for key in ("title", "detail", "type", "level"):
        if key in data:
            val = data[key]
            if isinstance(val, str):
                val = val.strip()
            if key == "title" and not val:
                return jsonify({"ok": False, "msg": "标题不能为空"}), 400
            fields[key] = val

    if not fields:
        return jsonify({"ok": False, "msg": "没有需要更新的字段"}), 400

    set_clause = ", ".join(f"{k}=?" for k in fields)
    values = list(fields.values()) + [report_id]

    db.execute(f'UPDATE reports SET {set_clause} WHERE id=?', values)
    db.commit()

    # 返回更新后的记录
    row = db.execute('SELECT id, created, type, title, detail, level FROM reports WHERE id=?', (report_id,)).fetchone()
    return jsonify({
        "ok": True,
        "msg": "修改成功",
        "report": {
            "id": row[0], "created": row[1], "type": row[2],
            "title": row[3], "detail": row[4], "level": row[5],
        }
    })


@app.route("/api/reports/delete", methods=["POST"])
def api_reports_delete():
    """删除工作总结记录"""
    db = _get_reports_db()
    data = request.get_json(force=True) or {}
    report_id = data.get("id")
    if not report_id:
        return jsonify({"ok": False, "msg": "缺少记录ID"}), 400

    cursor = db.execute('DELETE FROM reports WHERE id=?', (report_id,))
    db.commit()
    if cursor.rowcount == 0:
        return jsonify({"ok": False, "msg": "记录不存在"}), 404

    return jsonify({"ok": True, "msg": "删除成功"})


@app.route("/api/reports/today", methods=["POST"])
def api_reports_today():
    """获取最近工作总结"""
    db = _get_reports_db()
    today = time.strftime('%Y-%m-%d')
    rows = db.execute(
        'SELECT id, created, type, title, detail, level FROM reports WHERE created >= ? ORDER BY created DESC LIMIT 7',
        (today,)
    ).fetchall()
    # 如果今天没有数据，返回最近7条
    if not rows:
        rows = db.execute(
            'SELECT id, created, type, title, detail, level FROM reports ORDER BY created DESC LIMIT 7'
        ).fetchall()
    reports = []
    for row in rows:
        reports.append({
            "id": row[0], "created": row[1], "type": row[2],
            "title": row[3], "detail": row[4], "level": row[5],
        })
    return jsonify({"ok": True, "reports": reports})


# ====================================================================
# 前端页面
# ====================================================================
@app.route("/robot")
def robot_page():
    """GPS 机器人控制页面（访问 https://xxx/robot）"""
    return render_template("index.html")


# ====================================================================
# API: 用户认证
# ====================================================================

@app.route("/api/login", methods=["POST"])
def api_login():
    data = request.get_json(force=True)
    if not data:
        return jsonify({"ok": False, "msg": "empty body"}), 400
    username = data.get("username", "")
    password = data.get("password", "")
    result = auth_svc.login(username, password)
    if result:
        return jsonify({"ok": True, "token": result["token"],
                        "role": result.get("role", "user"),
                        "user": {"username": result.get("realname", username)}})
    return jsonify({"ok": False, "msg": "用户名或密码错误"}), 401


@app.route("/api/verify", methods=["POST"])
def api_verify():
    data = request.get_json(force=True) or {}
    token = data.get("token", "")
    user = auth_svc.verify_token(token)
    if user:
        return jsonify({"ok": True, "role": user.get("role", "user"),
                        "user": {"username": user.get("username", "")}})
    return jsonify({"ok": False}), 401


@app.route("/api/logout", methods=["POST"])
def api_logout():
    data = request.get_json(force=True) or {}
    token = data.get("token", "")
    auth_svc.logout(token)
    return jsonify({"ok": True})


# ====================================================================
# API: 机械臂代理 → 通过 WebSocket 中继 → 机器人
# ====================================================================

import requests as _requests

def _arm_relay(method, path, data=None):
    """通过本地 ws_relay HTTP 代理（:9002）转发到机器人"""
    try:
        if method == 'GET':
            resp = _requests.get(f"http://127.0.0.1:9002{path}", timeout=15)
        else:
            resp = _requests.post(f"http://127.0.0.1:9002{path}",
                                  data=json.dumps(data or {}),
                                  headers={'Content-Type': 'application/json'}, timeout=15)
        return resp.json()
    except Exception as e:
        return {'ok': False, 'msg': str(e)}


@app.route("/api/arm/config", methods=["GET"])
def api_arm_config():
    return jsonify(_arm_relay('GET', '/api/arm/config'))


@app.route("/api/arm/status", methods=["GET"])
def api_arm_status():
    return jsonify(_arm_relay('GET', '/api/arm/status'))


@app.route("/api/arm/servo", methods=["POST"])
def api_arm_servo():
    data = request.get_json(force=True) or {}
    return jsonify(_arm_relay('POST', '/api/arm/servo', data))


@app.route("/api/arm/home", methods=["POST"])
def api_arm_home():
    return jsonify(_arm_relay('POST', '/api/arm/home'))


@app.route("/api/arm/stop", methods=["POST"])
def api_arm_stop():
    return jsonify(_arm_relay('POST', '/api/arm/stop'))


@app.route("/api/arm/pose", methods=["POST"])
def api_arm_pose():
    data = request.get_json(force=True) or {}
    return jsonify(_arm_relay('POST', '/api/arm/pose', data))


@app.route("/api/arm/save_pose", methods=["POST"])
def api_arm_save_pose():
    data = request.get_json(force=True) or {}
    return jsonify(_arm_relay('POST', '/api/arm/save_pose', data))


# ====================================================================
# CORS
# ====================================================================
@app.after_request
def add_cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return response


# ====================================================================
# 入口
# ====================================================================

# 启动 AI 分析后台线程（gunicorn 导入时也会触发）
# 注：gunicorn -w 4 时每个 worker 都有独立内存，互不干扰
t = threading.Thread(target=_analysis_worker, daemon=True)
t.start()
app.logger.info("[AI] 分析线程已启动（daemon）")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)