"""
智能语音导航助手（独立版）
==========================
整合 Coze 智能体意图识别 + 高德路径规划 + 讯飞 TTS 语音合成，
实现"对话 → 理解意图 → 路径规划 → 语音播报"的完整闭环。

依赖（仅标准库 + 第三方包）:
    pip install requests websocket-client numpy sounddevice

使用方法:
    python smart_navi.py                  # 交互式模式
    python smart_navi.py "我想去食堂"      # 单次查询

    from smart_navi import smart_navigate
    smart_navigate("我想去食堂")
"""

import json
import sys
import os
import time
import base64
import hashlib
import hmac
from datetime import datetime, timezone
from typing import Optional, List, Dict

import numpy as np
import requests
import sounddevice as sd
import websocket

# ============================================================
# 配置区
# ============================================================

# --- Coze 智能体配置 ---
COZE_BOT_ID = "7648515510786818048"
COZE_TOKEN = "pat_FLDCSf31lbGc99QwgPmpZpaKfSt7eoPqjwU8yRNt580WIiL5HxV2ZzHCC0P7x6zu"
COZE_USER_ID = "demo_user_001"
COZE_BASE_URL = "https://api.coze.cn/v3"
COZE_HEADERS = {
    "Authorization": f"Bearer {COZE_TOKEN}",
    "Content-Type": "application/json",
}

# --- 高德地图配置 ---
AMAP_API_KEY = "ce451c0b8c4e482b476438e565c79c6f"
AMAP_BASE_URL = "https://restapi.amap.com"
AMAP_ENDPOINTS = {
    "driving": "/v3/direction/driving",
    "walking": "/v3/direction/walking",
    "transit": "/v3/direction/transit/integrated",
    "biking":  "/v4/direction/bicycling",
}

# --- 讯飞 TTS 配置 ---
TTS_APP_ID = "2c2ac096"
TTS_API_KEY = "b94ec7fa3ad14f713b9a7a84be3096a3"
TTS_API_SECRET = "ZGFkYjI2MGMyNzY1ZDQxNzU0ODExM2U2"
TTS_HOST = "tts-api.xfyun.cn"
TTS_URL = f"wss://{TTS_HOST}/v2/tts"
TTS_PATH = "/v2/tts"
# aue: raw = 原始 PCM 16bit 16kHz 单声道 (直接用 sounddevice 播放)
# aue: lame = MP3 格式
TTS_AUE = "raw"
TTS_SPEAKER = "x4_xiaoyan"   # 小燕 — 标准女声
TTS_SPEED = 50
TTS_VOLUME = 50
TTS_PITCH = 50

# --- 导航默认值 ---
DEFAULT_LOCATION = {
    "lng": 117.394196,
    "lat": 39.545450,
    "name": "当前位置",
}
DEFAULT_MODE = "walking"

# --- ROS 桥接回调钩子 (由 smart_navi_bridge.py 设置) ---
# 当检测到导航意图时调用: callback(destination, lat, lon)
_navi_destination_callback = None
# 当检测到聊天意图时调用: callback(reply_text)
_chat_reply_callback = None


def set_navi_destination_callback(cb):
    """设置导航目的地回调，供 ROS 桥接节点使用。"""
    global _navi_destination_callback
    _navi_destination_callback = cb


def set_chat_reply_callback(cb):
    """设置聊天回复回调，供 ROS 桥接节点使用。"""
    global _chat_reply_callback
    _chat_reply_callback = cb

MODE_LABELS = {
    "walking": "步行",
    "driving": "驾车",
    "biking":  "骑行",
    "transit": "公交",
}


# ============================================================
# 第一部分：Coze 智能体 API（原 api.py）
# ============================================================

def coze_chat(user_query: str, stream: bool = False) -> dict:
    """发起 Coze 对话请求（非流式）。"""
    url = f"{COZE_BASE_URL}/chat"
    payload = {
        "bot_id": COZE_BOT_ID,
        "user_id": COZE_USER_ID,
        "stream": stream,
        "auto_save_history": True,
        "additional_messages": [
            {"role": "user", "content": user_query, "content_type": "text"}
        ],
    }
    print(f"[Coze] 发送: {user_query}")
    resp = requests.post(url, headers=COZE_HEADERS, json=payload)
    if resp.status_code != 200:
        print(f"[Coze] HTTP {resp.status_code}: {resp.text[:200]}")
        return {}
    data = resp.json()
    inner = data.get("data", {})
    print(f"[Coze] conversation_id: {inner.get('conversation_id')}")
    print(f"[Coze] chat_id: {inner.get('id')}")
    return inner


def coze_retrieve(conversation_id: str, chat_id: str) -> str:
    """查询 Coze 对话执行状态。"""
    url = f"{COZE_BASE_URL}/chat/retrieve"
    params = {"conversation_id": conversation_id, "chat_id": chat_id}
    resp = requests.get(url, headers=COZE_HEADERS, params=params)
    if resp.status_code != 200:
        return "error"
    return resp.json().get("data", {}).get("status", "unknown")


def coze_get_messages(conversation_id: str, chat_id: str) -> List[Dict]:
    """获取 Coze 对话消息列表。"""
    url = f"{COZE_BASE_URL}/chat/message/list"
    params = {"conversation_id": conversation_id, "chat_id": chat_id}
    resp = requests.get(url, headers=COZE_HEADERS, params=params)
    if resp.status_code != 200:
        print(f"[Coze] 获取消息失败: {resp.status_code}")
        return []
    return resp.json().get("data", [])


def coze_extract_answer(messages: List[Dict]) -> str:
    """从 Coze 消息列表中提取 AI 的回答文本。"""
    for msg in messages:
        if msg.get("role") == "assistant" and msg.get("type") == "answer":
            return msg.get("content", "")
    return "（未获取到有效回复）"


def coze_call_bot(user_query: str,
                  poll_interval: float = 1.0,
                  timeout: float = 60.0) -> str:
    """
    Coze 智能体完整调用流程：发起对话 → 轮询等待 → 获取回复。
    """
    # 1. 发起对话
    data = coze_chat(user_query)
    conversation_id = data.get("conversation_id")
    chat_id = data.get("id")
    if not conversation_id or not chat_id:
        return "[错误] 对话发起失败"

    # 2. 轮询等待
    elapsed = 0.0
    while elapsed < timeout:
        status = coze_retrieve(conversation_id, chat_id)
        print(f"[Coze] {status} ({elapsed:.0f}s)")
        if status == "completed":
            break
        elif status in ("failed", "error"):
            print(f"[Coze] 执行失败: {status}")
            return f"[错误] 对话执行{status}"
        time.sleep(poll_interval)
        elapsed += poll_interval
    else:
        print(f"[Coze] 超时 ({timeout}s)")

    # 3. 获取回复
    messages = coze_get_messages(conversation_id, chat_id)
    if not messages:
        return "[错误] 未能获取消息"
    return coze_extract_answer(messages)


# ============================================================
# 第二部分：高德路径规划 API（原 navigation.py）
# ============================================================

def _amap_parse_coord(coord: str):
    """解析坐标字符串 'lng,lat' 为 (lng, lat)。"""
    parts = coord.replace(" ", "").split(",")
    if len(parts) != 2:
        raise ValueError(f"坐标格式错误，应为 'lng,lat': {coord}")
    return float(parts[0]), float(parts[1])


def _amap_coord_str(coord: str) -> str:
    """标准化坐标字符串。"""
    lng, lat = _amap_parse_coord(coord)
    return f"{lng},{lat}"


def _amap_call(endpoint: str, params: dict) -> dict:
    """调用高德 API。"""
    url = f"{AMAP_BASE_URL}{endpoint}"
    params["key"] = AMAP_API_KEY
    resp = requests.get(url, params=params, timeout=15)
    if resp.status_code != 200:
        print(f"[高德] HTTP {resp.status_code}")
        return {}
    try:
        return resp.json()
    except json.JSONDecodeError:
        return {}


def amap_walking(origin: str, destination: str) -> dict:
    """步行路径规划。"""
    print(f"[步行] {origin} -> {destination}")
    return _amap_call(AMAP_ENDPOINTS["walking"], {
        "origin": _amap_coord_str(origin),
        "destination": _amap_coord_str(destination),
    })


def amap_driving(origin: str, destination: str,
                 strategy: int = 10,
                 extensions: str = "all",
                 waypoints: str = "") -> dict:
    """驾车路径规划。"""
    params = {
        "origin": _amap_coord_str(origin),
        "destination": _amap_coord_str(destination),
        "strategy": strategy,
        "extensions": extensions,
    }
    if waypoints:
        params["waypoints"] = waypoints
    print(f"[驾车] {origin} -> {destination} [strategy={strategy}]")
    return _amap_call(AMAP_ENDPOINTS["driving"], params)


def amap_biking(origin: str, destination: str) -> dict:
    """骑行路径规划。"""
    print(f"[骑行] {origin} -> {destination}")
    return _amap_call(AMAP_ENDPOINTS["biking"], {
        "origin": _amap_coord_str(origin),
        "destination": _amap_coord_str(destination),
    })


def amap_transit(origin: str, destination: str, city: str,
                 cityd: str = "",
                 strategy: int = 0,
                 extensions: str = "all") -> dict:
    """公交路径规划。"""
    params = {
        "origin": _amap_coord_str(origin),
        "destination": _amap_coord_str(destination),
        "city": city,
        "strategy": strategy,
        "extensions": extensions,
    }
    if cityd:
        params["cityd"] = cityd
    print(f"[公交] {origin} -> {destination} [city={city}]")
    return _amap_call(AMAP_ENDPOINTS["transit"], params)


def fmt_distance(meters: int) -> str:
    """格式化距离。"""
    if meters is None:
        return "未知"
    if meters < 1000:
        return f"{meters} 米"
    return f"{meters / 1000:.2f} 公里"


def fmt_duration(seconds: int) -> str:
    """格式化时间。"""
    if seconds is None:
        return "未知"
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    if hours > 0:
        return f"{hours} 小时 {minutes} 分钟"
    return f"{minutes} 分钟"


# ============================================================
# 第三部分：讯飞 TTS 语音合成 + sounddevice 播放
# ============================================================

def _tts_build_auth_url() -> str:
    """构建讯飞 TTS WebSocket 鉴权 URL (HMAC-SHA256)。"""
    now = datetime.now(timezone.utc)
    date_str = now.strftime("%a, %d %b %Y %H:%M:%S GMT")

    signature_origin = f"host: {TTS_HOST}\ndate: {date_str}\nGET {TTS_PATH} HTTP/1.1"
    signature_sha = hmac.new(
        TTS_API_SECRET.encode("utf-8"),
        signature_origin.encode("utf-8"),
        digestmod=hashlib.sha256,
    ).digest()
    signature_b64 = base64.b64encode(signature_sha).decode("utf-8")

    authorization_origin = (
        f'api_key="{TTS_API_KEY}", '
        f'algorithm="hmac-sha256", '
        f'headers="host date request-line", '
        f'signature="{signature_b64}"'
    )
    authorization = base64.b64encode(authorization_origin.encode("utf-8")).decode("utf-8")

    from urllib.parse import urlencode
    params = urlencode({
        "authorization": authorization,
        "date": date_str,
        "host": TTS_HOST,
    })
    return f"{TTS_URL}?{params}"


def tts_speak(text: str, speed: int = TTS_SPEED, volume: int = TTS_VOLUME) -> None:
    """
    通过讯飞 TTS WebSocket API 将文字合成为语音并直接播放。

    获取原始 PCM 音频 (16kHz, 单声道, 16bit) 后，使用 sounddevice
    通过 PulseAudio 从 3.5mm 音频孔播放。不生成文件。

    Args:
        text:   要播报的文字
        speed:  语速 (0-100, 默认 50)
        volume: 音量 (0-100, 默认 50)
    """
    if not text or not text.strip():
        return

    _safe_print(f"[TTS] 讯飞合成: {text[:60]}{'...' if len(text) > 60 else ''}")

    ws_url = _tts_build_auth_url()
    text_b64 = base64.b64encode(text.encode("utf-8")).decode("utf-8")

    request_json = json.dumps({
        "common": {"app_id": TTS_APP_ID},
        "business": {
            "aue": TTS_AUE,        # "raw" = PCM 16bit 16kHz 单声道
            "vcn": TTS_SPEAKER,    # 发音人
            "speed": speed,
            "volume": volume,
            "pitch": TTS_PITCH,
            "tte": "UTF8",
            "sfl": 1,
        },
        "data": {"status": 2, "text": text_b64},
    })

    audio_data = bytearray()
    ws = None

    try:
        # 连接 WebSocket 并发送请求
        ws = websocket.create_connection(ws_url, timeout=15)
        ws.send(request_json)

        while True:
            raw = ws.recv()
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if data.get("code", -1) != 0:
                _safe_print(f"[TTS] 讯飞错误: code={data['code']}")
                return

            payload = data.get("data")
            if payload is None:
                continue
            audio_b64 = payload.get("audio")
            if audio_b64:
                audio_data.extend(base64.b64decode(audio_b64))
            if payload.get("status") == 2:
                break

        if not audio_data:
            _safe_print("[TTS] 未收到音频数据")
            return

        # 将 PCM int16 数据转为 float32 [-1, 1] 并播放
        samples_int16 = np.frombuffer(bytes(audio_data), dtype=np.int16)
        samples_f32 = samples_int16.astype(np.float32) / 32768.0
        duration = len(samples_f32) / 16000

        _safe_print(f"[TTS] 播放中 ({duration:.1f}s, device=hw:2,0 ES8316) ...")
        sd.play(samples_f32, samplerate=16000, device='hw:2,0')
        sd.wait()
        _safe_print(f"[TTS] 播放完成")

    except websocket.WebSocketTimeoutException:
        _safe_print("[TTS] 连接超时")
    except websocket.WebSocketException as e:
        _safe_print(f"[TTS] WebSocket 异常: {e}")
    except Exception as e:
        _safe_print(f"[TTS] 播放失败: {type(e).__name__}: {e}")
    finally:
        if ws:
            ws.close()


# ============================================================
# 第四部分：终端安全输出
# ============================================================

def _safe_print(*args, **kwargs):
    """安全打印，兼容 Windows GBK 终端。"""
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        safe_args = []
        for arg in args:
            if isinstance(arg, str):
                safe_args.append(arg.encode("gbk", errors="replace").decode("gbk"))
            else:
                safe_args.append(arg)
        try:
            print(*safe_args, **kwargs)
        except Exception:
            print("[编码错误]")


# ============================================================
# 第五部分：意图解析
# ============================================================

def parse_navi_intent(bot_response: str) -> Optional[List[Dict]]:
    """
    解析 Coze 智能体回复，判断是否为导航意图。

    导航意图时 Coze 返回 JSON 数组:
        [{"output": "{\\"destination\\":\\"一食堂\\",\\"lat\\":\\"39.54\\",\\"lon\\":\\"117.39\\"}"}]

    非导航意图时返回自然语言文本 → 无法解析为 JSON → 返回 None。
    """
    if not bot_response:
        return None

    text = bot_response.strip()
    try:
        raw_list = json.loads(text)
    except json.JSONDecodeError:
        return None

    if not isinstance(raw_list, list):
        return None

    destinations = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        output_str = item.get("output", "")
        if not output_str:
            continue
        try:
            inner = json.loads(output_str)
        except (json.JSONDecodeError, TypeError):
            continue
        if all(k in inner for k in ("destination", "lat", "lon")):
            destinations.append({
                "destination": inner["destination"],
                "lat": float(inner["lat"]),
                "lon": float(inner["lon"]),
            })

    return destinations if destinations else None


# ============================================================
# 第六部分：语音播报文本生成
# ============================================================

def _build_navi_speech(mode: str, dest_name: str, route_data: dict,
                       max_steps: int = 3) -> str:
    """将路径规划结果转为适合语音播报的自然语言。"""
    mode_label = MODE_LABELS.get(mode, mode)

    # 提取路径信息
    if mode == "biking":
        if route_data.get("errcode") != 0:
            return f"抱歉，骑行到{dest_name}的路径规划失败。"
        paths = route_data.get("data", {}).get("paths", [])
    else:
        if route_data.get("status") != "1":
            return f"抱歉，{mode_label}到{dest_name}的路径规划失败。"
        paths = route_data.get("route", {}).get("paths", [])

    if not paths:
        return f"未找到去{dest_name}的{mode_label}路线。"

    best = paths[0]
    distance = int(best.get("distance", 0))
    duration = int(best.get("duration", 0))
    steps = best.get("steps", [])

    parts = []
    parts.append(f"正在为您规划去{dest_name}的{mode_label}路线。")
    parts.append(f"全程约{fmt_distance(distance)}，预计需要{fmt_duration(duration)}。")

    if steps:
        parts.append("关键路线如下：")
        for i, step in enumerate(steps[:max_steps]):
            instruction = step.get("instruction", "")
            instruction = instruction.replace("<br>", "，").replace("<b>", "").replace("</b>", "")
            step_dist = fmt_distance(int(step.get("distance", 0)))
            road = step.get("road", "")
            if road:
                parts.append(f"第{i+1}步，沿{road}，{instruction}，距离{step_dist}。")
            else:
                parts.append(f"第{i+1}步，{instruction}，距离{step_dist}。")
        if len(steps) > max_steps:
            last = steps[-1]
            instruction = last.get("instruction", "").replace("<br>", "，")
            parts.append(f"最后，{instruction}，即可到达{dest_name}。")

    if mode == "driving":
        tolls = best.get("tolls", 0)
        if tolls > 0:
            parts.append(f"全程预计路费{tolls}元。")
        lights = best.get("traffic_lights", 0)
        if lights > 0:
            parts.append(f"途经{lights}个红绿灯。")

    if mode == "transit":
        cost = best.get("cost", 0)
        if cost > 0:
            parts.append(f"全程票价约{cost}元。")

    parts.append("祝您一路顺风！")
    return "".join(parts)


def _build_chat_speech(chat_text: str) -> str:
    """裁剪聊天文本为适合语音播报的长度。"""
    if len(chat_text) <= 200:
        return chat_text
    truncated = chat_text[:200]
    last_period = max(truncated.rfind("。"), truncated.rfind("！"), truncated.rfind("？"))
    if last_period > 50:
        return truncated[:last_period + 1]
    return truncated + "……"


# ============================================================
# 第七部分：路径摘要输出
# ============================================================

def _print_route_summary(dest_name: str, mode: str, route_data: dict):
    """终端打印路径摘要。"""
    mode_label = MODE_LABELS.get(mode, mode)

    if mode == "biking":
        if route_data.get("errcode") != 0:
            _safe_print(f"[错误] {route_data.get('errmsg', '路径规划失败')}")
            return
        paths = route_data.get("data", {}).get("paths", [])
    else:
        if route_data.get("status") != "1":
            _safe_print(f"[错误] {route_data.get('info', '路径规划失败')}")
            return
        paths = route_data.get("route", {}).get("paths", [])

    if not paths:
        _safe_print(f"[提示] 未找到去「{dest_name}」的{mode_label}路线")
        return

    best = paths[0]
    distance = int(best.get("distance", 0))
    duration = int(best.get("duration", 0))

    _safe_print()
    _safe_print("┌" + "─" * 48 + "┐")
    _safe_print(f"│  目的地: {dest_name:<36} │")
    _safe_print(f"│  方式: {mode_label:<38} │")
    _safe_print(f"│  距离: {fmt_distance(distance):<38} │")
    _safe_print(f"│  时间: {fmt_duration(duration):<38} │")
    _safe_print("└" + "─" * 48 + "┘")

    steps = best.get("steps", [])
    if steps:
        _safe_print(f"\n  [路线] 关键路线 (共{len(steps)}步):")
        for i, step in enumerate(steps[:5]):
            instruction = step.get("instruction", "").replace("<br>", " -> ")
            dist = fmt_distance(int(step.get("distance", 0)))
            road = step.get("road", "")
            road_str = f" [{road}]" if road else ""
            _safe_print(f"     {i+1}. {instruction} ({dist}){road_str}")
        if len(steps) > 5:
            last = steps[-1]
            instruction = last.get("instruction", "").replace("<br>", " -> ")
            dist = fmt_distance(int(last.get("distance", 0)))
            _safe_print(f"     ...")
            _safe_print(f"     {len(steps)}. {instruction} ({dist})")
    _safe_print()


# ============================================================
# 第八部分：核心智能导航流程
# ============================================================

def smart_navigate(
    user_input: str,
    current_lng: Optional[float] = None,
    current_lat: Optional[float] = None,
    mode: str = DEFAULT_MODE,
    enable_tts: bool = True,
    speak_chat: bool = False,
) -> str:
    """
    智能导航核心函数。

    1. 发送用户输入给 Coze 智能体进行意图识别
    2. 导航意图 → 解析目的地坐标 → 路径规划 → 语音播报
    3. 聊天意图 → 显示回复文本

    参数:
        user_input:   用户输入的自然语言
        current_lng:  当前经度（None 则用默认值）
        current_lat:  当前纬度（None 则用默认值）
        mode:         默认出行方式 walking/driving/biking/transit
        enable_tts:   是否启用语音播报
        speak_chat:   聊天回复是否也进行语音播报

    返回:
        语音播报文本（若未播报则为空字符串）
    """
    lng = current_lng if current_lng is not None else DEFAULT_LOCATION["lng"]
    lat = current_lat if current_lat is not None else DEFAULT_LOCATION["lat"]
    origin = f"{lng},{lat}"

    # --- 第1步：Coze 意图识别 ---
    _safe_print(f"\n{'=' * 50}")
    _safe_print(f"  [你] {user_input}")
    _safe_print(f"{'=' * 50}")

    bot_response = coze_call_bot(user_input)
    if not bot_response or bot_response.startswith("[错误]"):
        _safe_print(f"[错误] 智能体调用失败: {bot_response}")
        return ""

    # --- 第2步：解析意图 ---
    destinations = parse_navi_intent(bot_response)

    if destinations is None:
        # 非导航意图：日常聊天
        _safe_print(f"\n  [AI] 回复:")
        _safe_print(f"  {'-' * 40}")
        for line in bot_response.split("\n"):
            _safe_print(f"  {line}")
        _safe_print(f"  {'-' * 40}")

        # ROS 桥接回调
        if _chat_reply_callback:
            _chat_reply_callback(bot_response)

        if speak_chat and enable_tts:
            speech = _build_chat_speech(bot_response)
            _safe_print(f"\n  [TTS] 正在语音播报...")
            tts_speak(speech)
            return speech
        return ""

    # --- 第3步：导航意图 - 选择目的地 ---
    _safe_print(f"\n  [导航] 检测到导航意图！找到 {len(destinations)} 个目的地:")

    if len(destinations) == 1:
        chosen = destinations[0]
        _safe_print(f"     -> {chosen['destination']}")
    else:
        for i, d in enumerate(destinations):
            _safe_print(f"     {i+1}. {d['destination']} ({d['lon']}, {d['lat']})")
        chosen = destinations[0]
        if len(destinations) > 1:
            _safe_print(f"     [默认选择] {chosen['destination']}")

    dest_name = chosen["destination"]
    dest_coord = f"{chosen['lon']},{chosen['lat']}"

    # ROS 桥接回调
    if _navi_destination_callback:
        _navi_destination_callback(dest_name, chosen["lat"], chosen["lon"])

    # --- 第4步：路径规划 ---
    _safe_print(f"\n  [路线] 路径规划: {MODE_LABELS.get(mode, mode)}")
    _safe_print(f"     起点: {origin} ({DEFAULT_LOCATION['name']})")
    _safe_print(f"     终点: {dest_coord} ({dest_name})")

    try:
        if mode == "walking":
            route_data = amap_walking(origin, dest_coord)
        elif mode == "driving":
            route_data = amap_driving(origin, dest_coord)
        elif mode == "biking":
            route_data = amap_biking(origin, dest_coord)
        elif mode == "transit":
            route_data = amap_transit(origin, dest_coord, city="天津")
        else:
            _safe_print(f"[错误] 不支持的出行方式: {mode}")
            return ""
    except Exception as e:
        _safe_print(f"[错误] 路径规划异常: {e}")
        return ""

    if not route_data:
        _safe_print("[错误] 路径规划请求失败")
        return ""

    # --- 第5步：显示结果 ---
    _print_route_summary(dest_name, mode, route_data)

    # --- 第6步：生成语音并播报 ---
    speech = _build_navi_speech(mode, dest_name, route_data)
    _safe_print(f"  [播报] {speech[:100]}{'...' if len(speech) > 100 else ''}")

    if enable_tts:
        tts_speak(speech)

    return speech


# ============================================================
# 第九部分：交互式入口
# ============================================================

def interactive():
    """交互式智能语音导航。"""
    _safe_print("=" * 55)
    _safe_print("   智能语音导航助手（独立版）")
    _safe_print("=" * 55)
    _safe_print("   整合 Coze + 高德 + 讯飞 TTS 语音播报")
    _safe_print()
    _safe_print("   直接输入你想说的话，如：")
    _safe_print("     - 我想去食堂")
    _safe_print("     - 去图书馆怎么走")
    _safe_print("     - 今天天气真好")
    _safe_print()
    _safe_print("   命令:")
    _safe_print("     quit/exit/q   - 退出")
    _safe_print("     loc:lng,lat   - 设置当前位置")
    _safe_print("     mode:walking/driving/biking - 切换出行方式")
    _safe_print("     tts:on/off    - 语音播报开关")
    _safe_print("     chat:on/off   - 聊天播报开关")
    _safe_print("=" * 55)

    current = {
        "lng": DEFAULT_LOCATION["lng"],
        "lat": DEFAULT_LOCATION["lat"],
        "mode": DEFAULT_MODE,
        "enable_tts": True,
        "speak_chat": False,
    }

    while True:
        _safe_print()
        try:
            user_input = input("[你] ").strip()
        except (EOFError, KeyboardInterrupt):
            _safe_print("\n再见！")
            break

        if not user_input:
            continue

        low = user_input.lower()

        if low in ("quit", "exit", "q"):
            _safe_print("再见！")
            break

        if low.startswith("loc:"):
            coord_str = user_input[4:].strip()
            try:
                parts = coord_str.replace(" ", "").split(",")
                current["lng"] = float(parts[0])
                current["lat"] = float(parts[1])
                _safe_print(f"[OK] 当前位置已更新: {current['lng']}, {current['lat']}")
            except (ValueError, IndexError):
                _safe_print(f"[ERR] 格式: loc:lng,lat  例: loc:117.394,39.545")
            continue

        if low.startswith("mode:"):
            m = user_input[5:].strip().lower()
            if m in MODE_LABELS:
                current["mode"] = m
                _safe_print(f"[OK] 出行方式: {MODE_LABELS[m]}")
            else:
                _safe_print(f"[ERR] 可选: {', '.join(MODE_LABELS.keys())}")
            continue

        if low.startswith("tts:"):
            val = user_input[4:].strip().lower()
            current["enable_tts"] = val in ("on", "1", "true", "yes")
            _safe_print(f"[OK] 语音播报: {'开启' if current['enable_tts'] else '关闭'}")
            continue

        if low.startswith("chat:"):
            val = user_input[5:].strip().lower()
            current["speak_chat"] = val in ("on", "1", "true", "yes")
            _safe_print(f"[OK] 聊天播报: {'开启' if current['speak_chat'] else '关闭'}")
            continue

        smart_navigate(
            user_input=user_input,
            current_lng=current["lng"],
            current_lat=current["lat"],
            mode=current["mode"],
            enable_tts=current["enable_tts"],
            speak_chat=current["speak_chat"],
        )


# ============================================================
# 命令行入口
# ============================================================

def main():
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg in ("-h", "--help", "help"):
            _safe_print(__doc__)
            return
        smart_navigate(arg)
    else:
        interactive()


if __name__ == "__main__":
    main()
