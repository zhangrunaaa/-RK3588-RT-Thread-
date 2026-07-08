#!/usr/bin/env python3
"""
WebSocket 中继 + HTTP 代理 — 部署在云服务器
============================================
WS :9001 — 浏览器 ↔ 机器人 双向实时消息
HTTP :9002 — REST 代理（机械臂等请求 → WebSocket → 机器人 → 返回）

运行: python3 ws_relay.py
"""
import asyncio
import json
import logging
import uuid
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler

logging.basicConfig(level=logging.INFO, format='%(asctime)s [WS] %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger('ws_relay')

robot_ws = None
browser_clients = set()
pending_requests = {}          # req_id → threading.Event + result dict
_loop = None                   # main asyncio loop (set on startup)


class RelayHTTPHandler(BaseHTTPRequestHandler):
    """HTTP 请求通过 WebSocket 代理到机器人"""

    def do_GET(self):
        self._proxy()
    def do_POST(self):
        self._proxy()

    def _proxy(self):
        global robot_ws, _loop
        if not robot_ws:
            self._send_json(503, {'ok': False, 'msg': '机器人未连接'})
            return

        length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(length) if length > 0 else b''
        req_id = uuid.uuid4().hex
        msg = json.dumps({
            'type': 'http_proxy', 'id': req_id,
            'method': self.command, 'path': self.path,
            'body': body.decode('utf-8', errors='replace') if body else '',
        })

        evt = threading.Event()
        pending_requests[req_id] = {'event': evt, 'result': None}

        # Send via main asyncio loop (thread-safe)
        future = asyncio.run_coroutine_threadsafe(self._ws_send(msg), _loop)
        try:
            future.result(timeout=5)
        except Exception:
            pass

        # Wait for robot response (max 10s)
        if evt.wait(timeout=10):
            data = pending_requests.pop(req_id, {}).get('result')
            if data:
                try:
                    self._send_json(data.get('status', 200),
                                    json.loads(data.get('body', '{}')))
                except Exception:
                    self._send_json(500, {'ok': False, 'msg': '解析响应失败'})
                return
        else:
            pending_requests.pop(req_id, None)
        self._send_json(504, {'ok': False, 'msg': '请求超时'})

    async def _ws_send(self, msg):
        if robot_ws:
            await robot_ws.send(msg)

    def _send_json(self, code, data):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', len(body))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def run_http_server():
    for _ in range(3):
        try:
            srv = HTTPServer(('0.0.0.0', 9002), RelayHTTPHandler)
            log.info('🌐 HTTP代理启动: 0.0.0.0:9002')
            srv.serve_forever()
        except OSError:
            time.sleep(2)


# ====================================================================
# WebSocket handler
# ====================================================================

async def ws_handler(websocket):
    path = websocket.request.path if hasattr(websocket, 'request') else '/'

    if path.endswith('/robot'):
        global robot_ws
        robot_ws = websocket
        log.info('🤖 机器人已连接')
        try:
            async for raw in websocket:
                try:
                    data = json.loads(raw)
                except Exception:
                    data = None

                if data and data.get('type') == 'http_response':
                    req_id = data.get('id')
                    if req_id in pending_requests:
                        pending_requests[req_id]['result'] = data
                        pending_requests[req_id]['event'].set()
                    continue

                # Broadcast to browsers
                dead = set()
                for c in browser_clients.copy():
                    try:
                        await c.send(raw)
                    except Exception:
                        dead.add(c)
                browser_clients.difference_update(dead)
        except Exception as e:
            log.warning(f'机器人断开: {e}')
        finally:
            robot_ws = None
            log.info('🤖 机器人已断开')
    else:
        browser_clients.add(websocket)
        log.info(f'🌐 浏览器连接 (共 {len(browser_clients)})')
        try:
            async for msg in websocket:
                if robot_ws:
                    try:
                        await robot_ws.send(msg)
                    except Exception:
                        log.warning('发给机器人失败')
        except Exception:
            pass
        finally:
            browser_clients.discard(websocket)


async def main():
    global _loop
    _loop = asyncio.get_running_loop()
    log.info('🚀 WebSocket 中继启动: 0.0.0.0:9001')
    async with websockets.serve(ws_handler, '0.0.0.0', 9001,
                                ping_interval=30, ping_timeout=10):
        await asyncio.Future()


if __name__ == '__main__':
    try:
        import websockets
        threading.Thread(target=run_http_server, daemon=True).start()
        asyncio.run(main())
    except ImportError:
        print('❌ pip install websockets')
    except KeyboardInterrupt:
        print('\n🛑 已停止')