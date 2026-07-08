#!/usr/bin/env python3
"""
在服务器 camera_server.py 中添加 /push 推流接收端。
运行方式: python3 patch_server_push.py
（在服务器上执行，会直接修改 /www/wwwroot/www.xinxun.online/camera_server.py）
"""

import re

SERVER_PATH = '/www/wwwroot/www.xinxun.online/camera_server.py'

with open(SERVER_PATH, 'r') as f:
    code = f.read()

# 在 do_POST 中添加 /push 分支
old_do_post = '''    def do_POST(self):
        if self.path == '/upload':
            n = int(self.headers['Content-Length'])
            with lock:
                global f
                f = self.rfile.read(n)
            self.send_response(200)
            self.end_headers()'''

new_do_post = '''    def do_POST(self):
        if self.path == '/upload':
            n = int(self.headers['Content-Length'])
            with lock:
                global f
                f = self.rfile.read(n)
            self.send_response(200)
            self.end_headers()

        elif self.path == '/push':
            """接收持续推流：长度前缀协议（4字节大端长度 + JPEG 数据）"""
            import struct
            self.send_response(200)
            self.send_header('Connection', 'keep-alive')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            try:
                while True:
                    header = self.rfile.read(4)
                    if len(header) < 4:
                        break
                    length = struct.unpack('!I', header)[0]
                    if length > 5 * 1024 * 1024:  # 单帧最大 5MB
                        break
                    data = self.rfile.read(length)
                    if len(data) < length:
                        break
                    with lock:
                        global f
                        f = data
            except Exception:
                pass'''

if old_do_post in code:
    code = code.replace(old_do_post, new_do_post)
    with open(SERVER_PATH, 'w') as f:
        f.write(code)
    print('✅ /push 接收端已添加到 camera_server.py')
else:
    print('⚠ 未能找到 do_POST 代码，请检查文件内容')
    print('--- 实际 do_POST 代码 ---')
    # 查找 do_POST 区域
    m = re.search(r'    def do_POST\(self\):.*?(?=    def do_GET)', code, re.DOTALL)
    if m:
        print(m.group())
    else:
        print('未找到 do_POST 方法')
