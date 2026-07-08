import http.server, socketserver, time, threading
  import asyncio
  import json
  import os
  import sys

  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  from baidu_client import analyze_image

  f = None
  latest_result = None
  lock = threading.Lock()
  result_lock = threading.Lock()


  def analysis_worker():
      global latest_result
      while True:
          time.sleep(5)
          with lock:
              if f is None:
                  continue
              frame_copy = f
          try:
              result = asyncio.run(analyze_image(frame_copy))
              with result_lock:
                  latest_result = {"ok": True, "text": result}
          except Exception as e:
              with result_lock:
                  latest_result = {"ok": False, "text": str(e)}


  class Handler(http.server.BaseHTTPRequestHandler):
      def do_POST(self):
          if self.path == '/upload':
              n = int(self.headers['Content-Length'])
              with lock:
                  global f
                  f = self.rfile.read(n)
              self.send_response(200)
              self.end_headers()

      def do_GET(self):
          if self.path == '/stream':
              self.send_response(200)
              self.send_header('Content-Type',
                               'multipart/x-mixed-replace; boundary=fr')
              self.send_header('Cache-Control', 'no-cache')
              self.send_header('Connection', 'keep-alive')
              self.send_header('Access-Control-Allow-Origin', '*')
              self.end_headers()
              try:
                  while True:
                      with lock:
                          if f:
                              self.wfile.write(
                                  b'--fr\r\nContent-Type: image/jpeg\r\n\r\n')
                              self.wfile.write(f)
                              self.wfile.write(b'\r\n')
                      time.sleep(0.1)
              except:
                  pass

          elif self.path == '/result':
              self.send_response(200)
              self.send_header('Content-Type', 'application/json')
              self.send_header('Access-Control-Allow-Origin', '*')
              self.send_header('Cache-Control', 'no-cache')
              self.end_headers()
              with result_lock:
                  if latest_result is None:
                      data = {"result": None, "text": "等待第一帧分析..."}
                  else:
                      data = {"result": latest_result["text"],
                              "ok": latest_result["ok"]}
              self.wfile.write(json.dumps(data, ensure_ascii=False).encode())

          elif self.path == '/':
              self.send_response(200)
              self.send_header('Content-Type', 'text/html; charset=utf-8')
              self.end_headers()
              self.wfile.write(HTML_PAGE.encode('utf-8'))

      def log_message(self, f, *a):
          pass


  HTML_PAGE = """<!DOCTYPE html>
  <html lang="zh-CN">
  <head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>摄像头安全分析</title>
  <style>
    *{margin:0;padding:0;box-sizing:border-box}
    body{background:#000;color:#fff;font-family:-apple-system,BlinkMacSystemFont
  ,'Segoe UI',sans-serif}
    .container{display:flex;height:100vh}
    .video-col{flex:1;display:flex;align-items:center;justify-content:center;bac
  kground:#111}
    .video-col img{width:100%;height:100%;object-fit:contain}
    .result-col{width:420px;background:#1a1a2e;padding:24px;overflow-y:auto;bord
  er-left:2px solid #e67e22;display:flex;flex-direction:column}
    .result-col h2{color:#e67e22;font-size:18px;margin-bottom:8px}
    .result-col .subtitle{color:#888;font-size:13px;margin-bottom:20px;padding-b
  ottom:12px;border-bottom:1px solid #333}
    #analysis{font-size:14px;line-height:1.9;color:#ddd;white-space:pre-wrap;fle
  x:1}
    .badge{display:none;padding:10px 16px;border-radius:6px;margin-top:16px;font
  -size:14px;gap:8px;align-items:center}
    .badge.danger{display:flex;background:#2a0a0a;border:1px solid 
  #c00;color:#ff6666}
    .badge.safe{display:flex;background:#0a2a0a;border:1px solid 
  #0c0;color:#66ff66}
    .status-bar{display:flex;align-items:center;gap:10px;padding:8px 
  0;margin-bottom:16px;font-size:13px;color:#aaa}
    .status-dot{width:8px;height:8px;border-radius:50%;display:inline-block}
    .status-dot.live{background:#0f0;box-shadow:0 0 6px #0f0;animation:pulse 
  1.5s infinite}
    .status-dot.waiting{background:#e67e22}
    .status-dot.error{background:#f00}
    @keyframes pulse{0%{opacity:1}50%{opacity:0.4}100%{opacity:1}}
  </style>
  </head>
  <body>
  <div class=container>
    <div class=video-col><img src=/stream alt=视频流></div>
    <div class=result-col>
      <h2>AI 安全分析</h2>
      <p class=subtitle>每 5 秒自动分析一帧画面</p>
      <div class=status-bar>
        <span class="status-dot waiting" id=statusDot></span>
        <span id=statusText>等待画面...</span>
      </div>
      <div id=analysis>正在等待第一帧画面到达...</div>
      <div class=badge id=badge><span id=badgeIcon></span><span 
  id=badgeText></span></div>
    </div>
  </div>
  <script>
  async function poll(){
    try{
      const r=await fetch('/result');
      const d=await r.json();
      const el=document.getElementById('analysis');
      const badge=document.getElementById('badge');
      const dot=document.getElementById('statusDot');
      const st=document.getElementById('statusText');
      if(!d.result){
        el.textContent=d.text||'等待中...';
        badge.className='badge';
        dot.className='status-dot waiting';
        st.textContent='等待画面...';
        return;
      }
      const text=d.result;
      if(d.ok===false){
        el.textContent='[分析失败] '+text;
        dot.className='status-dot error';
        st.textContent='分析出错';
        badge.className='badge';
        return;
      }
      el.textContent=text;
      badge.className='badge';
      if(text.includes('存在危险')){
        badge.className='badge danger';
      if(text.includes('存在危险')){
        badge.className='badge danger';
        document.getElementById('badgeIcon').textContent='\u26a0\ufe0f';
        document.getElementById('badgeText').textContent='检测到可能存在危险行为，请小心';
        dot.className='status-dot live';
        st.textContent='\u26a0 检测到危险';
        dot.className='status-dot waiting';
        st.textContent='等待画面...';
        return;
      }
      const text=d.result;
      if(d.ok===false){
        el.textContent='[分析失败] '+text;
        dot.className='status-dot error';
        st.textContent='分析出错';
        badge.className='badge';
        return;
      }
      el.textContent=text;
      badge.className='badge';
      if(text.includes('存在危险')){
        badge.className='badge danger';
        document.getElementById('badgeIcon').textContent='\u26a0\ufe0f';
        st.textContent='\u2139 分析完成';
      }
    }catch(e){
      document.getElementById('statusDot').className='status-dot error';
      document.getElementById('statusText').textContent='连接服务器失败';
    }
  }
  setInterval(poll,3000);
  poll();
  </script>
  </body>
  </html>"""


  t = threading.Thread(target=analysis_worker, daemon=True)
  t.start()

  print("服务器已启动: http://0.0.0.0:5000")
  socketserver.ThreadingTCPServer(('0.0.0.0', 5000), Handler).serve_forever()
