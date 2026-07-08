import os, sys, json, threading, time, cv2

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.pardir, "src"))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                os.path.pardir, os.path.pardir, "STServo_Python", "stservo-env"))

print("Connecting to arm...")
# Import and connect
from scservo_sdk import PortHandler, sms_sts, COMM_SUCCESS
# Load config
_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.pardir, "config", "config.json")
try:
    with open(_CONFIG_PATH, encoding="utf-8") as _f:
        CONFIG = json.load(_f)
    DEVICE = CONFIG["hardware"]["device"]
    BAUD = CONFIG["hardware"]["baudrate"]
except:
    print("Config load failed, using defaults")
    DEVICE = "/dev/ttyUSB1"
    BAUD = 1000000
    CONFIG = {"hardware": {"device": "/dev/ttyUSB1", "baudrate": 1000000}, "home_positions": {"1":3067,"2":3053,"3":3073,"4":1024,"5":0,"6":1447}}


ph = PortHandler(DEVICE)
if not ph.openPort():
    print("Port open failed"); sys.exit(1)
if not ph.setBaudRate(BAUD):
    print("Baudrate failed"); sys.exit(1)
pkt = sms_sts(ph)

# Verify servos
ok = 0
for sid in [1,2,3,4,5,6]:
    m, r, e = pkt.ping(sid)
    if r == COMM_SUCCESS: ok += 1
print("Arm connected (%d/6)" % ok)

# Enable torque
for sid in [1,2,3,4,5,6]:
    pkt.write1ByteTxRx(sid, 40, 1)
time.sleep(0.1)

# ---- Shared State ----
current_servos = {}
def read_positions():
    global current_servos
    for sid in [1,2,3,4,5,6]:
        pos, _, r, _ = pkt.ReadPosSpeed(sid)
        if r == 0:
            current_servos[str(sid)] = pos
read_positions()

# ---- Load Saved Poses ----
POSES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.pardir, "config", "poses.json")
SAVED_POSES = {}
if os.path.exists(POSES_PATH):
    try:
        with open(POSES_PATH, encoding="utf-8") as _pf:
            SAVED_POSES = json.load(_pf)
        print("Loaded saved poses:")
        for k, v in SAVED_POSES.items():
            if isinstance(v, dict):
                print("  %s: %s" % (k, {kj: vv for kj, vv in sorted(v.items())}))
    except Exception as e:
        print("Failed to load poses.json:", e)

def move_to_pose(pos_dict, speed=300, accel=30, per_joint_speed=None):
    """Move all servos to target positions, handling ID5 special case.
    per_joint_speed: dict of {jid: speed} for per-joint speed overrides (e.g. {4: 80} for slow wrist)."""
    for sid_str, sp in sorted(pos_dict.items()):
        jid = int(sid_str)
        # ID5: temporarily switch to single-turn mode to avoid multi-turn wrap
        if jid == 5:
            pkt.write1ByteTxRx(jid, 33, 0)
            time.sleep(0.02)
        jid_speed = (per_joint_speed or {}).get(jid, speed)
        pkt.WritePosEx(jid, int(sp), jid_speed, accel)
        time.sleep(0.05)

def wait_servos_done(servo_ids, timeout=8):
    """Wait for all specified servos to finish moving (poll Moving status)."""
    for _ in range(timeout * 10):
        all_done = True
        for sid in servo_ids:
            moving, res, _ = pkt.ReadMoving(sid)
            if res == 0 and moving == 1:
                all_done = False
                break
        if all_done:
            break
        time.sleep(0.1)

# ---- Flask ----
from flask import Flask, jsonify, send_from_directory, Response
app = Flask(__name__)

STEP = 20  # servo steps per press

# ---- Camera Feed ----
camera_frame = None
camera_lock = threading.Lock()
camera_running = False
camera_thread = None

# ---- Grab-Zone Overlay Config ----
OVERLAY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.pardir, "config", "camera_overlay.json")
overlay_config = {"x": 220, "y": 165, "width": 200, "height": 150, "enabled": True}
if os.path.exists(OVERLAY_PATH):
    try:
        with open(OVERLAY_PATH, encoding="utf-8") as _of:
            overlay_config.update(json.load(_of))
        print("Loaded overlay config:", overlay_config)
    except Exception as e:
        print("Failed to load overlay config:", e)

def _save_overlay():
    """Persist overlay_config to JSON file."""
    try:
        with open(OVERLAY_PATH, "w", encoding="utf-8") as _of:
            json.dump(overlay_config, _of, indent=2)
    except Exception as e:
        print("Failed to save overlay config:", e)

def camera_capture_loop():
    global camera_frame, camera_running
    cap = cv2.VideoCapture(0)  # /dev/video0
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)
    while camera_running:
        ret, frame = cap.read()
        if ret:
            # Draw grab-zone overlay
            if overlay_config["enabled"]:
                x = overlay_config["x"]
                y = overlay_config["y"]
                w = overlay_config["width"]
                h = overlay_config["height"]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 165, 255), 2)
                cv2.putText(frame, "GRAB ZONE", (x + 5, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
            ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
            if ret:
                with camera_lock:
                    camera_frame = jpeg.tobytes()
        else:
            time.sleep(0.1)
    cap.release()
    with camera_lock:
        camera_frame = None

def start_camera():
    global camera_running, camera_thread
    if camera_running:
        return
    camera_running = True
    camera_thread = threading.Thread(target=camera_capture_loop, daemon=True)
    camera_thread.start()

def stop_camera():
    global camera_running
    camera_running = False

@app.route("/api/camera/start")
def camera_start():
    start_camera()
    return jsonify({"msg": "Camera started"})

@app.route("/api/camera/stop")
def camera_stop():
    stop_camera()
    return jsonify({"msg": "Camera stopped"})

@app.route("/api/camera/feed")
def camera_feed():
    def generate():
        while True:
            with camera_lock:
                if camera_frame is None:
                    time.sleep(0.05)
                    continue
                frame = camera_frame
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.05)
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/api/overlay")
def get_overlay():
    """Return current grab-zone overlay config."""
    return jsonify(overlay_config)

@app.route("/api/overlay/set")
def set_overlay():
    """Set overlay params: ?x=220&y=165&width=200&height=150&enabled=true"""
    for key in ("x", "y", "width", "height"):
        if key in request.args:
            overlay_config[key] = int(request.args[key])
    if "enabled" in request.args:
        overlay_config["enabled"] = request.args["enabled"].lower() == "true"
    _save_overlay()
    return jsonify(overlay_config)

# ---- Flask App ----

@app.route("/")
def index():
    return '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no,maximum-scale=1">
<title>Arm 3D Control</title>
<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"
  }
}
</script>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { font-family:sans-serif; background:#1a1a2e; color:#eee; padding:6px; touch-action:none; overflow:hidden; height:100dvh; user-select:none; display:flex; flex-direction:column; }
h1 { text-align:center; font-size:14px; margin:3px 0; color:#e94560; flex-shrink:0; }

/* Status bar */
#status { text-align:center; font-size:10px; color:#888; flex-shrink:0; margin-bottom:4px; }
.badge { display:inline-block; background:#16213e; padding:2px 5px; border-radius:3px; margin:1px; font-size:10px; }

/* Joint selector */
.selector { display:flex; gap:4px; justify-content:center; flex-shrink:0; margin-bottom:4px; }
.sel-btn { flex:1; max-width:52px; padding:6px 0; border:none; border-radius:5px; font-size:11px; font-weight:bold; cursor:pointer; background:#16213e; color:#888; border:2px solid transparent; -webkit-tap-highlight-color:transparent; line-height:1.2; }
.sel-btn small { font-size:8px; display:block; }
.sel-btn.active { background:#0f3460; color:#fff; border-color:#e94560; }

/* Slider area */
.slider-area { background:#16213e; border-radius:8px; padding:8px 10px; flex-shrink:0; margin-bottom:4px; }
.slider-header { display:flex; justify-content:space-between; align-items:center; margin-bottom:4px; }
.slider-title { font-size:13px; font-weight:bold; color:#e94560; }
.slider-value { text-align:right; font-size:15px; font-weight:bold; color:#fff; }
.slider-sub { font-size:10px; color:#888; text-align:right; margin-top:-1px; }
input[type=range] { -webkit-appearance:none; appearance:none; width:100%; height:6px; border-radius:3px; background:#0f3460; outline:none; margin:4px 0; touch-action:none; }
input[type=range]::-webkit-slider-thumb { -webkit-appearance:none; appearance:none; width:22px; height:22px; border-radius:50%; background:#e94560; cursor:pointer; border:2px solid #fff; }
input[type=range]::-moz-range-thumb { width:22px; height:22px; border-radius:50%; background:#e94560; cursor:pointer; border:2px solid #fff; }
.fine-row { display:flex; gap:4px; margin-top:4px; }
.fine-btn { flex:1; padding:5px 0; border:none; border-radius:5px; font-size:12px; font-weight:bold; cursor:pointer; background:#0f3460; color:#eee; -webkit-tap-highlight-color:transparent; min-height:32px; }

/* Camera view */
#camera-wrap { width:100%; height:0; overflow:hidden; border-radius:6px; border:1px solid #0f3460; background:#0a0a1a; transition:height 0.3s; flex-shrink:0; }
#camera-wrap.open { height:140px; }
#camera-wrap img { width:100%; height:100%; object-fit:contain; display:block; }

/* Actions */
.actions { display:flex; gap:4px; flex-shrink:0; margin-bottom:4px; }
.action-btn { flex:1; padding:8px 0; border:none; border-radius:6px; font-size:12px; font-weight:bold; cursor:pointer; -webkit-tap-highlight-color:transparent; min-height:34px; }
.patrol-btn { background:#533483; color:#fff; }
.clean-btn { background:#1a6b3c; color:#fff; }
.grab-btn { background:#e94560; color:#fff; }
.drop-btn { background:#d4692c; color:#fff; }
.stop-btn { background-color:#555; color:#eee; }
.cam-btn { background:#0f3460; color:#eee; }
.cam-btn.active { background:#e94560; }
.action-btn:disabled { opacity:0.4; }

/* Grab-zone hint */
.overlay-hint { text-align:center; font-size:10px; color:#aaa; flex-shrink:0; margin-bottom:3px; height:0; overflow:hidden; transition:height 0.3s; }
.overlay-hint.open { height:18px; }
.overlay-hint .dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:#e94560; margin-right:4px; vertical-align:middle; }

/* 3D viewport */
#canvas-wrap { flex:1; min-height:0; position:relative; border-radius:6px; overflow:hidden; border:1px solid #0f3460; background:#0a0a1a; }
#canvas-wrap canvas { display:block; width:100% !important; height:100% !important; }

/* Loading overlay */
#loading { position:absolute; top:0; left:0; right:0; bottom:0; display:flex; align-items:center; justify-content:center; background:rgba(10,10,26,0.9); color:#888; font-size:12px; z-index:10; }
#loading.hidden { display:none; }

/* 3D toggle */
#toggle3d { position:absolute; top:6px; right:6px; z-index:5; background:#16213e; color:#888; border:none; border-radius:4px; padding:4px 8px; font-size:10px; cursor:pointer; }
</style>
</head>
<body>
<h1>STM Arm 3D Control</h1>
<div id="status">Connecting...</div>

<div id="camera-wrap"><img id="cameraImg" src="" alt="Camera"></div>
<div class="overlay-hint" id="overlayHint"><span class="dot"></span>将目标放入橙色方框后执行夹取</div>

<!-- Joint Selector -->
<div class="selector" id="selector">
  <button class="sel-btn" data-jid="1">ID1<small>Base</small></button>
  <button class="sel-btn" data-jid="2">ID2<small>Shld</small></button>
  <button class="sel-btn" data-jid="3">ID3<small>Elbow</small></button>
  <button class="sel-btn" data-jid="4">ID4<small>Wrist</small></button>
  <button class="sel-btn" data-jid="5">ID5<small>Rot</small></button>
  <button class="sel-btn" data-jid="6">ID6<small>Claw</small></button>
</div>

<!-- Slider -->
<div class="slider-area">
  <div class="slider-header">
    <span class="slider-title" id="sliderTitle">Select a joint</span>
    <div>
      <div class="slider-value" id="sliderVal">0</div>
      <div class="slider-sub" id="sliderDeg">0.0&deg;</div>
    </div>
  </div>
  <input type="range" id="slider" min="0" max="4095" value="2048" disabled>
  <div class="fine-row">
    <button class="fine-btn" id="fineMinus">&minus;10</button>
    <button class="fine-btn" id="finePlus">+10</button>
  </div>
</div>

<!-- Actions -->
<div class="actions">
  <button class="action-btn patrol-btn" id="btnPatrol">巡检</button>
  <button class="action-btn clean-btn" id="btnClean">清洁</button>
  <button class="action-btn grab-btn" id="btnGrab">夹取</button>
  <button class="action-btn drop-btn" id="btnDrop">丢弃</button>
  <button class="action-btn stop-btn" id="btnStop">停止</button>
  <button class="action-btn cam-btn" id="btnCam">CAM</button>
</div>

<!-- 3D Viewport -->
<div id="canvas-wrap">
  <div id="loading">Loading 3D...</div>
  <button id="toggle3d">Hide</button>
</div>

<script type="module">
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// ============================================================
// Calibration constants (same as arm_kinematics.py)
// ============================================================
const LIMITS = {1:{min:134,max:3989},2:{min:1150,max:3100},3:{min:362,max:3669},4:{min:725,max:3360},5:{min:0,max:4095},6:{min:1421,max:2138}};
const ZERO = {1:3067,2:1008,3:2050,4:2047,5:4049,6:1750};
const DIR = {1:1,2:1,3:-1,4:1,5:1,6:1};
const NAMES = {1:"Base",2:"Shld",3:"Elbow",4:"Wrist",5:"Rot",6:"Claw"};
const L1=10.6, L2=9.0, L3=17.5, BASE_H=7.0;
const DEG_PER_STEP = 360.0 / 4096.0;

// ============================================================
// FK Computation (ported from arm_kinematics.py)
// ============================================================
function computeArmPoints(servos) {
  const t1 = DIR[1] * (servos[1] - ZERO[1]) * DEG_PER_STEP * Math.PI / 180;
  const t2 = DIR[2] * (servos[2] - ZERO[2]) * DEG_PER_STEP * Math.PI / 180;
  const t3 = DIR[3] * (servos[3] - ZERO[3]) * DEG_PER_STEP * Math.PI / 180;
  const t4 = DIR[4] * (servos[4] - ZERO[4]) * DEG_PER_STEP * Math.PI / 180;
  // Points in arm plane
  const pts = [
    [0, 0, 0],
    [0, 0, BASE_H],
    [L1*Math.cos(t2), 0, BASE_H + L1*Math.sin(t2)],
    [L1*Math.cos(t2)+L2*Math.cos(t2+t3), 0, BASE_H + L1*Math.sin(t2)+L2*Math.sin(t2+t3)],
  ];
  const ex = pts[3][0] + L3*Math.cos(t2+t3+t4);
  const ez = pts[3][2] + L3*Math.sin(t2+t3+t4);
  pts.push([ex, 0, ez]);
  // Rotate around Z by t1
  const ct = Math.cos(t1), st = Math.sin(t1);
  return pts.map(p => [p[0]*ct-p[1]*st, p[0]*st+p[1]*ct, p[2]]);
}

function getDisplayAngles(servos) {
  const a = {};
  for (let jid = 1; jid <= 4; jid++) {
    a[jid] = DIR[jid] * (servos[jid] - ZERO[jid]) * DEG_PER_STEP;
  }
  return a;
}

// ============================================================
// 3D Scene Setup
// ============================================================
const wrap = document.getElementById("canvas-wrap");
const container = document.createElement("div");
container.style.width = "100%";
container.style.height = "100%";
wrap.insertBefore(container, wrap.firstChild);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0a0a1a);

const camera = new THREE.PerspectiveCamera(45, container.clientWidth/container.clientHeight, 0.1, 200);
camera.position.set(30, 20, 40);
camera.lookAt(0, 15, 0);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(container.clientWidth, container.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
container.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 15, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.1;
controls.update();

// Lighting
const ambLight = new THREE.AmbientLight(0x404060, 0.6);
scene.add(ambLight);
const dirLight = new THREE.DirectionalLight(0xffffff, 1.2);
dirLight.position.set(20, 40, 30);
scene.add(dirLight);
const dirLight2 = new THREE.DirectionalLight(0x8888ff, 0.4);
dirLight2.position.set(-20, 10, -30);
scene.add(dirLight2);

// Ground grid
const gridHelper = new THREE.GridHelper(80, 16, 0x0f3460, 0x0f3460);
gridHelper.position.y = -0.1;
scene.add(gridHelper);

// Axis labels - just draw small colored spheres at origin
const originSphere = new THREE.Mesh(
  new THREE.SphereGeometry(0.5, 8, 8),
  new THREE.MeshBasicMaterial({ color: 0xffffff })
);
scene.add(originSphere);

// ============================================================
// Arm mesh group
// ============================================================
let armGroup = new THREE.Group();
scene.add(armGroup);

const JOINT_COLORS = [0xe74c3c, 0xe67e22, 0xf1c40f, 0x2ecc71, 0x3498db, 0x9b59b6];
const SEG_COLOR = 0x4a6fa5;

function buildArm(pts) {
  armGroup.clear();

  // Joint spheres
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    const radius = i === 0 ? 1.0 : (i === pts.length-1 ? 0.6 : 0.8);
    const mesh = new THREE.Mesh(
      new THREE.SphereGeometry(radius, 12, 12),
      new THREE.MeshStandardMaterial({ color: JOINT_COLORS[i] || 0xffffff, roughness: 0.3, metalness: 0.1 })
    );
    mesh.position.set(p[0], p[2], p[1]);
    armGroup.add(mesh);
  }

  // Connecting cylinders
  for (let i = 0; i < pts.length - 1; i++) {
    const a = new THREE.Vector3(pts[i][0], pts[i][2], pts[i][1]);
    const b = new THREE.Vector3(pts[i+1][0], pts[i+1][2], pts[i+1][1]);
    const dir = new THREE.Vector3().copy(b).sub(a);
    const len = dir.length();
    if (len < 0.01) continue;
    dir.normalize();
    const mid = new THREE.Vector3().copy(a).add(b).multiplyScalar(0.5);
    const cyl = new THREE.Mesh(
      new THREE.CylinderGeometry(0.35, 0.35, len, 8),
      new THREE.MeshStandardMaterial({ color: SEG_COLOR, roughness: 0.4, metalness: 0.2 })
    );
    cyl.position.copy(mid);
    // Orient cylinder from Y to dir
    const up = new THREE.Vector3(0, 1, 0);
    const quat = new THREE.Quaternion().setFromUnitVectors(up, dir);
    cyl.quaternion.copy(quat);
    armGroup.add(cyl);

    // Thicker segment for the arm (visual highlight)
    if (i >= 1 && i <= 3) {
      const thick = new THREE.Mesh(
        new THREE.CylinderGeometry(0.6, 0.6, len, 8),
        new THREE.MeshStandardMaterial({ color: 0x5a7fb5, roughness: 0.5, metalness: 0.1, transparent: true, opacity: 0.4 })
      );
      thick.position.copy(mid);
      thick.quaternion.copy(quat);
      armGroup.add(thick);
    }
  }

  // Claw indicator (small cone at end)
  if (pts.length >= 5) {
    const end = pts[pts.length-1];
    const prev = pts[pts.length-2];
    const d = [end[0]-prev[0], end[1]-prev[1], end[2]-prev[2]];
    const len = Math.sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
    if (len > 0.01) {
      const cone = new THREE.Mesh(
        new THREE.ConeGeometry(0.8, 1.5, 6),
        new THREE.MeshStandardMaterial({ color: 0xe94560, roughness: 0.3 })
      );
      cone.position.set(end[0], end[2], end[1]);
      // Offset cone tip along direction
      const dn = [d[0]/len, d[1]/len, d[2]/len];
      cone.position.x += dn[0] * 1.0;
      cone.position.y += dn[2] * 1.0;
      cone.position.z += dn[1] * 1.0;
      const up = new THREE.Vector3(0, 1, 0);
      const quat = new THREE.Quaternion().setFromUnitVectors(up, new THREE.Vector3(dn[0], dn[2], dn[1]));
      cone.quaternion.copy(quat);
      armGroup.add(cone);
    }
  }
}

// ============================================================
// Servo/UI state
// ============================================================
let servos = {1:2048,2:2048,3:2048,4:2048,5:2048,6:2048};
let selectedJid = null;
let isMoving = false;
let sendTimer = null;

function servoToAngle(jid, pos) {
  return DIR[jid] * (pos - ZERO[jid]) * DEG_PER_STEP;
}

function updateStatus(data) {
  var html = "";
  if (data.servos) {
    servos = {};
    for (var k in data.servos) {
      var v = data.servos[k];
      servos[k] = v;
      var ang = servoToAngle(parseInt(k), v);
      html += '<span class=badge>' + (NAMES[k]||k) + '=' + v + ' (' + ang.toFixed(1) + '&deg;)</span>';
    }
  }
  if (data.msg) html += ' <span style=color:#e94560>' + data.msg + '</span>';
  document.getElementById("status").innerHTML = html;

  // Update button states based on saved poses
  var btnClean = document.getElementById("btnClean");
  var btnGrab = document.getElementById("btnGrab");
  var btnDrop = document.getElementById("btnDrop");
  if (data.poses) {
    btnClean.disabled = !data.poses.clean;
    btnGrab.disabled = !data.poses.grab;
    btnDrop.disabled = !data.poses.drop;
  }

  update3D();
}

function update3D() {
  const pts = computeArmPoints(servos);
  buildArm(pts);
}

function fetchApi(path) {
  return fetch("/api/" + path).then(function(r){ return r.json(); });
}

function sendSlider(jid, pos) {
  if (isMoving) return;
  isMoving = true;
  fetchApi("set_servo/" + jid + "/" + pos).then(function(d){
    isMoving = false;
    servos[jid] = parseInt(pos);
    updateStatus(d);
  }).catch(function(){ isMoving = false; });
}

function debouncedSend(jid, pos) {
  if (sendTimer) clearTimeout(sendTimer);
  sendTimer = setTimeout(function(){ sendSlider(jid, pos); }, 30);
}

// ============================================================
// UI Event Binding
// ============================================================

// Joint selector
document.querySelectorAll(".sel-btn").forEach(function(btn){
  btn.addEventListener("click", function(){
    document.querySelectorAll(".sel-btn").forEach(function(b){ b.classList.remove("active"); });
    btn.classList.add("active");
    selectedJid = parseInt(btn.dataset.jid);
    var lim = LIMITS[selectedJid];
    var sl = document.getElementById("slider");
    sl.min = lim.min;
    sl.max = lim.max;
    sl.disabled = false;
    document.getElementById("sliderTitle").textContent = "ID" + selectedJid + " " + NAMES[selectedJid];
    fetchApi("status").then(function(d){
      if (d.servos && d.servos[selectedJid] !== undefined) {
        var pos = d.servos[selectedJid];
        sl.value = pos;
        servos[selectedJid] = pos;
        updateDisplay(pos);
      }
      updateStatus(d);
    });
  });
});

function updateDisplay(pos) {
  pos = parseInt(pos);
  document.getElementById("sliderVal").textContent = pos;
  if (selectedJid) {
    var ang = servoToAngle(selectedJid, pos);
    document.getElementById("sliderDeg").textContent = ang.toFixed(1) + "&deg;";
  }
  servos[selectedJid] = pos;
  update3D();
}

// Slider
var slider = document.getElementById("slider");
slider.addEventListener("input", function(){
  var pos = parseInt(this.value);
  updateDisplay(pos);
  if (selectedJid) debouncedSend(selectedJid, pos);
});

// Fine buttons
document.getElementById("fineMinus").addEventListener("click", function(){
  if (!selectedJid) return;
  var sl = document.getElementById("slider");
  var pos = parseInt(sl.value) - 10;
  var lim = LIMITS[selectedJid];
  if (pos < lim.min) pos = lim.min;
  sl.value = pos;
  updateDisplay(pos);
  sendSlider(selectedJid, pos);
});
document.getElementById("finePlus").addEventListener("click", function(){
  if (!selectedJid) return;
  var sl = document.getElementById("slider");
  var pos = parseInt(sl.value) + 10;
  var lim = LIMITS[selectedJid];
  if (pos > lim.max) pos = lim.max;
  sl.value = pos;
  updateDisplay(pos);
  sendSlider(selectedJid, pos);
});

// Patrol
document.getElementById("btnPatrol").addEventListener("click", function(){
  fetchApi("patrol").then(function(d){ updateStatus(d); });
});

// Clean
document.getElementById("btnClean").addEventListener("click", function(){
  var btn = this;
  btn.disabled = true;
  btn.textContent = "执行中...";
  var timer = setTimeout(function(){
    btn.disabled = false;
    btn.textContent = "清洁";
  }, 10000);
  fetchApi("clean").then(function(d){
    clearTimeout(timer);
    btn.disabled = false;
    btn.textContent = "清洁";
    updateStatus(d);
  }).catch(function(){
    clearTimeout(timer);
    btn.disabled = false;
    btn.textContent = "清洁";
  });
});

// Grab
document.getElementById("btnGrab").addEventListener("click", function(){
  fetchApi("grab").then(function(d){
    updateStatus(d);
  });
});

// Drop
document.getElementById("btnDrop").addEventListener("click", function(){
  fetchApi("drop").then(function(d){
    updateStatus(d);
  });
});

// Stop
document.getElementById("btnStop").addEventListener("click", function(){
  fetchApi("stop").then(function(d){ updateStatus(d); });
});

// Camera toggle
var cameraOn = false;
document.getElementById("btnCam").addEventListener("click", function(){
  cameraOn = !cameraOn;
  var cw = document.getElementById("camera-wrap");
  var img = document.getElementById("cameraImg");
  var hint = document.getElementById("overlayHint");
  if (cameraOn) {
    this.textContent = "CAM ON";
    this.classList.add("active");
    cw.classList.add("open");
    hint.classList.add("open");
    fetchApi("camera/start");
    img.src = "/api/camera/feed?" + Date.now();
  } else {
    this.textContent = "CAM";
    this.classList.remove("active");
    cw.classList.remove("open");
    hint.classList.remove("open");
    img.src = "";
    fetchApi("camera/stop");
  }
});

// Toggle 3D
document.getElementById("toggle3d").addEventListener("click", function(){
  var w = document.getElementById("canvas-wrap");
  if (w.style.display === "none") {
    w.style.display = "block";
    this.textContent = "Hide";
  } else {
    w.style.display = "none";
    this.textContent = "Show 3D";
  }
});

// ============================================================
// Resize handler
// ============================================================
function resizeRenderer() {
  const w = container.clientWidth;
  const h = container.clientHeight;
  if (w > 0 && h > 0) {
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  }
}

window.addEventListener("resize", resizeRenderer);
new ResizeObserver(resizeRenderer).observe(container);

// ============================================================
// Animation loop
// ============================================================
function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}
animate();

// Hide loading
document.getElementById("loading").classList.add("hidden");

// Initial status + 3D
fetchApi("status").then(function(d){ updateStatus(d); });

</script>
</body>
</html>'''

@app.route("/api/<path:cmd>")
def api(cmd):
    global current_servos
    parts = cmd.split("/")
    msg = ""

    if cmd == "status":
        read_positions()
        # Include saved poses info
        pose_status = {}
        for k in ["clean", "grab", "drop"]:
            pose_status[k] = k in SAVED_POSES
        return jsonify({"servos": current_servos, "poses": pose_status})

    elif cmd == "patrol":
        print("  Moving to Patrol (home)...")
        home_pos = CONFIG["home_positions"]
        for sid, sp in home_pos.items():
            jid = int(sid)
            if jid == 6:  # skip claw — manual control only
                continue
            if jid == 5:
                pkt.write1ByteTxRx(jid, 33, 0)
                time.sleep(0.02)
            # ID4 moves slowly to avoid collision with surroundings
            jid_speed = 80 if jid == 4 else 300
            pkt.WritePosEx(jid, sp, jid_speed, 30)
            time.sleep(0.05)
        time.sleep(2)
        read_positions()
        msg = "Patrol"

    elif cmd == "clean":
        if "clean" not in SAVED_POSES:
            msg = "No Clean pose saved! Run setup_poses.py first"
            print("  " + msg)
        else:
            print("  Moving to Clean mode...")
            clean_pose = dict(SAVED_POSES["clean"])
            clean_pose.pop("6", None)  # don't touch claw
            move_to_pose(clean_pose, 300, 30, per_joint_speed={4: 80})
            time.sleep(2)
            read_positions()
            msg = "Clean"

    elif cmd == "drop":
        if "drop" not in SAVED_POSES:
            msg = "No Drop pose saved! Run setup_poses.py first"
            print("  " + msg)
        else:
            print("  Drop sequence: patrol -> drop (open claw, 3s) -> clean")
            home_pos = CONFIG["home_positions"]

            # 1. Move to patrol pose (no claw) — ID4 slow, wait for completion
            patrol_pose = {}
            for k, v in home_pos.items():
                if int(k) != 6:
                    patrol_pose[k] = v
            move_to_pose(patrol_pose, 300, 30, per_joint_speed={4: 80})
            wait_servos_done([1, 2, 3, 4, 5])

            # 2. Move to drop pose, wait for completion, THEN open claw
            drop_pose = dict(SAVED_POSES["drop"])
            drop_pose.pop("6", None)
            move_to_pose(drop_pose, 300, 30)
            wait_servos_done([1, 2, 3, 4, 5])
            # Open claw to max (after reaching drop pose, not during motion)
            print("  Reached drop pose, opening claw...")
            pkt.WritePosEx(6, 2138, 300, 30)
            time.sleep(0.5)
            wait_servos_done([6])
            print("  Claw open, pausing 3s...")
            time.sleep(3)

            # 3. Move to clean pose (no claw) — ID4 slow, wait for completion
            clean_pose = dict(SAVED_POSES["clean"])
            clean_pose.pop("6", None)
            move_to_pose(clean_pose, 300, 30, per_joint_speed={4: 80})
            wait_servos_done([1, 2, 3, 4, 5])

            time.sleep(1.5)
            read_positions()
            msg = "Drop"

    elif cmd == "grab":
        if "grab" not in SAVED_POSES:
            msg = "No Grab pose saved! Run setup_poses.py first"
            print("  " + msg)
        else:
            try:
                # Move arm to grab position (claw not touched — manual only)
                print("  Moving to grab position...")
                grab_pose = dict(SAVED_POSES["grab"])
                grab_pose.pop("6", None)
                move_to_pose(grab_pose, 300, 30)
                time.sleep(1.5)
                read_positions()
                msg = "At grab position. Use ID6 slider to close claw"
            except Exception as e:
                print("  Grab error: %s" % e)
                msg = "Grab error"

    elif cmd == "stop":
        for sid in [1,2,3,4,5,6]:
            pkt.write1ByteTxRx(sid, 40, 0)
        msg = "STOP"

    elif parts[0] == "set_servo" and len(parts) >= 3:
        try:
            jid = int(parts[1])
            pos = int(parts[2])
            if 1 <= jid <= 6:
                pos = max(0, min(4095, pos))
                pkt.WritePosEx(jid, pos, 500, 40)
                time.sleep(0.02)
                read_positions()
                msg = f"ID{jid}={pos}"
        except:
            msg = "set_servo error"
    elif len(parts) >= 2:
        if parts[0] == "jnt" and len(parts) >= 3:
            jid = int(parts[1])
            if 1 <= jid <= 6:
                read_positions()
                cur = current_servos.get(str(jid), 2048)
                delta = STEP if parts[2] == "+" else -STEP
                # Claw direction: + = close? Actually we defined Z=close in keyboard
                # For web, + = direction that makes physical sense
                target = max(0, min(4095, cur + delta))
                pkt.WritePosEx(jid, target, 500, 40)
                read_positions()
                msg = f"ID{jid} {'+' if delta>0 else '-'}{STEP}"
        elif parts[0] == "cart":
            read_positions()
            from arm_kinematics import fk, ik_search
            try:
                a = {int(k): _servo_to_angle(int(k), v) for k,v in current_servos.items() if k in ["1","2","3","4"]}
                cx, cy, cz = fk({1:a[1],2:a[2],3:a[3],4:a[4]})
                step_cm = 1.0
                nx, ny, nz = cx, cy, cz
                if parts[1] == "x+": nx += step_cm
                elif parts[1] == "x-": nx -= step_cm
                elif parts[1] == "y+": ny += step_cm
                elif parts[1] == "y-": ny -= step_cm
                elif parts[1] == "z+": nz += step_cm
                elif parts[1] == "z-": nz -= step_cm
                res = ik_search(nx, ny, nz)
                if res:
                    for jid, d in res["servos"].items():
                        pkt.WritePosEx(jid, d["servo"], 500, 40)
                        time.sleep(0.02)
                    read_positions()
                    msg = f"(%.1f,%.1f,%.1f)" % (nx, ny, nz)
                else:
                    msg = "Unreachable"
            except Exception as e:
                msg = str(e)

    return jsonify({"servos": current_servos, "msg": msg})

def _servo_to_angle(jid, servo):
    ZERO = {1:3067,2:1008,3:2050,4:2047,5:4070,6:1750}
    DIR = {1:1,2:1,3:-1,4:1,5:1,6:1}
    DEG = 360/4096
    return DIR.get(jid,1) * (servo - ZERO.get(jid,0)) * DEG

if __name__ == "__main__":
    import socket
    hostname = socket.gethostname()
    ip = socket.gethostbyname(hostname + ".local")
    print()
    print("  Phone control: http://" + ip + ":5000")
    print("  (Phone and PC must be on same WiFi)")
    print()
    app.run(host="0.0.0.0", port=5000, debug=False)
