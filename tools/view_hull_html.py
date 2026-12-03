"""
Standalone offline WebGL 360-degree HTML viewer for Visual Hull outputs from tools/mask_hull.py.

Reads:
  --hull_dir     Folder produced by tools/mask_hull.py (stats.json, hull_<name>.ply, hull_consistency.ply)
  --table_plane  Optional table_plane.json (from kuro/teatime_napkin: plane_normal, plane_d)
  --support      Optional support.json (from S3_label: table.normal, table.d, meters_per_unit)
  --mpu          Meters per COLMAP unit (default: from support.json or 0.247)
  --gs_ply       Optional repeatable NAME=PATH to overlay object 3DGS Gaussians (SH DC colors)
                 and compute % Gaussians outside hull (> 0.5 cm).
  --out          Output standalone HTML file path.

Example:
  python tools/view_hull_html.py ^
    --hull_dir outputs/LERF/ours/teatime_napkin/hull_eval ^
    --table_plane outputs/LERF/ours/teatime_napkin/table_plane.json ^
    --gs_ply napkin=outputs/LERF/ours/teatime_napkin/step8_removal_virtual_cam/2_object_removal/removed_object_id44.ply ^
    --out outputs/LERF/ours/teatime_napkin/hull_eval/hull_viewer_360.html
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

C0 = 0.28209479177387814


def read_ply(path: Path):
    with open(path, "rb") as f:
        props, n = [], 0
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            t = line.split()
            if t[:2] == ["element", "vertex"]:
                n = int(t[2])
            elif t[:1] == ["property"]:
                props.append((t[2], t[1]))
            if line == "end_header":
                break
        tmap = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4"}
        dt = np.dtype([(name, tmap[ty]) for name, ty in props])
        return np.frombuffer(f.read(n * dt.itemsize), dt, count=n)


def extract_xyz_rgb(arr):
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)
    names = arr.dtype.names
    if "red" in names and "green" in names and "blue" in names:
        rgb = np.stack([arr["red"], arr["green"], arr["blue"]], 1).astype(np.uint8)
    elif "f_dc_0" in names:
        c = np.stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]], 1).astype(np.float64)
        rgb = np.clip((0.5 + C0 * c) * 255.0, 0, 255).astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 200, dtype=np.uint8)
    return xyz, rgb


def get_table_frame(table_plane_path, support_path, mpu_arg):
    mpu = float(mpu_arg)
    if support_path and Path(support_path).exists():
        sup = json.loads(Path(support_path).read_text(encoding="utf-8"))
        n = np.array(sup["table"]["normal"], np.float64)
        d = float(sup["table"]["d"])
        mpu = float(sup.get("meters_per_unit", mpu))
    elif table_plane_path and Path(table_plane_path).exists():
        tp = json.loads(Path(table_plane_path).read_text(encoding="utf-8"))
        n = np.array(tp["plane_normal"], np.float64)
        d = float(tp["plane_d"])
    else:
        return None, None, mpu * 100.0
    n_norm = np.linalg.norm(n)
    n = n / n_norm
    d = d / n_norm
    b0 = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, b0)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    p0 = -d * n
    R = np.stack([e1, e2, n], 0)
    return p0, R, mpu * 100.0


def orient_up_if_needed(p0, R, all_pts):
    if p0 is None or len(all_pts) == 0:
        return p0, R
    z_vals = ((all_pts - p0) @ R[2])
    if float(np.median(z_vals)) < 0.0:
        R = R.copy()
        R[2] = -R[2]
        R[1] = -R[1]
    return p0, R


def to_cm(xyz, p0, R, cm):
    if p0 is None:
        return xyz * cm
    return ((xyz - p0) @ R.T) * cm


def subsample(xyz, rgb, max_n, seed=0):
    if len(xyz) <= max_n:
        return xyz, rgb
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(xyz), max_n, replace=False)
    return xyz[idx], rgb[idx]


def b64_f32(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode("ascii")


def b64_u8(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode("ascii")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Safe-GS Hull 360 Viewer</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #10131a; color: #e6ebf5; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; overflow: hidden; display: flex; height: 100vh; }
  #sidebar { width: 320px; background: #171b26; border-right: 1px solid #262c3d; padding: 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; font-size: 13px; }
  h1 { font-size: 15px; font-weight: 600; color: #7cc4ff; }
  .sec { background: #1d2230; border: 1px solid #2a3144; border-radius: 8px; padding: 10px; display: flex; flex-direction: column; gap: 8px; }
  .sec-title { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #8c98b3; font-weight: 600; }
  select, button { background: #10131a; color: #e6ebf5; border: 1px solid #323a52; border-radius: 6px; padding: 6px 8px; font-size: 13px; cursor: pointer; }
  select:hover, button:hover { border-color: #7cc4ff; }
  label.chk { display: flex; align-items: center; gap: 8px; cursor: pointer; user-select: none; }
  label.sld { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  input[type=range] { width: 130px; }
  .kv { display: flex; justify-content: space-between; border-bottom: 1px solid #262c3d; padding: 3px 0; font-size: 12px; }
  .kv span:first-child { color: #96a2bd; }
  .kv span:last-child { font-family: ui-monospace, Consolas, monospace; color: #e6ebf5; }
  .warn { color: #ff8c69 !important; font-weight: 600; }
  .ok { color: #6ee7b7 !important; font-weight: 600; }
  #canvas-wrap { flex: 1; position: relative; }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; }
  canvas:active { cursor: grabbing; }
  #hud { position: absolute; bottom: 12px; left: 12px; background: rgba(16,19,26,0.78); padding: 6px 10px; border-radius: 6px; font-size: 12px; color: #a7b4cf; pointer-events: none; }
  .legend { display: flex; flex-wrap: wrap; gap: 8px; font-size: 11px; color: #b7c2d9; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
</style>
</head>
<body>
<div id="sidebar">
  <h1>Safe-GS Visual Hull 360°</h1>
  <div class="sec">
    <div class="sec-title">Object</div>
    <select id="objSel"></select>
    <div style="display:flex; gap:6px;">
      <button id="btnReset" style="flex:1;">Reset View (R)</button>
      <button id="btnTop" style="flex:1;">Top View</button>
    </div>
  </div>
  <div class="sec">
    <div class="sec-title">Layers</div>
    <label class="chk"><input type="checkbox" id="chkHull" checked/> Hull voxels (solid)</label>
    <label class="chk"><input type="checkbox" id="chkUnc"/> Uncertain / consistency (0.5..ratio)</label>
    <label class="chk"><input type="checkbox" id="chkGs" checked/> 3DGS Gaussians (if loaded)</label>
    <label class="chk"><input type="checkbox" id="chkMesh"/> Watertight Mesh wireframe</label>
    <label class="chk"><input type="checkbox" id="chkCuacd" checked/> CuACD Convex Parts (wireframe)</label>
    <label class="chk"><input type="checkbox" id="chkTable" checked/> Table plane (z = 0 cm)</label>
    <label class="chk"><input type="checkbox" id="chkClip"/> Highlight hull below table (z &lt; 0)</label>
    <label class="sld"><span>Point size</span><input type="range" id="ptSize" min="1" max="10" step="0.5" value="3.5"/></label>
  </div>
  <div class="sec">
    <div class="sec-title">Stats &amp; Gap Metrics</div>
    <div id="statsBox"></div>
  </div>
  <div class="sec">
    <div class="sec-title">Legend</div>
    <div class="legend">
      <span><i class="dot" style="background:#53c2ff"></i>Hull</span>
      <span><i class="dot" style="background:#ff4b4b"></i>Below table (z&lt;0)</span>
      <span><i class="dot" style="background:#4682ff"></i>Uncertain 0.5</span>
      <span><i class="dot" style="background:#f59e0b"></i>3DGS</span>
    </div>
  </div>
</div>
<div id="canvas-wrap">
  <canvas id="glc"></canvas>
  <div id="hud">Left drag: Orbit 360° | Right drag / Shift+Drag: Pan | Scroll: Zoom | R: Reset</div>
</div>
<script>
const DATA = __DATA_JSON__;

function b64ToF32(b64) {
  const bin = atob(b64), len = bin.length, bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}
function b64ToU8(b64) {
  const bin = atob(b64), len = bin.length, bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

const canvas = document.getElementById("glc");
const gl = canvas.getContext("webgl", { antialias: true });
const vsSrc = `
  attribute vec3 aPos;
  attribute vec3 aCol;
  uniform mat4 uMVP;
  uniform float uSize;
  varying vec3 vCol;
  void main() {
    gl_Position = uMVP * vec4(aPos, 1.0);
    gl_PointSize = uSize;
    vCol = aCol;
  }
`;
const fsSrc = `
  precision mediump float;
  varying vec3 vCol;
  void main() {
    gl_FragColor = vec4(vCol, 1.0);
  }
`;
function compile(type, src) {
  const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw gl.getShaderInfoLog(s);
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
gl.linkProgram(prog);
gl.useProgram(prog);
const aPos = gl.getAttribLocation(prog, "aPos");
const aCol = gl.getAttribLocation(prog, "aCol");
const uMVP = gl.getUniformLocation(prog, "uMVP");
const uSize = gl.getUniformLocation(prog, "uSize");

function makeBuf(posF32, colU8) {
  const pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, posF32, gl.STATIC_DRAW);
  const cb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, cb); gl.bufferData(gl.ARRAY_BUFFER, colU8, gl.STATIC_DRAW);
  return { pb, cb, n: posF32.length / 3 };
}

function buildTableGrid(cx, cy, radius) {
  const pos = [], col = [];
  const step = 5.0; // 5 cm grid
  const r = Math.max(20, Math.ceil(radius / step) * step);
  const x0 = Math.floor((cx - r) / step) * step, x1 = Math.ceil((cx + r) / step) * step;
  const y0 = Math.floor((cy - r) / step) * step, y1 = Math.ceil((cy + r) / step) * step;
  for (let x = x0; x <= x1; x += step) {
    pos.push(x, y0, 0, x, y1, 0);
    const c = (Math.abs(x) < 1e-3) ? [90, 120, 170] : [45, 55, 75];
    col.push(...c, ...c);
  }
  for (let y = y0; y <= y1; y += step) {
    pos.push(x0, y, 0, x1, y, 0);
    const c = (Math.abs(y) < 1e-3) ? [90, 120, 170] : [45, 55, 75];
    col.push(...c, ...c);
  }
  // XYZ axes (10 cm) at origin
  pos.push(cx, cy, 0, cx + 10, cy, 0,  cx, cy, 0, cx, cy + 10, 0,  cx, cy, 0, cx, cy, 10);
  col.push(255,80,80, 255,80,80,  80,255,80, 80,255,80,  80,150,255, 80,150,255);
  return makeBuf(new Float32Array(pos), new Uint8Array(col));
}

const decoded = {};
for (const [k, v] of Object.entries(DATA.objects)) {
  const hullPos = b64ToF32(v.hull_pos);
  const hullCol = b64ToU8(v.hull_col);
  const hullClipCol = new Uint8Array(hullCol);
  for (let i = 0; i < hullPos.length / 3; i++) {
    if (hullPos[3*i + 2] < 0) { hullClipCol[3*i] = 255; hullClipCol[3*i+1] = 65; hullClipCol[3*i+2] = 65; }
  }
  decoded[k] = {
    hull: makeBuf(hullPos, hullCol),
    hullClip: makeBuf(hullPos, hullClipCol),
    unc: v.unc_pos ? makeBuf(b64ToF32(v.unc_pos), b64ToU8(v.unc_col)) : null,
    gs: v.gs_pos ? makeBuf(b64ToF32(v.gs_pos), b64ToU8(v.gs_col)) : null,
    meshEdge: v.mesh_pos ? makeBuf(b64ToF32(v.mesh_pos), b64ToU8(v.mesh_col)) : null,
    cuacdEdge: v.cuacd_pos ? makeBuf(b64ToF32(v.cuacd_pos), b64ToU8(v.cuacd_col)) : null,
    center: v.center, radius: v.radius, stats: v.stats,
    grid: buildTableGrid(v.center[0], v.center[1], v.radius * 1.4),
  };
}

let curKey = Object.keys(decoded)[0];
let yaw = 0.7, pitch = 0.45, dist = 60, target = [0, 0, 5];

function resetView(top=false) {
  const d = decoded[curKey];
  target = [...d.center];
  dist = Math.max(15, d.radius * 2.6);
  yaw = 0.75;
  pitch = top ? 1.52 : 0.42;
}

function updateStats() {
  const s = decoded[curKey].stats;
  const rows = [];
  for (const [k, v] of Object.entries(s)) {
    let cls = "";
    if (k.includes("below_table") && parseFloat(v) > 5) cls = "warn";
    if (k.includes("outside_0.5cm") && parseFloat(v) > 5) cls = "warn";
    if (k.includes("outside_0.5cm") && parseFloat(v) <= 5) cls = "ok";
    rows.push(`<div class="kv"><span>${k}</span><span class="${cls}">${v}</span></div>`);
  }
  document.getElementById("statsBox").innerHTML = rows.join("");
}

const sel = document.getElementById("objSel");
for (const k of Object.keys(decoded)) {
  const opt = document.createElement("option");
  opt.value = k; opt.textContent = k + (decoded[k].gs ? "  [+3DGS]" : "");
  sel.appendChild(opt);
}
sel.onchange = () => { curKey = sel.value; resetView(false); updateStats(); };
document.getElementById("btnReset").onclick = () => resetView(false);
document.getElementById("btnTop").onclick = () => resetView(true);
window.addEventListener("keydown", e => { if (e.key === "r" || e.key === "R") resetView(false); });

let drag = 0, lx = 0, ly = 0;
canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("mousedown", e => { drag = (e.button === 2 || e.shiftKey) ? 2 : 1; lx = e.clientX; ly = e.clientY; });
window.addEventListener("mouseup", () => drag = 0);
window.addEventListener("mousemove", e => {
  if (!drag) return;
  const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
  if (drag === 1) {
    yaw -= dx * 0.007;
    pitch = Math.max(-1.55, Math.min(1.55, pitch + dy * 0.007));
  } else {
    const sc = dist * 0.0018;
    const rx = -Math.sin(yaw), ry = Math.cos(yaw);
    target[0] -= dx * rx * sc; target[1] -= dx * ry * sc; target[2] += dy * sc;
  }
});
canvas.addEventListener("wheel", e => { e.preventDefault(); dist = Math.max(4, Math.min(500, dist * (1 + e.deltaY * 0.0012))); }, { passive: false });

function mul4(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  }
  return o;
}
function persp(fov, asp, n, f) {
  const t = 1 / Math.tan(fov / 2), nf = 1 / (n - f);
  return new Float32Array([t/asp,0,0,0, 0,t,0,0, 0,0,(f+n)*nf,-1, 0,0,2*f*n*nf,0]);
}
function lookAt(eye, ctr, up) {
  let zx = eye[0]-ctr[0], zy = eye[1]-ctr[1], zz = eye[2]-ctr[2];
  let zl = Math.hypot(zx, zy, zz) || 1; zx/=zl; zy/=zl; zz/=zl;
  let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
  let xl = Math.hypot(xx, xy, xz) || 1; xx/=xl; xy/=xl; xz/=xl;
  let yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx*eye[0]+xy*eye[1]+xz*eye[2]),
    -(yx*eye[0]+yy*eye[1]+yz*eye[2]),
    -(zx*eye[0]+zy*eye[1]+zz*eye[2]),
    1
  ]);
}
function drawBuf(buf, mode, size) {
  if (!buf || buf.n === 0) return;
  gl.uniform1f(uSize, size);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf.pb); gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf.cb); gl.enableVertexAttribArray(aCol); gl.vertexAttribPointer(aCol, 3, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.drawArrays(mode, 0, buf.n);
}

resetView(false);
updateStats();

function frame() {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.floor(canvas.clientWidth * dpr), h = Math.floor(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  gl.viewport(0, 0, w, h);
  gl.clearColor(0.063, 0.075, 0.102, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);

  const eye = [
    target[0] + dist * Math.cos(pitch) * Math.cos(yaw),
    target[1] + dist * Math.cos(pitch) * Math.sin(yaw),
    target[2] + dist * Math.sin(pitch)
  ];
  const mvp = mul4(persp(0.8, w / Math.max(1, h), 0.2, 2000), lookAt(eye, target, [0, 0, 1]));
  gl.uniformMatrix4fv(uMVP, false, mvp);

  const d = decoded[curKey];
  const psz = parseFloat(document.getElementById("ptSize").value) * dpr;
  if (document.getElementById("chkTable").checked) drawBuf(d.grid, gl.LINES, 1.0);
  if (document.getElementById("chkUnc").checked && d.unc) drawBuf(d.unc, gl.POINTS, Math.max(1.5, psz * 0.7));
  if (document.getElementById("chkHull").checked) {
    drawBuf(document.getElementById("chkClip").checked ? d.hullClip : d.hull, gl.POINTS, psz);
  }
  if (document.getElementById("chkGs").checked && d.gs) drawBuf(d.gs, gl.POINTS, Math.max(1.5, psz * 0.8));
  if (document.getElementById("chkMesh").checked && d.meshEdge) drawBuf(d.meshEdge, gl.LINES, 1.0);
  if (document.getElementById("chkCuacd").checked && d.cuacdEdge) drawBuf(d.cuacdEdge, gl.LINES, 1.0);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hull_dir", required=True, help="Output folder from tools/mask_hull.py")
    ap.add_argument("--table_plane", default="", help="Optional table_plane.json")
    ap.add_argument("--support", default="", help="Optional S3_label/support.json")
    ap.add_argument("--world_to_sim", default="", help="Optional world_to_sim.json from frame_mesh.py (guarantees exact frame match)")
    ap.add_argument("--mpu", type=float, default=0.247, help="Meters per COLMAP unit")
    ap.add_argument("--gs_ply", action="append", default=[], help="Repeatable NAME=PATH.ply for 3DGS overlay")
    ap.add_argument("--mesh_dir", default="", help="Optional frame_mesh.py output directory (renders watertight mesh + CuACD parts)")
    ap.add_argument("--max_pts", type=int, default=35000, help="Max points per layer per object")
    ap.add_argument("--out", default="", help="Output HTML path (default: <hull_dir>/hull_viewer_360.html)")
    a = ap.parse_args()

    hdir = Path(a.hull_dir)
    out = Path(a.out) if a.out else (hdir / "hull_viewer_360.html")
    stats = json.loads((hdir / "stats.json").read_text(encoding="utf-8")) if (hdir / "stats.json").exists() else {}

    gs_map = {}
    for item in a.gs_ply:
        if "=" in item:
            k, v = item.split("=", 1)
            gs_map[k.strip()] = Path(v.strip())

    # Load all hull_<name>.ply
    raw_hulls = {}
    all_pts = []
    for f in sorted(hdir.glob("hull_*.ply")):
        if f.name in ("hull_objects.ply", "hull_consistency.ply"):
            continue
        name = f.stem[len("hull_"):]
        xyz, rgb = extract_xyz_rgb(read_ply(f))
        if len(xyz) == 0:
            continue
        raw_hulls[name] = (xyz, rgb)
        all_pts.append(xyz)

    if not raw_hulls:
        raise SystemExit(f"No hull_<name>.ply found in {hdir}")

    if a.world_to_sim and Path(a.world_to_sim).exists():
        w2s = json.loads(Path(a.world_to_sim).read_text(encoding="utf-8"))
        R = np.array(w2s["R"], np.float64)
        p0 = np.array(w2s["p0"], np.float64)
        cm = float(w2s["meters_per_unit"]) * 100.0
    else:
        p0, R, cm = get_table_frame(a.table_plane, a.support, a.mpu)
        p0, R = orient_up_if_needed(p0, R, np.concatenate(all_pts, 0))

    # Optional consistency cloud (for uncertain voxels)
    cons_xyz, cons_rgb = None, None
    cons_path = hdir / "hull_consistency.ply"
    if cons_path.exists():
        cxyz, crgb = extract_xyz_rgb(read_ply(cons_path))
        # Filter out grey SfM points (110,110,110)
        not_sfm = ~((crgb[:, 0] == 110) & (crgb[:, 1] == 110) & (crgb[:, 2] == 110))
        cons_xyz = to_cm(cxyz[not_sfm], p0, R, cm)
        cons_rgb = crgb[not_sfm]

    objects_data = {}

    # Build ALL_SCENE entry first (or put napkin first if present)
    order = sorted(raw_hulls.keys(), key=lambda x: (0 if x in gs_map else 1, x))
    all_h_xyz, all_h_rgb = [], []
    all_mesh_pos, all_mesh_col, all_cuacd_pos, all_cuacd_col = [], [], [], []
    for name in order:
        xyz_w, rgb = raw_hulls[name]
        xyz = to_cm(xyz_w, p0, R, cm)
        all_h_xyz.append(xyz)
        all_h_rgb.append(rgb)

        st = {}
        ost = stats.get("objects", {}).get(name, {})
        st["voxels"] = f"{len(xyz):,}"
        if "volume_cm3" in ost:
            st["volume_cm3"] = f"{ost['volume_cm3']:.1f}"
        if "voxel_mm" in ost:
            st["voxel_mm"] = f"{ost['voxel_mm']:.2f}"
        elif "voxel_mm" in stats:
            st["voxel_mm"] = f"{stats['voxel_mm']:.2f}"
        ext = xyz.max(0) - xyz.min(0)
        st["bbox_cm (X,Y,Z)"] = f"{ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f}"
        st["z_min / z_max (cm)"] = f"{xyz[:,2].min():.2f} / {xyz[:,2].max():.2f}"
        below_pct = 100.0 * float((xyz[:, 2] < 0.0).mean())
        st["hull_below_table_%"] = f"{below_pct:.2f}%"
        if "uncertain_voxels_0.5_to_ratio" in ost:
            st["uncertain_voxels"] = f"{ost['uncertain_voxels_0.5_to_ratio']:,}"

        entry = {
            "center": xyz.mean(0).round(3).tolist(),
            "radius": float(np.linalg.norm(ext) * 0.5),
            "stats": st,
        }

        h_sub_xyz, h_sub_rgb = subsample(xyz, rgb, a.max_pts, seed=1)
        entry["hull_pos"] = b64_f32(h_sub_xyz)
        entry["hull_col"] = b64_u8(h_sub_rgb)

        # Nearby uncertain voxels within expanded bbox
        if cons_xyz is not None and len(cons_xyz):
            lo, hi = xyz.min(0) - 3.0, xyz.max(0) + 3.0
            m = np.all((cons_xyz >= lo) & (cons_xyz <= hi), axis=1)
            if m.any():
                u_xyz, u_rgb = subsample(cons_xyz[m], cons_rgb[m], a.max_pts // 2, seed=2)
                entry["unc_pos"] = b64_f32(u_xyz)
                entry["unc_col"] = b64_u8(u_rgb)

        # Optional 3DGS overlay + exact gap calculation
        if name in gs_map and gs_map[name].exists():
            g_arr = read_ply(gs_map[name])
            g_xyz_w, g_rgb = extract_xyz_rgb(g_arr)
            g_xyz = to_cm(g_xyz_w, p0, R, cm)
            tree = cKDTree(xyz)
            dists, _ = tree.query(g_xyz, k=1)
            out05 = 100.0 * float((dists > 0.5).mean())
            out10 = 100.0 * float((dists > 1.0).mean())
            st["3dgs_points"] = f"{len(g_xyz):,}"
            st["3dgs_outside_0.5cm"] = f"{out05:.2f}%"
            st["3dgs_outside_1.0cm"] = f"{out10:.2f}%"
            st["3dgs_dist_p50/p95_cm"] = f"{np.percentile(dists, 50):.2f} / {np.percentile(dists, 95):.2f}"
            g_sub_xyz, g_sub_rgb = subsample(g_xyz, g_rgb, a.max_pts, seed=3)
            entry["gs_pos"] = b64_f32(g_sub_xyz)
            entry["gs_col"] = b64_u8(g_sub_rgb)

        # Optional Watertight Mesh + CuACD Convex Parts overlay (in sim cm)
        if a.mesh_dir:
            mdir = Path(a.mesh_dir) / name
            if mdir.exists():
                import trimesh
                def _mesh_edges(paths, palette, max_edges=25000):
                    epos, ecol = [], []
                    for idx, pth in enumerate(paths):
                        m_ = trimesh.load(pth, force="mesh", process=False)
                        v_cm = np.asarray(m_.vertices, dtype=np.float32) * 100.0
                        ed = np.asarray(m_.edges_unique, dtype=np.int32)
                        if len(ed) == 0:
                            continue
                        seg = v_cm[ed].reshape(-1, 3)
                        c_ = np.array(palette[idx % len(palette)], dtype=np.uint8)
                        epos.append(seg)
                        ecol.append(np.repeat(c_[None], len(seg), 0))
                    if not epos:
                        return None, None
                    P_ = np.concatenate(epos, 0)
                    C_ = np.concatenate(ecol, 0)
                    if len(P_) > max_edges * 2:
                        step = max(1, (len(P_) // 2) // max_edges)
                        P_ = P_.reshape(-1, 2, 3)[::step].reshape(-1, 3)
                        C_ = C_.reshape(-1, 2, 3)[::step].reshape(-1, 3)
                    return P_, C_
                mpths = sorted(mdir.glob("scene_part_*.obj"))
                if mpths:
                    mp, mc = _mesh_edges(mpths, [(220, 235, 255)], max_edges=20000)
                    if mp is not None:
                        entry["mesh_pos"] = b64_f32(mp)
                        entry["mesh_col"] = b64_u8(mc)
                        all_mesh_pos.append(mp); all_mesh_col.append(mc)
                cpths = sorted(mdir.glob("coll_[0-9]*_[0-9]*.obj"))
                if cpths:
                    pal = [(255,95,95),(80,230,140),(255,205,60),(180,120,255),(60,210,255),(255,140,60),(255,100,200)]
                    cp, cc = _mesh_edges(cpths, pal, max_edges=25000)
                    if cp is not None:
                        entry["cuacd_pos"] = b64_f32(cp)
                        entry["cuacd_col"] = b64_u8(cc)
                        all_cuacd_pos.append(cp); all_cuacd_col.append(cc)
                mrep_p = Path(a.mesh_dir) / "report.json"
                if mrep_p.exists():
                    mrep = json.loads(mrep_p.read_text(encoding="utf-8")).get(name, {})
                    if mrep.get("parts"):
                        p0_ = mrep["parts"][0]
                        st["mesh_watertight"] = f"{p0_['watertight_edgehash']} (open={p0_['boundary_edges']}, nm={p0_['nonmanifold_edges']})"
                        st["acd_backend / parts"] = f"{p0_.get('acd_backend','?')} / {p0_.get('coacd_parts','?')}"
                        st["mesh_vol / acd_vol_cm3"] = f"{p0_['volume_cm3']:.1f} / {p0_.get('coacd_volume_cm3',0):.1f}"
                    mj = mrep.get("mujoco_rest", {})
                    if "max_slide_mm" in mj:
                        st["mujoco_slide/rot/pen"] = f"{mj['max_slide_mm']:.2f}mm / {mj['max_rot_deg']:.2f}deg / {mj['max_penetration_mm']:.2f}mm"

        objects_data[name] = entry

    # Whole scene entry
    sc_xyz = np.concatenate(all_h_xyz, 0)
    sc_rgb = np.concatenate(all_h_rgb, 0)
    sc_ext = sc_xyz.max(0) - sc_xyz.min(0)
    sc_sub_xyz, sc_sub_rgb = subsample(sc_xyz, sc_rgb, a.max_pts * 2, seed=4)
    all_entry = {
        "center": sc_xyz.mean(0).round(3).tolist(),
        "radius": float(np.linalg.norm(sc_ext) * 0.5),
        "hull_pos": b64_f32(sc_sub_xyz),
        "hull_col": b64_u8(sc_sub_rgb),
        "stats": {
            "objects": str(len(raw_hulls)),
            "total_voxels": f"{len(sc_xyz):,}",
            "voxel_mm": f"{stats.get('voxel_mm', 0):.2f}",
            "views": str(stats.get("views", "?")),
            "ratio_threshold": str(stats.get("ratio", "?")),
        },
    }
    if cons_xyz is not None and len(cons_xyz):
        u_xyz, u_rgb = subsample(cons_xyz, cons_rgb, a.max_pts, seed=5)
        all_entry["unc_pos"] = b64_f32(u_xyz)
        all_entry["unc_col"] = b64_u8(u_rgb)
    if all_mesh_pos:
        amp = np.concatenate(all_mesh_pos, 0); amc = np.concatenate(all_mesh_col, 0)
        if len(amp) > 60000:
            st_ = max(1, (len(amp) // 2) // 30000)
            amp = amp.reshape(-1, 2, 3)[::st_].reshape(-1, 3)
            amc = amc.reshape(-1, 2, 3)[::st_].reshape(-1, 3)
        all_entry["mesh_pos"] = b64_f32(amp); all_entry["mesh_col"] = b64_u8(amc)
    if all_cuacd_pos:
        acp = np.concatenate(all_cuacd_pos, 0); acc = np.concatenate(all_cuacd_col, 0)
        if len(acp) > 80000:
            st_ = max(1, (len(acp) // 2) // 40000)
            acp = acp.reshape(-1, 2, 3)[::st_].reshape(-1, 3)
            acc = acc.reshape(-1, 2, 3)[::st_].reshape(-1, 3)
        all_entry["cuacd_pos"] = b64_f32(acp); all_entry["cuacd_col"] = b64_u8(acc)

    final_objects = {"ALL_OBJECTS": all_entry}
    for k, v in objects_data.items():
        final_objects[k] = v

    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps({"objects": final_objects}))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB, {len(raw_hulls)} objects)")


if __name__ == "__main__":
    main()
