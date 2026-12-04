"""
Local MP4 Viewer & Universal H.264 Converter for Safe-GS.

Why this exists:
  cv2.VideoWriter(..., 'mp4v') writes MPEG-4 Part 2 (FMP4), which browsers, VS Code,
  PowerPoint, and Windows Media Player often fail to play. This tool:
    1. Auto-detects FMP4/mp4v videos and transcodes them in-place to universal H.264
       (avc1 / libx264, yuv420p, +faststart) using ffmpeg or imageio-ffmpeg.
    2. Builds a sleek interactive HTML video viewer (play/pause, 0.25x-2x speed,
       frame-by-frame stepping, loop toggle, theatre mode) and opens it in the browser.

Usage:
  python tools/view_mp4.py <file_or_folder> [<file_or_folder> ...]
  python tools/view_mp4.py --no-open D:\outputs\outputs\outputs\motivation_gap_videos
"""
from __future__ import annotations

import argparse
import html
import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

import cv2


def get_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def inspect_mp4(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    fcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((fcc >> (8 * i)) & 0xFF) for i in range(4))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return {
        "fourcc": fourcc,
        "width": w,
        "height": h,
        "fps": fps,
        "frames": n_frames,
        "duration_s": (n_frames / fps) if fps > 0 else 0.0,
        "size_mb": path.stat().st_size / (1024 * 1024),
    }


def ensure_h264(path: Path, ffmpeg_exe: str | None, crf: int = 18) -> dict:
    info = inspect_mp4(path)
    if info["fourcc"].lower() in {"avc1", "h264", "x264"}:
        return info
    if not ffmpeg_exe:
        print(f"  [warn] {path.name} is {info['fourcc']} (install imageio-ffmpeg to convert to H.264)")
        return info
    tmp = path.with_suffix(".h264.tmp.mp4")
    cmd = [
        ffmpeg_exe, "-y", "-i", str(path),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
        "-movflags", "+faststart", "-an",
        str(tmp),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
        tmp.replace(path)
        new_info = inspect_mp4(path)
        print(f"  [H.264] {path.name}: {info['fourcc']} ({info['size_mb']:.2f} MB) -> {new_info['fourcc']} ({new_info['size_mb']:.2f} MB)")
        return new_info
    tmp.unlink(missing_ok=True)
    print(f"  [warn] ffmpeg failed on {path.name}: {r.stderr[-200:]}")
    return info


def collect_videos(targets: list[str]) -> list[Path]:
    out: list[Path] = []
    seen: set[Path] = set()
    for t in targets:
        p = Path(t).resolve()
        if p.is_file() and p.suffix.lower() == ".mp4":
            if p not in seen:
                seen.add(p)
                out.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*.mp4")):
                if f not in seen:
                    seen.add(f)
                    out.append(f)
    return out


def build_html(videos: list[tuple[Path, dict]], out_html: Path) -> None:
    cards = []
    for idx, (vp, info) in enumerate(videos):
        rel_or_uri = vp.as_uri()
        try:
            rel = os.path.relpath(vp, out_html.parent).replace("\\", "/")
            if not rel.startswith(".."):
                rel_or_uri = rel
        except ValueError:
            pass
        title = html.escape(vp.name)
        folder = html.escape(str(vp.parent))
        meta = f"{info['width']}x{info['height']} | {info['fps']:.0f} FPS | {info['duration_s']:.1f}s | {info['fourcc']} | {info['size_mb']:.2f} MB"
        cards.append(f"""
        <div class="card" id="card-{idx}">
          <div class="card-head">
            <div>
              <div class="title">{title}</div>
              <div class="sub">{folder}</div>
            </div>
            <span class="badge">{html.escape(meta)}</span>
          </div>
          <video id="vid-{idx}" src="{html.escape(rel_or_uri)}" controls loop playsinline preload="metadata"></video>
          <div class="controls">
            <button onclick="stepFrame({idx}, -1, {info['fps']:.3f})">-1 frame</button>
            <button onclick="stepFrame({idx}, 1, {info['fps']:.3f})">+1 frame</button>
            <span class="sep">|</span>
            <button onclick="setSpeed({idx}, 0.25)">0.25x</button>
            <button onclick="setSpeed({idx}, 0.5)">0.5x</button>
            <button onclick="setSpeed({idx}, 1.0)">1x</button>
            <button onclick="setSpeed({idx}, 2.0)">2x</button>
            <span class="sep">|</span>
            <button onclick="toggleWide({idx})">Full width</button>
          </div>
        </div>""")

    page = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>Safe-GS MP4 Viewer</title>
<style>
  :root {{ --bg:#0f1218; --card:#171c26; --border:#273042; --fg:#e8edf5; --muted:#95a3b8; --accent:#4ea1ff; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:20px; background:var(--bg); color:var(--fg); font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }}
  header {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:18px; flex-wrap:wrap; gap:10px; }}
  h1 {{ margin:0; font-size:20px; }}
  .toolbar button {{ background:#222a38; color:var(--fg); border:1px solid var(--border); padding:6px 12px; border-radius:6px; cursor:pointer; font-size:13px; }}
  .toolbar button:hover {{ border-color:var(--accent); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(520px, 1fr)); gap:18px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; display:flex; flex-direction:column; gap:10px; }}
  .card.wide {{ grid-column:1 / -1; }}
  .card-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:10px; flex-wrap:wrap; }}
  .title {{ font-weight:600; font-size:15px; }}
  .sub {{ color:var(--muted); font-size:11px; word-break:break-all; }}
  .badge {{ background:#20293a; color:#b7d5ff; padding:3px 8px; border-radius:6px; font-size:11px; white-space:nowrap; }}
  video {{ width:100%; max-height:76vh; background:#000; border-radius:6px; }}
  .controls {{ display:flex; align-items:center; gap:6px; flex-wrap:wrap; }}
  .controls button {{ background:#222a38; color:var(--fg); border:1px solid var(--border); padding:4px 9px; border-radius:5px; cursor:pointer; font-size:12px; }}
  .controls button:hover {{ border-color:var(--accent); color:#fff; }}
  .sep {{ color:var(--border); }}
</style>
</head>
<body>
<header>
  <h1>Safe-GS MP4 Viewer ({len(videos)} videos)</h1>
  <div class="toolbar">
    <button onclick="playAll()">Play All</button>
    <button onclick="pauseAll()">Pause All</button>
    <button onclick="resetAll()">Restart All</button>
  </div>
</header>
<div class="grid">
{''.join(cards)}
</div>
<script>
function stepFrame(i, dir, fps) {{
  const v = document.getElementById('vid-' + i);
  v.pause();
  v.currentTime = Math.max(0, Math.min(v.duration || 0, v.currentTime + dir / (fps || 30)));
}}
function setSpeed(i, rate) {{
  document.getElementById('vid-' + i).playbackRate = rate;
}}
function toggleWide(i) {{
  document.getElementById('card-' + i).classList.toggle('wide');
}}
function playAll() {{ document.querySelectorAll('video').forEach(v => v.play()); }}
function pauseAll() {{ document.querySelectorAll('video').forEach(v => v.pause()); }}
function resetAll() {{ document.querySelectorAll('video').forEach(v => {{ v.currentTime = 0; v.play(); }}); }}
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Convert FMP4 -> H.264 and open an interactive HTML MP4 viewer.")
    ap.add_argument("targets", nargs="+", help="One or more .mp4 files or directories containing .mp4 files")
    ap.add_argument("--out", default=None, help="Output HTML path (default: <first_target_dir>/mp4_viewer.html)")
    ap.add_argument("--no-convert", action="store_true", help="Skip H.264 conversion")
    ap.add_argument("--no-open", action="store_true", help="Do not launch browser automatically")
    ap.add_argument("--crf", type=int, default=18, help="H.264 CRF quality (default: 18)")
    args = ap.parse_args()

    videos = collect_videos(args.targets)
    if not videos:
        raise SystemExit("No .mp4 files found in targets.")

    ffmpeg_exe = None if args.no_convert else get_ffmpeg()
    entries = []
    for vp in videos:
        info = inspect_mp4(vp) if args.no_convert else ensure_h264(vp, ffmpeg_exe, crf=args.crf)
        entries.append((vp, info))

    first_dir = videos[0].parent if len(args.targets) == 1 else Path(os.path.commonpath([str(v.parent) for v in videos]))
    out_html = Path(args.out).resolve() if args.out else (first_dir / "mp4_viewer.html")
    build_html(entries, out_html)
    print(f"Viewer saved -> {out_html} ({len(entries)} videos)")
    if not args.no_open:
        webbrowser.open(out_html.as_uri())


if __name__ == "__main__":
    main()
