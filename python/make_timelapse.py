"""Render the 75-season animation to a five-second video for social media.

One frame per winter, at that winter's fullest moment (the frame where the
combined ice-covered area of the three lakes is largest, written by
`peak_thickness_series.py` to `diagnostics/video_peak_frames.csv`).  At 15 fps
75 frames are exactly 5.0 s; the encoder repeats them to 30 fps so every player
shows it smoothly.  Frames come from the real page: the same shader, the same
textures and the same view the reader sees, driven through Playwright.

The stage is fixed to the viewport, the notebook and the controls are hidden,
and a small caption is drawn in the page so it lands at the same device pixel
ratio as the map.

Output (default): reports/media/ice_timelapse_1950_2025_5s.mp4
  H.264, yuv420p, 1920x1080, 30 fps, faststart, about 5 s.

Run:
  $env:PYTHONIOENCODING="utf-8"
  python python/make_timelapse.py --limit 3      # look at three frames first
  python python/make_timelapse.py
  python python/make_timelapse.py --width 1080 --height 1350   # portrait cut
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import pathlib
import socket
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
DIAG = ROOT / "data" / "derived" / "diagnostics"
MEDIA = ROOT / "reports" / "media"
CHROME_ARGS = ["--use-gl=angle", "--use-angle=swiftshader",
               "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def peak_frames() -> list[dict]:
    path = DIAG / "video_peak_frames.csv"
    if not path.exists():
        raise SystemExit("run python/peak_thickness_series.py first: "
                         f"{path.relative_to(ROOT)} is missing")
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


SETUP_JS = """
(args) => {
  state.playing = false;
  for (const id of ["chrome", "scrim", "notebook", "loading", "error", "diag", "scrollhint"]) {
    const el = document.getElementById(id);
    if (el) el.style.display = "none";
  }
  document.documentElement.style.background = "#05080d";
  document.body.style.margin = "0";
  document.body.style.overflow = "hidden";
  const stage = document.getElementById("stage");
  stage.style.cssText = "position:fixed;inset:0;margin:0;padding:0;border:0;";
  const canvas = document.getElementById("map");
  canvas.style.cssText = "width:100%;height:100%;display:block;";
  resize();
  state.zoom = 1;
  applyView();

  const cap = document.createElement("div");
  cap.id = "videocap";
  cap.style.cssText =
    `position:fixed;left:${args.left}px;bottom:${args.bottom}px;z-index:99;` +
    "font-family:'Segoe UI',system-ui,sans-serif;color:#eaf4ff;" +
    `text-shadow:0 ${args.shadow}px ${args.shadow * 3}px rgba(0,0,0,.75);` +
    "letter-spacing:.01em;pointer-events:none;";
  document.body.appendChild(cap);

  const note = document.createElement("div");
  note.style.cssText =
    `position:fixed;right:${args.left}px;bottom:${args.bottom * 0.8}px;z-index:99;` +
    `font:400 ${args.noteSize}px/1.2 'Segoe UI',system-ui,sans-serif;` +
    "color:rgba(234,244,255,.62);text-shadow:0 2px 8px rgba(0,0,0,.8);" +
    "pointer-events:none;";
  note.textContent = "Model guidance, not a measurement";
  document.body.appendChild(note);

  resize();
  lastKey = "";
  draw();
  return { w: state.pxW, h: state.pxH, seasons: state.seasons.length };
}
"""

FRAME_JS = """
async (args) => {
  await showSeason(args.i);
  const n = state.seasons[args.i].frames.length;
  state.frame = Math.max(0, Math.min(args.frame, n - 1));
  const cap = document.getElementById("videocap");
  cap.innerHTML =
    `<div style="font:600 ${args.size}px/1.05 'Segoe UI',system-ui,sans-serif">${args.season}</div>` +
    `<div style="font:400 ${args.subSize}px/1.3 'Segoe UI',system-ui,sans-serif;opacity:.85">` +
    `${args.date}</div>`;
  lastKey = "";
  draw();
  return { frame: state.frame, date: state.seasons[args.i].frames[state.frame], n };
}
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=15, help="frames per second for the 75 stills")
    ap.add_argument("--out", type=pathlib.Path,
                    default=MEDIA / "ice_timelapse_1950_2025_5s.mp4")
    ap.add_argument("--frames-dir", type=pathlib.Path,
                    default=ROOT / "data" / "derived" / "timelapse_frames")
    ap.add_argument("--limit", type=int, default=0, help="render only the first N frames")
    ap.add_argument("--keep-frames", action="store_true")
    args = ap.parse_args(argv)

    frames = peak_frames()
    if args.limit:
        frames = frames[: args.limit]
    if not frames:
        raise SystemExit("no frames to render")

    args.frames_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for old in args.frames_dir.glob("frame_*.png"):
        old.unlink()

    port = free_port()
    server = subprocess.Popen([sys.executable, str(ROOT / "python" / "serve_web.py"),
                              "--port", str(port)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    try:
        time.sleep(1.5)
        url = f"http://127.0.0.1:{port}/?season=1950&diag=1"
        with sync_playwright() as p:
            browser = p.chromium.launch(args=CHROME_ARGS)
            page = browser.new_page(viewport={"width": args.width, "height": args.height},
                                    device_scale_factor=1)
            page.goto(url, wait_until="domcontentloaded", timeout=120000)
            page.wait_for_function(
                "typeof state !== 'undefined' && state.ready === true", timeout=180000)
            setup = page.evaluate(SETUP_JS, {
                "left": round(args.width * 0.035),
                "bottom": round(args.height * 0.055),
                "shadow": max(2, round(args.height * 0.003)),
                "noteSize": max(12, round(args.height * 0.019)),
            })
            print(f"stage {setup['w']}x{setup['h']}, {setup['seasons']} seasons")

            size = max(28, round(args.height * 0.052))
            sub = max(14, round(args.height * 0.026))
            for k, row in enumerate(frames):
                i = int(row["season"].split("-")[0]) - 1950
                d0 = dt.date.fromisoformat(row["date"])
                when = f"{d0.day} {d0.strftime('%b %Y')}"
                label = row["season"].replace("-", "\u2013")
                got = page.evaluate(FRAME_JS, {
                    "i": i, "frame": int(row["frame"]), "season": label,
                    "date": when, "size": size, "subSize": sub,
                })
                path = args.frames_dir / f"frame_{k:04d}.png"
                page.locator("#map").screenshot(path=str(path), animations="disabled")
                print(f"  {k + 1:>3}/{len(frames)}  {row['season']}  "
                      f"frame {got['frame']}  {got['date']}  [{time.time() - t0:.0f} s]")
                if k == 0:
                    print(f"  first frame: {path}")
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=20)

    if args.limit:
        print("limit set: frames written, no video")
        return 0

    cmd = ["ffmpeg", "-y", "-framerate", str(args.fps),
           "-i", str(args.frames_dir / "frame_%04d.png"),
           "-vf", "format=yuv420p",
           "-c:v", "libx264", "-preset", "slow", "-crf", "18",
           "-r", "30", "-movflags", "+faststart",
           str(args.out)]
    print(" ".join(cmd))
    run = subprocess.run(cmd, capture_output=True, text=True)
    if run.returncode != 0:
        print(run.stderr[-3000:])
        raise SystemExit(f"ffmpeg failed: {run.returncode}")
    size_mb = args.out.stat().st_size / 1e6
    print(f"wrote {args.out.relative_to(ROOT)}  {size_mb:.1f} MB  "
          f"{len(frames)} frames at {args.fps} fps = {len(frames) / args.fps:.2f} s")
    if not args.keep_frames:
        for f in args.frames_dir.glob("frame_*.png"):
            f.unlink()
        try:
            args.frames_dir.rmdir()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
