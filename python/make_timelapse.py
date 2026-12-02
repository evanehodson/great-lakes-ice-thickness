"""Render the season animation to video for social media.

Three cuts, from the same 3-day-step fields, each with its own job:

`peak` (5.0 s) gives one frame per winter, at that winter's fullest moment:
75 frames at 15 fps, repeated to 30 fps.  The caption says `peak` on every
frame, because a peak-only cut would otherwise read as permanent ice.

`pulse` (30.0 s) gives every winter four frames - bare, first ice, peak, melt -
so ice appears and disappears 75 times.  300 frames at 10 fps, repeated to
30 fps.  The 10 fps cadence is deliberate: one bright frame per winter at
75 winters in 30 s is 2.5 flashes per second, inside the <=3 flashes/s limit
of WCAG 2.3.1.  A 5 s pulse would be 15 flashes per second - a photosensitive
seizure risk - so the seasonal story stays on the long cut.

`run` gives every frame of every winter in a year range, at `--speed` times the
page's own 12 frames/s - the actual animation, just faster.  The default is
1980-1999 at 4x: 20 winters of 3-day steps, about 1,860 frames at 48 fps, or
roughly 39 s.  Use `--from-year`/`--to-year` to move or shorten it.

Outputs:
  reports/media/ice_timelapse_1950_2025_5s.mp4            peak, 5.00 s
  reports/media/ice_timelapse_1950_2025_30s_seasonal.mp4  pulse, 30.00 s
  reports/media/ice_timelapse_1980_2000_run.mp4           run, 4x, ~39 s
  H.264, yuv420p, 1920x1080, faststart.

Run:
  $env:PYTHONIOENCODING="utf-8"
  python python/make_timelapse.py --limit 8      # look at a few frames first
  python python/make_timelapse.py --mode peak
  python python/make_timelapse.py --mode run --from-year 1990 --to-year 2000 --speed 4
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


def peak_frames(mode: str = "pulse") -> list[dict]:
    name = "video_pulse_frames.csv" if mode == "pulse" else "video_peak_frames.csv"
    path = DIAG / name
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
  if (args.note2) {
    note.innerHTML = `${args.note2}<br>Model guidance, not a measurement`;
    note.style.textAlign = "right";
  }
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
    ap.add_argument("--mode", choices=("peak", "pulse", "run"), default="pulse",
                    help="peak: one frame per winter (5 s); pulse: bare/first ice/peak/melt (30 s); "
                         "run: every frame of every winter in a year range, at --speed")
    ap.add_argument("--from-year", type=int, default=1980,
                    help="run mode: first ice year (season 1980-81)")
    ap.add_argument("--to-year", type=int, default=2000,
                    help="run mode: stop before this ice year (season 1999-2000)")
    ap.add_argument("--speed", type=float, default=4.0,
                    help="run mode: multiple of the page's 12 frames/s")
    ap.add_argument("--fps", type=int, default=0,
                    help="cadence of the stills (default 15 peak, 10 pulse, 12*speed run)")
    ap.add_argument("--rate", type=int, default=0, help="container frame rate (default = --fps)")
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="output file (default reports/media/ice_timelapse_1950_2025_5s.mp4, "
                         "_30s_seasonal.mp4, or _run_<from>_<to>.mp4)")
    ap.add_argument("--frames-dir", type=pathlib.Path,
                    default=ROOT / "data" / "derived" / "timelapse_frames")
    ap.add_argument("--limit", type=int, default=0, help="render only the first N frames")
    ap.add_argument("--keep-frames", action="store_true")
    args = ap.parse_args(argv)

    if args.fps <= 0:
        args.fps = {"pulse": 10, "peak": 15}.get(args.mode) or round(12 * args.speed)
    if args.rate <= 0:
        args.rate = args.fps
    if args.out is None:
        args.out = MEDIA / {
            "pulse": "ice_timelapse_1950_2025_30s_seasonal.mp4",
            "peak": "ice_timelapse_1950_2025_5s.mp4",
        }.get(args.mode, f"ice_timelapse_{args.from_year}_{args.to_year}_run.mp4")

    frames: list[dict] = []
    if args.mode != "run":
        frames = peak_frames(args.mode)
        if args.limit:
            frames = frames[: args.limit]
        if not frames:
            raise SystemExit("no frames to render")
        seconds = len(frames) / args.fps
        flashes = len(frames) / 4 / seconds if args.mode == "pulse" else 1 / seconds
        if flashes > 3.0:
            raise SystemExit(
                f"{flashes:.1f} flashes/s exceeds the 3/s limit (WCAG 2.3.1); "
                "slow the cadence with --fps")
        print(f"{len(frames)} frames at {args.fps} fps = {seconds:.2f} s, "
              f"{flashes:.2f} flashes/s")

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
                "note2": ("One frame per winter, at that winter's peak"
                          if args.mode == "peak" else
                          (f"{args.speed:g}\u00d7 speed, every third day"
                           if args.mode == "run" else "")),
            })
            print(f"stage {setup['w']}x{setup['h']}, {setup['seasons']} seasons")

            if args.mode == "run":
                seasons = page.evaluate(
                    "() => state.seasons.map(s => ({label: s.label, frames: s.frames}))")
                for idx, s in enumerate(seasons):
                    year = 1950 + idx
                    if not (args.from_year <= year < args.to_year):
                        continue
                    for j, date in enumerate(s["frames"]):
                        frames.append(dict(season=s["label"], frame=str(j), date=date))
                if args.limit:
                    frames = frames[: args.limit]
                if not frames:
                    raise SystemExit("run mode: no seasons in that year range")
                print(f"{len(frames)} frames over {args.from_year}-{args.to_year}: "
                      f"{frames[0]['season']} to {frames[-1]['season']}, "
                      f"{len(frames) / args.fps:.2f} s at {args.fps} fps "
                      f"({args.speed:g}x of the page's 12 fps)")

            size = max(28, round(args.height * 0.052))
            sub = max(14, round(args.height * 0.026))
            for k, row in enumerate(frames):
                i = int(row["season"].split("-")[0]) - 1950
                d0 = dt.date.fromisoformat(row["date"])
                when = f"{d0.day} {d0.strftime('%b %Y')}"
                step = row.get("step") or ("peak" if args.mode == "peak" else "")
                if step:
                    when = f"{when} \u00b7 {step}"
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
           "-r", str(args.rate), "-movflags", "+faststart",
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
