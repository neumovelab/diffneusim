"""Offline `.dnrec` -> mp4. THIN CLI over `renderer.py` (the one renderer).

Usage:
  python -m diffneusim.viz.to_mp4 <in.dnrec> <out.mp4> [--w 1280 --h 720 --fps N]
                              [--orbit] [--follow] [--no-shadow] [--no-hud] [--muscles auto|off|mtu|capsule]
                              [--geom-groups 0,1] [--camera yaw,pitch,dist[,zlift]] [--dist-scale S]
                              [--look realistic [--place meadow | --place photo.hdr] [--skin human]]

Physics is 100% the engine's (poses read from the dump); this only draws. Default fps = realtime
(round(1/dt)). Default muscle = auto (mtu belly/tendon split when the clip has a usable l_ce). To change
what/how things render, edit renderer.py -- NOT this wrapper.
"""
from __future__ import annotations

import argparse
import sys

from diffneusim.viz import looks, renderer
from diffneusim.viz.render import MUSCLE_RENDER_MODES


def _groups(text):
    g = [int(x) for x in text.split(",") if x.strip() != ""]
    assert g and all(x >= 0 for x in g), text
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--fps", type=int, default=None, help="default = realtime round(1/dt)")
    ap.add_argument("--orbit", action="store_true", help="slowly orbit the camera over the clip")
    ap.add_argument("--follow", action="store_true", help="track the subject centroid each frame (close-up)")
    ap.add_argument("--background", default=None, help="r,g,b in 0..1: one flat backdrop; default = the record's skybox, else the look's own")
    ap.add_argument("--no-shadow", action="store_true")
    ap.add_argument("--no-hud", action="store_true", help="clean frame: no caption, readout or gizmo overlay")
    ap.add_argument("--samples", type=int, default=4, help="MSAA samples (0/2/4/8)")
    ap.add_argument("--geom-groups", default=None, help="comma list of geom groups; default = clip header")
    ap.add_argument("--muscles", choices=["auto", *MUSCLE_RENDER_MODES], default="auto")
    ap.add_argument("--camera", default=None, help="yaw,pitch,dist[,zlift] override; default = scene preset")
    ap.add_argument("--dist-scale", type=float, default=1.0)
    ap.add_argument("--fovy", type=float, default=None,
                    help="vertical FOV deg (default 45); small fovy + large --camera dist = telephoto")
    ap.add_argument("--crf", type=int, default=None, help="H.264 CRF (yuv420p + faststart, no size cap)")
    ap.add_argument("--preset", default="medium", help="x264 preset used with --crf")
    ap.add_argument("--resample", action="store_true", help="sample clip frames at t = k / fps for realtime export")
    ap.add_argument("--grid-follow", action="store_true", help="centre the floor grid fade on the camera target")
    ap.add_argument("--start-frame", type=int, default=0, help="first clip frame (inclusive)")
    ap.add_argument("--end-frame", type=int, default=None, help="last clip frame (exclusive)")
    looks.add_arguments(ap)
    args = ap.parse_args()

    camera = [float(x) for x in args.camera.split(",")] if args.camera else "auto"
    opt = renderer.RenderOptions(
        muscle=args.muscles,
        geom_groups=_groups(args.geom_groups) if args.geom_groups else None,
        camera=camera, orbit=args.orbit, follow=args.follow, shadow=not args.no_shadow, hud=not args.no_hud,
        width=args.w, height=args.h, fps=args.fps, samples=args.samples, dist_scale=args.dist_scale, fovy=args.fovy,
        crf=args.crf, preset=args.preset, resample=args.resample, grid_follow=args.grid_follow,
        start_frame=args.start_frame, end_frame=args.end_frame, **looks.options(args),
        **({"background": tuple(float(x) for x in args.background.split(","))} if args.background else {}))
    info = renderer.to_mp4(args.inp, args.out, opt)
    print(f"wrote {args.out} {info}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
