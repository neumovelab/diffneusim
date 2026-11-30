"""Render selected `.dnrec` frames to PNG stills. THIN CLI over `tools/viz/renderer.py`.

Usage:
  python tools/viz/snapshot.py <in.dnrec> <out_prefix> [--frames 0,60,120]
                               [--w 960 --h 540] [--muscles auto|off|mtu|capsule]
                               [--geom-groups 0,1] [--orbit] [--camera yaw,pitch,dist[,zlift]] [--dist-scale S]

Same camera/muscle policy as to_mp4/play (a still matches the mp4 framing). Default muscle = auto
(mtu split when the clip has a usable l_ce). To change rendering, edit renderer.py -- NOT this wrapper.
"""
from __future__ import annotations

import argparse

from diffneusim.viz.render import MUSCLE_RENDER_MODES
from diffneusim.viz import renderer


def _groups(text):
    g = [int(x) for x in text.split(",") if x.strip() != ""]
    assert g and all(x >= 0 for x in g), text
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out_prefix")
    ap.add_argument("--frames", default=None, help="comma list; default = spread of 4")
    ap.add_argument("--w", type=int, default=960)
    ap.add_argument("--h", type=int, default=540)
    ap.add_argument("--muscles", choices=["auto", *MUSCLE_RENDER_MODES], default="auto")
    ap.add_argument("--geom-groups", default=None, help="comma list of geom groups; default = clip header")
    ap.add_argument("--orbit", action="store_true", help="sweep camera yaw across the selected frames")
    ap.add_argument("--follow", action="store_true", help="track the subject centroid (close-up)")
    ap.add_argument("--camera", default=None, help="yaw,pitch,dist[,zlift] override; default = scene preset")
    ap.add_argument("--dist-scale", type=float, default=1.0)
    ap.add_argument("--fovy", type=float, default=None,
                    help="vertical FOV deg (default 45); small fovy + large --camera dist = telephoto")
    args = ap.parse_args()

    frames = [int(x) for x in args.frames.split(",")] if args.frames else None
    camera = [float(x) for x in args.camera.split(",")] if args.camera else "auto"
    opt = renderer.RenderOptions(
        muscle=args.muscles,
        geom_groups=_groups(args.geom_groups) if args.geom_groups else None,
        camera=camera, orbit=args.orbit, follow=args.follow,
        width=args.w, height=args.h, dist_scale=args.dist_scale, fovy=args.fovy)
    for path in renderer.snapshots(args.inp, args.out_prefix, frames, opt):
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
