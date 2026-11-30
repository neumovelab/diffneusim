"""Strobe (multi-exposure) still from a `.dnrec`: N poses of one motion in a single frame.

THIN CLI over `renderer.py` -- it renders through `renderer.snapshots` with a STATIC camera and then
composites, so the figure, muscles, camera policy and lighting are the renderer's, not this file's.

    python tools/viz/strobe.py <in.dnrec> <out.png> [--start 700] [--span 110] [--poses 9]
                               [--w 1600 --h 700] [--camera yaw,pitch,dist[,zlift]]

HOW THE COMPOSITE WORKS. The clip is first SLICED to [start, start+span) and written to a temporary
`.dnrec`, which matters for framing: `renderer.resolve_camera` fits the camera to the WHOLE clip's
bounding box, so pointing it at a 10 s / 33 m sprint puts a 1.8 m figure in a few pixels. Slicing to
the window being strobed makes the auto-fit frame exactly that window.

The figure is then separated from the background WITHOUT a renderer change: every rendered frame shares
one static camera, so the per-pixel MEDIAN over the poses is the background (the body is in a different
place in each), and |frame - background| is the body mask. Earlier poses are composited at lower alpha
so the reading order is unambiguous.
"""
from __future__ import annotations

import argparse
import tempfile

import numpy as np

# (3a) was: sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from diffneusim.viz import renderer                                          # noqa: E402
from diffneusim.viz.dnrec_io import load_dnrec, write_dnrec, motion_half_extent   # noqa: E402


def slice_dnrec(src, dst, i0, i1):
    """Write frames [i0, i1) of `src` to `dst`, preserving every channel and the embedded model."""
    r = load_dnrec(src)
    ch, h = r["channels"], r["header"]
    sl = lambda k: ch[k][i0:i1] if k in ch else None
    pose = sl("pose")
    assert pose is not None and len(pose) > 1, f"slice [{i0},{i1}) is empty"
    # `contact` is not optional in write_dnrec, and an RL eval clip does not carry one (its contact
    # state is in `z`). A zero-count channel round-trips and keeps the writer's asserts satisfied.
    contact = sl("contact")
    if contact is None:
        contact = np.zeros((len(pose), 0, 7), dtype="<f4")
    write_dnrec(dst, pose=pose, qvel=sl("qvel"), mtu_poly=sl("mtu_poly"), activation=sl("activation"),
                contact=contact, bodies=h["bodies"], dt=r["dt"],
                scene=h.get("scene", "fullbody_contact"), qpos=sl("qpos"),
                lce_source=h.get("lce_source"), ground_half_extent=motion_half_extent(pose),
                root_index=h.get("root_index"), model=r["model"], z=sl("z"), tau=sl("tau"),
                act=sl("act"), reward=sl("reward"), com=sl("com"))
    return dst


def composite(paths, out, alpha_lo=0.28, crop_margin=0.10):
    from PIL import Image
    ims = [np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) for p in paths]
    stack = np.stack(ims, 0)
    bg = np.median(stack, axis=0)                      # static camera -> the body is the outlier
    canvas = bg.copy()
    n = len(ims)
    for i, im in enumerate(ims):
        d = np.abs(im - bg).max(axis=2)
        m = (d > 10.0).astype(np.float32)               # body mask; 10/255 is well above render noise
        a = alpha_lo + (1.0 - alpha_lo) * (i / max(1, n - 1))   # oldest faintest, newest solid
        w = (m * a)[..., None]
        canvas = canvas * (1.0 - w) + im * w
    # AUTO-CROP to the union of the body masks. The camera is fitted to the clip bbox, which includes
    # the ground patch, so the subject lands in a band a fraction of the frame high; cropping to what
    # was actually drawn beats hand-tuning --dist-scale per clip.
    union = (np.abs(stack - bg).max(axis=3).max(axis=0) > 10.0)
    ys, xs = np.nonzero(union)
    if len(xs):
        mh, mw = int(crop_margin * (ys.max() - ys.min() + 1)), int(crop_margin * (xs.max() - xs.min() + 1))
        y0, y1 = max(0, ys.min() - mh), min(canvas.shape[0], ys.max() + 1 + mh)
        x0, x1 = max(0, xs.min() - mw), min(canvas.shape[1], xs.max() + 1 + mw)
        canvas = canvas[y0:y1, x0:x1]
    Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).save(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--start", type=int, default=0, help="first frame of the strobed window")
    ap.add_argument("--span", type=int, default=None, help="window length in frames; default = whole clip")
    ap.add_argument("--poses", type=int, default=9)
    ap.add_argument("--w", type=int, default=1600)
    ap.add_argument("--h", type=int, default=700)
    ap.add_argument("--camera", default=None, help="yaw,pitch,dist[,zlift]")
    ap.add_argument("--muscle", default="auto", help="auto|off|mtu|capsule")
    ap.add_argument("--geom-groups", default=None,
                    help="comma list of geom groups to draw; omit one to hide it. The self-collision "
                         "colliders are group 7 (dnrec_io.SELFCOL_RENDER_GROUP)")
    ap.add_argument("--dist-scale", type=float, default=1.0)
    ap.add_argument("--fovy", type=float, default=None,
                    help="vertical FOV deg. A strobe is a MEASUREMENT of spacing, so it wants a "
                         "telephoto (small fovy + proportionally larger --dist-scale): at the 45 deg "
                         "default the poses at the edges of the frame are farther from the lens than "
                         "the middle ones and their spacing reads short. 12 deg with --dist-scale 3.9 "
                         "keeps the same framing and is nearly orthographic.")
    ap.add_argument("--alpha-lo", type=float, default=0.28)
    a = ap.parse_args()

    n_total = load_dnrec(a.inp)["n_frames"]
    span = a.span or (n_total - a.start)
    i0, i1 = a.start, min(n_total, a.start + span)
    tmpd = tempfile.mkdtemp(prefix="strobe_")
    clip = slice_dnrec(a.inp, f"{tmpd}/w.dnrec", i0, i1)

    cam = None
    if a.camera:
        cam = tuple(float(x) for x in a.camera.split(","))
    opt = renderer.RenderOptions(width=a.w, height=a.h, muscle=a.muscle, hud=False,
                                 dist_scale=a.dist_scale, fovy=a.fovy,
                                 geom_groups=([int(x) for x in a.geom_groups.split(",") if x.strip()]
                                              if a.geom_groups else None),
                                 **({"camera": cam} if cam else {}))
    frames = np.linspace(0, (i1 - i0) - 1, a.poses).round().astype(int).tolist()
    pngs = renderer.snapshots(clip, f"{tmpd}/p", frames=frames, opt=opt)
    composite(pngs, a.out, alpha_lo=a.alpha_lo)
    print(f"wrote {a.out}  ({a.poses} poses from frames {i0}..{i1 - 1} of {n_total})")


if __name__ == "__main__":
    main()
