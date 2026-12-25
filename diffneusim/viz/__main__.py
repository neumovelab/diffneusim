"""python -m diffneusim.viz write BODY STATES.npz OUT.dnrec [--forces]   states (q, qd, lce, activation, dt) -> a record
   python -m diffneusim.viz view PATH [--shot PNG] [--frame N] [--look LOOK]    a record or a body in the viewer (or one frame)
   python -m diffneusim.viz bodies                                              the shipped bodies"""
import argparse

import numpy as np

from diffneusim.model import bodies
from diffneusim.viz import looks
from diffneusim.viz.record import view, write_record


def main():
    ap = argparse.ArgumentParser(prog="python -m diffneusim.viz", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="states from any simulator (.npz) -> a record")
    w.add_argument("body", help="a shipped body's name (see `bodies`) or a .dnmodel path")
    w.add_argument("states", help=".npz with q, qd, dt and, for a muscle body, lce and activation")
    w.add_argument("out", help="the record to write (.dnrec)")
    w.add_argument("--forces", action="store_true", help="with the ground reaction and the muscles' forces, worked out by the engine from its states (a C++ compiler once)")
    w.add_argument("--caption", action="append", help="a caption line (repeat for more)")
    v = sub.add_parser("view", help="open a record or a body")
    v.add_argument("path")
    v.add_argument("--shot", help="render one frame to this PNG instead of opening a window")
    v.add_argument("--frame", type=int, default=0)
    looks.add_arguments(v)
    sub.add_parser("bodies", help="list the shipped bodies")
    a = ap.parse_args()
    if a.cmd == "write":
        with np.load(a.states) as z:
            states = {k: z[k] for k in z.files}
        info = write_record(a.body, states, a.out, caption=a.caption, forces=a.forces)
        print(f"wrote {a.out}: {info['frames']} frames, {info['muscles']} muscles, dt {info['dt']}")
    elif a.cmd == "view":
        out = view(a.path, shot=a.shot, frame=a.frame, **looks.options(a))
        if out:
            print(f"wrote {out}")
    else:
        for name, p in sorted(bodies().items()):
            print(f"{name:12s} {p.name}")


if __name__ == "__main__":
    main()
