"""python -m diffneusim.model.osim model.osim [out_dir] [options]: an OpenSim model file into a body directory (diffneusim.model.osim).
Angles are in degrees here. It prints what the import changed and refuses what the engine cannot carry."""
import argparse
import math

from diffneusim.model import osim
from diffneusim.model.osim import fit


def _range(text):
    name, eq, r = text.partition("=")
    lo, colon, hi = r.partition(":")
    if not (name and eq and colon):
        raise argparse.ArgumentTypeError(f"{text!r}: COORDINATE=LO:HI in degrees, for example knee_angle_r=-70:0")
    return name, (math.radians(float(lo)), math.radians(float(hi)))


def _tolerance(text):
    who, colon, r = text.rpartition(":")
    pairs = [p.partition("=") for p in r.split(",")]
    if not all(k in fit.TOLERANCE and v for k, _, v in pairs) or (colon and not who):
        raise argparse.ArgumentTypeError(f"{text!r}: [MUSCLE:]KEY=MILLIMETRES,... with the keys {', '.join(fit.TOLERANCE)}")
    return who, {k: float(v) / 1e3 for k, _, v in pairs}


def parser():
    p = argparse.ArgumentParser(prog="python -m diffneusim.model.osim", description="Compile an OpenSim 4.x model file into a body directory.")
    p.add_argument("osim", help="the .osim file")
    p.add_argument("out_dir", nargs="?", help="the body directory to write (default: a folder with the model's name here)")
    p.add_argument("--name", help="the body's name (default: the file's)")
    p.add_argument("--nsub", type=int, default=5, help="substeps of a control step (default 5)")
    p.add_argument("--approx-joints", default="exact", choices=("exact", "fixed_hinge", "refuse"),
                   help="a joint whose centre moves with its angle: exact (default), the nearest fixed hinge, or refuse it")
    p.add_argument("--range", action="append", default=[], type=_range, metavar="COORDINATE=LO:HI",
                   help="degrees that joints and paths are approximated over, in place of the file's range (repeatable); a muscle path is within the "
                        "tolerance over it or refused, while the file's ranges may be narrowed, with a warning")
    p.add_argument("--unlock", action="append", default=[], metavar="COORDINATE", help="free a coordinate the file locks (repeatable)")
    p.add_argument("--lock", action="append", default=[], metavar="COORDINATE", help="hold a coordinate at its default (repeatable)")
    p.add_argument("--leave-out", action="append", default=[], metavar="NAME", help="a force or constraint, or a class of them, to import without")
    for k, what in (("contact", "the contacts' settings, needed when the model has contacts"), ("limits", "make the coordinates' ranges stops")):
        p.add_argument(f"--{k}", type=float, nargs=7, metavar=("TIMECONST", "DAMPRATIO", "DMIN", "DMAX", "WIDTH", "MIDPOINT", "POWER"),
                       help=f"{what} (MuJoCo's solref and solimp)")
    p.add_argument("--path-tolerance", action="append", default=[], type=_tolerance, metavar="[MUSCLE:]KEY=MM,...",
                   help="what a fitted path may be off, for all muscles or one (repeatable); keys: " +
                        ", ".join(f"{k} ({v * 1e3:g})" for k, v in fit.TOLERANCE.items()))
    p.add_argument("--geometry", action="append", default=[], metavar="FOLDER", help="a folder with mesh files (repeatable)")
    p.add_argument("--no-geometry", action="store_true", help="import without meshes")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    soft = {k: None if v is None else dict(solref=tuple(v[:2]), solimp=tuple(v[2:])) for k, v in (("contact", a.contact), ("limits", a.limits))}
    tolerance = {}
    for who, t in a.path_tolerance:
        (tolerance.setdefault(who, {}) if who else tolerance).update(t)
    out = osim.compile(a.osim, a.out_dir, name=a.name, nsub=a.nsub, approx_joints=a.approx_joints, ranges=dict(a.range), unlock=a.unlock,
                       lock=a.lock, leave_out=a.leave_out, path_tolerance=tolerance, geometry=False if a.no_geometry else a.geometry, **soft)
    print(osim.summary(out["report"]))
    print(f"wrote {out['body_dir']}: diffneusim.Model.load({str(out['body_dir'])!r})")


if __name__ == "__main__":
    main()
