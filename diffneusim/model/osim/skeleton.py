"""An OpenSim model's joints as the engine's: hinges and slides at the origin of the body they move.

    seg = skeleton.build(model, ranges, approx_joints="exact")      # one Segment per body, parents first

A segment's frame D has its OpenSim body's orientation and its origin at the joint (a point of the body), because the engine's joints sit
at their body's origin. The joint X_FM = [R(a1, f1) R(a2, f2) R(a3, f3) | sum f_k a_k] becomes slides, then hinges, on that one body: a
function that is a line of slope 1 in its coordinate is a hinge or a slide of that very coordinate; one that is another line or a curve of
it (a knee's centre and secondary turns, SimmSplines of its angle) is a hinge or a slide that follows it (diffneusim.model.joint_curve),
adding no coordinate. A function's value at 0 is turned into the body's fixed pose. What the engine has no joint for is refused, by name.
approx_joints: "exact"; "fixed_hinge", which puts the nearest fixed hinge in place of a joint with curves, for a smaller tree, its error
measured and reported; "refuse", which refuses those joints."""
import numpy as np

from diffneusim.model import joint_curve
from diffneusim.model.osim.reader import Composed, Linear, Polynomial, SimmSpline, apply, compose, rot

APPROX = ("exact", "fixed_hinge", "refuse")
UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])   # OpenSim's ground (y up) into the engine's (z up)


class Segment:
    """a body's place in the engine's tree. origin: D's origin in the OpenSim body; pos, R: D in the parent segment's frame at zero
    coordinates; joints: [dict(name, type, axis, coordinate, rate, curve)], coordinate the free coordinate it follows, its position rate
    times that (rate 1 and that name: its own), or, where curve is not None, the curve's value (rate: its rate at 0)"""

    def __init__(self, name, parent):
        self.name, self.parent, self.joints, self.approximated = name, parent, [], None


def terms(model, j):
    """a joint's functions of the free coordinates: rotations and translations as [(axis, OpenSim coordinate, free coordinate or None,
    function)]"""
    def one(axis, c, f):
        if c is None:
            return axis, None, None, f
        s, g = model.source(c)
        h = compose(f, g)
        return (axis, c, None, Linear(0.0, float(h(np.zeros(1))[0]))) if s is None else (axis, c, s, h)
    return [one(*t) for t in j.rotations], [one(*t) for t in j.translations]


def drivers(model, j, rots, slides):
    """{the joint's own coordinate: ("hinge" or "slide", k)}: the first axis whose line in it has slope 1 or -1 is its hinge or slide"""
    drive = {}
    for kind, ts in (("hinge", rots), ("slide", slides)):
        for k, (axis, c, s, f) in enumerate(ts):
            if s is not None and isinstance(f, Linear) and model.coordinates[s].joint == j.name and abs(abs(f.slope) - 1) < 1e-12:
                drive.setdefault(s, (kind, k))
    return drive


def curve(f):
    """the function as an engine curve's rows (diffneusim.model.joint_curve), or None: a line, a polynomial of degree 4 at most, a
    SimmSpline (its cubics, and its end slopes' lines outside), and those of a line or scaled by one"""
    if isinstance(f, Linear):
        return [[0.0, f.offset, f.slope, 0.0, 0.0, 0.0]]
    if isinstance(f, Polynomial) and len(f.c) <= 5:
        return [[0.0, *map(float, f.c[::-1]), *[0.0] * (5 - len(f.c))]]
    if isinstance(f, SimmSpline):
        r = [[float(v) for v in v] + [0.0] for v in zip(f.x, f.y, f.b, f.c, f.d)]
        return [[*r[0][:3], 0.0, 0.0, 0.0], *r[:-1], [*r[-1][:3], 0.0, 0.0, 0.0]]
    if isinstance(f, Composed):
        of = curve(f.inner if isinstance(f.outer, Linear) else f.outer)
        if of is not None and isinstance(f.outer, Linear):
            return joint_curve.scaled(of, f.outer.slope, f.outer.offset)
        if of is not None and isinstance(f.inner, Linear):
            return joint_curve.of_line(of, f.inner.slope, f.inner.offset)
    return None


def _kind(f):
    """a function no curve holds, in words"""
    if isinstance(f, Composed):
        return f"{_kind(f.outer)} of {_kind(f.inner)}"
    if isinstance(f, Polynomial):
        return f"a polynomial of degree {len(f.c) - 1}"
    return {"Linear": "a line", "SimmSpline": "a SimmSpline", "PiecewiseLinear": "a PiecewiseLinearFunction, whose rate jumps,"}[type(f).__name__]


def misfit(model, j, rots, slides, curves):
    """why the engine has no joint for these functions, or None; curves: whether a joint that follows a curve of its coordinate is taken"""
    drive = drivers(model, j, rots, slides)
    for kind, ts in (("hinge", rots), ("slide", slides)):
        for k, (axis, c, s, f) in enumerate(ts):
            if s is None or drive.get(s) == (kind, k):
                continue
            if not isinstance(f, Linear) and (not curves or curve(f) is None):
                return f"its {'turn' if kind == 'hinge' else 'centre'} follows {_kind(f) if curves else 'a curve'} of {s!r}"
            if model.coordinates[s].joint == j.name and s not in drive:
                return f"no axis turns or slides by {s!r} itself" + (f" (a rate of {f.slope:g})" if isinstance(f, Linear) else "")
    return None


def build(model, ranges, approx_joints="exact"):
    """the segments of the model's bodies, parents first (see the module doc)"""
    assert approx_joints in APPROX, f"approx_joints is one of {list(APPROX)}, got {approx_joints!r}"
    segs, bad = {}, []
    for j in model.joints:
        b, parent = j.child.body, j.parent.body
        assert j.cls in ("CustomJoint", "WeldJoint", "PinJoint", "SliderJoint", "PlanarJoint", "GimbalJoint", "UniversalJoint", "BallJoint",
                         "FreeJoint"), j.cls
        rots, slides = terms(model, j)
        why = misfit(model, j, rots, slides, approx_joints == "exact")
        s = segs[b] = Segment(b, parent)
        if why is None:
            _exact(model, j, s, rots, slides)
        elif approx_joints == "exact":
            bad.append(f"  {j.name}: {why}")
            continue
        else:
            who = {t[2] for t in rots + slides} - {None}
            assert len(who) == 1, f"{model.what}: joint {j.name!r}: {why}, and it moves with {sorted(who)}: not in the engine"
            c = who.pop()
            lo, hi = ranges(c, f"joint {j.name!r}")
            fit = fixed_hinge(model, j, c, lo, hi)
            if approx_joints == "refuse":
                bad.append(f"  {j.name}: {why}; a fixed hinge would be off by up to {fit['error_mm']:.2f} mm and "
                           f"{fit['error_deg']:.2f} degrees over {np.degrees(lo):.0f} to {np.degrees(hi):.0f} degrees")
            s.approximated = fit
            s.origin, s.pos, s.R = fit["child_point"], fit["parent_point"], fit["R0"]
            own = model.coordinates[c].joint == j.name
            s.joints = [dict(name=c if own else j.coordinates[0], type="hinge", axis=fit["axis"], coordinate=c, rate=fit["rate"], curve=None)]
        if parent == "ground":
            s.pos, s.R = UP @ s.pos, UP @ s.R
        elif not bad:   # (the parent of a refused joint's body may have no place yet)
            s.pos = s.pos - segs[parent].origin
    assert not bad or approx_joints != "exact", (
        f"{model.what}: joints the engine has no exact joint for:\n" + "\n".join(bad) + "\nA joint may follow its coordinate along lines, "
        "polynomials of degree 4 at most and SimmSplines. Pass approx_joints=\"fixed_hinge\" to import with the nearest hinge in its place "
        "(its error is in the report).")
    assert not bad, (f"{model.what}: joints that are no fixed hinge:\n" + "\n".join(bad) +
                     "\nPass approx_joints=\"exact\" (the default) to import them as they are, or \"fixed_hinge\" to import with those hinges "
                     "(ranges={coordinate: (lo, hi)} narrows the range they are fitted over). Muscle lengths and moment arms are fitted to the "
                     "exact joint either way.")
    order = [n for s in segs.values() for n in s.joints]
    names = [n["name"] for n in order]
    assert len(set(names)) == len(names), f"{model.what}: joint names {sorted(n for n in names if names.count(n) > 1)} given twice"
    return segs


def _exact(model, j, s, rots, slides):
    F, M = j.parent, j.child
    s.origin = M.p
    at0 = lambda f: float(np.asarray(f(np.zeros(1))).ravel()[0])  # noqa: E731   (the constant part: the value at 0)
    # C[k]: the constant turn after axis k; everything constant is moved to the left of the turns
    consts = [np.eye(3) if t[2] is not None and at0(t[3]) == 0 else rot(t[0], at0(t[3])) for t in rots]
    after = M.R.T
    axes = [None] * len(rots)
    for k in range(len(rots) - 1, -1, -1):
        after = consts[k] @ after
        axes[k] = after.T @ rots[k][0]
    s.R = F.R @ after
    s.pos = F.p + F.R @ sum((at0(t[3]) * t[0] for t in slides), np.zeros(3))
    drive, used = drivers(model, j, rots, slides), {}

    def add(kind, k, axis, c, src, f):
        if drive.get(src) == (kind, k):
            s.joints.append(dict(name=src, type=kind, axis=axis * np.sign(f.slope), coordinate=src, rate=1.0, curve=None))
        else:
            n = used[src] = used.get(src, 0) + 1
            follows = c if c != src and n == 1 else f"{c}_{n}"
            rows = None if isinstance(f, Linear) else joint_curve.scaled(curve(f), 1.0, -at0(f))
            s.joints.append(dict(name=follows, type=kind, axis=axis, coordinate=src, curve=rows,
                                 rate=f.slope if rows is None else float(joint_curve.value(rows, 0.0, 1))))
    for k, (axis, c, src, f) in enumerate(slides):
        if src is not None:
            add("slide", k, s.R.T @ F.R @ axis, c, src, f)
    for k, (axis, c, src, f) in enumerate(rots):
        if src is not None:
            add("hinge", k, axes[k], c, src, f)


def position(h, q):
    """a segment joint's own position at its coordinate's value q"""
    return h["rate"] * q if h["curve"] is None else joint_curve.value(h["curve"], q)


# ---------------------------------------------------------------------------------------------------------------------------------
# the nearest fixed hinge

def _exp(w):
    t = float(np.linalg.norm(w))
    return np.eye(3) if t < 1e-14 else rot(w / t, t)


def _log(R):
    """the rotation vectors of R [n, 3, 3], angles below pi"""
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1) / 2
    s, c = np.linalg.norm(v, axis=1), (np.trace(R, axis1=1, axis2=2) - 1) / 2
    return v * np.where(s > 1e-12, np.arctan2(s, c) / np.where(s > 1e-12, s, 1.0), 1.0)[:, None]


def motion(model, j, c, q):
    """the child body in its parent's frame over the values q of the free coordinate c: R [n, 3, 3], p [n, 3]"""
    R, d = model.joint_motion(j, model.complete({c: q}))
    R = np.broadcast_to(j.parent.R @ R @ j.child.R.T, (len(q), 3, 3))
    return R, j.parent.p + d @ j.parent.R.T - apply(R, j.child.p)


def fixed_hinge(model, j, c, lo, hi, n=121):
    """the hinge nearest the joint's motion over c in [lo, hi]: the turn R0 Rot(axis, rate c) about a point fixed in both bodies, least
    squares in the places of the joint's centre, the child's mass centre and the joints below it, and in the places of the child's mass
    (a turn error w moves it by w' I w / m in the mean square). The joint's own coordinate keeps rate 1, so the coordinate stays OpenSim's;
    a joint that follows another joint's coordinate has its rate fitted"""
    b = j.child.body
    own = model.coordinates[c].joint == j.name
    body = model.bodies[b]
    xx, yy, zz, xy, xz, yz = body["inertia"]
    val, vec = np.linalg.eigh(np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) / body["mass"] if body["mass"] > 0 else np.zeros((3, 3)))
    spread = np.sqrt(np.maximum(val, 0))[:, None] * vec.T
    x = np.stack([j.child.p, body["com"]] + [k.parent.p for k in model.joints if k.parent.body == b])
    q = np.linspace(lo, hi, n)
    R, p = motion(model, j, c, q)
    y = np.einsum("nij,kj->nki", R, x) + p[:, None]                     # where the points go
    ref = (lo + hi) / 2
    Rm = motion(model, j, c, np.array([ref]))[0][0]
    turn = _log(np.einsum("ji,njk->nik", R[n // 4], R[3 * n // 4][None]))[0]
    assert np.linalg.norm(turn) > 1e-6, f"{model.what}: joint {j.name!r} does not turn over {c!r} in [{lo:g}, {hi:g}]"
    a0 = turn / np.linalg.norm(turn)
    e1 = np.cross(a0, np.eye(3)[np.abs(a0).argmin()])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a0, e1)

    def unpack(t):
        a = a0 + t[3] * e1 + t[4] * e2
        return Rm @ _exp(t[:3]), a / np.linalg.norm(a), 1.0 if own else t[5]

    def residual(t):
        Rr, a, s = unpack(t)
        H = Rr @ rot(a, s * (q - ref))
        # the points cf + H (x - ct) are linear in the hinge's places cf (parent) and ct (child)
        A = np.concatenate([np.tile(np.eye(3), (n * len(x), 1)), -np.repeat(H, len(x), 0).reshape(-1, 3)], 1)
        r = (y - np.einsum("nij,kj->nki", H, x)).reshape(-1)
        z = np.linalg.lstsq(A, r, rcond=1e-10)[0]
        return np.concatenate([(A @ z - r) / np.sqrt(len(x)), (_log(np.einsum("nji,njk->nik", H, R)) @ spread.T).ravel()]), H, z

    t = np.zeros(5 if own else 6)
    if not own:
        t[5] = np.linalg.norm(turn) / (q[3 * n // 4] - q[n // 4])
    r, mu = residual(t)[0], 1e-3
    for _ in range(100):   # Levenberg-Marquardt
        J = np.stack([(residual(t + d)[0] - residual(t - d)[0]) / 2e-6 for d in 1e-6 * np.eye(len(t))], 1)
        H = J.T @ J
        step = np.linalg.solve(H + mu * np.diag(np.diag(H) + 1e-12), -J.T @ r)
        new = residual(t + step)[0]
        if new @ new < r @ r:
            done = r @ r - new @ new < 1e-14 * (r @ r) or np.linalg.norm(step) < 1e-12
            t, r, mu = t + step, new, mu / 10
            if done:
                break
        else:
            mu *= 10
            if mu > 1e8:
                break
    _, H, z = residual(t)
    Rr, a, s = unpack(t)
    off = np.linalg.norm(z[:3] + np.einsum("nij,nkj->nki", H, np.broadcast_to(x - z[3:], (n, *x.shape))) - y, axis=2)
    ang = np.degrees(np.linalg.norm(_log(np.einsum("nji,njk->nik", H, R)), axis=1))
    return dict(joint=j.name, body=b, coordinate=c, range=[float(lo), float(hi)], axis=a, rate=float(s), R0=Rr @ rot(a, -s * ref),
                parent_point=z[:3], child_point=z[3:], error_mm=float(off.max() * 1e3), rms_mm=float(np.sqrt(np.mean(off**2)) * 1e3),
                error_deg=float(ang.max()), rms_deg=float(np.sqrt(np.mean(ang**2))))
