"""A muscle's path points as the engine's sites, without an approximation: a ConditionalPathPoint is on the path over an interval of a
coordinate, a MovingPathPoint's place is a curve of one (diffneusim.model.mjcf's [site] table, active and curve). OpenSim's rules
(ConditionalPathPoint.cpp, MovingPathPoint.cpp): the interval is wider by CONDITIONAL_TOL at both ends, and a moving point stays where it is
at the end of its coordinate's range. A free coordinate q drives a coupled one c = slope q + offset; the points then follow q."""
import numpy as np

from diffneusim.model import joint_curve
from diffneusim.model.osim import skeleton
from diffneusim.model.osim.reader import CONDITIONAL_TOL, Linear, compose


def _line(model, c):
    """the free coordinate c follows along a line and that line, (None, constant) for a locked one, or None for any other coupling"""
    s, g = model.source(c)
    return (s, g) if isinstance(g, Linear) and (s is None or g.slope != 0) else None


def _of(g, lo, hi):
    """the interval of the free coordinate where g is in [lo, hi]"""
    return sorted(((lo - g.offset) / g.slope, (hi - g.offset) / g.slope))


def _curve(model, pt):
    """a moving point's place in its body: (None, [3]) or (free coordinate, rows [x0, c0 .. c4] of [x, y, z]); None where it is no such curve"""
    axes, who = [], {}
    for c, f in pt.moving:
        src = (None, None) if c is None else _line(model, c)
        if src is None:
            return None
        s, g = src
        if s is None:
            at = 0.0 if c is None else np.clip(g.offset, *model.coordinates[c].bounds)
            rows = [[0.0, float(f(np.array([at]))[0]), 0.0, 0.0, 0.0, 0.0]]
        else:
            rows = skeleton.curve(compose(f, g))
            if rows is None:
                return None
            if len(rows) > 1 or any(rows[0][2:]):   # (a constant function follows nothing)
                who[c] = src
        axes.append(rows)
    if not who:
        return None, pt.p + pt.R @ np.array([a[0][1] for a in axes])
    if len(who) > 1:
        return None
    (c, (s, g)), = who.items()
    lo, hi = _of(g, *model.coordinates[c].bounds)

    def row(x, held):
        k = np.array([[joint_curve.value(a, x), 0, 0, 0, 0] if held else joint_curve.about(joint_curve.piece(a, x), x)[1:] for a in axes])
        k = k.T @ pt.R.T
        k[0] += pt.p
        return [float(x), *k.tolist()]
    breaks = sorted({r[0] for a in axes for r in a[1:] if lo < r[0] < hi})
    out = [row(lo, True)]
    for r in [*(row(x, False) for x in (lo, *breaks)), row(hi, True)]:
        if [joint_curve.about(a[0], r[0]) for a in joint_curve.axes([out[-1]])] != [a[0] for a in joint_curve.axes([r])]:   # else the same one goes on
            out.append(r)
    return s, out


def sites(model, muscle):
    """the points as [dict(pos, joint, curve, active) or None (never on the path)], pos in the point's body at coordinate 0, joint and curve of a
    moving one, active (free coordinate, lo, hi) of a conditional one; or None where a point follows a coordinate, or more than one, in a way
    these do not hold"""
    out = []
    for pt in muscle.points:
        e = dict(pos=None, joint=None, curve=None, active=None)
        if pt.moving is None:
            e["pos"] = np.asarray(pt.loc, float)
        else:
            at = _curve(model, pt)
            if at is None:
                return None
            e["joint"], place = at
            e["curve"], e["pos"] = (None, place) if e["joint"] is None else (place, joint_curve.place(place, 0.0))
        if pt.range is not None:
            src = _line(model, pt.coordinate)
            if src is None:
                return None
            s, g = src
            lo, hi = pt.range[0] - CONDITIONAL_TOL, pt.range[1] + CONDITIONAL_TOL
            if s is None:
                e = e if lo <= g.offset <= hi else None
            else:
                e["active"] = (s, *map(float, _of(g, lo, hi)))
        out.append(e)
    return out


def switches(points):
    """{free coordinate: the values at which the path of these points (sites()) changes to another one, rising}"""
    at = {}
    for e in points:
        if e is not None and e["active"] is not None:
            at.setdefault(e["active"][0], set()).update(e["active"][1:])
        if e is not None and e["curve"] is not None:
            at.setdefault(e["joint"], set()).update(r[0] for r in e["curve"][1:])
    return {c: sorted(v) for c, v in sorted(at.items())}
