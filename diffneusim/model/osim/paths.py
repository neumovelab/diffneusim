"""A muscle's path length over many poses at once, as OpenSim lays the path: straight between its active points and over its wrap objects.

    r = paths.path(model, model.muscles["soleus_r"], model.pose(q), q)     # length [n], active points [n, points], wraps in use [n, wraps]

Which segment of a path wraps, on which side and when follows OpenSim 4.6's GeometryPath.cpp (applyWrapObjects), WrapCylinder.cpp and
WrapSphere.cpp (https://github.com/opensim-org/opensim-core, Apache License 2.0), rewritten here for arrays of poses. Three numbers are
computed better than there:
  - the length over a cylinder is exact (tangent lines and helix unroll to one straight line); OpenSim turns the tangent points in steps
    until they are within 0.1 degrees, which leaves up to about half a millimetre;
  - a path the long way round a cylinder has the arc r (2 pi - angle) in both senses; OpenSim's has r (2 pi + angle) in one of them;
  - a path's length is the length between the wrap points it ends with. OpenSim's has, for a path over two or more objects, a wrap's
    arc from before its neighbour's last move."""
import numpy as np

from diffneusim.model.osim.reader import CONDITIONAL_TOL, apply

NO_WRAP, WRAPPED, MANDATORY, INSIDE = 0, 1, 2, 3   # WrapObject.h WrapAction
PASSES, SETTLED = 8, 0.0005                        # applyWrapObjects: at most 8 passes, done once the length moves less than 0.5 mm


def _sign(a):
    return np.where(a >= 0, 1, -1)   # SimmMacros.h DSIGN


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _unit(a):
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.where(n > 0, n, 1.0)


def points(model, muscle, X, q):
    """the path points in the ground [n, points, 3] and which are active [n, points] (a conditional point inside its range)"""
    n = len(next(iter(q.values())))
    P, A = np.zeros((n, len(muscle.points), 3)), np.ones((n, len(muscle.points)), bool)
    for i, pt in enumerate(muscle.points):
        R, p = X[pt.body]
        x = pt.place(q, model.coordinates)
        P[:, i] = p + (R @ x if x.ndim == 1 else apply(R, x))
        if pt.range is not None:
            c = q[pt.coordinate]
            A[:, i] = (c >= pt.range[0] - CONDITIONAL_TOL) & (c <= pt.range[1] + CONDITIONAL_TOL)
    return P, A


def cylinder(P1, P2, w):
    """a segment P1 P2 (in the cylinder's frame, its axis z) over the cylinder w: the code, the two tangent points and the arc between them"""
    r, xy = w.radius, slice(0, 2)
    h1, h2 = np.hypot(P1[:, 0], P1[:, 1]), np.hypot(P2[:, 0], P2[:, 1])
    inside = (h1 < r) | (h2 < r)
    h1, h2 = np.where(inside, 2 * r, h1), np.where(inside, 2 * r, h2)   # (those rows' numbers are not used)
    d = P2 - P1
    a = _dot(d[:, xy], d[:, xy])
    t = -_dot(P1[:, xy], d[:, xy]) / np.where(a > 0, a, 1.0)
    near = P1 + t[:, None] * d                                          # the line's point nearest the axis
    hit = (_dot(near[:, xy], near[:, xy]) < r * r) & (t > 0) & (t < 1)

    def tangents(P, h):
        u, s = P[:, xy] / h[:, None], (r / h)[:, None]
        v, c = np.stack([-u[:, 1], u[:, 0]], 1), np.sqrt(np.maximum(1 - s * s, 0))
        return r * (s * u + c * v), r * (s * u - c * v)
    (a1, b1), (a2, b2) = tangents(P1, h1), tangents(P2, h2)
    far = np.zeros(len(P1), bool)
    if w.quadrant is None:   # the pair of tangent points nearest each other
        code = np.where(hit, MANDATORY, NO_WRAP)
        k = np.stack([_dot(a1, a2), _dot(a1, b2), _dot(b1, a2), _dot(b1, b2)], 1).argmax(1)
        t1, t2 = np.where((k < 2)[:, None], a1, b1), np.where((k % 2 == 0)[:, None], a2, b2)
    else:
        i, s = w.quadrant
        assert i < 2, f"wrap object {w.name!r}: a quadrant along the cylinder's own axis"
        on = (_sign(P1[:, i]) == s) | (_sign(P2[:, i]) == s)
        cross = (_sign(P1[:, i]) != _sign(P2[:, i])) & (_sign(near[:, i]) != s)
        code = np.where(on, np.where(hit, MANDATORY, np.where(cross, WRAPPED, NO_WRAP)), WRAPPED)
        # the turn (a1, b2) or (b1, a2) whose points lie on the constrained side
        A1, B1, A2, B2 = (_sign(v[:, i]) == s for v in (a1, b1, a2, b2))
        wide = np.arccos(np.clip(_dot(a1, b2) / r**2, -1, 1)) > np.arccos(np.clip(_dot(b1, a2) / r**2, -1, 1))
        first = np.where(A1 & B1, ~A2, np.where(A1, True, np.where(B1, False, np.where(A2, False, np.where(B2, True, wide)))))
        t1, t2 = np.where(first[:, None], a1, b1), np.where(first[:, None], b2, a2)
        far = _dot(t1 + t2, (t1 - P1[:, xy]) + (t2 - P2[:, xy])) < 0
    turn = np.abs(np.arctan2(t1[:, 0] * t2[:, 1] - t1[:, 1] * t2[:, 0], _dot(t1, t2)))
    turn = np.where(far, 2 * np.pi - turn, turn)
    e1, e2 = np.sqrt(np.maximum(h1**2 - r * r, 0)), np.sqrt(np.maximum(h2**2 - r * r, 0))
    flat = e1 + e2 + r * turn                                           # unrolled, the path is straight: its height rises evenly along flat
    flat = np.where(flat > 0, flat, 1.0)
    z1, z2 = P1[:, 2] + d[:, 2] * e1 / flat, P2[:, 2] - d[:, 2] * e2 / flat
    code = np.where((np.abs(z1) > w.length / 2) & (np.abs(z2) > w.length / 2), NO_WRAP, code)
    return (np.where(inside, INSIDE, code), np.concatenate([t1, z1[:, None]], 1), np.concatenate([t2, z2[:, None]], 1),
            np.hypot(r * turn, z2 - z1))


def sphere(P1, P2, w):
    """a segment P1 P2 (in the sphere's frame) over the sphere w, as cylinder. A turn over the far side counts with its length (OpenSim
    enters it with a negative one)"""
    r = w.radius
    h1, h2 = np.linalg.norm(P1, axis=1), np.linalg.norm(P2, axis=1)
    inside = (h1 < r) | (h2 < r)
    h1, h2 = np.where(inside, 2 * r, h1), np.where(inside, 2 * r, h2)
    d = P1 - P2
    a, b = _dot(d, d), 2 * _dot(P2, d)
    disc = b * b - 4 * a * (_dot(P2, P2) - r * r)
    root, a = np.sqrt(np.maximum(disc, 0)), np.where(a > 0, a, 1.0)
    l1, l2 = (-b + root) / (2 * a), (-b - root) / (2 * a)
    meets = (disc >= 0) & (l1 > 0) & (l1 < 1) & (l2 > 0) & (l2 < 1)     # the segment cuts the sphere
    n = np.cross(_unit(d), _unit(P2))
    assert not np.any(meets & ~inside & (np.linalg.norm(n, axis=1) < 1e-5)), (
        f"wrap object {w.name!r}: a path through the sphere's centre has no side to wrap on")
    n = _unit(n)

    def tangents(P, h):
        y, s = -P / h[:, None], (r / h)[:, None]
        z, c = np.cross(n, y), np.sqrt(np.maximum(1 - s * s, 0))
        k = (h[:, None] * c)
        return P + k * (c * y + s * z), P + k * (c * y - s * z)
    (a1, b1), (a2, b2) = tangents(P1, h1), tangents(P2, h2)
    k = np.stack([_dot(a1, a2), _dot(a1, b2), _dot(b1, a2), _dot(b1, b2)], 1).argmax(1)
    t1, t2 = np.where((k < 2)[:, None], a1, b1), np.where((k % 2 == 0)[:, None], a2, b2)
    code, far = np.where(meets, WRAPPED, NO_WRAP), np.zeros(len(P1), bool)
    if w.quadrant is not None:
        i, s = w.quadrant
        S1, S2 = _sign(P1[:, i]) == s, _sign(P2[:, i]) == s
        t = _dot(P1, d) / a
        near = P1 - t[:, None] * d
        hit = (_dot(near, near) < r * r) & (t > 0) & (t < 1)
        on = np.where(hit, MANDATORY, np.where((S1 != S2) & (_sign(near[:, i]) != s), WRAPPED, NO_WRAP))
        code = np.where(meets & (S1 | S2), on, code)
        c = -(P1 + P2)
        u1, u2 = (_dot(a1 - b1, c) > 0)[:, None], (_dot(a2 - b2, c) > 0)[:, None]
        g1, g2, o1, o2 = np.where(u1, a1, b1), np.where(u2, a2, b2), np.where(u1, b1, a1), np.where(u2, b2, a2)
        flip = (s * ((g1 - P1) + (g2 - P2))[:, i] < 0)[:, None]
        g1, g2 = np.where(flip, o1, g1), np.where(flip, o2, g2)
        side = ~(S1 & S2)                                              # an end on the unconstrained side: the turn is picked by the side
        t1, t2 = np.where(side[:, None], g1, t1), np.where(side[:, None], g2, t2)
        far = side & (_dot(t1 + t2, (t1 - P1) + (t2 - P2)) < 0)
    turn = np.arctan2(np.linalg.norm(np.cross(t1, t2), axis=1), _dot(t1, t2))
    return np.where(inside, INSIDE, code), t1, t2, r * np.where(far, 2 * np.pi - turn, turn)


def _root(au, a2):
    """the greatest root t of sum (au_i / (t + a2_i))^2 = 1 for the columns of au [3, n] >= 0: Newton's steps on 1 / |r|, which is nearly
    straight in t, from the left of the root. In place: a fan asks for many"""
    t = np.where(au > 0, au - a2, -np.inf).max(0)
    base, inv, r = a2 + (au == 0), np.empty_like(au), np.empty_like(au)
    for _ in range(100):
        np.reciprocal(np.add(base, t, out=inv), out=inv)
        np.multiply(au, inv, out=r)
        np.multiply(r, r, out=r)
        size = r[0] + r[1] + r[2]
        np.multiply(r, inv, out=r)
        step = np.maximum(size / (r[0] + r[1] + r[2]) * (np.sqrt(size) - 1), 0.0)
        t += step
        if (step <= 1e-14 * a2.max()).all():
            return t
    raise AssertionError("the nearest point of an ellipsoid: no end after 100 steps")


def _nearest(U, a, flat=None):
    """the points of the ellipsoid of half axes a nearest to U [n, 3] (WrapEllipsoid.cpp findClosestPoint): x_i = a_i^2 u_i / (t + a_i^2), t the
    greatest root of sum (a_i u_i / (t + a_i^2))^2 = 1. A point on a coordinate plane, or flat [n] (the coordinate that is 0), stays in that plane"""
    zero = np.abs(U) <= ROUNDOFF
    if flat is None:   # on several planes: the one whose ellipse is the narrowest, the plane across the longest half axis
        flat = np.where(zero.any(1), np.where(zero, a, -1.0).argmax(1), -1)
    use = np.arange(3) != flat[:, None]
    au, a2 = np.where(use, a * np.abs(U), 0.0), a * a
    t = np.concatenate([_root(au[i:i + BLOCK].T.copy(), a2[:, None]) for i in range(0, len(U), BLOCK)] or [np.zeros(0)])
    D = t[:, None] + a2
    x = np.where(use, a2 * U / np.where(np.abs(D) > 0, D, 1.0), U)
    # on a second plane, across the longer half axis of the plane's ellipse and near its middle: the nearest point is off that plane
    low = use & zero & (t[:, None] < -a2)
    h = low.any(1)
    if h.any():
        k = np.where(low[h], -a, -np.inf).argmax(1)
        d = np.where(np.arange(3) == k[:, None], 1.0, a2 - a2[k][:, None])
        y = np.where(use[h], a2 * U[h] / np.where(d != 0, d, 1.0), U[h])
        in_plane = use[h] & (np.arange(3) != k[:, None])
        y[np.arange(len(k)), k] = a[k] * np.sqrt(np.maximum(1 - (np.where(in_plane, y / a, 0.0)**2).sum(1), 0))
        x[h] = y
    return x


def ellipsoid(P1, P2, w):
    """a segment P1 P2 (in the ellipsoid's frame) over the ellipsoid w, as cylinder: it wraps where it cuts the ellipsoid, in the plane through
    its ends and a point c on the surface beside it, along the ellipse in which that plane cuts the surface"""
    a, n = w.radii * (3 / w.radii.sum()), len(P1)                       # (OpenSim's scale: its tolerances and the fan's width are in it)
    P1, P2 = P1 * (3 / w.radii.sum()), P2 * (3 / w.radii.sum())
    e1, e2 = ((P1 / a)**2).sum(1) - 1, ((P2 / a)**2).sum(1) - 1
    inside = (e1 < -1e-4) | (e2 < -1e-4)
    d = P1 - P2
    f1, f2 = d / a, P2 / a
    A, B, C = _dot(f1, f1), 2 * _dot(f1, f2), _dot(f2, f2) - 1
    disc = B * B - 4 * A * C
    root, A = np.sqrt(np.maximum(disc, 0)), np.where(A > 0, A, 1.0)
    l1, l2 = (-B + root) / (2 * A), (-B - root) / (2 * A)
    hit = ~inside & (np.abs(_dot(_unit(P1), _unit(P2)) - 1) >= 1e-4) & (disc >= 0) & (l1 > 0) & (l1 < 1) & (l2 > 0) & (l2 < 1)
    t1, t2, arc = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n)
    g = np.where(hit)[0]
    if len(g):
        p1, p2 = P1[g], P2[g]
        c, near = _beside(p2 + l1[g, None] * d[g], p2 + l2[g, None] * d[g], _unit(d[g]), a, w)
        t1[g], t2[g], arc[g] = _around(p1, p2, c, near, a, e1[g], e2[g])
    k = w.radii.sum() / 3
    return np.where(inside, INSIDE, np.where(hit, MANDATORY, NO_WRAP)), t1 * k, t2 * k, arc * k


FAN, BLEND, NEAR_END, ROUNDOFF = 300, (0.7073, 0.9), 0.3, 2e-13         # WrapEllipsoid.cpp, SimmMacros.h
BLOCK = 8192                                                            # points at a time, within a core's cache


def _beside(r1, r2, along, a, w):
    """the point on the surface that sets the wrapping plane, for lines that enter the ellipsoid at r1 and leave it at r2 (WrapEllipsoid.cpp
    wrapLine): nearest to the line where it crosses the coordinate plane it is most across ("axial"), nearest to the middle of a fan of the
    shortest ways out along the line, or between the two by the line's direction ("hybrid"), or nearest to its middle ("midpoint"). Second
    result: where the path takes the nearer way round in that plane and not the point's side (an axial path whose line crosses the coordinate
    plane outside the ellipsoid)"""
    r = r2 - r1
    rows, k = np.arange(len(r)), np.abs(along).argmax(1)
    mu, t = np.abs(along)[rows, k], -r1[rows, k] / r[rows, k]
    fan = np.zeros((len(r), 1))
    if w.method == "midpoint":
        c = _nearest(r1 + 0.5 * r, a)
    else:
        x = r1 + t[:, None] * r
        x[rows, k] = 0.0
        c = _nearest(x, a, k)
    if w.method == "hybrid":
        mu = np.where(mu > BLEND[0], BLEND[0] + np.clip(np.minimum(t, 1 - t) / NEAR_END, 0, 1) * (mu - BLEND[0]), mu)
        fan = np.clip(1 - (mu - BLEND[0]) / (BLEND[1] - BLEND[0]), 0, 1)[:, None]    # how much the fan counts
        g = np.where(fan[:, 0] > 0)[0]
        out = np.zeros((len(g), 3))
        for j in range(0, len(g), 2000):
            h = g[j:j + 2000]
            x = (r1[h, None] + (np.arange(1, FAN - 1) / FAN)[:, None] * r[h, None]).reshape(-1, 3)
            out[j:j + 2000] = _unit(_nearest(x, a) - x).reshape(len(h), -1, 3).sum(1)
        f = _nearest(r1[g] + 0.5 * r[g] + _unit(out), a)
        c[g] = np.where(fan[g] < 1, _nearest((1 - fan[g]) * c[g] + fan[g] * f, a), f)
    near = (w.method == "axial") & ((t <= 0) | (t >= 1))
    if w.quadrant is not None:   # on the wrong side: mirrored, or, as far as the fan counts, nearer the plane between the sides
        i, s = w.quadrant
        g = np.where(_sign(c[:, i]) != s)[0]
        x = c[g].copy()
        x[:, i] *= fan[g, 0] - 1
        c[g] = np.where(fan[g] > 0, _nearest(x, a), x)
        near[g] = False
    return c, near


GAUSS = np.polynomial.legendre.leggauss(24)


def _around(P1, P2, c, near, a, e1, e2):
    """the path P1, tangent point, arc, tangent point, P2 in the plane through P1, P2 and c, on c's side (near: on the side away
    from the ellipsoid's middle): the two tangent points and the arc's length. Scaled by its half axes the ellipsoid is the unit sphere,
    which the plane cuts in a circle. (OpenSim steps to the tangent points from c and adds up chords of 1 mm: the arc is up to 0.01 mm longer
    here, and its steps can end elsewhere, or nowhere, for a path that a quadrant forces far round)"""
    p1, p2, x = P1 / a, P2 / a, c / a
    m = np.cross(p1 - p2, p1 - x)
    size = np.linalg.norm(m, axis=1)
    assert (size > 1e-12).all(), "a path over an ellipsoid whose plane is not defined: its surface point lies on the path's line"
    m = m / size[:, None]
    o = _dot(m, x)[:, None] * m                                         # the circle's centre and radius
    rho = np.sqrt(np.maximum(1 - _dot(o, o), 0))
    u = _unit(p2 - p1)                                                  # along the line, and from it to the path's side
    v = np.cross(m, u)
    v = v * np.where(_dot(np.where(near[:, None], p1 - o, x - p1), v) < 0, -1, 1)[:, None]

    def tangent(p, end):
        """the tangent point's angle, from u towards v, for the path's end p on the line; end: -1 the first, 1 the second"""
        y = p - o
        h = np.maximum(np.hypot(_dot(y, u), _dot(y, v)), rho)
        return np.arctan2(_dot(y, v), _dot(y, u)) + end * np.arccos(np.clip(rho / h, -1, 1))
    b1, b2 = tangent(p1, -1), tangent(p2, 1)
    b1 = b2 + np.mod(b1 - b2 + 1e-9, 2 * np.pi) - 1e-9            # the arc runs from the first point down to the second
    at = lambda b: o + rho[:, None] * (np.cos(b)[:, None] * u + np.sin(b)[:, None] * v)   # noqa: E731
    half = (b1 - b2) / 2
    b = (b1 + b2)[:, None] / 2 + half[:, None] * GAUSS[0]
    speed = np.linalg.norm(a * (np.cos(b)[..., None] * v[:, None] - np.sin(b)[..., None] * u[:, None]), axis=2) * rho[:, None]
    return np.where((e1 < 1e-4)[:, None], P1, at(b1) * a), np.where((e2 < 1e-4)[:, None], P2, at(b2) * a), half * (speed @ GAUSS[1])


WRAP = {"WrapCylinder": cylinder, "WrapSphere": sphere, "WrapEllipsoid": ellipsoid}


class _Laid:
    """the paths over the poses while the wraps are laid: slots 0..m-1 are the path points, m+2k and m+2k+1 wrap k's tangent points; seq
    lists each pose's slots in order, -1 after its end"""

    def __init__(self, P, A, K):
        n, self.m = A.shape
        self.x = np.concatenate([P, np.zeros((n, 2 * K, 3))], 1)
        self.arc = np.zeros((n, K))
        s = np.where(A, np.arange(self.m), -1)
        self.seq = np.concatenate([np.take_along_axis(s, np.argsort(~A, axis=1, kind="stable"), 1), np.full((n, 2 * K), -1)], 1)

    def remove(self, rows, k):
        s = self.seq[rows]
        gone = (s == self.m + 2 * k) | (s == self.m + 2 * k + 1)
        s = np.where(gone, -1, s)
        self.seq[rows] = np.take_along_axis(s, np.argsort(gone | (s < 0), axis=1, kind="stable"), 1)

    def insert(self, rows, after, k):
        """wrap k's two tangent points after place `after` of each row"""
        s, i = self.seq[rows], np.arange(self.seq.shape[1])[None]
        a = after[:, None]
        t = np.take_along_axis(s, np.where(i <= a, i, np.maximum(i - 2, 0)), 1)
        self.seq[rows] = np.where(i == a + 1, self.m + 2 * k, np.where(i == a + 2, self.m + 2 * k + 1, t))

    def length(self, rows):
        s = self.seq[rows]
        u, v = s[:, :-1], s[:, 1:]
        x = self.x[rows]
        r = np.arange(len(x))[:, None]
        straight = np.linalg.norm(x[r, u] - x[r, v], axis=2)
        w = (u - self.m) // 2
        over = (u >= self.m) & ((u - self.m) % 2 == 0) & (v == u + 1)
        return np.where(v < 0, 0.0, np.where(over, self.arc[rows][r, np.maximum(w, 0)] if self.arc.shape[1] else 0.0, straight)).sum(1)


def path(model, muscle, X, q):
    """the muscle's path over the poses: dict(length [n], active [n, points], wrapped [n, wraps])"""
    P, A = points(model, muscle, X, q)
    n, K = len(P), len(muscle.wraps)
    L = _Laid(P, A, K)
    on = np.zeros((n, K), bool)
    if K == 0:
        return dict(length=L.length(np.arange(n)), active=A, wrapped=on)
    names = [w.name for w, _, _ in muscle.wraps]
    assert len(set(names)) == K, f"muscle {muscle.name!r} wraps twice over one object: {names}"
    frames = []
    for w, _, _ in muscle.wraps:
        R, p = X[w.body]
        frames.append((np.broadcast_to(R @ w.R, (n, 3, 3)), np.broadcast_to(p + R @ w.p, (n, 3))))
    order, last, rows = np.tile(np.arange(K), (n, 1)), np.full(n, np.inf), np.arange(n)
    for turn in range(1 if K == 1 else PASSES):
        code = np.zeros((n, K), int)
        for i in range(K):
            for k in np.unique(order[rows, i]):
                g = rows[order[rows, i] == k]
                L.remove(g, k)
                code[g, i], on[g, k] = _lay(L, muscle, k, frames[k], A, g)
        now = L.length(rows)
        moved = np.abs(now - last[rows]) >= SETTLED
        last[rows] = now
        rows = rows[moved]
        if len(rows) == 0:
            break
        if turn == 0 and K > 1:   # the first two swap places when the first did not wrap and the second had a point inside it
            g = rows[(code[rows, 0] == NO_WRAP) & (code[rows, 1] == INSIDE)]
            order[g, 0], order[g, 1] = 1, 0
            L.remove(g, 0)
    return dict(length=last, active=A, wrapped=on)


def _lay(L, muscle, k, frame, A, g):
    """wrap k laid on the paths of poses g: on the first segment that meets it (mandatory), else on the one it lengthens least. Returns
    the last segment's code and whether it wraps"""
    w, a, b = muscle.wraps[k]
    act = A[g, a:b + 1]
    assert act.any(1).all(), f"muscle {muscle.name!r}: no active point in the range of wrap object {w.name!r}"
    first, last = a + act.argmax(1), b - act[:, ::-1].argmax(1)
    s = L.seq[g]
    s0, s1 = (s == first[:, None]).argmax(1), (s == last[:, None]).argmax(1)
    R, p = frame[0][g], frame[1][g]
    x = np.einsum("nji,nkj->nki", R, L.x[g] - p[:, None])              # every slot in the wrap object's frame
    N, r = len(g), np.arange(len(g))
    best, at, code = np.full(N, np.inf), np.full(N, -1), np.zeros(N, int)
    pts, arc, done = np.zeros((N, 2, 3)), np.zeros(N), np.zeros(N, bool)
    for c in range(int((s1 - s0).max(initial=0))):
        i = s0 + c
        u, v = s[r, np.minimum(i, s.shape[1] - 2)], s[r, np.minimum(i + 1, s.shape[1] - 1)]
        same = (u >= L.m) & (v >= L.m) & ((u - L.m) // 2 == (v - L.m) // 2)
        go = np.where((i < s1) & ~same & ~done)[0]
        if len(go) == 0:
            continue
        p1, p2 = x[go, u[go]], x[go, v[go]]
        cd, t1, t2, ar = WRAP[w.cls](p1, p2, w)
        code[go] = cd
        longer = np.linalg.norm(t1 - p1, axis=1) + ar + np.linalg.norm(t2 - p2, axis=1) - np.linalg.norm(p1 - p2, axis=1)
        take = (cd == MANDATORY) | ((cd == WRAPPED) & (longer < best[go]))
        h = go[take]
        best[h], at[h], pts[h, 0], pts[h, 1], arc[h] = longer[take], i[h], t1[take], t2[take], ar[take]
        done[go[cd == MANDATORY]] = True
    h = np.where(at >= 0)[0]
    slot = L.m + 2 * k
    L.x[g[h], slot], L.x[g[h], slot + 1] = (p[h] + apply(R[h], pts[h, j]) for j in (0, 1))
    L.arc[g[h], k] = arc[h]
    L.insert(g[h], at[h], k)
    return code, at >= 0


def variables(model, muscle):
    """the free coordinates the path's length depends on, in the model's order: those of the joints between its points and wrap objects,
    and those its moving and conditional points follow"""
    bodies = {pt.body for pt in muscle.points} | {w.body for w, _, _ in muscle.wraps}
    chains = [{j.name for j in model.chain(b)} for b in bodies]
    crossed = set.union(*chains) - set.intersection(*chains)
    cs = [c for j in model.joints if j.name in crossed for t in (j.rotations, j.translations) for _, c, _ in t if c]
    cs += [pt.coordinate for pt in muscle.points if pt.coordinate] + [c for pt in muscle.points if pt.moving for c, _ in pt.moving if c]
    src = {model.source(c)[0] for c in cs} - {None}
    return [c for c in model.free() if c in src]
