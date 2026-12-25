"""The position of a joint that follows another joint's coordinate q along a curve (core/soft/curve14.h): a piecewise polynomial of degree
4 at most, as rows [x0, c0, c1, c2, c3, c4], f(q) = sum_k c_k (q - x0)^k. Row i >= 1 holds from its own x0 on, row 0 below row 1's (its x0
is only the point it is written about). The law holds them as a driven body's "curve", the .dnmodel as its coupling's."""
import math

import numpy as np

WORDS = 6


def value(rows, q, derivative=0):
    """f (or its derivative of that order) at q, a number or an array"""
    r, q = np.asarray(rows, np.float64), np.asarray(q, np.float64)
    i = (q[..., None] >= r[1:, 0]).sum(-1)
    x, c = q - r[i, 0], r[i, 1:]
    out = np.zeros(q.shape)
    for k in range(4, derivative - 1, -1):
        out = out * x + math.perm(k, derivative) * c[..., k]
    return out


def coupled(c, q, derivative=0):
    """a coupled joint's position (or that derivative of it) from its .dnmodel entry c, whose coef are the five of 1, q, .. q^4 or whose
    curve the rows, at the master's coordinate q: a torch tensor (the result has its shape, type and device)"""
    import torch
    rows = torch.tensor(c["curve"] if "curve" in c else [[0.0, *c["coef"]]], dtype=q.dtype, device=q.device)
    r = rows[(q[..., None] >= rows[1:, 0]).sum(-1)]
    x, out = q - r[..., 0], torch.zeros_like(q)
    for k in range(4, derivative - 1, -1):
        out = out * x + math.perm(k, derivative) * r[..., 1 + k]
    return out


def bent(rows):
    """whether the curve is more than one line"""
    return len(rows) > 1 or any(any(r[3:]) for r in rows)


def about(row, x0):
    """the row's polynomial written about x0"""
    h, c = x0 - row[0], row[1:]
    return [x0, *(sum(c[n] * math.comb(n, k) * h ** (n - k) for n in range(k, 5)) for k in range(5))]


def of_line(rows, slope, offset):
    """the curve of a line of the coordinate, f(slope q + offset), slope not 0"""
    if slope < 0:   # the pieces in the other order, each about its other end
        rows = [rows[-1], *(about(r, up[0]) for r, up in zip(rows[-2::-1], rows[:0:-1]))]
    return [[(r[0] - offset) / slope, *(c * slope**k for k, c in enumerate(r[1:]))] for r in rows]


def scaled(rows, scale, offset):
    """the curve scale f(q) + offset"""
    return [[r[0], scale * r[1] + offset, *(scale * c for c in r[2:])] for r in rows]


def piece(rows, q):
    """the row that holds at q"""
    return rows[sum(q >= r[0] for r in rows[1:])]


def powers(rows):
    """a curve of one row as the five coefficients of 1, q, .. q^4 (MuJoCo's polycoef at zero references)"""
    assert len(rows) == 1, "powers: a curve of one polynomial"
    x0, *c = rows[0]
    return [sum(c[n] * math.comb(n, k) * (-x0) ** (n - k) for n in range(k, 5)) for k in range(5)]


def axes(rows):
    """a point's curve, rows [x0, c0 .. c4] with an [x, y, z] for each c, as one curve an axis"""
    return [[[r[0], *(c[a] for c in r[1:])] for r in rows] for a in range(3)]


def place(rows, q):
    """the point a point's curve gives at q: [3] at a number, [n][3] at n of them"""
    return np.stack([value(r, q) for r in axes(rows)], -1)


def check(rows, what, rate=True):
    """refuse a table that is not a curve: six finite numbers a row, rising breaks, and a position and a rate without a jump (a jump of a
    joint's rate would be an impact at that angle, so only a massless point's curve is checked without it; the curvature may jump, as
    where a spline goes on straight)"""
    r = np.asarray(rows, np.float64)
    assert r.ndim == 2 and len(r) >= 1 and r.shape[1] == WORDS and np.isfinite(r).all(), f"{what}: a curve's rows are [x0, c0, c1, c2, c3, c4]"
    assert (np.diff(r[1:, 0]) > 0).all(), f"{what}: a curve's breaks rise"
    for i in range(1, len(r)):
        x = r[i, 0]
        for d, name in ((0, "position"), (1, "rate"))[:1 + rate]:
            a, b = value(r[i - 1:i], x, d), value(r[i:i + 1], x, d)
            assert abs(a - b) <= 1e-9 * (1 + abs(b)), f"{what}: the curve's {name} jumps from {float(a)!r} to {float(b)!r} at {x!r}"
