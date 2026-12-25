"""Bones and muscles of the realistic look. `rounded` lays a smooth surface round the corners of a coarse bone mesh; `Anatomy` finds out how the muscles
lie on the bones, which a record does not say. Numpy only (tests/test_viz_bones.py)."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .batch import MuscleStyle, muscle_split, quat_to_mat3, sheets
from .dnrec_io import drawn_routes


def _total(at: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    return np.stack([np.bincount(at, v[:, i], n) for i in range(3)], axis=1)


class Loop:
    """Loop's subdivision (1987) of a triangle mesh with n vertices: they keep their numbers, then follows one per edge. An open edge becomes a smooth
    curve of its own, by the masks of a regular crease (Hoppe et al. 1994, "Piecewise smooth surface reconstruction", figures 3 and 4)."""

    def __init__(self, faces: np.ndarray, n: int):
        e = np.stack([faces, np.roll(faces, -1, axis=1)], axis=2).reshape(-1, 2)
        code, self.edge, self.count = np.unique(e.min(axis=1) * n + e.max(axis=1), return_inverse=True, return_counts=True)
        self.a, self.b, self.n, self.old, self.open = code // n, code % n, n, faces, self.count == 1
        E = self.edge.reshape(-1, 3) + n
        self.faces = np.stack([np.stack([faces[:, k], E[:, k], E[:, k - 1]], axis=1) for k in range(3)] + [E], axis=1).reshape(-1, 3)      # the four pieces of a
        # triangle follow one another: a graphics card works out a corner once for triangles that come close together
        ends = lambda on: np.bincount(self.a[on], minlength=n) + np.bincount(self.b[on], minlength=n)
        self.degree = np.maximum(ends(slice(None)), 1)
        self.rim = ends(self.open) == 2                                    # the vertices on the edge of a hole
        self.beta = (0.625 - (0.375 + 0.25 * np.cos(2.0 * np.pi / self.degree)) ** 2) / self.degree

    def _blend(self, x: np.ndarray, near: np.ndarray, along: float) -> np.ndarray:
        """Each vertex and its neighbours, with weight `near` each; on the edge of a hole the two neighbours along it, with weight `along`."""
        ring = lambda a, b: _total(a, x[b], self.n) + _total(b, x[a], self.n)
        inside = (1.0 - self.degree * near)[:, None] * x + near[:, None] * ring(self.a, self.b)
        return np.where(self.rim[:, None], (1.0 - 2.0 * along) * x + along * ring(self.a[self.open], self.b[self.open]), inside)

    def limit(self, x: np.ndarray) -> np.ndarray:
        """Where the vertices end up when the subdivision goes on for ever."""
        return self._blend(x, 1.0 / (self.degree + 0.375 / self.beta), 1.0 / 6.0)

    def step(self, x: np.ndarray) -> np.ndarray:
        """Positions of the vertices of the finer mesh, `faces`."""
        ends = x[self.a] + x[self.b]
        across = _total(self.edge, x[np.roll(self.old, -2, axis=1).ravel()], len(self.a)) / self.count[:, None]
        return np.concatenate([self._blend(x, self.beta, 0.125), np.where(self.open[:, None], 0.5 * ends, 0.375 * ends + 0.25 * across)])


def _welded(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(vertices, (F, 3) faces) with one vertex per place."""
    p = np.asarray(v, float)[np.asarray(f).reshape(-1).astype(np.int64)]
    key = np.round(p / max(float(np.abs(p).max()), 1e-30) * (2 ** 20 - 1)).astype(np.int64) + 2 ** 20                # three numbers of 21 bits
    _, first, at = np.unique(key[:, 0] << 42 | key[:, 1] << 21 | key[:, 2], return_index=True, return_inverse=True)
    t = at.reshape(-1, 3)
    return p[first], t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]


def _single(t: np.ndarray) -> np.ndarray:
    """Two triangles on the same three corners cancel, so an odd number of them leaves one, turned as most of them are."""
    s, n = np.sort(t, axis=1), int(t.max()) + 1
    turn = np.sign((t[:, 1] - t[:, 0]) * (t[:, 2] - t[:, 1]) * (t[:, 0] - t[:, 2]))                                 # -1: the corners go round as in `s`
    _, first, at = np.unique((s[:, 0] * n + s[:, 1]) * n + s[:, 2], return_index=True, return_inverse=True)
    odd = np.bincount(at) % 2 == 1
    s = s[first[odd]]
    return np.where((np.bincount(at, turn)[odd] < 0)[:, None], s, s[:, [0, 2, 1]])


def mended(x: np.ndarray, t: np.ndarray, hole: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """The mesh without the faults that a rounded surface would show as pits. In a closed surface an even number of triangles meets at every edge; the
    edges with an odd number run round what is wrong. Three of them round one triangle: it is missing, or it hangs loose; up to `hole` of them: a
    hole, filled round its middle. Longer ones stay as they are: the rim of a bone that is open in the file."""
    n, t = len(x), _single(t)
    a, b = t.ravel(), np.roll(t, -1, axis=1).ravel()
    code, at, count = np.unique(np.minimum(a, b) * n + np.maximum(a, b), return_inverse=True, return_counts=True)
    up = np.bincount(at, np.where(a < b, 1, -1))                           # triangles that run up an edge less those that run down it
    go: dict[int, list[int]] = {}                                          # the odd edges, run the other way: as the triangles that are missing would
    for c, w in zip(code[count % 2 == 1].tolist(), up[count % 2 == 1].tolist()):
        p, q = (c % n, c // n) if w > 0 else (c // n, c % n)
        go.setdefault(p, []).append(q)
    new, middle = [], []
    while go:
        path = [next(iter(go))]
        while path and path[-1] in go:
            q = go[path[-1]].pop()
            if not go[path[-1]]:
                del go[path[-1]]
            if q not in path:
                path.append(q)
                continue
            loop, path = path[path.index(q):], path[:path.index(q) + 1]
            if len(loop) == 3:
                new.append(loop)
            elif 3 < len(loop) <= hole:
                new += [[p, q, n + len(middle)] for p, q in zip(loop, loop[1:] + loop[:1])]
                middle.append(x[loop].mean(axis=0))
    x, t = np.concatenate([x, np.array(middle).reshape(-1, 3)]), _single(np.concatenate([t, np.array(new, t.dtype).reshape(-1, 3)]))
    used, at = np.unique(t, return_inverse=True)
    return x[used], at.reshape(-1, 3)


def rounded(v: np.ndarray, f: np.ndarray, fine: float) -> Optional[tuple]:
    """(vertices, normals, faces) of a smooth surface round a bone's coarse mesh, with triangles of about `fine` [the mesh's unit]; None where the mesh
    has such triangles itself, and for a box or a wedge, whose few corners are its shape. Loop's surface lies inside the corners it is made
    from, by some millimetres on a thigh bone of 900 triangles, so they first move outwards by what it misses them: one step of the iteration that lets
    it pass through them (Cheng et al. 2009, "Loop subdivision surface based progressive interpolation"). More steps would bring back every bump of the
    coarse mesh."""
    x, t = _welded(v, f)
    coarse = float(np.median(np.linalg.norm(x[t[:, 0]] - x[t[:, 1]], axis=1))) / fine
    if coarse <= 1.0 or len(t) < 100:                                      # the coarsest bones of the bodies that come with this package have 140 triangles
        return None
    x, t = mended(x, t)
    mesh = Loop(t, len(x))
    x = x + (x - mesh.limit(x))
    for _ in range(int(np.clip(np.round(np.log2(coarse)), 1, 3))):
        x, t = mesh.step(x), mesh.faces
        mesh = Loop(t, len(x))
    x = mesh.limit(x)
    n = _total(t.ravel(), np.repeat(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), 3, axis=0), len(x))
    return x.astype(np.float32), (n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-30)).astype(np.float32), t.reshape(-1).astype(np.uint32)


def _spread(x: np.ndarray, cell: float) -> np.ndarray:
    """One point of `x` (N, 3) in every little cube of that size, as indices."""
    return np.unique(np.floor((x - x.min(axis=0)) / cell).astype(np.int64) @ [1, 1 << 20, 1 << 40], return_index=True)[1]


def _far(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The squared distances (K, N) of points (K, 3) from points (N, 3)."""
    return (a * a).sum(axis=1)[:, None] - 2.0 * a @ x.T + (x * x).sum(axis=1)


class Anatomy:
    """How the muscles of one body lie on its bones. A model's muscle is a line that ends at a point near a bone, mostly some millimetres off the drawn
    surface and at worst some centimetres: a tendon drawn that far ends in the air like a cut pipe. `paths` leads the lines on into the bones, and says
    how much of each tendon lies inside the belly (batch.sheets) and on which side of the belly the bone is not, for its flat side; in a body without
    bones that is the side away from its middle."""

    REACH, DEEP = 0.04, 0.003                                              # how far off a bone may lie, how far into it the tendon goes [m]

    def __init__(self, model: Optional[dict], bones: Sequence[tuple], poly: np.ndarray, act: np.ndarray, pose: np.ndarray, style: MuscleStyle):
        """`model`: the record's, which says what the muscles hang on; `bones`: (body, points (N, 3), normals (N, 3)), in the bodies' axes; `poly`
        (M, 1 + 3 MAX) and `pose` (B, 7): one recorded pose; `act` (M, 4): the mean of the record's rows."""
        group, ends = list(range(len(pose))), None
        if model is not None:
            for i, b in enumerate(model["bodies"]):                        # bodies that a joint does not part move as one
                if b["joint"] == "fixed" and str(i) not in (model.get("render_couplings") or {}) and i > 0:
                    group[i] = group[b["parent"]]
            ends = [(route[0]["body"], route[-1]["body"]) for route in drawn_routes(model)]
            assert len(ends) == len(poly), f"the record draws {len(poly)} muscles, and its model has {len(ends)} that can be drawn"
        R, p, cloud = quat_to_mat3(pose[:, 3:7].astype(float)), pose[:, :3].astype(float), {}
        for b, x, n in bones:
            k = _spread(x, 0.0025)
            n = n[k] @ R[b].T
            cloud.setdefault(group[b], []).append((p[b] + x[k] @ R[b].T, n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-30), np.full(len(k), b)))
        cloud = {g: [np.concatenate(c) for c in zip(*parts)] for g, parts in cloud.items()}
        every = [np.concatenate([c[i][_spread(c[0], 0.01)] for c in cloud.values()]) for i in range(3)] if cloud else None
        self.sheet = sheets(act, style)
        self.body, self.at = np.zeros((len(poly), 2), dtype=int), np.full((len(poly), 2, 3), np.nan)
        self.side, self.away = np.zeros(len(poly), dtype=int), np.tile([1.0, 0.0, 0.0], (len(poly), 1))
        m = muscle_split(poly, act, lead=style.lead, sheet=self.sheet)
        if m is None:
            return
        i, first, last = m.muscle, m.start[:-1], m.start[1:] - 1
        for k, (end, before) in enumerate(((first, first + 1), (last, last - 1))):
            hung = np.array([-1 if ends is None else group[ends[j][k]] for j in i])
            for g, (x, n, body) in cloud.items():
                on = np.flatnonzero(hung == g)
                e, ahead = m.pts[end[on]], m.pts[end[on]] - m.pts[before[on]]
                far = _far(e, x)
                near = far.argmin(axis=1)
                out = np.einsum("ij,ij->i", x[near] - e, n[near]) < 0.0    # not in the bone: rather ahead than sideways
                ahead = ahead[out] / (np.linalg.norm(ahead[out], axis=1, keepdims=True) + 1e-12)
                near[out] = (np.sqrt(np.maximum(far[out], 0.0)) - 0.6 * (ahead @ x.T)).argmin(axis=1)
                d = x[near] - e
                good = (np.einsum("ij,ij->i", d, n[near]) < self.DEEP) & (np.linalg.norm(d, axis=1) < self.REACH)
                on, near = on[good], near[good]
                b = self.body[i[on], k] = body[near]
                self.at[i[on], k] = np.einsum("ij,ijk->ik", x[near] - self.DEEP * n[near] - p[b], R[b])
        half, who = 0.5 * (m.belly_lo + m.belly_hi), np.repeat(np.arange(len(i)), np.diff(m.start))
        q = np.minimum(first + np.bincount(who[m.arc <= half[who]], minlength=len(i)), last) - 1                      # the piece of the path with the belly's middle
        middle = m.pts[q] + (m.pts[q + 1] - m.pts[q]) * ((half - m.arc[q]) / np.maximum(m.seglen[q], 1e-12))[:, None]
        if every is None:
            self.side[i] = b = _far(middle, p).argmin(axis=1)
            n = middle - p.mean(axis=0)
        else:
            near = _far(middle, every[0]).argmin(axis=1)
            self.side[i], n = (b := every[2][near]), every[1][near]
        self.away[i] = np.einsum("ij,ijk->ik", n, R[b])

    def paths(self, poly: np.ndarray, poses: np.ndarray) -> tuple[np.ndarray, dict]:
        """The paths `poly` of a pose led on into the bones, (M, 1 + 3 (MAX + 2)), and what else batch.muscle_split may know about them."""
        M, n, pts = np.arange(len(poly)), np.rint(poly[:, 0]).astype(int), poly[:, 1:].reshape(len(poly), -1, 3).astype(float)
        T = poses[self.body].astype(float)
        at, has = T[..., :3] + np.einsum("mkij,mkj->mki", quat_to_mat3(T[..., 3:7]), self.at), np.isfinite(self.at[..., 0]) & (n > 1)[:, None]
        out, first = np.zeros((len(poly), pts.shape[1] + 2, 3)), has[:, 0].astype(int)
        out[M[:, None], np.arange(pts.shape[1]) + first[:, None]] = pts
        out[has[:, 0], 0], k = at[has[:, 0], 0], M[has[:, 1]]
        out[k, n[k] + first[k]] = at[k, 1]
        ends = np.stack([pts[:, 0], pts[M, np.maximum(n - 1, 0)]], axis=1)
        beyond = np.where(has, np.linalg.norm(np.where(has[..., None], at, 0.0) - ends, axis=2), 0.0)
        away = np.einsum("mij,mj->mi", quat_to_mat3(poses[self.side, 3:7].astype(float)), self.away)
        return np.concatenate([(n + has.sum(axis=1))[:, None], out.reshape(len(poly), -1)], axis=1), dict(beyond=beyond, sheet=self.sheet, away=away)
