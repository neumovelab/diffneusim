"""A muscle path's length as a polynomial of its joint coordinates ([path_poly] of diffneusim.model.mjcf), fitted to the path OpenSim lays
and accepted only within a tolerance.

The engine's paths are straight lines between points of the bodies. A path over wrap objects, from the ground or across a joint the skeleton
approximates is none, and its length L(q) is fitted instead, in Legendre polynomials over the box of its
coordinates' ranges, to lengths and moment arms dL/dq together. The arms are central differences of the lengths over every coordinate the
path depends on, coupled ones moved along. Degree and terms are chosen on poses the fit has not seen, and the polynomial is accepted on
others again, four times as many, that neither saw, with the box's faces and corners among them, where a polynomial is worst. Its
largest errors are then looked for around the worst of those poses, since random poses alone miss a narrow peak (a path turns sharply where
it meets a wrap object). Those numbers go into the import's report."""
import heapq
import itertools

import numpy as np
from numpy.polynomial import legendre

from diffneusim.model.osim import paths

VARIABLES, DEGREE, TERMS = 8, 8, 2048   # the engine's limits (diffneusim.engine.case_tables PATH_POLY_NV, _DEG, _TERMS)
STEP = 1e-4                             # rad, the moment arms' difference step
ARM_WEIGHT = 0.3**2                     # an arm's squared error (m / rad) against a length's (m)
JUMP = 1e-4                             # m: arms from one and from two steps further apart than this straddle a jump of the path
SEARCH = (0.1, 0.03, 0.01, 0.003)       # how far from the worst poses worse ones are looked for, round by round (of the box's half width)
TOLERANCE = dict(length_max=0.0005, arm_rms=0.001, arm_max=0.003)    # m, m / rad: a path further off is refused
AIM = dict(length_max=0.00025, arm_rms=0.00025, arm_max=0.0015)      # degrees and terms are added until the errors are within these
LEFT_OUT, KEPT = 0.25, 0.25   # narrowed(): the least share of the squared error a cut leaves out, the least part of the way to a face kept
LINES, CELLS = 48, 48          # jumps(): the lines along each coordinate and their steps
ROUNDS = 20                    # and the most times they are looked for, each time in the box that leaves out the ones found so far
CLEAR, KEPT_JUMP = 1e-3, 0.1   # a face stops this part of the way before a jump, and at least this part of the way from the pose


def exponents(v, degree):
    return np.array([e for e in itertools.product(range(degree + 1), repeat=v) if sum(e) <= degree])


def basis(U, E, half):
    """the terms' values [n, terms] and their derivatives along each coordinate [v, n, terms] at the box coordinates U in [-1, 1]"""
    n, v = U.shape
    D = int(E.max())
    P = np.stack([legendre.legvander(U[:, i], D) for i in range(v)])
    dP = np.stack([np.stack([legendre.legval(U[:, i], legendre.legder(np.eye(D + 1)[k])) if k else np.zeros(n) for k in range(D + 1)], 1)
                   for i in range(v)])
    V = np.prod([P[i][:, E[:, i]] for i in range(v)], 0)
    dV = [np.prod([(dP if i == a else P)[i][:, E[:, i]] for i in range(v)], 0) / half[a] for a in range(v)]
    return V, np.stack(dV)


def sample(model, muscle, names, Q):
    """the path's length [n] and arms dL/dq [n, v] at the poses Q [n, v] of the coordinates names (the others at their defaults), and
    where each arm is usable (away from a jump of the length)"""
    n, v = Q.shape
    steps = [np.zeros(v)] + [s * STEP * np.eye(v)[a] for a in range(v) for s in (1, -1, 2, -2)]
    x = np.concatenate([Q + s for s in steps])
    q = model.complete({c: x[:, i] for i, c in enumerate(names)})
    bodies = {pt.body for pt in muscle.points} | {w.body for w, _, _ in muscle.wraps}
    L = paths.path(model, muscle, model.pose(q, bodies), q)["length"].reshape(len(steps), n)
    one = np.stack([(L[1 + 4 * a] - L[2 + 4 * a]) / (2 * STEP) for a in range(v)], 1)
    two = np.stack([(L[3 + 4 * a] - L[4 + 4 * a]) / (4 * STEP) for a in range(v)], 1)
    return L[0], one, np.abs(one - two) < JUMP


def cube(rng, n, v):
    """n random points of the cube [-1, 1]^v, half of them on its faces and edges"""
    U = rng.uniform(-1, 1, (n, v))
    on = rng.uniform(size=(n, v)) < rng.uniform(size=(n, 1))   # from one side to all of them
    return np.where(on & (np.arange(n) % 2 == 1)[:, None], np.where(U < 0, -1.0, 1.0), U)


def deviations(V, dV, c, L, arm, ok):
    """a polynomial's length errors [n] and arm errors [n, v], those astride a jump 0"""
    return np.abs(V @ c - L), np.where(ok, np.abs(np.einsum("ant,t->na", dV, c) - arm), 0.0)


def errors(eL, eA, ok):
    return dict(length_max=float(eL.max()), length_rms=float(np.sqrt(np.mean(eL**2))), arm_max=float(eA.max()),
                arm_rms=float(np.sqrt((eA**2).sum(0) / np.maximum(ok.sum(0), 1)).max()))


def within(e, tol, scale=1.0):
    return all(e[k] <= scale * t for k, t in tol.items())


def fit(model, muscle, names, lo, hi, tolerance=TOLERANCE, poses=2000, seed=0):
    """the polynomial of the muscle's path over the box: dict(variables, lo, hi, exponents, coef, passed, errors, degree, worst). The
    lowest degree within AIM (or half a smaller tolerance) is taken, else the best one; terms whose loss does not show are dropped"""
    return _fit(model, muscle, names, lo, hi, tolerance, poses, seed)[0]


def jumps(model, muscle, names, lo, hi, size, seed=0):
    """poses [m, v] in the box where the path's length jumps by more than size (m): it slips off a wrap object or on to one, or to its other
    side. Looked for along random lines in each coordinate, a step that sticks out between its neighbours halved until it is a jump or none"""
    v, rng, found = len(names), np.random.default_rng(seed), []

    def length(Q):
        q = model.complete({c: Q[:, i] for i, c in enumerate(names)})
        return paths.path(model, muscle, model.pose(q, {pt.body for pt in muscle.points} | {w.body for w, _, _ in muscle.wraps}), q)["length"]
    for a in range(v):
        Q = np.repeat(rng.uniform(lo, hi, (LINES, v))[:, None], CELLS + 1, 1)
        Q[:, :, a] = np.linspace(lo[a], hi[a], CELLS + 1)
        d = np.diff(length(Q.reshape(-1, v)).reshape(LINES, -1), axis=1)
        side = np.pad(d, ((0, 0), (1, 1)), mode="edge")
        n, k = np.where(np.abs(d - (side[:, :-2] + side[:, 2:]) / 2) > size / 2)
        x, y = Q[n, k], Q[n, k + 1]
        for _ in range(24 if len(n) else 0):
            z = (x + y) / 2
            L = length(np.concatenate([x, z, y])).reshape(3, -1)
            left = (np.abs(L[1] - L[0]) > np.abs(L[2] - L[1]))[:, None]
            x, y = np.where(left, x, z), np.where(left, z, y)
        if len(n):
            L = length(np.concatenate([x, y])).reshape(2, -1)
            found.append(x[np.abs(L[1] - L[0]) > size])
    return np.concatenate(found or [np.zeros((0, v))])


def _clear_box(t):
    """the parts [2, v] of the way from the pose to each face that are left when every jump is outside the box, their product the largest. t
    [m, 2, v]: each jump's own part of the way to each face, not above 0 on the pose's other side. A jump so near the pose that no face can stop
    before it (KEPT_JUMP) stays. Best first: the largest box yet is tried, and where a jump is in it, one box more for each face that can leave it out"""
    k = t - CLEAR
    able = k >= KEPT_JUMP
    some = able.any((1, 2))
    t, k, able = t[some], k[some], able[some]
    start = np.ones(t.shape[1:])
    queue, seen = [(0.0, 0, start)], {start.tobytes()}
    while True:
        _, _, kept = heapq.heappop(queue)
        inside = (t < kept).all((1, 2))
        if not inside.any():
            return kept
        loss = np.where(able[inside], np.log(kept / np.where(able[inside], k[inside], 1.0)), np.inf)
        j = loss.min((1, 2)).argmax()                          # the jump whose best face costs most: the fewest boxes to try
        for s, a in zip(*np.where(able[inside][j])):
            box = kept.copy()
            box[s, a] = k[inside][j, s, a]
            if box.tobytes() not in seen:
                seen.add(box.tobytes())
                heapq.heappush(queue, (-float(np.log(box).sum()), len(seen), box))


def narrowed(model, muscle, names, lo, hi, at, tolerance=TOLERANCE, fixed=(), poses=2000, seed=0):
    """fit() over the box, or over the part of it around the pose at where a polynomial follows the path within the tolerance; not passed
    where less than KEPT of the way to a face would be left (KEPT_JUMP before a jump). A path that turns sharply, or changes sides on a wrap
    object, does so in a corner of its coordinates' ranges. Where the whole box does not pass, its faces stop before the jumps that no
    polynomial follows within the tolerance, in the largest box without one (_clear_box); then one face is moved in at a time, the one that
    leaves out most of the squared error for the part it costs of the way from the pose to that face. fixed: per coordinate, whether its range
    stays as it is. The result's before_jump names the coordinates whose range ends before a jump"""
    ends = np.array([lo, hi], dtype=np.float64)
    at = np.asarray(at, dtype=np.float64)
    way = ends - at                                        # from the pose to each face
    if len(fixed):
        way[:, np.asarray(fixed)] = 0.0
    kept, n, clear, jump = np.ones_like(ends), poses // 4, False, np.zeros(ends.shape, bool)     # (few poses until they pass)
    while True:
        p, (x, w) = _fit(model, muscle, names, *(ends - (1 - kept) * way), tolerance, n, seed)
        p["before_jump"] = [c for c, a in zip(names, jump.any(0)) if a]
        if p["passed"] and n == poses:
            return p
        if p["passed"]:
            n = poses
            continue
        if not clear:
            t = np.zeros((0, *ends.shape))
            for _ in range(ROUNDS):
                j = jumps(model, muscle, names, *(ends - (1 - kept) * way), 2 * tolerance["length_max"], seed)
                t = np.concatenate([t, np.where(way != 0, (j - at)[:, None] / np.where(way != 0, way, 1.0), 0.0)])
                box = _clear_box(t)
                if (box == kept).all():
                    break
                kept = box
            clear, jump = True, kept < 1
            if jump.any():
                continue
        best = None
        for s, a in itertools.product((0, 1), range(len(names))):
            for k in np.arange(KEPT, kept[s, a] - 1e-9, 1 / 12):
                out = w[(2 * s - 1) * (x[:, a] - ends[s, a] + (1 - k) * way[s, a]) > 0].sum() / w.sum()
                if way[s, a] and out >= LEFT_OUT and (best is None or out / (kept[s, a] - k) > best[0]):
                    best = (out / (kept[s, a] - k), s, a, k)
        if best is None:
            return p
        kept[best[1:3]] = best[3]
        jump[best[1:3]] = False


def _fit(model, muscle, names, lo, hi, tolerance, poses, seed):
    """fit's result, and its accepting poses [n, v], those spread evenly over the box, with their squared errors in tolerances [n]"""
    v = len(names)
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    rng = np.random.default_rng(seed)
    corners = np.array(list(itertools.product((-1.0, 1.0), repeat=v)))
    U = np.concatenate([rng.uniform(-1, 1, (poses // 4, v)), np.cos(np.pi * rng.uniform(0, 1, (poses // 4, v))), cube(rng, poses - 2 * (poses // 4), v),  # to fit
                        cube(rng, poses, v),                                                                             # to choose
                        cube(rng, 4 * poses, v), corners])                                                               # to accept
    inside = 1 - 2 * STEP / half   # (the arms' differences stay in the box: a path may turn sharply at its end)
    U = np.clip(U, -inside, inside)
    L, arm, ok = sample(model, muscle, names, mid + half * U)
    tr, te, fresh = slice(0, poses), slice(poses, 2 * poses), slice(2 * poses, None)
    mean = L[tr].mean()

    def solve(V, dV, G, b, keep):
        c = np.zeros(len(b))
        c[keep] = np.linalg.solve(G[np.ix_(keep, keep)], b[keep])
        c[0] += mean                           # (the constant term is the first)
        return c, errors(*deviations(V[te], dV[:, te], c, L[te], arm[te], ok[te]), ok[te])
    aim = {k: min(AIM[k], 0.5 * t) for k, t in tolerance.items()}
    best = None
    for d in range(1, DEGREE + 1):
        E = exponents(v, d)
        if len(E) > min(TERMS, 0.4 * poses * (1 + v)):
            break
        V, dV = basis(U[:2 * poses], E, half)
        G, b = V[tr].T @ V[tr], V[tr].T @ (L[tr] - mean)
        for a in range(v):
            w = dV[a][tr] * ok[tr, a][:, None]
            G += ARM_WEIGHT * w.T @ w
            b += ARM_WEIGHT * w.T @ np.where(ok[tr, a], arm[tr, a], 0.0)
        G[np.diag_indices(len(G))] += 1e-12 * np.trace(G) / len(G)

        c, e = solve(V, dV, G, b, np.arange(len(E)))
        score = max(e[k] / t for k, t in aim.items())
        if best is None or score < best[0]:
            best = (score, d, E, c, e, (V, dV, G, b))
        if score <= 1:
            break
    score, d, E, c, e, system = best
    # fewer terms: the largest ones, as few as keep every error within its aim (or within a tenth of the full fit's)
    size = np.abs(c) * np.sqrt(np.diag(system[2]))
    size[0] = np.inf
    rank = np.argsort(-size, kind="stable")
    limit = {k: max(t, 1.1 * e[k]) for k, t in aim.items()}
    a, z = 1, len(E)
    while a < z:
        k = (a + z) // 2
        if within(solve(*system, np.sort(rank[:k]))[1], limit):
            z = k
        else:
            a = k + 1
    keep = np.sort(rank[:z])
    c = solve(*system, keep)[0]

    def off(u, *truth):
        return deviations(*basis(u, E[keep], half), c[keep], *truth)
    u, (eL, eA) = U[fresh], off(U[fresh], L[fresh], arm[fresh], ok[fresh])
    e = errors(eL, eA, ok[fresh])
    for r in SEARCH:
        top = np.concatenate([np.argsort(-eL)[:8], np.argsort(-eA.max(1))[:8]])
        near = np.clip(np.repeat(u[top], 32, 0) + r * rng.normal(size=(32 * len(top), v)), -inside, inside)
        u, eL, eA = (np.concatenate(p) for p in zip((u, eL, eA), (near, *off(near, *sample(model, muscle, names, mid + half * near)))))
    e.update(length_max=float(eL.max()), arm_max=float(eA.max()))
    worst = {k: dict(zip(names, (mid + half * u[int(i)]).tolist())) for k, i in (("length", eL.argmax()), ("arm", eA.max(1).argmax()))}
    field = ((eL / tolerance["length_max"])**2 + ((eA / tolerance["arm_rms"])**2).sum(1))[:len(U[fresh])]
    p = dict(variables=list(names), lo=lo.tolist(), hi=hi.tolist(), exponents=E[keep].tolist(), coef=c[keep].tolist(), degree=d,
                passed=within(e, tolerance), errors={k: e[k] for k in ("length_max", "length_rms", "arm_rms", "arm_max")},
                worst=worst, jumps=float((~ok[fresh]).any(1).mean()), poses=len(U[fresh]))
    return p, (mid + half * U[fresh], field)
