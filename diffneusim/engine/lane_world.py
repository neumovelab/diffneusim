"""The lane-per-world muscle stage's program (core/soft/gpu/k_mus_lw.cuh): the model's muscle tables flattened into the lists its warps walk.

In that stage the 32 lanes of a warp are 32 worlds and every lane runs the same muscle, so a table read is one address for the whole warp and
no lane waits for another muscle's longer path. What a warp does is therefore known when the model is loaded, and this module writes it down:

  crossings   a path segment between two sites on the same slot (a body's pose relative to the muscle's common ancestor) has a constant
              length, summed here in float64 into the muscle's constant. Only the segments whose ends sit on different slots, or have a
              moving site, are walked by the kernel: one record each, ends (a, b) with a the lower slot (0: the common ancestor itself).
  entries     a crossing pulls on slot b with F (p x u, u) and on slot a with the opposite, so the muscles that share a pair (a, b) share
              one wrench. A warp adds consecutive crossings of one pair in registers and writes the sum as one entry.
  slot walks  the slots' poses go down each tree in depth-first order (the parent's pose is usually the one just computed), the wrenches
              come back up in the reverse order; every sum has a fixed order, so the results repeat bit for bit.
  shares      half of all entry reads belong to a few slots of one tree, whose walk the rest of its block would wait for. A slot with more
              than SHARE entries has them summed before the way up, SHARE at a time, by whichever warp has the least to do, and the way up
              adds the shares' sums, which are entries of their own. Entries are read in groups of four, so that their waits overlap; the
              moving sites' scalars (many on one joint) are summed the same way, each group into a partial of its joint.
  cells       each curve cell's polynomial in its local coordinate u in [-1/2, 1/2], cell units: the baked quintic Hermite (float64
              kernels, the same polynomial) or the cubic through its values and slopes (float32 kernels), with the two linear
              extrapolations as the cells before the first and after the last, so the kernels have no range branch.

build(C, dt, nlist, nwalk) takes a Millard case (model/case.py) and returns the arrays in float64 / int32; tensors() gives them as the engine
binding takes them (engine14.init_model, X14_LANE_WORLD).
"""
import numpy as np

HINGE, SLIDE, BALL = 1, 2, 3
MF = 28   # values per muscle record (k_mus_lw.cuh LwFib, then zeros)
SHARE = 16   # the entries of one share, 4 groups
# the program's arrays and sizes in the order the binding takes them (k_mus_lw_host.cuh lw_prog); cell: the forward's cells, the cubic in
# float32 and the quintic in float64
ARRAYS = ("lists", "mi", "mf", "ci", "cf", "msi", "msf", "wo", "si", "sf", "go", "gs", "up", "ti", "do", "dl", "cell", "cell6",
          "ho", "hs", "xo", "xg")
SIZES = ("nq", "nv", "nm", "ns", "nlist", "nwalk", "nent", "nx", "npart", "ncell", "npark", "nshare", "nxg")


def check(C, what="the lane-per-world muscle stage"):
    """refuse a case the stage does not cover (what: what asked for it, for the message)"""
    from diffneusim.engine import case_tables as KG
    assert KG.is_millard(C), f"{what} is a Millard case's (this one is Geyer's)"
    assert "pp_off" not in C, f"{what} takes no polynomial paths"
    assert not KG.msite_range(C), f"{what} takes no moving-site intervals"
    assert not KG.act_law(C), f"{what} takes no minimum_activation and no velocity_scale_at_rest"
    assert not KG.path_pieces(C), f"{what} takes no muscle paths in pieces (a site's active or curve, a joint on a curve of several pieces)"
    assert not C["body_cpl_coef"].reshape(-1, 5)[C["body_cpl_qadr"] >= 0, 2:].any(), f"{what} takes no joint on a curve"


def tensors(C, dt, nlist=32, nwalk=9):
    """the binding's init_lane_world arguments: the arrays in float32 and in float64, and the sizes"""
    import torch
    check(C)
    P, dims = build(C, dt, nlist, nwalk)
    out = []
    for ft, cell in ((np.float32, "cubic"), (np.float64, "quintic")):
        a = dict(P, cell=P[cell], cell6=P["quintic"])
        out.append([torch.from_numpy(np.ascontiguousarray(a[k], dtype=ft if a[k].dtype.kind == "f" else np.int32)) for k in ARRAYS])
    return (*out, [int(dims[k]) for k in SIZES])


def mus_block(x):
    """a control step's MUS blocks [..., n, nm] as the stage wrote them -> [..., n, nm] by world and muscle (k_mus_lw.cuh LwArr)"""
    n, nm = x.shape[-2:]
    L, full = nm // 32, n // 32 * 32
    y = x.copy()
    b = x[..., :full, :32 * L].reshape(x.shape[:-2] + (full // 32, 32 * L, 32))   # a block of world w0 + j holds muscles j L .. j L + L - 1
    y[..., :full, :32 * L] = np.moveaxis(b, -1, -2).reshape(x.shape[:-2] + (full, 32 * L))
    return y


def curve_cells(C):
    """(cubic [ncell][4], quintic [ncell][8], two of them 0, first [ncurve]): the cells of every curve, first[c] its cell 0 (first[c] - 1 the
    extrapolation below x0, first[c] + n the one above x1)"""
    f, i, kn = C["mc_f"].reshape(-1, 8), C["mc_i"].reshape(-1, 2), C["mc_knot"].reshape(-1, 3)
    n = int(i[0, 1]) - 1
    assert (i[:, 1] == n + 1).all(), "the curves' knot counts differ"
    nc = len(i)
    k = i[:, :1] + np.arange(n)[None]
    yi, di, ei = np.moveaxis(kn[k], -1, 0)
    yj, dj, ej = np.moveaxis(kn[k + 1], -1, 0)
    h = f[:, 2:3]
    a0, a1, a2 = yi, h * di, 0.5 * h * h * ei
    D, E, G = yj - (a0 + a1 + a2), h * dj - (a1 + 2 * a2), h * h * ej - 2 * a2
    q = np.stack([a0, a1, a2, 10 * D - 4 * E + 0.5 * G, -15 * D + 7 * E - G, 6 * D - 3 * E + 0.5 * G], -1)
    e = yj - yi
    c = np.stack([a0, a1, 3 * e - 2 * a1 - h * dj, a1 + h * dj - 2 * e], -1)

    def centre(p):   # u' = u - 1/2
        from math import comb
        o = np.zeros_like(p)
        for j in range(p.shape[-1]):
            for r in range(j + 1):
                o[..., r] += p[..., j] * comb(j, r) * 0.5 ** (j - r)
        return o

    def ends(p):
        o = np.zeros((nc, n + 2, p.shape[-1]))
        o[:, 1:-1] = centre(p)
        lo, hi = f[:, 5] * f[:, 2], f[:, 7] * f[:, 2]
        o[:, 0, 0], o[:, 0, 1] = f[:, 4] - 0.5 * lo, lo
        o[:, -1, 0], o[:, -1, 1] = f[:, 6] + 0.5 * hi, hi
        return o.reshape(-1, p.shape[-1])
    return ends(c), np.pad(ends(q), ((0, 0), (0, 2))), np.arange(nc) * (n + 2) + 1, n


def split(cost, k):
    """the boundaries of k consecutive runs of near-equal cost"""
    s = np.concatenate([[0.0], np.cumsum(cost)])
    b = [int(np.searchsorted(s, s[-1] * j / k - 0.5 * np.mean(cost))) for j in range(k + 1)]
    b[0], b[-1] = 0, len(cost)
    return np.maximum.accumulate(np.asarray(b, np.int32))


def groups(refs):
    """refs (entry + 1, negative: subtracted) in groups of four, the last filled up with 0 (none)"""
    return np.array(list(refs) + [0] * (-len(refs) % 4), np.int32).reshape(-1, 4)


def spread(cost, k):
    """each job's worker of k: the largest first, to the worker with the least to do"""
    load, who = [0] * k, np.zeros(len(cost), np.int32)
    for j in sorted(range(len(cost)), key=lambda j: -cost[j]):
        who[j] = min(range(k), key=load.__getitem__)
        load[who[j]] += cost[j]
    return who


def build(C, dt, nlist=32, nwalk=9):
    nq, nv, nm, _, ns = (int(x) for x in C["dims"][:5])
    par, kjt, qadr, vadr, cpl = (np.array(C[k]) for k in ("slot_parent", "slot_kjt", "slot_qadr", "slot_vadr", "body_cpl_qadr"))
    so, sb, mv = C["site_off"], C["site_body"], C["site_moving"]
    off, coef = C["site_off3"].reshape(-1, 3).astype(np.float64), C["site_coef"].reshape(-1, 15).astype(np.float64)
    assert np.isin(kjt[1:], (HINGE, SLIDE, BALL)).all(), "a slot's joint is neither a hinge, a slide nor a ball"
    assert (cpl[kjt != HINGE] < 0).all(), "a coupled joint is a hinge"
    # a coupled hinge's dof is its master's; checked against the dof of every joint entry of the row tables
    seed = {int(q): int(v) for _, q, v in C["seed_joints"].reshape(-1, 3)}
    for s in np.flatnonzero(cpl >= 0):
        vadr[s] = seed[int(cpl[s])]
    for i in range(nm):
        e = slice(C["jent_off"][i], C["jent_off"][i + 1])
        assert (C["row_dof"][C["row_off"][i] + C["jent_slot"][e]] == vadr[C["jent_body"][e]]).all(), i

    # the slots depth first, one tree (a child of slot 0) after the other
    child = [[] for _ in range(ns)]
    for s in range(1, ns):
        assert par[s] < s
        child[par[s]].append(s)
    trees = []
    for r in child[0]:
        o, st = [], [r]
        while st:
            s = st.pop()
            o.append(s)
            st += child[s][::-1]
        trees.append(o)
    tree_of = np.zeros(ns, np.int32)
    for t, o in enumerate(trees):
        tree_of[o] = t

    # every muscle's constant length and crossings
    cross, const = [], np.zeros(nm)
    for i in range(nm):
        cr = []
        for s in range(so[i], so[i + 1] - 1):
            if sb[s] == sb[s + 1] and not mv[s] and not mv[s + 1]:
                const[i] += np.linalg.norm(off[s + 1] - off[s])
            else:
                cr.append((s, s + 1) if sb[s] <= sb[s + 1] else (s + 1, s))
        cross.append(cr)

    # the muscles' order: by tree, then by their pairs, so that neighbours share poses and entries; split into nlist runs of near-equal cost
    pairs = [tuple((int(sb[a]), int(sb[b])) for a, b in cr) for cr in cross]
    key = [(int(tree_of[p[0][1]]) if p else -1, len(p) > 1, p, i) for i, p in enumerate(pairs)]
    order = sorted(range(nm), key=lambda i: key[i])
    cost = np.array([450.0 + 60 * len(pairs[i]) + 60 * len(pairs[i]) * (len(pairs[i]) > 1) for i in order])
    lists = split(cost, nlist)

    # records
    set_, pc, f = C["mset"].astype(int), C["pfl_curve"].astype(int), C["mc_f"].reshape(-1, 8).astype(np.float64)
    cubic, quintic, first, ncell = curve_cells(C)
    P = {k: C[k].astype(np.float64) for k in ("fmax", "lopt", "lslack", "vmax", "beta", "pen_h", "lce_min", "pfl_a", "pfl_b", "tau_act",
                                              "tau_deact", "tausmooth")}
    assert (P["lce_min"] >= P["pen_h"] / C["mc_sinmax"].astype(np.float64)[set_]).all(), "the pennation clamp can be active"
    assert (P["beta"] > 0).all() and (P["lce_min"] > 0).all()
    mi, mf = np.zeros((nm, 8), np.int32), np.zeros((nm, MF))
    ci, cf, ent, msi, msf, xent = [], [], [], [], [], []
    dof_of = lambda s, i: int(C["row_dof"][C["row_off"][i] + C["site_slot"][s]])   # noqa: E731
    lst_of = np.searchsorted(lists, np.arange(nm), side="right") - 1
    last = (-1, None)
    for k, i in enumerate(order):
        cT, cL, cP, cV = 4 * set_[i] + 2, 4 * set_[i], pc[i], 4 * set_[i] + 3
        dtv = dt * P["vmax"][i] * P["lopt"][i]
        inv = f[:, 3]
        mi[k] = [i, len(ci), len(cross[i]), int(C["rigid"][i] != 0) | int(P["pen_h"][i] > 0) << 1 | int(any(mv[s] for e in cross[i] for s in e)) << 2,
                 first[cT], first[cL], first[cP], first[cV]]
        mf[k, :17] = [const[i] - P["lslack"][i], P["fmax"][i], P["pen_h"][i] ** 2, P["lce_min"][i],
                      inv[cT] / P["lslack"][i], (1 - f[cT, 0]) * inv[cT] - 0.5, inv[cL] / P["lopt"][i], -f[cL, 0] * inv[cL] - 0.5,
                      P["pfl_a"][i] * inv[cP] / P["lopt"][i], (P["pfl_b"][i] - f[cP, 0]) * inv[cP] - 0.5, inv[cV] / dtv, -f[cV, 0] * inv[cV] - 0.5,
                      P["beta"][i] / dtv, P["lopt"][i], P["tau_act"][i], P["tau_deact"][i],
                      P["tausmooth"][i]]
        for a, b in cross[i]:
            pair = (int(sb[a]), int(sb[b]))
            if last != (lst_of[k], pair):
                ent.append(pair)
                last = (lst_of[k], pair)
            ma = mb = -1
            for s, w in ((a, 0), (b, 1)):
                if mv[s]:
                    msi.append([int(C["site_cdof_q"][s]), len(xent), dof_of(s, i), 0])
                    msf.append(np.append(coef[s], 0.0))
                    xent.append(dof_of(s, i))
                    if w: mb = len(msi) - 1
                    else: ma = len(msi) - 1
            ci.append([pair[0], pair[1], len(ent) - 1, (ma + 1) | (mb + 1) << 16])
            cf.append([*off[a], *off[b], 0.0, 0.0])
    ne = len(ent)

    # the slot walks: whole trees packed into nwalk lists (largest first), each list depth first
    size, walks = sorted(range(len(trees)), key=lambda t: -len(trees[t])), [[] for _ in range(nwalk)]
    for t in size:
        min(walks, key=len).extend(trees[t])
    wo = np.concatenate([[0], np.cumsum([len(w) for w in walks])]).astype(np.int32)
    seq = [s for w in walks for s in w]
    # down: slot, parent, 1 when the parent's pose is the one just computed, joint kind; q address, coupled, dof, 0
    prev = {s: (seq[k - 1] if k not in wo[:-1] else -1) for k, s in enumerate(seq)}
    si = np.array([[s, par[s], int(par[s] == prev[s]) if par[s] else 2, kjt[s], cpl[s] if cpl[s] >= 0 else qadr[s], int(cpl[s] >= 0), vadr[s], 0]
                   for s in seq], np.int32)
    sf = np.array([[*C["slot_quat"].reshape(-1, 4)[s], *C["slot_pos"].reshape(-1, 3)[s], *C["body_jaxis"].reshape(-1, 3)[s],
                    *C["body_cpl_coef"].reshape(-1, 5)[s], 0.0] for s in seq], np.float64)
    # up (the reverse order): the slot's entries (index, sign), whether its wrench goes on in registers to the next slot or is parked
    # for its parent, and whether a parked wrench waits for it
    refs, npark = [], 0   # refs: the entries of each step of the way up
    up = []
    for w in range(nwalk):
        rev = seq[wo[w]:wo[w + 1]][::-1]
        parked = {}
        for k, s in enumerate(rev):
            refs.append([e + 1 for e, (a, b) in enumerate(ent) if b == s] + [-(e + 1) for e, (a, b) in enumerate(ent) if a == s])
            carry_in = k > 0 and par[rev[k - 1]] == s
            carry_out = k + 1 < len(rev) and par[s] == rev[k + 1]
            pin = parked.pop(s, -1)
            pout = -1
            if par[s] and not carry_out:
                new = par[s] not in parked
                if new:
                    parked[par[s]] = len(parked)
                    npark = max(npark, len(parked))
                pout = parked[par[s]] | (0 if new else 1 << 8)
            up.append([carry_in, pin, pout, 0])
        assert not parked
    assert npark <= 1, f"the lane-per-world muscle stage's way up holds one parked wrench, this body's joint tree needs {npark} at once"
    # the shares, warp by warp: the groups of each and the entry its sum becomes; then the way up's own groups
    shares = []
    for j, r in enumerate(refs):
        if len(r) > SHARE:
            cut = [r[k:k + SHARE] for k in range(0, len(r), SHARE)]
            refs[j] = [ne + len(shares) + k + 1 for k in range(len(cut))]
            shares += cut
    who = spread([len(groups(r)) for r in shares], nwalk)
    gs, hs, ho = [], [], [0]
    for w in range(nwalk):
        for k in np.flatnonzero(who == w):
            hs.append([sum(map(len, gs)), sum(map(len, gs)) + len(groups(shares[k])), ne + k, 0])
            gs.append(groups(shares[k]))
        ho.append(len(hs))
    go = [sum(map(len, gs))]
    for r in refs:
        gs.append(groups(r))
        go.append(go[-1] + len(gs[-1]))
    # tau partials: one per (walk, dof), then per dof the fixed order of its partials and of the moving sites' scalars
    parts, pidx = [], {}
    for w in range(nwalk):
        for s in seq[wo[w]:wo[w + 1]]:
            for d in range(vadr[s], vadr[s] + (3 if kjt[s] == BALL else 1)):
                if (w, d) not in pidx:
                    pidx[(w, d)] = len(parts)
                    parts.append(d)
    ti = np.array([[pidx[(w, vadr[s])], int(kjt[s] == BALL)] for w in range(nwalk) for s in seq[wo[w]:wo[w + 1]][::-1]], np.int32)
    for w in range(nwalk):
        for s in seq[wo[w]:wo[w + 1]]:
            if kjt[s] == BALL:
                assert all(pidx[(w, vadr[s] + k)] == pidx[(w, vadr[s])] + k for k in range(3))
    # (the scalars' groups, a partial each after the joints')
    xg = [(d, g) for d in range(nv) for g in groups([k + 1 for k, e in enumerate(xent) if e == d])]
    who = spread([1] * len(xg), nwalk)
    xg = [xg[k] for w in range(nwalk) for k in np.flatnonzero(who == w)]
    xo = np.concatenate([[0], np.cumsum(np.bincount(who, minlength=nwalk))])
    do, dl = [0], []
    for d in range(nv):
        dl += [k for k, e in enumerate(parts) if e == d] + [len(parts) + k for k, (e, _) in enumerate(xg) if e == d]
        do.append(len(dl))
    out = dict(lists=lists, mi=mi, mf=mf, ci=np.array(ci, np.int32), cf=np.array(cf), msi=np.array(msi or [[0] * 4], np.int32),
               msf=np.array(msf or [[0.0] * 16]), wo=wo, si=si, sf=sf, go=np.array(go, np.int32), gs=np.concatenate(gs),
               up=np.array(up, np.int32), ti=ti, do=np.array(do, np.int32), dl=np.array(dl or [0], np.int32), cubic=cubic, quintic=quintic,
               ho=np.array(ho, np.int32), hs=np.array(hs or [[0] * 4], np.int32), xo=xo.astype(np.int32),
               xg=np.array([g for _, g in xg] or [[0] * 4], np.int32))
    dims = dict(nq=nq, nv=nv, nm=nm, ns=ns, nlist=len(lists) - 1, nwalk=nwalk, nent=ne, nx=max(len(xent), 1), npark=max(npark, 1),
                npart=len(parts), ncell=ncell, nshare=len(shares), nxg=len(xg), ncross=len(ci), nmsite=len(msi), ntree=len(trees))
    return out, dims
