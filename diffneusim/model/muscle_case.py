"""A muscle case (the engine's muscle, path and joint tables: engine/case_tables.py; read by diffneusim.model.read_case) from a body's law
and its muscles. MuJoCo analogue: the actuator and tendon arrays mj_compile writes (actuator_gainprm, tendon_adr, wrap_objid and the
sites), here in the engine's layout.

    arrays = case_arrays(law, muscles, sets)     # law: the law JSON's dict; muscles: below; sets: [(name, millard block)]
    write_case("out/case", arrays)               # case.json + case.bin

A muscle is dict(name, sites, fmax, lopt, lslack, pennation, vmax, beta, rigid, set, tau_act, tau_deact, tausmooth), with act_min where its
activation has a smallest value above 0 (core/soft/muscle.h act_min: the excitation and the activation are held at or above it), its sites in path
order, each dict(body, pos) (a fixed site: its offset in the engine body's frame) or dict(body, coef, qadr, dof) (a moving site: its
offset sum_k coef[k] theta^k, coef [5][3], theta the coordinate q[qadr] of a hinge whose dof is dof; an optional range [lo, hi] on that
coordinate, the interval the quartic was fitted over, outside which the engine holds theta at the nearer end: such a site is
site_moving 2 with site_off3 (lo, hi, 0), and its case builds with D16_BODY_MSITE_RANGE, core/soft/muscle.h msite_hold). The Millard law (muscle.h section
4m) reads each muscle's curve set (millard.py bakes the sets' tables) and pen_h = lopt sin(pennation), lce_min = max(the active curve's
minimum normalized length times lopt, pen_h / sin(the set's maximum pennation angle)) as OpenSim's Millard2012EquilibriumMuscle sets its
minimum fibre length, and the set's own passive curve (pfl_a 1, pfl_b 0). A muscle is rigid (rigid-tendon routing) when its source
says so or lslack < 0.05 lopt (the engine's rule, muscle.h's rigid table). The fiber damping beta is OpenSim's as it runs it
(Millard2012EquilibriumMuscle.cpp extendFinalizeFromProperties): under 0.001 OpenSim runs a muscle undamped (beta 0), so a beta in
(0, 0.001) is refused; an undamped muscle whose source tendon is compliant is OpenSim's classic Hill model, which needs a minimum
activation of at least 0.01 and adjusts its curves, where the engine's Millard law is the damped one (muscle.h section 4m), so it is
refused; every other muscle is OpenSim's damped or rigid-tendon model, whose set must hold
minimum_value, concentric_slope_at_vmax and eccentric_slope_at_vmax at 0, as OpenSim sets them. Those rules are the Millard family's
(millard_rules). A muscle reading a table set (millard.py: curves baked elsewhere) follows its set instead: lce_min = max(the set's
min_norm_fiber_length times lopt, the pennation bound above), fiber_damping at least the set's damping_floor (every muscle, rigid or
compliant), and an undamped compliant muscle (compliant as the engine routes it: not rigid by its flag or by lslack) only on a set whose tendon curve is strictly increasing (millard.tendon_strictly_increasing),
or with an act_min above 0 on a set whose active force rises strictly with the fibre's velocity (millard.active_fibre_strictly_increasing).
A case where a muscle has an act_min above 0 or a set a velocity_scale_at_rest under 1 appends ACT's arrays (case_tables.py) and builds
with D16_BODY_ACT_LAW.

The path tables follow core/soft/muscle.h: the slots are the law's bodies below the root in level order, slot 0 the root's frame (the
root, of any joint type, moves every site, so it never enters a row); a muscle's joint entries are the joints that move some but not all of its sites,
in body order, each with the mask of the sites it moves; its row's dofs are those entries' dofs (a coupled joint's master's) and its
moving sites' dofs, ascending; seed_joints lists every independent joint; the muscle order perm is the identity and the tau gather
(g_off, g_ent) is mus_classes.h's mus_gather rule for it.

A muscle may carry path_poly = dict(variables=[dict(joint, body, qadr, kind)], lo, hi, exponents, coef) (diffneusim.model.mjcf path_poly):
its length is that polynomial of its joint coordinates (muscle.h section 2p) and its row the polynomial's derivative, while its sites
keep the path's tables (they still define the row's dofs and are drawn). Each variable's joint must be one of the muscle's joint
entries (a joint that moves some but not all of its sites), so it has a row slot. Such a case appends POLY's arrays (case_tables.py)
and builds with D16_BODY_PATH_POLY.

A site may carry active = dict(qadr, lo, hi): it is on the path while lo <= q[qadr] < hi only (an end may be infinite); and a moving site
curve in place of coef: rows [x0, c0 .. c4], each c an [x, y, z], its offset sum_k c_k (theta - x0)^k, row i >= 1 from its own x0 on, row 0
below row 1's (diffneusim.model.joint_curve's rows, a vector for each number). Such a muscle's path is another one on each side of those
values of its coordinates (muscle.h section 2v): paths() lists them whole, each with fixed sites and quartics alone, and the case holds
them behind the muscles' own paths, all over the one row of dofs any of them has. Such a case, and one where a path of sites crosses a
joint on a curve of several pieces, appends PIECES' arrays (case_tables.py) and builds with D16_BODY_PATH_PIECES.
"""
import json
import math
import pathlib

import numpy as np

from diffneusim.engine.case_tables import ACT, FLOATS, MILLARD, PATH_POLY_NV, PIECES, POLY, TABLE
from diffneusim.model import joint_curve, millard

MJT = {"hinge": 1, "slide": 2, "ball": 3}   # muscle.h MuscleJointType (fixed 0, free 4)
MAX_SITES = 31                           # a path's sites: the site masks are signed 32-bit ints (k_mus_host.cuh mus_site_mmask: at most 31)
MAX_PATHS = 4096                         # a muscle's paths between its points' switches
MIN_DAMPING = 0.001                      # OpenSim's MIN_NONZERO_DAMPING_COEFFICIENT (Millard2012EquilibriumMuscle.cpp)
KJT = {"hinge": 1, "slide": 2, "ball": 3, "free": 4}   # kin::JointType (fixed 0, revolute 1, slide 2, ball 3, free 4)
NAN = float("nan")


def _ancestors(B, b):
    out = []
    while b > 0:
        out.append(b)
        b = B[b]["parent"]
    return out


def slots(law):
    """the slot of each law body (the root's is 0, the world's -1) and the slots' bodies in level order, with the level offsets"""
    B = law["bodies"]
    assert B[1]["parent"] == 0 and all(B[b]["parent"] != 0 for b in range(2, len(B))), "the root is body 1, the only body under the world"
    depth = {1: 0}
    for b in range(2, len(B)):
        depth[b] = depth[B[b]["parent"]] + 1
    order = sorted(range(2, len(B)), key=lambda b: (depth[b], b))
    slot = {0: -1, 1: 0}
    slot.update({b: i + 1 for i, b in enumerate(order)})
    lev_off, lv = [1], 1
    for i, b in enumerate(order):
        if depth[b] != lv:
            lev_off.append(i + 1)
            lv = depth[b]
    lev_off.append(len(order) + 1)
    return slot, [1] + order, lev_off


def _joint_dofs(b):
    """the dofs a law body's joint moves: its own, or its master's for a coupled joint"""
    if b.get("master_dadr", -1) >= 0:
        return [b["master_dadr"]]
    return list(range(b["dadr"], b["dadr"] + (3 if b["jtype"] == "ball" else 1)))


def gather(nv, nm, perm, row_off, row_dof, kd):
    """mus_classes.h mus_gather: per round of 32 muscles and dof d, the round's lanes in order, each lane's row entries on d"""
    g_off, g_ent = [0], []
    for r in range((nm + 31) // 32):
        for d in range(nv):
            for ln in range(32):
                if 32 * r + ln >= nm:
                    break
                m = perm[32 * r + ln]
                for k in range(row_off[m], row_off[m + 1]):
                    if row_dof[k] == d:
                        g_ent.append(ln * kd + (k - row_off[m]))
            g_off.append(len(g_ent))
    return g_off, g_ent


def millard_rules(mu, b, beta):
    """the Millard family's damping and curve rules, as OpenSim's Millard2012EquilibriumMuscle runs them (the module docstring)"""
    assert not 0 < beta < MIN_DAMPING, (
        f"muscle {mu['name']}: fiber_damping {beta!r} under 0.001: OpenSim runs it as 0, undamped (MIN_NONZERO_DAMPING_COEFFICIENT, "
        f"Millard2012EquilibriumMuscle.cpp); give 0 or at least 0.001")
    assert beta >= MIN_DAMPING or mu["rigid"], (
        f"muscle {mu['name']}: fiber_damping {beta!r} with a compliant tendon: OpenSim's classic Hill model, which needs a minimum "
        f"activation of at least 0.01 and curves of its own (Millard2012EquilibriumMuscle.cpp), where the engine's Millard law is the "
        f"damped one (muscle.h section 4m); give fiber_damping >= 0.001 or a rigid tendon (ignore_tendon_compliance)")
    a, v = b["active_force_length"], b["force_velocity"]   # OpenSim's damped and rigid-tendon models run these three at 0
    assert a["minimum_value"] == 0 and v["concentric_slope_at_vmax"] == 0 and v["eccentric_slope_at_vmax"] == 0, (
        f"muscle {mu['name']}: a damped or rigid-tendon Millard muscle reads a set whose minimum_value, concentric_slope_at_vmax and "
        f"eccentric_slope_at_vmax are 0, as OpenSim sets them (set {mu['set']!r})")


def paths(mu):
    """a muscle's switches and its paths of sites between them: ([(qadr, value, step)], [sites]). Path number k = the sum of the steps of
    the switches passed (q[qadr] >= value) holds the sites on it there, each fixed (body, pos) or moving on one quartic (body, coef, qadr,
    dof), so number 0 is the one below every switch"""
    at = {}
    for s in mu["sites"]:
        if "active" in s:
            a = s["active"]
            assert a["lo"] < a["hi"], f"muscle {mu['name']}: a site's active range [lo, hi], lo < hi"
            at.setdefault(int(a["qadr"]), set()).update(float(x) for x in (a["lo"], a["hi"]) if math.isfinite(x))
        if "curve" in s:
            at.setdefault(int(s["qadr"]), set()).update(float(r[0]) for r in s["curve"][1:])
    at = {q: sorted(v) for q, v in sorted(at.items())}
    switches, step = [], 1
    for q, v in at.items():
        switches += [(q, x, step) for x in v]
        step *= len(v) + 1
    assert step <= MAX_PATHS, (f"muscle {mu['name']}: {step} paths between the switches of its {len(at)} coordinates (at most {MAX_PATHS}: the case holds "
                               f"each one whole): give its length as a polynomial of the joint coordinates (path_poly)")
    out = []
    for number in range(step):
        below, rest = {}, number   # per coordinate the switch passed last, the start of the piece this path holds on
        for q, v in at.items():
            rest, i = divmod(rest, len(v) + 1)
            below[q] = v[i - 1] if i else -math.inf
        sites = []
        for s in mu["sites"]:
            if "active" in s and not s["active"]["lo"] <= below[s["active"]["qadr"]] < s["active"]["hi"]:
                continue
            if "curve" in s:
                c = np.asarray(site_piece(s["curve"], below[s["qadr"]]), np.float64)
                s = dict(body=s["body"], pos=c[0]) if not c[1:].any() else dict(body=s["body"], coef=c, qadr=s["qadr"], dof=s["dof"])
            sites.append(s)
        out.append(sites)
    return switches, out


def site_piece(rows, x):
    """a moving site's quartic [5][3] in the powers of its coordinate where the piece that starts at or below x holds"""
    r = rows[sum(float(r[0]) <= x for r in rows[1:])]
    return np.array([joint_curve.powers(a) for a in joint_curve.axes([r])]).T


def case_arrays(law, muscles, sets):
    """the case's named arrays (dims, TABLE, perm and the Millard law's arrays)"""
    B, nv = law["bodies"], law["nv"]
    nm = len(muscles)
    assert nm > 0, "a muscle case has muscles"
    slot, order, lev_off = slots(law)
    names = [s for s, _ in sets]
    S = {k: [] for k in ("site_body", "site_off3", "site_moving", "site_cdof_q", "site_slot", "site_coef", "jent_body", "jent_mask", "jent_slot",
                         "row_dof")}
    site_off, row_off, jent_off = [0], [0], [0]
    PP = dict(pp_off=[0], pp_var=[0], pv_kind=[], pv_q=[], pv_slot=[], pv_box=[], pp_exp=[], pp_coef=[])
    SW = dict(sw_off=[0], sw_q=[], sw_at=[], sw_add=[], sw_path=[])
    pieces = False   # whether a path of sites needs PIECES' arrays

    def entries(mu, sites):
        """the joints that move some but not all of a path's sites, in body order, each with the mask of those"""
        n = len(sites)
        assert 2 <= n <= MAX_SITES, f"muscle {mu['name']}: {n} sites (a path has 2 to {MAX_SITES}: the site masks are signed 32-bit ints)"
        anc = [set(_ancestors(B, s["body"])) for s in sites]
        masks = [(b, sum(1 << j for j in range(n) if b in anc[j])) for b in range(2, len(B))]
        return [(b, mask) for b, mask in masks if 0 < mask < (1 << n) - 1]

    def add(mu, sites, ents, at):
        """one path's sites and joint entries; at: dof -> the muscle's row slot"""
        for b, mask in ents:
            S["jent_body"].append(slot[b])
            S["jent_mask"].append(mask)
            S["jent_slot"].append(at[_joint_dofs(B[b])[0]])
        for s in sites:
            S["site_body"].append(max(slot[s["body"]], 0))   # (the world has no slot, and nothing reads a polynomial's sites)
            if "coef" in s:
                c = np.asarray(s["coef"], np.float64)
                assert c.shape == (5, 3), f"muscle {mu['name']}: a moving site's coef is [5][3]"
                if "range" in s:
                    lo, hi = (float(x) for x in s["range"])
                    assert math.isfinite(lo) and math.isfinite(hi) and lo < hi, f"muscle {mu['name']}: a moving site's range [lo, hi], lo < hi"
                    S["site_off3"].append([lo, hi, 0.0])
                    S["site_moving"].append(2)
                else:
                    S["site_off3"].append([0.0, 0.0, 0.0])
                    S["site_moving"].append(1)
                S["site_cdof_q"].append(int(s["qadr"]))
                S["site_slot"].append(at[s["dof"]])
                S["site_coef"].append(c.ravel().tolist())
            else:
                S["site_off3"].append([float(x) for x in s["pos"]])
                S["site_moving"].append(0)
                S["site_cdof_q"].append(-1)
                S["site_slot"].append(-1)
                S["site_coef"].append([0.0] * 15)
        site_off.append(site_off[-1] + len(sites))
        jent_off.append(jent_off[-1] + len(ents))

    behind = []   # the paths past the muscles' first ones, which follow all of those in the tables
    for mu in muscles:
        grounded = any(s["body"] == 0 for s in mu["sites"])      # to the world: the root moves the other sites alone, which no table entry holds
        assert not grounded or ("path_poly" in mu and B[1]["jtype"] == "hinge"), (
            f"muscle {mu['name']}: a site on the world body: the tables' paths hang on the root, so its length is a polynomial of the joint "
            f"coordinates (path_poly), the root's among them, which a {B[1]['jtype']} root needs to be a hinge for")
        switches, each = paths(mu)
        assert len(each) == 1 or "path_poly" not in mu, f"muscle {mu['name']}: a polynomial length (path_poly) and a path in pieces"
        ents = [entries(mu, sites) for sites in each]
        dofs = sorted({d for e in ents for b, _ in e for d in _joint_dofs(B[b])} | {s["dof"] for sites in each for s in sites if "coef" in s}
                      | set(_joint_dofs(B[1]) if grounded else ()))
        at = {d: k for k, d in enumerate(dofs)}
        add(mu, each[0], ents[0], at)
        SW["sw_path"].append(nm + len(behind))
        behind += [(mu, *p, at) for p in zip(each[1:], ents[1:])]
        for k, x in zip(("sw_q", "sw_at", "sw_add"), zip(*switches)):
            SW[k] += x
        SW["sw_off"].append(len(SW["sw_q"]))
        pieces = pieces or len(each) > 1 or ("path_poly" not in mu and any(len(B[b].get("curve", ())) > 1 for b, _ in ents[0]))
        S["row_dof"] += dofs
        if "path_poly" in mu:
            poly_rows(mu, B, slot, at, PP)
        else:
            PP["pp_off"].append(PP["pp_off"][-1])
            PP["pp_var"].append(PP["pp_var"][-1])
        row_off.append(row_off[-1] + len(dofs))
    for p in behind:
        add(*p)
    ns = max(np.diff(site_off))
    kd = max(np.diff(row_off))
    perm = list(range(nm))
    g_off, g_ent = gather(nv, nm, perm, row_off, S["row_dof"], kd)
    # the slots
    ntot = len(order)
    sp, kjt, bjt, sq, sv = [-1] + [0] * (ntot - 1), [0] * ntot, [0] * ntot, [0] + [0] * (ntot - 1), [-1] + [0] * (ntot - 1)
    axis, cq, cc = [[0.0] * 3 for _ in range(ntot)], [-1] * ntot, [[0.0] * 5 for _ in range(ntot)]
    pos, quat = [[0.0] * 3 for _ in range(ntot)], [[1.0, 0.0, 0.0, 0.0] for _ in range(ntot)]
    crv_off, crv = [0, 0], []
    for i, b in enumerate(order[1:], 1):
        e = B[b]
        sp[i] = slot[e["parent"]]
        kjt[i], bjt[i] = KJT[e["jtype"]], MJT[e["jtype"]]
        coupled = e.get("master_qadr", -1) >= 0
        sq[i], sv[i] = (e["master_qadr"], e["master_dadr"]) if coupled else (e["qadr"], e["dadr"])
        axis[i] = [float(x) for x in e["axis"]] if e["jtype"] in ("hinge", "slide") else [0.0, 0.0, 1.0]
        if coupled:   # of a curve of several pieces its piece at 0: what a path of sites reads of it is in PIECES' crv
            rows = e.get("curve", [[0.0, 0.0, float(e["coef"]), 0.0, 0.0, 0.0]])
            cq[i], cc[i] = e["master_qadr"], joint_curve.powers([joint_curve.piece(rows, 0.0)])
        crv += [[float(x) for x in r] for r in e.get("curve", ())] if len(e.get("curve", ())) > 1 else []
        crv_off.append(len(crv))
        pos[i], quat[i] = [float(x) for x in e["pos"]], [float(x) for x in e["quat"]]
    seed = [[KJT[b["jtype"]], b["qadr"], b["dadr"]] for b in B[1:] if b.get("qadr", -1) >= 0]
    # the muscles' values (the Geyer law's own fields unused: NaN, pe_rest 1, as a Millard case holds them)
    for s, b in sets:
        millard.check_set(b, s)
    blk = dict(sets)
    strict = {}   # a table set's tendon_strictly_increasing and active_fibre_strictly_increasing, computed once and only when a muscle needs it
    sinmax = {s: math.sin(float(b["maximum_pennation_angle"])) for s, b in sets}
    out = dict(fmax=[], lopt=[], lslack=[], vmax=[], beta=[], tau_act=[], tau_deact=[], tausmooth=[], rigid=[], mset=[], pen_h=[], lce_min=[], act_min=[], act_vrest=[])
    for mu in muscles:
        for k in ("fmax", "lopt", "lslack", "vmax", "beta", "tau_act", "tau_deact", "tausmooth"):
            v = float(mu[k])
            assert math.isfinite(v) and (v > 0 or (k == "tausmooth" and v >= 0) or (k == "beta" and v >= 0)), f"muscle {mu['name']}: {k} {v!r}"
            out[k].append(v)
        assert mu["set"] in blk, f"muscle {mu['name']}: no curve set {mu['set']!r} ({names})"
        b = blk[mu["set"]]
        rigid = bool(mu["rigid"]) or mu["lslack"] < 0.05 * mu["lopt"]
        beta = float(mu["beta"])
        amin = float(mu.get("act_min", 0.0))
        assert 0 <= amin < 1, f"muscle {mu['name']}: minimum_activation in [0, 1), got {amin!r}"
        out["act_min"].append(amin)
        out["act_vrest"].append(millard.velocity_scale_at_rest(b))
        if millard.is_table_set(b):
            floor = float(b["damping_floor"])
            assert beta >= floor, (
                f"muscle {mu['name']}: fiber_damping {beta!r} under its curve set's damping_floor {floor!r} (set {mu['set']!r})")
            if beta == 0 and not rigid and mu["set"] not in strict:
                strict[mu["set"]] = millard.tendon_strictly_increasing(b), millard.active_fibre_strictly_increasing(b)
            assert beta > 0 or rigid or strict[mu["set"]][0] or (amin > 0 and strict[mu["set"]][1]), (
                f"muscle {mu['name']}: an undamped compliant fibre on set {mu['set']!r}, whose tendon curve is not strictly increasing: the "
                f"fibre solve's derivative can vanish (muscle.h section 4m); give fiber_damping > 0, a strictly increasing tendon table, or a "
                f"minimum_activation > 0 with an active curve above 0 and a strictly increasing force-velocity curve")
        else:
            millard_rules(mu, b, beta)
        alpha = float(mu["pennation"])
        assert 0 <= alpha < math.pi / 2, f"muscle {mu['name']}: pennation_angle_at_optimal in [0, pi / 2)"
        pen_h = mu["lopt"] * math.sin(alpha)
        from_pen = pen_h / sinmax[mu["set"]] if pen_h > 0 and sinmax[mu["set"]] > 0 else 0.0
        out["rigid"].append(int(rigid))
        out["mset"].append(names.index(mu["set"]))
        out["pen_h"].append(pen_h)
        out["lce_min"].append(max(from_pen, millard.min_norm_fiber_length(b) * mu["lopt"]))
    mc_i, mc_f, mc_knot, mc_sinmax = millard.bake_sets(sets)
    K = len(sets)
    nsite = len(S["site_body"])
    C = dict(dims=[law["nq"], nv, nm, nsite, ntot, len(lev_off) - 1, (nm + 31) // 32, int(kd), int(ns), len(S["row_dof"]),
                   len(S["jent_body"])],
             fmax=out["fmax"], lopt=out["lopt"], lslack=out["lslack"], vmax=out["vmax"], W=[NAN] * nm, C=[NAN] * nm, N=[NAN] * nm,
             K=[NAN] * nm, eref=[NAN] * nm, pe_rest=[1.0] * nm, pe_eps=[NAN] * nm, beta=out["beta"], tau_act=out["tau_act"],
             tau_deact=out["tau_deact"], tausmooth=out["tausmooth"], rigid=out["rigid"], site_off=site_off, row_off=row_off,
             row_dof=S["row_dof"], jent_off=jent_off, jent_body=S["jent_body"], jent_mask=S["jent_mask"], jent_slot=S["jent_slot"],
             site_body=S["site_body"], site_off3=S["site_off3"], site_moving=S["site_moving"], site_cdof_q=S["site_cdof_q"],
             site_slot=S["site_slot"], site_coef=S["site_coef"], body_jtype=bjt, body_jaxis=axis, body_cpl_qadr=cq, body_cpl_coef=cc,
             lev_off=lev_off, slot_parent=sp, slot_kjt=kjt, slot_qadr=sq, slot_vadr=sv, seed_joints=seed, slot_pos=pos, slot_quat=quat,
             g_off=g_off, g_ent=g_ent, perm=perm, law=[1, K, 4 * K], mset=out["mset"], pen_h=out["pen_h"], lce_min=out["lce_min"],
             pfl_a=[1.0] * nm, pfl_b=[0.0] * nm, mc_i=mc_i, mc_f=mc_f, mc_knot=mc_knot, mc_sinmax=mc_sinmax,
             pfl_curve=[4 * s + 1 for s in out["mset"]])
    if PP["pp_off"][-1] > 0:   # a case with a polynomial path carries POLY's arrays; one without carries none
        C.update(PP)
    if max(out["act_min"]) > 0 or min(out["act_vrest"]) < 1:   # the same for ACT's
        C.update({k: out[k] for k in ACT})
    if pieces:
        C.update(SW, crv_off=crv_off, crv=np.reshape(crv, (-1, 6)))
    return {k: np.asarray(v, dtype=np.float64 if (k in FLOATS or k in ("mc_f", "mc_knot", "mc_sinmax")) else np.int32) for k, v in C.items()}


def poly_rows(mu, B, slot, at, PP):
    """a muscle's polynomial path into the case's POLY arrays: each variable's kind, coordinate, row slot (its joint's first dof's, at:
    dof -> slot; a coupled hinge's entry carries its master's dof, so a crossing through a coupled body alone has the slot too) and box,
    each term's exponents (padded to PATH_POLY_NV) and coefficient"""
    pp = mu["path_poly"]
    nv = len(pp["variables"])
    assert 1 <= nv <= PATH_POLY_NV, f"muscle {mu['name']}: a polynomial path has 1 to {PATH_POLY_NV} variables"
    for i, v in enumerate(pp["variables"]):
        b = v["body"]
        dof = _joint_dofs(B[b])[0]
        assert dof in at, (f"muscle {mu['name']}: polynomial variable {v['joint']!r} is not a joint the path crosses (it moves none "
                           f"or all of the muscle's sites), so it has no moment arm slot")
        jt = B[b]["jtype"]
        assert (v["kind"] == -1 and jt == "hinge" and B[b].get("master_qadr", -1) < 0) or (v["kind"] in (0, 1, 2) and jt == "ball"), (
            f"muscle {mu['name']}: polynomial variable {v['joint']!r}: kind {v['kind']} on a {jt} joint")
        assert v["qadr"] == B[b]["qadr"], f"muscle {mu['name']}: polynomial variable {v['joint']!r}: q index {v['qadr']} is not its joint's"
        lo, hi = float(pp["lo"][i]), float(pp["hi"][i])
        assert math.isfinite(lo) and math.isfinite(hi) and lo < hi, f"muscle {mu['name']}: polynomial variable {i}: box [lo, hi], lo < hi"
        PP["pv_kind"].append(int(v["kind"]))
        PP["pv_q"].append(int(v["qadr"]))
        PP["pv_slot"].append(int(at[dof]))
        PP["pv_box"].append([lo, hi])
    for e, c in zip(pp["exponents"], pp["coef"], strict=True):
        assert len(e) == nv, f"muscle {mu['name']}: a term's exponents, one per variable"
        PP["pp_exp"].append([int(x) for x in e] + [0] * (PATH_POLY_NV - nv))
        assert math.isfinite(float(c)), f"muscle {mu['name']}: a term's coefficient is finite, got {c!r}"
        PP["pp_coef"].append(float(c))
    PP["pp_off"].append(PP["pp_off"][-1] + len(pp["coef"]))
    PP["pp_var"].append(PP["pp_var"][-1] + nv)


def write_case(d, C):
    """case.json (the arrays' names, dtypes, shapes and byte offsets, 8-byte aligned) and case.bin (the arrays packed), the format
    diffneusim.model.read_case reads"""
    names = ["dims"] + [k for k in TABLE if k != "seed_joints"]
    names.insert(names.index("slot_pos"), "seed_joints")
    names += ["perm"] + MILLARD + (POLY if "pp_off" in C else []) + (ACT if "act_min" in C else []) + (PIECES if "sw_off" in C else [])
    assert set(names) == set(C), sorted(set(names) ^ set(C))
    meta, raw = [], bytearray()
    for k in names:
        a = C[k]
        dt = {np.dtype(np.float64): "f8", np.dtype(np.int32): "i4"}[a.dtype]
        raw += b"\0" * (-len(raw) % 8)
        meta.append(dict(name=k, dtype=dt, offset=len(raw), shape=list(a.shape)))
        raw += np.ascontiguousarray(a).tobytes()
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    (d / "case.json").write_bytes(json.dumps(dict(arrays=meta)).encode())
    (d / "case.bin").write_bytes(bytes(raw))
