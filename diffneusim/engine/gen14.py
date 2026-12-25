"""The x14 model header from a body's law JSON: core/soft/gpu/generated/x14_soft_<tag>.cuh, the header k_pre, k_post and the adjoint
compile. Every shipped x14 header was written by this generator (tests/test_generated_headers.py regenerates each from its law and
compares bytes). The header holds
  structure (constexpr + __constant__ + __device__ copies): the level table, per body its parent / joint type / coordinate addresses /
    first expanded dof, per expanded dof (the MuJoCo expanded model's dof order: root 6, then per body in order) its body, kind (0 the
    root's world translation k, 1 a body axis k of a free / ball joint, 2 a hinge axis, 3 a slide axis: a translation along the
    body-attached axis), axis index and reduced dof; M's pair table (for
    each packed lower entry t of M_r, the expanded pairs (i, j), j's body an ancestor-or-self of i's, i the deeper); the bias gather
    (per reduced dof its expanded dofs); limits, springs, ball_rom; the contact layer's geoms, pairs and per-pair contact support;
  values (one array V, uploaded in T): per body pos 3, quat 4, axis 3, ipos 3, iquat 4, inertia 3, mass 1 (21); per expanded dof its
    coefficient; per pair its weight w = c_i c_j (x 2 when i != j map to one dof); armature, damping; limits' coef, range 2, margin,
    diagA and the soft-constraint stiffness, damping and impedance (solref, solimp through impedance.h's operations); springs k, rest;
    ball_rom lo 3, hi 3, d_lim 3, a, w, beta; gravity 3; body invweight0 2 per body; geoms and pairs; the curves' rows (6 each).
A body with NV > 64 is phase B's: its header stops a build without -DD16_NV_GT64, includes the split factor's tables
(core/soft/gpu/generated/split_<tag>.cuh, written here by gen_split.split_header, which refuses a body the split is not exact on) and
adds FANIN and FANR (the tree gather's most descendants at one body: over all rounds, and per round), NW (dof mask words) and NLW
(limit mask words); its contact support may reach 20 dofs.
The kernels' tree assumptions are asserted here, because their own host asserts are gone under -DNDEBUG: one root under the world
(body 1, of any joint type; a root other than a free joint with a second moving body below it), at most 32 bodies per level, at most 4 root children, at most 2 descendants per gather round below phase B (4 for a body
the header marks D16_BODY_FAN4, which scan14.h's gather then packs 4 to a word, 8 to a word of twice the size with D16_BODY_FAN8; a fan of
9 or more is refused), at most 64 bodies below the root for a body of 37 dofs or fewer (D16_BODY_SCAN_SLOTS).
Nine markers are written after the stamp, and only for a body that needs them (a shipped body's header carries none):
  D16_BODY_FAN4: some gather round has 3 or more descendants at one body (or x14_header(..., fan4=True), the tests' force);
  D16_BODY_FAN8: some gather round has 5 to 8 (with D16_BODY_FAN4);
  D16_BODY_NLIM0: the body has no joint limit, so the taped forward writes its two clamp words itself (l2x14.cuh);
  D16_BODY_SLIDE: the body has a slide joint (the kernels' and the adjoint's slide branches);
  D16_BODY_NOFREE_ROOT: the root is a hinge, slide or ball joint (kernel P's world-parent branch, k_post without the root's 7
    coordinates, the adjoint's generic root); such a body always has the ball tables (D16_BODY_BALLS), whose lanes then hold no root;
  D16_BODY_HINGE_EXP: some hinge has an exponential spring (the law's passive.hinge_exp: kernel P's and the adjoint's hinge spring
    lanes, the tables HxDof and HxQadr);
  D16_BODY_CURVE: some joint follows a curve of its master's coordinate (the law's "curve": core/soft/curve14.h; every coupled slide): the
    tables CurveOff and CurveN and the values O_CURVE, kernel P's and the adjoint's curve branches;
  D16_BODY_SCAN_SLOTS n: the adjoint's tree scan holds n words of 32 bodies, for a body whose count is not the one of its dof class
    (scan14.h: at most 32 below the root at 32 dofs or fewer, exactly 64 at 33 to 64);
  D16_BODY_QFRC: the body has torque actuators (the law's motors): the control step takes an applied generalized force per substep,
    added to the muscles' (x14_engine_kernels.cuh), and the adjoint returns its cotangent.
  python -m diffneusim.engine.gen14 LAW.json [--out DIR]      (DIR defaults to core/soft/gpu/generated)
"""
import argparse
import json
import math
import pathlib

from diffneusim._paths import ROOT
from diffneusim.model import joint_curve

GEN = ROOT / "core" / "soft" / "gpu" / "generated"


def law_tag(L):
    """the header's namespace stem: x14_soft_<fused tag 12>, with the floor's suffix (_mmfloor), then a contact variant's and a solver
    variant's (the law's "contact_variant", "solver_variant" n<cap>t<k> for tolerance 10^-k: the name follows the values, asserted).
    Absent, the name is the fused tag's alone."""
    tag = L["source"]["fused_tag"][:12]
    ns = f"x14_soft_{tag}" + ("_mmfloor" if L.get("floor") == "mm" else "")
    if L.get("contact_variant"):
        assert str(L["contact_variant"]).isalnum() and str(L["contact_variant"]).islower(), L["contact_variant"]
        ns += f"_{L['contact_variant']}"
    if L.get("solver_variant"):
        sv, it, tol = str(L["solver_variant"]), int(L["opt"]["iterations"]), float(L["opt"]["tolerance"])
        k = round(-math.log10(tol))
        assert sv == f"n{it}t{k}" and tol == float(f"1e-{k}"), (sv, it, tol)
        ns += f"_{sv}"
    return ns


def x14_header(law_path, out_dir=GEN, *, ball_tables=False, fan4=False):
    """write the model header (and a phase B body's split header) for the law at law_path into out_dir; returns (its path, a summary
    line). ball_tables=True forces D16_BODY_BALLS tables even on a legacy 2-ball, 2-ROM law. fan4=True writes the D16_BODY_FAN4 marker
    whatever the body's fan-in (the tests' bit-for-bit comparison against the legacy gather); it is for a body below phase B only."""
    law_path = pathlib.Path(law_path)
    L = json.loads(law_path.read_text())
    NS = law_tag(L)
    B = L["bodies"]; nb, nq, nv = len(B), L["nq"], L["nv"]
    PHASE_B = nv > 64
    JT = {"world": -1, "free": 0, "ball": 1, "slide": 2, "hinge": 3}
    assert all(b["jtype"] in JT for b in B), f"{NS}: joint types {sorted({b['jtype'] for b in B} - set(JT))}"
    # the joints on a curve of their master's coordinate (core/soft/curve14.h); a coupled slide is one, a line being a curve of one row
    CV = {i: b["curve"] for i, b in enumerate(B) if "curve" in b}
    for i, b in enumerate(B):
        coupled = i > 0 and b.get("master_dadr", -1) >= 0
        assert b["jtype"] != "slide" or not coupled or i in CV, f"{NS}: a coupled slide joint without a curve (body {i})"
        if i in CV:
            assert coupled and b["jtype"] in ("hinge", "slide") and b["coef"] == 1.0, f"{NS}: body {i}: a curve is a coupled hinge's or slide's, with coef 1"
            assert i > 1, f"{NS}: the root's joint is on a curve"
            joint_curve.check(b["curve"], f"{NS}: body {i}'s curve")
    assert not CV or not PHASE_B, f"{NS}: a joint on a curve is for a body of nv <= 64 (phase B's fused level sweep has no such joint yet)"
    slide = any(b["jtype"] == "slide" for b in B)
    # the taped forward's active-limit mask has one bit per limit: no limit may have both sides within its margin
    assert all(abs(l["range"][1] - l["range"][0]) > 2 * l["margin"] for l in L["limits"]), "a limit could be active on both sides"
    # kp14.cuh's Shared14 stores no ci / fs / DOWN block for body 0: only the root (body 1) may have the world as parent
    assert [i for i in range(1, nb) if B[i]["parent"] == 0] == [1], f"{NS}: kp14.cuh needs one root body under the world (body 1)"
    free_root = B[1]["jtype"] == "free"
    assert sum(b["jtype"] == "free" for b in B) == int(free_root), f"{NS}: a free joint is the root's only (body 1)"
    # the adjoint's scan holds the bodies below the root (scan14.h: kNScan = NB - 2 slots), so a root other than a free joint that is
    # the only moving body would give it zero-length arrays
    assert free_root or nb >= 3, f"{NS}: a root other than a free joint needs a second moving body below it (NB {nb})"
    # phase B's fused level sweep (sweep14.h) and its split tables have no generic root block
    assert free_root or not PHASE_B, f"{NS}: a root other than a free joint is for a body of nv <= 64 (phase B has no such root yet)"
    # levels: depth of each body (world 0)
    depth = [0] * nb
    for i in range(1, nb):
        depth[i] = depth[B[i]["parent"]] + 1
    nlev = max(depth)
    levels = [[i for i in range(1, nb) if depth[i] == l] for l in range(1, nlev + 1)]
    lev_off, lev_body = [0], []
    for lv in levels:
        lev_body += lv; lev_off.append(len(lev_body))
    # expanded dofs (MuJoCo's order of the expanded model: bodies in order, a body's joint dofs in order)
    E = []   # (body, kind, k, dof, coef)
    j0 = [-1] * nb
    for i in range(1, nb):
        b = B[i]
        j0[i] = len(E)
        if b["jtype"] == "free":
            for k in range(6):
                E.append((i, 0 if k < 3 else 1, k % 3, b["dadr"] + k, 1.0))
        elif b["jtype"] == "ball":
            for k in range(3):
                E.append((i, 1, k, b["dadr"] + k, 1.0))
        elif b["jtype"] == "slide":
            E.append((i, 3, 0, b["master_dadr"] if i in CV else b["dadr"], 1.0))
        else:
            assert b["jtype"] == "hinge", (i, b["jtype"])
            if b.get("master_dadr", -1) >= 0:
                E.append((i, 2, 0, b["master_dadr"], b["coef"]))
            else:
                E.append((i, 2, 0, b["dadr"], 1.0))
    ne = len(E)
    assert ne == L["ne"], ne
    # the kernels' tree assumptions, checked here because their own host asserts are gone under -DNDEBUG
    assert max(len(lv) for lv in levels) <= 32, "kp14.cuh's level loops put one body on a lane"
    KNR = next(r for r in range(16) if (1 << r) > nlev)   # scan14.h's rounds

    def anc2(r, c):   # scan14.h t14_anc_host: the 2^r-th ancestor of c (the root counts, the world does not); -1 past the root
        x = c
        for _ in range(1 << r):
            if x < 1:
                break
            x = B[x]["parent"] if x >= 2 else -1
        return x if x >= 1 else -1

    assert not (fan4 and PHASE_B), "D16_BODY_FAN4 is for a body below phase B (phase B's gather is unrolled to its fan-in)"
    fanr = [0] * KNR
    maxfan = 0
    for r in range(KNR):
        for b in range(2, nb):
            fan = sum(anc2(r, c) == b for c in range(2, nb))
            if PHASE_B:   # the gather unrolled to each round's fan-in
                fanr[r] = max(fanr[r], fan)
            else:
                assert fan <= 8, f"scan14.h's gather holds 8 descendants (D16_BODY_FAN8): round {r}, body {b} ({B[b]['name']}) has {fan}"
                maxfan = max(maxfan, fan)
    markers = ""
    # scan14.h's slots of 32 bodies: one at 32 dofs or fewer, two (full) at 33 to 64; a body its class's do not hold names its own count
    if not PHASE_B and (nb - 2 > 32 if nv <= 32 else nb - 2 != 64):
        slots = (nb - 2 + 31) // 32
        assert slots <= 2, f"{NS}: {nb - 2} bodies below the root: the tree scan holds at most 64 for a body of 37 dofs or fewer (scan14.h)"
        markers += f"#ifndef D16_BODY_SCAN_SLOTS\n#define D16_BODY_SCAN_SLOTS {slots}\n#endif\n"
    if fan4 or maxfan >= 3:   # a body of fan 2 or less keeps the legacy gather (and its header, byte for byte)
        markers += "#ifndef D16_BODY_FAN4\n#define D16_BODY_FAN4\n#endif\n"
    if maxfan >= 5:
        markers += "#ifndef D16_BODY_FAN8\n#define D16_BODY_FAN8\n#endif\n"
    assert sum(B[c]["parent"] == 1 for c in range(2, nb)) <= 4, "scan14.h: at most 4 root children"

    def anc_or_self(a, b):   # body a is b or an ancestor of b
        while b > 0:
            if a == b:
                return True
            b = B[b]["parent"]
        return a == b

    TRI = lambda i, j: i * (i + 1) // 2 + j  # noqa: E731
    ntri = nv * (nv + 1) // 2
    pairs = {t: [] for t in range(ntri)}
    for i in range(ne):
        for j in range(i + 1):   # j <= i in expanded order; ancestors come first in body order
            bi, bj = E[i][0], E[j][0]
            if not anc_or_self(bj, bi):
                continue
            a, b = E[i][3], E[j][3]
            w = E[i][4] * E[j][4] * (2.0 if (i != j and a == b) else 1.0)
            pairs[TRI(max(a, b), min(a, b))].append((i, j, w))
    # M's pair records in a lane-balanced schedule (LPT by pair count): lane l owns whole entries; its records are contiguous,
    # grouped by entry in table order; the lane sums an entry's records in that order (fixed). rec = (i, j, t).
    order = sorted((t for t in range(ntri) if pairs[t]), key=lambda t: (-len(pairs[t]), t))
    load, own = [0] * 32, [[] for _ in range(32)]
    for t in order:
        l = min(range(32), key=lambda k: (load[k], k))
        own[l].append(t); load[l] += len(pairs[t])
    pair_off, pair_i, pair_j, pair_w, pair_t = [0], [], [], [], []
    for l in range(32):
        for t in sorted(own[l]):
            for i, j, w in pairs[t]:
                pair_i.append(i); pair_j.append(j); pair_w.append(w); pair_t.append(t)
        pair_off.append(len(pair_i))
    npair = len(pair_i)
    mload = max(load)
    # the bias gather: per reduced dof its expanded dofs (own first, then the driven ones in expanded order)
    bg = {d: [] for d in range(nv)}
    for e, (_b, _k, _kk, d, c) in enumerate(E):
        bg[d].append(e)
    bias_off, bias_e = [0], []
    for d in range(nv):
        bias_e += bg[d]; bias_off.append(len(bias_e))
    # values
    V, off = [], {}

    def put(name, vals):
        off[name] = len(V); V.extend(float(x) for x in vals)

    body_vals = []
    for i, b in enumerate(B):
        if i == 0:
            body_vals += [0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
        else:
            body_vals += [*b["pos"], *b["quat"], *b["axis"], *b["ipos"], *b["iquat"], *b["inertia_principal"], b["mass"]]
    put("body", body_vals)
    put("ecoef", [e[4] for e in E])
    put("pairw", pair_w)
    put("arm", L["armature"])
    put("damp", L["passive"]["damping"])
    lim = L["limits"]
    H = L["opt"]["timestep"]
    kMinVal, kMinImp, kMaxImp = 1e-15, 0.0001, 0.9999

    def solkb(solref, solimp):   # impedance.h sol_param (refsafe) + stiffness_damping, the same double operations in the same order
        ref = [solref[0], solref[1]]
        assert not ((ref[0] > 0) ^ (ref[1] > 0))
        if ref[0] > 0:
            ref[0] = max(ref[0], 2 * H)
        imp = [min(kMaxImp, max(kMinImp, solimp[0])), min(kMaxImp, max(kMinImp, solimp[1])), max(0.0, solimp[2]),
               min(kMaxImp, max(kMinImp, solimp[3])), max(1.0, solimp[4])]
        K = 1 / max(kMinVal, imp[1] * imp[1] * ref[0] * ref[0] * ref[1] * ref[1]) if ref[0] > 0 else -ref[0] / max(kMinVal, imp[1] * imp[1])
        Bd = 2 / max(kMinVal, imp[1] * ref[0]) if ref[1] > 0 else -ref[1] / max(kMinVal, imp[1])
        return [K, Bd, *imp]

    # the substep option's limit and contact terms (a -DD16_X14_TIMESTEP build only; body14.cuh x14_substep_sol): each limit's and pair's
    # solref (2) and solimp (5) as the law gives them, so that refsafe takes the build's substep in place of H. The block closes the
    # header, so without the option the header's tokens and lines are as before it.
    for x in lim + L["pairs"]:
        assert len(x["solref"]) == 2 and len(x["solimp"]) == 5, f"{NS}: a limit's or pair's solref 2 numbers and solimp 5: {x['solref']}, {x['solimp']}"

    def sol_arr(name, xs):
        vals = [float(v) for x in xs for v in (*x["solref"], *x["solimp"])]
        return f"constexpr double {name}[{max(1, len(vals))}] = {{{', '.join(repr(v) for v in vals) or '0.0'}}};\n"

    sol_block = ("#if defined(D16_X14_TIMESTEP)   // the substep option's refsafe (core/soft/gpu/body14.cuh x14_substep_sol): each limit's and "
                 "pair's solref 2, solimp 5\n"
                 f"namespace d16 {{\nnamespace {NS} {{\n" + sol_arr("kLimSol", lim) + sol_arr("kPairSol", L["pairs"])
                 + f"}}  // namespace {NS}\n}}  // namespace d16\n#endif\n")
    # per limit: coef, range 2, margin, diagA, K, B, imp 5 (12)
    put("lim", [x for l in lim for x in (l["coef"], *l["range"], l["margin"], l["diagA"], *solkb(l["solref"], l["solimp"]))])
    sp = L["passive"]["coord_springs"]
    put("spring", [x for s in sp for x in (s["k"], s["rest"])])
    balls = [(i, int(b["qadr"]), int(b["dadr"])) for i, b in enumerate(B) if i > 0 and b["jtype"] == "ball"]
    assert len(balls) <= 31, f"{NS}: {len(balls)} ball joints (at most 31: one warp lane per ball plus the root)"
    ball_q = [q for _, q, _ in balls]
    ball_d = [d for _, _, d in balls]
    assert len(set(ball_q)) == len(ball_q) and len(set(ball_d)) == len(ball_d), f"{NS}: duplicate ball joint addresses"
    rom = L["passive"]["ball_rom"]
    assert len(rom) <= 31, f"{NS}: {len(rom)} ball_rom entries (at most 31: one warp lane per ball_rom)"
    ball_by_addr = {(q, d): i for i, q, d in balls}
    rom_body = []
    for r in rom:
        key = (int(r["qadr"]), int(r["dadr"]))
        assert key in ball_by_addr, f"{NS}: ball_rom at qadr={key[0]}, dadr={key[1]} does not match any ball joint"
        b_idx = ball_by_addr[key]
        if "body" in r:
            assert int(r["body"]) == b_idx, f"{NS}: ball_rom body {r['body']} does not match ball body {b_idx} at {key}"
        rom_body.append(b_idx)
    assert len(set(rom_body)) == len(rom_body), f"{NS}: duplicate ball_rom entries on one ball joint"
    legacy_balls = (len(balls) == 2 and len(rom) == 2
                    and [int(r["qadr"]) for r in rom] == ball_q
                    and [int(r["dadr"]) for r in rom] == ball_d)
    use_ball_tables = bool(ball_tables) or not legacy_balls or not free_root   # the legacy layout's lane 0 is the free root
    if not lim:   # the taped forward's limit loop writes no clamp word of a body with none (l2x14.cuh's D16_BODY_NLIM0 block does)
        assert not PHASE_B, "a phase B body (NV > 64) with no joint limit has zero-sized limit tables (adj14.cuh, rows14_adj.h): unsupported"
        markers += "#ifndef D16_BODY_NLIM0\n#define D16_BODY_NLIM0\n#endif\n"
    put("rom", [x for r in rom for x in ([q[0] for q in r["range"]] + [q[1] for q in r["range"]] + list(r["d_lim"]) + [r["exp_a"], r["exp_w"], r["beta"]])])
    put("gravity", L["opt"]["gravity"])
    put("biw", [x for p in L["body_invweight0"] for x in p])
    # L2: geoms (size 3, pos 3, quat 4), pairs (mu, solref 2, solimp 5, margin, gap), and per pair its contact support: the dofs whose
    # driven joints on b2's chain differ from those on b1's, each with its signed expanded-dof list (+ on b2's chain only, - on b1's)
    G = L["geoms"]; PR = L["pairs"]

    def qmat(q):   # the geom's local rotation, row-major (mju_quat2Mat); the ellipsoid collider reads all of it
        w, x, y, z = q
        return [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
                2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
                2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z]

    put("geom", [x for g in G for x in (*g["size"], *g["pos"], *qmat(g["quat"]))])                       # 15 each
    put("pair", [x for pr in PR for x in (pr["friction"][0], pr["margin"], pr["gap"], *solkb(pr["solref"], pr["solimp"]))])   # 10 each
    # the hinges' exponential springs (law passive.hinge_exp, mjcf.exp_springs): per hinge two terms (sigma, a, w, theta) and the dof's
    # invweight0 (9 each). The block is the last, and only a law that has them writes it, its tables and D16_BODY_HINGE_EXP, so a
    # body without them keeps its header byte for byte.
    HX = L["passive"].get("hinge_exp", [])
    hinge_dadr = {int(b["dadr"]): int(b["qadr"]) for i, b in enumerate(B) if i > 0 and b["jtype"] == "hinge" and b.get("master_dadr", -1) < 0}
    for x in HX:
        assert hinge_dadr.get(int(x["dof"])) == int(x["qadr"]), f"{NS}: hinge_exp at dof {x['dof']}, qadr {x['qadr']} is not an own hinge's"
        assert len(x["terms"]) == 2 and all(len(t) == 4 and all(isinstance(u, float) and math.isfinite(u) for u in t) and t[0] in (-1.0, 1.0)
                                            and t[1] > 0 and t[2] > 0 for t in x["terms"]), (
            f"{NS}: hinge_exp at dof {x['dof']}: two terms (sigma = +-1, a > 0, w > 0, theta), finite floats")
        assert isinstance(x["iw"], float) and math.isfinite(x["iw"]) and x["iw"] > 0, (
            f"{NS}: hinge_exp at dof {x['dof']}: the dof's invweight0 {x['iw']} is not a positive finite float")
    assert len({int(x["dof"]) for x in HX}) == len(HX), f"{NS}: two hinge_exp entries on one dof"
    if HX:
        put("hexp", [v for x in HX for v in (*[u for t in x["terms"] for u in t], x["iw"])])
    if CV:   # likewise the curves' rows, body after body
        put("curve", [x for rows in CV.values() for r in rows for x in r])
    curve_n = [len(CV.get(i, ())) for i in range(nb)]
    curve_off = [sum(curve_n[:i]) for i in range(nb)]

    def chain_e(b):   # the expanded dofs on body b's chain
        out = set()
        while b > 0:
            out |= {e for e in range(ne) if E[e][0] == b}
            b = B[b]["parent"]
        return out

    sup_off, sup_dof, sent_off, sent_e, sent_sign = [0], [], [0], [], []
    kd = 0
    for pr in PR:
        b1, b2 = G[pr["g1"]]["body"], G[pr["g2"]]["body"]
        c1, c2 = chain_e(b1), chain_e(b2)
        slots = []
        for d in range(nv):
            plus = sorted(e for e in c2 - c1 if E[e][3] == d)
            minus = sorted(e for e in c1 - c2 if E[e][3] == d)
            if plus or minus:
                slots.append((d, [(e, 1) for e in plus] + [(e, -1) for e in minus]))
        kd = max(kd, len(slots))
        for d, ents in slots:
            sup_dof.append(d)
            for e, sg in ents:
                sent_e.append(e); sent_sign.append(sg)
            sent_off.append(len(sent_e))
        sup_off.append(len(sup_dof))
    assert kd <= (20 if PHASE_B else 16), kd   # the contact layer's KD: 16, and 20 under D16_NV_GT64
    nvals = len(V)

    def carr(name, typ, vals):
        s = ", ".join(str(int(v)) for v in vals) if vals else "0"
        n = max(1, len(vals))
        # c: __constant__ for reads the warp's lanes make at one index (a broadcast); g: global, read with __ldg, for reads at a
        # lane-varying index (the constant cache serializes distinct addresses, one per pass)
        return (f"constexpr {typ} k{name}[{n}] = {{{s}}};\n"
                f"__constant__ {typ} c{name}[{n}] = {{{s}}};\n"
                f"__device__ const {typ} g{name}[{n}] = {{{s}}};\n")

    SPLIT = NS.replace("x14_soft_", "split_")
    split_text = None
    if PHASE_B:
        from diffneusim.engine import gen_split
        split_text, split_summary, split_word = gen_split.split_header(law_path)
        # kernel P writes each of M's entries through gSplitWord: every entry the pair table fills, and every diagonal (the armature)
        assert all(split_word[t] >= 0 for t in range(ntri) if pairs[t]) and all(split_word[TRI(d, d)] >= 0 for d in range(nv)), "an entry of M has no split word"
        # k_post adds each contact's J'DJ over its support slots through gSplitWord: every pair of one collision pair's support dofs
        for p_ in range(len(PR)):
            ds = sup_dof[sup_off[p_]:sup_off[p_ + 1]]
            assert all(split_word[TRI(max(a, b), min(a, b))] >= 0 for a in ds for b in ds), f"pair {p_}: an entry of its J'DJ has no split word"
    head = (f"#if !defined(D16_NV_GT64)\n#error \"{NS}: NV {nv} > 64 is a phase B body (the split factor), built only with -DD16_NV_GT64\"\n#endif\n"
            f"#include \"{SPLIT}.cuh\"\n") if PHASE_B else ""
    if use_ball_tables:
        head += "#ifndef D16_BODY_BALLS\n#define D16_BODY_BALLS\n#endif\n"
    if not free_root:
        head += "#ifndef D16_BODY_NOFREE_ROOT\n#define D16_BODY_NOFREE_ROOT\n#endif\n"
    head += markers
    if slide:
        head += "#ifndef D16_BODY_SLIDE\n#define D16_BODY_SLIDE\n#endif\n"
    if HX:
        head += "#ifndef D16_BODY_HINGE_EXP\n#define D16_BODY_HINGE_EXP\n#endif\n"
    if CV:
        head += "#ifndef D16_BODY_CURVE\n#define D16_BODY_CURVE\n#endif\n"
    curve_decls = carr("CurveOff", "int", curve_off) + carr("CurveN", "int", curve_n) if CV else ""
    hx_decls = (f"constexpr int NHX = {len(HX)};\n" + carr("HxDof", "int", [x["dof"] for x in HX])
                + carr("HxQadr", "int", [x["qadr"] for x in HX])) if HX else ""
    if L.get("motors"):
        head += "#ifndef D16_BODY_QFRC\n#define D16_BODY_QFRC\n#endif\n"
    ball_decls = (f"constexpr int NBALL = {len(balls)};\n"
                  + carr("BallQ", "int", ball_q) + carr("BallD", "int", ball_d) + carr("RomBody", "int", rom_body)) if use_ball_tables else ""
    out = [f"#pragma once\n// GENERATED from {law_path.name} (fused tag {L['source']['fused_tag']}); do not edit.\n",
           head, f"namespace d16 {{\nnamespace {NS} {{\n",
           f"constexpr int NB = {nb}, NQ = {nq}, NV = {nv}, NE = {ne}, NLEV = {nlev}, NTRI = {ntri}, NPAIR = {npair}, NLIM = {len(lim)}, "
           f"NSPRING = {len(sp)}, NROM = {len(rom)}, NVALS = {nvals};\n",
           f"constexpr int MAXW = {max(len(lv) for lv in levels)}, MAXENT = {max(len(bg[d]) for d in range(nv))};\n",
           (f"constexpr int FANIN = {max(fanr) if PHASE_B else 0}, NW = {(nv + 31) // 32}, NLW = {(len(lim) + 31) // 32};\n"
            f"constexpr int FANR[{KNR}] = {{{', '.join(str(x) for x in fanr)}}};\n") if PHASE_B else "",
           carr("LevOff", "int", lev_off), carr("LevBody", "int", lev_body),
           carr("Parent", "int", [-1] + [B[i]["parent"] for i in range(1, nb)]),
           carr("Jtype", "int", [JT[b["jtype"]] for b in B]),
           carr("Qadr", "int", [b["qadr"] for b in B]), carr("Dadr", "int", [b["dadr"] for b in B]),
           carr("Qsrc", "int", [(-1 if i == 0 else (b["master_qadr"] if b.get("master_dadr", -1) >= 0 else b["qadr"])) for i, b in enumerate(B)]),
           carr("Rsrc", "int", [(-1 if i == 0 else (b["master_dadr"] if b.get("master_dadr", -1) >= 0 else b["dadr"])) for i, b in enumerate(B)]),
           carr("J0", "int", j0),
           carr("EBody", "int", [e[0] for e in E]), carr("EKind", "int", [e[1] for e in E]), carr("EK", "int", [e[2] for e in E]),
           carr("EDof", "int", [e[3] for e in E]),
           carr("PairOff", "int", pair_off), f"constexpr int MLOAD = {mload};\n",
           f"__device__ const int4 gPairRec[{npair}] = {{{', '.join(f'{{{i}, {j}, {t}, {k}}}' for k, (i, j, t) in enumerate(zip(pair_i, pair_j, pair_t)))}}};\n",
           carr("BiasOff", "int", bias_off), carr("BiasE", "int", bias_e),
           carr("LimDof", "int", [l["dof"] for l in lim]), carr("LimQadr", "int", [l["qadr"] for l in lim]),
           carr("SpDof", "int", [s["dof"] for s in sp]), carr("SpQadr", "int", [s["qadr"] for s in sp]),
           carr("RomQadr", "int", [r["qadr"] for r in rom]), carr("RomDadr", "int", [r["dadr"] for r in rom]),
           ball_decls, hx_decls, curve_decls,
           f"constexpr int NG = {len(G)}, NPR = {len(PR)}, KDOF = {kd};\nconstexpr double IMPRATIO = {L['opt']['impratio']!r};\n"
           f"constexpr double TIMESTEP = {L['opt']['timestep']!r}, TOLERANCE = {L['opt']['tolerance']!r};\n"
           f"constexpr int ITERATIONS = {L['opt']['iterations']}, NSUB = {L['opt']['nsub']};\n",
           carr("GBody", "int", [g["body"] for g in G]), carr("GType", "int", [g["type"] for g in G]),
           carr("PG1", "int", [pr["g1"] for pr in PR]), carr("PG2", "int", [pr["g2"] for pr in PR]),
           carr("PCondim", "int", [pr["condim"] for pr in PR]),
           carr("SupOff", "int", sup_off), carr("SupDof", "int", sup_dof), carr("SentOff", "int", sent_off),
           carr("SentE", "int", sent_e), carr("SentSign", "int", sent_sign),
           "".join(f"constexpr int O_{k.upper()} = {v};\n" for k, v in off.items()),
           f"constexpr double kValues[{nvals}] = {{{', '.join(repr(x) for x in V)}}};\n",
           f"}}  // namespace {NS}\n}}  // namespace d16\n",
           sol_block]
    out_dir = pathlib.Path(out_dir)
    dst = out_dir / f"{NS}.cuh"
    dst.write_bytes("".join(out).encode())   # bytes: LF on every platform
    if split_text is not None:
        (out_dir / f"{SPLIT}.cuh").write_bytes(split_text.encode())
    summary = (f"{dst.name}: NB {nb}, NV {nv}, NE {ne}, levels {nlev} (max width {max(len(lv) for lv in levels)}), M pairs {npair} "
               f"over {ntri} entries (lane load max {mload}), values {nvals}; L2: {len(G)} geoms, {len(PR)} pairs, KDOF {kd}"
               + (f"; phase B: {SPLIT}.cuh ({split_summary}), FANIN {max(fanr)}, per round {fanr}" if PHASE_B else ""))
    return dst, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("law", help="the body's law JSON (models/derived/d16_soft_law_<fused tag>[_variant].json)")
    ap.add_argument("--out", default=str(GEN), help="the output directory (default: core/soft/gpu/generated)")
    ap.add_argument("--ball-tables", action="store_true", help="emit D16_BODY_BALLS tables even on a legacy 2-ball, 2-ROM law")
    ap.add_argument("--fan4", action="store_true", help="write the D16_BODY_FAN4 marker whatever the body's fan-in")
    a = ap.parse_args()
    _, summary = x14_header(a.law, a.out, ball_tables=a.ball_tables, fan4=a.fan4)
    print(summary)


if __name__ == "__main__":
    main()
