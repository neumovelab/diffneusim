"""The G1 soft law's model header for kernel P: core/soft/gpu/generated/g1_soft_<hash>.cuh, from the law JSON
(models/derived/unitree_g1_soft_law.json). The shipped header was written by this generator (tests/test_generated_headers.py regenerates
it and compares bytes).

Structure becomes compile-time constants (constexpr): the sizes, the tree (parent, depth, joint type, qpos / dof address), the level
schedule (bodies of each depth in increasing index), every body's children in increasing index (the fixed order of the leaf-to-root sums),
the dof -> body map, the actuator -> dof map (ctrl is in MuJoCo's actuator order, which is not the dof order on the G1), every dof row's
ancestor-or-self dof list (the nonzero columns of M's row, j <= i), and the tree-sparse factor's tables (rows holding their
ancestor-or-self dofs ascending, the diagonal last; leaves-first elimination, MuJoCo's mj_factorM order M = L' D L, has no fill-in; the
update items of each level, load-balanced over the 32 lanes; the dense-to-sparse slots). Values (body frames, inertias, axes, armature,
kp / kd / forcerange, gravity) become one float array, uploaded once by the extension to global memory and read there with __ldg; the
header carries it as a host array (and in f64) and the offsets as constexpr.

The header is named by the JSON's content hash (sha256, first 12 hex), so an extension built for one model can never read another model's
arrays. The generator asserts the structure kernel P assumes and stops on anything else.
  python -m diffneusim.engine.gen_g1 [LAW.json] [--out DIR]      (defaults: the shipped law, core/soft/gpu/generated)
"""
import argparse
import hashlib
import json
import pathlib

from diffneusim._paths import ROOT

LAW = ROOT / "models" / "derived" / "unitree_g1_soft_law.json"
GEN = ROOT / "core" / "soft" / "gpu" / "generated"
FREE, HINGE, NONE = 0, 3, -1


def arr(name, vals, ctype="int"):
    """the table twice: constexpr (host code, compile-time folding) and as a __device__ array in global memory (L1-cached, read with
    __ldg; prefix d): a constexpr array indexed by a lane at run time would be copied into each thread's local memory, or read from
    __constant__ with the lanes' divergent addresses serialized"""
    body = ', '.join(str(v) for v in vals)
    return (f"constexpr {ctype} {name}[{len(vals)}] = {{{body}}};\n"
            f"__device__ const {ctype} d{name[1:]}[{len(vals)}] = {{{body}}};")


def flt(x):
    r = repr(float(x))
    return (r if ("e" in r or "." in r) else r + ".0") + "f"


def g1_header(path=LAW, out_dir=GEN):
    """write the model header for the law at path into out_dir; returns its path"""
    raw = pathlib.Path(path).read_bytes()
    h = hashlib.sha256(raw).hexdigest()[:12]
    j = json.loads(raw)
    B, dofs, acts = j["bodies"], j["dofs"], j["actuators"]
    nb, nv, nq, nu = len(B), j["nv"], j["nq"], len(acts)
    # ---- the structure kernel P assumes ----
    assert nb == 32, f"lane b = body b needs exactly 32 bodies, not {nb}"
    assert B[0]["jnt_type"] == NONE and B[0]["mass"] == 0
    free = [b for b in range(nb) if B[b]["jnt_type"] == FREE]
    assert len(free) == 1, free
    root = free[0]
    assert B[root]["parent"] == 0 and B[root]["qadr"] == 0 and B[root]["dadr"] == 0
    for b in range(1, nb):
        assert B[b]["parent"] < b, "bodies in topological order"
        assert B[b]["jnt_type"] in (FREE, HINGE, NONE), (b, B[b]["jnt_type"])
        if B[b]["jnt_type"] == NONE:   # static bodies: massless leaves on the world (the terrain)
            assert B[b]["parent"] == 0 and B[b]["mass"] == 0 and not any(x["parent"] == b for x in B[1:]), b
    hinges = [b for b in range(nb) if B[b]["jnt_type"] == HINGE]
    assert nq == 7 + len(hinges) and nv == 6 + len(hinges) and 32 < nv <= 35, (nq, nv, len(hinges))
    for k, b in enumerate(hinges):
        assert B[b]["qadr"] == 7 + k and B[b]["dadr"] == 6 + k, (b, B[b]["qadr"], B[b]["dadr"])
    depth = [0] * nb
    for b in range(1, nb):
        depth[b] = depth[B[b]["parent"]] + 1
    maxd = max(depth)
    levels, loff = [], [0]
    for d in range(maxd + 1):
        levels += [b for b in range(nb) if depth[b] == d]
        loff.append(len(levels))
    children = [[c for c in range(1, nb) if B[c]["parent"] == b] for b in range(nb)]
    maxc = max(len(c) for c in children[1:])
    assert maxc <= 3, maxc
    child_tab = [c[k] if k < len(c) else -1 for c in children for k in range(3)]
    dof_body = []
    for i in range(nv):
        b = dofs[i]["body"]
        assert (B[b]["jnt_type"] == FREE and B[b]["dadr"] <= i < B[b]["dadr"] + 6) or (B[b]["jnt_type"] == HINGE and B[b]["dadr"] == i)
        dof_body.append(b)
    # dof i's ancestor-or-self dofs j <= i (M's nonzero columns of row i), increasing
    MAXA = 0
    anc = []
    for i in range(nv):
        lst, b = [], dof_body[i]
        while b > 0:
            if B[b]["jnt_type"] == HINGE:
                lst.append(B[b]["dadr"])
            elif B[b]["jnt_type"] == FREE:
                lst += list(range(B[b]["dadr"], B[b]["dadr"] + 6))
            b = B[b]["parent"]
        lst = sorted(x for x in lst if x <= i)
        anc.append(lst)
        MAXA = max(MAXA, len(lst))
    anc_tab = [a[k] if k < len(a) else -1 for a in anc for k in range(MAXA)]
    # ---- the tree-sparse M: rows hold their ancestor-or-self dofs ascending (anc), the diagonal last; leaves-first elimination
    # (MuJoCo's mj_factorM order: M = L' D L) has no fill-in ----
    row_off = [0]
    for i in range(nv):
        row_off.append(row_off[-1] + len(anc[i]))
    nnz = row_off[-1]
    assert nnz <= 511, nnz
    slot = lambda x, y: row_off[x] + anc[x].index(y)    # entry (x, y), y an ancestor-or-self of x  # noqa: E731
    dpar = [anc[i][-2] if len(anc[i]) > 1 else -1 for i in range(nv)]   # the dof parent: the nearest proper ancestor
    kids = [[k for k in range(nv) if dpar[k] == i] for i in range(nv)]
    height = [0] * nv
    for i in reversed(range(nv)):
        height[i] = 0 if not kids[i] else 1 + max(height[k] for k in kids[i])
    nh = max(height) + 1
    hlev = [[i for i in range(nv) if height[i] == lv] for lv in range(nh)]
    assert all(len(K) <= 4 for K in hlev), "the item encoding holds 2 bits of a level's dof index"
    # the update items of each level: target (x, y), y <= x, both proper ancestors of an eliminated k; contributors in
    # increasing k (the fixed order of the sum); items grouped by target, targets load-balanced over the 32 lanes
    items, item_off, item_rows = [], [], []
    for lv in range(nh):
        K = hlev[lv]
        tg = {}
        for kk, k in enumerate(K):
            pa = anc[k][:-1]
            for x in pa:
                for y in pa:
                    if y <= x:
                        tg.setdefault((x, y), []).append((kk, k))
        lanes = [[] for _ in range(32)]
        for (x, y), cs in sorted(tg.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            ln = min(range(32), key=lambda l: (len(lanes[l]), l))
            for c, (kk, k) in enumerate(cs):
                w = slot(k, x) | slot(k, y) << 9 | kk << 18 | (1 << 20 if c == len(cs) - 1 else 0) | 1 << 21 | slot(x, y) << 22
                lanes[ln].append(w)
        rows = max((len(l) for l in lanes), default=0)
        item_off.append(len(items)); item_rows.append(rows)
        for m in range(rows):
            for l in range(32):
                items.append(lanes[l][m] if m < len(lanes[l]) else 0)
    hl_flat = [d for K in hlev for d in K]
    hl_off = [0]
    for K in hlev:
        hl_off.append(hl_off[-1] + len(K))
    d2s = []
    for i in range(nv):
        for jj in range(i + 1):
            d2s.append(slot(i, jj) if jj in anc[i] else -1)
    # the dense-to-sparse slots packed per lane for kernel P's coalesced dense-M write: round m writes dense word lane + 32 m;
    # word p of a lane (layout [p][lane]) holds rounds 2p (low 16 bits) and 2p + 1 (high); 0xFFFF = off the tree pattern
    nround = -(-len(d2s) // 32)
    d2sp = []
    for pw in range(-(-nround // 2)):
        for ln in range(32):
            w = 0
            for half in range(2):
                m = 2 * pw + half
                k = ln + 32 * m
                sl = d2s[k] if (m < nround and k < len(d2s)) else -1
                w |= (0xFFFF if sl < 0 else sl) << (16 * half)
            d2sp.append(w)
    assert all(sl < 0xFFFF for sl in d2s)
    act_dof = [a["dof"] for a in acts]
    assert sorted(act_dof) == list(range(6, nv)), "one actuator per hinge dof"
    assert all(a["forcelimited"] for a in acts), "every actuator force-limited (kernel P clips unconditionally)"
    # ---- values (float), offsets constexpr ----
    vals, off = [], {}

    def put(name, xs):
        off[name] = len(vals)
        vals.extend(float(x) for x in xs)

    put("POS", [x for b in B for x in b["pos"]])
    put("QUAT", [x for b in B for x in b["quat"]])
    put("AXIS", [x for b in B for x in b["axis"]])
    put("IPOS", [x for b in B for x in b["ipos"]])
    put("IQUAT", [x for b in B for x in b["iquat"]])
    put("MASS", [b["mass"] for b in B])
    put("INERT", [x for b in B for x in b["inertia"]])
    put("ARM", [d["armature"] for d in dofs])
    put("KP", [a["kp"] for a in acts])
    put("KD", [a["kd"] for a in acts])
    put("FLO", [a["forcerange"][0] for a in acts])
    put("FHI", [a["forcerange"][1] for a in acts])
    put("GRAV", j["opt"]["gravity"])
    nvals = len(vals)
    name = f"g1_soft_{h}"
    lines = [
        "#pragma once",
        f"// GENERATED from {pathlib.Path(path).name} (sha256 {hashlib.sha256(raw).hexdigest()}). Do not edit.",
        "// D16 L1 kernel P's model header: structure as constexpr, values as one float array (uploaded to global memory).",
        f"#define D16_MODEL_NAME \"{name}\"",
        "namespace d16 {",
        f"namespace {name} {{",
        f"constexpr int NB = {nb}, NQ = {nq}, NV = {nv}, NU = {nu}, MAXD = {maxd}, ROOT = {root}, MAXA = {MAXA}, ROOT_DADR = {B[root]['dadr']};",
        "constexpr int NTRI = NV * (NV + 1) / 2;",
        arr("kParent", [B[b]["parent"] for b in range(nb)]),
        arr("kDepth", depth),
        arr("kJtype", [B[b]["jnt_type"] for b in range(nb)]),
        arr("kQadr", [B[b]["qadr"] for b in range(nb)]),
        arr("kDadr", [B[b]["dadr"] for b in range(nb)]),
        arr("kLevel", levels), arr("kLevelOff", loff),
        arr("kNChild", [len(c) for c in children]), arr("kChild", child_tab),
        arr("kDofBody", dof_body),
        arr("kNAnc", [len(a) for a in anc]), arr("kAnc", anc_tab),
        arr("kActDof", act_dof),
        arr("kAncMask", [sum(1 << j for j in a) for a in anc], "unsigned long long"),
        f"constexpr int NNZ = {nnz}, NH = {nh}, MAXDEP = {max(len(x) for x in anc) - 1};",
        arr("kRowOff", row_off), arr("kDofDepth", [len(x) - 1 for x in anc]),
        arr("kHLev", hl_flat), arr("kHOff", hl_off),
        arr("kItemOff", item_off), arr("kItemRows", item_rows),
        arr("kItems", items, "unsigned int"),
        arr("kD2S", d2s),
        f"constexpr int ND2SR = {nround}, ND2SW = {-(-nround // 2)};",
        arr("kD2SP", d2sp, "unsigned int"),
        *[f"constexpr int OFF_{k} = {v};" for k, v in off.items()],
        f"constexpr int NVALS = {nvals};",
        f"static const float kValues[NVALS] = {{{', '.join(flt(x) for x in vals)}}};",
        f"static const double kValuesD[NVALS] = {{{', '.join(repr(float(x)) for x in vals)}}};   // the same values in f64 (an f64 reference / gate)",
        "}  // namespace",
        "}  // namespace d16",
        "",
    ]
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{name}.cuh"
    p.write_bytes("\n".join(lines).encode())   # bytes: LF on every platform
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("law", nargs="?", default=str(LAW), help="the G1 soft law JSON (default: the shipped one)")
    ap.add_argument("--out", default=str(GEN), help="the output directory (default: core/soft/gpu/generated)")
    a = ap.parse_args()
    print(g1_header(a.law, a.out))


if __name__ == "__main__":
    main()
