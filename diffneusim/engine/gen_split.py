"""PHASE_B.md section 4's tables (2026-11-06; step B3a): the split factor's layout for a body, from its law, as a generated header. Refuses a body the split is not exact on (phase_b_tree.py's checks).
E = the dofs of the bodies below a wrist, in chains (one per wrist child: the thumb and the four fingers on each hand); the core = the rest, in ascending dof order.
Emitted, for core/soft/gpu/chol_split.cuh:
  NV, NC (core dofs), NCH (chains), CL (dofs per chain), NA (core ancestors per chain), and the storage: the core's packed triangle [0, NTRI_C), then per chain its CL x CL lower triangle
  and its NA x CL rows against its core ancestors;
  gSplitCore[NC]        the core's dofs (global)
  gSplitChain[NCH][CL]  each chain's dofs (global) in elimination order: the leaf first
  gSplitAnc[NCH][NA]    each chain's core ancestors (core-local, ascending)
  gSplitUpd / gSplitUpdOff   per core packed entry e, its Schur updates in a fixed order: c << 16 | ai << 8 | aj (chain, the two ancestors' positions in the chain's list)
  gSplitRu / gSplitRuOff     per core dof i, the chains that reach it: c << 8 | a
  gSplitWord[NTRI]      per dense packed entry (i, j) of the global dof order, i >= j, its word in the split storage, -1 where the split holds a structural zero; every entry of
                        M's pattern and of every pair's contact support maps to a word (asserted), so the assembly of M, H and L_Q can write through it
tools/d16_14x/gen14.py calls split_header() for a body with NV > 64; run alone:
  python tools/d16_bodies/gen_split.py LAW.json OUT.cuh"""
import json
import pathlib
import sys

import numpy as np

# (3a) was: sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from diffneusim.engine import phase_b_tree as T  # noqa: E402


def split_header(law):
    """the split header's text for the law at path `law`, a one-line summary, and gSplitWord (dense packed entry -> split word or -1); asserts the split is exact"""
    L = json.load(open(law))
    nv = L["nv"]
    B, own, ch = T.chains_of(L)
    G = L["geoms"]
    P = np.zeros((nv, nv), bool)
    for c in ch:
        c = sorted(c)
        P[np.ix_(c, c)] = True
    for pr in L["pairs"]:
        c = sorted(ch[G[pr["g1"]]["body"]] | ch[G[pr["g2"]]["body"]])
        P[np.ix_(c, c)] = True
    E = sorted(d for d in range(nv) if T.below_wrist(B, own[d]))
    assert E, "no dofs below a wrist: the split is for a body with hands"
    Es = set(E)
    core = [d for d in range(nv) if d not in Es]
    # the chains: per wrist child, its dofs from the leaf up (deepest body first; within a body, the higher dof first)
    groups = {}
    for d in E:
        i = own[d]
        while B[B[i]["parent"]]["name"] not in T.WRIST:
            i = B[i]["parent"]
        groups.setdefault(i, []).append(d)

    def depth(d):
        i, n = own[d], 0
        while i > 0:
            i, n = B[i]["parent"], n + 1
        return n
    chains = [sorted(v, key=lambda d: (-depth(d), -d)) for _, v in sorted(groups.items())]
    CL = len(chains[0])
    assert all(len(c) == CL for c in chains), [len(c) for c in chains]
    # exactness (PHASE_B.md section 1): no coupling across chains, none off a chain's core ancestors, a chain coupled to itself as a chain (no fill)
    cpos = {d: k for k, d in enumerate(core)}
    anc = []
    for c in chains:
        others = [d for d in E if d not in set(c)]
        assert not P[np.ix_(c, others)].any(), f"chain {c} is coupled to another chain"
        a = sorted({d for x in c for d in core if P[x, d]})
        anc.append(a)
        for x in c:   # every core dof it touches is an ancestor of every dof in the chain (so the chain's update block is closed)
            assert set(d for d in core if P[x, d]) <= set(a)
        for k, x in enumerate(c):   # leaf first: a later dof is an ancestor of an earlier one, so eliminating in order creates no fill
            for y in c[k + 1:]:
                assert P[x, y], f"chain {c} is not a path: {x} and {y} uncoupled"
    NA = len(anc[0])
    assert all(len(a) == NA for a in anc), [len(a) for a in anc]
    for b in B:   # the other terms of the review's check
        if b.get("master_dadr", -1) >= 0:
            assert b["master_dadr"] not in Es, "a coupling with its master in a finger chain"
    for lim in L["limits"]:
        if lim["dof"] in Es:
            assert not lim["coupled"], "a coupled limit on a finger dof"
    X = (pathlib.Path(law).parent / L["source"]["expanded_xml"]).read_text()
    assert "<equality" not in X and "<tendon" not in X, "an equality or tendon in the expanded model"
    NC, NCH = len(core), len(chains)
    tri = lambda i, j: i * (i + 1) // 2 + j  # noqa: E731
    NTRI_C = NC * (NC + 1) // 2
    upd = {}
    for c, a in enumerate(anc):
        al = [cpos[d] for d in a]
        for ai, i in enumerate(al):
            for aj, j in enumerate(al):
                if j <= i:
                    upd.setdefault(tri(i, j), []).append(c << 16 | ai << 8 | aj)
    U, Uoff = [], [0]
    for e in range(NTRI_C):
        U += upd.get(e, [])
        Uoff.append(len(U))
    ru = {}
    for c, a in enumerate(anc):
        for ai, d in enumerate(a):
            ru.setdefault(cpos[d], []).append(c << 8 | ai)
    R, Roff = [], [0]
    for i in range(NC):
        R += ru.get(i, [])
        Roff.append(len(R))
    CW = CL * (CL + 1) // 2 + NA * CL
    words = NTRI_C + NCH * CW
    # the map from a dense global entry to its split word (the same layout as chol_split.cuh's)
    cidx = {d: (c, k) for c, ch_ in enumerate(chains) for k, d in enumerate(ch_)}
    apos = [{d: a for a, d in enumerate(al)} for al in anc]
    ntri = nv * (nv + 1) // 2
    wmap = [-1] * ntri
    for i in range(nv):
        for j in range(i + 1):
            if i in cpos and j in cpos:
                w = tri(max(cpos[i], cpos[j]), min(cpos[i], cpos[j]))
            elif i in cidx and j in cidx:
                (ci, ki), (cj, kj) = cidx[i], cidx[j]
                w = NTRI_C + ci * CW + tri(max(ki, kj), min(ki, kj)) if ci == cj else -1
            else:
                e, c_ = (i, j) if i in cidx else (j, i)
                c, k = cidx[e]
                w = NTRI_C + c * CW + CL * (CL + 1) // 2 + apos[c][c_] * CL + k if c_ in apos[c] else -1
            wmap[tri(i, j)] = w
    assert sorted(w for w in wmap if w >= 0) == list(range(words)), "every split word is one dense entry"
    for i in range(nv):   # the widest H (M and every pair's support) lies in the split's storage
        for j in range(i + 1):
            assert not P[i, j] or wmap[tri(i, j)] >= 0, f"entry ({i}, {j}) of H has no split word"
    name = pathlib.Path(law).name
    arr = lambda xs: ", ".join(str(int(x)) for x in xs)  # noqa: E731
    h = f"""#pragma once
// Generated by tools/d16_bodies/gen_split.py from {name}. Do not edit. The split factor's layout (tools/d16_bodies/PHASE_B.md section 4): the dofs below the wrists in
// {NCH} chains of {CL}, eliminated leaf first, each coupled to {NA} core ancestors; the {NC}-dof core factored dense after their Schur updates. Exact on this law (gen_split.py's asserts).
#ifndef D16_SPLIT_DEVICE
#define D16_SPLIT_DEVICE __device__
#endif
namespace d16::split {{
constexpr int NV = {nv}, NC = {NC}, NCH = {NCH}, CL = {CL}, NA = {NA};
constexpr int NTRI_C = {NTRI_C}, CEE = {CL * (CL + 1) // 2}, CW = {CW}, WORDS = {words}, NUPD = {len(U)}, NRU = {len(R)}, NTRI = {ntri};
D16_SPLIT_DEVICE const int gSplitCore[NC] = {{{arr(core)}}};
D16_SPLIT_DEVICE const int gSplitChain[NCH * CL] = {{{arr(d for c in chains for d in c)}}};
D16_SPLIT_DEVICE const int gSplitAnc[NCH * NA] = {{{arr(cpos[d] for a in anc for d in a)}}};
D16_SPLIT_DEVICE const int gSplitUpdOff[NTRI_C + 1] = {{{arr(Uoff)}}};
D16_SPLIT_DEVICE const int gSplitUpd[NUPD] = {{{arr(U)}}};
D16_SPLIT_DEVICE const int gSplitRuOff[NC + 1] = {{{arr(Roff)}}};
D16_SPLIT_DEVICE const int gSplitRu[NRU] = {{{arr(R)}}};
D16_SPLIT_DEVICE const int gSplitWord[NTRI] = {{{arr(wmap)}}};
}}  // namespace d16::split
"""
    return h, (f"NV {nv}, core {NC}, {NCH} chains of {CL}, {NA} core ancestors each; {words} words (dense {ntri}); {len(U)} Schur updates over {len(upd)} core entries; "
               f"{len(R)} rhs updates"), wmap


def main():
    law, out = sys.argv[1], sys.argv[2]
    h, summary, _ = split_header(law)
    pathlib.Path(out).write_text(h)
    print(f"{out}: {summary}")


if __name__ == "__main__":
    main()
