"""Phase B's measured basis (2026-11-06; PHASE_B.md): the sparsity of M and of the Newton matrix H on a body's dof tree, and what eliminating the finger dofs onto a dense core costs.
From the law JSON only (no engine). M[i][j] != 0 exactly when dofs i and j both move one body (one is an ancestor of the other, coupled masters included), so a floor contact, whose Jacobian support is one body's chain, adds
nothing outside M's pattern; a self pair couples its two bodies' chains. The split: E = the dofs of the bodies below a wrist (a hand's bones and fingers), the core = the rest. The elimination is exact when no E dof is coupled
to an E dof of another chain and every E dof's off-chain coupling lands on its own core ancestors; then the core's Schur complement is dense of order |core| and E's factor has no fill.
What else enters a matrix the engine factors (core/soft/gpu/kp14.cuh, l3.cuh): kernel P's M is the tree's CRBA plus armature on the diagonal; k_post's H adds each active limit row's D
on its own dof's diagonal and each contact's J'DJ over its support; implicitfast's L_Q adds h kd on the diagonal. Muscles act as explicit torques (k_mus) and enter no factored matrix.
So the checks below also cover the review's three (11-06): equality couplings (expanded as master-driven joints: none may sit below a wrist or have a master in a finger chain), MuJoCo
tendons or equalities left in the expanded model (none may exist), and limit rows on finger dofs (each one dof, not coupled).
  python tools/d16_bodies/phase_b_tree.py LAW.json [LAW.json ...]"""
import json
import sys

import numpy as np

NDOF = {"free": 6, "ball": 3, "hinge": 1, "slide": 1}
WRIST = ("lunate_r", "lunate_l")


def chains_of(L):
    B = L["bodies"]
    own = {}
    for i, b in enumerate(B):
        if b.get("dadr", -1) >= 0:
            for k in range(NDOF[b["jtype"]]):
                own.setdefault(b["dadr"] + k, i)
    assert len(own) == L["nv"], (len(own), L["nv"])

    def chain(i):
        out = set()
        while i > 0:
            b = B[i]
            if b.get("dadr", -1) >= 0:
                out |= set(range(b["dadr"], b["dadr"] + NDOF[b["jtype"]]))
            if b.get("master_dadr", -1) >= 0:
                out.add(b["master_dadr"])
            i = b["parent"]
        return out

    return B, own, [chain(i) for i in range(len(B))]


def below_wrist(B, i):
    """a hand bone or finger: a body below a wrist that is not itself a wrist body (the wrist's two hinges are two bodies named lunate)"""
    if B[i]["name"] in WRIST:
        return False
    i = B[i]["parent"]
    while i > 0:
        if B[i]["name"] in WRIST:
            return True
        i = B[i]["parent"]
    return False


def symbolic(P, order):
    A = P[np.ix_(order, order)].copy()
    madds = 0
    for k in range(len(order)):
        rows = np.nonzero(A[k + 1:, k])[0] + k + 1
        madds += len(rows) * (len(rows) + 1) // 2 + len(rows)
        A[np.ix_(rows, rows)] = True
    return int(np.tril(A).sum()), int(madds)


def main():
    for path in sys.argv[1:]:
        L = json.load(open(path))
        nv = L["nv"]
        B, own, ch = chains_of(L)
        G = L["geoms"]
        P = np.zeros((nv, nv), bool)
        for c in ch:
            c = sorted(c)
            P[np.ix_(c, c)] = True
        H = P.copy()   # every pair active at once: the widest pattern the Newton matrix can take
        for pr in L["pairs"]:
            c = sorted(ch[G[pr["g1"]]["body"]] | ch[G[pr["g2"]]["body"]])
            H[np.ix_(c, c)] = True
        E = sorted(d for d in range(nv) if below_wrist(B, own[d]))
        core = [d for d in range(nv) if d not in set(E)]
        dense = nv * (nv + 1) // 2
        print(f"== {path.split('/')[-1]}: nv {nv}, bodies {len(B)}, limits {len(L['limits'])}, pairs {len(L['pairs'])}")
        print(f"   M: {int(np.tril(P).sum())} of {dense} entries ({100 * np.tril(P).sum() / dense:.0f}%); H with every pair: {int(np.tril(H).sum())}")
        for nm, X in (("M", P), ("H", H)):
            d = symbolic(X, list(range(nv)))
            r = symbolic(X, list(range(nv))[::-1])
            print(f"   {nm} factor, multiply-adds: dense order {d[1]} (nnz {d[0]}); leaves first {r[1]} (nnz {r[0]}, fill {r[0] - int(np.tril(X).sum())})")
        if not E:
            continue
        # the split: E's rows and its coupling to the core
        EE = H[np.ix_(E, E)]
        groups = {}
        for d in E:   # E's chains: the bodies below each wrist's children (one per finger or thumb)
            i = own[d]
            while B[B[i]["parent"]]["name"] not in WRIST:
                i = B[i]["parent"]
            groups.setdefault(B[i]["name"], []).append(d)
        cross = sum(int(H[np.ix_(a, b)].any()) for ga, a in groups.items() for gb, b in groups.items() if ga < gb)
        anc = {g: sorted(set().union(*(set(core) & ch[own[d]] for d in ds))) for g, ds in groups.items()}
        offchain = sum(int(H[d, c]) for g, ds in groups.items() for d in ds for c in core if c not in set(anc[g]))
        ec = int(H[np.ix_(E, core)].sum())
        # elimination of E onto the core, leaves first within each chain: E's own fill, and the Schur update of each chain's core ancestors
        order = E[::-1] + core
        n_e = len(E)
        A = H[np.ix_(order, order)].copy()
        madds_e = 0
        for k in range(n_e):
            rows = np.nonzero(A[k + 1:, k])[0] + k + 1
            madds_e += len(rows) * (len(rows) + 1) // 2 + len(rows)
            A[np.ix_(rows, rows)] = True
        fill_e = int(np.tril(A[:n_e, :n_e]).sum()) - int(np.tril(EE).sum())
        S = A[n_e:, n_e:]
        nc = len(core)
        core_dense = nc ** 3 // 6 + nc * nc // 2
        store = int(np.tril(A[:n_e, :n_e]).sum()) + int(A[n_e:, :n_e].sum()) + nc * (nc + 1) // 2
        print(f"   split: E {n_e} dofs in {len(groups)} chains ({', '.join(f'{g} {len(v)}' for g, v in sorted(groups.items()))}), core {nc}")
        print(f"   exact: E-E coupling across chains {cross} (0 needed); E coupled off its chain's core ancestors {offchain} (0 needed); E's fill {fill_e}; core ancestors per chain {sorted({len(v) for v in anc.values()})}")
        print(f"   cost: E elimination {madds_e} multiply-adds, then the core's dense factor {core_dense} (order {nc}); total {madds_e + core_dense}; Schur complement dense: {bool(np.tril(S).all())}")
        cb = [(i, b["master_dadr"]) for i, b in enumerate(B) if b.get("master_dadr", -1) >= 0]
        cb_below = sum(1 for i, m in cb if below_wrist(B, i))
        cb_master = sum(1 for i, m in cb if m in set(E))
        fl = [l for l in L["limits"] if l["dof"] in set(E)]
        fl_bad = sum(1 for l in fl if l["coupled"] or not isinstance(l["dof"], int))
        import pathlib
        import re
        xml = pathlib.Path(path).parent / L["source"]["expanded_xml"]
        X = xml.read_text()
        n_eq = len(re.findall(r"<equality\b", X))
        n_ten = len(re.findall(r"<tendon\b", X))
        print(f"   other terms: couplings {len(cb)}, below a wrist {cb_below}, master in a finger chain {cb_master} (0 needed); limits on finger dofs {len(fl)}, coupled or multi-dof {fl_bad} (0 needed); "
              f"the expanded model's equality sections {n_eq}, tendon sections {n_ten} (0 needed)")
        ok = cross == 0 and offchain == 0 and fill_e == 0 and cb_below == 0 and cb_master == 0 and fl_bad == 0 and n_eq == 0 and n_ten == 0
        print(f"   SPLIT {'EXACT' if ok else 'NOT EXACT'}")
        print(f"   storage: {store} words (E's rows {int(np.tril(A[:n_e, :n_e]).sum())}, E-core {int(A[n_e:, :n_e].sum())}, core {nc * (nc + 1) // 2}) against {dense} dense")


if __name__ == "__main__":
    main()
