"""The lane-per-world muscle stage's program (engine/lane_world.py) and its model option (lane_world), without a GPU:
  - for every shipped Millard body the stage takes: every pose slot and wrench entry the lists read is written by them (slot 0, the
    common ancestor, by the walks themselves: k_mus_lw.cuh lw_root), every muscle is on one list and every crossing in one muscle
  - the way up gives every slot its own entries, each once and with its sign, whether read there or through a share summed before, and
    every joint its partials and its moving sites' scalars; no warp of a block has much more to do than the others
  - mus_block turns the records' MUS blocks back to [world, muscle], full chunks of 32 worlds and a partial one
  - a Geyer law, polynomial paths, paths in pieces, joints on a curve, moving-site intervals, a minimum activation and a body of nv > 64 are
    refused, as is the option beside the fibre tolerance, the smooth activation or the muscle read, which the stage does not run;
    dn.settings records it
tests/test_lane_world_gpu.py compares the stage with the default one through the engine.

    python -m pytest tests/test_lane_world.py -q
"""
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim.engine import case_tables as KG  # noqa: E402
from diffneusim.engine import lane_world as LW  # noqa: E402
from diffneusim.model import read_case, resolve_body_spec, write_model  # noqa: E402

BODIES = ("M356C-SRC", "M290C-SRC", "M356R-SRC", "M290R-SRC")


def case(body):
    return read_case(resolve_body_spec(body)[0]["case"])


@pytest.mark.parametrize("body", BODIES)
def test_the_lists_write_what_they_read(body):
    C = case(body)
    P, d = LW.build(C, 0.002)
    si, ci, mi = P["si"].reshape(-1, 2, 4), P["ci"].reshape(-1, 4), P["mi"].reshape(-1, 8)
    written = set(si[:, 0, 0].tolist())
    assert len(written) == len(si) and written == set(range(1, d["ns"])), "a slot is walked twice, or not at all"
    assert set(si[si[:, 0, 2] == 0, 0, 1].tolist()) <= written, "a parent slot no walk writes"
    assert set(ci[:, :2].ravel().tolist()) <= written | {0}
    assert set(ci[:, 2].tolist()) == set(range(d["nent"])), "a wrench entry no muscle writes"
    assert sorted(mi[:, 0].tolist()) == list(range(d["nm"])) and P["lists"][0] == 0 and P["lists"][-1] == d["nm"]
    assert (mi[1:, 1] == mi[:-1, 1] + mi[:-1, 2]).all() and mi[-1, 1] + mi[-1, 2] == d["ncross"]


def refs(g):   # a list of groups: (entry, sign), without the empty places
    e = np.asarray(g).ravel()
    return [(abs(int(x)) - 1, 1 if x > 0 else -1) for x in e if x]


@pytest.mark.parametrize("nlist, nwalk", ((32, 9), (64, 9), (32, 16)))
@pytest.mark.parametrize("body", BODIES)
def test_every_slot_gets_its_entries(body, nlist, nwalk):
    P, d = LW.build(case(body), 0.002, nlist, nwalk)
    ci, si, gs, go, wo, ne = P["ci"].reshape(-1, 4), P["si"].reshape(-1, 2, 4), P["gs"], P["go"], P["wo"], d["nent"]
    ends = {int(e): (int(a), int(b)) for a, b, e, _ in ci}   # an entry's slots: + on b, - on a (0: the ancestor, which nobody sums)
    want = {s: sorted([(e, 1) for e, (a, b) in ends.items() if b == s] + [(e, -1) for e, (a, b) in ends.items() if a == s]) for s in range(1, d["ns"])}
    hs, share = P["hs"], {}
    assert P["ho"][0] == 0 and P["ho"][-1] == d["nshare"]
    for g0, g1, e, _ in hs[:d["nshare"]]:
        assert e not in share and ne <= e < ne + d["nshare"]
        share[int(e)] = refs(gs[g0:g1])
        assert all(k < ne for k, _ in share[int(e)]), "a share reads a share"
    for w in range(nwalk):
        for j in range(wo[w], wo[w + 1]):   # step j of the way up: the walk's slots from last to first
            got = [x for k, sg in refs(gs[go[j]:go[j + 1]]) for x in (share[k] if k >= ne else [(k, sg)])]
            assert sorted(got) == want.pop(int(si[wo[w] + wo[w + 1] - 1 - j, 0, 0]))
    assert not want
    # the block's longest warp: the groups before the way up, and on it (a step costs one at least)
    before = [sum(int(b - a) for a, b, _, _ in hs[P["ho"][w]:P["ho"][w + 1]]) + int(P["xo"][w + 1] - P["xo"][w]) for w in range(nwalk)]
    up = [int(np.maximum(np.diff(go[wo[w]:wo[w + 1] + 1]), 1).sum()) for w in range(nwalk)]
    assert max(before) <= 12 and max(up) <= 30, (before, up)
    # the joints' sums: every partial once, and the moving sites' scalars by the coordinate they belong to
    xg, do, dl = P["xg"], P["do"], P["dl"]
    assert sorted(dl.tolist()) == list(range(d["npart"] + d["nxg"]))
    of = {int(k): int(v) for _, k, v, _ in P["msi"].reshape(-1, 4)[:d["nmsite"]]}
    for v in range(d["nv"]):
        g = [int(k) - d["npart"] for k in dl[do[v]:do[v + 1]] if k >= d["npart"]]
        assert sorted(k for j in g for k, _ in refs(xg[j])) == sorted(k for k, dof in of.items() if dof == v)


@pytest.mark.parametrize("n, nm", ((64, 356), (70, 356), (31, 290), (96, 290), (33, 64), (40, 5)))
def test_mus_block_inverts_the_records_layout(n, nm):
    x = np.arange(n * nm).reshape(n, nm)
    L, full = nm // 32, n // 32 * 32
    y = x.copy()
    for w in range(full):   # k_mus_lw.cuh LwArr: a full chunk's block of world c 32 + j holds muscles j L .. j L + L - 1, 32 lanes each
        for m in range(32 * L):
            c, lane = divmod(w, 32)
            y[c * 32 + m // L, (m % L) * 32 + lane] = x[w, m]
    assert (LW.mus_block(y) == x).all()
    assert (LW.mus_block(np.stack([y, y])) == x).all()


def test_refused_cases():
    C = case("M356C-SRC")
    LW.check(C)
    with pytest.raises(AssertionError, match="Millard"):
        LW.check(case("G356-SRC"))
    with pytest.raises(AssertionError, match="polynomial"):
        LW.check(dict(C, pp_off=np.zeros(1)))
    with pytest.raises(AssertionError, match="minimum_activation"):
        LW.check(dict(C, act_min=np.zeros(1), act_vrest=np.ones(1)))
    with pytest.raises(AssertionError, match="in pieces"):
        LW.check(dict(C, **{k: np.zeros(1) for k in KG.PIECES}))
    bent = C["body_cpl_coef"].reshape(-1, 5).copy()
    bent[np.flatnonzero(C["body_cpl_qadr"] >= 0)[0], 2] = 0.1
    with pytest.raises(AssertionError, match="on a curve"):
        LW.check(dict(C, body_cpl_coef=bent))


@pytest.mark.parametrize("body, option, refused", (
    ("M356C-SRC", {}, None),
    ("M356C-SRC", {"lane_world": 1}, "lane_world is true or false"),
    ("M356C-SRC", {"fibre_tolerance": 1e-5, "fibre_iterations": 24}, "not together with fibre_tolerance"),
    ("M356C-SRC", {"activation_smoothing": 0.1}, "not together with activation_smoothing"),
    ("M356C-SRC", {"muscle_read": True}, "not together with muscle_read"),
    ("G356-SRC", {}, "option lane_world is a Millard case's"),
    ("M416C-SRC", {}, "option lane_world is a body's of nv <= 64")))
def test_the_model_option(tmp_path, body, option, refused):
    path = write_model(tmp_path / "m.dnmodel", body, {"lane_world": True, **option})
    code = ("import sys; sys.path.insert(0, sys.argv[1])\nimport diffneusim as dn\nm = dn.Model.load(sys.argv[2])\n"
            "from diffneusim.engine import engine14\nprint('LANE_WORLD', engine14.LANE_WORLD, m.lane_world, dn.settings(m)['option']['lane_world'])")
    r = subprocess.run([sys.executable, "-c", code, str(ROOT), str(path)], capture_output=True, text=True)
    assert (r.returncode != 0) == (refused is not None), r.stderr[-1500:]
    assert (refused in r.stderr) if refused else ("LANE_WORLD True True True" in r.stdout), r.stderr[-1500:]
