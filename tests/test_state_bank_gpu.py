"""MuJoCo's mj_getState / mj_setState for the engine (dn.get_state, dn.set_state, dn.diff.set_state): tests/data/state_bank.py in a
fresh process on M290C-SRC, from states the engine reached under random controls; the objects' mask on a copy with a free sphere.

    python -m pytest tests/test_state_bank_gpu.py -q      (needs a CUDA GPU)
"""
import functools
import json
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
N, H = 256, 4


@functools.lru_cache(maxsize=None)
def run(mode):
    args = [str(N), str(H)] if mode == "body" else [str(N)]
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "data" / "state_bank.py"), mode, *args], capture_output=True, text=True,
                       cwd=str(ROOT))
    assert r.returncode == 0, f"exit {r.returncode}:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_sizes_and_layout():
    """state_size per element (MuJoCo's mj_stateSize), and get_state's row: the elements in the order of their bits"""
    r = run("body")
    s = r["sizes"]
    assert [s[k] for k in ("QPOS", "QVEL", "ACT", "WARMSTART", "FIBRE", "OBJECT_ACTIVE")] == s["want"]
    assert s["INTEGRATION"] == sum(s["want"])
    assert r["layout"]


def test_round_trip():
    r = run("body")["round_trip"]
    assert r["permuted"] and r["one_state"] and r["masked"] > 0, r


def test_untouched_outside_mask_and_spec():
    r = run("body")["untouched"]
    assert r["outside_mask"] and r["inside_mask"] and r["masked"] > 0, r
    assert r["outside_spec"] and r["spec_set"] and r["spec_outside_mask"], r


def test_restore_steps_on_bit_for_bit():
    """a world set to another world's State.INTEGRATION state steps on as that world did"""
    same, ndiff = run("body")["restore"]
    assert same and ndiff == 0


def test_plant_each_element_left_out_is_caught():
    """the restore check fails when any one element is left out of the spec: each element is state the next step reads"""
    for e, (same, ndiff) in run("body")["plants"].items():
        assert not same and ndiff > 0, (e, ndiff)


def test_reset_through_set_state_is_reset():
    """dn.reset(q, act, lce) and set_state of the same state (v = 0, warm start 0) give the same state and the same next steps"""
    r = run("body")["reset"]
    assert r["state"] and r["steps"] and r["masked"] > 0, r


def test_taped_set_cuts_the_set_worlds_only():
    """diff.set_state in a window: every other world's action gradients bit for bit those of the window without it; the set worlds'
    exactly zero before the set (they were not, without it) and after it those of a window started at the set state; the bank's
    gradient only in the rows the set worlds drew"""
    r = run("body")["grads"]
    assert r["set_worlds"] > 0 and r["ref_nonzero_before"], r
    assert r["kept"] and r["cut"] and r["after_set"] and r["bank_rows"], r


def test_graph_replays_are_the_eager_windows():
    """the window with diff.set_state from pre-drawn tables at every step, diverged and reset worlds present, as per-step CUDA graphs:
    every replay (two table sets, rewritten in place between replays) is its eager window bit for bit, divergence log included"""
    r = run("body")["graph"]
    assert all(n > 0 for n in r["eager_diverged"]) and all(n > 0 for n in r["eager_resets"]), r
    for rep in r["replays"]:
        assert rep["grads"] and rep["final"] and rep["diverged"], rep


def test_set_state_captured():
    assert all(run("body")["graph_set"])


def test_kernels_per_call():
    """one launch per element of State.INTEGRATION (five on a body without objects); get_state one"""
    k = run("body")["kernels"]
    assert k == dict(get_state=1, set_state=5, set_state_all=5, diff_set_state=5), k


def test_objects_mask():
    """with a free sphere: OBJECT_ACTIVE is a 0 / 1 column after the body's elements; the round trip and the restore hold, and the
    restore fails with the mask left out"""
    r = run("objects")
    s = r["sizes"]
    assert s["OBJECT_ACTIVE"] == 1 and s["INTEGRATION"] == s["want"] and s["nq"] == s["nq_body"] + 7, s
    assert r["active_column"] and 0 < r["inactive"] < N, r
    assert r["round_trip"] and r["restore"] == [True, 0], r
    assert r["ball_moves"] and r["plant_object_active"][0] is False and r["plant_object_active"][1] > 0, r
