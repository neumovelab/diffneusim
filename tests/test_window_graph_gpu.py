"""Regression test: the taped step under CUDA graph capture (tests/data/window_graph.py: each control step's forward and backward
captured in one pool, as a trainer's window graph captures them, and replayed window after window).

A captured graph replays its kernels on the addresses it recorded and runs no Python. Everything a captured step or its backward reads
or writes must therefore be held for as long as the graphs live, and state the window keeps across steps must be updated in place: a
tensor bound at capture is held by that binding alone, and once Python lets go of it (a later rebinding, the next reset) the graphs
keep reading and writing memory the allocator hands out again.
  - The backward appended each step's capped-solve masks, made at capture, to a list that the tape's reset read and cleared: the
    graphs went on writing the freed blocks, and the count read the capture's masks, never a replay's. The forward's masks of the
    fibres at the fibre option's cap had the same form.
  - Each forward rebound the window's last-diverged-slot tensor (div_last) to a new one: the first step's graph read a freed block,
    and with diverged worlds' gradients dropped (allow_diverged, diverged_grad="drop") the replayed gradient was not the eager one.

Three models, each in its own process: the shipped one, a copy at a Newton cap of 2 (capped solves to count) and a copy with the fibre
option at a tolerance no fibre reaches (capped fibres to count). Then the shipped one and the copy at the Newton cap with a free sphere
paired with the floor and the body (the objects build's taped step, its record's object block and the composed adjoint, with spheres
coupled to the foot, out of reach and inactive, and with capped coupled solves, which drop their worlds' gradients). With the
sphere, once more with the opt-in contact output on (Data(m, n, object_contact=True)): every replayed step's output is the eager one's.

    python -m pytest tests/test_window_graph_gpu.py -q      (needs a CUDA GPU; builds the two option builds on first use)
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
N, H = 64, 4
SHIPPED = ""
CAP = json.dumps({"iterations": 2})                                   # a Newton cap the solves stop at
FIBRE = json.dumps({"fibre_tolerance": 1e-30, "fibre_iterations": 8})   # a fibre tolerance no float32 residual reaches
MODELS = [SHIPPED, CAP, FIBRE, (SHIPPED, "objects"), (CAP, "objects"), (SHIPPED, "objects_contact")]


@functools.lru_cache(maxsize=None)
def run(option):
    """the child's result for the shipped model ("") or a copy with an option block, each in a fresh process (one engine build per
    process; a crash there fails the tests here instead of ending the session); (option, "objects"): the copy with a free sphere"""
    extra = [] if isinstance(option, str) else [option[1]]
    option = option if isinstance(option, str) else option[0]
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "data" / "window_graph.py"), str(N), str(H), option] + extra,
                       capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, f"exit {r.returncode}:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("option", MODELS)
def test_backward_capture_binds_no_tensor(option):
    assert run(option)["bwd_rebound"] == []


@pytest.mark.parametrize("option", MODELS)
def test_forward_capture_binds_no_tensor(option):
    assert run(option)["fwd_rebound"] == []


@pytest.mark.parametrize("option", MODELS)
def test_replays_are_the_eager_gradients(option):
    for r in run(option)["replays"]:
        assert r["bit_for_bit"], (r["tag"], r["max_abs_diff"])


def test_capped_solves_counted_from_the_replays():
    out = run(CAP)
    assert out["eager_capped"], f"no solve stopped at the cap ({CAP}): the check would be vacuous"
    for r in out["replays"]:
        assert r["capped"] == out["eager_capped"], (r["tag"], r["capped"], out["eager_capped"])


def test_objects_coupled_in_the_window():
    for option in (SHIPPED, CAP):
        out = run((option, "objects"))
        hit = set(w for step in out["eager_coupled"] for w in step)
        assert len(hit) >= 4 and len(hit) <= N - 8, f"{option or 'shipped'}: coupled worlds {sorted(hit)}: the check needs some of each"


def test_objects_capped_solves_counted_from_the_replays():
    out = run((CAP, "objects"))
    assert out["eager_capped"], "no solve stopped at the cap with the sphere: the check would be vacuous"
    for r in out["replays"]:
        assert r["capped"] == out["eager_capped"], (r["tag"], r["capped"], out["eager_capped"])


def test_contact_output_from_the_replays():
    out = run((SHIPPED, "objects_contact"))
    assert len(out["eager_contact_worlds"]) >= 4, f"worlds with an impulse {out['eager_contact_worlds']}: the check would be vacuous"
    for r in out["replays"]:
        assert r["contact_bit_for_bit"], r["tag"]


def test_capped_fibres_counted_from_the_replays():
    out = run(FIBRE)
    assert out["eager_fibre"], f"no fibre ended at the option's cap ({FIBRE}): the check would be vacuous"
    for r in out["replays"]:
        assert r["fibre"] == out["eager_fibre"], (r["tag"], r["fibre"], out["eager_fibre"])
