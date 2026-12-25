"""An object contact that the adjoint does not reproduce at its slot deposits nothing (core/soft/x14adj/rows14_adj.h rows14_vjp): its
world is flagged (1) and dropped under on_adjoint_flag="drop_world", and nothing of it reaches another world or the shared memory past
the tree's accumulators. Before, the reverse returned before writing the contact's bodies and the deposits read and wrote s.acc at the
bodies the shared buffer held, out of bounds (compute-sanitizer: an invalid __shared__ read in rows14_vjp; on the device a fault, "an
illegal instruction", in a training window whose worlds met a contact that did not reproduce). This test holds the contract; it does
not recreate the fault: on its worlds the indices the buffer held happen to be in range, so it passes on the engine before the fix
too (and its script runs clean under memcheck there).

tests/data/objects_unreproduced.py, in a fresh process: M356C with a free sphere coupled to the right foot in some worlds and out of reach
in others, one taped control step as recorded and once more with the sphere's recorded position moved 10 m in every coupled substep of
every other coupled world, after the forward.
  - the planted worlds, and only they, are dropped for reason 1 (a contact not reproduced)
  - every other world's gradients are bit for bit the unplanted run's; every gradient is finite

    python -m pytest tests/test_objects_unreproduced_gpu.py -q -s      (needs a CUDA GPU)
"""
import json
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
N = 64


@pytest.fixture(scope="module")
def out():
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "data" / "objects_unreproduced.py"), str(N)], capture_output=True, text=True,
                       cwd=str(ROOT))
    assert r.returncode == 0, f"exit {r.returncode}:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_planted_worlds_dropped_for_the_contact(out):
    assert len(out["planted"]) >= 4, out
    assert not out["dropped_plain"], out["dropped_plain"]
    got = sorted({d["world"] for d in out["dropped_planted"]})
    assert got == sorted(out["planted"]) and all(d["reason"] & 1 for d in out["dropped_planted"]), out["dropped_planted"]
    print(f"\n{out['n']} worlds, {len(out['coupled'])} coupled; the {len(out['planted'])} planted dropped for reason 1")


def test_other_worlds_unchanged(out):
    assert out["finite"] and out["same_unplanted"], out
