"""The Millard fibre's reverse against its forward on the coupled spine: lumbar5's gradient (tests/data/fibre_lumbar5.py) against
central differences, at four states of the coupled tests' placement poses (tests/test_objects_body.py, the body alone, the shipped
M356C-SRC, excitation 0.1), each world's contact Newton solves stopping on a test.

An elastic-tendon fibre is solved each substep by a fixed count of projected Newton iterations (ENGINE14_KFIB, 6 by default), and
the reverse differentiates the result as the converged root (core/soft/muscle.h millard_fiber_vjp). At these states a few spine
fibres are not converged after 6 iterations, and lumbar5's gradient misses by 7e-5 to 4e-4. The model's fibre option ("option":
{"fibre_tolerance": 1e-12, "fibre_iterations": 11}: in float64, the fixed count and, a fibre still at or above the tolerance, on to
it, under a cap one past the most iterations a converging fibre of these placements took, 10) converges them, and the gradient
matches.

Not every fibre converges: one held at its lower length bound can cycle with period 3 (the Newton step from the bound points up, the
next iterates come back below it), so no count settles it. At these placements 16 fibre solves of four spine muscles (IL_L3_r,
IL_L3_l, IL_R12_l, QL_post_I.2-L3_r) reach no tolerance from 1e-10 to 1e-12 within 1,000 iterations; the option ends them at its cap
and flags the world. One is in the state (4, 22), where lumbar5's gradient still matches: the test reports the flag and asserts the
bound.

    python -m pytest tests/test_fibre_reverse_gpu.py -q -s      (needs a CUDA GPU and mujoco 3.16.0 for the placements)
"""
import json
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
pytest.importorskip("mujoco")

# (control steps before the checked one, world): where 6 iterations leave a spine fibre unconverged
STATES = [(2, 3), (2, 1), (3, 15), (4, 22)]
BOUND = 1e-5


def misses(solve):
    """each state's lumbar5 miss (relative), whether a contact Newton solve of it stopped at its cap, and whether a fibre ended at the
    option's cap, from a fresh process (the fibre solve is read once per process)"""
    advs = ",".join(str(a) for a in sorted({a for a, _ in STATES}))
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "data" / "fibre_lumbar5.py"), solve, advs], capture_output=True, text=True,
                       cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    return [(adv, w, *out[str(adv)][str(w)]) for adv, w in STATES]


def test_lumbar5_gradient_against_differences():
    solve = "tol:1e-12:11"   # the model's fibre option in float64: its tolerance and cap
    rows = misses(solve)
    print(f"\nfibre solve {solve}: lumbar5's gradient against central differences, (control step, world): "
          + ", ".join(f"({a}, {w}) {m:.1e}{' contact solve capped' if c else ''}{' fibre flagged' if f else ''}" for a, w, m, c, f in rows))
    assert not any(c for _, _, _, c, _ in rows), "a contact Newton solve of a test state stopped at its cap"
    assert max(m for _, _, m, _, _ in rows) < BOUND, rows
