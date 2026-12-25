"""lumbar5's gradient against central differences at the coupled tests' placement poses (tests/test_objects_body.py: the standing pose
with its hinges perturbed and random body velocities; the body alone, no object), the shipped M356C-SRC, excitation 0.1 from a reset
at activation 0.5 (tanh(-1.5) + 1). After ADV control steps, one control step's gradient of a fixed random loss on (q1, v1) with
respect to each of lumbar5's three hinge angles (diff.step) against its central difference (step 1e-6), per world, relative to
max(1, |difference|), whether any of the step's contact Newton solves (in the base or the +- runs) stopped at its cap, and whether a
fibre ended at the fibre option's cap.

lumbar5 drives the coupled lumbar joints; the spine muscles crossing it include fibres whose Newton solve has not converged after the
engine's default 6 iterations at some of these poses, while the fibre's reverse assumes a converged root
(core/soft/muscle.h millard_fiber_vjp): there, the gradient misses (tests/test_fibre_reverse_gpu.py).

The fibre solve is either the fixed count (an integer: the model option fibre_newton_iters) or the model's fibre option ("tol:<fibre_tolerance>:<fibre_iterations>",
a copy of the model file with that option block).

    python tests/data/fibre_lumbar5.py <fibre_newton_iters | tol:T:N> <ADV,...>
        (prints one JSON line: {"adv": {world: [miss, contact solve capped, fibre capped]}})
"""
import json
import math
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

solve = sys.argv[1]
import numpy as np  # noqa: E402
import torch  # noqa: E402

import diffneusim as dn  # noqa: E402
import test_objects_body as TB  # noqa: E402
from diffneusim.model import body_path, read_model  # noqa: E402

advs = sorted(int(x) for x in sys.argv[2].split(","))
s, L, lay, mj, G = TB.build()
P = list(TB.placements(s, L, mj, G))
model = "M356C-SRC"
d0 = read_model(body_path(model))   # the fibre solve in a copy of the shipped model file (its option block)
if solve.startswith("tol:"):   # the model's fibre option
    _, tol, cap = solve.split(":")
    d0["option"] = {"fibre_tolerance": float(tol), "fibre_iterations": int(cap)}
else:                          # the fixed count
    d0["option"] = {"fibre_newton_iters": int(solve)}
model = pathlib.Path(tempfile.mkdtemp()) / "M356C-SRC_fibre.dnmodel"
model.write_bytes(json.dumps(d0).encode())
m = dn.Model.load(str(model))
from diffneusim.engine import engine14 as E14  # noqa: E402
dt = torch.float64
n = len(P)
nq, nv = m.nq, m.nv
q0 = torch.tensor(np.stack([p[0][:nq] for p in P]), dtype=dt, device="cuda")
v0 = torch.tensor(np.stack([p[1][:nv] for p in P]), dtype=dt, device="cuda")
a0 = torch.full((n, m.nmus), 0.5 * (math.tanh(-1.5) + 1.0), dtype=dt, device="cuda")
u = torch.full((n, m.nmus), 0.1, dtype=dt, device="cuda")
d = dn.Data(m, n=n, dtype=dt)
dn.reset(m, d, q0, act=a0)
d.v.copy_(v0)
E = d.engine
rng = np.random.default_rng(5)
cq = torch.tensor(rng.standard_normal((n, nq)), dtype=dt, device="cuda")
cv = torch.tensor(rng.standard_normal((n, nv)), dtype=dt, device="cuda")
lumbar5 = [bd["qadr"] for bd in L["bodies"][1:] if bd["jtype"] == "hinge" and bd.get("name", "").startswith("lumbar5")]
assert len(lumbar5) == 3, lumbar5


def fwd(q, v, w, lce, a):
    E.zero_flags()
    o = E.control_step(q.contiguous(), v.contiguous(), w.contiguous(), lce, a, u)
    return (o["qpos"].clone(), o["qvel"].clone(), o["warm"].clone(), o["lce"].clone(), o["a"].clone(),
            (o["stats"][:, :, 5] > 0).any(1), (o["flags"] & E14.FLAG_FIBRE_CAP) != 0)


state = [d.q.clone(), d.v.clone(), d.warm.clone(), d.lce.clone(), d.act.clone()]
out, done = {}, 0
for adv in advs:
    while done < adv:
        state = list(fwd(*state))[:5]
        done += 1
    q, v, w, lce, a = state
    d.q.copy_(q); d.v.copy_(v); d.warm.copy_(w); d.lce.copy_(lce); d.act.copy_(a)
    tape = dn.Tape(m, d, horizon=1)
    tape.reset()
    qg = d.q.clone().requires_grad_(True)
    x = dn.diff.step(m, tape, qg, d.v.clone(), d.lce.clone(), d.act.clone(), u, d.warm.clone())
    g = torch.autograd.grad((x[0] * cq).sum() + (x[1] * cv).sum(), (qg,))[0].clone()
    tape.reset()
    c = fwd(q, v, w, lce, a)
    capped, fibre = c[5].clone(), c[6].clone()
    miss = torch.zeros(n, dtype=dt, device="cuda")
    h = 1e-6
    for qa in lumbar5:
        e = torch.zeros(n, nq, dtype=dt, device="cuda")
        e[:, qa] = 1.0
        p, mm = fwd(q + h * e, v, w, lce, a), fwd(q - h * e, v, w, lce, a)
        capped |= p[5] | mm[5]
        fibre |= p[6] | mm[6]
        fd = (((p[0] - mm[0]) * cq).sum(1) + ((p[1] - mm[1]) * cv).sum(1)) / (2 * h)
        miss = torch.maximum(miss, (g[:, qa] - fd).abs() / fd.abs().clamp_min(1.0))
    out[adv] = {k: [float(miss[k]), bool(capped[k]), bool(fibre[k])] for k in range(n)}
print(json.dumps(out), flush=True)
