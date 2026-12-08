"""The model's substep option on the GPU engine (tests/test_substep_option.py for the option block): Data for a copy of M356C's model with
"option": {"timestep": 0.0025, "nsub": 4} runs the extension built with those flags, whose readback is (0.0025, 4).
  - the rigid step at the option's substep against the CPU float64 law reference (engine/soft14.py, which reads the law at run time
    and takes the same substeps): float64 control steps from the keyframe with random velocities and excitations, the GPU's own
    per-substep muscle torques fed to the reference's substeps. The default build at its 2 ms against the same reference is the scale:
    the option's agreement must be of the same order (the build's precomputed solref terms hold at 2.5 ms)
  - the option's gradient against float64 central differences: two taped control steps, a random linear loss on the end state, its
    directional derivative along random directions in (hinge q, v, lce, a, u) against the central difference of the untaped forward
    (the hinges within 1e-3 of a joint limit left out of the direction: the keyframe puts several on theirs, where the step has a kink;
    a world whose contact Newton solve stopped at its cap is reported, not held to the bound)
  - the shipped model reads back the law's (0.002, 5)
Each in a fresh process (the options are per process).

    python -m pytest tests/test_substep_option_gpu.py -q -s      (a CUDA GPU; the builds exist or are made)
"""
import json
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim.model import body_path, read_model  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
BODY = "M356C-SRC"


def _copy(tmp_path):
    d = read_model(body_path(BODY))
    d["option"] = {"timestep": 0.0025, "nsub": 4}
    p = tmp_path / "m356c_sub4.dnmodel"
    p.write_bytes(json.dumps(d).encode())
    return p


def _py(code):
    r = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(ROOT)!r})\n" + code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-4000:]
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    assert line, r.stdout[-3000:]
    return json.loads(line[-1][7:])


# the rigid step against the CPU law reference: worst relative error of (q, v) after each control step, per world
REF = """
import json, numpy as np, torch
import diffneusim as dn
m = dn.Model.load(MODEL)
from diffneusim.engine import soft14   # after Model.load (the engine reads its options at import)
n = 6
d = dn.Data(m, n=n, dtype=torch.float64)
qk = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float64, device="cuda")
g = torch.Generator(device="cuda").manual_seed(7)
dn.reset(m, d, qk.expand(n, -1).contiguous())
d.v.copy_(0.2 * torch.randn(n, m.nv, generator=g, device="cuda", dtype=torch.float64))
s = soft14.Soft14()
assert (s.L["opt"]["timestep"], s.L["opt"]["nsub"]) == (m.timestep, m.nsub), s.L["opt"]
errs = []
for step in range(3):
    u = 0.3 * torch.rand(n, m.nmus, generator=g, device="cuda", dtype=torch.float64)
    q0, v0, w0 = d.q.cpu().numpy(), d.v.cpu().numpy(), d.warm.cpu().numpy()
    o = d.engine.control_step(d.q, d.v, d.warm, d.lce, d.act, u, record=True)
    tau = d.engine.rec["tau"].cpu().numpy()                 # [nsub, n, nv]: the muscle stage's torque of each substep
    q1, v1 = o["qpos"].cpu().numpy(), o["qvel"].cpu().numpy()
    e = []
    for w in range(n):
        a = (q0[w], v0[w], w0[w])
        for k in range(m.nsub):
            a = s.substep(*a, tau=tau[k, w])[:3]
        e.append(max(float(np.abs(a[0] - q1[w]).max() / max(1.0, np.abs(q1[w]).max())),
                     float(np.abs(a[1] - v1[w]).max() / max(1.0, np.abs(v1[w]).max()))))
    errs.append(e)
    for k_ in ("qpos", "qvel", "warm", "lce", "a"):
        getattr(d, {"qpos": "q", "qvel": "v", "warm": "warm", "lce": "lce", "a": "act"}[k_]).copy_(o[k_])
print("RESULT " + json.dumps(dict(h=m.timestep, nsub=m.nsub, errs=errs)))
"""


def test_rigid_step_against_the_cpu_reference(tmp_path):
    opt = _py(f"MODEL = {str(_copy(tmp_path))!r}\n" + REF)
    base = _py(f"MODEL = {BODY!r}\n" + REF)
    assert (opt["h"], opt["nsub"], base["h"], base["nsub"]) == (0.0025, 4, 0.002, 5)
    eo = max(max(e) for e in opt["errs"])
    eb = max(max(e) for e in base["errs"])
    print(f"\nthe GPU float64 step against the CPU law reference, worst relative (q, v): option (4 x 2.5 ms) {eo:.2e}, "
          f"default (5 x 2 ms) {eb:.2e}")
    assert eo < max(10 * eb, 1e-9), (opt["errs"], base["errs"])


FD = """
import json, numpy as np, torch
import diffneusim as dn
m = dn.Model.load(MODEL)
from diffneusim.engine import engine14 as E
n, H, dt = 6, 2, torch.float64
d = dn.Data(m, n=n, dtype=dt)
qk = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=dt, device="cuda")
g = torch.Generator(device="cuda").manual_seed(11)
dn.reset(m, d, qk.expand(n, -1).contiguous(), act=(0.05 + 0.3 * torch.rand(n, m.nmus, generator=g, device="cuda", dtype=dt)))
v0 = 0.2 * torch.randn(n, m.nv, generator=g, device="cuda", dtype=dt)
q0, l0, a0, w0 = d.q.clone(), d.lce.clone(), d.act.clone(), d.warm.clone()
U = 0.3 * torch.rand(H, n, m.nmus, generator=g, device="cuda", dtype=dt)
C = [torch.randn(n, k, generator=g, device="cuda", dtype=dt) for k in (m.nq, m.nv, m.nmus, m.nmus)]
import json as _j
L = _j.loads(m.law_path.read_text())
hinge_q = [b["qadr"] for b in L["bodies"][1:] if b["jtype"] == "hinge" and b["qadr"] >= 0]
mq = torch.zeros(n, m.nq, dtype=dt, device="cuda"); mq[:, hinge_q] = 1.0
for x in L["limits"]:   # a hinge on its limit (the keyframe puts several there) has a kink in the step: no central difference across it
    if x["qadr"] >= 0:
        near = (q0[:, x["qadr"]] - x["range"][0]).abs().minimum((q0[:, x["qadr"]] - x["range"][1]).abs()) < 1e-3
        mq[near, x["qadr"]] = 0.0
D = [torch.randn(n, m.nq, generator=g, device="cuda", dtype=dt) * mq, torch.randn(n, m.nv, generator=g, device="cuda", dtype=dt),
     1e-3 * torch.randn(n, m.nmus, generator=g, device="cuda", dtype=dt), 0.1 * torch.randn(n, m.nmus, generator=g, device="cuda", dtype=dt),
     0.1 * torch.randn(H, n, m.nmus, generator=g, device="cuda", dtype=dt)]
def loss_fwd(q, v, l, a, u):
    w = w0.clone()
    capped = torch.zeros(n, dtype=torch.bool, device="cuda")
    for t in range(H):
        d.engine.zero_flags()
        o = d.engine.control_step(q.contiguous(), v.contiguous(), w, l.contiguous(), a.contiguous(), u[t].contiguous())
        q, v, w, l, a = (o[k].clone() for k in ("qpos", "qvel", "warm", "lce", "a"))
        capped |= (o["stats"][:, :, 5] > 0).any(1)
    return sum((x * c).sum(1) for x, c in zip((q, v, l, a), C)), capped
tape = dn.Tape(m, d, horizon=H)
tape.reset()
ins = [q0.clone().requires_grad_(True), v0.clone().requires_grad_(True), l0.clone().requires_grad_(True), a0.clone().requires_grad_(True)]
us = [U[t].clone().requires_grad_(True) for t in range(H)]
q, v, l, a, w = ins[0], ins[1], ins[2], ins[3], w0.clone()
for t in range(H):
    q, v, l, a, w = dn.diff.step(m, tape, q, v, l, a, us[t], w)
J = sum((x * c).sum() for x, c in zip((q, v, l, a), C))
gr = torch.autograd.grad(J, ins + us)
tape.reset()
ad = sum((gx * dx).sum(1) for gx, dx in zip(gr[:4], D[:4])) + sum((gr[4 + t] * D[4][t]).sum(1) for t in range(H))
h = 1e-6
fp, cp = loss_fwd(q0 + h * D[0], v0 + h * D[1], l0 + h * D[2], a0 + h * D[3], U + h * D[4])
fm, cm = loss_fwd(q0 - h * D[0], v0 - h * D[1], l0 - h * D[2], a0 - h * D[3], U - h * D[4])
fd = (fp - fm) / (2 * h)
rel = ((ad - fd).abs() / fd.abs().clamp_min(1.0)).tolist()
print("RESULT " + json.dumps(dict(h=m.timestep, nsub=m.nsub, rel=rel, ad=ad.tolist(), fd=fd.tolist(), capped=(cp | cm).tolist())))
"""


def test_gradient_against_central_differences(tmp_path):
    r = _py(f"MODEL = {str(_copy(tmp_path))!r}\n" + FD)
    assert (r["h"], r["nsub"]) == (0.0025, 4)
    print(f"\nthe option's gradient (4 x 2.5 ms) against float64 central differences, relative per world: "
          + ", ".join(f"{x:.1e}{' (contact solve capped)' if c else ''}" for x, c in zip(r["rel"], r["capped"])))
    assert max(x for x, c in zip(r["rel"], r["capped"]) if not c) < 1e-5, r


def test_shipped_model_reads_back_the_law(tmp_path):
    r = _py("import json, torch\nimport diffneusim as dn\nm = dn.Model.load('M356C-SRC')\nd = dn.Data(m, n=2)\n"
            "print('RESULT ' + json.dumps([float(d.engine.ext.timestep()), d.engine.sizes['nsub'], float(d.engine.ext.law_timestep())]))")
    assert r == [0.002, 5, 0.002]
