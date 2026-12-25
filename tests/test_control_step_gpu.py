"""A control step other than the law's on the GPU engine (tests/test_control_step.py for the CPU engine): M356C's model with "option":
{"timestep": 0.0005, "nsub": 8, "control_timestep": 0.004}, a control step of 4 ms as 8 substeps of 0.5 ms, float64.
  - the rigid step against the CPU float64 law reference (tests/test_substep_option_gpu.py's check, its bar: at most 10 times the
    default's error, or 1e-9)
  - the gradient over two control steps against central differences (tests/test_substep_option_gpu.py's check and bar, relative 1e-5
    per world whose contact solve did not stop at its cap). The difference step is that test's 1e-6 scaled by h / 2.5 ms, 2e-7: the
    fibre velocity divides a length change by h, so a fixed step is 5 times coarser at 0.5 ms than at 2.5 ms; the unscaled step's
    result is printed beside it
  - the forward against the CPU engine (the same kernels on the host, float64) after 1, 10 and 40 control steps from the same start
    and excitations: every state (q, v, warm, lce, a) finite on both, and within 10 times the default's difference at the same step,
    or 1e-9 relative (the rigid check's bar; contacts amplify rounding over the steps)
  - Engine14.equil_residual at the 0.5 ms substep is refused with a message (the reset's kernel takes dt >= the law's 2 ms)
Each in a fresh process (the options are per process).

    python -m pytest tests/test_control_step_gpu.py -q -s      (a CUDA GPU; the builds exist or are made)
"""
import json
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import test_substep_option_gpu as S  # noqa: E402
from diffneusim.model import body_path, read_model  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
BODY = S.BODY
OPTION = {"timestep": 0.0005, "nsub": 8, "control_timestep": 0.004}


def _copy(tmp_path):
    d = read_model(body_path(BODY))
    d["option"] = OPTION
    p = tmp_path / "m356c_ctrl4.dnmodel"
    p.write_bytes(json.dumps(d).encode())
    return p


def test_rigid_step_against_the_cpu_reference(tmp_path):
    opt = S._py(f"MODEL = {str(_copy(tmp_path))!r}\n" + S.REF)
    base = S._py(f"MODEL = {BODY!r}\n" + S.REF)
    assert (opt["h"], opt["nsub"], base["h"], base["nsub"]) == (0.0005, 8, 0.002, 5)
    eo = max(max(e) for e in opt["errs"])
    eb = max(max(e) for e in base["errs"])
    print(f"\nthe GPU float64 step against the CPU law reference, worst relative (q, v): 4 ms as 8 x 0.5 ms {eo:.2e}, the default "
          f"(5 x 2 ms) {eb:.2e}")
    assert eo < max(10 * eb, 1e-9), (opt["errs"], base["errs"])


def test_gradient_against_central_differences(tmp_path):
    assert S.FD.count("h = 1e-6\n") == 1
    out = {}
    for eps in (2e-7, 1e-6):
        r = S._py(f"MODEL = {str(_copy(tmp_path))!r}\n" + S.FD.replace("h = 1e-6\n", f"h = {eps!r}\n"))
        assert (r["h"], r["nsub"]) == (0.0005, 8)
        out[eps] = r
        print(f"\nthe gradient over two 4 ms control steps (8 x 0.5 ms) against float64 central differences at step {eps:g}, relative "
              f"per world: " + ", ".join(f"{x:.1e}{' (contact solve capped)' if c else ''}" for x, c in zip(r["rel"], r["capped"])))
    r = out[2e-7]
    assert sum(not c for c in r["capped"]) >= 3, r["capped"]
    assert max(x for x, c in zip(r["rel"], r["capped"]) if not c) < 1e-5, r


CPU = """
import json, numpy as np, torch
import diffneusim as dn
m = dn.Model.load(MODEL)
from diffneusim.engine import cpu_lib, x14cpu, d16_body as B
lib = cpu_lib.build(B.TAG, ["-DD16_X14_MILLARD"] if m.law == "millard" else [], no_varinit=True)
C = x14cpu.X14Cpu(lib, m.case_dir, 1)
assert (C.timestep(), C.nsub()) == (m.timestep, m.nsub), (C.timestep(), C.nsub(), m.timestep, m.nsub)
n = 4
d = dn.Data(m, n=n, dtype=torch.float64)
qk = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float64, device="cuda")
g = torch.Generator(device="cuda").manual_seed(5)
dn.reset(m, d, qk.expand(n, -1).contiguous())
d.v.copy_(0.2 * torch.randn(n, m.nv, generator=g, device="cuda", dtype=torch.float64))
cs = [x.cpu().numpy().copy() for x in (d.q, d.v, d.warm, d.lce, d.act)]
rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))
errs, fin = {}, {}
for k in range(40):
    u = 0.3 * torch.rand(n, m.nmus, generator=g, device="cuda", dtype=torch.float64)
    cs, _, _ = C.run(*cs, u.cpu().numpy(), steps=1, nsub=m.nsub)
    dn.step(m, d, u)
    if k + 1 in (1, 10, 40):
        errs[k + 1] = [rel(x.cpu().numpy(), y) for x, y in zip((d.q, d.v, d.warm, d.lce, d.act), cs)]
        fin[k + 1] = all(bool(np.isfinite(x.cpu().numpy()).all() and np.isfinite(y).all()) for x, y in zip((d.q, d.v, d.warm, d.lce, d.act), cs))
print("RESULT " + json.dumps(dict(h=m.timestep, nsub=m.nsub, control=m.control_timestep, errs=errs, fin=fin)))
"""


def test_forward_against_the_cpu_engine(tmp_path):
    opt = S._py(f"MODEL = {str(_copy(tmp_path))!r}\n" + CPU)
    base = S._py(f"MODEL = {BODY!r}\n" + CPU)
    assert (opt["h"], opt["nsub"], opt["control"], base["control"]) == (0.0005, 8, 0.004, 0.01), (opt, base)
    for k in ("1", "10", "40"):
        print(f"\nGPU against the CPU engine, float64, relative (q, v, warm, lce, a) after {k} control steps: 4 ms as 8 x 0.5 ms "
              + ", ".join(f"{x:.1e}" for x in opt["errs"][k]) + "; the default " + ", ".join(f"{x:.1e}" for x in base["errs"][k]))
    for k in ("1", "10", "40"):
        assert opt["fin"][k] and base["fin"][k], (k, opt["fin"], base["fin"])
        assert all(x < max(10 * y, 1e-9) for x, y in zip(opt["errs"][k], base["errs"][k])), (k, opt["errs"][k], base["errs"][k])


RESIDUAL = """
import torch
import diffneusim as dn
m = dn.Model.load(MODEL)
d = dn.Data(m, n=2, dtype=torch.float64)
d.engine.equil_residual(d.q, d.lce, d.act, torch.ones(2, dtype=torch.bool, device="cuda"))
"""


def test_equil_residual_refused(tmp_path):
    code = f"import sys; sys.path.insert(0, {str(ROOT)!r})\nMODEL = {str(_copy(tmp_path))!r}\n" + RESIDUAL
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode != 0 and "equil_residual: one round of the fibre solve at the step's substep 0.0005 s" in r.stderr, r.stderr[-3000:]
