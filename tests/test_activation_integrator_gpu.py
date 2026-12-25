"""The activation integrator option on the GPU (tests/test_activation_integrator.py holds the step against the reference, its VJP, the
option block and the CPU engine):
  - the device code: muscle.h's activation step under -DD16_X14_ACT_INTEGRATOR=1 compiled by nvcc (tests/data/act_option_gpu.cu),
    float and double, the default law and the smooth law at b = 10, against the host shim at the same precision on
    tests/test_activation_option_gpu.py's states: float64 (-fmad=false, as the engine's float64 build) to a few roundings; float32 as
    accurate as the host's float32 against the float64 step (within twice its error)
  - the engine extension: Data for a copy of M356C's model with "option": {"activation_integrator": "implicit_exp_midpoint"} runs the
    extension built with that flag, which reads it back; one step from the keyframe at excitation 0.3 moves every muscle's activation
    as the shim's option step does over the step's substeps (float32), not as Euler does
  - the composed gradient over two control steps (dn.diff.step: the taped substeps' activations replayed from the step's start, the
    step's VJP at each) against float64 central differences (tests/test_substep_option_gpu.py's check and bar, relative 1e-5 per world
    whose contact solve did not stop at its cap), in q, v, lce, a and the excitations
  - the forward against the CPU engine (the same kernels on the host, float64) after 1, 10 and 40 control steps: every state finite on
    both and within 10 times the default build's difference at the same step, or 1e-9 relative (tests/test_control_step_gpu.py's bar)
Each engine run in a fresh process (the options are per process).

    python -m pytest tests/test_activation_integrator_gpu.py -q -s      (a CUDA GPU; the builds exist or are made)
"""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import test_activation_option as TA  # noqa: E402
import test_activation_option_gpu as TG  # noqa: E402
import test_control_step_gpu as CS  # noqa: E402
import test_substep_option_gpu as S  # noqa: E402
from diffneusim.model import body_path, read_model  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
BODY = "M356C-SRC"
AIM = "implicit_exp_midpoint"


def _copy(tmp_path):
    d = read_model(body_path(BODY))
    d["option"] = {"activation_integrator": AIM}
    p = tmp_path / "m356c_aim.dnmodel"
    p.write_bytes(json.dumps(d).encode())
    return p


@pytest.mark.parametrize("b", (None, "10.0"))
def test_device_code_matches_host(tmp_path, b):
    exes = {f32: TA.gpu_build(b, TG.arch(), fmad=f32, integ=True) for f32 in (False, True)}
    assert None not in exes.values(), "nvcc not found"
    x = TG.rows()
    src = tmp_path / "rows.bin"
    src.write_bytes(np.int32(len(x)).tobytes() + np.ascontiguousarray(x, np.float64).tobytes())
    lib = TA.shim(b, integ=True)
    for f32, tol in ((False, 16 * np.finfo(np.float64).eps), (True, 16 * np.finfo(np.float32).eps)):
        out = tmp_path / f"out_{int(f32)}.bin"
        r = subprocess.run([str(exes[f32]), str(src), str(out), "1" if f32 else "0"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        dev = np.fromfile(out, np.float64).reshape(-1, 4)[:, 1:]   # the step and its VJP (column 0 is the law's da/dt, unchanged)
        host = TA.run(lib, x, f32=f32)[:, 1:]
        err = float((np.abs(dev - host) / np.maximum(1.0, np.abs(host))).max())
        print(f"law {b or 'default'}, {'float32' if f32 else 'float64'}: device against host, max relative difference {err:.3g}")
        assert np.isfinite(dev).all()
        if not f32:
            assert err <= tol, err
            continue
        ref = TA.run(lib, x, f32=False)[:, 1:]
        e_dev = float((np.abs(dev - ref) / np.maximum(1.0, np.abs(ref))).max())
        e_host = float((np.abs(host - ref) / np.maximum(1.0, np.abs(ref))).max())
        print(f"law {b or 'default'}, float32 against float64: device {e_dev:.3g}, host {e_host:.3g}")
        assert e_dev <= max(2 * e_host, tol), (e_dev, e_host)


RUN = """
import json
import numpy as np, torch
import diffneusim as dn
m = dn.Model.load(MODEL)
d = dn.Data(m, n=4)
q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device="cuda")
dn.reset(m, d, q0.expand(4, -1).contiguous())
a0 = d.act[0].cpu().double().tolist()
dn.step(m, d, torch.full((4, m.nmus), 0.3, device="cuda"))
assert bool(torch.isfinite(d.q).all()) and bool(torch.isfinite(d.act).all())
ext = d.engine.ext
print("RESULT " + json.dumps(dict(integ=m.activation_integrator, a0=a0, a1=d.act[0].cpu().double().tolist(), h=m.timestep, nsub=m.nsub,
      readback=int(ext.activation_integrator()) if hasattr(ext, "activation_integrator") else None,
      flags=[f for fl in dn.compiled_options().values() for f in fl if "ACT_INTEGRATOR" in f])))
"""


def test_gpu_engine_runs_the_option(tmp_path):
    from diffneusim.model import read_case, resolve_body_spec
    C = read_case(resolve_body_spec(BODY)[0]["case"])
    opt, ship = S._py(f"MODEL = {str(_copy(tmp_path))!r}\n" + RUN), S._py(f"MODEL = {BODY!r}\n" + RUN)
    assert (opt["integ"], opt["readback"]) == (AIM, 1) and set(opt["flags"]) == {"-DD16_X14_ACT_INTEGRATOR=1"}, opt
    assert (ship["integ"], ship["readback"], ship["flags"]) == ("euler", None, []), ship
    assert opt["a0"] == ship["a0"]
    want_opt = TG._substeps(TA.shim(integ=True), opt["a0"], C, opt["h"], opt["nsub"])
    want_def = TG._substeps(TA.shim(), ship["a0"], C, ship["h"], ship["nsub"])
    e_opt = float(np.abs(np.array(opt["a1"]) - want_opt).max())
    e_def = float(np.abs(np.array(ship["a1"]) - want_def).max())
    gap = float(np.abs(want_opt - want_def).max())
    print(f"\n{opt['nsub']} substeps of {opt['h']} s, float32: option step max error {e_opt:.3g}, Euler (shipped) {e_def:.3g}, the two "
          f"steps {gap:.3g} apart")
    assert e_def <= 8 * np.finfo(np.float32).eps and e_opt <= 8 * np.finfo(np.float32).eps
    assert gap > 1e3 * np.finfo(np.float32).eps


def test_gradient_against_central_differences(tmp_path):
    # the central difference's truncation error falls as the step squared; at the substep test's step of 1e-6 it reaches 1.1e-5 on
    # one world of this body (1.05e-5 with the default step too), and 1e-6 at 3e-7, so this test takes 3e-7
    assert S.FD.count("h = 1e-6\n") == 1
    r = S._py(f"MODEL = {str(_copy(tmp_path))!r}\n" + S.FD.replace("h = 1e-6\n", "h = 3e-7\n"))
    print(f"\nthe gradient over two control steps with the option against float64 central differences, relative per world: "
          + ", ".join(f"{x:.1e}{' (contact solve capped)' if c else ''}" for x, c in zip(r["rel"], r["capped"])))
    assert sum(not c for c in r["capped"]) >= 3, r["capped"]
    assert max(x for x, c in zip(r["rel"], r["capped"]) if not c) < 1e-5, r


def test_forward_against_the_cpu_engine(tmp_path):
    opt = S._py(f"MODEL = {str(_copy(tmp_path))!r}\n" + CS.CPU)
    base = S._py(f"MODEL = {BODY!r}\n" + CS.CPU)
    for k in ("1", "10", "40"):
        print(f"\nGPU against the CPU engine, float64, relative (q, v, warm, lce, a) after {k} control steps: the option "
              + ", ".join(f"{x:.1e}" for x in opt["errs"][k]) + "; the default " + ", ".join(f"{x:.1e}" for x in base["errs"][k]))
    for k in ("1", "10", "40"):
        assert opt["fin"][k] and base["fin"][k], (k, opt["fin"], base["fin"])
        assert all(x < max(10 * y, 1e-9) for x, y in zip(opt["errs"][k], base["errs"][k])), (k, opt["errs"][k], base["errs"][k])
