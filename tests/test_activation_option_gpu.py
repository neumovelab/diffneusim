"""The activation option on the GPU (tests/test_activation_option.py holds the law against OpenSim, its VJP, the option block and the
CPU engine):
  - the device code: muscle.h's activation compiled by nvcc (tests/data/act_option_gpu.cu), float and double, the default law and
    b = 0.1 and 10.0, against the host shim at the same precision, on the OpenSim grid and on random states with clipped excitations
    and tausmooth > 0: float64 (built with -fmad=false, as the engine's float64 build) to a few roundings; float32 (contracting
    multiply-adds, as the engine's float32 build) as accurate as the host's float32 against the float64 law (within twice its error)
  - the engine extension: Data for a copy of M356C's model with "option": {"activation_smoothing": 0.1} runs the extension built
    with that flag, which reads back b = 0.1; one step from the keyframe at excitation 0.3 moves every muscle's activation as the
    shim's option law does over the step's substeps (float32), as the shipped model's step does with the default law, and a taped
    window's backward is finite. Each in a fresh process (the options are per process).

    python -m pytest tests/test_activation_option_gpu.py -q      (a CUDA GPU; the builds exist or are made)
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
from diffneusim.model import body_path, read_model  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
BODY = "M356C-SRC"
LAWS = (None, "0.1", "10.0")


def arch():
    major, minor = torch.cuda.get_device_capability(0)
    return f"sm_{major}{minor}"


def rows():
    """the OpenSim grid of the four constant sets (tausmooth 0.02, not read by the option's law), and random states with
    excitations past [0, 1], any activation in [0, 1], tausmooth up to 0.05 and a cotangent"""
    rng = np.random.default_rng(3)
    g = [TA.grid_rows(s["tau_act"], s["tau_deact"], ts=0.02) for s in TA.REF["sets"]]
    n = 2000
    r = np.column_stack([rng.uniform(-0.1, 1.1, n), rng.uniform(0, 1, n), rng.uniform(5e-4, 4e-3, n), rng.uniform(0.008, 0.03, n),
                         rng.uniform(0.03, 0.12, n), rng.uniform(0, 0.05, n), rng.uniform(-2, 2, n)])
    return np.vstack(g + [r])


@pytest.mark.parametrize("b", LAWS)
def test_device_code_matches_host(tmp_path, b):
    exes = {f32: TA.gpu_build(b, arch(), fmad=f32) for f32 in (False, True)}   # float64 without contraction (the engine's float64 build)
    assert None not in exes.values(), "nvcc not found"
    x = rows()
    src = tmp_path / "rows.bin"
    src.write_bytes(np.int32(len(x)).tobytes() + np.ascontiguousarray(x, np.float64).tobytes())
    lib = TA.shim(b)
    for f32, tol in ((False, 16 * np.finfo(np.float64).eps), (True, 16 * np.finfo(np.float32).eps)):
        out = tmp_path / f"out_{int(f32)}.bin"
        r = subprocess.run([str(exes[f32]), str(src), str(out), "1" if f32 else "0"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        dev = np.fromfile(out, np.float64).reshape(-1, 4)
        host = TA.run(lib, x, f32=f32)
        err = float((np.abs(dev - host) / np.maximum(1.0, np.abs(host))).max())
        print(f"law {b or 'default'}, {'float32' if f32 else 'float64'}: device against host, max relative difference {err:.3g}")
        assert np.isfinite(dev).all()
        if not f32:
            assert err <= tol, err
            continue
        # float32: the device contracts multiply-adds (as the engine's float32 build) and the host does not, so the two roundings
        # differ; the device must be as accurate as the host against the float64 law: its error within twice the host's (or tol)
        ref = TA.run(lib, x, f32=False)
        e_dev = float((np.abs(dev - ref) / np.maximum(1.0, np.abs(ref))).max())
        e_host = float((np.abs(host - ref) / np.maximum(1.0, np.abs(ref))).max())
        print(f"law {b or 'default'}, float32 against float64: device {e_dev:.3g}, host {e_host:.3g}")
        assert e_dev <= max(2 * e_host, tol), (e_dev, e_host)


def _run(model):
    code = f"""import sys; sys.path.insert(0, {str(ROOT)!r})
import json
import numpy as np, torch
import diffneusim as dn
m = dn.Model.load({str(model)!r})
d = dn.Data(m, n=4)
q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device="cuda")   # the keyframe
dn.reset(m, d, q0.expand(4, -1).contiguous())
a0 = d.act[0].cpu().double().tolist()
dn.step(m, d, torch.full((4, m.nmus), 0.3, device="cuda"))
assert bool(torch.isfinite(d.q).all()) and bool(torch.isfinite(d.act).all())
a1 = d.act[0].cpu().double().tolist()
tape = dn.Tape(m, d, horizon=2)
u = torch.full((4, m.nmus), 0.3, device="cuda", requires_grad=True)
x = (d.q.clone(), d.v.clone(), d.lce.clone(), d.act.clone().requires_grad_(True))
q, v, l, a, w = x[0], x[1], x[2], x[3], d.warm.clone()
for _ in range(2):
    q, v, l, a, w = dn.diff.step(m, tape, q, v, l, a, u, w)
(a.sum() + q.sum()).backward()
fin = bool(torch.isfinite(u.grad).all()) and bool(torch.isfinite(x[3].grad).all()) and bool((u.grad != 0).any())
tape.reset()
ext = d.engine.ext
law = json.loads(open(m.law_path).read())
print("RESULT " + json.dumps(dict(b=m.activation_smoothing, readback=float(ext.activation_smoothing()) if hasattr(ext, "activation_smoothing") else None,
      flags=[f for fl in dn.compiled_options().values() for f in fl if "ACT_SMOOTHING" in f], a0=a0, a1=a1, finite=fin,
      h=law["opt"]["timestep"], nsub=law["opt"]["nsub"])))
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.split("RESULT ", 1)[1])


def _substeps(lib, a0, C, h, nsub):
    """nsub activation steps of h at excitation 0.3 from a0, in float32 (the engine's precision), with the case's time constants"""
    a = np.asarray(a0, np.float64)
    for _ in range(nsub):
        rows = np.column_stack([np.full(len(a), 0.3), a, np.full(len(a), h), C["tau_act"], C["tau_deact"], C["tausmooth"],
                                np.ones(len(a))])
        a = TA.run(lib, rows, f32=True)[:, 1]
    return a


def test_gpu_engine_runs_the_option(tmp_path):
    from diffneusim.model import read_case, resolve_body_spec
    C = read_case(resolve_body_spec(BODY)[0]["case"])
    d = read_model(body_path(BODY))
    d["option"] = {"activation_smoothing": 0.1}
    p = tmp_path / "m356c_act.dnmodel"
    p.write_bytes(json.dumps(d).encode())
    opt, ship = _run(p), _run(BODY)
    assert (opt["b"], opt["readback"], opt["flags"]) == (0.1, 0.1, ["-DD16_X14_ACT_SMOOTHING=0.1"]), opt
    assert (ship["b"], ship["readback"], ship["flags"]) == (None, None, []), ship
    assert opt["finite"] and ship["finite"]
    assert opt["a0"] == ship["a0"]   # the reset does not step the activation
    want_opt = _substeps(TA.shim("0.1"), opt["a0"], C, opt["h"], opt["nsub"])
    want_def = _substeps(TA.shim(), ship["a0"], C, ship["h"], ship["nsub"])
    e_opt = float(np.abs(np.array(opt["a1"]) - want_opt).max())
    e_def = float(np.abs(np.array(ship["a1"]) - want_def).max())
    gap = float(np.abs(want_opt - want_def).max())
    print(f"{opt['nsub']} substeps of {opt['h']} s: option law max error {e_opt:.3g}, default law {e_def:.3g}, the two laws {gap:.3g} apart")
    assert e_def <= 8 * np.finfo(np.float32).eps and e_opt <= 8 * np.finfo(np.float32).eps
    assert gap > 1e3 * np.finfo(np.float32).eps
