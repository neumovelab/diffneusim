"""The model's activation option (a .dnmodel's "option": {"activation_smoothing": b}): every muscle's activation follows the smooth law of
OpenSim's DeGrooteFregly2016Muscle (core/soft/muscle.h muscle_dynamics under -DD16_X14_ACT_SMOOTHING=b) in place of the default law.
  - the forward: muscle.h's da/dt (tests/data/act_option_shim.cpp, float64) against OpenSim 4.6's own class at 64 (excitation,
    activation) points for four (tau_act, tau_deact, b) sets (tests/data/act_smoothing_opensim.json, written by
    tests/data/act_smoothing_opensim.py), and float32 against float64
  - the VJP: activation_step_vjp against central differences of activation_step, float64, away from the clip gates, and float32
    against float64; at the gates, the gates' derivative (0 for a clipped input or step, one-sided differences at a closed gate's
    edge); it accumulates into u_bar and a_prev_bar; b at both ends of float32's normal range stays finite in both precisions
  - the default law: without the option the shim's float64 da/dt and step equal a transcription of the default law bit for bit, and
    the option's law differs from it
  - the option block (b in float32's normal range) and the loaders' readback check; Model.load sets X14_ACT_SMOOTHING from the model
    file, refuses it set directly, and refuses the option on a case with a time constant that is not positive
  - the CPU engine built with the option, loaded through Model.load from a .dnmodel carrying it (cpu_lib.build reads the law back):
    a body's first step moves every activation as the shim's law does, and 100 steps stay finite
  The GPU runs (the device code and the engine extension) are tests/test_activation_option_gpu.py.

    python -m pytest tests/test_activation_option.py -q
"""
import ctypes
import json
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from diffneusim import options  # noqa: E402
from diffneusim.model import body_path, model_option, read_model, resolve_body  # noqa: E402

SHIM = ROOT / "tests" / "data" / "act_option_shim.cpp"
REF = json.loads((ROOT / "tests" / "data" / "act_smoothing_opensim.json").read_text(encoding="utf-8"))
BODY = "M356C-SRC"


def shim(b=None, integ=False):
    """the shim built with the option's law at b (repr of a float), or the default law (None); integ: with the activation integrator
    option's step (the implicit exponential midpoint; tests/test_activation_integrator.py), else explicit Euler"""
    from diffneusim import _cache
    core = ROOT / "diffneusim" / "core"
    fl = ([] if b is None else [f"-DD16_X14_ACT_SMOOTHING={b}"]) + (["-DD16_X14_ACT_INTEGRATOR=1"] if integ else [])
    path = _cache.build_lib(f"test-act-option-{'default' if b is None else b}{'-aim' if integ else ''}", "libactopt.so",
                            [SHIM, core / "soft" / "muscle.h"],
                            ["c++", "-std=c++17", "-O2", "-fPIC", "-shared", *fl, "-I", str(core), "-I", str(core / "include"), str(SHIM)])
    lib = ctypes.CDLL(str(path))
    lib.act_smoothing.restype = ctypes.c_double
    assert lib.act_smoothing() == (0.0 if b is None else float(b)) and lib.act_integrator() == int(integ)
    return lib


def run(lib, rows, f32=False):
    """rows [n, 7] = (u, a_prev, dt, tau_act, tau_deact, tausmooth, a_new_bar) -> [n, 4] = (da/dt, a_new, u_bar, a_prev_bar)"""
    x = np.ascontiguousarray(rows, np.float64)
    out = np.zeros((x.shape[0], 4))
    P = ctypes.POINTER(ctypes.c_double)
    (lib.act_f32 if f32 else lib.act_f64)(x.shape[0], x.ctypes.data_as(P), out.ctypes.data_as(P))
    return out


def run_acc(lib, rows, ub0, ab0):
    """run's float64 rows with the VJP's u_bar and a_prev_bar starting at (ub0, ab0)"""
    x = np.ascontiguousarray(rows, np.float64)
    out = np.zeros((x.shape[0], 4))
    P = ctypes.POINTER(ctypes.c_double)
    lib.act_f64_acc(x.shape[0], x.ctypes.data_as(P), out.ctypes.data_as(P), ctypes.c_double(ub0), ctypes.c_double(ab0))
    return out


def grid_rows(ta, td, ts=0.0, dt=0.002, bar=1.0):
    U, A = REF["excitation"], REF["activation"]
    return np.array([[u, a, dt, ta, td, ts, bar] for u in U for a in A])


@pytest.mark.parametrize("k", range(len(REF["sets"])))
def test_forward_matches_opensim(k):
    """da/dt against OpenSim's DeGrooteFregly2016Muscle: float64 to a few roundings of the largest rate (the same expression, written
    in another order), float32 to float32's rounding"""
    s = REF["sets"][k]
    lib = shim(repr(float(s["b"])))
    rows = grid_rows(s["tau_act"], s["tau_deact"], ts=0.02)   # tausmooth is not read by the option's law
    ref = np.array(s["dadt"]).reshape(-1)
    got = run(lib, rows)[:, 0]
    scale = float(np.abs(ref).max())
    err = float(np.abs(got - ref).max())
    print(f"set {k} (b {s['b']}): max |da/dt| {scale:.4g}, float64 error {err:.3g}")
    assert err <= 8 * np.finfo(np.float64).eps * scale, err
    e32 = float(np.abs(run(lib, rows, f32=True)[:, 0] - ref).max())
    assert e32 <= 16 * np.finfo(np.float32).eps * scale, e32


def test_vjp_matches_finite_differences():
    """activation_step_vjp against central differences of activation_step (float64) at random states whose excitation, activation and
    pre-clip step are all inside (0, 1) with margin, for small and large b"""
    rng = np.random.default_rng(7)
    for b in ("0.1", "10.0", "50.0"):
        lib = shim(b)
        n = 400
        rows = np.column_stack([rng.uniform(0.05, 0.95, n), rng.uniform(0.05, 0.95, n), rng.uniform(5e-4, 4e-3, n),
                                rng.uniform(0.008, 0.03, n), rng.uniform(0.03, 0.12, n), np.zeros(n), rng.uniform(-2, 2, n)])
        out = run(lib, rows)
        a_pre = rows[:, 1] + rows[:, 2] * out[:, 0]
        keep = (a_pre > 0.01) & (a_pre < 0.99)
        assert keep.sum() > n // 2
        rows, out = rows[keep], out[keep]
        h = 1e-6
        for col, j in ((0, 2), (1, 3)):
            p, m = rows.copy(), rows.copy()
            p[:, col] += h
            m[:, col] -= h
            fd = rows[:, 6] * (run(lib, p)[:, 1] - run(lib, m)[:, 1]) / (2 * h)
            err = np.abs(out[:, j] - fd) / np.maximum(1.0, np.abs(fd))
            print(f"b {b}: {'u' if col == 0 else 'a_prev'}_bar max relative error {err.max():.3g} over {len(fd)} states")
            assert err.max() < 1e-7, err.max()
        # float32 against float64: the same VJP to a few hundred float32 roundings (the inputs are rounded to float32 too)
        o32 = run(lib, rows, f32=True)
        e32 = np.abs(o32[:, 2:] - out[:, 2:]) / np.maximum(1.0, np.abs(out[:, 2:]))
        print(f"b {b}: float32 VJP max relative error {e32.max():.3g}")
        assert e32.max() < 512 * np.finfo(np.float32).eps, e32.max()


def test_vjp_clip_gates():
    """a clipped excitation (u < 0 or u > 1) gets no gradient, and a clipped step (a_pre past 1) passes none to either input; the
    closed gates keep u = 0 and u = 1 differentiable (the default law's gates)"""
    lib = shim("10.0")
    out = run(lib, np.array([[1.3, 0.4, 0.002, 0.015, 0.06, 0.0, 1.0], [-0.2, 0.4, 0.002, 0.015, 0.06, 0.0, 1.0],
                             [1.0, 0.99, 0.5, 0.015, 0.06, 0.0, 1.0], [1.0, 0.4, 0.002, 0.015, 0.06, 0.0, 1.0],
                             [0.0, 0.4, 0.002, 0.015, 0.06, 0.0, 1.0]]))
    assert out[0, 2] == 0.0 and out[1, 2] == 0.0
    assert out[2, 1] == 1.0 and out[2, 2] == 0.0 and out[2, 3] == 0.0
    assert out[3, 2] > 0.0 and out[4, 2] > 0.0
    # the lower step clip (a_pre < 0): a_new = 0 and no gradient to either input
    lo = run(lib, np.array([[0.0, 0.02, 0.5, 0.015, 0.06, 0.0, 1.0]]))
    assert lo[0, 0] * 0.5 + 0.02 < 0.0 and lo[0, 1] == 0.0 and lo[0, 2] == 0.0 and lo[0, 3] == 0.0
    # a_prev_bar by differences where a gate is shut or at its edge: a clipped excitation (central), a clipped activation a_prev
    # outside [0, 1] (central; z is constant there, the -dg/d(u - a) term stays), and a_prev at 0 and 1 (one-sided from inside [0, 1],
    # the side the closed gate takes)
    h = 1e-7
    base = [0.0, 0.0, 0.002, 0.015, 0.06, 0.0, 1.0]
    for u, a, side in ((1.3, 0.4, 0), (-0.2, 0.4, 0), (0.5, -0.05, 0), (0.0, 1.05, 0), (0.6, 0.0, 1), (0.3, 1.0, -1),
                       (0.0, 0.0, 1), (1.0, 1.0, -1)):
        r = np.array([base])
        r[0, 0], r[0, 1] = u, a
        got = run(lib, r)[0]
        p, m = r.copy(), r.copy()
        if side == 0:
            p[0, 1] += h
            m[0, 1] -= h
            fd = (run(lib, p)[0, 1] - run(lib, m)[0, 1]) / (2 * h)
        else:
            p[0, 1] += side * h
            fd = side * (run(lib, p)[0, 1] - got[1]) / h
        print(f"u {u}, a_prev {a}: a_prev_bar {got[3]:.9g}, difference {fd:.9g}")
        assert abs(got[3] - fd) < 1e-6 * max(1.0, abs(fd)), (u, a, got[3], fd)


def test_vjp_accumulates():
    """the VJP adds to u_bar and a_prev_bar (the stage sums a muscle's activation cotangent over steps): starting from (ub0, ab0) gives
    the zero start's result plus (ub0, ab0)"""
    lib = shim("10.0")
    rows = grid_rows(0.015, 0.06, bar=0.7)
    z, s = run(lib, rows), run_acc(lib, rows, 0.25, -0.5)
    assert np.array_equal(s[:, :2], z[:, :2])
    assert np.allclose(s[:, 2], z[:, 2] + 0.25, rtol=0, atol=1e-12) and np.allclose(s[:, 3], z[:, 3] - 0.5, rtol=0, atol=1e-12)


@pytest.mark.parametrize("b", ["1.1754943508222875e-38", "1e+30", "3.4028234663852886e+38"])
def test_extreme_b_stays_finite(b):
    """b at float32's normal range's ends (and 1e30): the forward and the VJP are finite in float32 and float64, at u = a (the
    product of the rate's large derivative and a zero gap) and off it"""
    lib = shim(b)
    rows = np.array([[u, a, 0.002, 0.015, 0.06, 0.0, 1.0] for u in (0.0, 0.3, 0.5, 1.0) for a in (0.0, 0.3, 0.5, 1.0)])
    for f32 in (False, True):
        out = run(lib, rows, f32=f32)
        assert np.isfinite(out).all(), (b, f32, out)
        same = rows[:, 0] == rows[:, 1]
        assert (out[same, 0] == 0.0).all()


def default_law(u, a, ta, td, ts):
    """the default law (muscle.h muscle_dynamics without the option), in its own operation order"""
    clip = lambda x: 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)
    uc, ac = clip(u), clip(a)
    tA = ta * (0.5 + 1.5 * ac)
    tD = td / (0.5 + 1.5 * ac)
    d = uc - a
    if ts < 1e-12:
        tau = tA if d > 0.0 else tD
    else:
        x = d / ts + 0.5
        sig = 0.0 if 0.0 >= x else (1.0 if x >= 1.0 else x * x * x * (3.0 * x * (2.0 * x - 5.0) + 10.0))
        tau = tD + (tA - tD) * sig
    return d / (tau if tau > 1e-12 else 1e-12)


def test_default_law_unchanged():
    """without the option the shim runs the default law: da/dt and the step equal the transcription bit for bit, with and without
    tausmooth; the option's law is another law (it differs wherever the activating and deactivating rates differ, off u = a)"""
    lib = shim()
    for ts in (0.0, 0.02, 0.3):
        rows = grid_rows(0.015, 0.06, ts=ts)
        out = run(lib, rows)
        want = np.array([default_law(r[0], r[1], r[3], r[4], r[5]) for r in rows])
        assert np.array_equal(out[:, 0], want)
        step = np.array([min(1.0, max(0.0, r[1] + r[2] * w)) for r, w in zip(rows, want)])
        assert np.array_equal(out[:, 1], step)
    rows = grid_rows(0.015, 0.06)
    # off u = a, and off a = 1 where tau_deact = 4 tau_act makes the two rates one (tau_act z = tau_deact / z = 0.03 s at z = 2)
    off = (rows[:, 0] != rows[:, 1]) & (rows[:, 1] != 1.0)
    assert (run(shim("0.1"), rows)[off, 0] != run(lib, rows)[off, 0]).all()


# ---------------------------------------------------------------------------------------------------------------------------------
# the option block, the loaders' check, Model.load

def copy_with(tmp_path, name, change):
    """a copy of BODY's .dnmodel (plain JSON) with change(d) applied"""
    d = read_model(body_path(BODY))
    change(d)
    p = tmp_path / name
    p.write_bytes(json.dumps(d).encode())
    return p


def test_option_block(tmp_path):
    p = copy_with(tmp_path, "a.dnmodel", lambda d: d.update(option={"activation_smoothing": 0.1}))
    assert resolve_body(p) == (BODY, p) and model_option(p) == {"activation_smoothing": 0.1}
    for i, b in enumerate((0, -0.1, float("inf"), float("nan"), True, "0.1", None, 1e-40, 3.5e38, 10 ** 400)):
        p = copy_with(tmp_path, f"b{i}.dnmodel", lambda d, b=b: d.update(option={"activation_smoothing": b}))
        with pytest.raises(AssertionError, match="activation_smoothing is a positive number"):
            model_option(p)


def test_flags_and_readback(monkeypatch):
    """the option's flag, and the loaders' check (engine14.load_ext, cpu_lib.build) of a build's readback against its flags"""
    monkeypatch.setattr(options, "OPTIONS", {"X14_ACT_SMOOTHING": "0.1"})
    assert options.activation_flags() == ["-DD16_X14_ACT_SMOOTHING=0.1"]
    for bad in (".1", "abc", "1e-40", "1e+39", "inf", "-0.1"):
        monkeypatch.setattr(options, "OPTIONS", {"X14_ACT_SMOOTHING": bad})
        with pytest.raises(AssertionError, match="written as repr"):
            options.activation_flags()
    monkeypatch.setattr(options, "OPTIONS", {})
    assert options.activation_flags() == []
    assert options.check_activation(None, ["-O3"], "b") is None
    assert options.check_activation(0.1, ["-DD16_X14_ACT_SMOOTHING=0.1"], "b") == 0.1
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_activation(None, ["-DD16_X14_ACT_SMOOTHING=0.1"], "b")
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_activation(0.1, [], "b")
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_activation(10.0, ["-DD16_X14_ACT_SMOOTHING=0.1"], "b")


def _load(model, pre=""):
    """Model.load in a fresh process (the options are per process): the option, m.activation_smoothing and the engine's flags"""
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\n{pre}\nimport diffneusim as dn\nfrom diffneusim import options\n"
            f"m = dn.Model.load({str(model)!r})\nfrom diffneusim.engine import engine14 as E\n"
            f"print('RESULT', options.value('X14_ACT_SMOOTHING'), m.activation_smoothing, E.ACT_FLAGS, dn.settings(m)['option']['activation_smoothing'])")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_model_load_sets_the_option(tmp_path):
    p = copy_with(tmp_path, "a.dnmodel", lambda d: d.update(option={"activation_smoothing": 0.1}))
    r = _load(p)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT 0.1 0.1 ['-DD16_X14_ACT_SMOOTHING=0.1'] 0.1" in r.stdout, r.stdout
    r = _load(BODY)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT None None [] None" in r.stdout, r.stdout


def test_model_load_refuses_the_option_set_directly(tmp_path):
    r = _load(BODY, pre="import diffneusim.options as o; o.set(X14_ACT_SMOOTHING='0.1')")
    assert r.returncode != 0 and "X14_ACT_SMOOTHING='0.1' is set, but" in r.stderr and "comes from its model file" in r.stderr, \
        r.stderr[-3000:]
    p = copy_with(tmp_path, "a.dnmodel", lambda d: d.update(option={"activation_smoothing": 0.1}))
    r = _load(p, pre="import diffneusim.options as o; o.set(X14_ACT_SMOOTHING='10.0')")
    assert r.returncode != 0 and "X14_ACT_SMOOTHING='10.0' is set, but" in r.stderr, r.stderr[-3000:]
    r = _load(p, pre="import diffneusim.options as o; o.set(X14_ACT_SMOOTHING='0.1')")
    assert r.returncode == 0, r.stderr[-3000:]


def test_model_load_refuses_a_zero_time_constant(tmp_path):
    """the smooth law divides by both time constants: Model.load refuses the option on a case where one is not positive (a case read
    with muscle 3's tau_deact set to 0; the writers refuse such a case, model/muscle_case.py)"""
    p = copy_with(tmp_path, "a.dnmodel", lambda d: d.update(option={"activation_smoothing": 0.1}))
    pre = ("import diffneusim.model as M\n_rc = M.read_case\n"
           "def _zero(path):\n    c = _rc(path)\n    c['tau_deact'] = [0.0 if i == 3 else t for i, t in enumerate(c['tau_deact'])]\n    return c\n"
           "M.read_case = _zero")
    r = _load(p, pre=pre)
    assert r.returncode != 0 and "needs every muscle's tau_deact > 0; muscles [3]" in r.stderr, r.stderr[-3000:]
    r = _load(BODY, pre=pre)   # the default law floors its time constant (MuJoCo's): no refusal
    assert r.returncode == 0, r.stderr[-3000:]


# ---------------------------------------------------------------------------------------------------------------------------------
# the CPU engine

def test_cpu_engine_with_the_option(tmp_path):
    """the MJCF test body (tests/test_mjcf_muscles.py), its .dnmodel carrying the option, loaded by Model.load (which sets
    X14_ACT_SMOOTHING) and run on the CPU engine built with it (float64; cpu_lib.build checks the build's law readback): the first 2 ms step moves every muscle's activation from the reset's as the shim's option law does (to
    float64 rounding), not as the default law does, and 100 steps stay finite"""
    pytest.importorskip("mujoco")
    import test_external_body as T
    import test_mjcf_muscles as TM
    from diffneusim.model import read_case
    out, _ = TM.compile_body(tmp_path / "body", ext=TM.extension())
    C = read_case(out["case"])
    mp = pathlib.Path(out["model"])
    head, body = mp.read_text(encoding="utf-8").split("\n", 1)
    d = json.loads(body)
    d["option"] = {"activation_smoothing": 0.1}
    mp.write_bytes((head + "\n" + json.dumps(d, indent=1) + "\n").encode())
    code = f"""
import json
import numpy as np
import diffneusim.options as dno
dno.set(DN_CPU_NO_VARINIT="1", DN_VIEW_CPU_F64="1")
import diffneusim as dn
m = dn.Model.load({str(out["body_dir"])!r})   # sets X14_ACT_SMOOTHING from the model file's option
assert dno.value("X14_ACT_SMOOTHING") == "0.1" and m.activation_smoothing == 0.1
from diffneusim.engine.live14 import LiveSim14
from diffneusim.model import read_body_dir, read_model
spec = read_body_dir({str(out["body_dir"])!r})
L = json.loads(open(spec["law"]).read())
q0 = np.zeros(L["nq"])
q0[2] = 0.93
for b in L["bodies"][1:]:
    if b["jtype"] in ("free", "ball"):
        q0[b["qadr"] + (3 if b["jtype"] == "free" else 0)] = 1.0
sim = LiveSim14(spec["model"], read_model(spec["model"]), q0)
sim.excitation = 0.3
a0 = sim.act_np().tolist()
sim.step(sim.fixed_dt)
a1 = sim.act_np().tolist()
fin = sim.finite()
for _ in range(99):
    sim.step(sim.fixed_dt)
    fin = fin and sim.finite()
print("RESULT " + json.dumps(dict(a0=a0, a1=a1, dt=sim.fixed_dt, finite=fin, steps=sim.n_steps)))
"""
    r = json.loads(T._run_py(code, cache_dir=tmp_path / "cache").split("RESULT ", 1)[1])
    assert r["finite"] and r["steps"] == 100, r
    nm = len(r["a0"])
    rows = np.column_stack([np.full(nm, 0.3), r["a0"], np.full(nm, r["dt"]), C["tau_act"], C["tau_deact"], C["tausmooth"],
                            np.ones(nm)])
    want, other = run(shim("0.1"), rows)[:, 1], run(shim(), rows)[:, 1]
    err = float(np.abs(np.array(r["a1"]) - want).max())
    print(f"first step: max |a1 - option law| {err:.3g}, the default law {float(np.abs(np.array(r['a1']) - other).max()):.3g} away")
    assert err <= 4 * np.finfo(np.float64).eps, err
    assert float(np.abs(np.array(r["a1"]) - other).min()) > 1e3 * np.finfo(np.float64).eps


# ---------------------------------------------------------------------------------------------------------------------------------
# the GPU path

GPU_CU = ROOT / "tests" / "data" / "act_option_gpu.cu"


def gpu_build(b=None, arch="sm_86", fmad=True, integ=False):
    """GPU_CU compiled by nvcc (no GPU needed; cached by its sources and command, so a GPU run reuses a build made beforehand), with
    the option's law at b or the default, for the GPU architecture arch, contracting multiply-adds or not (fmad False: -fmad=false, as
    the engine's float64 build), with the activation integrator option's step or not (integ); None without nvcc"""
    import shutil
    from diffneusim import _cache
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if pathlib.Path("/usr/local/cuda/bin/nvcc").exists() else None)
    if nvcc is None:
        return None
    core = ROOT / "diffneusim" / "core"
    fl = ([] if b is None else [f"-DD16_X14_ACT_SMOOTHING={b}"]) + (["-DD16_X14_ACT_INTEGRATOR=1"] if integ else [])
    return _cache.build_lib(f"test-act-option-gpu-{'default' if b is None else b}{'-aim' if integ else ''}-{arch}{'' if fmad else '-nofmad'}",
                            "act_gpu",
                            [GPU_CU, core / "soft" / "muscle.h"],
                            [nvcc, "-O2", "-std=c++17", f"-arch={arch}", *([] if fmad else ["-fmad=false"]), *fl, "-I", str(core),
                             "-I", str(core / "include"),
                             "-I", str(core / "soft" / "gpu"), str(GPU_CU)])


def test_nvcc_device_compile():
    """muscle.h's activation, both laws, compiles as device code in float and double (nvcc; no GPU execution; skipped without nvcc)"""
    for b in (None, "0.1"):
        if gpu_build(b) is None:
            pytest.skip("nvcc not available")
