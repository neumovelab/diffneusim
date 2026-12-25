"""The model's activation integrator option (a .dnmodel's "option": {"activation_integrator": "implicit_exp_midpoint"}): every muscle's
activation is advanced over a substep by the implicit exponential midpoint step (core/soft/muscle.h act_root under
-DD16_X14_ACT_INTEGRATOR=1) in place of explicit Euler, with either activation law.
  - the step response against the law's continuous solution (classical Runge-Kutta at 1 us, test_control_step.py's reference) over
    20 ms, from four (activation, excitation) steps, for the default law (tausmooth 0.1 and 0) and the smooth law (b 0.1 and 10), at
    substeps of 2, 1 and 0.5 ms: within CAP(h) and second order (the error falls about 4 times as h halves); explicit Euler, the
    default build, fails the same bar at every substep
  - the step stays between the previous activation and the excitation, contractive in the previous activation, on a stiff law
    (tau_act 0.5 ms, substeps to 10 ms) where explicit Euler overshoots, and increasing in it at MuJoCo's time constants
  - the VJP (the implicit function's derivative at the converged root) against central differences of the step, float64, both laws;
    float32 against float64; the clip gates; it accumulates; b at float32's ends stays finite
  - the option block, the flags and the loaders' readback check; Model.load sets X14_ACT_INTEGRATOR from the model file and refuses it
    set directly
  - the CPU engine built with the option (the GPU kernels on the host, float64): the substeps' activations of the MJCF test body
    against the same reference and bar, and equal to the shim's step to float64 rounding; act_vjp against central differences of act;
    through Model.load from a .dnmodel carrying the option, the first step is the option's step and not Euler's
  The GPU runs are tests/test_activation_integrator_gpu.py.

    python -m pytest tests/test_activation_integrator.py -q
"""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import test_activation_option as TA  # noqa: E402
from diffneusim import options  # noqa: E402
from diffneusim.model import model_option, resolve_body  # noqa: E402

AIM = "implicit_exp_midpoint"
TAU = (0.01, 0.04)                                              # tau_act, tau_deact (s): MuJoCo's muscle defaults
STEPS = ((0.0, 1.0), (0.0, 0.5), (1.0, 0.0), (0.9, 1.0))         # (a_0, u)
LAWS = (("default law, tausmooth 0.1", None, 0.1), ("default law, tausmooth 0", None, 0.0), ("smooth law, b 0.1", "0.1", 0.0),
        ("smooth law, b 10", "10.0", 0.0))
HS = (0.002, 0.001, 0.0005)
SPAN = 0.02


def CAP(h):
    """the bar on the largest activation error over 20 ms: 0.00275 at 2 ms, falling as h^2 (the 0 -> 1 step of the default law gives
    0.00227, 0.00060, 0.00015)"""
    return 0.00275 * (h / 0.002) ** 2


def _rate(u, a, ta, td, ts, b):
    """da/dt of muscle.h muscle_dynamics, float64: the default law (b None) or the smooth law"""
    uc, ac = np.clip(u, 0.0, 1.0), np.clip(a, 0.0, 1.0)
    d = uc - a
    if b is not None:
        z = 0.5 + 1.5 * ac
        f = 0.5 * np.tanh(float(b) * d)
        return ((f + 0.5) / (ta * z) + (0.5 - f) * z / td) * d
    t_a, t_d = ta * (0.5 + 1.5 * ac), td / (0.5 + 1.5 * ac)
    x = np.clip(d / max(ts, 1e-300) + 0.5, 0.0, 1.0)
    tau = np.where(d > 0.0, t_a, t_d) if ts < 1e-12 else t_d + (t_a - t_d) * x * x * x * (3.0 * x * (2.0 * x - 5.0) + 10.0)
    return d / np.maximum(tau, 1e-12)


def _exact(u, a0, ts, b, dt=1e-6, every=0.0005):
    """the continuous solution at every multiple of 0.5 ms up to SPAN: classical Runge-Kutta at dt (test_control_step.py's _exact)"""
    a, out, k_every = np.array(a0, float), [], int(round(every / dt))
    f = lambda x: _rate(u, x, TAU[0], TAU[1], ts, b)
    for k in range(int(round(SPAN / dt))):
        k1 = f(a)
        k2 = f(a + 0.5 * dt * k1)
        k3 = f(a + 0.5 * dt * k2)
        k4 = f(a + dt * k3)
        a = a + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if (k + 1) % k_every == 0:
            out.append(a.copy())
    return np.array(out)   # row j: t = (j + 1) 0.5 ms


def _steps(lib, u, a0, h, ts, n, f32=False, ta=TAU[0], td=TAU[1]):
    """n steps of h from a0 at excitation u through the shim: [n, len(a0)]"""
    a, out = np.array(a0, float), []
    for _ in range(n):
        rows = np.column_stack([u, a, np.full(len(a), h), np.full(len(a), ta), np.full(len(a), td), np.full(len(a), ts),
                                np.ones(len(a))])
        a = TA.run(lib, rows, f32=f32)[:, 1]
        out.append(a.copy())
    return np.array(out)


def _errors(lib, ts, b, ex):
    """the largest |a_step - a_exact| over (0, SPAN] per (a_0, u) step, at each h in HS: [len(HS), len(STEPS)]"""
    a0, u = np.array([s[0] for s in STEPS]), np.array([s[1] for s in STEPS])
    out = []
    for h in HS:
        n = int(round(SPAN / h))
        k = int(round(h / 0.0005))
        out.append(np.abs(_steps(lib, u, a0, h, ts, n) - ex[k - 1::k]).max(0))
    return np.array(out)


@pytest.mark.parametrize("law", LAWS, ids=[x[0] for x in LAWS])
def test_step_response_against_the_reference(law):
    name, b, ts = law
    a0, u = np.array([s[0] for s in STEPS]), np.array([s[1] for s in STEPS])
    ex = _exact(u, a0, ts, b)
    e_aim, e_eul = _errors(TA.shim(b, integ=True), ts, b, ex), _errors(TA.shim(b), ts, b, ex)
    for i, h in enumerate(HS):
        print(f"{name}, h {h * 1e3:g} ms, (a_0, u) {list(STEPS)}: implicit exponential midpoint {e_aim[i].round(6).tolist()}, "
              f"explicit Euler {e_eul[i].round(5).tolist()}")
    assert np.all(e_aim <= np.array([CAP(h) for h in HS])[:, None]), e_aim
    big = e_aim[-1] > 1e-8                     # a ratio of errors at rounding level says nothing
    ratios = e_aim[:-1, big] / e_aim[1:, big]
    print(f"{name}: error ratios from 2 to 1 and 1 to 0.5 ms {ratios.round(2).tolist()}")
    assert big.any() and np.all((ratios >= 3.3) & (ratios <= 4.7)), ratios
    # the bar fails explicit Euler (the default build) on the 0 -> 1 step at every substep
    assert np.all(e_eul[:, 0] > np.array([CAP(h) for h in HS])), e_eul[:, 0]


def test_step_stays_bounded_and_contractive():
    """both laws, random (u, a_prev) in [0, 1]: on a stiff law (tau_act 0.5 ms, tau_deact 2 ms) at substeps of 2 to 10 ms every step's
    result lies between the previous activation and the excitation and its derivative in the previous activation (the VJP) is within
    (-1, 1), where explicit Euler overshoots the excitation; with MuJoCo's time constants (10 and 40 ms) at 2 and 2.5 ms that derivative
    is positive (the step keeps the order of two activations). It is not positive everywhere: where dt lam'(a) (a_prev - u) / 2 > 1,
    at dt several times tau_act, it is slightly negative (e exp(-dt lam) small)"""
    rng = np.random.default_rng(4)
    n = 400
    for b, ts in ((None, 0.1), (None, 0.0), ("10.0", 0.0)):
        lib, eul = TA.shim(b, integ=True), TA.shim(b)
        for ta, td, hs in ((5e-4, 2e-3, (0.002, 0.005, 0.01)), (0.01, 0.04, (0.002, 0.0025))):
            for h in hs:
                rows = np.column_stack([rng.uniform(0, 1, n), rng.uniform(0, 1, n), np.full(n, h), np.full(n, ta), np.full(n, td),
                                        np.full(n, ts), np.ones(n)])
                out = TA.run(lib, rows)
                lo, hi = np.minimum(rows[:, 0], rows[:, 1]), np.maximum(rows[:, 0], rows[:, 1])
                assert np.all((out[:, 1] >= lo) & (out[:, 1] <= hi)), (b, ta, h)
                d = out[:, 3]
                print(f"law {b or 'default'} tausmooth {ts}, tau_act {ta * 1e3:g} ms, h {h * 1e3:g} ms: da_new/da_prev in "
                      f"[{d.min():.3f}, {d.max():.3f}]")
                assert np.all(np.abs(d) < 1.0), (b, ta, h, d.min(), d.max())
                if ta == 0.01:
                    assert np.all(d > 0.0), (b, h, d.min())
                else:
                    e = TA.run(eul, rows)
                    over = (e[:, 1] - rows[:, 0]) * (rows[:, 1] - rows[:, 0]) < 0   # Euler's result past the excitation
                    assert over.any(), (b, h)


def test_vjp_matches_central_differences():
    """the VJP against central differences of the step (float64) at random states inside (0, 1), both laws, tausmooth 0 and 0.1 for the
    default law (states within 1e-3 of u = a are left out at tausmooth 0, where the law switches rate); float32 against float64"""
    rng = np.random.default_rng(7)
    for b, ts in ((None, 0.1), (None, 0.0), ("0.1", 0.0), ("10.0", 0.0), ("50.0", 0.0)):
        lib = TA.shim(b, integ=True)
        n = 600
        rows = np.column_stack([rng.uniform(0.02, 0.98, n), rng.uniform(0.02, 0.98, n), rng.uniform(5e-4, 4e-3, n),
                                rng.uniform(0.008, 0.03, n), rng.uniform(0.03, 0.12, n), np.full(n, ts), rng.uniform(-2, 2, n)])
        if ts == 0.0 and b is None:
            rows = rows[np.abs(rows[:, 0] - rows[:, 1]) > 1e-3]
        out = TA.run(lib, rows)
        h = 1e-6
        for col, j in ((0, 2), (1, 3)):
            p, m = rows.copy(), rows.copy()
            p[:, col] += h
            m[:, col] -= h
            fd = rows[:, 6] * (TA.run(lib, p)[:, 1] - TA.run(lib, m)[:, 1]) / (2 * h)
            err = np.abs(out[:, j] - fd) / np.maximum(1.0, np.abs(fd))
            print(f"law {b or 'default'} tausmooth {ts}: {'u' if col == 0 else 'a_prev'}_bar max relative error {err.max():.3g} "
                  f"over {len(fd)} states")
            assert err.max() < 1e-7, err.max()
        o32 = TA.run(lib, rows, f32=True)
        e32 = np.abs(o32[:, 1:] - out[:, 1:]) / np.maximum(1.0, np.abs(out[:, 1:]))
        print(f"law {b or 'default'} tausmooth {ts}: float32 step and VJP against float64, max relative {e32.max():.3g}")
        assert e32.max() < 512 * np.finfo(np.float32).eps, e32.max()


def test_vjp_gates_and_accumulation():
    """a clipped excitation passes no gradient to u (its derivative in u is 0, by differences too); a previous activation past 1, whose
    step is clipped to 1, passes none; at u = a the step is the identity in the gap (da_new/da_prev = exp(-h lam), da_new/du =
    1 - exp(-h lam), by one-sided differences); the VJP adds to u_bar and a_prev_bar"""
    lib = TA.shim(integ=True)
    base = [0.0, 0.0, 0.002, 0.015, 0.06, 0.1, 1.0]
    for u, a in ((1.3, 0.4), (-0.2, 0.4)):
        r = np.array([base])
        r[0, 0], r[0, 1] = u, a
        got = TA.run(lib, r)[0]
        p, m = r.copy(), r.copy()
        p[0, 0] += 1e-6
        m[0, 0] -= 1e-6
        assert got[2] == 0.0 and TA.run(lib, p)[0, 1] == TA.run(lib, m)[0, 1], (u, a, got)
    r = np.array([base])
    r[0, 0], r[0, 1] = 1.0, 1.05
    got = TA.run(lib, r)[0]
    assert got[1] == 1.0 and got[2] == 0.0 and got[3] == 0.0, got
    for u in (0.3, 0.7):
        r = np.array([base])
        r[0, 0] = r[0, 1] = u
        got = TA.run(lib, r)[0]
        assert got[1] == u, got
        for col, j in ((0, 2), (1, 3)):
            fd = []
            for s in (1, -1):
                p = r.copy()
                p[0, col] += s * 1e-7
                fd.append(s * (TA.run(lib, p)[0, 1] - u) / 1e-7)
            # the law's rate switches at u = a (tausmooth smooths it, a one-sided difference still sees half a band): the VJP is one
            # side's derivative or between the two
            assert min(fd) - 1e-5 <= got[j] <= max(fd) + 1e-5, (u, col, got[j], fd)
    rows = TA.grid_rows(0.015, 0.06, ts=0.05, bar=0.7)
    z, s = TA.run(lib, rows), TA.run_acc(lib, rows, 0.25, -0.5)
    assert np.array_equal(s[:, :2], z[:, :2])
    assert np.allclose(s[:, 2], z[:, 2] + 0.25, rtol=0, atol=1e-12) and np.allclose(s[:, 3], z[:, 3] - 0.5, rtol=0, atol=1e-12)


@pytest.mark.parametrize("b", ["1.1754943508222875e-38", "1e+30", "3.4028234663852886e+38"])
def test_extreme_b_stays_finite(b):
    """the smooth law at b on float32's normal range's ends (and 1e30) with the option's step: the forward and the VJP are finite in
    float32 and float64, at u = a and off it, and the step at u = a is u"""
    lib = TA.shim(b, integ=True)
    rows = np.array([[u, a, 0.002, 0.015, 0.06, 0.0, 1.0] for u in (0.0, 0.3, 0.5, 1.0) for a in (0.0, 0.3, 0.5, 1.0)])
    for f32 in (False, True):
        out = TA.run(lib, rows, f32=f32)
        assert np.isfinite(out).all(), (b, f32, out)
        same = rows[:, 0] == rows[:, 1]
        assert (out[same, 1] == rows[same, 0].astype(np.float32 if f32 else np.float64)).all()   # u rounded to the precision


# ---------------------------------------------------------------------------------------------------------------------------------
# the option block, the loaders' check, Model.load

def test_option_block(tmp_path):
    p = TA.copy_with(tmp_path, "a.dnmodel", lambda d: d.update(option={"activation_integrator": AIM}))
    assert resolve_body(p) == (TA.BODY, p) and model_option(p) == {"activation_integrator": AIM}
    p = TA.copy_with(tmp_path, "e.dnmodel", lambda d: d.update(option={"activation_integrator": "euler", "activation_smoothing": 0.1}))
    assert model_option(p) == {"activation_integrator": "euler", "activation_smoothing": 0.1}
    for i, v in enumerate(("Euler", "implicit", "", None, 1, True, ["euler"])):
        p = TA.copy_with(tmp_path, f"b{i}.dnmodel", lambda d, v=v: d.update(option={"activation_integrator": v}))
        with pytest.raises(AssertionError, match="option activation_integrator is one of"):
            model_option(p)


def test_flags_and_readback(monkeypatch):
    """the option's flag (after the activation law's), and the loaders' check of a build's readback against its flags"""
    monkeypatch.setattr(options, "OPTIONS", {"X14_ACT_INTEGRATOR": AIM})
    assert options.activation_flags() == ["-DD16_X14_ACT_INTEGRATOR=1"]
    monkeypatch.setattr(options, "OPTIONS", {"X14_ACT_INTEGRATOR": AIM, "X14_ACT_SMOOTHING": "0.1"})
    assert options.activation_flags() == ["-DD16_X14_ACT_SMOOTHING=0.1", "-DD16_X14_ACT_INTEGRATOR=1"]
    for bad in ("euler", "Euler", "1", ""):
        monkeypatch.setattr(options, "OPTIONS", {"X14_ACT_INTEGRATOR": bad})
        with pytest.raises(AssertionError, match="X14_ACT_INTEGRATOR="):
            options.activation_flags()
    monkeypatch.setattr(options, "OPTIONS", {})
    assert options.activation_flags() == []
    assert options.check_integrator(None, ["-O3"], "b") == "euler"
    assert options.check_integrator(1, ["-DD16_X14_ACT_INTEGRATOR=1"], "b") == AIM
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_integrator(None, ["-DD16_X14_ACT_INTEGRATOR=1"], "b")
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_integrator(1, [], "b")


def _load(model, pre=""):
    """Model.load in a fresh process (the options are per process): the option, m.activation_integrator, the engine's flags and the
    settings' record"""
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\n{pre}\nimport diffneusim as dn\nfrom diffneusim import options\n"
            f"m = dn.Model.load({str(model)!r})\nfrom diffneusim.engine import engine14 as E\n"
            f"print('RESULT', options.value('X14_ACT_INTEGRATOR'), m.activation_integrator, E.ACT_FLAGS, "
            f"dn.settings(m)['option']['activation_integrator'])")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_model_load_sets_the_option(tmp_path):
    p = TA.copy_with(tmp_path, "a.dnmodel", lambda d: d.update(option={"activation_integrator": AIM}))
    r = _load(p)
    assert r.returncode == 0, r.stderr[-3000:]
    assert f"RESULT {AIM} {AIM} ['-DD16_X14_ACT_INTEGRATOR=1'] {AIM}" in r.stdout, r.stdout
    p = TA.copy_with(tmp_path, "e.dnmodel", lambda d: d.update(option={"activation_integrator": "euler"}))
    for model in (p, TA.BODY):
        r = _load(model)
        assert r.returncode == 0, r.stderr[-3000:]
        assert "RESULT None euler [] euler" in r.stdout, r.stdout


def test_model_load_refuses_the_option_set_directly(tmp_path):
    r = _load(TA.BODY, pre=f"import diffneusim.options as o; o.set(X14_ACT_INTEGRATOR={AIM!r})")
    assert r.returncode != 0 and f"X14_ACT_INTEGRATOR={AIM!r} is set, but" in r.stderr and "comes from its model file" in r.stderr, \
        r.stderr[-3000:]
    p = TA.copy_with(tmp_path, "e.dnmodel", lambda d: d.update(option={"activation_integrator": "euler"}))
    r = _load(p, pre=f"import diffneusim.options as o; o.set(X14_ACT_INTEGRATOR={AIM!r})")
    assert r.returncode != 0 and f"X14_ACT_INTEGRATOR={AIM!r} is set, but" in r.stderr, r.stderr[-3000:]
    p = TA.copy_with(tmp_path, "a.dnmodel", lambda d: d.update(option={"activation_integrator": AIM}))
    r = _load(p, pre=f"import diffneusim.options as o; o.set(X14_ACT_INTEGRATOR={AIM!r})")
    assert r.returncode == 0, r.stderr[-3000:]


# ---------------------------------------------------------------------------------------------------------------------------------
# the CPU engine

@pytest.fixture(scope="module")
def body(tmp_path_factory):
    pytest.importorskip("mujoco")
    import test_mjcf_muscles as TM
    out, _ = TM.compile_body(tmp_path_factory.mktemp("aim") / "body", ext=TM.extension())
    return out


def test_cpu_engine_step_response(body, tmp_path):
    """the CPU engine built with the option (X14_ACT_INTEGRATOR set in the process, as test_control_step.py sets the substeps): the
    MJCF test body's muscles from test_control_step.py's four (a_0, u) steps, float64, every substep's activation over 20 ms at 2, 1
    and 0.5 ms against the reference within CAP(h), and equal to the shim's step to float64 rounding; the same run without the option
    (explicit Euler) fails the bar"""
    import test_control_step as TC
    out = {}
    for integ in (True, False):
        for h in HS:
            sub = None if h == 0.002 else (h, int(round(0.01 / h)))
            r = _run_cpu(TC, body, tmp_path, sub, integ)
            assert r["h"] == h, (r["h"], h)
            out[(integ, h)] = r
    tau = tuple(np.array(x) for x in out[(True, 0.002)]["tau"])
    R = out[(True, 0.002)]["prec1"]
    a0, u = np.array(R["a0"]), np.array(R["u"])
    ex = TC._exact(u, a0, SPAN, tau)            # every 0.25 ms
    worst = {}
    for (integ, h), r in out.items():
        R = r["prec1"]
        n = int(round(SPAN / h))
        acts = np.array(R["runs"][f"{n}_1_0"]["acts"])
        k = int(round(h / 0.00025))
        worst[(integ, h)] = float(np.abs(acts - ex[k - 1::k]).max())
        if integ:
            ref = np.array([_steps(TA.shim(integ=True), u[i:i + 1], a0[i:i + 1], h, tau[2][i], n, ta=tau[0][i], td=tau[1][i])[:, 0]
                            for i in range(len(u))]).T
            assert float(np.abs(acts - ref).max()) <= 4 * np.finfo(np.float64).eps, (h, float(np.abs(acts - ref).max()))
    print("\nCPU engine, MJCF test body, largest activation error over 20 ms: "
          + "; ".join(f"h {h * 1e3:g} ms implicit exponential midpoint {worst[(True, h)]:.2e}, explicit Euler {worst[(False, h)]:.2e}"
                      for h in HS))
    assert all(worst[(True, h)] <= CAP(h) for h in HS), worst
    assert all(worst[(False, h)] > CAP(h) for h in HS), worst


def _run_cpu(TC, body, tmp_path, sub, integ):
    """test_control_step.py's run of the CPU engine (one control step of 20 ms, every substep's activation recorded), with the option
    set in the process or not"""
    import test_external_body as T
    s = "" if sub is None else f', X14_TIMESTEP="{sub[0]!r}", X14_NSUB="{sub[1]}"'
    s += f', X14_ACT_INTEGRATOR="{AIM}"' if integ else ""
    n = int(round(SPAN / (0.002 if sub is None else sub[0])))
    code = (TC.RUN.replace("SUB)", s + ")").replace("BODY_DIR", repr(str(body["body_dir"]))).replace("CASES_", repr(TC.CASES))
            .replace("RUNS_", repr([(n, 1, False)])))
    return json.loads(T._run_py(code, cache_dir=tmp_path / "cache").split("RESULT ", 1)[1])


VJP = """
import json
import numpy as np
import diffneusim.options as dno
dno.set(DN_CPU_NO_VARINIT="1", X14_ACT_INTEGRATOR="implicit_exp_midpoint")
from diffneusim.engine import cpu_lib, gen_body, x14cpu
from diffneusim.model import read_body_dir
from diffneusim.model.case import read_case
spec = read_body_dir(BODY_DIR)
C = read_case(spec["case"])
hdr = gen_body.ensure_headers(spec["laws"][spec["tag"]], spec["case"], spec["model"], build=spec["build"])
lib = cpu_lib.build(spec["tag"], ["-DD16_X14_MILLARD"] if "law" in C else [], no_varinit=True, header_root=hdr["header_root"],
                    headers=hdr["headers"])
E = x14cpu.X14Cpu(lib, spec["case"], 1)
rng = np.random.default_rng(2)
n = 64
u, a, bar = rng.uniform(0.02, 0.98, (n, E.nm)), rng.uniform(0.02, 0.98, (n, E.nm)), rng.uniform(-2, 2, (n, E.nm))
ub, ab = E.act_vjp(u, a, bar)
h = 1e-6
fu = ((E.act(u + h, a) - E.act(u - h, a)) / (2 * h)) * bar
fa = ((E.act(u, a + h) - E.act(u, a - h)) / (2 * h)) * bar
rel = lambda x, y: float(np.max(np.abs(x - y) / np.maximum(1.0, np.abs(y))))
print("RESULT " + json.dumps(dict(u=rel(ub, fu), a=rel(ab, fa), dt=E.timestep(), nm=E.nm, n=n)))
"""


def test_cpu_engine_act_vjp_against_central_differences(body, tmp_path):
    """the CPU engine's act_vjp (k_act14_vjp, the composed adjoint's activation part) against central differences of its act
    (k_act14), float64, with the option, at random states of the MJCF test body's muscles"""
    import test_external_body as T
    code = VJP.replace("BODY_DIR", repr(str(body["body_dir"])))
    r = json.loads(T._run_py(code, cache_dir=tmp_path / "cache").split("RESULT ", 1)[1])
    print(f"\nCPU engine act_vjp against central differences, {r['n']} x {r['nm']} states at {r['dt']} s: u_bar {r['u']:.2e}, "
          f"a_prev_bar {r['a']:.2e}")
    assert r["u"] < 1e-7 and r["a"] < 1e-7, r


def test_model_load_runs_the_option_on_the_cpu_engine(body, tmp_path):
    """the MJCF test body's .dnmodel carrying the option, loaded by Model.load (which sets X14_ACT_INTEGRATOR) and run by the viewer's
    CPU engine (float64; cpu_lib.build reads the step back): the first step (one substep) moves every activation as the shim's option
    step does, not as Euler does, and 100 steps stay finite"""
    import test_external_body as T
    from diffneusim.model import read_case
    C = read_case(body["case"])
    mp = pathlib.Path(body["model"])
    head, rest = mp.read_text(encoding="utf-8").split("\n", 1)
    d = json.loads(rest)
    d["option"] = {"activation_integrator": AIM}
    bdir = tmp_path / "optbody"
    import shutil
    shutil.copytree(body["body_dir"], bdir)
    (bdir / mp.name).write_bytes((head + "\n" + json.dumps(d, indent=1) + "\n").encode())
    code = f"""
import json
import numpy as np
import diffneusim.options as dno
dno.set(DN_CPU_NO_VARINIT="1", DN_VIEW_CPU_F64="1")
import diffneusim as dn
m = dn.Model.load({str(bdir)!r})
assert dno.value("X14_ACT_INTEGRATOR") == "{AIM}" and m.activation_integrator == "{AIM}"
from diffneusim.engine.live14 import LiveSim14
from diffneusim.model import read_body_dir, read_model
spec = read_body_dir({str(bdir)!r})
L = json.loads(open(spec["law"]).read())
q0 = np.zeros(L["nq"])
q0[2] = 0.93
for b in L["bodies"][1:]:
    if b["jtype"] in ("free", "ball"):
        q0[b["qadr"] + (3 if b["jtype"] == "free" else 0)] = 1.0
sim = LiveSim14(spec["model"], read_model(spec["model"]), q0)
sim.excitation = 0.8
a0 = sim.act_np().tolist()
sim.step(sim.fixed_dt)
a1 = sim.act_np().tolist()
fin = sim.finite()
for _ in range(99):
    sim.step(sim.fixed_dt)
    fin = fin and sim.finite()
print("RESULT " + json.dumps(dict(a0=a0, a1=a1, dt=sim.fixed_dt, h=sim.E.timestep(), nsub=sim.E.nsub(), finite=fin, steps=sim.n_steps)))
"""
    r = json.loads(T._run_py(code, cache_dir=tmp_path / "cache").split("RESULT ", 1)[1])
    assert r["finite"] and r["steps"] == 100, r
    nm = len(r["a0"])
    ta, td, ts = (np.array(C[k], float) for k in ("tau_act", "tau_deact", "tausmooth"))
    assert r["dt"] == r["h"], r       # the viewer steps one substep per step
    want, eul = (np.array([_steps(lib, np.array([0.8]), np.array([r["a0"][i]]), r["h"], ts[i], 1, ta=ta[i], td=td[i])[-1, 0]
                           for i in range(nm)]) for lib in (TA.shim(integ=True), TA.shim()))
    err, gap = float(np.abs(np.array(r["a1"]) - want).max()), float(np.abs(np.array(r["a1"]) - eul).min())
    print(f"\nModel.load with the option, the viewer's first step ({r['h']} s): max |a1 - option step| {err:.3g}, Euler at least "
          f"{gap:.3g} away")
    assert err <= 8 * np.finfo(np.float64).eps, err
    assert gap > 1e-6, gap
