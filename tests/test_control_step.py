"""A control step other than the law's 10 ms (the option block's control_timestep beside timestep and nsub) on the CPU engine, the GPU
engine's own kernels on the host. The MJCF test body of tests/test_mjcf_muscles.py, each substep in a process of its own (the options
are per process):
  - the substeps do not depend on how they are grouped: with the excitation held, 40 substeps of 0.5 ms grouped as control steps of 2,
    4, 5, 10 and 20 ms (nsub 4, 8, 10, 20, 40) give the same state, bit for bit, at every time the groupings share, in float32 and
    float64; at the law's 2 ms, one control step of 10 substeps equals two of 5. A planted dependence (the activation put back at each
    control step's start) is seen.
  - the activation's response to a held excitation (rising from 0 and 0.05 to 1 and from 0 to 0.5, falling from 1 to 0) at those
    control steps, every substep against the law's continuous solution (a fourth-order Runge-Kutta solve at 1 us): within h |f(a_0)|,
    the bound of explicit Euler on a monotone response whose map is nonexpansive (h |f'| <= 2, h <= 2.5 ms at 10 / 40 ms time
    constants), and against an independent float64 recurrence of the same law within 4 eps; the law's 2 ms step inside the 0.5 ms
    build exceeds the bound (the planted fault)
  - first order: the largest error over a common 1 ms grid falls by a factor in [1.8, 3.0] for each halving of h (1, 0.5, 0.25 ms)
  - float32 against float64 over 20 ms, at 8 x 0.5 ms and at the default: reported
  - through Model.load, with control_timestep in the body's model file (4 ms as 8 x 0.5 ms) and the CPU engine (cpu14) imported before
    the model is loaded: CpuEngine14's control step runs the library's 8 substeps (its state is the 8-substep run's, bit for bit, and not
    the 5-substep run's), the fibre count read at cpu14's import refuses a later change, and equil_residual at a substep under the law's
    is refused with a message, as the GPU engine's

    python -m pytest tests/test_control_step.py -q -s
"""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

pytest.importorskip("mujoco")

H_CTRL = 0.0005                      # the substep of the grouping checks
GROUPS = (4, 8, 10, 20, 40)          # nsub at H_CTRL: control steps of 2, 4, 5, 10 and 20 ms
SPAN = 40                            # substeps run: 20 ms
CASES = ((0.0, 1.0), (0.05, 1.0), (0.0, 0.5), (1.0, 0.0))   # (a_0, u) per muscle, in turn


@pytest.fixture(scope="module")
def body(tmp_path_factory):
    import test_mjcf_muscles as TM
    out, _ = TM.compile_body(tmp_path_factory.mktemp("cs") / "body", ext=TM.extension())
    return out


RUN = """
import json
import numpy as np
import diffneusim.options as dno
dno.set(DN_CPU_NO_VARINIT="1"SUB)
from diffneusim.engine import cpu14, cpu_lib, gen_body, x14cpu
from diffneusim.model import read_body_dir
from diffneusim.model.case import read_case
spec = read_body_dir(BODY_DIR)
C = read_case(spec["case"])
hdr = gen_body.ensure_headers(spec["laws"][spec["tag"]], spec["case"], spec["model"], build=spec["build"])
lib = cpu_lib.build(spec["tag"], ["-DD16_X14_MILLARD"] if "law" in C else [], no_varinit=True, header_root=hdr["header_root"],
                    headers=hdr["headers"])
L = json.loads(open(spec["law"]).read())
q0 = np.zeros(L["nq"])
q0[2] = 0.93
for b in L["bodies"][1:]:
    if b["jtype"] in ("free", "ball"):
        q0[b["qadr"] + (3 if b["jtype"] == "free" else 0)] = 1.0
cases = CASES_
out = dict(tau=[list(map(float, C[k])) for k in ("tau_act", "tau_deact", "tausmooth")])
for prec in (0, 1):
    E = x14cpu.X14Cpu(lib, spec["case"], prec)
    E64 = x14cpu.X14Cpu(lib, spec["case"], 1)
    out["h"] = E.timestep()
    nm, ft = E.nm, E.ft
    a0 = np.array([[cases[k % len(cases)][0] for k in range(nm)]], ft)
    u = np.array([[cases[k % len(cases)][1] for k in range(nm)]], ft)
    q = q0[None].astype(ft)
    plan = cpu14.reset_launches(E.millard, True, prec == 0, 8, None, False, E.law_timestep())
    lce = cpu14.reset_lce(E, q, np.asarray(C["lopt"], ft)[None].copy(), a0, *plan, E64=E64)
    s0 = [q, np.zeros((1, E.nv), ft), np.zeros((1, E.nv), ft), lce, a0]
    runs = {}
    for nsub, steps, plant in RUNS_:
        s, states, acts = [x.copy() for x in s0], [], []
        for k in range(steps):
            outs, rec = E.step_rec(*s, u, nsub=nsub)
            acts += [r[0].tolist() for r in rec]
            s = [np.ascontiguousarray(x) for x in outs]
            if plant:
                s[4] = a0.copy()       # the planted dependence: the activation put back at each control step's start
            states.append([x[0].tolist() for x in s])
        runs[f"{nsub}_{steps}_{int(plant)}"] = dict(states=states, acts=acts)
    out[f"prec{prec}"] = dict(runs=runs, a0=a0[0].tolist(), u=u[0].tolist())
print("RESULT " + json.dumps(out))
"""


def _run(body, tmp_path, sub, runs):
    import test_external_body as T
    s = "" if sub is None else f', X14_TIMESTEP="{sub[0]!r}", X14_NSUB="{sub[1]}"'
    code = (RUN.replace("SUB)", s + ")").replace("BODY_DIR", repr(str(body["body_dir"]))).replace("CASES_", repr(CASES))
            .replace("RUNS_", repr(runs)))
    return json.loads(T._run_py(code, cache_dir=tmp_path / "cache").split("RESULT ", 1)[1])


def _sig(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (3.0 * x * (2.0 * x - 5.0) + 10.0)


def _rate(u, a, ta, td, ts):
    """muscle.h muscle_dynamics (the default law), in its order of operations, float64"""
    uc, ac = np.clip(u, 0.0, 1.0), np.clip(a, 0.0, 1.0)
    t_a = ta * (0.5 + 1.5 * ac)
    t_d = td / (0.5 + 1.5 * ac)
    d = uc - a
    tau = np.where(ts < 1e-12, np.where(d > 0.0, t_a, t_d), t_d + (t_a - t_d) * _sig(d / np.maximum(ts, 1e-300) + 0.5))
    return d / np.maximum(tau, 1e-12)


def _euler(u, a0, h, n, tau):
    a, out = np.array(a0, float), []
    for _ in range(n):
        a = np.clip(a + h * _rate(u, a, *tau), 0.0, 1.0)
        out.append(a.copy())
    return np.array(out)


def _exact(u, a0, t_end, tau, dt=1e-6):
    """the law's continuous solution at every multiple of 0.25 ms up to t_end: classical Runge-Kutta at dt (its error, of order dt^4
    times the rate's fourth derivative, is far below every bound used)"""
    every = int(round(0.00025 / dt))
    a, out = np.array(a0, float), []
    for k in range(int(round(t_end / dt))):
        k1 = _rate(u, a, *tau)
        k2 = _rate(u, a + 0.5 * dt * k1, *tau)
        k3 = _rate(u, a + 0.5 * dt * k2, *tau)
        k4 = _rate(u, a + dt * k3, *tau)
        a = a + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if (k + 1) % every == 0:
            out.append(a.copy())
    return np.array(out)   # row j: t = (j + 1) 0.25 ms


def test_groupings_bit_for_bit(body, tmp_path):
    runs = [(n, SPAN // n, False) for n in GROUPS] + [(8, SPAN // 8, True)]
    r = _run(body, tmp_path, (H_CTRL, 8), runs)
    assert r["h"] == H_CTRL, r["h"]
    for prec in (0, 1):
        R = r[f"prec{prec}"]["runs"]
        compared = 0
        for i, n1 in enumerate(GROUPS):
            for n2 in GROUPS[i + 1:]:
                for t in range(1, SPAN + 1):   # t in substeps: a time both groupings end a control step at
                    if t % n1 == 0 and t % n2 == 0:
                        s1, s2 = R[f"{n1}_{SPAN // n1}_0"]["states"][t // n1 - 1], R[f"{n2}_{SPAN // n2}_0"]["states"][t // n2 - 1]
                        assert s1 == s2, (prec, n1, n2, t)
                        compared += 1
        for n in GROUPS:   # every substep's activation, whatever the grouping
            assert R[f"{n}_{SPAN // n}_0"]["acts"] == R[f"40_1_0"]["acts"], (prec, n)
        p, ref = R["8_5_1"]["states"][-1], R["40_1_0"]["states"][-1]
        assert p[4] != ref[4], "the planted dependence on the grouping was not seen"
        print(f"\nprecision {'f32' if prec == 0 else 'f64'}: {compared} common times bit for bit over 5 groupings of 40 x 0.5 ms; the plant "
              f"differs by {max(abs(x - y) for x, y in zip(p[4], ref[4])):.3g} in activation")
    d = _run(body, tmp_path, None, [(10, 1, False), (5, 2, False)])
    assert d["h"] == 0.002, d["h"]
    for prec in (0, 1):
        R = d[f"prec{prec}"]["runs"]
        assert R["10_1_0"]["states"][-1] == R["5_2_0"]["states"][-1], prec
        assert R["10_1_0"]["acts"] == R["5_2_0"]["acts"], prec


def test_activation_response(body, tmp_path):
    runs = [(n, SPAN // n, False) for n in GROUPS]
    r = _run(body, tmp_path, (H_CTRL, 8), runs)
    tau = tuple(np.array(x) for x in r["tau"])
    R = r["prec1"]
    a0, u = np.array(R["a0"]), np.array(R["u"])
    ex = _exact(u, a0, SPAN * H_CTRL, tau)[1::2]           # at every 0.5 ms substep
    bound = H_CTRL * np.abs(_rate(u, a0, *tau)) + 1e-12
    eu = _euler(u, a0, H_CTRL, SPAN, tau)
    worst = 0.0
    for n in GROUPS:
        acts = np.array(R["runs"][f"{n}_{SPAN // n}_0"]["acts"])
        assert acts.shape == ex.shape, (acts.shape, ex.shape)
        rec = float(np.abs(acts - eu).max())
        assert rec <= 4 * np.finfo(np.float64).eps, (n, rec)
        err = np.abs(acts - ex).max(0)
        assert np.all(err <= bound), (n, err, bound)
        worst = max(worst, float((err / bound).max()))
    print(f"\nactivation at 0.5 ms, every grouping: within {worst:.2f} of the bound h |f(a0)| (per muscle {bound.round(4).tolist()}); "
          f"the float64 recurrence within 4 eps")
    law = _euler(u, a0, 0.002, SPAN // 4, tau)               # the planted fault: the law's 2 ms step in the 0.5 ms build
    assert np.any(np.abs(law - ex[3::4]).max(0) > bound), "the 2 ms step stays within the 0.5 ms bound: the check cannot fail"


def test_first_order(body, tmp_path):
    errs = []
    for h in (0.001, 0.0005, 0.00025):
        n = int(round(SPAN * H_CTRL / h))
        r = _run(body, tmp_path, (h, n), [(n, 1, False)])
        assert r["h"] == h, r["h"]
        R = r["prec1"]
        tau = tuple(np.array(x) for x in r["tau"])
        a0, u = np.array(R["a0"]), np.array(R["u"])
        acts = np.array(R["runs"][f"{n}_1_0"]["acts"])
        ex = _exact(u, a0, SPAN * H_CTRL, tau)[3::4]           # every 1 ms
        k = int(round(0.001 / h))
        errs.append(np.abs(acts[k - 1::k] - ex).max(0))
    errs = np.array(errs)
    ratios = errs[:-1] / errs[1:]
    print(f"\nlargest activation error per muscle at h 1, 0.5, 0.25 ms: {errs.round(5).tolist()}; ratios {ratios.round(2).tolist()}")
    assert np.all((ratios >= 1.8) & (ratios <= 3.0)), ratios


def test_float32_against_float64(body, tmp_path):
    out = {}
    for name, sub, n, steps in (("8 x 0.5 ms", (H_CTRL, 8), 8, 5), ("5 x 2 ms", None, 5, 2)):
        r = _run(body, tmp_path, sub, [(n, steps, False)])
        assert abs(steps * n * r["h"] - SPAN * H_CTRL) < 1e-15, (name, steps, n, r["h"])   # 20 ms each
        s32, s64 = (r[f"prec{p}"]["runs"][f"{n}_{steps}_0"]["states"][-1] for p in (0, 1))
        out[name] = [float(np.max(np.abs(np.array(a) - np.array(b)) / np.maximum(1.0, np.abs(np.array(b))))) for a, b in zip(s32, s64)]
    print("\nfloat32 against float64 after 20 ms, relative (q, v, warm, lce, a): "
          + "; ".join(f"{k}: " + ", ".join(f"{x:.1e}" for x in v) for k, v in out.items()))
    assert all(np.isfinite(v).all() for v in out.values())


FIRST = """
import json
import numpy as np
import torch
import diffneusim.options as dno
dno.set(DN_CPU_NO_VARINIT="1")
from diffneusim.engine import cpu14, cpu_lib, gen_body   # the CPU engine imported before the model is loaded
KFIB_
import diffneusim as dn
m = dn.Model.load(BODY_DIR)
from diffneusim.model import read_body_dir
from diffneusim.model.case import read_case
spec = read_body_dir(BODY_DIR)
hdr = gen_body.ensure_headers(spec["laws"][spec["tag"]], spec["case"], spec["model"], build=spec["build"])
lib = cpu_lib.build(spec["tag"], ["-DD16_X14_MILLARD"] if "law" in read_case(spec["case"]) else [], no_varinit=True,
                    header_root=hdr["header_root"], headers=hdr["headers"])
L = json.loads(open(spec["law"]).read())
q0 = np.zeros(L["nq"])
q0[2] = 0.93
for b in L["bodies"][1:]:
    if b["jtype"] in ("free", "ball"):
        q0[b["qadr"] + (3 if b["jtype"] == "free" else 0)] = 1.0
n = 2
ce = cpu14.CpuEngine14(n, torch.float64, str(spec["case"]), lib)
q = torch.tensor(q0)[None].repeat(n, 1)
v = torch.zeros(n, ce.E.nv, dtype=torch.float64)
v[1, :6] = 0.2
w = torch.zeros_like(v)
a = torch.full((n, ce.E.nm), 0.15, dtype=torch.float64)
u = torch.full_like(a, 0.6)
mask = torch.ones(n, dtype=torch.bool)
lce = ce.equil_lce(q, torch.as_tensor(ce.case["lopt"], dtype=torch.float64)[None].expand(n, -1).clone(), a, mask)
RESIDUAL_
with torch.no_grad():
    o = ce.control_step(q, v, w, lce, a, u)
got = [o[k].numpy() for k in ("qpos", "qvel", "warm", "lce", "a")]
ins = [x.numpy() for x in (q, v, w, lce, a, u)]
ref, _, _ = ce.E.run(*ins, nsub=8)
five, _, _ = ce.E.run(*ins, nsub=5)
print("RESULT " + json.dumps(dict(model=[m.timestep, m.nsub, m.control_timestep], lib=[ce.E.timestep(), ce.E.nsub()],
                                  stats=list(o["stats"].shape), same=all(np.array_equal(x, y) for x, y in zip(got, ref)),
                                  five=max(float(np.abs(x - y).max()) for x, y in zip(got, five)),
                                  finite=all(bool(np.isfinite(x).all()) for x in got))))
"""


def test_model_load_with_the_cpu_engine_imported_first(tmp_path):
    import test_external_body as T
    import test_substep_option as TS
    out = TS._mjcf_body(tmp_path, {"timestep": H_CTRL, "nsub": 8, "control_timestep": 0.004})
    code = FIRST.replace("BODY_DIR", repr(str(out["body_dir"])))
    r = json.loads(T._run_py(code.replace("KFIB_", "").replace("RESIDUAL_", ""), cache_dir=tmp_path / "cache").split("RESULT ", 1)[1])
    print(f"\nCpuEngine14 after Model.load of a 4 ms model, the CPU engine imported first: {r}")
    assert r["model"] == [H_CTRL, 8, 0.004] and r["lib"] == [H_CTRL, 8], r
    assert r["stats"][1] == 8 and r["same"] and r["finite"], r
    assert r["five"] > 1e-9, "5 substeps give the same state as 8: the check cannot see a wrong count"
    err = T._run_py(code.replace("KFIB_", 'dno.set(ENGINE14_KFIB="8")').replace("RESIDUAL_", ""), cache_dir=tmp_path / "cache", ok=False)
    assert "engine option ENGINE14_KFIB is read when diffneusim.engine.cpu14 is imported" in err, err[-3000:]
    err = T._run_py(code.replace("KFIB_", "").replace("RESIDUAL_", "ce.equil_residual(q, lce, a, mask)"), cache_dir=tmp_path / "cache",
                    ok=False)
    assert "equil_residual: one round of the fibre solve at the step's substep 0.0005 s" in err, err[-3000:]

