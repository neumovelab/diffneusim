"""The split-muscle builds on the GPU engine: the bodies whose header defines D16_BODY_MUS_SPLIT (M416C-SRC and G416, nv 77) load, reset to
their keyframe and step, in float32 and float64; and their control steps agree with the CPU engine's (core/cpu_engine: the GPU engine's
kernels on the host, which run the muscle stage on the full tables, without the classes) from one state, as closely as the single-class
builds of the same laws agree with theirs (M356C-SRC, G356-SRC: the controls, run the same way).

The state: the keyframe in every world, at rest, activation 0.05, the fibres at the CPU engine's equilibrium, set on the GPU with
dn.reset(..., act, lce), so both engines start from the same bits; then STEPS control steps of seeded excitations, each world its own.
Per step the largest difference of q, v, lce and act between the engines, against TOL x (1 + the field's largest magnitude): TOL is
1e-6 in float64 and 1e-2 in float32. The controls run under the same tolerance, so a tolerance too tight for a single-class build fails
on its control. A site record that named another body or offset moves a muscle's path by centimetres, so its force by orders of
magnitude more than that. Each body and precision in a fresh process.

    python -m pytest tests/test_split_gpu.py -q      (a CUDA GPU; builds the extensions and the CPU engines on first use)
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim.model import body_info  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
SPLIT = ("M416C-SRC", "G416")
CONTROL = {"M416C-SRC": "M356C-SRC", "G416": "G356-SRC"}
STEPS, WORLDS, SEED = 2, 4, 95
TOL = {"f64": 1e-6, "f32": 1e-2}
FIELDS = ("q", "v", "lce", "act")


def _gcc_below_12():
    """the CPU engine's build takes --no-varinit on a host compiler without -ftrivial-auto-var-init (GCC < 12)"""
    v = subprocess.run([os.environ.get("CXX", "c++"), "-dumpversion"], capture_output=True, text=True, check=True).stdout
    return int(v.strip().split(".")[0]) < 12


def _run(body, prec):
    """one body in one precision in a fresh process -> its JSON (per step and field: the largest difference and magnitude), or the
    CompletedProcess when the process failed"""
    code = f"""import json, sys; sys.path.insert(0, {str(ROOT)!r})
import numpy as np, torch
import diffneusim as dn
from diffneusim.engine import cpu14, cpu_lib
from diffneusim.model import read_case
dt = {{"f32": torch.float32, "f64": torch.float64}}[{prec!r}]
m = dn.Model.load({body!r})
n, steps = {WORLDS}, {STEPS}
q0 = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
lib = cpu_lib.build(m.build, flags=["-DD16_X14_MILLARD"] if m.law == "millard" else [], no_varinit={_gcc_below_12()})
E = cpu14.CpuEngine14(n, dt, str(m.case_dir), lib)
q = torch.tensor(np.tile(q0, (n, 1)), dtype=dt)
v, w = torch.zeros(n, m.nv, dtype=dt), torch.zeros(n, m.nv, dtype=dt)
a = torch.full((n, m.nmus), 0.05, dtype=dt)
lopt = torch.tensor(np.tile(np.asarray(read_case(m.case_dir)["lopt"], np.float64), (n, 1)), dtype=dt)
with torch.no_grad():
    l = E.equil_lce(q, lopt, a, torch.ones(n, dtype=torch.bool))
d = dn.Data(m, n=n, dtype=dt)
dn.reset(m, d, q.cuda(), act=a.cuda(), lce=l.cuda())
rng = np.random.default_rng({SEED})
out = dict(build=m.build, law=m.law, steps=[])
for k in range(steps):
    u = torch.tensor(0.3 * rng.random((n, m.nmus)), dtype=dt)
    E.zero_flags()   # dn.step zeroes flags before each step; CpuEngine14 ORs them across steps until zero_flags()
    with torch.no_grad():
        o = E.control_step(q, v, w, l, a, u)
    q, v, w, l, a = o["qpos"], o["qvel"], o["warm"], o["lce"], o["a"]
    _, flags = dn.step(m, d, u.cuda())
    row = dict(gpu_flags=int(flags.abs().max()), cpu_flags=int(o["flags"].abs().max()),
               finite=bool(all(torch.isfinite(x).all() for x in (d.q, d.v, d.lce, d.act))))
    for f, g, c in (("q", d.q, q), ("v", d.v, v), ("lce", d.lce, l), ("act", d.act, a)):
        row[f] = [float((g.cpu() - c).abs().max()), float(c.abs().max())]
    out["steps"].append(row)
print("RESULT " + json.dumps(out), flush=True)
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if r.returncode != 0:
        return r
    return json.loads(next(x for x in r.stdout.splitlines() if x.startswith("RESULT "))[7:])


def _check(body, prec):
    res = _run(body, prec)
    assert isinstance(res, dict), f"{body} {prec}: the process failed (rc {res.returncode}):\n{res.stderr[-3000:]}"
    bad = []
    for k, row in enumerate(res["steps"], 1):
        if not row["finite"]:
            bad.append(f"step {k}: a non-finite state")
        if row["gpu_flags"] != row["cpu_flags"]:
            bad.append(f"step {k}: flags {row['gpu_flags']} on the GPU, {row['cpu_flags']} on the CPU")
        for f in FIELDS:
            diff, mag = row[f]
            if diff > TOL[prec] * (1.0 + mag):
                bad.append(f"step {k} {f}: {diff:.3e} over {TOL[prec]:.0e} x (1 + {mag:.3e})")
    return res, bad


@pytest.mark.parametrize("prec", ("f32", "f64"))
@pytest.mark.parametrize("body", SPLIT)
def test_split_build_steps_as_the_cpu_engine(body, prec):
    assert "#define D16_BODY_MUS_SPLIT " in (ROOT / "diffneusim" / "core" / "soft" / "gpu" / "generated" /
                                             f"body_{body_info(body)['tag']}.cuh").read_text(), f"{body} is not a split build"
    res, bad = _check(body, prec)
    assert not bad, f"{body} {prec} ({res['build']}): " + "; ".join(bad)
    ctl, cbad = _check(CONTROL[body], prec)
    assert not cbad, f"the control {CONTROL[body]} {prec} ({ctl['build']}) is outside the tolerance itself: " + "; ".join(cbad)
