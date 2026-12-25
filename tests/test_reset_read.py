"""The reset's launches on the CPU engine (cpu14.reset_launches: the GPU engine's equil_lce, launch for launch) and the reset's readout on
the CPU engine (X14Cpu.imbalance, k_mus_imbalance in a library built with -DD16_X14_RESET_READ), on both laws.
  - reset_launches: each branch of engine14.Engine14.equil_lce (Geyer default, Geyer schedule, Millard default, Millard schedule, with
    and without the float64 rounds), and the refusals (the GPU's: reset_f32 on Geyer, 0 rounds, a schedule's dt below the law's or
    infinite)
  - the readout (each case in a fresh process): the keyframe at activation 0.3, float64; the fibres after the kernel's raw call (8
    rounds at 2 ms) read off equilibrium (0.30 F_max on M356C-SRC), after 256 rounds at 0.2 s read at it (1.2e-7), and the plant (the
    same state read with the activation off by 0.1) reads off it; the float32 readout within 5e-4 F_max of the float64 one (float32's
    resolution of the tendon strain (l_mtu - l_ce cos(phi)) / l_s, amplified by the tendon curve's slope: 6.9e-5 on M356C-SRC)
  - M356C-SRC: the fibres on their bound (every muscle at lce_min, activation 1, over 256 poses around the keyframe; the pinned ones
    read 0 in float64): a float32 state's
    fibre there (float32(lce_min), above lce_min for about half the muscles) reads 0 with bound32 and the bound's force without it;
    CpuEngine14.imbalance in its inputs' dtype on a float32 engine; LiveSim14's reset (the model's launches, read at float32's floor
    where the kernel's raw call, the base's live14 reset, is not)
  - a library without -DD16_X14_RESET_READ refuses the readout

    python -m pytest tests/test_reset_read.py -q      (a C++ compiler)
"""
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim.engine.cpu14 import reset_launches  # noqa: E402


def test_launches_follow_the_gpu_reset():
    assert reset_launches(False, True, True) == ([(8, 0.002)], False)
    assert reset_launches(False, True, True, rounds=12) == ([(12, 0.002)], False)
    assert reset_launches(False, True, True, schedule=[[8, 0.1], [4, 2.0]]) == ([(8, 0.1), (4, 2.0)], False)
    assert reset_launches(True, True, True) == ([(8, 0.1), (4, 2.0)], True)
    assert reset_launches(True, True, False) == ([(8, 0.1), (4, 2.0)], False)
    assert reset_launches(True, False, True) == ([(8, 0.1), (4, 2.0)], False)
    assert reset_launches(True, True, True, schedule=[[256, 0.2]]) == ([(256, 0.2)], True)
    assert reset_launches(True, True, True, schedule=[[256, 0.2]], reset_f32=True) == ([(256, 0.2)], False)
    with pytest.raises(AssertionError, match="the schedule sets the rounds"):
        reset_launches(True, True, True, rounds=4, schedule=[[256, 0.2]])
    with pytest.raises(AssertionError, match="set the schedule too"):
        reset_launches(True, True, True, reset_f32=True)


CPU = r'''
import sys, json; sys.path.insert(0, {root!r})
import numpy as np
import diffneusim as dn
from diffneusim.model import body_info, read_case
from diffneusim.engine import cpu14, cpu_lib, x14cpu
m = dn.Model.load({body!r})
info = body_info(m.body)
lib = cpu_lib.build(info["tag"], flags=(["-DD16_X14_MILLARD"] if m.law == "millard" else []) + ["-DD16_X14_RESET_READ"], no_varinit=True)
E32, E64 = x14cpu.X14Cpu(lib, info["case"], 0), x14cpu.X14Cpu(lib, info["case"], 1)
q = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))[None]
a = np.full((1, m.nmus), 0.3)
seed = np.asarray(E64.keep[1], np.float64)[None].copy()
raw = E64.equil(q, seed, a, dt=0.002)   # the kernel's Geyer defaults (8 rounds at 2 ms) on purpose: the call that is not the reset
conv = cpu14.reset_lce(E64, q, seed, a, [(256, 0.2)], False)
R = lambda E, l, act: np.abs(E.imbalance(q, l, act)).max()
f = lambda x: x.astype(np.float32)
out = dict(raw=R(E64, raw, a), conv=R(E64, conv, a), plant=R(E64, conv, np.clip(a + 0.1, 0, 1)),
           f32=float(np.abs(E32.imbalance(f(q), f(conv), f(a)).astype(np.float64) - E64.imbalance(q, conv, a)).max()))
if m.law == "millard":
    from diffneusim.engine.live14 import LiveSim14
    from diffneusim.model import read_model
    sim = LiveSim14(str(m.model_path), read_model(m.model_path), q[0])
    # a fibre on its bound: every muscle at lce_min, activation 1 (the fibre's largest force), over 256 poses (the keyframe with every
    # coordinate after the free root's moved by N(0, 0.6), the balls' quaternions renormalized: poses where some tendons go slack);
    # the pinned ones are the compliant muscles whose residual there is negative (the bound holds them: float64 reads 0 at lce_min and
    # < 0 just above it), and of those the ones whose float32(lce_min) rounds above lce_min, where a float32 state's fibre on the bound sits
    rng = np.random.default_rng(1213)
    qs = np.repeat(q, 256, 0)
    qs[:, 7:] += rng.normal(0.0, 0.6, qs[:, 7:].shape)
    for k in sim._quats:
        if k > 3:
            qs[:, k:k + 4] /= np.linalg.norm(qs[:, k:k + 4], axis=1, keepdims=True)
    case = read_case(info["case"])
    lmin = np.repeat(np.asarray(case["lce_min"], np.float64)[None], 256, 0)
    comp = np.asarray(case["rigid"]) == 0
    a1 = np.ones((256, m.nmus))
    r_at, r_above = E64.imbalance(qs, lmin.copy(), a1), E64.imbalance(qs, lmin * (1 + 1e-9), a1)
    l32 = lmin.astype(np.float32).astype(np.float64)
    pin = comp[None] & (r_at == 0) & (r_above < -1e-4) & (l32 > lmin)
    out["pinned"] = int(pin.sum())
    out["pinned_f64_flag_off"] = float(E64.imbalance(qs, l32, a1)[pin].max()) if pin.any() else 0.0   # the defect: read as float64
    out["pinned_f64_flag_on"] = float(np.abs(E64.imbalance(qs, l32, a1, bound32=True)[pin]).max()) if pin.any() else 1.0
    out["pinned_f32"] = float(np.abs(E32.imbalance(f(qs), f(lmin), f(a1))[pin]).max()) if pin.any() else 1.0
    import torch
    ce = cpu14.CpuEngine14(1, torch.float32, str(info["case"]), lib)
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x))
    r_ce64 = ce.imbalance(T(q), T(conv), T(a))
    out["cpu_engine_f64"] = dict(dtype=str(r_ce64.dtype), same=bool(np.array_equal(r_ce64.numpy(), E64.imbalance(q, conv, a))))
    r_ce32 = ce.imbalance(T(f(q)), T(f(conv)), T(f(a)))
    out["cpu_engine_f32"] = dict(dtype=str(r_ce32.dtype), same=bool(np.array_equal(r_ce32.numpy(), E32.imbalance(f(q), f(conv), f(a)))))
    # LiveSim14's reset (the viewer's CPU sim): the model's launches, and its fibres read at equilibrium where the kernel's raw call
    # (the base's live14 reset) does not
    l_sim = sim.lce.astype(np.float64)
    a_sim = sim.a.astype(np.float64)
    q_sim = sim.q.astype(np.float64)
    out["live"] = dict(plan=[list(x) for x in sim.reset_plan[0]], f64=sim.reset_plan[1],
                       read=float(np.abs(E64.imbalance(q_sim, l_sim, a_sim, bound32=True)).max()),
                       raw=float(np.abs(E64.imbalance(q_sim, E32.equil(sim.q, sim.l_opt[None].copy(), sim.a, dt=0.002).astype(np.float64), a_sim,
                                                      bound32=True)).max()))
print("RESULT " + json.dumps(out))
'''


@pytest.mark.parametrize("body", ["M356C-SRC", "G356-SRC"])
def test_cpu_readout(body):
    r = subprocess.run([sys.executable, "-c", CPU.format(root=str(ROOT), body=body)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    x = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("RESULT "))[7:])
    print(f"\n[readout] {body}: {x}")
    assert x["raw"] > 1e-3 and x["conv"] < 1e-6 and x["plant"] > 1e-3 and x["f32"] < 5e-4, x
    if body == "M356C-SRC":
        # a float32 state's fibre on its bound reads 0 (bound32); read as a float64 state it reads the bound's force (the defect the
        # flag fixes: dn.reset_imbalance upcasts a float32 Data's state); the float32 readout reads 0 there too
        assert x["pinned"] > 0 and x["pinned_f64_flag_off"] < -1e-4, x
        assert x["pinned_f64_flag_on"] == 0.0 and x["pinned_f32"] == 0.0, x
        # CpuEngine14.imbalance reads in its inputs' dtype on a float32 engine, as Engine14's does
        assert x["cpu_engine_f64"] == dict(dtype="torch.float64", same=True) and x["cpu_engine_f32"] == dict(dtype="torch.float32", same=True), x
        # LiveSim14's reset runs the model's launches (float64 rounds for its float32 engine) and reads at float32's floor
        assert x["live"]["plan"] == [[8, 0.1], [4, 2.0]] and x["live"]["f64"], x["live"]
        assert x["live"]["read"] < 1e-4 < x["live"]["raw"], x["live"]


REFUSE = r'''
import sys; sys.path.insert(0, {root!r})
import numpy as np
import diffneusim as dn
from diffneusim.model import body_info
from diffneusim.engine import cpu_lib, x14cpu
m = dn.Model.load("M356C-SRC")
info = body_info(m.body)
E = x14cpu.X14Cpu(cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD"], no_varinit=True), info["case"], 1)
q = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))[None]
E.imbalance(q, np.ones((1, m.nmus)), np.ones((1, m.nmus)))
'''


def test_readout_refused_without_the_build():
    r = subprocess.run([sys.executable, "-c", REFUSE.format(root=str(ROOT))], capture_output=True, text=True)
    assert r.returncode != 0 and "built with -DD16_X14_RESET_READ" in r.stderr, r.stderr[-2000:]


def test_launches_refuse_what_the_gpu_refuses():
    # must-not-fire: the launches the GPU engine's reset ran on M356C-SRC's 64 moving starts (tests/data/reset_read.py's equil_log in
    # a GPU run: [[8, 0.1], [4, 2.0]], float64 rounds, the CPU's launches equal to them), accepted as it must
    assert reset_launches(True, True, True, 8, None, False, 0.002) == ([(8, 0.1), (4, 2.0)], True)
    # must-fire: each option the GPU engine refuses (Model.load and engine14 on reset_f32 with a Geyer law, equil_t on 0 rounds and on a
    # dt under the law's)
    with pytest.raises(AssertionError, match="Millard reset's option"):
        reset_launches(False, True, True, schedule=[[8, 0.1]], reset_f32=True)
    with pytest.raises(AssertionError, match="at least 1"):
        reset_launches(False, True, True, rounds=0)
    with pytest.raises(AssertionError, match="at least the law's"):
        reset_launches(True, True, True, schedule=[[8, 0.001]], dt_law=0.002)
    with pytest.raises(AssertionError, match="at least the law's"):
        reset_launches(True, True, True, schedule=[[8, float("inf")]])
    with pytest.raises(AssertionError, match="dt_law"):
        reset_launches(False, True, True, dt_law=float("inf"))
