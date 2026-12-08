"""The hips' range spring past its bound on the CPU engine (core/cpu_engine: the GPU engine's own kernels on the host), the two laws of
X14_ROM_KNEE: "legacy" (the default) and "refsafe". The state is the body's own keyframe (models/*_qk.txt), lifted off the floor and at
rest, with the right hip's rotation angle turned past its bound; no reference clip.
    python -m pytest tests/test_rom_knee.py -q      (builds the CPU engine twice on first use: a C++ compiler and bash)

The legacy spring a exp(x / w) is evaluated explicitly at the 2 ms substep; past about 0.45 rad its step is unstable and the world
diverges within a control step, which the step check (engine/divergence.py) flags. The refsafe spring is linear past the knee where its
step reaches omega h = 1/2 (0.287 rad, diffneusim.rom.tolerance): the same state stays bounded, and a state whose hips stay inside the
knee steps bit for bit as under the legacy law."""
import json
import math
import pathlib
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from diffneusim import rom  # noqa: E402
from diffneusim.engine import cpu14, cpu_lib, divergence  # noqa: E402
from diffneusim.model import body_info  # noqa: E402

BODY = "M356C-SRC"
NO_VARINIT = False   # the CPU engine's build without -ftrivial-auto-var-init (a GCC < 12 host; cpu_lib.build's no_varinit)
STEPS = 20


@pytest.fixture(scope="module")
def engines():
    info = body_info(BODY)
    tag, case = info["tag"], str(info["case"])
    libs = {k: cpu_lib.build(tag, flags=["-DD16_X14_MILLARD"] + f, no_varinit=NO_VARINIT)
            for k, f in (("legacy", []), ("refsafe", ["-DD16_ROM_KNEE_REFSAFE"]))}
    assert libs["legacy"] != libs["refsafe"]
    law = sorted((info["model"].parent / "derived").glob(f"d16_soft_law_{tag.split('_')[0]}*_{tag.partition('_')[2]}.json"))
    assert len(law) == 1, law
    R = rom.roms(json.loads(law[0].read_text()))
    qk = torch.tensor(np.loadtxt(info["model"].with_name(info["model"].stem + "_qk.txt")), dtype=torch.float64)[None]
    return libs, case, R, qk


def hip_past(R, qk, x):
    q = qk.clone()
    q[0, 2] += 0.5                                                      # off the floor: the hip spring alone
    r = R[0]
    th = rom.angles(q[:, r["qadr"]:r["qadr"] + 4])
    th[:, 2] = r["hi"][2] + x                                           # the right hip's rotation x rad past its upper bound
    q[:, r["qadr"]:r["qadr"] + 4] = rom._quat(th)
    assert abs(float(rom.excess(R, q)[0]) - x) < 1e-9
    return q


def run(lib, case, q, prec, steps=STEPS):
    """steps control steps at a constant low excitation from fibres at their equilibrium (cpu14's Millard reset); the final state"""
    E = cpu14.CpuEngine14(1, torch.float64 if prec == 1 else torch.float32, case, lib)
    dt = E.dt
    q = q.to(dt)
    v, w = torch.zeros(1, E.E.nv, dtype=dt), torch.zeros(1, E.E.nv, dtype=dt)
    a = torch.full((1, E.E.nm), 0.05, dtype=dt)
    lce = E.equil_lce(q, torch.as_tensor(E.case["lopt"], dtype=dt)[None].clone(), a, torch.ones(1, dtype=torch.bool))
    with torch.no_grad():
        o = E.control_step(q, v, w, lce, a, a)
        for _ in range(steps - 1):
            o = E.control_step(o["qpos"], o["qvel"], o["warm"], o["lce"], o["a"], a)
    return o


@pytest.mark.parametrize("prec", [0, 1])
def test_legacy_diverges_far_past_the_bound(engines, prec):
    libs, case, R, qk = engines
    o = run(libs["legacy"], case, hip_past(R, qk, 0.6), prec)
    assert not bool(divergence.ok(o["qpos"], o["qvel"], o["lce"], o["a"])[0])   # the step check flags it


@pytest.mark.parametrize("prec", [0, 1])
def test_refsafe_stays_bounded_far_past_the_bound(engines, prec):
    libs, case, R, qk = engines
    for x in (0.45, 0.6, 1.0):
        o = run(libs["refsafe"], case, hip_past(R, qk, x), prec)
        assert bool(divergence.ok(o["qpos"], o["qvel"], o["lce"], o["a"])[0]), x
        assert float(o["qvel"].abs().max()) < 50.0, (x, float(o["qvel"].abs().max()))   # a falling body's speeds, not a blow-up


@pytest.mark.parametrize("prec", [0, 1])
def test_refsafe_is_the_legacy_law_inside_the_knee(engines, prec):
    libs, case, R, qk = engines
    assert rom.tolerance(R, divergence.H) > 0.25
    q = hip_past(R, qk, 0.2)                                            # past the bound, inside the knee for the whole run
    a, b = run(libs["legacy"], case, q, prec), run(libs["refsafe"], case, q, prec)
    for k in ("qpos", "qvel", "warm", "lce", "a"):
        assert torch.equal(a[k], b[k]), k
