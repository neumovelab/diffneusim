"""The ball joints' range of motion as the engine reads it (diffneusim.rom) and the reset's range check (api.reset). Built from the
bodies' own keyframes (models/*_qk.txt), with a hip turned past its rotation bound; no reference clip.
    python -m pytest tests/test_rom.py -q      (the reset test skips without CUDA)

The hazard: the engine bounds a ball joint by an explicit exponential spring; a state far past a bound diverges in its first control
step (the keyframe with a hip 0.6 rad past its rotation bound reached 8e11 rad/s). The reset refuses a pose past rom.tolerance unless told otherwise."""
import json
import math
import pathlib
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from diffneusim import rom  # noqa: E402
from diffneusim._paths import ROOT  # noqa: E402
from diffneusim.model import bodies, body_info  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
H = 0.002   # every shipped law's substep (opt.timestep); checked below


def law(body):
    """the body's law JSON, found as engine/d16_body.py finds it for its build tag"""
    tag = body_info(body)["tag"]
    h, _, variant = tag.partition("_")
    p = sorted((ROOT / "models" / "derived").glob(f"d16_soft_law_{h}*{'_' + variant if variant else ''}.json"))
    if not variant:
        p = [x for x in p if "_mmfloor" not in x.name]
    assert len(p) == 1, p
    return json.loads(p[0].read_text())


def keyframe(body):
    m = body_info(body)["model"]
    return torch.tensor(np.loadtxt(m.with_name(m.stem + "_qk.txt")), dtype=torch.float64)[None]


MUSCLE_BODIES = [b for b in bodies() if body_info(b).get("tag")]
KEYFRAMED = [b for b in MUSCLE_BODIES if (lambda m: m.with_name(m.stem + "_qk.txt").exists())(body_info(b)["model"])]


def turned(q, R, ball, axis, x):
    """q with ball `ball`'s angle `axis` set x rad past its upper bound (the other two angles kept)"""
    q = q.clone()
    r = R[ball]
    th = rom.angles(q[:, r["qadr"]:r["qadr"] + 4])
    th[:, axis] = r["hi"][axis] + x
    q[:, r["qadr"]:r["qadr"] + 4] = rom._quat(th)
    return q


def test_every_body_has_two_hips_and_the_engine_substep():
    for b in MUSCLE_BODIES:
        L = law(b)
        assert L["opt"]["timestep"] == H and len(rom.roms(L)) == 2, b


@pytest.mark.parametrize("body", KEYFRAMED)
def test_keyframe_is_inside_the_ranges(body):
    R = rom.roms(law(body))
    assert float(rom.excess(R, keyframe(body))[0]) == 0.0


def test_angles_round_trip():
    th = torch.tensor([[0.3, -0.4, 0.5], [-0.5, 0.8, -0.6], [2.0, 0.1, 0.69]], dtype=torch.float64)
    assert torch.allclose(rom.angles(rom._quat(th)), th, atol=1e-12)


@pytest.mark.parametrize("ball,axis", [(0, 0), (0, 1), (0, 2), (1, 2)])
def test_excess_is_the_move_past_the_bound(ball, axis):
    R = rom.roms(law("M356C-SRC"))
    q = keyframe("M356C-SRC")
    for x in (0.05, 0.3, 0.6):
        assert abs(float(rom.excess(R, turned(q, R, ball, axis, x))[0]) - x) < 1e-9


def test_project_moves_only_the_balls_past_a_bound():
    R = rom.roms(law("M356C-SRC"))
    k = keyframe("M356C-SRC")
    q = torch.cat([k, turned(k, R, 0, 2, 0.6), turned(k, R, 1, 1, 0.2)]).to(torch.float32)
    p = rom.project(R, q)
    assert torch.equal(p[0], q[0])                                         # inside every range: the same bits
    assert float(rom.excess(R, p).max()) < 1e-6
    balls = [i for r in R for i in range(r["qadr"], r["qadr"] + 4)]
    rest = [i for i in range(q.shape[1]) if i not in balls]
    assert torch.equal(p[:, rest], q[:, rest])                             # nothing but the balls' quaternions moves
    assert torch.equal(p[1, R[1]["qadr"]:R[1]["qadr"] + 4], q[1, R[1]["qadr"]:R[1]["qadr"] + 4])   # world 1's other hip is inside
    th = rom.angles(p[1:2, R[0]["qadr"]:R[0]["qadr"] + 4].double())[0]
    assert abs(float(th[2]) - R[0]["hi"][2]) < 1e-6                        # turned back onto the bound it was past


def test_tolerance_is_the_springs_refsafe_bound():
    for b in MUSCLE_BODIES:
        R = rom.roms(law(b))
        x = rom.tolerance(R, H)
        for r in R:   # at x, the spring's stiffness k = (a / w) exp(x / w) gives omega h <= 1/2 (equality for the stiffest ball)
            assert (r["a"] / r["w"]) * math.exp(x / r["w"]) * r["iw"] * H * H <= 0.25 + 1e-12, b
        assert 0.25 < x < 0.3, (b, x)   # 0.287 rad for every shipped body (the spring's a, w and the femur's invweight0 agree)


@gpu
def test_reset_refuses_a_hip_past_its_range():
    import diffneusim as dn
    m = dn.Model.load("M290C-SRC")   # test_checks.py's body: the engine holds one muscle body per process, and pytest runs the files in one
    d = dn.Data(m, n=2)
    k = keyframe("M290C-SRC").to(torch.float32)
    tol = m.rom_tolerance
    q = torch.cat([k, turned(k.double(), m.roms, 0, 2, tol + 0.05).float()]).cuda()
    with pytest.raises(AssertionError, match="past its angle range"):
        dn.reset(m, d, q)
    assert d.rom_excess == []
    dn.reset(m, d, q, allow_rom_excess=True)                               # the opt-out sets it as given and records it
    assert len(d.rom_excess) == 1 and d.rom_excess[0]["worlds"] == 1 and abs(d.rom_excess[0]["max_excess"] - (tol + 0.05)) < 1e-4
    dn.reset(m, d, dn.project_rom(m, q))                                   # projected: accepted
    assert len(d.rom_excess) == 1
    qin = torch.cat([k, turned(k.double(), m.roms, 0, 2, tol - 0.05).float()]).cuda()
    dn.reset(m, d, qin)                                                    # past the bound, within the tolerance: accepted
