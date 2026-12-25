"""The impact phase's outcome must not depend on where a contact begins inside the substep (the impact phase runs at each substep's start on the
contacts penetrated then; core/soft/gpu/objx14.cuh obj_impact).

A sphere is fired at M356C-SRC's standing keyframe at 5, 10 and 15 m/s from 8 start distances spread over one substep's travel (v h),
so the contact begins at 8 phases of the substep. Every other input is the same, and the outgoing sphere velocity and the impulse on it
are compared across the 8 phases at each speed:
  - two-shape case: horizontally into lumbar1's two overlapping front ellipsoids, where mm2 lies a few millimetres ahead of mm3 along
    the path with its normal about 20 degrees apart. A sphere reaching mm2 first and reversing there never reaches mm3; whether mm3 is
    already penetrated when the impact fires must not decide the outcome.
  - angled capsule end cap: the body lifted 0.5 m clear of the floor, horizontally into toes_r's capsule sh25 (its axis about 39 degrees
    off y), which the sphere meets on the front end cap off its axis: the contact's normal is the cap's at the penetrated point, so it
    must not change with how deep the sphere is when the impact fires.
  - one-shape control: dropped vertically onto mm3's crown, which only mm3 can touch, on its pole; the same sweep, which must pass on
    any build (the harness itself).
Pass: at each speed, every phase's outgoing velocity within 1 % of the incoming speed of the phases' mean (gravity over one substep
moves the approach speed by at most g h = 0.02 m/s, 0.4 % at 5 m/s), and the impulse's magnitude within 1 % of its mean.

    python -m pytest tests/test_impact_phase_gpu.py -q      (needs a CUDA GPU and the objects build for the model's impact option)
"""
import json
import pathlib
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim.objects import Object, write_model  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
BODY = "M356C-SRC"
R = 0.11
IMPACT = dict(law="impact", friction=0.725, solref=[-9000.0, -1000.0], solreffriction=[-1.0, -350.0],
          impact=dict(speed=0.5, restitution=0.65, friction=0.725))
SPEEDS = (5.0, 10.0, 15.0)
PHASES = 8
TOL = 0.01                    # of the incoming speed
# one sweep cap with a prebuilt objects build (every impact here converges in a few sweeps), and the eager kinematics (no compiled FK build)
OPTION = dict(impact_iterations=8000, fk_compile=False, twist_compile=False)


def _model(tmp_path):
    objs = [Object.sphere("sphere0", radius=R, mass=0.45, inertia="shell")]
    pairs = [dict(object="sphere0", with_="floor", **IMPACT), dict(object="sphere0", with_="body", **IMPACT)]
    return write_model(tmp_path / "phase.dnmodel", BODY, objs, pairs, option=OPTION)


def _quat_to_mat(q):
    """(..., 4) w first -> (..., 3, 3)"""
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def _geom_centre(m, mon, q, name):
    """(n, 3) world centre and (3,) size of the named body geom at body states q (n, nq_body)"""
    law = json.loads(pathlib.Path(m.law_path).read_text(encoding="utf-8"))
    g = [x for x in law["geoms"] if x.get("name") == name][0]
    b = law["bodies"][int(g["body"])]
    link = [i for i, x in enumerate(mon.jm["bodies"]) if x["name"] == b["name"] and x.get("joint_name") == b.get("joint_name")][0]
    with torch.no_grad():
        pos, quat, _ = mon._body_poses_subset_eager(q.t().contiguous(), [link], False)
        rot = _quat_to_mat(quat[link].t())
        c = pos[link].t() + torch.einsum("nab,b->na", rot, torch.tensor(g["pos"], dtype=q.dtype, device=q.device))
    return c, [float(s) for s in g["size"]]


def _sweep(m, direction, start_fn, lift=0.0):
    """outgoing sphere velocity (n, 3) and impulse magnitude (n,) for SPEEDS x PHASES shots along `direction` (unit, the sphere's
    travel), start_fn(gap) the start centre for a surface gap; the gap runs over one substep's travel from 0.03 m; lift: the root
    raised (m) above the keyframe, a body clear of the floor"""
    import diffneusim as dn
    h = m.timestep
    shots = [(v, 0.03 + j * v * h / PHASES) for v in SPEEDS for j in range(PHASES)]
    n = len(shots)
    d = dn.Data(m, n=n, object_contact=True)
    q0 = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
    qb = torch.tensor(q0, dtype=torch.float32, device="cuda").expand(n, -1).contiguous()
    qb[:, 2] += lift
    pos = torch.stack([start_fn(g) for _, g in shots])
    vel = torch.stack([v * direction for v, _ in shots])
    dn.reset(m, d, qb, objects={"sphere0": dict(pos=pos, linvel=vel)})
    u = torch.full((n, m.nmus), 0.1, device="cuda")
    imp = torch.zeros(n, 3, device="cuda")
    for _ in range(3):           # contact within step 1 or 2 at every gap here; step 3 is free flight after the reversal
        dn.step(m, d, u)                 # refuses a diverged world (allow_diverged False)
        imp += d.object_contact[:, 0].sum(1)[:, :3]
    assert float(d.object_contact[:, 0, :, 3].abs().max()) == 0.0, "the sphere still touches the body in the last step"
    return shots, d.v[:, m.nv_body:m.nv_body + 3].clone(), imp.norm(dim=1)


def _spread(shots, vout, imp):
    """{speed: (largest |v_out - mean| / v, largest |imp - mean| / mean)} over the phases"""
    out = {}
    for v in SPEEDS:
        idx = [i for i, (s, _) in enumerate(shots) if s == v]
        vo, im = vout[idx], imp[idx]
        out[v] = (float((vo - vo.mean(0)).norm(dim=1).max()) / v, float((im - im.mean()).abs().max() / im.mean()))
    return out


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    import diffneusim as dn
    m = dn.Model.load(str(_model(tmp_path_factory.mktemp("phase"))))
    mon = dn.kinematics(m)
    q0 = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
    qk = torch.tensor(q0, dtype=torch.float32, device="cuda")[None]
    return m, mon, qk


def test_one_shape_crown_is_phase_independent(scene):
    m, mon, qk = scene
    c, size = _geom_centre(m, mon, qk, "mm3")
    down = torch.tensor([0.0, 0.0, -1.0], device="cuda")
    shots, vout, imp = _sweep(m, down, lambda g: c[0] + torch.tensor([0.0, 0.0, size[2] + R + g], device="cuda"))
    for v, (sv, si) in _spread(shots, vout, imp).items():
        assert sv <= TOL and si <= TOL, f"{v} m/s onto mm3's crown alone: outgoing velocity spread {sv:.4f}, impulse spread {si:.4f}"


def test_angled_capsule_end_cap_is_phase_independent(scene):
    m, mon, qk = scene
    lift = 0.5
    ql = qk.clone()
    ql[:, 2] += lift
    c, size = _geom_centre(m, mon, ql, "sh25")
    back = torch.tensor([-1.0, 0.0, 0.0], device="cuda")
    shots, vout, imp = _sweep(m, back, lambda g: c[0] + torch.tensor([size[0] + R + g, 0.0, 0.0], device="cuda"), lift=lift)
    bad = {v: s for v, s in _spread(shots, vout, imp).items() if s[0] > TOL or s[1] > TOL}
    assert not bad, ("into toes_r's capsule sh25's angled end cap at 8 phases of one substep, the outcome depends on the phase: "
                     + "; ".join(f"{v} m/s outgoing velocity spread {s[0]:.4f}, impulse spread {s[1]:.4f}" for v, s in bad.items()))


def test_two_shapes_front_is_phase_independent(scene):
    m, mon, qk = scene
    c, size = _geom_centre(m, mon, qk, "mm3")
    back = torch.tensor([-1.0, 0.0, 0.0], device="cuda")
    shots, vout, imp = _sweep(m, back, lambda g: c[0] + torch.tensor([size[0] + R + g, 0.0, 0.0], device="cuda"))
    bad = {v: s for v, s in _spread(shots, vout, imp).items() if s[0] > TOL or s[1] > TOL}
    assert not bad, ("into lumbar1's mm2 / mm3 front at 8 phases of one substep, the outcome depends on the phase: "
                     + "; ".join(f"{v} m/s outgoing velocity spread {s[0]:.4f}, impulse spread {s[1]:.4f}" for v, s in bad.items()))
