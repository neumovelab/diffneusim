"""The opt-in contact output (Data(m, n, object_contact=True): core/soft/gpu/objx14.cuh kCfW) for tests/test_object_contact_gpu.py, in a
fresh process per capacity: M356C standing with a free sphere paired with the floor and every body geom under the impact law, in two sets of placements:
  - air: the sphere at least 0.35 m above the floor near a body part, its surface 0 to 3 cm from the nearest body geom at the start pose
    (capsules: the segment distance; ellipsoids: the outside nearest-point solve, collide14's formula) and its centre outside every
    ellipsoid, moving at 4 m/s toward that geom's nearest point (no floor contact; the impact law's impact fires on the approach), kept where the
    engine couples it to the body in a substep of the first control step
  - floor: the sphere on the floor beside the right calcaneus, rolling toward it at 2 m/s (tests/data/objects_unreproduced.py's), its
    surface clear of every right-side body geom at the start pose and farther from every other body geom than it rolls in a control
    step plus 1 cm (so the first control step reaches right-side bodies only), kept where the engine couples it in the first control
    step
  (collide14's sphere_ellipsoid refuses a centre inside an ellipsoid: its nearest-point solve and normal are the outside case's)
For each dtype (float32, float64), from the same reset, prints in one JSON line:
  - same_step / same_taped: the state after three control steps of dn.step / of dn.diff.step in one taped window, bit for bit with the
    output on and off
  - taped_out: diff.step's output bit for bit dn.step's on the first step (when their states are)
  - air: per world, the summed impulse over the bodies against the sphere's momentum change less gravity's impulse over the step
    (m (v1 - v0) - m g T), whether the world's every Newton solve stopped on a test, and the engine flags
  - per world, the bodies with a nonzero impulse (names), the largest and the last substep normal force per body
  - cpu (float64 only): the CPU engine's output (diffneusim.engine.x14cpu, the same kernels on the host) against the GPU's
Usage: object_contact.py <nconmax> <njmax> <no_varinit 0|1>"""
import json
import pathlib
import sys
import tempfile

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import diffneusim as dn  # noqa: E402
from diffneusim.objects import Object, write_model  # noqa: E402

NC, NR, NO_VARINIT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1"
R, MASS, N = 0.11, 0.45, 48
IMPACT = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0], impact=dict(speed=0.5, restitution=0.6, friction=0.7))
opt = None if (NC, NR) == (64, 255) else {"nconmax": NC, "njmax": NR}
m = dn.Model.load(write_model(pathlib.Path(tempfile.mkdtemp()) / "M356C-SRC_sphere.dnmodel", "M356C-SRC",
                              [Object.sphere("sphere0", radius=R, mass=MASS, inertia="shell")],
                              [dict(object="sphere0", with_="floor", **IMPACT), dict(object="sphere0", with_="body", **IMPACT)], option=opt))
from diffneusim.engine import engine14  # noqa: E402  (after Model.load, which names the body's build)

assert tuple(engine14.CAPACITY) == (NC, NR), engine14.CAPACITY
nqb, nvb = m.nq_body, m.nv_body
q0 = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
mon = dn.kinematics(m)
names = [b["name"] for b in mon.jm["bodies"]]
LAW = json.loads(pathlib.Path(m.law_path).read_text())


def _mat(q):
    w, x, y, z = (np.asarray(q, float) / np.linalg.norm(q)).tolist()
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _geoms():
    """every body capsule and ellipsoid of the law at the start pose: (type, centre, rotation, size, body name), its body found in the
    kinematics by its name and joint"""
    jb = mon.jm["bodies"]
    picks = []
    for g in LAW["geoms"]:
        if g["body"] <= 0 or g["type"] not in (3, 4):   # (mjGEOM_CAPSULE, mjGEOM_ELLIPSOID)
            continue
        b = LAW["bodies"][g["body"]]
        c = [i for i, x in enumerate(jb) if x["name"] == b["name"] and x.get("joint_name") == b["joint_name"]]
        assert len(c) == 1, (b["name"], b["joint_name"], c)
        picks.append((c[0], g, b["name"]))
    pos, quat, _ = mon._body_poses_subset_eager(torch.tensor(q0, dtype=torch.float32, device="cuda")[:, None],
                                                sorted({k for k, _, _ in picks}), False)
    out = []
    for k, g, bn in picks:
        x, R = pos[k][:, 0].double().cpu().numpy(), _mat(quat[k][:, 0].double().cpu().numpy())
        out.append((g["type"], x + R @ np.asarray(g["pos"], float), R @ _mat(g["quat"]), np.asarray(g["size"][:3], float), bn))
    return out


GEOMS = _geoms()


def gap(p, right=None):
    """(the sphere's surface to the nearest body geom, the unit direction to that geom's nearest point, the centre outside every
    ellipsoid) at the start pose, over every body geom (right None), the right-side bodies' only (True: names ending in _r) or the
    others' only (False)"""
    best, toward, out = np.inf, None, True
    for t, c, Rg, a, bn in GEOMS:
        if right is not None and bn.endswith("_r") != right:
            continue
        x = Rg.T @ (p - c)
        if t == 3:   # a capsule: radius a[0], half-length a[1] along its z
            y = np.array([0.0, 0.0, float(np.clip(x[2], -a[1], a[1]))])
            d = float(np.linalg.norm(x - y)) - a[0]
        elif float(np.sum((x / a) ** 2)) <= 1.0:
            out, d, y = False, -1.0, x
        else:        # the nearest point of an ellipsoid, as collide14 solves it
            s_ = 0.0
            for _ in range(64):
                q = a * x / (a * a + s_)
                s_ -= (float(np.sum(q * q)) - 1.0) / float(np.sum(-2.0 * q * q / (a * a + s_)))
            y = a * a * x / (a * a + s_)
            d = float(np.linalg.norm(y - x))
        if d < best:
            best, toward = d, Rg @ ((y - x) / max(float(np.linalg.norm(y - x)), 1e-12))
    return best - R, toward, out


def body_pos(name):
    i = max(j for j, x in enumerate(names) if x == name)
    pos, _, _ = mon._body_poses_subset_eager(torch.tensor(q0, dtype=torch.float32, device="cuda")[:, None], [i], False)
    return pos[i][:, 0].double().cpu().numpy()


def air(k, seed):
    rs = np.random.default_rng(seed)
    tg = [body_pos(x) for x in ("torso", "femur_r", "femur_l", "humerus_r", "humerus_l", "head") if x in names]
    out_p, out_v = [], []
    while len(out_p) < k:
        c = tg[rs.integers(len(tg))]
        u = rs.normal(size=3)
        u /= np.linalg.norm(u)
        p = c + rs.uniform(0.08, 0.40) * u
        if p[2] < 0.35 + R:
            continue
        g, toward, out = gap(p)
        if not (out and 0.0 < g < 0.03):
            continue
        out_p.append(p)
        out_v.append(4.0 * toward)
    return np.array(out_p), np.array(out_v)


def floor(k, seed):
    c = body_pos("calcn_r")
    rs = np.random.default_rng(seed)
    dist, ang = rs.uniform(0.10, 0.30, k), rs.uniform(0.0, 2 * np.pi, k)
    u = np.stack([np.cos(ang), np.sin(ang), np.zeros(k)], 1)
    p = np.stack([c[0] + dist * u[:, 0], c[1] + dist * u[:, 1], np.full(k, R)], 1)
    reach = 2.0 * m.timestep * m.nsub + 0.01   # the roll over one control step at 2 m/s, plus 1 cm
    keep = np.array([gap(x, True)[0] > 0.0 and gap(x, False)[0] > reach for x in p])
    return p[keep], -2.0 * u[keep]


def data(p, lv, dtype, contact):
    assert len(p) > 0, "object_contact.data: empty placement set"
    d = dn.Data(m, n=len(p), dtype=dtype, object_contact=contact)
    dn.reset(m, d, torch.tensor(q0, dtype=dtype, device="cuda").expand(len(p), -1).contiguous(),
             objects={"sphere0": dict(pos=torch.tensor(p, dtype=dtype, device="cuda"), linvel=torch.tensor(lv, dtype=dtype, device="cuda"))})
    return d


def coupled_first(p, lv):
    """the placements whose sphere the first control step couples to the body in one of its substeps (soft coupling or impact,
    objx14.cuh kImpBody, float32)"""
    assert len(p) > 0, "object_contact.coupled_first: empty candidate set"
    d = data(p, lv, torch.float32, False)
    dn.step(m, d, torch.zeros(len(p), m.nmus, device="cuda"), allow_diverged=True)
    return (d.object_coupled != 0).any(0).cpu().numpy()


sets = {}
for name, fn, seed in (("air", air, 7), ("floor", floor, 5)):
    p, lv = fn(4 * N if name == "air" else 64 * N, seed)
    assert len(p) > 0, f"{name}: placement generator produced 0 candidates"
    sel = np.nonzero(coupled_first(p, lv))[0][:N]
    assert len(sel) > 0, f"{name}: coupled_first selected 0 of {len(p)} candidates"
    sets[name] = (p[sel], lv[sel])
g = torch.Generator(device="cuda").manual_seed(3)
U = [0.2 * torch.rand(N, m.nmus, generator=g, device="cuda", dtype=torch.float64) for _ in range(3)]
STATE = ("q", "v", "warm", "lce", "act")


def run_step(p, lv, dtype, contact):
    d = data(p, lv, dtype, contact)
    v0 = d.v[:, nvb:nvb + 3].double().cpu().numpy()
    outs, flags, caps = [], [], []
    for s in range(3):
        st, fl = dn.step(m, d, U[s][:len(p)].to(dtype), allow_diverged=True)
        flags.append(fl.cpu().numpy())
        caps.append((st[:, :, 5] > 0).any(1).cpu().numpy())
        if contact:
            outs.append(d.object_contact.double().cpu().numpy().copy())
        if s == 0:
            v1 = d.v[:, nvb:nvb + 3].double().cpu().numpy()
    return d, [getattr(d, k).clone() for k in STATE] + [d.object_coupled.clone()], outs, v0, v1, flags, caps


def run_taped(p, lv, dtype, contact):
    d = data(p, lv, dtype, contact)
    tape = dn.Tape(m, d, horizon=3, allow_diverged=True, on_adjoint_flag="drop_world", max_dropped=10 ** 6)
    tape.reset()
    q, v, lce, a, w = d.q, d.v, d.lce, d.act, d.warm
    outs = []
    with torch.no_grad():
        for s in range(3):
            q, v, lce, a, w = dn.diff.step(m, tape, q, v, lce, a, U[s][:len(p)].to(dtype), w)
            if contact:
                outs.append(d.object_contact.double().cpu().numpy().copy())
    tape.reset()
    return [x.clone() for x in (q, v, w, lce, a)], outs


def cpu_out(p, lv):
    """the CPU engine's float64 output of the first control step, from the same reset"""
    from diffneusim.engine import cpu_lib, x14cpu
    from diffneusim.model import body_info
    info = body_info("M356C-SRC")
    capf = [] if (NC, NR) == (64, 255) else ["-DD16_X14_CAP_EXT", f"-DD16_X14_NC={NC}", f"-DD16_X14_NR={NR}"]
    lib = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD", "-DD16_X14_OBJ=1"] + capf, no_varinit=NO_VARINIT)
    E = x14cpu.X14Cpu(lib, str(info["case"]), 1)
    d = data(p, lv, torch.float64, False)
    n = len(p)
    c = lambda x: x.double().cpu().numpy()  # noqa: E731
    r = E.step_obj(c(d.q[:, :nqb]), c(d.v[:, :nvb]), c(d.warm[:, :nvb]), c(d.lce), c(d.act), c(U[0][:n]),
                   c(d.q[:, nqb:]).reshape(n, 1, 7), c(d.v[:, nvb:]).reshape(n, 1, 6), c(d.warm[:, nvb:]).reshape(n, 1, 6),
                   d.object_active.cpu().numpy(), c(d.object_pk), d.object_goff.cpu().numpy(), d.object_geoms.cpu().numpy(), contact=True)
    return r[5], r[3]


res = dict(capacity=[NC, NR], body_names=list(m.body_names), gravity=list(m.gravity), T=m.timestep * m.nsub, mass=MASS, n=N,
           sets={k: len(v[0]) for k, v in sets.items()}, geoms=len(GEOMS))
for dtype in (torch.float32, torch.float64):
    dn_ = "f64" if dtype == torch.float64 else "f32"
    for name, (p, lv) in sets.items():
        _, s_off, _, _, _, _, _ = run_step(p, lv, dtype, False)
        d_on, s_on, outs, v0, v1, flags, caps = run_step(p, lv, dtype, True)
        t_off, _ = run_taped(p, lv, dtype, False)
        t_on, touts = run_taped(p, lv, dtype, True)
        r = dict(same_step=all(torch.equal(a, b) for a, b in zip(s_off, s_on)), same_taped=all(torch.equal(a, b) for a, b in zip(t_off, t_on)),
                 taped_state=all(torch.equal(a, b) for a, b in zip(t_on, s_on[:5])), taped_out=bool(np.array_equal(touts[0], outs[0])),
                 taped_out_all=all(np.array_equal(a, b) for a, b in zip(touts, outs)))
        o = outs[0][:, 0]   # [n, nbody, 5], the first control step
        imp = o[:, :, :3].sum(1)
        exp = MASS * (v1 - v0) - MASS * np.asarray(m.gravity) * res["T"]
        ok = ~caps[0] & ((flags[0] & 1) == 0)   # every solve stopped on a test, no overflow (a held world keeps its state)
        r["air"] = dict(imp=imp.tolist(), exp=exp.tolist(), solved=ok.tolist(), flags=[int(x) for x in flags[0]])
        nz = [[int(b) for b in np.nonzero(np.abs(o[w, :, :3]).sum(1) > 0)[0]] for w in range(len(p))]
        r["bodies"] = [[m.body_names[b] for b in x] for x in nz]
        r["world_body"] = bool(np.abs(o[:, 0]).sum() == 0)
        r["peak"] = [[float(o[w, b, 3]) for b in x] for w, x in enumerate(nz)]
        r["last"] = [[float(o[w, b, 4]) for b in x] for w, x in enumerate(nz)]
        r["normal_imp"] = [[float(np.abs(o[w, b, :3]).max()) for b in x] for w, x in enumerate(nz)]
        r["zero_where_none"] = bool(all(np.abs(o[w][np.setdiff1d(np.arange(o.shape[1]), x)]).sum() == 0 for w, x in enumerate(nz)))
        r["ordered"] = bool((o[:, :, 4] <= o[:, :, 3]).all() and (o[:, :, 4] >= 0).all())
        r["steps_nonzero"] = [int((np.abs(x[:, 0, :, :3]).sum((1, 2)) > 0).sum()) for x in outs]
        if dtype == torch.float64:
            cf, cst = cpu_out(p, lv)
            ccap = (cst[:, 0, :, 5] > 0).any(1)
            good = ok & ~ccap
            den = np.maximum(np.abs(outs[0][:, 0]).max((1, 2)), 1e-12)
            r["cpu"] = dict(rel=(np.abs(cf[:, 0] - outs[0][:, 0]).max((1, 2)) / den).tolist(), solved=good.tolist())
        res[f"{name}_{dn_}"] = r
print("RESULT " + json.dumps(res), flush=True)
