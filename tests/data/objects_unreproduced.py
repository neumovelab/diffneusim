"""An object contact that the adjoint does not reproduce (tests/test_objects_unreproduced_gpu.py; run alone under compute-sanitizer
memcheck as well). M356C standing with a free sphere paired with the floor and every body geom under the impact law; the sphere on the floor beside the
right calcaneus, rolling toward it, in placements whose first substep couples it to the body (the engine's own coupled mask), and as many
placements out of reach. One taped control step, twice from the same state: as recorded, and with the sphere's recorded position moved
10 m along x in every substep of the planted worlds after the forward (the record's object block starts with each object's input q),
so the adjoint's collider no longer finds the contact at its slot. Prints one JSON line: the planted and coupled worlds, each run's
dropped worlds with their reasons, whether every gradient is finite, whether the worlds that were not planted have the same gradient
bits in both runs.
Usage: objects_unreproduced.py <n>"""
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

N = int(sys.argv[1])
R = 0.11
IMPACT = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0], impact=dict(speed=0.5, restitution=0.6, friction=0.7))
m = dn.Model.load(write_model(pathlib.Path(tempfile.mkdtemp()) / "M356C-SRC_sphere.dnmodel", "M356C-SRC",
                              [Object.sphere("sphere0", radius=R, mass=0.45, inertia="shell")],
                              [dict(object="sphere0", with_="floor", **IMPACT), dict(object="sphere0", with_="body", **IMPACT)]))
from diffneusim.engine import engine14  # noqa: E402  (after Model.load, which names the body's build: D16_BODY)

nqb, nvb = m.nq_body, m.nv_body
q0 = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
mon = dn.kinematics(m)
names = [b["name"] for b in mon.jm["bodies"]]
foot = max(i for i, x in enumerate(names) if x == "calcn_r")
pos, _, _ = mon._body_poses_subset_eager(torch.tensor(q0, dtype=torch.float32, device="cuda")[:, None], [foot], False)
c = pos[foot][:, 0].double().cpu().numpy()


def placements(k, seed):
    rs = np.random.default_rng(seed)
    dist, ang = rs.uniform(0.10, 0.30, k), rs.uniform(0.0, 2 * np.pi, k)
    u = np.stack([np.cos(ang), np.sin(ang), np.zeros(k)], 1)
    return np.stack([c[0] + dist * u[:, 0], c[1] + dist * u[:, 1], np.full(k, R)], 1), -2.0 * u


def data(p, lv):
    k = len(p)
    d = dn.Data(m, n=k)
    dn.reset(m, d, torch.tensor(q0, dtype=torch.float32, device="cuda").expand(k, -1).contiguous(),
             objects={"sphere0": dict(pos=torch.tensor(p, dtype=torch.float32, device="cuda"),
                                      linvel=torch.tensor(lv, dtype=torch.float32, device="cuda"))})
    return d


# the placements whose sphere is coupled in the first substep, by the engine's own step
p, lv = placements(8 * N, 5)
d = data(p, lv)
obj = dict(q=d.q[:, nqb:].reshape(-1, 1, 7).clone(), v=d.v[:, nvb:].reshape(-1, 1, 6).clone(), warm=d.warm[:, nvb:].reshape(-1, 1, 6).clone(),
           active=d.object_active, pk=d.object_pk, goff=d.object_goff, geoms=d.object_geoms)
o = d.engine.control_step(d.q[:, :nqb].contiguous(), d.v[:, :nvb].contiguous(), d.warm[:, :nvb].contiguous(), d.lce, d.act,
                          torch.zeros(len(p), m.nmus, device="cuda"), obj=obj)
c0 = ((o["coupled"][0] & 0x7FFFFFFF) != 0).cpu().numpy()
hit = np.nonzero(c0)[0][:N // 2]
far = np.nonzero(~c0)[0][:N - len(hit)]
sel = np.r_[hit, far]
p, lv = p[sel], lv[sel]
n = len(sel)
del d
words = engine14.tape_layout()["words"]   # the body's record; the object block follows it, object 0's input q first
planted = list(range(0, len(hit), 2))      # every other coupled world


def run(plant):
    d = data(p, lv)
    tape = dn.Tape(m, d, horizon=1, on_adjoint_flag="drop_world", max_dropped=10 ** 6)
    tape.reset()
    g = torch.Generator(device="cuda").manual_seed(3)
    u = (0.2 * torch.rand(n, m.nmus, generator=g, device="cuda")).requires_grad_(True)
    q, v = d.q.clone().requires_grad_(True), d.v.clone().requires_grad_(True)
    q1, v1, l1, a1, w1 = dn.diff.step(m, tape, q, v, d.lce, d.act, u, d.warm)
    cpl = ((d.engine.obj["crec"] & 0x7FFFFFFF) != 0).cpu().numpy()   # [nsub, n]
    if plant:
        rec = tape.window.rec[0]   # [nsub, n, words]
        for w in planted:
            for s in range(m.nsub):
                if cpl[s, w]:
                    rec[s, w, words + 0] += 10.0
    gq, gv, gu = torch.autograd.grad(q1.sum() + 0.5 * v1.sum(), (q, v, u))
    torch.cuda.synchronize()
    tape.reset()
    dropped = [dict(world=int(e["world"]), reason=int(e["reason"])) for e in tape.dropped]
    return [x.cpu() for x in (gq, gv, gu)], cpl.any(0), dropped


g0, cpl, drop0 = run(False)
g1, _, drop1 = run(True)
keep = [w for w in range(n) if w not in planted]
same = all(torch.equal(a[keep], b[keep]) for a, b in zip(g0, g1))
print(json.dumps(dict(n=n, coupled=[int(x) for x in np.nonzero(cpl)[0]], planted=planted, dropped_plain=drop0, dropped_planted=drop1,
                      finite=bool(all(torch.isfinite(x).all() for x in g0 + g1)), same_unplanted=same)), flush=True)
