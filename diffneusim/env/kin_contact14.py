"""Each foot's contact in the D16 engine's own law, from the pose alone (feat/d16-taskwalk step 3; C, 2026-11-09).

The D16 engine collides the floor (plane z = 0) with each floor pair's geom and keeps a contact iff its distance is below the pair's margin
(l2x14.cuh's COLLIDE stage: collide.h's colliders, MuJoCo's). A foot is DOWN when any of its floor-pair geoms (the law JSON's pairs with the
floor whose geom sits on calcn_<side> or toes_<side>) is within its pair's margin of the plane: exactly the engine's active contact set on that
foot, computed from the body poses with the colliders' own distances:
  sphere     p_z - r
  capsule    p_z - |a_z| h - r                    (a the capsule's axis, h its half-length; MuJoCo's two end contacts, the lower)
  ellipsoid  p_z - sqrt(sum_k (R[2,k] s_k)^2)      (the support point along -z, exact)
The body poses are the env's own FK (DnModelMonitor.body_poses_subset on the old chart's q): calcn_* / toes_* frames equal MuJoCo's on the law's
expanded XML to 1e-8 (gate_kin_contact14.py K0). Flat ground only (the floor geom at the origin, unrotated: asserted).
This replaces the old engine's contact force for the mirror's strike latch (DN_MIRROR_SYM: fz > 1 N on the old foot spheres); the latch
reads it through env._mirror_down. gap() grounds a reset pose on these geoms (env14's E0_ENV14_GROUND14). Torch, any device, no engine call."""
import json

import torch

GEOM_PLANE, GEOM_SPHERE, GEOM_CAPSULE, GEOM_ELLIPSOID = 0, 2, 3, 4


def foot_geoms(law, sides=("r", "l")):
    """{side: [dict(body=name, type, size, pos, quat, margin)]}: the floor pairs' geoms on calcn_<side> / toes_<side>, from the law JSON"""
    G, B = law["geoms"], law["bodies"]
    fl = G[0]
    assert fl["name"] == "floor" and fl["type"] == GEOM_PLANE and fl["pos"] == [0.0, 0.0, 0.0] and fl["quat"] == [1.0, 0.0, 0.0, 0.0], fl
    out = {s: [] for s in sides}
    for p in law["pairs"]:
        if 0 not in (p["g1"], p["g2"]):
            continue
        assert p["gap"] == 0.0, p
        g = G[p["g2"] if p["g1"] == 0 else p["g1"]]
        bn = B[g["body"]]["name"]
        for s in sides:
            if bn in (f"calcn_{s}", f"toes_{s}"):
                assert g["type"] in (GEOM_SPHERE, GEOM_CAPSULE, GEOM_ELLIPSOID), g
                out[s].append(dict(name=g["name"], body=bn, type=int(g["type"]), size=[float(x) for x in g["size"]],
                                   pos=[float(x) for x in g["pos"]], quat=[float(x) for x in g["quat"]], margin=float(p["margin"])))
    for s in sides:
        assert out[s], f"no floor pair on the {s} foot"
    return out


def _qmul(a, b):   # (4, ...) quaternions, w first
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def _rot_row2(q):   # the third row of R(q), (3, ...): world z of the body's x, y, z axes
    w, x, y, z = q
    return torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def _rotate_z(q, v):   # the world z of R(q) v, v (3,) constant
    r = _rot_row2(q)
    return r[0] * v[0] + r[1] * v[1] + r[2] * v[2]


def other_geoms(law, feet=("calcn_r", "toes_r", "calcn_l", "toes_l")):
    """{"o": [...]}: the floor pairs' geoms on every body but the feet (the N1-290 law: Full Body, femur_*, tibia_*, lumbar1 with the welded
    arms), in foot_geoms' form; TASKWALK_FALL_NONFOOT's contact set (11-13, the review)"""
    G, B = law["geoms"], law["bodies"]
    fl = G[0]
    assert fl["name"] == "floor" and fl["type"] == GEOM_PLANE and fl["pos"] == [0.0, 0.0, 0.0] and fl["quat"] == [1.0, 0.0, 0.0, 0.0], fl
    out = {"o": []}
    for p in law["pairs"]:
        if 0 not in (p["g1"], p["g2"]):
            continue
        assert p["gap"] == 0.0, p
        g = G[p["g2"] if p["g1"] == 0 else p["g1"]]
        bn = B[g["body"]]["name"]
        if bn not in feet:
            assert g["type"] in (GEOM_SPHERE, GEOM_CAPSULE, GEOM_ELLIPSOID), g
            # jname: the law body's joint, so the geom finds ITS link of a same-named dnmodel chain (tibia_r is 5 links there, the first a
            # 0.001 kg phantom; a name lookup lands on it: 11-13, the MuJoCo check of this set)
            out["o"].append(dict(name=g["name"], body=bn, jname=B[g["body"]]["joint_name"], type=int(g["type"]),
                                 size=[float(x) for x in g["size"]], pos=[float(x) for x in g["pos"]], quat=[float(x) for x in g["quat"]],
                                 margin=float(p["margin"])))
    assert out["o"], "no non-foot floor pair in the law"
    return out


class FootTouch14:
    """touch(q) -> (down_r, down_l) (n,) bool; lowest(q) -> {side: (G, n) each geom's distance minus its margin}. With geoms=other_geoms
    (TASKWALK_FALL_NONFOOT) the same colliders over the non-foot floor pairs: any_down(q) -> (n,) bool"""

    def __init__(self, law_path, monitor, device, dtype=torch.float32, geoms=None):
        law = json.load(open(law_path))
        self.geoms = foot_geoms(law) if geoms is None else geoms(law)
        jn = [b["name"] for b in monitor.jm["bodies"]]
        self.mon = monitor
        jb = monitor.jm["bodies"]
        def link(g):   # the foot geoms (unique names): the name; other_geoms: the link with the law body's name AND joint (asserted unique)
            if "jname" not in g:
                return jn.index(g["body"])
            c = [i for i, x in enumerate(jb) if x["name"] == g["body"] and x.get("joint_name") == g["jname"]]
            assert len(c) == 1, ("no unique dnmodel link for the law body", g["body"], g["jname"], c)
            return c[0]
        self.bodies = sorted({link(g) for s in self.geoms for g in self.geoms[s]})
        self.dev, self.dt = device, dtype
        self.tab = {}
        for s, gs in self.geoms.items():
            self.tab[s] = [(link(g), g["type"], torch.tensor(g["size"], dtype=dtype, device=device),
                            torch.tensor(g["pos"], dtype=dtype, device=device), torch.tensor(g["quat"], dtype=dtype, device=device)[:, None],
                            g["margin"]) for g in gs]
        self.n_calls = 0
        # TW1 K1 (11-10; the census: the per-geom loop below was ~764 kernel launches per control step, every step, in the mirror latch):
        # every geom of both sides in one stacked computation. The arithmetic per element is the loop's, in the same order (the same
        # products and sums, the constants as (G, 1) columns of the same float32 values instead of 0-d tensors), so lowest() equals
        # lowest_reference() bitwise (test_kin_batched.py, tw1_traj.py). One margin for every row (asserted), subtracted as the same
        # Python float.
        rows = [(s, *r) for s in self.tab for r in self.tab[s]]
        self.side_rows = {s: (sum(len(self.tab[x]) for x in list(self.tab)[:i]), len(self.tab[s])) for i, s in enumerate(self.tab)}
        margins = {r[6] for r in rows}
        assert len(margins) == 1, margins
        self.margin = margins.pop()
        self.row_body = [r[1] for r in rows]
        col = lambda k, i: torch.stack([r[k][i] if len(r[k]) > i else r[k][0] for r in rows])[:, None]   # noqa: E731  (G, 1)
        self.gp = [col(4, i) for i in range(3)]                                  # the geom's position in its body, per axis
        self.gq = [torch.stack([r[5][i, 0] for r in rows])[:, None] for i in range(4)]   # the geom's frame in its body (w, x, y, z)
        self.size = [col(3, i) for i in range(3)]
        types = [r[2] for r in rows]
        self.groups = {t: torch.tensor([i for i, x in enumerate(types) if x == t], device=device)
                       for t in (GEOM_SPHERE, GEOM_CAPSULE, GEOM_ELLIPSOID) if t in types}
        order = [i for t in self.groups for i in self.groups[t].tolist()]
        self.unperm = torch.tensor(sorted(range(len(order)), key=lambda j: order[j]), device=device)   # cat order -> row order

    def lowest(self, q, poses=None):
        """{side: (G, n)}: each foot geom's distance to the plane minus its pair's margin (< 0: the engine keeps the contact). poses = (pos,
        quat) dicts covering the foot bodies (TW1 K2: the reward's own FK of the same q, detached) skips this call's FK"""
        pos, quat = poses if poses is not None else self.mon.body_poses_subset(q, self.bodies, False)[:2]
        Q = [torch.stack([quat[b][k] for b in self.row_body]).to(self.dt) for k in range(4)]   # (G, n) each: w, x, y, z
        w, x, y, z = Q
        r0, r1, r2 = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)            # _rot_row2(qb)
        pz = torch.stack([pos[b][2] for b in self.row_body]).to(self.dt) + (r0 * self.gp[0] + r1 * self.gp[1] + r2 * self.gp[2])
        parts = []
        if GEOM_SPHERE in self.groups:
            i = self.groups[GEOM_SPHERE]
            parts.append(pz[i] - self.size[0][i])
        if GEOM_CAPSULE in self.groups or GEOM_ELLIPSOID in self.groups:
            bw, bx, by, bz = self.gq                                                               # _qmul(qb, gq)
            mw = w * bw - x * bx - y * by - z * bz
            mx = w * bx + x * bw + y * bz - z * by
            my = w * by - x * bz + y * bw + z * bx
            mz = w * bz + x * by - y * bx + z * bw
            g0, g1, g2 = 2 * (mx * mz - mw * my), 2 * (my * mz + mw * mx), 1 - 2 * (mx * mx + my * my)   # _rot_row2 of the product
            if GEOM_CAPSULE in self.groups:
                i = self.groups[GEOM_CAPSULE]
                parts.append(pz[i] - g2[i].abs() * self.size[1][i] - self.size[0][i])
            if GEOM_ELLIPSOID in self.groups:
                i = self.groups[GEOM_ELLIPSOID]
                parts.append(pz[i] - torch.sqrt((g0[i] * self.size[0][i]) ** 2 + (g1[i] * self.size[1][i]) ** 2
                                                + (g2[i] * self.size[2][i]) ** 2))
        d = torch.cat(parts)[self.unperm] - self.margin
        return {s: d[a:a + n] for s, (a, n) in self.side_rows.items()}

    def lowest_reference(self, q):
        """lowest()'s per-geom form (the original loop, kept as the reference lowest() is checked against bitwise)"""
        pos, quat, _ = self.mon.body_poses_subset(q, self.bodies, False)
        out = {}
        for s, rows in self.tab.items():
            d = []
            for b, t, size, gp, gq, margin in rows:
                qb = quat[b].to(self.dt)
                pz = pos[b][2].to(self.dt) + _rotate_z(qb, gp)    # the geom's centre, world z
                if t == GEOM_SPHERE:
                    dist = pz - size[0]
                else:
                    r2 = _rot_row2(_qmul(qb, gq.expand_as(qb)))   # the geom frame's third row: R[2, 0..2]
                    if t == GEOM_CAPSULE:                         # the axis is the geom's z: its world z component R[2, 2]
                        dist = pz - r2[2].abs() * size[1] - size[0]
                    else:
                        dist = pz - torch.sqrt((r2[0] * size[0]) ** 2 + (r2[1] * size[1]) ** 2 + (r2[2] * size[2]) ** 2)
                d.append(dist - margin)
            out[s] = torch.stack(d)
        return out

    def gap(self, q):
        """(n,): the lowest foot geom's distance to the plane (the margin added back): 0 = the lowest geom touches"""
        lo = self.lowest(q)
        m = {s: torch.tensor([r[5] for r in self.tab[s]], dtype=self.dt, device=self.dev)[:, None] for s in self.tab}
        return torch.minimum((lo["r"] + m["r"]).min(0).values, (lo["l"] + m["l"]).min(0).values)

    def touch(self, q, poses=None):
        self.n_calls += 1
        lo = self.lowest(q, poses)
        return (lo["r"] < 0).any(0), (lo["l"] < 0).any(0)

    def any_down(self, q, poses=None):
        """(n,) bool: any of this set's geoms within its pair's margin (other_geoms: a non-foot body on the floor)"""
        assert set(self.tab) == {"o"}, "any_down is the other_geoms set's"
        return (self.lowest(q, poses)["o"] < 0).any(0)
