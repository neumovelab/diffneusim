"""The model's sensors (diffneusim.sensors) in torch, from the body's generated tables (the build's own: core/soft/gpu/generated): the
tests' reference, in float64 for the truth and in float32 for today's eager arithmetic of the same quantities; differentiable by
autograd (q's quaternions through their normalization, as the kernels read them). The forward kinematics restates kernel P's
(kp14.cuh local_body / down_body: a free root, balls and coupled hinges at body origins), the twists as MuJoCo's (the world angular
velocity; the linear velocity of a point), the sensors as MuJoCo's engine_sensor.c defines them. tests/test_sensors.py checks it
against MuJoCo itself.

    R = Ref(m)                      # m: a loaded Model with sensors
    s = R.sensors(q, v)             # [n, m.nsensordata] in q's dtype
"""
import json
import pathlib
import re

import numpy as np
import torch


def header_tables(tag):
    """the generated x14 header of body build `tag`: {name: int list | float list | int}"""
    from diffneusim._paths import ROOT
    gen = ROOT / "core" / "soft" / "gpu" / "generated"
    body = (gen / f"body_{tag}.cuh").read_text()
    x = (gen / re.search(r'#include "soft/gpu/generated/(x14_soft_\w+\.cuh)"', body).group(1)).read_text()
    out = {k: int(v) for k, v in re.findall(r"\b(N[A-Z]+|O_[A-Z]+) = (\d+)", x)}
    for kind, name, vals in re.findall(r"constexpr (int|double) (k\w+)\[\d+\] = \{([^}]*)\}", x):
        out[name] = [(float if kind == "double" else int)(v) for v in vals.split(",")]
    return out


def _qmul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def _qmat(q):   # [n, 4] -> [n, 3, 3]
    w, x, y, z = q.unbind(-1)
    return torch.stack([torch.stack([w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                        torch.stack([2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)], -1),
                        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z], -1)], -2)


def _norm4(q):
    return q / q.norm(dim=-1, keepdim=True)


def _mv(R, v):
    return (R @ v.unsqueeze(-1)).squeeze(-1)


class Ref:
    def __init__(self, m):
        from diffneusim import sensors as S
        self.m = m
        self.H = header_tables(m.build)
        self.law = json.loads(pathlib.Path(m.law_path).read_text())
        self.fl = S.floor_plane(self.law)

    def kin(self, q, v):
        """per body: x [n, 3], Q [n, 4], R [n, 3, 3], w (world angular velocity), vo (the origin's linear velocity)"""
        H, dt, dev = self.H, q.dtype, q.device
        V = torch.tensor(H["kValues"], dtype=dt, device=dev)
        n, NB = q.shape[0], H["NB"]
        X, Q, R, W, VO = [None] * NB, [None] * NB, [None] * NB, [None] * NB, [None] * NB
        for b in range(1, NB):
            jt, p = H["kJtype"][b], H["kParent"][b]
            bv = V[H["O_BODY"] + 21 * b:H["O_BODY"] + 21 * (b + 1)]
            if jt == 0:
                qa, da = H["kQadr"][b], H["kDadr"][b]
                X[b], Q[b] = q[:, qa:qa + 3], _norm4(q[:, qa + 3:qa + 7])
                R[b] = _qmat(Q[b])
                W[b], VO[b] = _mv(R[b], v[:, da + 3:da + 6]), v[:, da:da + 3]
                continue
            if jt == 3:
                c = V[H["O_ECOEF"] + H["kJ0"][b]]
                ax = bv[7:10]
                half = c * q[:, H["kQsrc"][b]] * 0.5
                ql = torch.cat([torch.cos(half)[:, None], torch.sin(half)[:, None] * ax], 1)
                sl = ax * (c * v[:, H["kRsrc"][b]])[:, None]
            else:
                assert jt == 1, (b, jt)
                qa, da = H["kQadr"][b], H["kDadr"][b]
                ql, sl = _norm4(q[:, qa:qa + 4]), v[:, da:da + 3]
            qrel = _qmul(bv[3:7].expand(n, 4), ql)
            r = _mv(R[p], bv[0:3].expand(n, 3))
            X[b] = X[p] + r
            Q[b] = _norm4(_qmul(Q[p], qrel))
            R[b] = _qmat(Q[b])
            W[b] = W[p] + _mv(R[b], sl)
            VO[b] = VO[p] + torch.cross(W[p], r, dim=1)
        return V, X, Q, R, W, VO

    def sensors(self, q, v):
        V, X, Q, R, W, VO = self.kin(q, v)
        H = self.H
        fl = torch.tensor(self.fl, dtype=q.dtype, device=q.device)
        out = []

        def frame(b, objtype):
            bv = V[H["O_BODY"] + 21 * b:H["O_BODY"] + 21 * (b + 1)]
            if objtype == 0:
                off = _mv(R[b], bv[10:13].expand(q.shape[0], 3))
                return X[b] + off, off, _qmul(Q[b], bv[13:17].expand(q.shape[0], 4))
            return X[b], torch.zeros_like(X[b]), Q[b]
        for s in self.m.sensors:
            t, b = s["type"], s["body"]
            if t.startswith("frame"):
                p, off, qq = frame(b, s["objtype"])
                out.append({"framepos": p, "framequat": qq, "framelinvel": VO[b] + torch.cross(W[b], off, dim=1),
                            "frameangvel": W[b]}[t])
            elif t == "subtreecom":
                ms = [V[H["O_BODY"] + 21 * bb + 20] for bb, _ in s["aux"]]
                out.append(sum(mb * frame(bb, 0)[0] for mb, (bb, _) in zip(ms, s["aux"])) / sum(ms))
            else:
                d = torch.full((q.shape[0],), s["cutoff"], dtype=q.dtype, device=q.device)
                for g, ty in s["aux"]:
                    d = torch.minimum(d, self.geom_dist(V, X, R, g, ty, fl))
                if s["cutoff"] > 0:
                    d = d.clamp(-s["cutoff"], s["cutoff"])
                out.append(d[:, None])
        return torch.cat(out, 1)

    def geom_dist(self, V, X, R, g, ty, fl):
        """MuJoCo's plane-geom signed distance: the geom's support point along -n, its height over the plane"""
        H = self.H
        gb = self.law["geoms"][g]["body"]
        gv = V[H["O_GEOM"] + 15 * g:H["O_GEOM"] + 15 * (g + 1)]
        n, p0 = fl[3:6], fl[0:3]
        c = X[gb] + _mv(R[gb], gv[3:6].expand(X[gb].shape[0], 3))
        Rg = R[gb] @ gv[6:15].reshape(3, 3)
        nc = (c - p0) @ n
        sz = gv[0:3]
        if ty == 2:
            return nc - sz[0]
        if ty == 3:
            return nc - (Rg[:, :, 2] @ n).abs() * sz[1] - sz[0]
        if ty == 6:
            return nc - ((Rg.transpose(1, 2) @ n).abs() * sz).sum(1)
        assert ty == 4, ty
        return nc - ((Rg.transpose(1, 2) @ n) * sz).norm(dim=1)


def mj_xml(m, law):
    """MuJoCo's expanded model of M356C-SRC (tests/data, the law's source; body i of the law is MuJoCo's "b<i>") with m's sensors"""
    from diffneusim._paths import ROOT
    xml = (ROOT.parent / "tests" / "data" / "d16_expanded_a944653edd642082_mmfloor.xml").read_text()
    assert law["source"]["expanded_xml"].endswith("d16_expanded_a944653edd642082_mmfloor.xml")
    gn = [g["name"] for g in law["geoms"]]
    assert law["geoms"][0]["type"] == 0, "the floor plane is the law's first geom"
    rows = []
    for s in m.sensors:
        t = s["type"]
        if t.startswith("frame"):
            rows.append(f'<{t} objtype="{"body" if s["objtype"] == 0 else "xbody"}" objname="b{s["body"]}"/>')
        elif t == "subtreecom":
            rows.append(f'<subtreecom body="b{s["body"]}"/>')
        else:
            first = f'geom1="{s["decl"]["geom1"]}"' if "geom1" in s["decl"] else f'body1="b{s["body"]}"'
            rows.append(f'<distance {first} geom2="{gn[0]}" cutoff="{s["cutoff"]!r}"/>')
    assert xml.count("</mujoco>") == 1
    return xml.replace("</mujoco>", "<sensor>" + "".join(rows) + "</sensor></mujoco>")


def to_mujoco(law, mj, q, v):
    """the law's (q, v) [nq], [nv] (float64 numpy) as the expanded model's qpos and qvel (a coupled hinge: coef times its master)"""
    B = law["bodies"]
    dadr = {b["qadr"]: b["dadr"] for b in B[1:]}
    qf, vf = np.zeros(mj.nq), np.zeros(mj.nv)
    for j, qm in enumerate(law["qmap"]):
        a, da = qm["qadr_full"], mj.jnt_dofadr[j]
        assert mj.jnt_qposadr[j] == a
        if qm["jtype"] == "free":
            qf[a:a + 7], vf[da:da + 6] = q[qm["qadr"]:qm["qadr"] + 7], v[dadr[qm["qadr"]]:dadr[qm["qadr"]] + 6]
        elif qm["jtype"] == "ball":
            qf[a:a + 4], vf[da:da + 3] = q[qm["qadr"]:qm["qadr"] + 4], v[dadr[qm["qadr"]]:dadr[qm["qadr"]] + 3]
        elif qm["master_qadr"] >= 0:
            qf[a], vf[da] = qm["coef"] * q[qm["master_qadr"]], qm["coef"] * v[dadr[qm["master_qadr"]]]
        else:
            qf[a], vf[da] = q[qm["qadr"]], v[dadr[qm["qadr"]]]
    return qf, vf
