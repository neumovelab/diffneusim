"""The fused env side's torch node (2026-11-03; DESIGN.md): Fwd14r / Bwd14r (bindings/rew14_ext.cu) as one autograd Function, for
env14's E0_ENV14_REW14 path (the hook). Graph-capturable: the node's buffers (outputs and cotangents) are preallocated per window
slot, the extension only launches on the current stream, and init() runs the one-time setup before any capture.
  node = Rew14Node.from_task(task, n, H)          # task: the env's ImitationTask (its _mimic_build tables), on CUDA
  r, obs, term = node(slot, q1, v1, lce1, phase, start, clipT, loop)
      q1 [n, 40], v1 [n, 37] (the law chart, Step14's outputs), lce1 [n, 356]; phase [n]; per env its clip (start, T, loop)
      r [n]; obs [n, 708] (the old chart; finite-masking is the caller's); term [n, 8] = height, upright, max |qd| (old chart),
      finite (q, v, lce), mimic's three deviation measures, 0 (no gradient)
  backward: q1's cotangent RAW [n, 40] (Step14.backward projects it), v1's, lce1's.
"""
import hashlib
import json
import math
import os
import pathlib

import torch

HERE = pathlib.Path(__file__).resolve().parent
from diffneusim._paths import ROOT as ROOT  # (3a) the repo root
# (3a) was: sys.path.insert(0, str(ROOT / "tools" / "d16_bodies"))
from diffneusim.engine import d16_body as BODY  # noqa: E402   # the process's body: D16_BODY=<tag> (a 14x-layout body), unset the 14x
NQ, NV, NM, NOBS, NTERM = 40, 37, 356, 708, 8
_EXT = {}


def load_ext():
    if "e" in _EXT:
        return _EXT["e"]
    from torch.utils.cpp_extension import load
    flags = ["-O3", "-std=c++17", "-lineinfo", "-DNDEBUG"]
    # E0_REW14_RV_ANG (KT-width, tools/e0speed/KT_REWARD_PROPOSAL.md; 62e0bd288 ported, 11-16): root_vel's angular coefficient per
    # (rad/s)^2, compiled in as REW14_RV_ANG (reward14.h). Unset: the flags, and so the build, are today's.
    rv_ang = os.environ.get("E0_REW14_RV_ANG")
    if rv_ang is not None:
        v = float(rv_ang)
        assert math.isfinite(v) and v > 0.0, f"E0_REW14_RV_ANG must be a positive finite number, got {rv_ang!r}"
        flags.append(f"-DREW14_RV_ANG={v!r}")
        print(f"[rew14] KT-width: root_vel's angular coefficient {v!r} per (rad/s)^2 (E0_REW14_RV_ANG; MuscleMimic's is 10 / 6)", flush=True)
    else:
        print("[rew14] root_vel: MuscleMimic's (E0_REW14_RV_ANG unset)", flush=True)
    srcs = [ROOT / "bindings" / "rew14_ext.cu", ROOT / "core" / "soft" / "gpu" / "rew14.cuh"] + sorted((ROOT / "core" / "soft" / "x14adj").glob("*.h"))
    if BODY.TAG:   # the reward's tables are the 14x layout's: a body must have its sizes (a phase B body has none of rew14's ports)
        assert not BODY.PHASE_B and (BODY.NQ, BODY.NV, BODY.NM) == (NQ, NV, NM), (BODY.TAG, BODY.NQ, BODY.NV, BODY.NM, "rew14 runs 14x-layout bodies only")
        h = ROOT / "core" / "soft" / "gpu" / "generated" / f"body_{BODY.TAG}.cuh"
        flags += [f"""'-DD16_BODY_HEADER="soft/gpu/generated/{h.name}"'"""]   # single quotes: torch's build runs the flags through a shell
        srcs += [h, BODY.X14]
    else:
        srcs += [ROOT / "core" / "soft" / "gpu" / "generated" / "x14_soft_f1c2243ae6be_mmfloor.cuh"]
    tag = hashlib.sha1((" ".join(flags) + "".join(p.read_text() for p in srcs)).encode()).hexdigest()[:10]
    _EXT["e"] = load(name=f"rew14_{tag}", sources=[str(srcs[0])], extra_include_paths=[str(ROOT / "core"), str(ROOT / "core" / "include")],
                     extra_cuda_cflags=flags, extra_cflags=["-O2", "-std=c++17"], verbose=False)
    return _EXT["e"]


class Rew14Node:
    def __init__(self, site_b, site_pq, wk, root_b, tabs, n, H, dtype=torch.float32, device="cuda"):
        self.e = load_ext()
        self.n, self.H, self.dtype, self.device = n, H, dtype, torch.device(device)
        self.tabs = [torch.as_tensor(t).to(self.device, dtype).contiguous() for t in tabs]
        self.e.init(torch.as_tensor(site_b, dtype=torch.int32), torch.as_tensor(site_pq, dtype=torch.float64),
                    torch.as_tensor(wk, dtype=torch.float64), int(root_b), self.tabs)
        z = lambda *s: torch.zeros(*s, dtype=dtype, device=self.device)  # noqa: E731
        # obs and its cotangent copy are ONE slot (0.35 GB each at 4,096 x 32 per slot set): the forward's obs is consumed in its
        # own control step (the caller's finite mask copies it out), the cotangent copy inside its own backward call, and the
        # node saves neither, so no step reads a slot after the next step's write, eager or under P3's graphs (stream order)
        self.r, self.term, self.obs = z(H, n), z(H, n, NTERM), z(1, n, NOBS)
        self.qg, self.vg, self.lg = z(H, n, NQ), z(H, n, NV), z(H, n, NM)
        self.zr, self.zo = z(n), z(n, NOBS)             # the cotangents a backward receives as None
        self.gr, self.go = z(H, n), z(1, n, NOBS)       # contiguous copies of the incoming cotangents
        # the backward's inputs, owned per slot (as Step14 owns its tape) rather than autograd's saved tensors: a captured
        # step's saved tensors live in the graph pool, and their contents did not survive to a second replay's backward
        # (compute-sanitizer: k_rew14_bwd read garbage clip indices; CAPTURE_PLAN.md P3)
        self.sq1, self.sv1, self.sph = z(H, n, NQ), z(H, n, NV), z(H, n)
        self.sst = torch.zeros(H, n, dtype=torch.int64, device=self.device)
        self.sct = torch.zeros(H, n, dtype=torch.int64, device=self.device)
        self.slp = torch.zeros(H, n, dtype=torch.uint8, device=self.device)

    @classmethod
    def from_task(cls, task, n, H, dtype=torch.float32, device="cuda"):
        """the env's ImitationTask after _mimic_build: its reference tables, MM_TERMS, and the 14x site map"""
        S = json.loads((HERE / "mimic_sites_x14.json").read_text())
        site_b = [x["b14"] for x in S["sites"]]
        site_pq = [x["pos"] + x["quat"] for x in S["sites"]]
        wk = [w for _, w, _ in task.MM_TERMS] + [k for _, _, k in task.MM_TERMS]
        names = [nm for nm, _, _ in task.MM_TERMS]
        assert names == ["qpos", "qvel", "root_pos", "root_vel", "rpos", "rquat", "rvel_rot", "rvel_lin"], names
        R, Tt = task._mm_ref, task.ref_T_total
        tabs = [R["rpos"].reshape(-1, Tt), R["rrot"].reshape(-1, Tt), R["ang"].reshape(-1, Tt), R["lin"].reshape(-1, Tt), R["root_p"], R["root_q"],
                R["root_vw"], task.ref_q, task.ref_qd, task._mm_goal_rpos, task._mm_goal_root_p, task._mm_goal_root_qvel]
        return cls(site_b, site_pq, wk, S["root"]["b14"], tabs, n, H, dtype, device)

    def __call__(self, slot, q1, v1, lce1, phase, start, clipT, loop):
        return Rew14Fn.apply(q1, v1, lce1, phase, start, clipT, loop, self, slot)


class Rew14Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q1, v1, lce1, phase, start, clipT, loop, node, slot):
        node.e.fwd(start, clipT, loop, phase, q1, v1, lce1, node.r[slot], node.term[slot], node.obs[0])
        for dst, src in ((node.sq1, q1), (node.sv1, v1), (node.sph, phase), (node.sst, start), (node.sct, clipT), (node.slp, loop)):
            dst[slot].copy_(src)
        ctx.node, ctx.slot = node, slot
        ctx.mark_non_differentiable(node.term[slot])
        return node.r[slot], node.obs[0], node.term[slot]

    @staticmethod
    def backward(ctx, gr, gobs, gterm):
        N, k = ctx.node, ctx.slot
        q1, v1, phase, start, clipT, loop = N.sq1[k], N.sv1[k], N.sph[k], N.sst[k], N.sct[k], N.slp[k]
        rb = N.zr if gr is None else N.gr[k].copy_(gr)
        ob = N.zo if gobs is None else N.go[0].copy_(gobs)
        N.e.bwd(start, clipT, loop, phase, q1, v1, rb, ob, N.qg[k], N.vg[k], N.lg[k])
        return N.qg[k], N.vg[k], N.lg[k], None, None, None, None, None, None
