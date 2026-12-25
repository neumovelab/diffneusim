"""The free objects' control step on the GPU (docs/free-objects.md): bindings/objects14_ext.cu (core/soft/x14/obj14.h per
world and object), its parameters, and the autograd boundary.

  pk = params(m)                                   # [nobj, 32] float64 on the device: each object's and the floor's constants
  q1, v1, w1, nonconv = control_step(pk, q, v, warm, active, nsub)      # no gradient; [n, nobj, 7 / 6 / 6], nonconv [n, nobj]
  q1, v1, w1 = ObjStep.apply(q, v, warm, active, pk, nsub)               # with gradient: backward = the transposed tangent maps

Coordinates: q raw (position, quaternion wxyz), v (world linear, own-frame angular). The extension works in tangent coordinates for
q (the position, the rotation right-trivialized: quat <- quat (x) exp(delta / 2)); the charts at the boundary are step14.py's:
  out  a raw cotangent g of q1 -> delta-bar = 1/2 Im(conj(q1) (x) g_quat)    (q1 unit)
  in   a tangent cotangent at q -> g_quat = (2 / |q|) q^ (x) (0, delta-bar)  (q^ = q / |q|: tangent to the sphere)
warm (the next substep's warm start) has no tangent, as the body's.
"""
import pathlib

import numpy as np
import torch

from diffneusim import options
from diffneusim._paths import ROOT

_EXT = {}


def load_ext(fmad=False):
    """the extension, built once per content tag (its source and every header it reads) into torch's extension folder. fmad: the
    float32 path's build (engine14's convention, fmad = float32): it contracts as the engine's float32 build does, so an object that
    the engine's objects build steps (objx14.cuh k_objstep, the same obj14.h substep) takes the same bits; the double path's build
    does not contract and keeps the CPU reference's bits"""
    imp_flags = options.impact_flags()
    options.lock_impact()
    key = (fmad,) + tuple(imp_flags)
    if key in _EXT:
        return _EXT[key]
    import importlib.util
    from diffneusim.engine.ext_load import load   # torch's load, its build lock waited on with a bound (ext_load.py)
    from diffneusim.engine import torch_req
    torch_req.check()
    s = importlib.util.spec_from_file_location("d16_build_tag", ROOT / "engine" / "build_tag.py")
    BT = importlib.util.module_from_spec(s)
    s.loader.exec_module(BT)
    SOFT = ROOT / "core" / "soft"
    flags = ["-O3", "-std=c++17", "-lineinfo", "-DNDEBUG"] + ([] if fmad else ["-fmad=false"]) + imp_flags
    srcs = [ROOT / "bindings" / "objects14_ext.cu", SOFT / "x14" / "obj14.h", SOFT / "collide.h", SOFT / "impedance.h", SOFT / "kin.h",
            ROOT / "core" / "diff" / "dual.h", ROOT / "core" / "math" / "so3.h", ROOT / "core" / "include" / "diffneusim" / "macros.h"]
    tag = BT.tag(ROOT, srcs, flags)
    e = load(name=f"objects14_{tag}", sources=[str(srcs[0])], extra_include_paths=[str(ROOT / "core"), str(ROOT / "core" / "include")],
             extra_cuda_cflags=flags, extra_cflags=["-O2", "-std=c++17"], verbose=False)
    options.record_build(f"objects14_{tag}", flags)
    options.check_impact(e.impact_iterations(), e.impact_tolerance(), flags, f"objects14_{tag}", merge=e.impact_merge_tolerance())
    _EXT[key] = e
    return e


KPK = 80   # core/soft/x14/obj14.h kPk


def pack(layout, law):
    """[nobj, KPK] float64 (numpy): core/soft/x14/obj14.h unpack's order: the object's constants and its floor pair's MuJoCo fields,
    the law's floor (its first plane geom) and options (the first 32), then the floor pair's law (0 soft, 1 impact), cone (0 pyramidal,
    1 elliptic), solreffriction and the impact law's impact (speed, restitution, friction); zeros after"""
    planes = [g for g in law["geoms"] if g["type"] == 0]
    o = law["opt"]
    rows = []
    for ob in layout:
        fp = ob.get("floor_pair")
        c = fp or ob["contact"] or dict(condim=0, friction=0.0, solref=(0.0, 0.0), solimp=(0.0,) * 5, margin=0.0, gap=0.0)
        if planes:
            g = planes[0]
            w, x, y, z = g["quat"]
            fpos, fz, has = list(g["pos"]), [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1.0
        else:
            fpos, fz, has = [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0
        tail = ([1.0 if fp["law"] == "impact" else 0.0, 1.0 if fp["cone"] == "elliptic" else 0.0, *fp["solreffriction"], *fp["impact"]]
                if fp else [0.0] * 7)
        row = [ob["mass"], *ob["inertia"], ob["size"][0] if ob["geom"] == "sphere" else 0.0, c["condim"], c["friction"], *c["solref"],
               *c["solimp"], c["margin"], c["gap"], *fpos, *fz, has, *o["gravity"], o["timestep"], o["impratio"], o["tolerance"],
               o["ls_tolerance"], o["iterations"], o["ls_iterations"], *tail]
        row += [0.0] * (40 - len(row))
        bp = ob.get("body_pairs")
        if not bp and ob.get("body_geoms"):   # a layout without pair records (layout()'s): its body pairs take its contact, soft pyramidal
            b0 = fp or dict(c, law="soft", cone="pyramidal", solreffriction=(0.0, 0.0), impact=(0.0, 0.0, 0.0))
            bp = [b0] * len(ob["body_geoms"])
        if bp:   # its body pairs' one parameter set [40, 58) (objects.check_supported: an object's body pairs are equal)
            b = bp[0]
            assert all(x == b for x in bp), f"{ob['name']}: its body pairs take one parameter set"
            row += [1.0 if b["law"] == "impact" else 0.0, 1.0 if b["cone"] == "elliptic" else 0.0, b["condim"], b["friction"], *b["solref"],
                    *b["solimp"], b["margin"], b["gap"], *b["solreffriction"], *b["impact"]]
        row += [0.0] * (58 - len(row))
        # the air forces (the entry's fluid, its rho the model's density) and the floor pair's rolling resistance [58, 73)
        fl = ob.get("fluid") or {}
        dr, lf = fl.get("drag"), fl.get("lift")
        roll = fp.get("rolling") if fp else None
        row += [fl.get("rho", 0.0),
                1.0 if dr else 0.0, *((dr["cd"], dr["area"], dr["min_speed"]) if dr else (0.0, 0.0, 0.0)),
                1.0 if lf else 0.0, *((lf["area"], lf["radius"], lf["max"], lf["min_height"]) if lf else (0.0, 0.0, 0.0, 0.0)),
                fl.get("angular_damping", 0.0),
                1.0 if roll else 0.0, *(roll if roll else (0.0, 0.0, 0.0))]
        rows.append(row + [0.0] * (KPK - len(row)))
    pk = np.array(rows, np.float64).reshape(len(layout), KPK)
    for ob in layout:
        assert (ob["contact"] is None and ob.get("floor_pair") is None) or ob["geom"] == "sphere",             f"{ob['name']}: a box's floor contact comes with its colliders (no floor pair)"
    return pk


def control_step(pk, q, v, warm, active, nsub):
    """nsub substeps without gradient: q [n, k, 7], v / warm [n, k, 6], active [n, k] -> q1, v1, warm1, nonconv"""
    q1, v1, w1, _, nonconv = load_ext(q.dtype == torch.float32).forward(pk, q.contiguous(), v.contiguous(), warm.contiguous(), active.contiguous(), int(nsub))
    return q1, v1, w1, nonconv


def _qmul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


class ObjStep(torch.autograd.Function):
    """the objects' control step with its VJP; returns (q1, v1, warm1); warm1 carries no gradient"""

    @staticmethod
    def forward(ctx, q, v, warm, active, pk, nsub):
        q1, v1, w1, tape, nonconv = load_ext(q.dtype == torch.float32).forward(pk, q.detach().contiguous(), v.detach().contiguous(), warm.detach().contiguous(),
                                                        active.contiguous(), int(nsub))
        ctx.save_for_backward(q, q1, tape, active, pk)
        ctx.nonconv = nonconv
        ctx.mark_non_differentiable(w1)
        return q1, v1, w1

    @staticmethod
    def backward(ctx, gq1, gv1, gw1):
        q, q1, tape, active, pk = ctx.saved_tensors
        gq1 = torch.zeros_like(q1) if gq1 is None else gq1
        gv1 = torch.zeros_like(q1[..., :6]) if gv1 is None else gv1
        q1c = torch.cat([q1[..., 3:4], -q1[..., 4:7]], -1)                          # q1's conjugate (on the device: no host copy)
        dbar1 = 0.5 * _qmul(q1c, gq1[..., 3:7])[..., 1:]                            # the chart out (q1 unit)
        g1 = torch.cat([gq1[..., 0:3], dbar1, gv1], -1).contiguous()
        g0 = load_ext(tape.dtype == torch.float32).backward(pk, tape, active.contiguous(), g1)
        qn = q[..., 3:7] / q[..., 3:7].norm(dim=-1, keepdim=True)
        zero = torch.zeros_like(g0[..., :1])
        gquat = (2.0 / q[..., 3:7].norm(dim=-1, keepdim=True)) * _qmul(qn, torch.cat([zero, g0[..., 3:6]], -1))   # the chart in
        gq = torch.cat([g0[..., 0:3], gquat], -1)
        return gq, g0[..., 6:12], None, None, None, None
