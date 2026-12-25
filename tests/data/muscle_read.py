"""The per-muscle read (the model option muscle_read: -DD16_X14_MUSCLE_READ, k_mus.cuh) on a Millard body, on the GPU and the CPU engine.
Run by tests/test_muscle_read_gpu.py in a fresh process per mode. Prints one JSON line.

Usage: muscle_read.py forward <dir> <body> <n> [plant]
       muscle_read.py adjoint <dir> <body> <n> [plant]
  A plant's run measures float64 only (forward) or the finite differences only (adjoint).
  <dir>: where the model copy with "option": {"muscle_read": true} is written. plant: MUSREAD_PLANT (k_mus.cuh) in the read's builds,
  1 (the forward read's fibre force without its passive term) or 2 to 9 (each drops one term of the read's adjoint); 0 none.
  Starts: n worlds from the keyframe, stepped 8 control steps under random controls from random velocities (moving poses).

  forward, on the GPU (float32 and float64) and the CPU engine (float32 and float64; libraries built here):
    builds: the read's export from each loaded binary (muscle_read on the extension, x14cpu_muscle_read on the library), and none on
        the builds without the option
    same_state: the read's build steps bit for bit as the build without it (q, v, warm, lce, act over 3 control steps)
    lce_same: the read's fibre length against the step's output fibre length (bit for bit: the same register)
    v_same: the read's fibre velocity against (l_ce - l_ce_prev) / dt with l_ce_prev the last substep's input fibre length (on the
        GPU the engine's per-substep record, control_step(record=True), from the same input state; the CPU engine stopped one
        substep short) in the state's dtype (bit for bit: the same operations); on the GPU also, as a diagnostic, the same against
        the tape's MUS block (v_tape_same, v_tape_rel, lp_tape_vs_rec)
    taped_same: diff.step's read against dn.step's from the same state (bit for bit)
    equilibrium: |F_T - cos(phi) F_fibre| / F_max over the compliant muscles off their lower bound (the fibre solve's residual, a
        check of both forces independent of the read's own code: cos(phi) from the case's pen_h and the set's sin(phi_max)), and
        for the rigid muscles |F_T - max(cos(phi) F_fibre, 0)| / F_max
    agreement: GPU float64 against CPU float64, and each float32 against the float64, relative |x - ref| / (1 + |ref|) per value, over
        the third step from the float64 start (float32: rounded to float32)
  adjoint, on the GPU (float64 and float32), at states lifted 0.3 m off the floor (no contact in the step, so finite differences of the
    step are smooth), from controls up to 0.95 (slack tendons occur beside the interior; no fibre reached its bound):
    regimes: the muscles of every world split at the step's read: lce_min (the fibre at its lower bound, rigid or not), rigid (a rigid
        tendon off the bound), slack (a compliant tendon off the bound with F_T = 0), interior (the rest); each counted
    cells: per value of the read (one value's weights at a time) and per regime (weights on that regime's muscles only, "all" every
        muscle), the gradient of sum(W * read) after one diff.step (the engine's adjoint with the read's cotangent) along random
        directions of u, a, lce, v and q's hinges (the free root and the balls' quaternions held) against central differences of
        dn.step in float64: max over worlds |adj - fd| / max(max |fd|, 1e-4 S), S the direction's max |fd| of that value over every muscle
    f32: per input, the float32 gradient against the float64 one relative to the float64 gradient's max, for the read's loss and for a
        loss on the step's own outputs (the step's adjoint without the read); amp, the size of the read velocity's cancelling terms
        (the gradient of sum(W_v * l_ce1) / dt) over the read gradient's
    linear: the gradient of the read's loss plus a state loss against the sum of the two gradients (the read's cotangent with the
        others in one backward)
    cpu_f32_vs_f64_lifted: the CPU engine's own float32 against float64 spread of the read at the same states, per value (reported)"""
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import diffneusim as dn  # noqa: E402
from diffneusim.engine import cpu_lib, x14cpu  # noqa: E402
from diffneusim.model import body_info, write_model  # noqa: E402

MODE, DIR, BODY, N = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
PLANT = int(sys.argv[5]) if len(sys.argv) > 5 else 0
assert MODE in ("forward", "adjoint") and 0 <= PLANT <= 9
gen = torch.Generator(device="cuda").manual_seed(1213)


def rand(*s):
    return torch.rand(*s, generator=gen, device="cuda", dtype=torch.float64)


def rel(x, ref):
    x, ref = np.asarray(x, np.float64), np.asarray(ref, np.float64)
    return float(np.max(np.abs(x - ref) / (1.0 + np.abs(ref))))


m0 = dn.Model.load(BODY)
mr = dn.Model.load(write_model(DIR / "read.dnmodel", BODY, {"muscle_read": True}))
assert mr.muscle_read and not m0.muscle_read and mr.law == "millard"
from diffneusim.engine import engine14 as E  # noqa: E402   (after Model.load: it reads the process's body)
E.MUSREAD_PLANT = PLANT
q0 = torch.tensor(np.loadtxt(m0.model_path.with_name(m0.model_path.stem + "_qk.txt")), dtype=torch.float64, device="cuda")
case = mr.case
fmax, pen_h, lce_min = (np.asarray(case[k], np.float64) for k in ("fmax", "pen_h", "lce_min"))
sinmax = np.asarray(case["mc_sinmax"], np.float64)[np.asarray(case["mset"], np.int64)]
rigid = np.asarray(case["rigid"]) != 0


def starts(n, dtype, lift=0.0, umax=0.45):
    """n moving states (q, v, lce, act) in dtype, from the keyframe stepped 8 control steps (controls in [0.05, umax]) on a float64 Data"""
    d = dn.Data(m0, n=n, dtype=torch.float64)
    q = q0[None].repeat(n, 1).contiguous()
    q[:, 2] += lift
    dn.reset(m0, d, q, act=torch.full((n, m0.nmus), 0.05, dtype=torch.float64, device="cuda"))
    d.v.copy_(0.5 * (rand(n, m0.nv) - 0.5))
    for _ in range(8):
        dn.step(m0, d, 0.05 + (umax - 0.05) * rand(n, m0.nmus), allow_diverged=True)
    assert torch.isfinite(d.q).all() and torch.isfinite(d.v).all()
    if lift > 0.0:   # back above the floor after the steps (the fall of 8 steps), still moving
        d.q[:, 2] = q0[2] + lift
    return tuple(x.to(dtype).contiguous() for x in (d.q, d.v, d.lce, d.act))


def equilibrium(rd, lce):
    """(compliant off the bound: max |F_T - cos F_fib| / F_max, rigid: max |F_T - max(cos F_fib, 0)| / F_max)"""
    rd, lce = np.asarray(rd, np.float64), np.asarray(lce, np.float64)
    sp = np.where(pen_h > 0, pen_h / lce, 0.0)
    sp = np.minimum(sp, sinmax)
    c = np.sqrt(1.0 - sp * sp)
    res = np.abs(rd[..., 0] - c * rd[..., 1]) / fmax
    off = (~rigid)[None, :] & (lce > lce_min)
    rg = np.abs(rd[..., 0] - np.maximum(c * rd[..., 1], 0.0)) / fmax
    return float(np.where(off, res, 0.0).max()), float(np.where(rigid[None, :] & (lce > lce_min), rg, 0.0).max())


out = dict(mode=MODE, plant=PLANT)
if MODE == "forward":
    dt = float(mr.timestep)
    res = {}
    for name, dtype in (("f64", torch.float64), ("f32", torch.float32))[:1 if PLANT else 2]:   # (a plant's run: float64 only)
        q, v, l, a = starts(N, dtype)
        u = (0.05 + 0.4 * rand(3, N, m0.nmus)).to(dtype)
        d0, dr = dn.Data(m0, n=N, dtype=dtype), dn.Data(mr, n=N, dtype=dtype)
        assert not hasattr(d0.engine.ext, "muscle_read") and int(dr.engine.ext.muscle_read()) == 4
        for d in (d0, dr):
            dn.reset(m0 if d is d0 else mr, d, q, act=a, lce=l, allow_rom_excess=True)
            d.v.copy_(v)
        same = True
        for k in range(3):
            if k == 2:
                q2, v2, w2, l2, a2 = (x.clone() for x in (dr.q, dr.v, dr.warm, dr.lce, dr.act))
            dn.step(m0, d0, u[k], allow_diverged=True)
            dn.step(mr, dr, u[k], allow_diverged=True)
            same = same and all(torch.equal(x, y) for x, y in ((d0.q, dr.q), (d0.v, dr.v), (d0.warm, dr.warm), (d0.lce, dr.lce),
                                                               (d0.act, dr.act)))
        rd = dr.muscle_read.clone()
        # the taped step from the third step's input state: its read against dn.step's, and the last substep's input fibre length
        tape = dn.Tape(mr, dr, horizon=1, allow_diverged=True)
        with torch.no_grad():
            o = dn.diff.step(mr, tape, q2, v2, l2, a2, u[2], w2)
        rt = o[-1]
        rec = tape.window.rec[tape.window.t - 1]
        mo = tape.window.plan["layout"]["mus"]   # the record's MUS block: the substep's input fibre length (diagnostic)
        lp_tape = rec[E.NSUB - 1, :, mo:mo + mr.nmus]
        tape.reset()
        # the engine's own per-substep record (control_step(record=True): each substep's output l_ce), from the same input state:
        # its substep NSUB - 2 is the last substep's input fibre length
        eo = dr.engine.control_step(*(x.contiguous() for x in (q2, v2, w2, l2, a2, u[2])), record=True)
        lp = dr.engine.rec["lce"][E.NSUB - 2].clone()
        rec_read_same = bool(torch.equal(eo["read"], rd))
        # on the host, IEEE division as the kernel's (torch's CUDA division by a scalar multiplies by its reciprocal: one rounding off)
        lce_h, dt_h = rd[..., 2].cpu().numpy(), np.asarray(dt, rd.cpu().numpy().dtype)
        v_ref = torch.from_numpy((lce_h - lp.cpu().numpy()) / dt_h).to(rd.device)
        v_tape = torch.from_numpy((lce_h - lp_tape.cpu().numpy()) / dt_h).to(rd.device)
        eq = equilibrium(rd.cpu().numpy(), rd[..., 2].cpu().numpy())
        res[name] = dict(read=rd.cpu().numpy(), start=(q2, v2, w2, l2, a2, u[2]))
        out[f"gpu_{name}"] = dict(
            same_state=bool(same), lce_same=bool(torch.equal(rd[..., 2], dr.lce)), v_same=bool(torch.equal(rd[..., 3], v_ref)),
            taped_same=bool(torch.equal(rt, rd)), taped_lce_same=bool(torch.equal(o[2], dr.lce)), eq_compliant=eq[0], eq_rigid=eq[1],
            finite=bool(torch.isfinite(rd).all()), max_force=float(rd[..., 0].abs().max()), rec_read_same=rec_read_same,
            v_tape_same=bool(torch.equal(rd[..., 3], v_tape)), v_tape_rel=rel(rd[..., 3].cpu().numpy(), v_tape.cpu().numpy()),
            lp_tape_vs_rec=rel(lp_tape.cpu().numpy(), lp.cpu().numpy()), tape_mus=int(mo), rec_dtype=str(rec.dtype))
    if not PLANT:   # float32 against float64 over one step from one start: the float64 third step's input, rounded to float32
        q2, v2, w2, l2, a2, u2 = (x.to(torch.float32) for x in res["f64"]["start"])
        d32 = dn.Data(mr, n=N, dtype=torch.float32)
        dn.reset(mr, d32, q2, act=a2, lce=l2, allow_rom_excess=True)
        d32.v.copy_(v2)
        d32.warm.copy_(w2)
        dn.step(mr, d32, u2, allow_diverged=True)
        res["f32_1"] = d32.muscle_read.cpu().numpy()
        out["gpu_f32_vs_f64"] = rel(res["f32_1"], res["f64"]["read"])
    # the CPU engine: the same third step from the float64 GPU start (float32: that start rounded to float32, as the GPU's above)
    info = body_info(BODY)
    lib_r = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD", "-DD16_X14_MUSCLE_READ"] + ([f"-DMUSREAD_PLANT={PLANT}"] if PLANT else []),
                          no_varinit=True)
    lib_0 = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD"], no_varinit=True)
    cres = {}
    for name, prec in (("f64", 1), ("f32", 0))[:1 if PLANT else 2]:
        q2, v2, w2, l2, a2, u2 = (x.cpu().numpy() for x in res["f64"]["start"])   # (run_read rounds them to its precision)
        Er, E0 = x14cpu.X14Cpu(lib_r, info["case"], prec), x14cpu.X14Cpu(lib_0, info["case"], prec)
        assert not hasattr(E0.L, "x14cpu_muscle_read")
        outs_r, rd, _, _ = Er.run_read(q2, v2, w2, l2, a2, u2)
        outs_0, _, _ = E0.run(q2, v2, w2, l2, a2, u2)
        short, _, _ = Er.run(q2, v2, w2, l2, a2, u2, nsub=E.NSUB - 1)
        lp = short[3]
        v_ref = (rd[..., 2] - lp) / np.asarray(dt, rd.dtype)
        eq = equilibrium(rd, rd[..., 2])
        cres[name] = rd
        out[f"cpu_{name}"] = dict(same_state=bool(all(np.array_equal(x, y) for x, y in zip(outs_r, outs_0))),
                                  lce_same=bool(np.array_equal(rd[..., 2], outs_r[3])), v_same=bool(np.array_equal(rd[..., 3], v_ref)),
                                  eq_compliant=eq[0], eq_rigid=eq[1], export=int(Er.L.x14cpu_muscle_read()))
    out["gpu_vs_cpu_f64"] = rel(res["f64"]["read"], cres["f64"])
    if not PLANT:
        out["cpu_f32_vs_f64"] = rel(cres["f32"], cres["f64"])
        out["gpu_vs_cpu_f32"] = rel(res["f32_1"], cres["f32"])

if MODE == "adjoint":
    n = N
    # strong controls (up to 0.95), so that slack tendons occur beside the interior
    q, v, l, a = starts(n, torch.float64, lift=0.3, umax=0.95)
    u = 0.05 + 0.9 * rand(n, mr.nmus)
    dr = dn.Data(mr, n=n, dtype=torch.float64)
    dn.reset(mr, dr, q, act=a, lce=l, allow_rom_excess=True)
    w0 = torch.zeros_like(v)
    dt = float(mr.timestep)
    with torch.no_grad():   # the read's scale per value, for the loss's weights
        o = dn.diff.step(mr, dn.Tape(mr, dr, horizon=1), q, v, l, a, u, w0)
    rd0 = o[-1].clone()
    scale = rd0.abs().mean((0, 1)) + 1e-12
    W = torch.randn(n, mr.nmus, 4, generator=gen, device="cuda", dtype=torch.float64) / scale
    Ws = torch.randn(n, mr.nmus, generator=gen, device="cuda", dtype=torch.float64) / o[2].abs().mean()
    # the regimes at the step's read (a partition of the muscles of every world): a fibre at its lower bound (rigid or not), a rigid
    # tendon off it, a compliant one off it with a slack tendon (F_T = 0), the compliant interior
    at_min = rd0[..., 2] <= torch.as_tensor(lce_min, device="cuda")[None]
    rig = torch.as_tensor(rigid, device="cuda")[None].expand_as(at_min)
    regimes = dict(interior=~rig & ~at_min & (rd0[..., 0] > 0), slack=~rig & ~at_min & (rd0[..., 0] == 0), lce_min=at_min, rigid=rig & ~at_min)
    out["regimes"] = {k: int(m.sum()) for k, m in regimes.items()}
    out["rigid_at_min"] = int((rig & at_min).sum())
    assert sum(out["regimes"].values()) == n * mr.nmus, out["regimes"]
    # the hinge coordinates: q's entries outside the free root (position and quaternion) and the balls' unit quaternions, found as
    # runs of four entries of unit norm in every world (each quaternion is one coordinate more than its tangent)
    quat = [3]
    i = 7
    while i + 4 <= mr.nq:
        if bool(((q[:, i:i + 4].norm(dim=1) - 1.0).abs() < 1e-9).all()):
            quat.append(i)
            i += 4
        else:
            i += 1
    assert len(quat) == mr.nq - mr.nv, (quat, mr.nq, mr.nv)
    hinge = torch.ones(mr.nq, dtype=torch.bool, device="cuda")
    hinge[:3] = False
    for j in quat:
        hinge[j:j + 4] = False
    out["hinges"] = int(hinge.sum())

    def grads(dtype, wread=None, wstate=None):
        """the gradient of sum(wread * read) + sum(wstate * lce1) after one diff.step, along (q, v, lce, a, u)"""
        dd = dn.Data(mr, n=n, dtype=dtype)
        tape = dn.Tape(mr, dd, horizon=1)
        x = [t.to(dtype).detach().clone().requires_grad_(True) for t in (q, v, l, a, u)]
        o = dn.diff.step(mr, tape, x[0], x[1], x[2], x[3], x[4], w0.to(dtype))
        L = 0.0
        if wread is not None:
            L = L + (wread.to(dtype) * o[-1]).sum()
        if wstate is not None:
            L = L + (wstate.to(dtype) * o[2]).sum()
        L.backward()
        tape.reset()
        return [t.grad.double() for t in x]

    def read_at(qq, vv, ll, aa, uu):
        dd = dn.Data(mr, n=n, dtype=torch.float64)
        dn.reset(mr, dd, qq, act=aa, lce=ll, allow_rom_excess=True)
        dd.v.copy_(vv)
        dn.step(mr, dd, uu, allow_diverged=True)
        return dd.muscle_read.clone()

    # central differences of the read along random directions of u, a, lce, v and the hinges of q (the read's own forward, dn.step)
    base = [q, v, l, a, u]
    dirs, fdr = {}, {}
    for key, idx, eps in (("u", 4, 1e-6), ("a", 3, 1e-6), ("lce", 2, 1e-7), ("v", 1, 1e-6), ("q", 0, 1e-6)):
        dirn = torch.randn(base[idx].shape, generator=gen, device="cuda", dtype=torch.float64)
        if key == "q":
            dirn = dirn * hinge[None]
        xp = [t.clone() for t in base]
        xm = [t.clone() for t in base]
        xp[idx] = xp[idx] + eps * dirn
        xm[idx] = xm[idx] - eps * dirn
        dirs[key] = (idx, dirn)
        fdr[key] = (read_at(*xp) - read_at(*xm)) / (2 * eps)   # [n, NM, 4]: each muscle's value's directional derivative

    def check(wread):
        """the adjoint of sum(wread * read) against the central differences: per direction, max over worlds |adj - fd| over max(max |fd|,
        1e-4 S), S the same direction's max |fd| of the same value over every muscle; and max |fd| (the cell's size)"""
        g = grads(torch.float64, wread=wread)
        res = {}
        for key, (idx, dirn) in dirs.items():
            fd = (wread * fdr[key]).sum((1, 2))
            adj = (g[idx] * dirn).sum(1)
            cols = (wread != 0).any(0).any(0)
            S = float((W * cols * fdr[key]).sum((1, 2)).abs().max())
            assert S > 0, (key, S)
            res[key] = float((adj - fd).abs().max() / max(float(fd.abs().max()), 1e-4 * S))
        return res, g

    cells, size = {}, {}
    for c, name in enumerate(E.MUSCLE_READ):
        col = torch.zeros(4, dtype=torch.float64, device="cuda")
        col[c] = 1.0
        for r, mask in [("all", None)] + list(regimes.items()):
            if mask is not None and not bool(mask.any()):
                continue
            wr = W * col if mask is None else W * col * mask[..., None]
            cells[f"{r}/{name}"], _ = check(wr)
    out["cells"] = cells
    out["fd"] = {k: max(v[k] for v in cells.values()) for k in dirs}
    if PLANT:   # (a plant's run: the finite differences only)
        print(json.dumps(out))
        sys.exit(0)
    g64 = grads(torch.float64, wread=W)
    g32 = grads(torch.float32, wread=W)
    gs64, gs32 = grads(torch.float64, wstate=Ws), grads(torch.float32, wstate=Ws)
    # the read's velocity (l_ce - l_ce_prev) / dt and its cotangent's +-rb[3] / dt (k_mus.cuh) cancel: each side's size is the gradient
    # of sum(W_v * l_ce1) / dt, so float32 loses that much more against the gradient's own size (amp, measured in float64)
    gc64 = grads(torch.float64, wstate=W[..., 3] / dt)

    def spread(x, y):
        m = float(y.abs().max())
        assert m > 0 and np.isfinite(m), m   # (an identically zero or non-finite reference would make the ratio nan)
        r = float((x - y).abs().max()) / m
        assert np.isfinite(r), r
        return r

    keys = ("q", "v", "lce", "a", "u")
    out["f32"] = dict(read={k: spread(x, y) for k, x, y in zip(keys, g32, g64)}, state={k: spread(x, y) for k, x, y in zip(keys, gs32, gs64)},
                      amp={k: float(x.abs().max()) / float(y.abs().max()) for k, x, y in zip(keys, gc64, g64)})
    gb = grads(torch.float64, wread=W, wstate=Ws)
    out["linear"] = max(spread(x, y + z) for x, y, z in zip(gb, g64, gs64))
    # the CPU engine's own float32 against float64 spread of the read at the same states, per value relative to its max (reported)
    info = body_info(BODY)
    lib_r = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD", "-DD16_X14_MUSCLE_READ"], no_varinit=True)
    xs = [t.cpu().numpy() for t in (q, v, w0, l, a, u)]
    rc = {prec: x14cpu.X14Cpu(lib_r, info["case"], prec).run_read(*xs)[1].astype(np.float64) for prec in (0, 1)}
    out["cpu_f32_vs_f64_lifted"] = [float(np.abs(rc[0][..., c] - rc[1][..., c]).max() / np.abs(rc[1][..., c]).max()) for c in range(4)]
print(json.dumps(out))
