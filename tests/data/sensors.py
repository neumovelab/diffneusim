"""The model's sensors on the GPU (diffneusim.sensors, bindings/sensor14_ext.cu) on M356C-SRC with tests/test_sensors.py's sensors. Run by
tests/test_sensors_gpu.py in a fresh process (one body per process). Prints one JSON line.

Usage: sensors.py accuracy <n>
  States: the engine's own (worlds stepped from the standing pose under random controls) and the random states of test_sensors.py.
  forward / adjoint: per world, the float32 kernels' error against the float64 reference (tests/sensor_ref.py) beside today's float32
      error (the same reference's arithmetic in float32: eager torch, autograd), judged by tests/speed_rule.py (median <= 2x today's,
      no world over 10x max(today's, 1e-5)); per sensor type the same; the float64 kernels' largest error against the reference
  fd: central differences of the float64 kernel's forward along random directions of (q, v) against its VJP, at spot worlds
  plants: the rule refuses a forward with one sensor's frame swapped (objtype) and a backward with one sensor's cotangent zeroed
  far: the adjoint by the same rule at the same states with the root moved 50 m in the plane (FAR), and the zeroed cotangent refused
  kernels: CUDA kernels per forward call and per backward call
  step: dn.step's d.sensordata against the reference at the state the step ended in
Usage: sensors.py objects <n> <horizon>
  The copy with sensors and the same copy with a free sphere on its floor pair (it steps apart from the body): dn.step's
  d.sensordata, and a taped window's sensordata and action gradients (its loss reading the sensors), bit for bit the same
Usage: sensors.py graph <n> <horizon>
  A copy with a Newton cap of 2 (capped solves) and the sensors; a taped window whose loss reads every step's sensordata, with
  diverged worlds planted and the tape dropping diverged and capped worlds' gradients; eager, then per-step CUDA graphs replayed:
  every replay's action gradients and sensordata against the eager window's bit for bit, the rare paths' counts, the kernels per step
Usage: sensors.py plain <n> <horizon>
  The shipped model and the copy with sensors: one taped window each, its loss not reading the sensors: the final state and the action
  gradients bit for bit, and the kernels each launches (the copy: the sensors' forward kernel more per step, and no backward kernel
  since nothing reads them). With SENSORS_DUMP=<file> the shipped model's window is saved there, for another tree's to compare
Usage: sensors.py ceiling <n> <horizon>
  diffneusim.checks.engine_ceiling on the shipped model and on the copy with sensors (which diff.step gives a sixth output): both
  rates, and the kernels of one ceiling window (checks.ceiling_window) on each: the copy's are the shipped model's plus the sensors'
  forward kernel once per step, and no backward kernel (the window's loss does not read the sensors)"""
import json
import os
import pathlib
import sys
import tempfile

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import diffneusim as dn  # noqa: E402
from speed_rule import _rule, world_error  # noqa: E402


def passes(e, e_today):
    """tests/speed_rule.py's rule on per-world errors: the median at most 2x today's, no world over 10x max(today's, 1e-5)"""
    return _rule(e.detach().double().flatten().cpu(), e_today.detach().double().flatten().cpu())[0]

MODE = sys.argv[1]
N = int(sys.argv[2])
H = int(sys.argv[3]) if len(sys.argv) > 3 else 0
gen = torch.Generator(device="cuda").manual_seed(1208)
FAR = (40.0, -30.0)   # accuracy's far states: the root moved 50 m in the plane


def rand(*s, dtype=torch.float32):
    return torch.rand(*s, generator=gen, device="cuda", dtype=dtype)


def model(option=None):
    from test_sensors import SENSORS, model_with
    return dn.Model.load(model_with(SENSORS, option=option))


def stepped_states(m, d, k=6):
    q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device="cuda")
    dn.reset(m, d, q0[None].repeat(d.n, 1), act=0.05 + 0.1 * rand(d.n, m.nmus))
    d.v.copy_(0.5 * (rand(d.n, m.nv) - 0.5))
    for _ in range(k):
        dn.step(m, d, 0.05 + 0.4 * rand(d.n, m.nmus), allow_diverged=True)
    return d.q.clone(), d.v.clone()


def same(a, b):
    """bit for bit, a NaN equal to itself (a diverged world's values)"""
    it = {torch.float32: torch.int32, torch.float64: torch.int64}[a.dtype]
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.detach().contiguous().view(it), b.detach().contiguous().view(it))


def kernels(fn):
    from torch.profiler import ProfilerActivity, profile, schedule
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA], schedule=schedule(wait=0, warmup=1, active=1)) as prof:
        fn()                                           # warms the profiler up: a trace can miss its first kernels after a long pause
        torch.cuda.synchronize()
        prof.step()
        fn()
        torch.cuda.synchronize()
    names = {}
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA and "Memcpy" not in e.name and "Memset" not in e.name:
            names[e.name] = names.get(e.name, 0) + 1
    return names


def accuracy():
    from sensor_ref import Ref
    from test_sensors import states
    from diffneusim.sensors import Sensors
    m = model()
    d = dn.Data(m, n=N)
    qa, va = stepped_states(m, d)
    qb, vb = states(m, N, 7)
    q32 = torch.cat([qa, qb.float().cuda()])
    v32 = torch.cat([va, vb.float().cuda()])
    ok = torch.isfinite(q32).all(1) & torch.isfinite(v32).all(1)
    q32, v32 = q32[ok].contiguous(), v32[ok].contiguous()
    n = q32.shape[0]
    q64, v64 = q32.double(), v32.double()
    R = Ref(m)
    s32, s64 = d.sensors, Sensors(m, torch.float64, "cuda")
    out = dict(worlds=n)

    def fwd(S, q, v):
        return S.forward(q, v, torch.empty(q.shape[0], m.nsensordata, dtype=q.dtype, device="cuda"))

    def bwd(S, q, v, g):
        return S.backward(q, v, g, torch.zeros_like(q), torch.zeros_like(v))

    def ref_vjp(q, v, g):
        q, v = q.clone().requires_grad_(True), v.clone().requires_grad_(True)
        return torch.autograd.grad((R.sensors(q, v) * g).sum(), (q, v))

    ref = R.sensors(q64, v64)
    today = R.sensors(q32, v32)
    got = fwd(s32, q32, v32)
    e_t, e_n = world_error(today, ref), world_error(got, ref)
    out["forward"] = dict(passes=bool(passes(e_n, e_t)), median_today=float(e_t.median()), median=float(e_n.median()),
                          worst_ratio=float((e_n / e_t.clamp_min(1e-5)).max()), f64=float((fwd(s64, q64, v64) - ref).abs().max()))
    per = {}
    for t in ("framepos", "framequat", "framelinvel", "frameangvel", "subtreecom", "distance"):
        cols = [c for s in m.sensors if s["type"] == t for c in range(s["adr"], s["adr"] + s["dim"])]
        a, b = world_error(got[:, cols], ref[:, cols]), world_error(today[:, cols], ref[:, cols])
        per[t] = dict(passes=bool(passes(a, b)), median=float(a.median()), median_today=float(b.median()))
    out["forward_by_type"] = per
    g64 = torch.randn(n, m.nsensordata, generator=gen, device="cuda", dtype=torch.float64)
    g32 = g64.float()
    rq, rv = ref_vjp(q64, v64, g64)
    tq, tv = ref_vjp(q32, v32, g32)
    kq, kv = bwd(s32, q32, v32, g32)
    ref_g, today_g, got_g = torch.cat([rq, rv], 1), torch.cat([tq, tv], 1), torch.cat([kq, kv], 1)
    e_t, e_n = world_error(today_g, ref_g), world_error(got_g, ref_g)
    k64 = torch.cat(bwd(s64, q64, v64, g64), 1)
    out["adjoint"] = dict(passes=bool(passes(e_n, e_t)), median_today=float(e_t.median()), median=float(e_n.median()),
                          worst_ratio=float((e_n / e_t.clamp_min(1e-5)).max()),
                          f64=float(((k64 - ref_g).norm(dim=1) / ref_g.norm(dim=1)).max()))
    per = {}
    for t in ("framepos", "framequat", "framelinvel", "frameangvel", "subtreecom", "distance"):
        gt = torch.zeros_like(g64)
        for s in m.sensors:
            if s["type"] == t:
                gt[:, s["adr"]:s["adr"] + s["dim"]] = g64[:, s["adr"]:s["adr"] + s["dim"]]
        a = torch.cat(ref_vjp(q64, v64, gt), 1)
        b = torch.cat(ref_vjp(q32, v32, gt.float()), 1)
        c = torch.cat(bwd(s32, q32, v32, gt.float()), 1)
        ok_w = a.norm(dim=1) > 0
        e1, e0 = world_error(c[ok_w], a[ok_w]), world_error(b[ok_w], a[ok_w])
        per[t] = dict(passes=bool(passes(e1, e0)), median=float(e1.median()), median_today=float(e0.median()), worlds=int(ok_w.sum()))
    out["adjoint_by_type"] = per

    # central differences of the float64 kernel along random directions (quaternions moved along their sphere's tangent)
    fd = []
    from diffneusim.engine.step14 import Chart14
    law = json.loads(pathlib.Path(m.law_path).read_text())
    C = Chart14(law)
    gk_q, gk_v = bwd(s64, q64, v64, g64)
    for w in range(0, n, max(1, n // 16)):
        dq = torch.randn(1, m.nq, generator=gen, device="cuda", dtype=torch.float64)
        for qa_, _ in C.quats:
            qq = q64[w:w + 1, qa_:qa_ + 4]
            dq[:, qa_:qa_ + 4] -= (dq[:, qa_:qa_ + 4] * qq).sum(1, keepdim=True) * qq
        dv = torch.randn(1, m.nv, generator=gen, device="cuda", dtype=torch.float64)
        eps = 1e-6
        fp = fwd(s64, (q64[w:w + 1] + eps * dq).contiguous(), (v64[w:w + 1] + eps * dv).contiguous())
        fm = fwd(s64, (q64[w:w + 1] - eps * dq).contiguous(), (v64[w:w + 1] - eps * dv).contiguous())
        num = float(((fp - fm) / (2 * eps) * g64[w:w + 1]).sum())
        ana = float((gk_q[w:w + 1] * dq).sum() + (gk_v[w:w + 1] * dv).sum())
        fd.append(abs(num - ana) / max(abs(ana), 1e-12))
    out["fd"] = dict(worlds=len(fd), worst=max(fd), median=float(np.median(fd)))

    # plants: one sensor's frame swapped; one sensor's cotangent zeroed
    k = next(i for i, s in enumerate(m.sensors) if s["type"] == "framelinvel" and s["objtype"] == 0)
    s32.sint[k, 1] = 1
    bad = fwd(s32, q32, v32)
    s32.sint[k, 1] = 0
    gz = g32.clone()
    sq = next(s for s in m.sensors if s["type"] == "framequat")
    gz[:, sq["adr"]:sq["adr"] + 4] = 0
    badg = torch.cat(bwd(s32, q32, v32, gz), 1)
    out["plants"] = dict(frame_swapped=bool(passes(world_error(bad, ref), world_error(today, ref))),
                         cotangent_zeroed=bool(passes(world_error(badg, ref_g), world_error(today_g, ref_g))))

    # far: the same states with the root moved FAR in the plane (the backward's lever arms, differences of world positions, are not
    # rounded at the root's distance); the adjoint against the float64 reference at the moved states by the same rule, and the plant
    far_q32 = q32.clone()
    far_q32[:, 0] += FAR[0]
    far_q32[:, 1] += FAR[1]
    far_q64 = far_q32.double()
    fr, ft, fk = (torch.cat(x, 1) for x in (ref_vjp(far_q64, v64, g64), ref_vjp(far_q32, v32, g32), bwd(s32, far_q32, v32, g32)))
    e_t, e_n = world_error(ft, fr), world_error(fk, fr)
    fz = torch.cat(bwd(s32, far_q32, v32, gz), 1)
    out["far"] = dict(passes=bool(passes(e_n, e_t)), median_today=float(e_t.median()), median=float(e_n.median()),
                      worst=float(e_n.max()), worst_today=float(e_t.max()), cotangent_zeroed=bool(passes(world_error(fz, fr), e_t)))
    zq, zv, so = torch.zeros_like(q32), torch.zeros_like(v32), torch.empty(n, m.nsensordata, device="cuda")   # (made outside the counts)
    out["kernels"] = dict(forward=kernels(lambda: s32.forward(q32, v32, so)), backward=kernels(lambda: s32.backward(q32, v32, g32, zq, zv)))

    # dn.step writes d.sensordata at its end state
    dn.step(m, d, 0.05 + 0.4 * rand(d.n, m.nmus), allow_diverged=True)
    fin = torch.isfinite(d.q).all(1) & torch.isfinite(d.v).all(1)
    r = R.sensors(d.q.double(), d.v.double())
    out["step"] = dict(err=float(world_error(d.sensordata[fin], r[fin]).max()), worlds=int(fin.sum()))
    print(json.dumps(out), flush=True)


def window_eager(m, tape, x0, us, C):
    """one window of taped steps; the loss: every step's sensordata against C [H, n, nsd] (C None: not read), and the last pelvis
    height"""
    win = tape.window
    tape.reset()
    us = [u.clone().requires_grad_(True) for u in us]
    x, loss, sens = x0, 0.0, []
    for k in range(len(us)):
        win.t = k
        o = dn.diff.step(m, tape, *x[:4], us[k], x[4])
        x = o[:5]
        if m.nsensordata:
            sens.append(o[5].detach().clone())
            if C is not None:
                loss = loss + (o[5] * C[k]).sum()
    loss = loss + x[0][:, 2].sum()
    loss.backward()
    win.t = len(us)
    return [u.grad.clone() for u in us], [t.detach().clone() for t in x], sens


def plain():
    """the shipped model and the copy with sensors: bit for bit with a loss that does not read them; the kernels each launches"""
    m1 = model()
    m0 = dn.Model.load("M356C-SRC")
    out = {}
    res = {}
    for tag, m in (("plain", m0), ("sensors", m1)):
        d = dn.Data(m, n=N)
        q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device="cuda")
        g = torch.Generator(device="cuda").manual_seed(5)
        dn.reset(m, d, q0[None].repeat(N, 1), act=0.05 + 0.1 * torch.rand(N, m.nmus, generator=g, device="cuda"))
        us = [0.05 + 0.4 * torch.rand(N, m.nmus, generator=g, device="cuda") for _ in range(H)]
        tape = dn.Tape(m, d, horizon=H)
        x0 = tuple(t.clone() for t in (d.q, d.v, d.lce, d.act, d.warm))
        gr, xf, _ = window_eager(m, tape, x0, us, None)
        tape.reset()
        res[tag] = (gr, xf)
        out[f"kernels_{tag}"] = kernels(lambda: (window_eager(m, tape, x0, us, None), tape.reset()))
        if tag == "plain" and os.environ.get("SENSORS_DUMP"):
            torch.save(dict(grads=[x.cpu() for x in gr], final=[x.cpu() for x in xf]), os.environ["SENSORS_DUMP"])
    out["bit_for_bit"] = all(same(a, b) for a, b in zip(res["plain"][0] + res["plain"][1], res["sensors"][0] + res["sensors"][1]))
    a, b = out["kernels_plain"], out["kernels_sensors"]
    out["extra_kernels"] = {k: b.get(k, 0) - a.get(k, 0) for k in set(a) | set(b) if b.get(k, 0) != a.get(k, 0)}
    out["sensor_kernels_plain"] = {k: v for k, v in a.items() if "sens" in k}
    print(json.dumps(out), flush=True)


def ceiling():
    from diffneusim import checks
    out = {}
    for tag, m in (("plain", dn.Model.load("M356C-SRC")), ("sensors", model())):
        window, tape = checks.ceiling_window(m, N, horizon=H)
        out[f"kernels_{tag}"] = kernels(window)
        tape.reset()
        out[f"rate_{tag}"] = checks.engine_ceiling(m, N, horizon=H, reps=2)
    a, b = out["kernels_plain"], out["kernels_sensors"]
    out["extra_kernels"] = {k: b.get(k, 0) - a.get(k, 0) for k in set(a) | set(b) if b.get(k, 0) != a.get(k, 0)}
    print(json.dumps(out), flush=True)


def graph():
    import gc
    m = model(option={"iterations": 2})
    d = dn.Data(m, n=N)
    stepped_states(m, d, k=2)
    tape = dn.Tape(m, d, horizon=H, allow_cut=True, allow_diverged=True, diverged_grad="drop", on_adjoint_flag="drop_world",
                   max_dropped=N * 1000, capped_gradients="drop")
    win = tape.window
    x0 = tuple(t.clone() for t in (d.q, d.v, d.lce, d.act, d.warm))
    x0[1][:4, 6:12] = 5e4                              # four worlds that diverge
    us = [0.05 + 0.4 * rand(N, m.nmus) for _ in range(H)]
    C = torch.randn(H, N, m.nsensordata, generator=gen, device="cuda")
    E2 = torch.zeros(N, m.nq, device="cuda")
    E2[:, 2] = 1.0

    def slot(k, q, v, lce, a, w, u):
        win.t = k
        return dn.diff.step(m, tape, q, v, lce, a, u, w)

    def logs(n0, c0):
        return ([dict(worlds=e["worlds"], last_step=e["last_step"]) for e in win.diverged[n0:]],
                [dict(step=e["step"], worlds=e["worlds"], dropped=e["dropped"]) for e in win.capped_log[c0:]])

    # eager: the forwards' sensordata and the action gradients, the loss sum_k <C_k, s_k> + the last pelvis height
    n0, c0 = len(win.diverged), len(win.capped_log)
    tape.reset()
    uu = [u.clone().requires_grad_(True) for u in us]
    x, loss, sens = x0, 0.0, []
    for k in range(H):
        o = slot(k, *x[:5], uu[k])
        x = o[:5]
        sens.append(o[5].detach().clone())
        loss = loss + (o[5] * C[k]).sum()
    (loss + (x[0] * E2).sum()).backward()
    win.t = H
    tape.reset()
    eager = dict(grads=[u.grad.clone() for u in uu], sens=sens, logs=logs(n0, c0))
    kn = kernels(lambda: (window_eager(m, tape, x0, us, C), tape.reset()))

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        xs = [t.clone() for t in x0]
        for k in range(H):
            ins = tuple(t.detach().requires_grad_(k > 0 and i < 4) for i, t in enumerate(xs)) + (us[k].clone().requires_grad_(True),)
            o = slot(k, *ins)
            og = tuple(t for t in o if t.requires_grad)
            torch.autograd.grad(og, tuple(t for t in ins if t.requires_grad), grad_outputs=tuple(torch.ones_like(t) for t in og))
            xs = [t.detach() for t in o[:5]]
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    win.t = H
    tape.reset()
    win.diverged.clear()
    win.capped_log.clear()
    del xs, ins, o, og

    pool = torch.cuda.graph_pool_handle()
    fwd = [torch.cuda.CUDAGraph() for _ in range(H)]
    bwd = [torch.cuda.CUDAGraph() for _ in range(H)]
    xs = [t.clone() for t in x0]
    ust = [u.clone().requires_grad_(True) for u in us]
    s_in, s_out = [], []
    gc.collect()
    torch.cuda.empty_cache()
    for k in range(H):
        ins = (tuple(t.detach() for t in xs) if k == 0 else tuple(t.detach().requires_grad_(i < 4) for i, t in enumerate(s_out[k - 1][:5])))
        ins = ins + (ust[k],)
        with torch.cuda.graph(fwd[k], pool=pool):
            o = slot(k, *ins)
        s_in.append(ins)
        s_out.append(o)
    s_go, s_gi = [None] * H, [None] * H
    for k in reversed(range(H)):
        og = tuple(t for t in s_out[k] if t.requires_grad)   # q1, v1, lce1, a1, sensordata1
        go = tuple(torch.zeros_like(t) for t in og)
        with torch.cuda.graph(bwd[k], pool=pool):
            gi = torch.autograd.grad(og, tuple(t for t in s_in[k] if t.requires_grad), grad_outputs=go)
        s_go[k], s_gi[k] = go, gi
    torch.cuda.synchronize()
    win.t = H
    tape.reset()
    win.diverged.clear()
    win.capped_log.clear()

    reps = []
    for r in range(3):
        for t, t0 in zip(xs, x0):
            t.copy_(t0)
        for k in range(H):
            fwd[k].replay()
        for k in reversed(range(H)):
            go = s_go[k]
            go[4].copy_(C[k])                             # the sensors' cotangent
            if k == H - 1:
                go[0].copy_(E2)
                for g in go[1:4]:
                    g.zero_()
            else:
                for g, gn in zip(go[:4], s_gi[k + 1][:4]):
                    g.copy_(gn)
            bwd[k].replay()
        torch.cuda.synchronize()
        n0, c0 = len(win.diverged), len(win.capped_log)
        win.t = H
        tape.reset()
        reps.append(dict(grads=all(same(s_gi[k][-1], eager["grads"][k]) for k in range(H)),
                         sens=all(same(s_out[k][5], eager["sens"][k]) for k in range(H)),
                         logs=logs(n0, c0) == eager["logs"]))
    div, cap = eager["logs"]
    print(json.dumps(dict(replays=reps, diverged=sum(len(e["worlds"]) for e in div), capped=sum(len(e["worlds"]) for e in cap),
                          capped_dropped=sum(sum(e["dropped"]) for e in cap),
                          sensor_kernels={k: v for k, v in kn.items() if "sens" in k}, kernels_per_window=sum(kn.values()))), flush=True)


def objects():
    """the sensors on a model with a floor object: the body's readings and gradients those of the model without it"""
    from diffneusim.objects import Object, write_model
    from test_sensors import SENSORS
    import tempfile
    path = write_model(pathlib.Path(tempfile.mkdtemp()) / "sphere_sensors.dnmodel", "M356C-SRC",
                       [Object.sphere("ball", radius=0.1, mass=0.4, inertia="shell")], [dict(object="ball", with_="floor", law="soft")],
                       sensor=SENSORS)
    res = {}
    for tag, m in (("sensors", model()), ("objects", dn.Model.load(path))):
        d = dn.Data(m, n=N)
        q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device="cuda")
        g = torch.Generator(device="cuda").manual_seed(9)
        kw = dict(objects={"ball": dict(pos=[2.0, 0.0, 0.5], linvel=[0.0, 1.0, 0.0])}) if m.objects else {}
        dn.reset(m, d, q0[None].repeat(N, 1), act=0.05 + 0.1 * torch.rand(N, m.nmus, generator=g, device="cuda"), **kw)
        us = [0.05 + 0.4 * torch.rand(N, m.nmus, generator=g, device="cuda") for _ in range(H)]
        C = torch.randn(H, N, m.nsensordata, generator=g, device="cuda")
        dn.step(m, d, us[0])
        s_step = d.sensordata.clone()
        tape = dn.Tape(m, d, horizon=H)
        x0 = tuple(t.clone() for t in (d.q, d.v, d.lce, d.act, d.warm))
        gr, xf, sens = window_eager(m, tape, x0, us, C)
        tape.reset()
        res[tag] = (s_step, gr, sens, xf[0][:, :m.nq_body])
    a, b = res["sensors"], res["objects"]
    print(json.dumps(dict(step=same(a[0], b[0]), grads=all(same(x, y) for x, y in zip(a[1], b[1])),
                          sens=all(same(x, y) for x, y in zip(a[2], b[2])), body=same(a[3], b[3]),
                          nonzero=bool(any((x != 0).any() for x in a[1])))), flush=True)


{"accuracy": accuracy, "graph": graph, "plain": plain, "objects": objects, "ceiling": ceiling}[MODE]()
