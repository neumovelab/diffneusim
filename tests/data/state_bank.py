"""MuJoCo's mj_getState / mj_setState for the engine (dn.state_size, dn.get_state, dn.set_state, dn.diff.set_state) on M290C-SRC, from
states the engine reached under random controls. Run by tests/test_state_bank_gpu.py in a fresh process (one body per process).

Usage: state_bank.py body <n> <horizon>      the body alone; prints one JSON line:
  sizes, layout: state_size per element and for State.INTEGRATION; get_state's row is the elements in the order of their bits
  round_trip: set_state(get_state(...)[perm]) then get_state gives the permuted rows bit for bit (and each Data field); a [size]
      state sets every masked world to it
  untouched: worlds outside the mask, and elements outside the spec, keep their bits
  restore: worlds set to another world's State.INTEGRATION state step on as that world did (its next steps' states bit for bit)
  plants: per element left out of the spec, whether the restore check above fails (it must, for each)
  reset: dn.reset(q, act, lce) against set_state of the same state (v = 0, warm start 0): the set state and the next steps bit for bit
  grads: a taped window with diff.set_state in its middle against the same window without it: the unmasked worlds' action gradients
      bit for bit, the set worlds' gradients before the set exactly zero and after it those of a window started at the set state, the
      bank's gradient nonzero only in the rows the set worlds drew
  graph: the window with diff.set_state from pre-drawn tables at every step (diverged and reset worlds present), as per-step CUDA graphs
      replayed against the eager windows of two table sets: the action gradients, the final state and the divergence log bit for bit
  graph_set: dn.set_state captured in a graph, replayed with its state and mask rewritten in place, against eager set_state
  kernels: CUDA kernels per call (get_state, set_state with and without a mask, diff.set_state forward)
Usage: state_bank.py objects <n>              the body with a free sphere on its floor pair (State.OBJECT_ACTIVE): round trip,
  restore and the plant of the objects' mask"""
import json
import pathlib
import sys
import tempfile

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import diffneusim as dn  # noqa: E402

S = dn.State
MODE, N = sys.argv[1], int(sys.argv[2])
H = int(sys.argv[3]) if MODE == "body" else 0
BODY = "M290C-SRC"
gen = torch.Generator(device="cuda").manual_seed(7)


def rand(*s):
    return torch.rand(*s, generator=gen, device="cuda")


def perm(n):
    return torch.randperm(n, generator=gen, device="cuda")


def controls(m, k):
    return [0.05 + 0.3 * rand(N, m.nmus) for _ in range(k)]


def rollout(m, d, us, spec=S.INTEGRATION):
    """dn.step over the controls; the state after each step [k, n, size]"""
    out = []
    for u in us:
        dn.step(m, d, u)
        out.append(dn.get_state(m, d, spec))
    return torch.stack(out)


def start(m, d, steps=6):
    """every world from the standing pose, then `steps` control steps under its own random controls: rich, distinct states"""
    q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device="cuda")
    dn.reset(m, d, q0[None].repeat(N, 1), act=0.05 + 0.1 * rand(N, m.nmus))
    if steps:
        rollout(m, d, controls(m, steps))


def restore_check(m, d, s0, us, spec, k=3):
    """worlds set to the permuted states s0[p] (the elements of spec; the others scrambled first) step on as the worlds s0 came from:
    (bit for bit, worlds that differ)"""
    dn.set_state(m, d, s0, S.INTEGRATION)
    sp = dn.get_state(m, d, spec)                      # the same states in spec's layout
    ref = rollout(m, d, us[:k])
    p, scramble = perm(N), perm(N)
    dn.set_state(m, d, s0[scramble], S.INTEGRATION)
    dn.set_state(m, d, sp[p], spec)
    got = rollout(m, d, [u[p] for u in us[:k]])
    diff = (got != ref[:, p]).flatten(2).any(2).any(0)
    return bool(torch.equal(got, ref[:, p])), int(diff.sum())


def same(a, b):
    """bit for bit, a NaN equal to itself (a diverged world's values)"""
    it = {torch.float32: torch.int32, torch.float64: torch.int64}[a.dtype]
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.detach().contiguous().view(it), b.detach().contiguous().view(it))


def kernels(fn):
    """the CUDA kernels one call launches"""
    from torch.profiler import ProfilerActivity, profile, schedule
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA], schedule=schedule(wait=0, warmup=1, active=1)) as prof:
        fn()                                           # warms the profiler up: a trace can miss its first kernels after a long pause
        torch.cuda.synchronize()
        prof.step()
        fn()
        torch.cuda.synchronize()
    return sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA and "Memcpy" not in e.name and "Memset" not in e.name)


def body():
    m = dn.Model.load(BODY)
    d = dn.Data(m, n=N)
    start(m, d)
    out = {}
    els = [S.QPOS, S.QVEL, S.ACT, S.WARMSTART, S.FIBRE, S.OBJECT_ACTIVE]
    out["sizes"] = {e.name: dn.state_size(m, e) for e in els} | {"INTEGRATION": dn.state_size(m, S.INTEGRATION),
                                                                "want": [m.nq, m.nv, m.nmus, m.nv, m.nmus, 0]}
    s0 = dn.get_state(m, d, S.INTEGRATION)
    out["layout"] = bool(torch.equal(s0, torch.cat([d.q, d.v, d.act, d.warm, d.lce], 1)))

    # round trip
    p = perm(N)
    dn.set_state(m, d, s0[p], S.INTEGRATION)
    fields = torch.equal(d.q, s0[p, :m.nq]) and torch.equal(d.lce, s0[p, -m.nmus:])
    rt = bool(torch.equal(dn.get_state(m, d, S.INTEGRATION), s0[p])) and fields
    mask = rand(N) < 0.3
    dn.set_state(m, d, s0[3], S.INTEGRATION, mask)
    s1 = dn.get_state(m, d, S.INTEGRATION)
    one = bool(torch.equal(s1[mask], s0[3].expand(int(mask.sum()), -1))) and bool(torch.equal(s1[~mask], s0[p][~mask]))
    out["round_trip"] = dict(permuted=rt, one_state=one, masked=int(mask.sum()))

    # untouched: outside the mask, and outside the spec
    dn.set_state(m, d, s0, S.INTEGRATION)
    other = s0[perm(N)]
    mask = rand(N) < 0.4
    dn.set_state(m, d, other, S.INTEGRATION, mask)
    s1 = dn.get_state(m, d, S.INTEGRATION)
    dn.set_state(m, d, s0, S.INTEGRATION)
    sub = S.QPOS | S.ACT                               # (QVEL, WARMSTART and FIBRE outside the spec)
    dn.set_state(m, d, dn.get_state(m, d, sub)[perm(N)], sub, mask)
    s2 = dn.get_state(m, d, S.INTEGRATION)
    a0, a1 = m.nq + m.nv, m.nq + m.nv + m.nmus         # ACT's columns
    keep = torch.equal(s2[:, m.nq:a0], s0[:, m.nq:a0]) and torch.equal(s2[:, a1:], s0[:, a1:])
    moved = bool((s2[mask, :m.nq] != s0[mask, :m.nq]).any()) and bool((s2[mask, a0:a1] != s0[mask, a0:a1]).any())
    out["untouched"] = dict(outside_mask=bool(torch.equal(s1[~mask], s0[~mask])), inside_mask=bool(torch.equal(s1[mask], other[mask])),
                            outside_spec=bool(keep), spec_set=moved, spec_outside_mask=bool(torch.equal(s2[~mask], s0[~mask])),
                            masked=int(mask.sum()))

    # restore, and the plants
    us = controls(m, 4)
    out["restore"] = restore_check(m, d, s0, us, S.INTEGRATION)
    out["plants"] = {e.name: restore_check(m, d, s0, us, S.INTEGRATION & ~e) for e in (S.QPOS, S.QVEL, S.ACT, S.WARMSTART, S.FIBRE)}

    # dn.reset against set_state of the same state
    src = s0[perm(N)]
    qr, ar, lr = src[:, :m.nq], src[:, m.nq + m.nv:m.nq + m.nv + m.nmus], src[:, -m.nmus:]
    mask = rand(N) < 0.5
    dn.set_state(m, d, s0, S.INTEGRATION)
    dn.reset(m, d, qr.contiguous(), mask=mask, act=ar.contiguous(), lce=lr.contiguous(), allow_rom_excess=True)
    x1 = dn.get_state(m, d, S.INTEGRATION)
    t1 = rollout(m, d, us[:3])
    dn.set_state(m, d, s0, S.INTEGRATION)
    z = torch.zeros(N, m.nv, device="cuda")
    dn.set_state(m, d, torch.cat([qr, z, ar, z, lr], 1), S.INTEGRATION, mask)
    x2 = dn.get_state(m, d, S.INTEGRATION)
    t2 = rollout(m, d, us[:3])
    out["reset"] = dict(state=bool(torch.equal(x1, x2)), steps=bool(torch.equal(t1, t2)), masked=int(mask.sum()))

    out["grads"] = grads(m, d, s0)
    out["graph"] = graph(m, d, s0)
    out["graph_set"] = graph_set(m, d, s0)
    mask = rand(N) < 0.3
    x = (d.q, d.v, d.lce, d.act, d.warm)
    out["kernels"] = dict(get_state=kernels(lambda: dn.get_state(m, d, S.INTEGRATION)),
                          set_state=kernels(lambda: dn.set_state(m, d, s0, S.INTEGRATION, mask)),
                          set_state_all=kernels(lambda: dn.set_state(m, d, s0, S.INTEGRATION)),
                          diff_set_state=kernels(lambda: dn.diff.set_state(m, x, s0, S.INTEGRATION, mask)))
    print(json.dumps(out), flush=True)


def window(m, tape, x, us, hook=None):
    """one taped window from x over us (hook(k, x) -> x after step k); the loss: the last state's pelvis height and root velocity"""
    tape.reset()
    for k, u in enumerate(us):
        tape.window.t = k
        x = dn.diff.step(m, tape, *x[:4], u, x[4])
        if hook is not None:
            x = hook(k, x)
    return x, x[0][:, 2].sum() + 0.1 * x[1][:, :3].sum()


def grads(m, d, s0):
    """the set worlds' cotangent cut, every other world's kept"""
    tape = dn.Tape(m, d, horizon=H)
    x0 = tuple(t.clone() for t in (d.q, d.v, d.lce, d.act, d.warm))
    us = controls(m, H)
    j = H // 2                                         # the set comes after step j - 1, before step j
    mask = rand(N) < 0.3
    bank = s0[perm(N)].clone().requires_grad_(True)

    def run(hook, x, uu):
        uu = [u.clone().requires_grad_(True) for u in uu]
        _, loss = window(m, tape, x, uu, hook)
        loss.backward()
        tape.window.t = len(uu)
        tape.reset()
        return [u.grad for u in uu]

    ref = run(None, x0, us)
    got = run(lambda k, x: dn.diff.set_state(m, x, bank, S.INTEGRATION, mask) if k == j - 1 else x, x0, us)
    with torch.no_grad():                              # the window started at the set state, from step j
        xs = dn.diff.set_state(m, x0, bank.detach(), S.INTEGRATION)
    later = run(None, xs, us[j:])
    kept = all(torch.equal(g[~mask], r[~mask]) for g, r in zip(got, ref))
    cut = all(bool((g[mask] == 0).all()) for g in got[:j])
    fresh = all(torch.equal(g[mask], r[mask]) for g, r in zip(got[j:], later))
    rows = bank.grad.abs().sum(1) != 0
    return dict(kept=kept, cut=cut, after_set=fresh, set_worlds=int(mask.sum()),
                ref_nonzero_before=all(bool((r[mask] != 0).any()) for r in ref[:j]), bank_rows=bool(torch.equal(rows, mask)))


def graph(m, d, s0):
    """the taped window with diff.set_state from pre-drawn tables at every step, eager and as per-step CUDA graphs"""
    import gc
    tape = dn.Tape(m, d, horizon=H, allow_cut=True, allow_diverged=True, diverged_grad="drop", on_adjoint_flag="drop_world",
                   max_dropped=N * 1000)
    win = tape.window
    K = 32
    bank = s0[perm(N)[:K]].clone()
    bank[0, m.nq + 6:m.nq + 12] = 5e4                  # a bank row that diverges: its hinges' speeds past pi / h
    x0 = tuple(t.clone() for t in (d.q, d.v, d.lce, d.act, d.warm))
    x0[1][:4, 6:12] = 5e4                              # and four worlds that start diverging
    us = controls(m, H)
    tabs = [(torch.randint(0, K, (H, N), generator=gen, device="cuda"), rand(H, N) < 0.15) for _ in range(2)]
    for idx, mk in tabs:
        idx[:, :8] = 0                                 # worlds 0..7 reset to the diverging row at every step
        mk[:, :8] = True
    idx_t, mask_t = tabs[0][0].clone(), tabs[0][1].clone()   # the tables the slots read (rewritten in place between windows)
    E2 = torch.zeros(N, m.nq, device="cuda")
    E2[:, 2] = 1.0

    def slot(k, q, v, lce, a, w, u):
        win.t = k
        x = dn.diff.step(m, tape, q, v, lce, a, u, w)
        return dn.diff.set_state(m, x, bank[idx_t[k]], S.INTEGRATION, mask_t[k])

    def diverged(first):
        return [dict(worlds=e["worlds"], last_step=e["last_step"]) for e in win.diverged[first:]]

    eager = []
    for idx, mk in tabs:
        idx_t.copy_(idx)
        mask_t.copy_(mk)
        uu = [u.clone().requires_grad_(True) for u in us]
        x = x0
        for k in range(H):
            x = slot(k, *x[:5], uu[k])
        (x[0] * E2).sum().backward()
        n0 = len(win.diverged)
        win.t = H
        tape.reset()
        eager.append(dict(grads=[u.grad.clone() for u in uu], final=[t.detach().clone() for t in x], diverged=diverged(n0)))
    idx_t.copy_(tabs[0][0])
    mask_t.copy_(tabs[0][1])

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):                      # warm-ups on a side stream (make_graphed_callables's scheme)
        x = [t.clone() for t in x0]
        for k in range(H):
            ins = tuple(t.detach().requires_grad_(k > 0 and i < 4) for i, t in enumerate(x)) + (us[k].clone().requires_grad_(True),)
            o = slot(k, *ins)
            og = tuple(t for t in o if t.requires_grad)
            torch.autograd.grad(og, tuple(t for t in ins if t.requires_grad), grad_outputs=tuple(torch.ones_like(t) for t in og))
            x = [t.detach() for t in o]
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    win.t = H
    tape.reset()
    del x, ins, o, og
    win.diverged.clear()

    pool = torch.cuda.graph_pool_handle()
    fwd = [torch.cuda.CUDAGraph() for _ in range(H)]
    bwd = [torch.cuda.CUDAGraph() for _ in range(H)]
    xs = [t.clone() for t in x0]
    ust = [u.clone().requires_grad_(True) for u in us]
    s_in, s_out = [], []
    gc.collect()
    torch.cuda.empty_cache()
    for k in range(H):
        ins = (tuple(t.detach() for t in xs) if k == 0 else tuple(t.detach().requires_grad_(i < 4) for i, t in enumerate(s_out[k - 1]))) + (ust[k],)
        with torch.cuda.graph(fwd[k], pool=pool):
            o = slot(k, *ins)
        s_in.append(ins)
        s_out.append(o)
    s_go, s_gi = [None] * H, [None] * H
    for k in reversed(range(H)):
        og = tuple(t for t in s_out[k] if t.requires_grad)
        go = tuple(torch.zeros_like(t) for t in og)
        with torch.cuda.graph(bwd[k], pool=pool):
            gi = torch.autograd.grad(og, tuple(t for t in s_in[k] if t.requires_grad), grad_outputs=go)
        s_go[k], s_gi[k] = go, gi
    torch.cuda.synchronize()
    win.t = H
    tape.reset()
    win.diverged.clear()

    reps = []
    for r, which in enumerate((0, 1, 0, 1)):
        idx_t.copy_(tabs[which][0])
        mask_t.copy_(tabs[which][1])
        for t, t0 in zip(xs, x0):
            t.copy_(t0)
        for k in range(H):
            fwd[k].replay()
        for k in reversed(range(H)):
            go = s_go[k]
            if k == H - 1:
                go[0].copy_(E2)
                for g in go[1:]:
                    g.zero_()
            else:
                for g, gn in zip(go, s_gi[k + 1][:4]):
                    g.copy_(gn)
            bwd[k].replay()
        torch.cuda.synchronize()
        n0 = len(win.diverged)
        win.t = H
        tape.reset()
        e = eager[which]
        reps.append(dict(tables=which, grads=all(same(s_gi[k][-1], e["grads"][k]) for k in range(H)),
                         final=all(same(a, b) for a, b in zip(s_out[H - 1], e["final"])),
                         diverged=diverged(n0) == e["diverged"]))
    return dict(replays=reps, eager_diverged=[len(e["diverged"][0]["worlds"]) if e["diverged"] else 0 for e in eager],
                eager_resets=[int(mk.sum()) for _, mk in tabs])


def graph_set(m, d, s0):
    """dn.set_state captured in a graph; its state and mask rewritten in place before each replay"""
    st, mk = s0.clone(), torch.zeros(N, dtype=torch.bool, device="cuda")
    dn.set_state(m, d, s0, S.INTEGRATION)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        dn.set_state(m, d, st, S.INTEGRATION, mk)
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        dn.set_state(m, d, st, S.INTEGRATION, mk)
    ok = []
    for _ in range(3):
        before = dn.get_state(m, d, S.INTEGRATION)
        st.copy_(s0[perm(N)])
        mk.copy_(rand(N) < 0.5)
        g.replay()
        got = dn.get_state(m, d, S.INTEGRATION)
        dn.set_state(m, d, before, S.INTEGRATION)
        dn.set_state(m, d, st, S.INTEGRATION, mk)
        ok.append(bool(torch.equal(got, dn.get_state(m, d, S.INTEGRATION))) and int(mk.sum()) > 0)
    return ok


def objects():
    from diffneusim.objects import Object, write_model
    path = write_model(pathlib.Path(tempfile.mkdtemp()) / "sphere.dnmodel", BODY, [Object.sphere("ball", radius=0.1, mass=0.4, inertia="shell")],
                       [dict(object="ball", with_="floor", law="soft")])
    m = dn.Model.load(path)
    d = dn.Data(m, n=N)
    start(m, d, steps=0)
    o = m.object("ball")
    pos = torch.stack([1.0 + rand(N), rand(N) - 0.5, 0.3 + rand(N)], 1)
    dn.reset(m, d, d.q[:, :m.nq_body].contiguous(), objects={"ball": dict(pos=pos, linvel=rand(N, 3) - 0.5, angvel=rand(N, 3))},
             object_active=rand(N, 1) < 0.5)
    rollout(m, d, controls(m, 3))
    out = dict(sizes=dict(OBJECT_ACTIVE=dn.state_size(m, S.OBJECT_ACTIVE), INTEGRATION=dn.state_size(m, S.INTEGRATION),
                          want=m.nq + 2 * m.nv + 2 * m.nmus + 1, nq=m.nq, nq_body=m.nq_body))
    s0 = dn.get_state(m, d, S.INTEGRATION)
    out["active_column"] = bool(torch.equal(s0[:, -1], d.object_active[:, 0].float()))
    out["inactive"] = int((~d.object_active[:, 0]).sum())
    p = perm(N)
    dn.set_state(m, d, s0[p], S.INTEGRATION)
    out["round_trip"] = bool(torch.equal(dn.get_state(m, d, S.INTEGRATION), s0[p])) and bool(torch.equal(d.object_active, s0[p, -1:] != 0))
    us = controls(m, 4)
    out["restore"] = restore_check(m, d, s0, us, S.INTEGRATION)
    out["plant_object_active"] = restore_check(m, d, s0, us, S.INTEGRATION & ~S.OBJECT_ACTIVE)
    out["ball_moves"] = bool((rollout(m, d, us[:1])[0, :, o["qadr"]:o["qadr"] + 3] != s0[:, o["qadr"]:o["qadr"] + 3]).any())
    print(json.dumps(out), flush=True)


body() if MODE == "body" else objects()
