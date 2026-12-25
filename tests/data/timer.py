"""The engine's timer (Data(m, n, timer=True)) on a taped window, eager and as per-step CUDA graphs. Run by tests/test_timer_gpu.py
in a fresh process (one body per process).

Prints one JSON line:
  loaded_without: whether the timer's extension was loaded before any Data asked for a timer (it must not be)
  extra_kernels: the kernels a window launches with the timer on that it does not launch with it off ({name: count})
  bit_for_bit: the window's final state and action gradients with the timer on equal those with it off
  eager: {stage: [seconds, calls]} after one eager window of H steps; wall_s: that window's wall time
  engine_kernel_s: the engine's own kernels' GPU time in that window (torch.profiler, by the __global__ names in its sources)
  after_step: the counts after a reset_timer() and 3 calls of dn.step
  replays: per replayed window of the captured graphs, the counts and whether its action gradients are the eager window's bit for bit
Usage: timer.py <n> <horizon>"""
import gc
import json
import pathlib
import re
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import diffneusim as dn  # noqa: E402
from diffneusim._paths import ROOT as PKG  # noqa: E402

N, H = int(sys.argv[1]), int(sys.argv[2])
m = dn.Model.load("M290C-SRC")
q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device="cuda")
gen = torch.Generator(device="cuda").manual_seed(1)
U = [0.1 + 0.2 * torch.rand(N, m.nmus, generator=gen, device="cuda") for _ in range(H)]
E2 = torch.zeros(N, m.nq, device="cuda")
E2[:, 2] = 1.0                                     # the loss: the last step's pelvis height, summed over the worlds


def made(timer):
    d = dn.Data(m, n=N, timer=timer)
    dn.reset(m, d, q0[None].repeat(N, 1).contiguous(), act=torch.full((N, m.nmus), 0.05, device="cuda"))
    tape = dn.Tape(m, d, horizon=H, allow_cut=True)    # (each captured step's inputs are leaves: cuts to the tape's chain check)
    x0 = [x.clone() for x in (d.q, torch.zeros(N, m.nv, device="cuda"), d.lce, d.act, torch.zeros(N, m.nv, device="cuda"))]
    return d, tape, x0


def eager_window(tape, x0):
    """one window: H taped steps, the loss's backward; (the final state, the action gradients)"""
    win = tape.window
    tape.reset()
    us = [u.clone().requires_grad_(True) for u in U]
    q, v, lce, a, w = x0
    for k in range(H):
        win.t = k
        q, v, lce, a, w = dn.diff.step(m, tape, q, v, lce, a, us[k], w)
    (q * E2).sum().backward()
    win.t = H
    tape.reset()
    return [t.detach().clone() for t in (q, v, lce, a, w)], [u.grad.clone() for u in us]


def kernels(fn):
    """{kernel: (launches, seconds)} of one call of fn, after a first one that only warms the profiler up: it can miss the first kernels
    of a trace that starts after a long pause"""
    from torch.profiler import ProfilerActivity, profile, schedule
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA], schedule=schedule(wait=0, warmup=1, active=1)) as prof:
        fn()
        torch.cuda.synchronize()
        prof.step()
        fn()
        torch.cuda.synchronize()
    out = {}
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            k = re.split(r"[<(]", e.name.replace("(anonymous namespace)::", ""), maxsplit=1)[0].strip().split("::")[-1].split(" ")[-1]
            c, s = out.get(k, (0, 0.0))
            out[k] = (c + 1, s + (e.time_range.end - e.time_range.start) * 1e-6)
    return out


loaded_without = any("dn_timer" in k for k in sys.modules)
d0, tape0, x00 = made(False)
eager_window(tape0, x00)
K0 = kernels(lambda: eager_window(tape0, x00))
loaded_without = loaded_without or any("dn_timer" in k for k in sys.modules)

d1, tape1, x01 = made(True)
timer, d1.engine.timer = d1.engine.timer, None    # the same Data with its timer off, then on
S_off, G_off = eager_window(tape1, x01)
d1.engine.timer = timer
S_on, G0 = eager_window(tape1, x01)
bit = all(torch.equal(a, b) for a, b in zip(S_off + G_off, S_on + G0))
K1 = kernels(lambda: eager_window(tape1, x01))
extra = {k: c1 - K0.get(k, (0, 0.0))[0] for k, (c1, _) in K1.items() if c1 != K0.get(k, (0, 0.0))[0]}
names = set()
for sub in ("core", "bindings"):
    for p in (PKG / sub).rglob("*"):
        if p.suffix in (".cu", ".cuh", ".h", ".cpp") and p.name != "timer_ext.cu":
            names.update(re.findall(r"__global__\s+void\s+(?:__launch_bounds__\s*\([^)]*\)\s*|[A-Z_][A-Z0-9_]*\s+)?([A-Za-z_]\w*)\s*\(",
                                    p.read_text(encoding="utf-8", errors="replace")))
d1.reset_timer()
torch.cuda.synchronize()
t0 = time.perf_counter()
eager_window(tape1, x01)
torch.cuda.synchronize()
wall = time.perf_counter() - t0
eager = {s: list(v) for s, v in d1.timer.items()}
K2 = kernels(lambda: eager_window(tape1, x01))
engine_kernel_s = sum(s for k, (c, s) in K2.items() if k in names)

d1.reset_timer()
for _ in range(3):
    dn.step(m, d1, U[0])
after_step = {s: list(v) for s, v in d1.timer.items()}

# the per-step graphs, as tests/data/window_graph.py captures them, on the timed Data
win = tape1.window
d1.reset_timer()


def slot(k, q, v, lce, a, warm, u):
    win.t = k
    return dn.diff.step(m, tape1, q, v, lce, a, u, warm)


side = torch.cuda.Stream()
side.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(side):
    x = [t.clone() for t in x01]
    for k in range(H):
        ins = tuple(t.detach().requires_grad_(k > 0 and i < 4) for i, t in enumerate(x)) + (U[k].clone().requires_grad_(True),)
        o = slot(k, *ins)
        og = tuple(t for t in o if t.requires_grad)
        torch.autograd.grad(og, tuple(t for t in ins if t.requires_grad), grad_outputs=tuple(torch.ones_like(t) for t in og))
        x = [t.detach() for t in o]
    del x, ins, o, og
torch.cuda.current_stream().wait_stream(side)
torch.cuda.synchronize()
win.t = H
tape1.reset()
pool = torch.cuda.graph_pool_handle()
fwd = [torch.cuda.CUDAGraph() for _ in range(H)]
bwd = [torch.cuda.CUDAGraph() for _ in range(H)]
xs = [t.clone() for t in x01]
ust = [u.clone().requires_grad_(True) for u in U]
s_in, s_out = [], []
gc.collect()
torch.cuda.empty_cache()
for k in range(H):
    ins = tuple(t.detach() for t in xs) + (ust[0],) if k == 0 else \
        tuple(t.detach().requires_grad_(i < 4) for i, t in enumerate(s_out[k - 1])) + (ust[k],)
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
tape1.reset()
d1.reset_timer()                                   # (the warm-ups and captures ran eagerly or not at all: counted from here)
replays = []
for r in range(3):
    for t, t0_ in zip(xs, x01):
        t.copy_(t0_)
    for u, u0 in zip(ust, U):
        u.detach().copy_(u0)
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
    win.t = H
    tape1.reset()
    replays.append(dict(timer={s: list(v) for s, v in d1.timer.items()},
                        bit_for_bit=all(torch.equal(s_gi[k][-1], G0[k]) for k in range(H))))

print(json.dumps(dict(loaded_without=loaded_without, extra_kernels=extra, bit_for_bit=bit, eager=eager, wall_s=wall,
                      engine_kernel_s=engine_kernel_s, after_step=after_step, replays=replays)), flush=True)
