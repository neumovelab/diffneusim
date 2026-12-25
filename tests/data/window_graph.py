"""The taped step in CUDA graphs, as a training loop captures a window: each control step's forward and its backward captured as
graphs in one pool (torch.cuda.make_graphed_callables's scheme: side-stream warm-ups, the forwards in order, the backwards in reverse),
replayed window after window with the tape's reset between. Run by tests/test_window_graph_gpu.py, in a fresh process.

Prints one JSON line:
  fwd_rebound / bwd_rebound: the window's tensors (by attribute path) that a forward or backward capture bound anew or added. A
      captured graph replays on the addresses it recorded and runs no Python, so a tensor the step binds at capture is read and
      written by every replay while nothing but that binding holds it.
  replays: per replayed window, whether its action gradients are the eager window's bit for bit (and the largest difference), and
      the capped solves its reset logged (per step: the worlds). After the first, another graph is captured (gc.collect,
      torch.cuda.empty_cache, the host cache emptied): in its own pool in the middle of a window's backward, where a trainer's
      side-stream update lands, then in the window's pool between windows.
  eager_capped / eager_fibre: the eager window's capped solves and its fibres at the fibre option's cap (per step: the worlds); each
      replay's reset logs its own beside its gradients.
The tape is a trainer's: diverged worlds allowed and their gradients dropped, adjoint flags dropping the world. Before the replays,
the small blocks the captures and the reset freed are handed out again and filled (as a trainer's later allocations would), so a
replay that still reads one of them reads that fill instead of what it held.
Usage: window_graph.py <n> <horizon> <option> [objects]   (option: "" for the shipped model, else a JSON option block for a copy of
its model file, written to a temporary directory: {"iterations": 2} makes the Newton solves stop at their cap, {"fibre_tolerance": 1e-30,
"fibre_iterations": 8} the fibres at theirs, so there are capped solves or capped fibres to count. objects: the copy also declares a
free sphere paired with the floor and every body geom under the impact law, so each step is the objects build's taped step: in each world the sphere
starts on the floor beside the right calcaneus, at a distance and bearing of its own, rolling toward it, so some worlds' spheres are
coupled to the body inside the window, some start in contact and some never reach it; every eighth world's object is inactive. The
loss then also takes the sphere's last position, and the output counts the coupled worlds (eager_coupled). objects_contact: the same,
with the opt-in contact output (Data(m, n, object_contact=True)) copied after each captured step into a buffer of its own; each replay
then also reports whether every step's output is the eager window's bit for bit (contact_bit_for_bit), and the output counts the
eager window's worlds with an impulse (eager_contact_worlds)."""
import gc
import json
import pathlib
import sys
import tempfile

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import diffneusim as dn  # noqa: E402

N, H, OPT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
OBJ = len(sys.argv) > 4 and sys.argv[4] in ("objects", "objects_contact")
OBJC = len(sys.argv) > 4 and sys.argv[4] == "objects_contact"
R = 0.11                                           # the sphere's radius (objects)
if OPT or OBJ:
    from diffneusim.objects import Object, write_model
    IMPACT = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
              impact=dict(speed=0.5, restitution=0.6, friction=0.7))
    objs = [Object.sphere("sphere0", radius=R, mass=0.45, inertia="shell")] if OBJ else []
    pairs = [dict(object="sphere0", with_="floor", **IMPACT), dict(object="sphere0", with_="body", **IMPACT)] if OBJ else []
    body = write_model(pathlib.Path(tempfile.mkdtemp()) / "M356C-SRC_option.dnmodel", "M356C-SRC", objs, pairs,
                       option=json.loads(OPT) if OPT else None)
else:
    body = "M356C-SRC"
m = dn.Model.load(body)
d = dn.Data(m, n=N, object_contact=OBJC)
q0 = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
if OBJ:
    # the sphere on the floor beside the right calcaneus at the standing pose (the body's kinematics, from the loaded copy: it reads the
    # shipped body; a second Model.load of the shipped body would meet the copy's options), each world at its own distance (0.12 to
    # 0.40 m) and bearing, rolling toward it at 2 m/s
    mon = dn.kinematics(m)
    names = [b["name"] for b in mon.jm["bodies"]]
    foot = max(i for i, x in enumerate(names) if x == "calcn_r")
    pos, _, _ = mon._body_poses_subset_eager(torch.tensor(q0, dtype=torch.float32, device="cuda")[:, None], [foot], False)
    c = pos[foot][:, 0].double().cpu().numpy()
    rs = np.random.default_rng(3)
    dist, ang = rs.uniform(0.12, 0.40, N), rs.uniform(0.0, 2 * np.pi, N)
    u = np.stack([np.cos(ang), np.sin(ang), np.zeros(N)], 1)
    p0 = np.stack([c[0] + dist * u[:, 0], c[1] + dist * u[:, 1], np.full(N, R)], 1)
    objects = {"sphere0": dict(pos=torch.tensor(p0, dtype=torch.float32, device="cuda"),
                               linvel=torch.tensor(-2.0 * u, dtype=torch.float32, device="cuda"))}
    active = torch.ones(N, 1, dtype=torch.bool, device="cuda")
    active[::8] = False
    dn.reset(m, d, torch.tensor(q0, dtype=torch.float32, device="cuda").expand(N, -1).contiguous(), objects=objects, object_active=active)
else:
    dn.reset(m, d, torch.tensor(q0, dtype=torch.float32, device="cuda").expand(N, -1).contiguous())
tape = dn.Tape(m, d, horizon=H, allow_cut=True,   # (each captured step's inputs are leaves: cuts to the tape's chain check)
               allow_diverged=True, diverged_grad="drop", on_adjoint_flag="drop_world", max_dropped=N * 1000)
win = tape.window
gen = torch.Generator(device="cuda").manual_seed(1)
X0 = [x.clone() for x in (d.q, d.v, d.lce, d.act, d.warm)]
U = [0.3 * torch.rand(N, m.nmus, generator=gen, device="cuda") for _ in range(H)]
E2 = torch.zeros(N, m.nq, device="cuda")
E2[:, 2] = 1.0                                     # the loss: the last step's pelvis height, summed over the worlds
if OBJ:
    E2[:, m.nq_body:m.nq_body + 3] = 1.0           # and the sphere's position


COUPLED = []                                       # objects: the eager window's coupled worlds (any substep), per step
CF = [torch.zeros_like(d._object_contact) for _ in range(H)] if OBJC else None   # objects_contact: each step's output, in place


def slot(k, q, v, lce, a, warm, u):
    win.t = k
    out = dn.diff.step(m, tape, q, v, lce, a, u, warm)
    if OBJ and RECORD:
        COUPLED.append(((d.engine.obj["crec"] & 0x7FFFFFFF) != 0).any(0).nonzero().flatten().tolist())
    if OBJC:
        CF[k].copy_(d._object_contact)
    return out


RECORD = True


def bound(obj):
    """{attribute path: (data_ptr, shape)} of every tensor reachable from the window's attributes (lists, tuples, dicts)"""
    out = {}

    def walk(x, p):
        if torch.is_tensor(x):
            out[p] = (x.data_ptr(), tuple(x.shape))
        elif isinstance(x, (list, tuple)):
            for i, y in enumerate(x):
                walk(y, f"{p}[{i}]")
        elif isinstance(x, dict):
            for k, y in x.items():
                walk(y, f"{p}[{k!r}]")
    for k, v in vars(obj).items():
        walk(v, k)
    return out


def changed(a, b):
    return sorted(p for p in set(a) | set(b) if a.get(p) != b.get(p))


def capped_log():
    return getattr(tape, "capped", [])            # (an engine before the capped-solve count has none)


def capped_now(first):
    return [dict(step=e["step"], worlds=e["worlds"]) for e in capped_log()[first:]]


def fibre_log():
    return getattr(win, "fibre_capped_log", [])  # (an engine before the fibre option has none)


def fibre_now(first):
    return [dict(step=e["step"], worlds=e["worlds"]) for e in fibre_log()[first:]]


# the eager window
us = [u.clone().requires_grad_(True) for u in U]
q, v, lce, a, w = X0
for k in range(H):
    q, v, lce, a, w = slot(k, q, v, lce, a, w, us[k])
(q * E2).sum().backward()
REF = [u.grad.clone() for u in us]
del us, q, v, lce, a, w
n0, f0 = len(capped_log()), len(fibre_log())
tape.reset()
eager_capped, eager_fibre = capped_now(n0), fibre_now(f0)
RECORD = False
REF_CF = [c.clone() for c in CF] if OBJC else None
eager_contact = sorted({int(w) for c in REF_CF for w in (c[..., :3].abs().sum((1, 2, 3)) > 0).nonzero().flatten().tolist()}) if OBJC else None

# warm-ups on a side stream, each slot on its predecessor's outputs (as the captures)
side = torch.cuda.Stream()
side.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(side):
    x = [t.clone() for t in X0]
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
tape.reset()

# the captures
pool = torch.cuda.graph_pool_handle()
fwd = [torch.cuda.CUDAGraph() for _ in range(H)]
bwd = [torch.cuda.CUDAGraph() for _ in range(H)]
xs = [t.clone() for t in X0]
ust = [u.clone().requires_grad_(True) for u in U]
s_in, s_out = [], []
gc.collect()
torch.cuda.empty_cache()
before = bound(win)
for k in range(H):
    if k == 0:
        ins = tuple(t.detach() for t in xs) + (ust[0],)
    else:
        p = s_out[k - 1]
        ins = tuple(t.detach().requires_grad_(i < 4) for i, t in enumerate(p)) + (ust[k],)
    with torch.cuda.graph(fwd[k], pool=pool):
        o = slot(k, *ins)
    s_in.append(ins)
    s_out.append(o)
after_fwd = bound(win)
s_go, s_gi = [None] * H, [None] * H
for k in reversed(range(H)):
    og = tuple(t for t in s_out[k] if t.requires_grad)
    go = tuple(torch.zeros_like(t) for t in og)
    with torch.cuda.graph(bwd[k], pool=pool):
        gi = torch.autograd.grad(og, tuple(t for t in s_in[k] if t.requires_grad), grad_outputs=go)
    s_go[k], s_gi[k] = go, gi
torch.cuda.synchronize()
after_bwd = bound(win)
win.t = H
tape.reset()                                       # (a trainer resets its tape at each window's start)
del o, og, go, gi, ins, p
gc.collect()
fill = []                                          # the freed small blocks handed out again, on both streams that freed them
for st in (side, torch.cuda.current_stream()):
    with torch.cuda.stream(st):
        for _ in range(512):
            fill.append(torch.full((N,), 2 ** 30, dtype=torch.int32, device="cuda"))
torch.cuda.synchronize()


def replay_window(tag, mid=None):
    """one window replayed and reset; mid: another graph captured before step H // 2's backward replay (its pool: None for its own)"""
    for t, t0 in zip(xs, X0):
        t.copy_(t0)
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
            for g, gn in zip(go, s_gi[k + 1][:4]):   # slot k + 1's (q, v, lce, a) gradients
                g.copy_(gn)
        if mid is not None and k == H // 2:
            keep.append(other_graph(mid[0]))
        bwd[k].replay()
    torch.cuda.synchronize()
    gu = [s_gi[k][-1] for k in range(H)]
    n1, f1 = len(capped_log()), len(fibre_log())
    win.t = H
    tape.reset()
    return dict(tag=tag, bit_for_bit=all(torch.equal(g, r) for g, r in zip(gu, REF)),
                max_abs_diff=max(float((g - r).abs().max()) for g, r in zip(gu, REF)), capped=capped_now(n1), fibre=fibre_now(f1),
                contact_bit_for_bit=all(torch.equal(c, r) for c, r in zip(CF, REF_CF)) if OBJC else None)


def other_graph(p):
    """a small training step captured as its own graph (p: the pool, None for its own), after gc.collect and empty_cache"""
    gc.collect()
    torch.cuda.empty_cache()
    lin = torch.nn.Linear(256, 256, device="cuda")
    xin = torch.randn(4096, 256, device="cuda")
    s2 = torch.cuda.Stream()
    s2.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s2):
        lin(xin).square().mean().backward()
    torch.cuda.current_stream().wait_stream(s2)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=p, stream=s2):
        lin(xin).square().mean().backward()
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    return g, lin, xin


keep = []
replays = [replay_window("first")]
replays += [replay_window("another graph in its own pool captured mid-backward", mid=(None,))]
replays += [replay_window(f"after it, {i}") for i in range(2)]
keep.append(other_graph(pool))                     # (between windows: a graph in the window's pool replays in its capture order)
replays += [replay_window(f"after another graph in the window's pool, {i}") for i in range(2)]
print(json.dumps(dict(fwd_rebound=changed(before, after_fwd), bwd_rebound=changed(after_fwd, after_bwd), eager_capped=eager_capped,
                      eager_fibre=eager_fibre, eager_coupled=COUPLED, eager_contact_worlds=eager_contact, replays=replays)), flush=True)
