"""Regression tests of diffneusim.checks and of the tape's graph check: each one is a minimal reproduction of a failure that reached
training unnoticed (docs/checks.md), and asserts that the check fails on the bug and passes on the fix.

    python -m pytest tests/test_checks.py -q         (the GPU tests skip without CUDA; the tape test also builds the engine)

1. A custom differentiable op whose backward reads per-substep scratch that the next call's forward overwrote (Warp 1.10.1 replays a
   kernel's forward in its adjoint with array stores skipped, so the adjoint read whatever the last launch left): right for one call,
   wrong in a chain. checks.grad_chain.
2. A reset written under torch.no_grad(): `state = torch.where(done, start, state)` detaches every world, so the worlds that did not
   reset lose their gradient through earlier steps. checks.grad_flow, and the tape's check in diff.step.
3. A per-row Python loop of small kernels where one batched kernel does the same work: the GPU waits for the host. checks.throughput.
4. A reward under which falling pays as well as living: a terminate reward of -25 at gamma 0.99 against a living reward of about -0.27
   per step. checks.termination_incentive.
5. A second process on a card that the trainer filled to within 1 % of its memory. checks.memory_headroom.
6. A flag that silently does nothing: a training script that sets os.environ["DN_FK_COMPILE"] = "0" for eager kinematics, which the engine
   (reading its options only through diffneusim.options) never reads. diffneusim.options.check_environment, called by Model.load.
7. The tape checks the body state (q, v) only: a caller that keeps the muscle state (lce, a) out of the gradient at every step on
   purpose, as diffneusim-experiments' env14 does, is not refused.
8. A checkpoint written to a full disk. checks.disk_headroom, checks.save_checked.
"""
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from diffneusim import checks  # noqa: E402

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs a CUDA GPU")


# ---------------------------------------------------------------------------------------------------- 1. scratch read in a chain
SUB, H = 8, 0.05
_SCRATCH = {}


def _substeps(x, p):
    xs = [x]
    for _ in range(SUB):
        x = x + H * torch.sin(x) * p
        xs.append(x)
    return xs


class _ScratchOp(torch.autograd.Function):
    """x -> SUB explicit substeps of x' = sin(x) p. The forward keeps its substep states in a buffer shared by every call (as a
    kernel's scratch arrays); rebuild=False: the backward reads that buffer as it finds it (the bug), True: it rebuilds this call's
    substeps from its saved input first (the fix)"""

    @staticmethod
    def forward(ctx, x, p, rebuild):
        xs = _substeps(x, p)
        _SCRATCH["xs"] = [y.clone() for y in xs]
        ctx.save_for_backward(x, p)
        ctx.rebuild = rebuild
        return xs[-1]

    @staticmethod
    def backward(ctx, g):
        x, p = ctx.saved_tensors
        xs = _substeps(x, p) if ctx.rebuild else _SCRATCH["xs"]
        gx, gp = g, torch.zeros_like(p)
        for j in range(SUB - 1, -1, -1):
            xj = xs[j]
            gp = gp + gx * H * torch.sin(xj)
            gx = gx * (1.0 + H * torch.cos(xj) * p)
        return gx, gp, None


def _chain_inputs():
    g = torch.Generator().manual_seed(0)
    x = torch.rand(256, 3, generator=g) * 3.0
    p = torch.rand(256, 3, generator=g) + 0.5
    return (x,), (p,)


def _ref(state, params, k):
    return (_substeps(state[0], params[0])[-1],), ()


@pytest.mark.parametrize("rebuild,expect", [(False, False), (True, True)])
def test_grad_chain_scratch(rebuild, expect):
    inputs, params = _chain_inputs()
    step = lambda s, pr, k: ((_ScratchOp.apply(s[0], pr[0], rebuild),), ())  # noqa: E731
    r = checks.grad_chain(step, _ref, inputs, params=params, steps=3)
    assert r.passed is expect, str(r)


def test_grad_chain_one_call_misses_it():
    """the same buggy op passes a single-call check: why grad_chain refuses steps < 2"""
    inputs, params = _chain_inputs()
    step = lambda s, pr, k: ((_ScratchOp.apply(s[0], pr[0], False),), ())  # noqa: E731
    with pytest.raises(AssertionError):
        checks.grad_chain(step, _ref, inputs, params=params, steps=1)
    x = inputs[0].clone().requires_grad_(True)
    (g_bug,) = torch.autograd.grad(_ScratchOp.apply(x, params[0], False).sum(), x)
    (g_ref,) = torch.autograd.grad(_substeps(x, params[0])[-1].sum(), x)
    assert torch.allclose(g_bug, g_ref, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------------------------------- 2. reset under no_grad
N, HOR = 16, 8


class _ToyEnv:
    """state x (n, 2) moved by tanh(action); reward terms: a distance cost, a speed term, and an indicator (no pathwise gradient).
    reset under no_grad (the bug) or with gradients on (the fix)"""

    def __init__(self, no_grad_reset):
        self.no_grad_reset = no_grad_reset
        self.x0 = torch.linspace(-1, 1, N * 2).reshape(N, 2)

    def rollout(self, reset_worlds):
        x = self.x0.clone()
        v = torch.zeros(N, 2)
        g = torch.Generator().manual_seed(3)
        acts = [torch.randn(N, 2, generator=g).requires_grad_(True) for _ in range(HOR)]
        for t in range(HOR):
            v = 0.9 * v + 0.1 * torch.tanh(acts[t])
            x = x + 0.1 * v
            terms = dict(dist=-(x ** 2).sum(1), speed=-(v ** 2).sum(1), inside=(x.detach().norm(dim=1) < 0.5).float())
            if reset_worlds is not None:
                done = torch.zeros(N, dtype=torch.bool)
                done[reset_worlds] = True
                w = done[:, None]
                if self.no_grad_reset:
                    with torch.no_grad():
                        x = torch.where(w, self.x0, x)
                        v = torch.where(w, torch.zeros_like(v), v)
                else:
                    x = torch.where(w, self.x0, x)
                    v = torch.where(w, torch.zeros_like(v), v)
        q = {f"term {k}": y for k, y in terms.items()}
        q["state x"] = x
        return acts, q


@pytest.mark.parametrize("no_grad_reset,expect", [(True, False), (False, True)])
def test_grad_flow_reset(no_grad_reset, expect):
    env = _ToyEnv(no_grad_reset)
    r = checks.grad_flow(env.rollout, n=N, reset=range(4), horizon=HOR, exempt={"term inside": "an indicator"})
    assert r.passed is expect, str(r)
    if not expect:
        cut = [row for row in r.details["rows"] if not row["passed"]]
        assert any("cut" in row["why"] for row in cut), cut


def test_grad_flow_unexempt_indicator_fails():
    r = checks.grad_flow(_ToyEnv(False).rollout, n=N, reset=range(4), horizon=HOR)
    assert not r.passed and [x["quantity"] for x in r.details["rows"] if not x["passed"]] == ["term inside"], str(r)


@gpu
def test_tape_refuses_a_cut():
    import numpy as np

    import diffneusim as dn
    m = dn.Model.load("M290C-SRC")
    n = 4
    q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device="cuda")
    d = dn.Data(m, n=n)
    dn.reset(m, d, q0[None].repeat(n, 1).contiguous())
    start = [d.q.clone(), torch.zeros(n, m.nv, device="cuda"), d.lce.clone(), d.act.clone()]

    def window(tape, no_grad_reset):
        tape.reset()
        q, v, lce, a = start
        w = torch.zeros(n, m.nv, device="cuda")
        done = torch.tensor([True, False, False, False], device="cuda")[:, None]
        for _ in range(3):
            u = torch.full((n, m.nmus), 0.1, device="cuda", requires_grad=True)
            q, v, lce, a, w = dn.diff.step(m, tape, q, v, lce, a, u, w)
            if no_grad_reset:
                with torch.no_grad():
                    q, v, lce, a = (torch.where(done, s, x) for s, x in zip(start, (q, v, lce, a)))
            else:
                q, v, lce, a = (torch.where(done, s, x) for s, x in zip(start, (q, v, lce, a)))
        return q

    with pytest.raises(AssertionError, match="cut inside the window"):
        window(dn.Tape(m, d, horizon=3), True)
    q = window(dn.Tape(m, d, horizon=3), False)
    assert q.requires_grad
    t = dn.Tape(m, d, horizon=3, allow_cut=True)
    window(t, True)
    assert [c["step"] for c in t.cuts] == [1, 2], t.cuts
    with torch.no_grad():                              # evaluation: no graph expected, nothing refused
        window(dn.Tape(m, d, horizon=3), True)
    tape = dn.Tape(m, d, horizon=3)                    # 7: lce and a kept out of the gradient at every step on purpose: no cut
    tape.reset()
    q, v, lce, a = start
    w = torch.zeros(n, m.nv, device="cuda")
    for _ in range(3):
        u = torch.full((n, m.nmus), 0.1, device="cuda", requires_grad=True)
        q, v, lce, a, w = dn.diff.step(m, tape, q, v, lce.detach(), a.detach(), u, w)
        lce, a = lce.detach(), a.detach()
    assert q.requires_grad


# ---------------------------------------------------------------------------------------------------- 6. a flag that does nothing
def test_engine_option_in_environment_refused():
    from diffneusim import options
    with pytest.raises(AssertionError, match="DN_FK_COMPILE='0'.*never reads"):
        options.check_environment({"DN_FK_COMPILE": "0", "PATH": "/usr/bin"})
    options.check_environment({"D16_ENGINE_EXTRA": "-DX", "XDG_CACHE_HOME": "/tmp", "DN_SOMETHING_ELSE": "1", "CXX": "g++"})


# ---------------------------------------------------------------------------------------------------- 3. launch bound
@gpu
@pytest.mark.parametrize("batched,expect", [(False, False), (True, True)])
def test_throughput_launch_bound(batched, expect):
    x = torch.rand(4096, 4096, device="cuda")

    def per_row():                                    # the bug: the same elementwise work issued row by row from a Python loop
        for i in range(x.shape[0]):
            torch.tanh(x[i] * 1.01)

    def batched_fn():                                 # the fix: one call on the whole batch (repeated to fill a step)
        for _ in range(10):
            torch.tanh(x * 1.01)

    r = checks.throughput(batched_fn if batched else per_row, steps_per_call=4096, floor=0.0, warmup=2, calls=3)
    assert r.passed is expect, str(r)
    assert r.details["busy_ok"] is expect


# ---------------------------------------------------------------------------------------------------- 4. falling for free
def _living(median):
    g = torch.Generator().manual_seed(0)
    return median + 0.03 * torch.randn(20000, generator=g, dtype=torch.float64)


def test_termination_free_fall():
    """a common setting: fall -25 at gamma 0.99 (100 Hz), 20 s episodes, living reward about -0.27 per step"""
    r = checks.termination_incentive(_living(-0.27), fall=-25.0, gamma=0.99, max_steps=2000)
    assert not r.passed, str(r)


def test_termination_fixed():
    """the same reward with the fall at the released code's break-even under this gamma: -1.25 / (1 - 0.99) = -125"""
    r = checks.termination_incentive(_living(-0.27), fall=-125.0, gamma=0.99, max_steps=2000)
    assert r.passed, str(r)


def test_termination_no_fall_reward():
    """no terminate reward: living must pay (r > 0); a negative living reward makes the fall the better choice"""
    assert checks.termination_incentive(_living(0.4), fall=None, gamma=0.994, max_steps=1000).passed
    assert not checks.termination_incentive(_living(-0.05), fall=None, gamma=0.994, max_steps=1000).passed


# ---------------------------------------------------------------------------------------------------- 5. memory beside training
def test_memory_headroom():
    """an 80 GB A100: 81.1 of 81.9 GB with the evaluator beside training (expandable segments) fails; training alone at its
    69 GB peak passes"""
    assert not checks.memory_headroom(81.1, 81.9).passed
    assert checks.memory_headroom(69.0, 81.9).passed


# ---------------------------------------------------------------------------------------------------- 8. a full disk
def test_disk_headroom_and_save_checked(tmp_path, monkeypatch):
    import collections
    import shutil
    obj = {"w": torch.zeros(1 << 22)}                                  # 16 MiB of storage
    full = collections.namedtuple("u", "total used free")(1 << 40, (1 << 40) - (7_900_000), 7_900_000)   # 7.9 MB free
    real = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage", lambda p: full)
    r = checks.disk_headroom({tmp_path: 50 * 2 ** 30})                 # 50 GB of checkpoints into 7.9 MB
    assert not r.passed, str(r)
    with pytest.raises(AssertionError, match="disk_headroom FAILED"):
        checks.save_checked(obj, tmp_path / "ck.pt")
    assert not list(tmp_path.iterdir()), "nothing may be written when it does not fit"
    monkeypatch.setattr(shutil, "disk_usage", real)
    assert checks.disk_headroom({tmp_path: 1 << 20}).passed
    n = checks.save_checked(obj, tmp_path / "ck.pt")
    assert n > (1 << 24) and torch.load(tmp_path / "ck.pt")["w"].shape == (1 << 22,)
    assert [x.name for x in tmp_path.iterdir()] == ["ck.pt"]
