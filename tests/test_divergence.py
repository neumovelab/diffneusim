"""The divergence check (api.step, api.Tape / engine.step14.Window14): a step whose output state is non-finite or has a speed past
pi / h is refused unless the caller opts out, which records it. The diverging world here is set non-finite by the test (a NaN speed in
one world of four), so the check is tested apart from any physics; the keyframe is the body's own (models/*_qk.txt). The body is
M290C-SRC, as the other GPU tests': the engine holds one muscle body per process, and pytest runs the files in one.
    python -m pytest tests/test_divergence.py -q      (skips without CUDA)"""
import math
import pathlib
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
N, BAD = 4, 2


@pytest.fixture(scope="module")
def body():
    import diffneusim as dn
    m = dn.Model.load("M290C-SRC")
    d = dn.Data(m, n=N)
    q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device="cuda")
    q0[2] += 0.05
    a0 = torch.full((N, m.nmus), 0.5 * (math.tanh(-1.5) + 1.0), device="cuda")
    dn.reset(m, d, q0.expand(N, -1).contiguous(), act=a0)
    return dn, m, d, a0, [d.q.clone(), d.lce.clone(), d.act.clone()]


def start(d, s):
    d.q.copy_(s[0]); d.lce.copy_(s[1]); d.act.copy_(s[2]); d.v.zero_(); d.warm.zero_()


def test_step_passes_a_sound_state(body):
    dn, m, d, a0, s = body
    start(d, s)
    dn.step(m, d, a0)
    assert d.diverged == []


def test_step_refuses_a_diverged_world(body):
    dn, m, d, a0, s = body
    start(d, s)
    d.v[BAD, 10] = float("nan")
    with pytest.raises(AssertionError, match=r"step: 1 worlds diverged .*\[2\]"):
        dn.step(m, d, a0)
    start(d, s)
    d.v[BAD, 10] = float("nan")
    dn.step(m, d, a0, allow_diverged=True)                                 # the opt-out records it
    assert d.diverged == [1]


@pytest.mark.parametrize("allow", [False, True])
def test_window_refuses_a_diverged_world(body, allow):
    dn, m, d, a0, s = body
    tape = dn.Tape(m, d, horizon=2, allow_diverged=allow)
    tape.reset()
    v = torch.zeros(N, m.nv, device="cuda")
    v[BAD, 10] = float("nan")
    with torch.no_grad():
        q1, v1, l1, a1, w1 = dn.diff.step(m, tape, s[0], v, s[1], s[2], a0, torch.zeros(N, m.nv, device="cuda"))
    assert int(tape.window.flags[BAD]) & tape.window.kDiverged and int(tape.window.flags[0]) == 0   # flagged on the device, no sync
    if allow:
        tape.reset()
        assert tape.window.diverged == [dict(window=1, steps=1, worlds=[BAD], last_step=[0], grad="drop", engine=[BAD], caller=[])]
        assert int(tape.window.flags.abs().sum()) == 0 and int(tape.window.div_last.max()) == -1
    else:
        with pytest.raises(AssertionError, match=r"1 worlds diverged in this window"):
            tape.reset()



# ---- the full cycle a training run makes (step, divergence, the caller's reset of that world, backward, the window check at the next
# reset): the diverged world's gradient is dropped from its divergence step back to the window's start, every other world's is the
# reference window's bit for bit. Stepping over the reset is how a first test missed that the window refuses such a run.
H, DIV = 3, 1                                            # a 3-step window; world BAD runs away at step DIV


def cycle(body, tape, runaway=None):
    """one window from the keyframe; runaway: the joint speed (rad/s) world BAD is given before step DIV (None: no runaway). After
    the diverged step the caller ends the world as an env does (torch.where back to the start state, no graph to the diverged
    state). Returns each step's u gradient (H, N, nmus) after loss.backward(); the window's check is left to the caller's reset()."""
    dn, m, d, a0, s = body
    tape.reset()
    q, lce, a = s[0].clone(), s[1].clone(), s[2].clone()
    v = torch.zeros(N, m.nv, device="cuda")
    w = torch.zeros(N, m.nv, device="cuda")
    bad = torch.zeros(N, 1, dtype=torch.bool, device="cuda")
    bad[BAD] = True
    us, loss = [], 0.0
    for t in range(H):
        if runaway is not None and t == DIV:
            v = torch.where(bad, torch.full_like(v, 0.0).index_fill(1, torch.tensor([10], device="cuda"), runaway), v)
        u = torch.full((N, m.nmus), 0.1 + 0.05 * t, device="cuda", requires_grad=True)
        q, v, lce, a, w = dn.diff.step(m, tape, q, v, lce, a, u, w)
        us.append(u)
        loss = loss + torch.where(torch.isfinite(q), q, torch.zeros_like(q)).sum()     # an env's reward reads finite state only
        if runaway is not None and t == DIV:                                             # the caller ends the diverged world
            q = torch.where(bad, s[0], q)
            v = torch.where(bad, torch.zeros_like(v), v)
            lce = torch.where(bad, s[1], lce)
            a = torch.where(bad, s[2], a)
            w = torch.where(bad, torch.zeros_like(w), w)
    loss.backward()
    return torch.stack([u.grad for u in us])


@pytest.mark.parametrize("runaway", [1e7, float("nan")])
def test_diverged_world_gradient_dropped(body, runaway):
    dn, m, d, a0, s = body
    ref = cycle(body, dn.Tape(m, d, horizon=H))                                         # nothing diverges: the exact gradient
    keep = dn.Tape(m, d, horizon=H, allow_diverged=True, diverged_grad="keep")
    gk = cycle(body, keep, runaway)
    norm = float(gk[:DIV + 1, BAD].double().norm())
    print(f"\n[diverged_grad=keep] runaway {runaway}: world {BAD}'s gradient through steps 0..{DIV}, norm {norm:.3e} "
          f"(the reference window's: {float(ref[:DIV + 1, BAD].double().norm()):.3e})")
    if math.isnan(runaway):
        keep.reset()                                      # a NaN state: the adjoint flags nothing; the gradient it keeps is NaN
        assert keep.window.diverged == [dict(window=1, steps=H, worlds=[BAD], last_step=[DIV], grad="keep", engine=[BAD], caller=[])], keep.window.diverged
    else:                                                 # a finite runaway: replaying it, the adjoint flags the world itself
        with pytest.raises(AssertionError, match=r"the adjoint flagged 1 worlds .* world 2 bits"):
            keep.reset()
    tape = dn.Tape(m, d, horizon=H, allow_diverged=True)                                # the default: drop
    g = cycle(body, tape, runaway)
    tape.reset()                                                                         # the window's check: recorded, not refused
    assert tape.window.diverged == [dict(window=1, steps=H, worlds=[BAD], last_step=[DIV], grad="drop", engine=[BAD], caller=[])], tape.window.diverged
    others = [i for i in range(N) if i != BAD]
    assert torch.equal(g[:, others], ref[:, others])                                     # every other world: bit for bit
    assert (g[:DIV + 1, BAD] == 0).all()                                                 # the diverged step and every earlier one
    assert torch.isfinite(g).all() and g[DIV + 1:, BAD].abs().sum() > 0                  # its steps after the reset: kept, finite
    assert torch.equal(g[DIV + 1:, BAD], gk[DIV + 1:, BAD])                              # and exactly what the adjoint returns
    assert ref[:DIV + 1, BAD].abs().sum() > 0                                            # the zeros are the drop, not the physics


def test_overflowed_record_is_skipped(body):
    """the runaway's substep past the contact capacity leaves a record with only its header and flags written (the forward held the
    state); the adjoint skips it as the identity, flagged 4, and reads none of its other words. The record buffer is filled with ones
    first, so a word read but not written would be 255 contacts at pair index 511 (before the fix: read, the adjoint's access was illegal
    depending on what the allocator's memory held). Every other world's gradient is the reference window's bit for bit"""
    dn, m, d, a0, s = body
    ref = cycle(body, dn.Tape(m, d, horizon=H))
    keep = dn.Tape(m, d, horizon=H, allow_diverged=True, diverged_grad="keep")
    keep.window.rec.view(torch.uint8).fill_(255)
    gk = cycle(body, keep, 1e7)
    torch.cuda.synchronize()
    with pytest.raises(AssertionError, match=r"the adjoint flagged 1 worlds .*: world 2 bits 4$"):
        keep.reset()
    others = [i for i in range(N) if i != BAD]
    assert torch.equal(gk[:, others], ref[:, others])


def test_diverged_world_without_allow_still_stops(body):
    dn, m, d, a0, s = body
    tape = dn.Tape(m, d, horizon=H)
    cycle(body, tape, 1e7)
    with pytest.raises(AssertionError, match=r"1 worlds diverged in this window \(.*\): \[2\]"):
        tape.reset()


def test_no_divergence_is_bit_identical(body):
    """allow_diverged with nothing diverging changes no gradient"""
    dn, m, d, a0, s = body
    ref = cycle(body, dn.Tape(m, d, horizon=H))
    tape = dn.Tape(m, d, horizon=H, allow_diverged=True)
    assert torch.equal(cycle(body, tape), ref)
    tape.reset()
    assert tape.window.diverged == []


def test_diverged_grad_is_checked(body):
    dn, m, d, a0, s = body
    with pytest.raises(AssertionError, match="one of"):
        dn.Tape(m, d, horizon=H, allow_diverged=True, diverged_grad="zero")



# ---- the caller's own divergence (Tape.mark_diverged): a world whose body state stays finite but which hands back a non-finite
# gradient through a quantity the engine does not see (an observation past the caller's bound, a state of the caller's own). Here the NaN enters world
# BAD's loss at step DIV only (q times NaN); the caller marks the world at that step, as an env that ends it by its own rule does.
def cycle_hidden(body, tape, mark):
    dn, m, d, a0, s = body
    tape.reset()
    q, lce, a = s[0].clone(), s[1].clone(), s[2].clone()
    v = torch.zeros(N, m.nv, device="cuda")
    w = torch.zeros(N, m.nv, device="cuda")
    bad = torch.zeros(N, 1, dtype=torch.bool, device="cuda")
    bad[BAD] = True
    us, loss = [], 0.0
    for t in range(H):
        u = torch.full((N, m.nmus), 0.1 + 0.05 * t, device="cuda", requires_grad=True)
        q, v, lce, a, w = dn.diff.step(m, tape, q, v, lce, a, u, w)
        us.append(u)
        loss = loss + q.sum()
        if t == DIV:
            loss = loss + (q[BAD] * float("nan")).sum()      # the hidden NaN, world BAD's row only (a where over q * NaN would
                                                             # hand every world 0 x NaN in its backward)
            if mark:
                tape.mark_diverged(bad.flatten())
            q = torch.where(bad, s[0], q)                                                    # the caller ends the world
            v = torch.where(bad, torch.zeros_like(v), v)
            lce = torch.where(bad, s[1], lce)
            a = torch.where(bad, s[2], a)
            w = torch.where(bad, torch.zeros_like(w), w)
    loss.backward()
    return torch.stack([u.grad for u in us])


def cycle_plain(body, tape):
    """the same window without the hidden NaN: the reference"""
    dn, m, d, a0, s = body
    tape.reset()
    q, lce, a = s[0].clone(), s[1].clone(), s[2].clone()
    v = torch.zeros(N, m.nv, device="cuda")
    w = torch.zeros(N, m.nv, device="cuda")
    us, loss = [], 0.0
    for t in range(H):
        u = torch.full((N, m.nmus), 0.1 + 0.05 * t, device="cuda", requires_grad=True)
        q, v, lce, a, w = dn.diff.step(m, tape, q, v, lce, a, u, w)
        us.append(u)
        loss = loss + q.sum()
    loss.backward()
    return torch.stack([u.grad for u in us])


def test_caller_marked_world_gradient_dropped(body):
    dn, m, d, a0, s = body
    ref = cycle_plain(body, dn.Tape(m, d, horizon=H))
    unmarked = dn.Tape(m, d, horizon=H, allow_diverged=True)
    gu = cycle_hidden(body, unmarked, mark=False)
    unmarked.reset()
    print(f"\n[unmarked] world {BAD}'s gradient through steps 0..{DIV} with the hidden NaN, norm "
          f"{float(gu[:DIV + 1, BAD].double().norm()):.3e} (reference {float(ref[:DIV + 1, BAD].double().norm()):.3e})")
    assert not bool(torch.isfinite(gu[:DIV + 1, BAD]).all())                            # why the mark is needed
    keep = dn.Tape(m, d, horizon=H, allow_diverged=True, diverged_grad="keep")
    gk = cycle_hidden(body, keep, mark=True)
    keep.reset()                                                                         # "keep": the caller's mark recorded, kept
    assert keep.window.diverged == [dict(window=1, steps=H, worlds=[BAD], last_step=[DIV], grad="keep", engine=[], caller=[BAD])]
    assert not bool(torch.isfinite(gk[:DIV + 1, BAD]).all())
    tape = dn.Tape(m, d, horizon=H, allow_diverged=True)
    g = cycle_hidden(body, tape, mark=True)
    tape.reset()
    assert tape.window.diverged == [dict(window=1, steps=H, worlds=[BAD], last_step=[DIV], grad="drop", engine=[],
                                         caller=[BAD])], tape.window.diverged
    others = [i for i in range(N) if i != BAD]
    assert torch.equal(g[:, others], ref[:, others])                                     # every other world: bit for bit
    assert (g[:DIV + 1, BAD] == 0).all()                                                 # the marked step and every earlier one
    assert torch.isfinite(g).all() and g[DIV + 1:, BAD].abs().sum() > 0                  # its steps after the caller's reset: kept
    assert torch.equal(g[DIV + 1:, BAD], gk[DIV + 1:, BAD])                              # and exactly what the adjoint returns
    assert ref[:DIV + 1, BAD].abs().sum() > 0                                            # the zeros are the drop, not the physics


def test_later_mark_moves_the_step(body):
    """a second caller mark in the same window moves the world's last diverged step forward, as an engine mark does"""
    dn, m, d, a0, s = body
    tape = dn.Tape(m, d, horizon=H, allow_diverged=True)
    tape.reset()
    q, lce, a = s[0].clone(), s[1].clone(), s[2].clone()
    v = torch.zeros(N, m.nv, device="cuda")
    w = torch.zeros(N, m.nv, device="cuda")
    bad = torch.zeros(N, dtype=torch.bool, device="cuda")
    bad[BAD] = True
    with torch.no_grad():
        for t in range(H):
            q, v, lce, a, w = dn.diff.step(m, tape, q, v, lce, a, torch.full((N, m.nmus), 0.1, device="cuda"), w)
            if t in (0, 2):
                tape.mark_diverged(bad)
    tape.reset()
    assert tape.window.diverged == [dict(window=1, steps=H, worlds=[BAD], last_step=[2], grad="drop", engine=[], caller=[BAD])]


def test_mark_needs_allow_diverged(body):
    dn, m, d, a0, s = body
    tape = dn.Tape(m, d, horizon=H)
    with pytest.raises(AssertionError, match="without allow_diverged=True refuses diverged worlds"):
        cycle_hidden(body, tape, mark=True)
    tape = dn.Tape(m, d, horizon=H, allow_diverged=True)
    tape.reset()
    with pytest.raises(AssertionError, match="no forward step in this window yet"):
        tape.mark_diverged(torch.ones(N, dtype=torch.bool, device="cuda"))
