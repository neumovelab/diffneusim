"""The adjoint flag opt-out (Tape(..., on_adjoint_flag="drop_world", max_dropped=...)): a world whose step the adjoint cannot replay
as the forward ran it (1: a contact slot not reproduced, 2: a limit-row count) stopped a training run at the window's end (once in
75M steps in one run, at epoch 26 in another). The default still refuses it; the opt-out zeroes that world's gradient through the flagged step and
every earlier step of the window, records the drop, and stops once the drops pass the cap.

    python -m pytest tests/test_adjoint_drop.py -q      (skips without CUDA)

The flag is injected: the engine's adjoint is wrapped and ORs a flag into one world at one step's backward (a real replay mismatch
cannot be produced on demand), on the real engine and adjoint otherwise. A window of 3 steps, the loss the sum of every step's q, so
every step carries gradient; the backward runs step 2, then 1, then 0.
"""
import pathlib
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
N, H = 4, 3


@pytest.fixture(scope="module")
def sim():
    import diffneusim as dn
    m = dn.Model.load("M290C-SRC")
    d = dn.Data(m, n=N)
    q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device="cuda")
    dn.reset(m, d, q0[None].repeat(N, 1).contiguous())
    start = [d.q.clone(), torch.zeros(N, m.nv, device="cuda"), d.lce.clone(), d.act.clone()]
    return dn, m, d, start


def window(sim, tape, inject=None, overflow=False):
    """one window from the same start; inject = (backward call index, world, bit); overflow: also set the record's overflow bit of
    that world at that step (what the forward writes when a substep passes the contact capacity); returns each step's u gradient"""
    dn, m, d, start = sim
    eng = d.engine
    real = type(eng).adjoint_mus_raw
    calls = [0]

    def wrapped(self, *a, **k):
        if inject is not None and overflow and calls[0] == inject[0]:
            w = tape.window
            iw = a[0][:, inject[1], w.flag_word].view(torch.int32)      # the record's flags word, as the forward writes it
            iw |= 1
        out = real(self, *a, **k)
        if inject is not None and calls[0] == inject[0]:
            out[5][0, inject[1]] |= inject[2]
        calls[0] += 1
        return out
    eng.adjoint_mus_raw = wrapped.__get__(eng)
    try:
        tape.reset()
        q, v, lce, a = start
        w = torch.zeros(N, m.nv, device="cuda")
        us, loss = [], 0.0
        for t in range(H):
            u = torch.full((N, m.nmus), 0.1 + 0.05 * t, device="cuda", requires_grad=True)
            q, v, lce, a, w = dn.diff.step(m, tape, q, v, lce, a, u, w)
            us.append(u)
            loss = loss + q.sum()
        loss.backward()
    finally:
        del eng.adjoint_mus_raw
    return torch.stack([u.grad for u in us])


@gpu
def test_default_refuses_a_flag(sim):
    dn, m, d, _ = sim
    tape = dn.Tape(m, d, horizon=H)
    window(sim, tape, inject=(1, 2, 1))
    with pytest.raises(AssertionError, match=r"the adjoint flagged 1 worlds \(1: a contact slot not reproduced"):
        tape.reset()


@gpu
def test_drop_world(sim):
    dn, m, d, _ = sim
    ref = window(sim, dn.Tape(m, d, horizon=H))                      # no flag: the exact gradient
    tape = dn.Tape(m, d, horizon=H, on_adjoint_flag="drop_world", max_dropped=5)
    g = window(sim, tape, inject=(1, 2, 1))                          # world 2 flagged at step 1's backward
    others = [0, 1, 3]
    assert torch.equal(g[:, others], ref[:, others])                 # every other world: bit for bit the exact gradient
    assert torch.equal(g[2, 2], ref[2, 2])                           # world 2's step 2, computed before the flag: exact, kept
    assert ref[2, 2].abs().sum() > 0 and ref[1, 2].abs().sum() > 0 and ref[0, 2].abs().sum() > 0
    assert (g[1, 2] == 0).all() and (g[0, 2] == 0).all()             # the flagged step and every earlier one: zeroed
    tape.reset()                                                     # the window's end: recorded, not refused
    assert tape.dropped == [dict(window=1, world=2, reason=1)], tape.dropped   # window: the reset() calls before it (window() starts with one)
    window(sim, tape)                                                # the next window: nothing flagged, nothing dropped
    tape.reset()
    assert len(tape.dropped) == 1


@gpu
def test_no_flag_is_bit_identical(sim):
    dn, m, d, _ = sim
    ref = window(sim, dn.Tape(m, d, horizon=H))
    tape = dn.Tape(m, d, horizon=H, on_adjoint_flag="drop_world", max_dropped=0)
    assert torch.equal(window(sim, tape), ref)
    tape.reset()
    assert tape.dropped == []


@gpu
def test_cap(sim):
    dn, m, d, _ = sim
    tape = dn.Tape(m, d, horizon=H, on_adjoint_flag="drop_world", max_dropped=1)
    window(sim, tape, inject=(0, 1, 2))                              # a limit-row count: droppable
    tape.reset()
    window(sim, tape, inject=(2, 3, 1))
    with pytest.raises(AssertionError, match="2 worlds dropped, past max_dropped=1"):
        tape.reset()


@gpu
def test_bad_record_is_not_droppable(sim):
    dn, m, d, _ = sim
    tape = dn.Tape(m, d, horizon=H, on_adjoint_flag="drop_world", max_dropped=5)
    window(sim, tape, inject=(1, 0, 4))
    with pytest.raises(AssertionError, match=r"the adjoint flagged 1 worlds"):
        tape.reset()


@gpu
def test_drop_needs_a_cap(sim):
    dn, m, d, _ = sim
    with pytest.raises(AssertionError, match="needs an explicit cap"):
        dn.Tape(m, d, horizon=H, on_adjoint_flag="drop_world")
    with pytest.raises(AssertionError, match="one of"):
        dn.Tape(m, d, horizon=H, on_adjoint_flag="skip")


@gpu
def test_flag_dump(sim, tmp_path):
    """flag_dump: the flagged world's records of the window are saved before the window is refused (or the world dropped), exactly the
    tape's; nothing is written when nothing is flagged"""
    dn, m, d, _ = sim
    tape = dn.Tape(m, d, horizon=H, flag_dump=tmp_path / "raise")
    window(sim, tape)
    tape.reset()
    assert not (tmp_path / "raise").exists()
    window(sim, tape, inject=(1, 2, 1))
    with pytest.raises(AssertionError, match="the adjoint flagged 1 worlds"):
        tape.reset()
    files = list((tmp_path / "raise").glob("adjoint_flag_*.pt"))
    assert len(files) == 1, files
    s = torch.load(files[0], weights_only=False)
    assert s["worlds"].tolist() == [2] and s["flags"].tolist() == [1] and s["steps"] == H
    a, b = s["rec"], tape.window.rec[:H, :, [2]].cpu()                # bit for bit (unwritten words may hold NaN)
    assert a.shape == b.shape and torch.equal(a.view(torch.int32), b.view(torch.int32))
    tape = dn.Tape(m, d, horizon=H, on_adjoint_flag="drop_world", max_dropped=5, flag_dump=tmp_path / "drop")
    window(sim, tape, inject=(0, 3, 2))
    tape.reset()
    s = torch.load(next((tmp_path / "drop").glob("adjoint_flag_*.pt")), weights_only=False)
    assert s["worlds"].tolist() == [3] and s["drop"].tolist() == [2] and s["flags"].tolist() == [0]


@gpu
def test_overflow_is_droppable(sim):
    """a bad record (4) of a world whose record overflowed the contact capacity is dropped and recorded (a training run's failure: a world's
    contacts went from 2 to 64 within one step); without the overflow bit it is refused (test_bad_record_is_not_droppable)"""
    dn, m, d, _ = sim
    tape = dn.Tape(m, d, horizon=H, on_adjoint_flag="drop_world", max_dropped=5)
    g = window(sim, tape, inject=(1, 2, 7), overflow=True)
    tape.reset()
    assert tape.dropped == [dict(window=1, world=2, reason=7)], tape.dropped
    assert (g[1, 2] == 0).all() and (g[0, 2] == 0).all()
    tape = dn.Tape(m, d, horizon=H)
    window(sim, tape, inject=(1, 2, 7), overflow=True)
    with pytest.raises(AssertionError, match=r"world 2 bits 7"):                # the default still refuses, naming the bits
        tape.reset()
