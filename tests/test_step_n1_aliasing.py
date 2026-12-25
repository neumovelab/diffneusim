"""dn.step on a body-coupled objects model at n = 1 (CPU, no GPU): in api.py's coupled branch, slicing d.q[:, nqb:] at n = 1 is
already contiguous, so .contiguous() returned a view into d.q (and d.v, d.warm) and the write-back copied onto itself. With cloned
object buffers, control_step receives contiguous non-aliasing buffers and the write-back writes the stepped body and object states
for n = 1 and n > 1 alike, for one or more objects in float32 and float64.

    python -m pytest tests/test_step_n1_aliasing.py -q
"""
import pathlib
import sys
import types

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NQB, NVB, NMUS, NSUB = 40, 37, 16, 5


class _StubEngine:
    """minimal Engine14 stand-in for api.step's coupled branch: mutates obj[q, v, warm] in place as soft14_engine_ext.cu does"""
    timer = None
    fibre_option = False
    impact_option = False

    def __init__(self, d):
        self.d = d
        self.zeroed = 0
        self.calls = 0
        self.aliased = []

    def zero_flags(self):
        self.zeroed += 1

    def control_step(self, q, v, warm, lce, act, u, obj=None):
        assert obj is not None
        d = self.d
        n, k = d.n, obj["q"].shape[1]
        for x, shape, name in ((q, (n, NQB), "q"), (v, (n, NVB), "v"), (warm, (n, NVB), "warm"),
                               (obj["q"], (n, k, 7), "obj.q"), (obj["v"], (n, k, 6), "obj.v"), (obj["warm"], (n, k, 6), "obj.warm")):
            assert x.is_contiguous() and tuple(x.shape) == shape and x.dtype == d.q.dtype, (name, x.shape, x.dtype, x.is_contiguous())
        for name, buf, dst in (("q", obj["q"], d.q), ("v", obj["v"], d.v), ("warm", obj["warm"], d.warm)):
            if buf.untyped_storage().data_ptr() == dst.untyped_storage().data_ptr():
                self.aliased.append(name)
        self.calls += 1
        obj["q"].add_(0.25)
        obj["v"].add_(0.5)
        obj["warm"].add_(0.75)
        return dict(qpos=q + 0.125, qvel=v + 0.25, warm=warm + 0.375, lce=lce + 0.0625, a=act + 0.03125,
                    coupled=torch.full((NSUB, n), 1, dtype=torch.int32),
                    stats=torch.full((n, NSUB, 6), 2, dtype=torch.int32),
                    flags=torch.zeros(n, dtype=torch.int32))


def _coupled_pair(n, k, dtype):
    m = types.SimpleNamespace(nq_body=NQB, nv_body=NVB, nmus=NMUS, nsub=NSUB, objects=[{"name": f"obj{i}"} for i in range(k)],
                              scene_hash="stub", muscle_read=False)
    q = torch.arange(n * (NQB + 7 * k), dtype=dtype).reshape(n, NQB + 7 * k) * 0.01
    v = torch.arange(n * (NVB + 6 * k), dtype=dtype).reshape(n, NVB + 6 * k) * 0.01
    warm = torch.arange(n * (NVB + 6 * k), dtype=dtype).reshape(n, NVB + 6 * k) * 0.01
    lce = torch.full((n, NMUS), 0.1, dtype=dtype)
    act = torch.full((n, NMUS), 0.05, dtype=dtype)
    d = types.SimpleNamespace(n=n, coupling=True, scene_hash="stub", sensors=None, muscle_read=None,
                              q=q, v=v, warm=warm, lce=lce, act=act,
                              object_active=torch.ones(n, k, dtype=torch.bool),
                              object_pk=torch.zeros(k, 80, dtype=torch.float64),
                              object_goff=torch.zeros(k + 1, dtype=torch.int32),
                              object_geoms=torch.zeros(1, dtype=torch.int32),
                              object_coupled=torch.zeros(NSUB, n, dtype=torch.int32),
                              _object_contact=None, diverged=[], fibre_capped=[], impact_capped=[])
    d.engine = _StubEngine(d)
    return m, d


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_coupled_step_writeback_no_aliasing(n, k, dtype):
    import diffneusim as dn
    m, d = _coupled_pair(n, k, dtype)
    q0, v0, w0, l0, a0 = d.q.clone(), d.v.clone(), d.warm.clone(), d.lce.clone(), d.act.clone()
    u = torch.full((n, NMUS), 0.2, dtype=dtype)
    stats, flags = dn.step(m, d, u)
    assert d.engine.zeroed == 1 and d.engine.calls == 1
    assert d.engine.aliased == [], f"coupled object buffers aliased Data storage: {d.engine.aliased}"
    assert torch.equal(d.q[:, :NQB], q0[:, :NQB] + 0.125)
    assert torch.equal(d.q[:, NQB:], q0[:, NQB:] + 0.25)
    assert torch.equal(d.v[:, :NVB], v0[:, :NVB] + 0.25)
    assert torch.equal(d.v[:, NVB:], v0[:, NVB:] + 0.5)
    assert torch.equal(d.warm[:, :NVB], w0[:, :NVB] + 0.375)
    assert torch.equal(d.warm[:, NVB:], w0[:, NVB:] + 0.75)
    assert torch.equal(d.lce, l0 + 0.0625)
    assert torch.equal(d.act, a0 + 0.03125)
    assert torch.equal(d.object_coupled, torch.ones(NSUB, n, dtype=torch.int32))
    assert torch.equal(stats, torch.full((n, NSUB, 6), 2, dtype=torch.int32))
    assert torch.equal(flags, torch.zeros(n, dtype=torch.int32))
    assert d.impact_capped == []
