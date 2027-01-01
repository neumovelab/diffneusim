"""Objects coupled to the body in the engine (docs/free-objects.md): the engine's objects build (core/soft/gpu/objx14.cuh,
-DD16_X14_OBJ=1) run on the host by the CPU engine (core/cpu_engine: the GPU kernels through the fiber shim), against the 3a CPU
reference (law14.h substep_with_objects, tests/test_objects_body.py's MuJoCo-checked island) on M356C with a sphere paired with every
body geom:
  - one coupled substep from each of tests/test_objects_body.py's 40 placements, muscles off (tau 0): float64 to 1e-9, its acceleration
    the joint problem's optimum where the solve converged; float32 within 1e-4 (relative)
  - coupled runs of 5 control steps (25 substeps) against the reference's substeps
  - the object out of reach, muscles on: the body bit for bit the default build's, the object the stage-2 object's

    python -m pytest tests/test_objects_engine_cpu.py -q -s      (needs a C++ compiler; mujoco 3.16.0 for the placements)
"""
import ctypes
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import test_objects_body as TB  # noqa: E402
from diffneusim.engine import case_tables as KG  # noqa: E402
from diffneusim.engine import cpu_lib, objects14_gpu, x14cpu  # noqa: E402
from diffneusim.engine.soft14 import Soft14  # noqa: E402
from diffneusim.model import body_info  # noqa: E402
from diffneusim.objects import layout  # noqa: E402

NO_VARINIT = False   # the CPU engine's build without -ftrivial-auto-var-init (a GCC < 12 host; cpu_lib.build's no_varinit)


@pytest.fixture(scope="module")
def eng():
    s, L, lay, m, G = TB.build()
    info = body_info("M356C-SRC")
    libo = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD", "-DD16_X14_OBJ=1"], no_varinit=NO_VARINIT)
    lib0 = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD"], no_varinit=NO_VARINIT)
    case = str(info["case"])
    tabs = (np.asarray(objects14_gpu.pack(lay, L), np.float64), np.array([0, len(lay[0]["body_geoms"])], np.int32),
            np.asarray(lay[0]["body_geoms"], np.int32))
    return dict(s=s, L=L, lay=lay, P=list(TB.placements(s, L, m, G)), libo=libo, lib0=lib0, case=case, tabs=tabs)


def run(E, e, q, v, w, steps=1, nsub=1, parts=14, lce=None, a=None, u=None):
    """the objects build from full (q, v, warm) of one world: the full state after, the coupled masks, stats, flags"""
    nq, nv = e["s"].nq, e["s"].nv
    z = np.zeros((1, E.nm))
    pk, goff, geoms = e["tabs"]
    outs, obj, cpl, st, fl = E.step_obj(q[None, :nq], v[None, :nv], w[None, :nv], z if lce is None else lce, z if a is None else a,
                                        z if u is None else u, q[None, nq:].reshape(1, 1, 7), v[None, nv:].reshape(1, 1, 6),
                                        w[None, nv:].reshape(1, 1, 6), np.ones((1, 1)), pk, goff, geoms, steps=steps, nsub=nsub, parts=parts)
    full = tuple(np.r_[outs[i][0], obj[i][0, 0]] for i in range(3))
    return full, outs, obj, cpl, st, fl


def optimality(e, isl, q, v, a):
    """the joint problem's residual at a: M (a - a_smooth) - J' f, f = -D (J a - aref) on the active rows (relative)"""
    s, nv = e["s"], e["s"].nv
    n = isl["n"]
    sm = s.smooth(q[:s.nq], v[:nv])
    M = np.zeros((n, n))
    M[:nv, :nv] = sm["M"]
    M[nv:nv + 3, nv:nv + 3] = np.eye(3) * TB.SPHERE.mass
    M[nv + 3:, nv + 3:] = np.diag(TB.SPHERE.inertia)
    om = v[nv + 3:]
    a_s = np.r_[sm["qacc_smooth"], [0.0, 0.0, -9.81], -np.cross(om, np.array(TB.SPHERE.inertia) * om) / np.array(TB.SPHERE.inertia)]
    jar = isl["J"] @ a - isl["aref"]
    f = np.where(jar < 0, -isl["D"] * jar, 0.0)
    r = M @ (a - a_s) - isl["J"].T @ f
    return float(np.abs(r).max() / max(1.0, np.abs(M @ a_s).max(), np.abs(isl["J"].T @ f).max()))


def test_coupled_substep_against_reference(eng):
    E = x14cpu.X14Cpu(eng["libo"], eng["case"], 1)
    s = eng["s"]
    worst, worst_opt, ncpl, nconv = 0.0, 0.0, 0, 0
    for q, v, gt in eng["P"]:
        w = np.zeros_like(v)
        (q1e, v1e, w1e), _, _, cpl, st, fl = run(E, eng, q, v, w)
        q1, v1, w1, stc = s.substep(q, v, w)
        isl = s.island(q, v)
        assert (cpl[0, 0, 0] != 0) == (isl["n"] > s.nv), "the engine's coupling is the reference's"
        assert int(st[0, 0, 0, 1]) == isl["aref"].size, "the engine's rows are the island's"
        ncpl += int(cpl[0, 0, 0] != 0)
        sc = max(1.0, np.abs(w1).max())
        worst = max(worst, np.abs(w1e - w1).max() / sc, np.abs(v1e - v1).max(), np.abs(q1e - q1).max())
        if int(st[0, 0, 0, 5]) == 0 and int(stc[5]) == 0:   # both solves stopped on a test: the optimum, to the law's tolerance
            nconv += 1
            worst_opt = max(worst_opt, optimality(eng, isl, q, v, w1e))
    print(f"\ncoupled substeps: {ncpl} of {len(eng['P'])}; engine vs reference {worst:.2e}; optimality where converged ({nconv}) {worst_opt:.2e}")
    assert ncpl == len(eng["P"]) and nconv >= 20
    assert worst < 1e-9, worst
    assert worst_opt < 1e-10, worst_opt


def test_coupled_substep_float32(eng):
    E = x14cpu.X14Cpu(eng["libo"], eng["case"], 0)
    s = eng["s"]
    worst = 0.0
    for q, v, gt in eng["P"]:
        w = np.zeros_like(v)
        (q1e, v1e, w1e), _, _, cpl, st, fl = run(E, eng, q, v, w)
        q1, v1, w1, _ = s.substep(q, v, w)
        worst = max(worst, np.abs(w1e - w1).max() / max(1.0, np.abs(w1).max()), np.abs(v1e - v1).max() / max(1.0, np.abs(v1).max()))
    print(f"\nfloat32 coupled substeps against the float64 reference: {worst:.2e} (relative)")
    assert worst < 1e-4, worst


def test_coupled_runs(eng):
    E = x14cpu.X14Cpu(eng["libo"], eng["case"], 1)
    s = eng["s"]
    worst, ncpl = 0.0, 0
    for i in range(0, 40, 2):   # (20 runs: the sphere of 0.1 m and 1 kg stays coupled in about a third of its substeps)
        q, v, gt = eng["P"][i]
        w = np.zeros_like(v)
        (qe, ve, we), _, _, cpl, st, fl = run(E, eng, q, v, w, steps=5, nsub=5)
        a = (q, v, w)
        for _ in range(25):
            a = s.substep(*a)[:3]
        ncpl += int((cpl != 0).sum())
        worst = max(worst, np.abs(qe - a[0]).max(), np.abs(ve - a[1]).max() / max(1.0, np.abs(a[1]).max()))
    print(f"\ncoupled runs: {ncpl} coupled substeps of 500; engine vs reference after 25 substeps {worst:.2e}")
    assert ncpl >= 100
    assert worst < 1e-6, worst


def test_worlds_and_threads(eng):
    """all the placements as one batch, on one thread and on three: each world bit for bit as alone"""
    nq, nv, P = eng["s"].nq, eng["s"].nv, eng["P"]
    q, v = np.stack([p[0] for p in P]), np.stack([p[1] for p in P])
    n = len(P)
    pk, goff, geoms = eng["tabs"]

    def batch(E, i):
        z, k = np.zeros((len(i), E.nm)), len(i)
        outs, obj, cpl, st, fl, cf = E.step_obj(q[i, :nq], v[i, :nv], np.zeros((k, nv)), z, z, z, q[i, nq:].reshape(k, 1, 7), v[i, nv:].reshape(k, 1, 6),
                                                np.zeros((k, 1, 6)), np.ones((k, 1)), pk, goff, geoms, steps=2, parts=14, contact=True)
        return [np.ascontiguousarray(x) for x in (*outs, *obj, np.moveaxis(cpl, 2, 0), st, fl, cf)]
    for prec in (0, 1):
        E = x14cpu.X14Cpu(eng["libo"], eng["case"], prec)
        one = batch(E, np.arange(n))
        assert one[8].any() and one[11].any(), "objects touch the body"
        three = batch(x14cpu.X14Cpu(eng["libo"], eng["case"], prec, threads=3), np.arange(n))
        assert all(a.tobytes() == b.tobytes() for a, b in zip(one, three)), "three threads"
        for w in range(0, n, 7):
            assert all(a.tobytes() == b[w:w + 1].tobytes() for a, b in zip(batch(E, np.array([w])), one)), f"world {w} alone"


def test_out_of_reach_is_default_and_stage2_bitwise(eng):
    s, L = eng["s"], eng["L"]
    nq, nv = s.nq, s.nv
    E1, E0 = x14cpu.X14Cpu(eng["libo"], eng["case"], 1), x14cpu.X14Cpu(eng["lib0"], eng["case"], 1)
    q = np.r_[TB.standing(L), [0.5, 1.5, 0.3, 1.0, 0.0, 0.0, 0.0]]
    rng = np.random.default_rng(1)
    v = np.r_[rng.normal(0.0, 0.5, nv), [1.0, 0.0, -2.0, 0.0, 5.0, 0.0]]
    w = np.zeros_like(v)
    C = KG.load_case(eng["case"])
    lce = np.asarray(C["lopt"], np.float64)[None].copy()
    a0, u = np.full((1, E1.nm), 0.05), np.full((1, E1.nm), 0.2)
    (qe, ve, we), outs, obj, cpl, st, fl = run(E1, eng, q, v, w, steps=10, nsub=5, parts=15, lce=lce, a=a0, u=u)
    o0, _, _ = E0.run(q[None, :nq], v[None, :nv], w[None, :nv], lce, a0, u, steps=10)
    assert int((cpl != 0).sum()) == 0
    for x, y in zip(outs, o0):
        assert np.array_equal(x, y), "the body differs from the default build's"
    s2 = Soft14()
    s2.set_objects(layout([TB.SPHERE], nq, nv, {"sphere0": TB.PAIR}))
    b = (q, v, w)
    for _ in range(50):
        b = s2.substep(*b)[:3]
    for i, n0 in ((0, nq), (1, nv), (2, nv)):
        assert np.array_equal(obj[i][0, 0], b[i][n0:]), "the object differs from its stage-2 substep"


def test_model_cap(eng):
    """the Newton cap as the model sets it (tests/test_model_option.py), the CPU engine's objects build on the 40 coupled placements, 3
    control steps (15 substeps) each:
      - no option (every shipped model): the law's cap, 6, read back from the library, and bit for bit the build with 6 asked
        explicitly; some placements stop at it, so the comparison exercises the cap
      - "iterations": 12 (the flags Model.load's option gives): 12 read back, no solve stopped at it, and bit for bit cap 200"""
    info = body_info("M356C-SRC")
    base = ["-DD16_X14_MILLARD", "-DD16_X14_OBJ=1"]
    lib = {c: cpu_lib.build(info["tag"], flags=base + ([f"-DD16_X14_ITERATIONS={c}"] if c else []), no_varinit=NO_VARINIT)
           for c in (None, 6, 12, 200)}
    for c, path in lib.items():
        L = ctypes.CDLL(str(path))
        assert L.x14cpu_law_iterations() == 6 and L.x14cpu_newton_iterations() == (c or 6), (c, L.x14cpu_newton_iterations())
    out = {}
    for c, path in lib.items():
        E = x14cpu.X14Cpu(path, eng["case"], 1)
        rows = []
        for q, v, _ in eng["P"]:
            full, _, _, _, st, _ = run(E, eng, q, v, np.zeros_like(v), steps=3, nsub=5)
            rows.append((full, bool(st[..., 5].max()), int(st[..., 2].max())))
        out[c] = rows

    def same(a, b):
        return all(np.array_equal(x, y) for x, y in zip(a[0], b[0]))
    assert all(same(a, b) for a, b in zip(out[None], out[6])), "the model without an option differs from the law's cap 6"
    capped6 = [i for i, r in enumerate(out[6]) if r[1]]
    assert capped6, "cap 6 capped nothing: the comparison cannot see the cap"
    assert not any(r[1] for r in out[12]) and not any(r[1] for r in out[200]), "a solve stopped at cap 12 or 200"
    assert all(same(a, b) for a, b in zip(out[12], out[200])), "the model's cap 12 differs from cap 200"
    assert any(not same(out[6][i], out[200][i]) for i in capped6)
    print(f"\n[cap] no option == cap 6 (capped {len(capped6)} of {len(out[6])}); option 12 == cap 200 on {len(out[12])} placements x 15 "
          f"substeps, most iterations {max(r[2] for r in out[12])}")
