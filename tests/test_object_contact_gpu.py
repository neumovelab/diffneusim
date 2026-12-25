"""The objects build's opt-in contact output (Data(m, n, object_contact=True); core/soft/gpu/objx14.cuh kCfW): per object and body, the
linear impulse over a control step (the impact phase's impulses and the coupled solve's contact forces times the substep), the largest and the
last substep normal force. Forward only, as MuJoCo's mj_contactForce and cfrc_ext.

tests/data/object_contact.py, in a fresh process per capacity (64/255, 128/511, 192/831): M356C with a free sphere paired with the floor
and every body geom under the impact law, coupled to the body in the first substep, in the air beside a body part (moving toward it at 4 m/s) and on the
floor rolling into the right calcaneus; float32 and float64.
  - the state after three control steps of dn.step and of dn.diff.step (one taped window) is bit for bit the same with the output on
    and off (nothing it reads or writes is the step's)
  - diff.step's output is bit for bit dn.step's (their states are)
  - in the air (no floor contact, no fluid), the impulse summed over the bodies is the sphere's momentum change less gravity's impulse
    over the step, m (v1 - v0) - m g T, on every world whose Newton solves all stopped on a test: the impact's impulse (about 2.9 N s at
    4 m/s against 0.044 N s of gravity), the solve's forces and the factor h each show there
  - the world body (the floor) never appears; on the floor rolling into the right foot, only right-side bodies; a body without an
    impulse has no force either; 0 <= last <= largest
  - float64: the CPU engine's output (diffneusim.engine.x14cpu: the same kernels on the host) is the GPU's to 1e-10 relative

    python -m pytest tests/test_object_contact_gpu.py -q -s      (needs a CUDA GPU)
"""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
NO_VARINIT = False   # the CPU engine's build without -ftrivial-auto-var-init (a GCC < 12 host; cpu_lib.build's no_varinit)
CAPS = [(64, 255), (128, 511), (192, 831)]
CASES = [f"{s}_{p}" for s in ("air", "floor") for p in ("f32", "f64")]


@pytest.fixture(scope="module", params=CAPS, ids=lambda c: f"{c[0]}_{c[1]}")
def out(request):
    nc, nr = request.param
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "data" / "object_contact.py"), str(nc), str(nr), "1" if NO_VARINIT else "0"],
                       capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, f"exit {r.returncode}:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}"
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    assert line, r.stdout[-2000:]
    res = json.loads(line[-1][len("RESULT "):])
    assert res["capacity"] == [nc, nr] and min(res["sets"].values()) >= 24, res["sets"]
    return res


def test_bit_for_bit_with_the_output_off(out):
    for c in CASES:
        assert out[c]["same_step"] and out[c]["same_taped"], (c, out[c]["same_step"], out[c]["same_taped"])
    print(f"\n{out['capacity']}: three steps of step and of diff.step bit for bit with the output on and off ({', '.join(CASES)})")


def test_taped_output_is_the_steps(out):
    for c in CASES:
        assert out[c]["taped_state"] and out[c]["taped_out_all"], (c, out[c]["taped_state"], out[c]["taped_out_all"])


def test_momentum_in_the_air(out):
    g, T, mass = np.asarray(out["gravity"]), out["T"], out["mass"]
    for p, tol in (("f64", 1e-7), ("f32", 2e-3)):
        a = out[f"air_{p}"]["air"]
        imp, exp, ok = np.asarray(a["imp"]), np.asarray(a["exp"]), np.asarray(a["solved"])
        assert ok.sum() >= len(ok) // 2, (p, ok.sum(), len(ok))
        scale = np.maximum(np.maximum(np.linalg.norm(imp, axis=1), np.linalg.norm(exp, axis=1)), mass * np.linalg.norm(g) * T)
        err = np.linalg.norm(imp - exp, axis=1) / scale
        assert (np.linalg.norm(imp, axis=1)[ok] > 10 * mass * np.linalg.norm(g) * T).all(), (p, np.linalg.norm(imp, axis=1)[ok].min())
        assert err[ok].max() <= tol, (p, err[ok].max(), np.argsort(-err * ok)[:5].tolist())
        print(f"\n{out['capacity']} {p}: {int(ok.sum())} of {len(ok)} air worlds, |sum of impulses - (m dv - m g T)| / scale median "
              f"{np.median(err[ok]):.1e}, max {err[ok].max():.1e}; impulse {np.median(np.linalg.norm(imp, axis=1)[ok]):.3f} N s median")


def test_bodies(out):
    for c in CASES:
        r = out[c]
        assert r["world_body"] and r["zero_where_none"] and r["ordered"], (c, r["world_body"], r["zero_where_none"], r["ordered"])
        assert sum(1 for b in r["bodies"] if b) >= len(r["bodies"]) // 2, (c, r["bodies"])
        for w, (pk, ni) in enumerate(zip(r["peak"], r["normal_imp"])):
            assert all(f > 0 for f, i in zip(pk, ni) if i > 0), (c, w, pk, ni)
    for p in ("f32", "f64"):
        names = {b for x in out[f"floor_{p}"]["bodies"] for b in x}
        assert names and all(n.endswith("_r") for n in names), (p, sorted(names))
    print(f"\n{out['capacity']}: bodies touched in the air "
          f"{sorted({b for x in out['air_f64']['bodies'] for b in x})}; on the floor {sorted({b for x in out['floor_f64']['bodies'] for b in x})}")


def test_cpu_reference(out):
    for s in ("air", "floor"):
        c = out[f"{s}_f64"]["cpu"]
        rel, ok = np.asarray(c["rel"]), np.asarray(c["solved"])
        assert ok.sum() >= len(ok) // 2, (s, ok.sum())
        assert rel[ok].max() <= 1e-10, (s, rel[ok].max(), np.argsort(-rel * ok)[:5].tolist())
        print(f"\n{out['capacity']} {s}: the CPU engine's float64 output against the GPU's, {int(ok.sum())} worlds, max {rel[ok].max():.1e}")
