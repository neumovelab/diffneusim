"""GPU checks for dn.actuator_length, dn.actuator_moment and dn.transmission (bindings/transmission14_ext.cu).
Runs tests/data/transmission_gpu.py in fresh processes (one body per process), checking float32 and float64 on:
  - compiled synthetic bodies (ball hips, coupled hinge, fixed and moving sites) without and with D16_BODY_ROW_CF;
  - shipped bodies covering both row functions (M356C-SRC: row_ms_rec, nv=37; M416C-SRC: row_ms_rec_cf + mus_split +
    mus_w2, nv=77 > 64);
  - models with free objects and handle isolation across cases sharing a body build.

    python -m pytest tests/test_transmission_gpu.py -q      (needs a CUDA GPU)
"""
import json
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _run(*args):
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "data" / "transmission_gpu.py"), *args],
                       capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, f"exit {r.returncode}:\nSTDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-4000:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("row_cf", [0, 1])
def test_gpu_compiled_body(tmp_path, row_cf):
    pytest.importorskip("mujoco")
    r = _run("compiled", str(row_cf), str(tmp_path / f"body_{row_cf}"))
    print(r)
    assert r["row_cf"] is bool(row_cf)
    assert r["wl64"] < 1e-14 and r["wr64"] < 1e-14 and r["wl32"] < 1e-5 and r["wr32"] < 1e-5, r
    assert r["w0"] < 1e-14 and r["wfd"] < 1e-9, r
    for tag in ("f32", "f64"):
        assert r["stage"][tag]["row_cf"] == row_cf and r["stage"][tag]["bit_for_bit"] is True, (tag, r)
    assert all(v == 1 for v in r["launches"].values()), r["launches"]


@pytest.mark.parametrize("body_name, want_row_cf", [
    ("M356C-SRC", 0),
    ("M416C-SRC", 1),
])
def test_gpu_shipped_body(body_name, want_row_cf):
    pytest.importorskip("mujoco")
    r = _run("shipped", body_name)
    print(r)
    assert r["wfd"] < 1e-9, r
    for tag in ("f32", "f64"):
        assert r["stage"][tag]["row_cf"] == want_row_cf and r["stage"][tag]["bit_for_bit"] is True, (tag, r)
    assert all(v == 1 for v in r["launches"].values()), r["launches"]


def test_gpu_shipped_m416_transmission():
    """GPU transmission on M416C-SRC (D16_NV_GT64, D16_BODY_ROW_CF, nv=77, nm=416) without loading the split-muscle
    GPU engine Data: central differences, CSR unpack, single kernel launch, and GPU vs CPU agreement."""
    pytest.importorskip("mujoco")
    r = _run("shipped_tx", "M416C-SRC")
    print(r)
    assert r["wfd"] < 1e-9, r
    assert r["vs_cpu"]["f64"]["dl_cpu"] < 1e-14 and r["vs_cpu"]["f64"]["dr_cpu"] < 1e-14, r
    assert r["vs_cpu"]["f32"]["dl_cpu"] < 1e-5 and r["vs_cpu"]["f32"]["dr_cpu"] < 1e-5, r
    assert all(v == 1 for v in r["launches"].values()), r["launches"]


def test_gpu_objects_and_handle_isolation():
    r = _run("objects")
    assert r["ok"] is True and r["diff_mg"] > 1e-4, r
