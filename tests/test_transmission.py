"""CPU checks for dn.actuator_length, dn.actuator_moment and dn.transmission (MuJoCo's mj_transmission):

  1. CSR metadata (m.moment_rownnz, m.moment_rowadr, m.moment_colind, m.nJmom), including sorting of unsorted row_dof
     entries and bit-for-bit unpacking with mujoco.mju_sparse2dense.
  2. Compiled synthetic bodies (ball joints, coupled hinge, fixed sites, moving sites), built both without and with
     D16_BODY_ROW_CF (row_ms_rec and row_ms_rec_cf):
       - fixed-site muscles against MuJoCo 3.16.0's actuator_length and actuator_moment (with coupling G);
       - moving-site muscles at driving angle zero against MuJoCo's actuator_length;
       - every muscle (including moving sites, ball joints and coupled hinges) against central differences of the
         engine's own actuator_length dof by dof in the tangent chart;
       - -R' F against k_mus's torque tau on the same state, bit for bit (0 ULP), in float32 and float64, for both
         row_ms_rec and row_ms_rec_cf (plus a positive control that the two row functions differ by >= 1 ULP).
  3. Shipped bodies on both row functions (M356C-SRC: row_ms_rec, nv=37; M416C-SRC: row_ms_rec_cf, nv=77 > 64):
       - central differences of actuator_length in the tangent chart;
       - -R' F == tau bit for bit against k_mus in float32 and float64, dense and sparse.
  4. API contracts: transmission == (actuator_length, actuator_moment), models with free objects (q width nq_body and
     nq), batch sizes n = 0 / 1 / N, non-contiguous q, handle isolation across cases sharing a body build, and
     fail-fast refusals.

    python -m pytest tests/test_transmission.py -q
"""
import ctypes
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from diffneusim.engine.transmission14 import moment_csr  # noqa: E402


def _run_py(code, *, cache_dir=None, ok=True):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=f"{ROOT}{os.pathsep}{ROOT / 'tests'}")
    if cache_dir is not None:
        env["XDG_CACHE_HOME"] = str(cache_dir)
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    if not ok:
        assert r.returncode != 0, r.stdout
        return r.stderr
    assert r.returncode == 0, f"exit {r.returncode}\nSTDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-4000:]}"
    return r.stdout


def _build_kmus_shim_code():
    """Python helper snippet run inside subprocesses to build tests/data/kmus_stage_shim.cpp for the process's body."""
    return r'''
import ctypes, os, pathlib, subprocess
import numpy as np
from diffneusim import _cache
from diffneusim._paths import ROOT as PKG
from diffneusim.engine import build_tag as BT, case_tables as KG
from diffneusim.engine.transmission14 import _extract_kmus_host_tables

def build_kmus_shim(m):
    from diffneusim.engine import d16_body as BODY
    cxx = os.environ.get("CXX", "c++")
    h = BODY.HEADER if BODY.EXTERNAL else (PKG / "core" / "soft" / "gpu" / "generated" / f"body_{BODY.TAG}.cuh")
    hroot = pathlib.Path(BODY.HEADER_ROOT).resolve() if BODY.EXTERNAL else None
    flags = [*_cache.HOST_FLAGS, "-std=c++17", "-O2", "-fPIC", "-shared", f'-DD16_BODY_HEADER="soft/gpu/generated/{h.name}"']
    if BODY.PHASE_B:
        flags.append("-DD16_NV_GT64")
    flags += KG.law_flags(m.case)
    src = PKG.parent / "tests" / "data" / "kmus_stage_shim.cpp"
    base = [src, PKG / "core" / "cpu_engine" / "fiber" / "cuda_runtime.h", PKG / "core" / "soft" / "gpu" / "k_mus_host.cuh"]
    tflags = flags + _cache.compiler(cxx)
    if BODY.EXTERNAL:
        tag = BT.tag(PKG, base, tflags, extra_headers=BODY.HEADERS, include_dirs=(hroot,))
    else:
        tag = BT.tag(PKG, base + [h], tflags)
    out = _cache.root() / "kmus_stage_shim" / tag
    lib_path = out / f"libkmus_shim_{BODY.TAG}.so"
    if not lib_path.exists():
        out.mkdir(parents=True, exist_ok=True)
        _extract_kmus_host_tables(out)
        cmd = [cxx] + flags + ["-I", str(PKG / "core" / "cpu_engine" / "fiber"), "-I", str(out)]
        if hroot is not None:
            cmd += ["-I", str(hroot)]
        cmd += ["-I", str(PKG / "core"), "-I", str(PKG / "core" / "include"), "-I", str(PKG / "core" / "soft" / "gpu"), str(src)]
        tmp = lib_path.with_name(f"{lib_path.name}.{os.getpid()}.tmp")
        r = subprocess.run(cmd + ["-o", str(tmp)], capture_output=True, text=True)
        assert r.returncode == 0, f"kmus_stage_shim build failed:\n{r.stdout}{r.stderr}"
        os.replace(tmp, lib_path)
    L = ctypes.CDLL(str(lib_path))
    L.kmus_shim_new.restype = ctypes.c_void_p
    info = (ctypes.c_int * 4)()
    L.kmus_shim_info(info)
    return L, tuple(int(x) for x in info)

def run_kmus_shim(L, m, q, lce, a, u, dt, niter=6):
    prec = 0 if q.dtype == np.float32 else 1
    ft = np.float32 if prec == 0 else np.float64
    C = m.case
    nm = int(C["dims"][2])
    perm = C["perm"] if "perm" in C else np.arange(nm, dtype=np.int32)
    keep = [np.ascontiguousarray(C[k], dtype=ft if (k in KG.FLOATS or C[k].dtype.kind == "f") else np.int32) for k in KG.TABLE]
    keep.append(np.ascontiguousarray(perm, dtype=np.int32))
    keep += [np.ascontiguousarray(C[k], dtype=ft if C[k].dtype.kind == "f" else np.int32) for k in KG.law_names(C)]
    VP = ctypes.c_void_p
    tabs = (VP * len(keep))(*[x.ctypes.data for x in keep])
    dims = np.asarray(KG.bind_dims(C), dtype=np.int32)
    h = VP(L.kmus_shim_new(prec, dims.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), tabs))
    n = q.shape[0]
    ins = [np.ascontiguousarray(x, dtype=ft) for x in (q, lce, a, u)]
    tau = np.empty((n, m.nv_body), dtype=ft)
    lo = np.empty((n, m.nmus), dtype=ft)
    ao = np.empty((n, m.nmus), dtype=ft)
    Fo = np.empty((n, m.nmus), dtype=ft)
    L.kmus_shim_run(prec, h, n, *[x.ctypes.data_as(VP) for x in ins], ctypes.c_double(dt), int(niter),
                    *[x.ctypes.data_as(VP) for x in (tau, lo, ao, Fo)])
    return tau, lo, ao, Fo

def tau_in_kmus_order(R_dense, F, case):
    """Recompute -R' F in k_mus's exact gather order (round/lane/slot, i.e. perm order, stage = F*r, acc = acc - stage)."""
    ft = R_dense.dtype
    n, nm, nv = R_dense.shape
    perm = case["perm"] if "perm" in case else np.arange(nm, dtype=np.int32)
    ro, rd = case["row_off"], case["row_dof"]
    tau = np.zeros((n, nv), dtype=ft)
    for mi in range(nm):
        m_idx = int(perm[mi])
        r0, r1 = int(ro[m_idx]), int(ro[m_idx + 1])
        fm = F[:, m_idx]
        for k in range(r0, r1):
            d = int(rd[k])
            stage = fm * R_dense[:, m_idx, d]
            tau[:, d] = tau[:, d] - stage
    return tau

def tau_from_sparse_in_kmus_order(R_sparse, F, case, rownnz, rowadr, colind):
    ft = R_sparse.dtype
    n = R_sparse.shape[0]
    nm = len(rownnz)
    nv = int(case["dims"][1])
    perm = case["perm"] if "perm" in case else np.arange(nm, dtype=np.int32)
    ro, rd = case["row_off"], case["row_dof"]
    tau = np.zeros((n, nv), dtype=ft)
    pos = {}
    for mi in range(nm):
        a0, nn = int(rowadr[mi]), int(rownnz[mi])
        for j in range(nn):
            pos[(mi, int(colind[a0 + j]))] = a0 + j
    for mi in range(nm):
        m_idx = int(perm[mi])
        r0, r1 = int(ro[m_idx]), int(ro[m_idx + 1])
        fm = F[:, m_idx]
        for k in range(r0, r1):
            d = int(rd[k])
            stage = fm * R_sparse[:, pos[(m_idx, d)]]
            tau[:, d] = tau[:, d] - stage
    return tau

def same_bits(a, b):
    it = {np.dtype(np.float32): np.int32, np.dtype(np.float64): np.int64}[a.dtype]
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(np.ascontiguousarray(a).view(it), np.ascontiguousarray(b).view(it))
'''


def test_moment_csr_sorts_unsorted_and_refuses_bad():
    """moment_csr sorts unsorted row_dof ascending, builds a valid inverse permutation slot_to_csr, and refuses invalid cases."""
    case = {
        "dims": np.array([10, 8, 3, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int32),
        "row_off": np.array([0, 3, 3, 6], dtype=np.int32),
        "row_dof": np.array([6, 2, 4, 7, 1, 5], dtype=np.int32),
    }
    rownnz, rowadr, colind, slot_to_csr = moment_csr(case, 8)
    assert rownnz.dtype == np.int32 and rowadr.dtype == np.int32 and colind.dtype == np.int32
    assert not rownnz.flags.writeable and not rowadr.flags.writeable and not colind.flags.writeable
    assert rownnz.tolist() == [3, 0, 3]
    assert rowadr.tolist() == [0, 3, 3]
    assert colind.tolist() == [2, 4, 6, 1, 5, 7]
    assert slot_to_csr.tolist() == [2, 0, 1, 5, 3, 4]
    for i, d in enumerate(case["row_dof"]):
        assert colind[slot_to_csr[i]] == d

    # Duplicate dof refused
    bad_dup = dict(case, row_dof=np.array([2, 2, 4, 7, 1, 5], dtype=np.int32))
    with pytest.raises(AssertionError, match="duplicate dof"):
        moment_csr(bad_dup, 8)

    # Out-of-range dof refused
    bad_rng = dict(case, row_dof=np.array([8, 2, 4, 7, 1, 5], dtype=np.int32))
    with pytest.raises(AssertionError, match="out of"):
        moment_csr(bad_rng, 8)

    # Mismatched nv refused
    with pytest.raises(AssertionError, match="nv"):
        moment_csr(case, 7)


@pytest.mark.parametrize("row_cf", [False, True])
def test_compiled_body_mujoco_fd_and_bit_for_bit(tmp_path, row_cf):
    """C3 compiled synthetic body (ball hips, coupled hinge, fixed and moving sites), built without and with D16_BODY_ROW_CF:
    MuJoCo 3.16.0 comparison (fixed sites + zero-angle moving sites + mju_sparse2dense), central differences in the tangent
    chart, unsorted row_dof sparse sorting, and -R' F == tau bit for bit against k_mus in float32 and float64."""
    pytest.importorskip("mujoco")
    cache = tmp_path / "cache"
    bdir = tmp_path / f"body_rcf_{int(row_cf)}"
    code = _build_kmus_shim_code() + f'''
import copy, json, pathlib
import mujoco, numpy as np, torch
import diffneusim as dn
from diffneusim.model import mjcf
from diffneusim.engine.transmission14 import moment_csr
import test_mjcf_muscles as TM

out, xml = TM.compile_body(pathlib.Path({str(bdir)!r}))
if {row_cf!r}:
    bt = out["body_dir"] / "body.toml"
    bt.write_bytes(bt.read_bytes() + b"\\n[build]\\nrow_cf = true\\n")
law = out["law_dict"]
raw, m_mj = mjcf.compiled(xml, False), mjcf.compiled(xml, True)
cpl = mjcf.couplings(m_mj, "muscled")
_, _, jq, jd, _, _ = mjcf.tree(m_mj, cpl)
G = mjcf.coupling_matrix(m_mj, cpl, jd, law["nv"])
B_ctx = dict(m=m_mj, cpl=cpl)
m = dn.Model.load(out["body_dir"])

# Verify build selected the expected row function
L_shim, sinfo = build_kmus_shim(m)
assert sinfo == (m.nq_body, m.nv_body, m.nmus, {1 if row_cf else 0}), sinfo

# 1. Fixed-site muscles against MuJoCo 3.16.0 (lengths, dense moment arms, sparse CSR mju_sparse2dense)
st = TM._states(B_ctx, 24, 11)
q64 = torch.tensor(np.array([qr for _, qr in st]), dtype=torch.float64)
q32 = q64.float()
L64, R64 = dn.transmission(m, q64)
R64_sp = dn.actuator_moment(m, q64, sparse=True)
L64_s, R64_sp2 = dn.transmission(m, q64, sparse=True)
assert torch.equal(L64, dn.actuator_length(m, q64)) and torch.equal(L64, L64_s)
assert torch.equal(R64, dn.actuator_moment(m, q64)) and torch.equal(R64_sp, R64_sp2)
wl64 = wr64 = 0.0
for i, (q_mj, _) in enumerate(st):
    Lm, Rm = TM._mujoco_paths(raw, q_mj)
    wl64 = max(wl64, float(np.max(np.abs(L64[i, TM.FIXED].numpy() - Lm[TM.FIXED]) / Lm[TM.FIXED])))
    wr64 = max(wr64, float(np.max(np.abs(R64[i, TM.FIXED].numpy() - (Rm @ G)[TM.FIXED])) / np.max(np.abs(Rm[TM.FIXED]))))
    unpacked = np.zeros((m.nmus, m.nv_body), dtype=np.float64)
    mujoco.mju_sparse2dense(unpacked, R64_sp[i].numpy(), m.moment_rownnz, m.moment_rowadr, m.moment_colind)
    assert same_bits(unpacked, R64[i].numpy()), "mju_sparse2dense unpack must match dense R bit for bit"
assert wl64 < 1e-14 and wr64 < 1e-14, (wl64, wr64)

# Float32 accuracy against float64
L32, R32 = dn.transmission(m, q32)
R32_sp = dn.actuator_moment(m, q32, sparse=True)
wl32 = float((L32.double() - L64).abs().max() / L64.abs().max())
wr32 = float((R32.double() - R64).abs().max() / R64.abs().max())
assert wl32 < 1e-5 and wr32 < 1e-5, (wl32, wr32)
for i in range(len(st)):
    u32 = np.zeros((m.nmus, m.nv_body), dtype=np.float64)
    mujoco.mju_sparse2dense(u32, R32_sp[i].numpy().astype(np.float64), m.moment_rownnz, m.moment_rowadr, m.moment_colind)
    assert same_bits(u32.astype(np.float32), R32[i].numpy())

# Exact zeros on root columns and excluded dofs
assert bool((R64[:, :, :6] == 0).all()) and bool((R32[:, :, :6] == 0).all())

# 2. Moving-site muscles at driving angle 0 match MuJoCo actuator_length
st0 = TM._states(B_ctx, 12, 12, zero=("knee_r", "knee_l"))
q0 = torch.tensor(np.array([qr for _, qr in st0]), dtype=torch.float64)
L0 = dn.actuator_length(m, q0).numpy()
w0 = max(float(np.max(np.abs(L0[i] - TM._mujoco_paths(raw, q_mj)[0]) / L0[i])) for i, (q_mj, _) in enumerate(st0))
assert w0 < 1e-14, w0

# 3. Fourth-order central differences of actuator_length dof by dof in the tangent chart, per muscle
h, stencil = 1e-3, ((-1 / 12, 2), (8 / 12, 1), (-8 / 12, -1), (1 / 12, -2))
wfd = 0.0
for _, qr in st[:8]:
    R_an = dn.actuator_moment(m, torch.tensor(qr[None], dtype=torch.float64))[0].numpy()
    qs = np.array([TM._perturb(qr, law, d, s * h) for d in range(m.nv_body) for _, s in stencil])
    Ls = dn.actuator_length(m, torch.tensor(qs, dtype=torch.float64)).numpy().reshape(m.nv_body, len(stencil), -1)
    fd = (sum(w * Ls[:, k, :] for k, (w, _) in enumerate(stencil)) / h).T
    per = np.max(np.abs(R_an - fd), axis=1) / np.max(np.abs(R_an), axis=1)
    wfd = max(wfd, float(np.max(per)))
assert wfd < 1e-9, wfd

# 4. Unsorted row_dof case: verify sparse CSR still sorts ascending and matches bit for bit
m_uns = copy.copy(m)
C_uns = dict((k, v.copy()) for k, v in m.case.items())
ro, rd = C_uns["row_off"], C_uns["row_dof"]
js, ss = C_uns["jent_slot"], C_uns["site_slot"]
jo, so = C_uns["jent_off"], C_uns["site_off"]
sm = C_uns["site_moving"]
flipped = 0
for mi in range(m.nmus):
    r0, r1 = int(ro[mi]), int(ro[mi + 1])
    nd = r1 - r0
    if nd >= 2:
        rd[r0:r1] = rd[r0:r1][::-1]
        for e in range(int(jo[mi]), int(jo[mi + 1])):
            b = int(C_uns["jent_body"][e])
            if int(C_uns["body_jtype"][b]) == 3:
                # keep ball's 3 consecutive slots intact; only reverse non-ball muscles
                rd[r0:r1] = rd[r0:r1][::-1]
                break
        else:
            for e in range(int(jo[mi]), int(jo[mi + 1])):
                js[e] = nd - 1 - int(js[e])
            for s in range(int(so[mi]), int(so[mi + 1])):
                if int(sm[s]):
                    ss[s] = nd - 1 - int(ss[s])
            flipped += 1
assert flipped > 0
m_uns.case = C_uns
m_uns.moment_rownnz, m_uns.moment_rowadr, m_uns.moment_colind, m_uns._moment_slot_to_csr = moment_csr(C_uns, m.nv_body)
assert np.array_equal(m_uns.moment_colind, m.moment_colind)
assert not np.array_equal(C_uns["row_dof"], m.case["row_dof"])
assert torch.equal(dn.actuator_moment(m_uns, q64, sparse=True), R64_sp)
assert torch.equal(dn.actuator_moment(m_uns, q64, sparse=False), R64)

# 5. Bit-for-bit -R' F == tau against k_mus on the same state, float32 and float64, dense and sparse
rng = np.random.default_rng(101)
n = q64.shape[0]
lopt = m.case["lopt"]
lce64 = np.repeat(lopt[None], n, 0) * rng.uniform(0.85, 1.15, (n, m.nmus))
a64 = rng.uniform(0.05, 0.8, (n, m.nmus))
u64 = rng.uniform(0.05, 0.9, (n, m.nmus))
for dt_np, qt, R_d, R_s, label in ((np.float64, q64, R64, R64_sp, "f64"), (np.float32, q32, R32, R32_sp, "f32")):
    tau_k, _, _, F_k = run_kmus_shim(L_shim, m, qt.numpy(), lce64.astype(dt_np), a64.astype(dt_np), u64.astype(dt_np), m.timestep)
    assert np.isfinite(tau_k).all() and np.isfinite(F_k).all() and float(np.abs(tau_k).max()) > 1.0
    tau_d = tau_in_kmus_order(R_d.numpy(), F_k, m.case)
    tau_s = tau_from_sparse_in_kmus_order(R_s.numpy(), F_k, m.case, m.moment_rownnz, m.moment_rowadr, m.moment_colind)
    assert same_bits(tau_d, tau_k), f"{{label}} dense -R'F != k_mus tau bit for bit: max diff {{np.abs(tau_d - tau_k).max()}}"
    assert same_bits(tau_s, tau_k), f"{{label}} sparse -R'F != k_mus tau bit for bit: max diff {{np.abs(tau_s - tau_k).max()}}"
    tau_mm = -np.einsum("nmv,nm->nv", R_d.numpy(), F_k)
    rel_mm = float(np.max(np.abs(tau_mm - tau_k)) / np.max(np.abs(tau_k)))
    assert rel_mm < (1e-14 if dt_np == np.float64 else 1e-5), (label, rel_mm)

print("RESULT " + json.dumps(dict(row_cf={row_cf!r}, wl64=wl64, wr64=wr64, wl32=wl32, wr32=wr32, w0=w0, wfd=wfd,
                                  flipped=flipped, R32_bits=R32.numpy().view(np.int32).ravel()[:64].tolist())))
'''
    res = json.loads(_run_py(code, cache_dir=cache).split("RESULT ", 1)[1])
    print(f"compiled row_cf={row_cf}: wl64={res['wl64']:.2e} wr64={res['wr64']:.2e} wl32={res['wl32']:.2e} "
          f"wr32={res['wr32']:.2e} w0={res['w0']:.2e} wfd={res['wfd']:.2e} flipped={res['flipped']}")
    assert res["row_cf"] is row_cf


@pytest.mark.parametrize("body_name, want_row_cf", [("M356C-SRC", 0), ("M416C-SRC", 1)])
def test_shipped_bodies_fd_and_bit_for_bit(tmp_path, body_name, want_row_cf):
    """Shipped bodies covering both row functions (M356C-SRC: row_ms_rec, nv=37; M416C-SRC: row_ms_rec_cf, nv=77 > 64):
    CSR ascending order, central differences in the tangent chart, and -R' F == tau bit for bit against k_mus in f32 and f64."""
    pytest.importorskip("mujoco")
    cache = tmp_path / "cache"
    code = _build_kmus_shim_code() + f'''
import json, pathlib
import mujoco, numpy as np, torch
import diffneusim as dn
from test_sensors import states
import test_mjcf_muscles as TM

m = dn.Model.load({body_name!r})
L_shim, sinfo = build_kmus_shim(m)
assert sinfo == (m.nq_body, m.nv_body, m.nmus, {want_row_cf}), sinfo
law = json.loads(pathlib.Path(m.law_path).read_text())

# Check CSR metadata strictly ascending per row
assert m.moment_rownnz.shape == (m.nmus,) and m.moment_rowadr.shape == (m.nmus,)
assert int(m.moment_rownnz.sum()) == m.nJmom == int(m.moment_colind.shape[0])
for i in range(m.nmus):
    a0, nn = int(m.moment_rowadr[i]), int(m.moment_rownnz[i])
    c = m.moment_colind[a0:a0 + nn]
    assert nn <= 1 or bool((c[1:] > c[:-1]).all()), (i, c.tolist())

q64, _ = states(m, 8, 202)
q32 = q64.float()
L64, R64 = dn.transmission(m, q64)
R64_sp = dn.actuator_moment(m, q64, sparse=True)
L32, R32 = dn.transmission(m, q32)
R32_sp = dn.actuator_moment(m, q32, sparse=True)

# Unpack check
for i in range(q64.shape[0]):
    u = np.zeros((m.nmus, m.nv_body), dtype=np.float64)
    mujoco.mju_sparse2dense(u, R64_sp[i].numpy(), m.moment_rownnz, m.moment_rowadr, m.moment_colind)
    assert same_bits(u, R64[i].numpy())

# Fourth-order central differences on 2 random poses across all nv_body dofs, per muscle
h, stencil = 1e-4, ((-1 / 12, 2), (8 / 12, 1), (-8 / 12, -1), (1 / 12, -2))
wfd = 0.0
nz_rows = m.moment_rownnz > 0
for i in range(2):
    qr = q64[i].numpy()
    qs = np.array([TM._perturb(qr, law, d, s * h) for d in range(m.nv_body) for _, s in stencil])
    Ls = dn.actuator_length(m, torch.tensor(qs, dtype=torch.float64)).numpy().reshape(m.nv_body, len(stencil), -1)
    fd = (sum(w * Ls[:, k, :] for k, (w, _) in enumerate(stencil)) / h).T
    Rm = R64[i].numpy()
    if (~nz_rows).any():
        assert bool((Rm[~nz_rows] == 0).all()) and float(np.max(np.abs(fd[~nz_rows]))) < 1e-12
    wfd = max(wfd, float(np.max(np.max(np.abs(Rm[nz_rows] - fd[nz_rows]), axis=1) / np.max(np.abs(Rm[nz_rows]), axis=1))))
assert wfd < 1e-9, wfd

# Bit-for-bit -R' F == tau against k_mus in float64 and float32
rng = np.random.default_rng(303)
n = q64.shape[0]
lce64 = np.repeat(m.case["lopt"][None], n, 0) * rng.uniform(0.9, 1.1, (n, m.nmus))
a64 = rng.uniform(0.05, 0.7, (n, m.nmus))
u64 = rng.uniform(0.05, 0.8, (n, m.nmus))
for dt_np, qt, R_d, R_s, label in ((np.float64, q64, R64, R64_sp, "f64"), (np.float32, q32, R32, R32_sp, "f32")):
    tau_k, _, _, F_k = run_kmus_shim(L_shim, m, qt.numpy(), lce64.astype(dt_np), a64.astype(dt_np), u64.astype(dt_np), m.timestep)
    assert np.isfinite(tau_k).all() and np.isfinite(F_k).all() and float(np.abs(tau_k).max()) > 10.0
    tau_d = tau_in_kmus_order(R_d.numpy(), F_k, m.case)
    tau_s = tau_from_sparse_in_kmus_order(R_s.numpy(), F_k, m.case, m.moment_rownnz, m.moment_rowadr, m.moment_colind)
    assert same_bits(tau_d, tau_k), f"{{label}} dense -R'F != k_mus tau bit for bit"
    assert same_bits(tau_s, tau_k), f"{{label}} sparse -R'F != k_mus tau bit for bit"

print("RESULT " + json.dumps(dict(body={body_name!r}, row_cf=sinfo[3], nv=m.nv_body, nm=m.nmus, nJmom=m.nJmom, wfd=wfd)))
'''
    res = json.loads(_run_py(code, cache_dir=cache).split("RESULT ", 1)[1])
    print(f"shipped {body_name}: row_cf={res['row_cf']} nv={res['nv']} nm={res['nm']} nJmom={res['nJmom']} wfd={res['wfd']:.2e}")
    assert res["row_cf"] == want_row_cf and res["wfd"] < 1e-9


def test_row_cf_positive_control(tmp_path):
    """Positive control: on the same body and poses, row_ms_rec and row_ms_rec_cf agree closely but differ by >= 1 ULP on
    at least one entry, proving the bit-for-bit check distinguishes the two row functions."""
    pytest.importorskip("mujoco")
    cache = tmp_path / "cache"
    bdir = tmp_path / "body_pos"
    out_vals = {}
    for row_cf in (False, True):
        sub = bdir / f"rcf_{int(row_cf)}"
        code = f'''
import json, pathlib
import numpy as np, torch
import diffneusim as dn
from diffneusim.model import mjcf
import test_mjcf_muscles as TM
out, xml = TM.compile_body(pathlib.Path({str(sub)!r}))
if {row_cf!r}:
    bt = out["body_dir"] / "body.toml"
    bt.write_bytes(bt.read_bytes() + b"\\n[build]\\nrow_cf = true\\n")
m_mj = mjcf.compiled(xml, True)
cpl = mjcf.couplings(m_mj, "muscled")
m = dn.Model.load(out["body_dir"])
st = TM._states(dict(m=m_mj, cpl=cpl), 16, 44)
q = torch.tensor(np.array([qr for _, qr in st]), dtype=torch.float64)
R = dn.actuator_moment(m, q).numpy()
print("RESULT " + json.dumps(dict(bits=R.view(np.int64).ravel().tolist(), max_abs=float(np.abs(R).max()))))
'''
        out_vals[row_cf] = json.loads(_run_py(code, cache_dir=cache).split("RESULT ", 1)[1])
    a = np.array(out_vals[False]["bits"], dtype=np.int64).view(np.float64)
    b = np.array(out_vals[True]["bits"], dtype=np.int64).view(np.float64)
    assert not np.array_equal(out_vals[False]["bits"], out_vals[True]["bits"]), "expected >= 1 ULP difference between row_ms_rec and row_ms_rec_cf"
    assert float(np.max(np.abs(a - b)) / np.max(np.abs(a))) < 1e-14


def test_api_objects_edge_cases_and_refusals(tmp_path):
    """Models with free objects (q of width nq_body or nq), batch sizes 0/1/N, non-contiguous q, handle isolation across
    two cases sharing a body build (M356C-SRC vs G356-SRC), and fail-fast refusals."""
    cache = tmp_path / "cache"
    code = r'''
import copy, json, pathlib, tempfile
import numpy as np, torch
import diffneusim as dn
from diffneusim.objects import Object, write_model
from test_sensors import states

# Model with a free object on M356C-SRC
obj_path = write_model(pathlib.Path(tempfile.mkdtemp()) / "m356_obj.dnmodel", "M356C-SRC",
                       [Object.sphere("ball", radius=0.1, mass=0.4, inertia="shell")],
                       [dict(object="ball", with_="floor", law="soft")])
m_obj = dn.Model.load(obj_path)
assert m_obj.nq == m_obj.nq_body + 7 and m_obj.nv == m_obj.nv_body + 6
m_plain = dn.Model.load("M356C-SRC")
m_rigid = dn.Model.load("M356R-SRC")  # same build tag (a944653edd64_mmfloor_rampsb3l_n6t12)

q_body, _ = states(m_plain, 6, 77)
obj_q = torch.randn(6, 7, dtype=torch.float64)
q_full = torch.cat([q_body, obj_q], dim=1)

# Both q_body and q_full accepted on m_obj, identical outputs, independent of object pose
Lb, Rb = dn.transmission(m_obj, q_body)
Lf, Rf = dn.transmission(m_obj, q_full)
Rf_sp = dn.actuator_moment(m_obj, q_full, sparse=True)
assert Lb.shape == (6, m_obj.nmus) and Rb.shape == (6, m_obj.nmus, m_obj.nv_body) and Rf_sp.shape == (6, m_obj.nJmom)
assert torch.equal(Lb, Lf) and torch.equal(Rb, Rf)
q_full2 = torch.cat([q_body, obj_q + 5.0], dim=1)
assert torch.equal(dn.actuator_length(m_obj, q_full2), Lf)

# Non-contiguous q and batch sizes n = 0, n = 1
q_nc = q_body[::2]
assert not q_nc.is_contiguous()
Lnc, Rnc = dn.transmission(m_plain, q_nc)
assert torch.equal(Lnc, Lb[::2]) and torch.equal(Rnc, Rb[::2])
L0, R0 = dn.transmission(m_plain, torch.empty(0, m_plain.nq_body, dtype=torch.float32))
assert L0.shape == (0, m_plain.nmus) and R0.shape == (0, m_plain.nmus, m_plain.nv_body) and L0.dtype == torch.float32
R0s = dn.actuator_moment(m_plain, torch.empty(0, m_plain.nq_body, dtype=torch.float64), sparse=True)
assert R0s.shape == (0, m_plain.nJmom) and R0s.dtype == torch.float64
L1, R1 = dn.transmission(m_plain, q_body[:1])
assert torch.equal(L1, Lb[:1]) and torch.equal(R1, Rb[:1])

# Handle isolation: M356R-SRC shares build tag and matches M356C-SRC; a perturbed-path case copy gets its own handle
Lm = dn.actuator_length(m_plain, q_body)
Lr = dn.actuator_length(m_rigid, q_body)
assert torch.equal(Lm, Lr)
m_pert = copy.copy(m_plain)
m_pert.case = {k: v.copy() for k, v in m_plain.case.items()}
m_pert.case["site_off3"][0, 0] += 0.005
Lp = dn.actuator_length(m_pert, q_body)
diff_mg = float((Lm - Lp).abs().max())
assert diff_mg > 1e-4, f"expected perturbed site handle to change length, got {diff_mg}"
assert torch.equal(dn.actuator_length(m_plain, q_body), Lm)

# Fail-fast refusals
import pytest
refused = []
for name, fn in (
    ("1d", lambda: dn.actuator_length(m_plain, q_body[0])),
    ("width", lambda: dn.actuator_length(m_plain, q_body[:, :-1])),
    ("plain_obj_width", lambda: dn.actuator_length(m_plain, q_full)),
    ("dtype_i32", lambda: dn.actuator_length(m_plain, torch.zeros(2, m_plain.nq_body, dtype=torch.int32))),
    ("dtype_f16", lambda: dn.actuator_length(m_plain, q_body.half())),
    ("sparse_str", lambda: dn.actuator_moment(m_plain, q_body, sparse="yes")),
    ("grad", lambda: dn.actuator_length(m_plain, q_body.clone().requires_grad_(True))),
    ("not_model", lambda: dn.actuator_length(object(), q_body)),
):
    with pytest.raises(AssertionError):
        fn()
    refused.append(name)
assert len(refused) == 8, refused

print("RESULT " + json.dumps(dict(diff_mg=diff_mg, refused=refused)))
'''
    res = json.loads(_run_py(code, cache_dir=cache).split("RESULT ", 1)[1])
    assert len(res["refused"]) == 8 and res["diff_mg"] > 1e-4
