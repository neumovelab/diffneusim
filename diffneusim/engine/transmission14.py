"""Muscle-tendon length and moment-arm queries at arbitrary body poses (MuJoCo's mj_transmission, mjData.actuator_length,
mjData.actuator_moment, and CSR sparsity metadata moment_rownnz / moment_rowadr / moment_colind / nJmom).

    L = dn.actuator_length(m, q)                 # [n, nu]: each muscle's l_MTU at poses q [n, nq_body] (or [n, nq] with objects)
    R = dn.actuator_moment(m, q)                 # [n, nu, nv_body]: dl/dq in MuJoCo's dof space (ball columns: body-frame rotation)
    R_s = dn.actuator_moment(m, q, sparse=True)  # [n, nJmom]: CSR rows matching (m.moment_rownnz, m.moment_rowadr, m.moment_colind)
    L, R = dn.transmission(m, q, sparse=False)   # both from one launch

Sign convention (MuJoCo's, gear 1 only): qfrc_actuator = R' * actuator_force with actuator_force = -F (F >= 0), so the engine's
muscle torque tau = -R' F equals the muscle stage's torque on the same state bit for bit.

Implementation: one kernel template (bindings/transmission14_kernel.cuh) running the muscle stage's own mus_rel_fk, muscle_path,
KMUS_PATHG, and KMUS_ROW (row_ms_rec_cf on bodies built with D16_BODY_ROW_CF, else row_ms_rec), compiled per body in its own CUDA
extension (bindings/transmission14_ext.cu) for GPU tensors and in a cached host shared library (bindings/transmission14_cpu.cpp,
through core/cpu_engine/fiber/cuda_runtime.h) for CPU tensors. No source of the step changes.
"""
import ctypes
import hashlib
import os
import pathlib
import subprocess

import numpy as np
import torch

from diffneusim import _cache, options
from diffneusim._paths import ROOT

_KMUS_HOST_CUT = "// one substep k of the 14x reverse"

_GPU_EXT = {}          # fmad -> loaded PyTorch CUDA extension
_GPU_HANDLES = {}      # (id(ext), case_digest, dtype, device_index) -> int64 handle
_CPU_LIBS = {}         # (tag, header_root_str) -> (ctypes.CDLL, sizes)
_CPU_HANDLES = {}      # (id(lib), case_digest, prec) -> (void_p_handle, keep_arrays)


def moment_csr(case, nv_body):
    """Build MuJoCo 3.2+ CSR moment-arm metadata from a muscle case's row_off and row_dof, sorting each muscle's column indices
    ascending: returns read-only int32 arrays (moment_rownnz [nu], moment_rowadr [nu], moment_colind [nJmom], slot_to_csr [nJmom])."""
    row_off = np.asarray(case["row_off"], dtype=np.int32)
    row_dof = np.asarray(case["row_dof"], dtype=np.int32)
    nm = int(case["dims"][2])
    nv = int(case["dims"][1])
    assert nv == int(nv_body), f"moment_csr: case nv {nv} != model nv_body {nv_body}"
    assert row_off.ndim == 1 and row_off.shape[0] == nm + 1, f"moment_csr: row_off shape {row_off.shape}, expected ({nm + 1},)"
    assert row_dof.ndim == 1, f"moment_csr: row_dof must be 1D, got shape {row_dof.shape}"
    assert int(row_off[0]) == 0 and int(row_off[-1]) == int(row_dof.shape[0]), (
        f"moment_csr: row_off endpoints ({int(row_off[0])}, {int(row_off[-1])}) != (0, {row_dof.shape[0]})")
    nnz = int(row_dof.shape[0])
    rownnz = np.empty(nm, dtype=np.int32)
    rowadr = np.empty(nm, dtype=np.int32)
    colind = np.empty(nnz, dtype=np.int32)
    slot_to_csr = np.empty(nnz, dtype=np.int32)
    for i in range(nm):
        r0, r1 = int(row_off[i]), int(row_off[i + 1])
        assert 0 <= r0 <= r1 <= nnz, f"moment_csr: invalid row_off[{i}:{i + 2}] = ({r0}, {r1})"
        nd = r1 - r0
        rownnz[i] = nd
        rowadr[i] = r0
        if nd == 0:
            continue
        dofs = row_dof[r0:r1]
        order = np.argsort(dofs, kind="mergesort")
        sd = dofs[order]
        assert int(sd[0]) >= 0 and int(sd[-1]) < nv, f"moment_csr: muscle {i} dof out of [0, {nv}): {sd.tolist()}"
        assert nd == 1 or bool((sd[1:] > sd[:-1]).all()), f"moment_csr: muscle {i} has duplicate dof in row_dof: {dofs.tolist()}"
        colind[r0:r1] = sd
        inv = np.empty(nd, dtype=np.int32)
        inv[order] = np.arange(nd, dtype=np.int32)
        slot_to_csr[r0:r1] = r0 + inv
    for arr in (rownnz, rowadr, colind, slot_to_csr):
        arr.flags.writeable = False
    return rownnz, rowadr, colind, slot_to_csr


def _case_digest(m):
    """Content digest of the model's path/row tables and CSR slot map so distinct cases on one body build never alias handles."""
    from diffneusim.engine import case_tables as KG
    h = hashlib.sha1()
    h.update(f"{m.build}\0{m.nq_body}\0{m.nv_body}\0{m.nmus}\0".encode())
    C = m.case
    for k in ("dims", "site_off", "row_off", "row_dof", "jent_off", "jent_body", "jent_mask", "jent_slot",
              "site_body", "site_off3", "site_moving", "site_cdof_q", "site_slot", "site_coef",
              "body_jtype", "body_jaxis", "body_cpl_qadr", "body_cpl_coef",
              "lev_off", "slot_parent", "slot_kjt", "slot_qadr", "slot_vadr", "slot_pos", "slot_quat") + tuple(k for k in KG.POLY + KG.PIECES if k in C):
        h.update(k.encode() + b"\0" + np.ascontiguousarray(C[k]).tobytes())
    h.update(b"slot_to_csr\0" + np.ascontiguousarray(m._moment_slot_to_csr, dtype=np.int32).tobytes())
    return h.hexdigest()


def _pack_case_numpy(case, ft):
    """Pack case_tables.TABLE + perm (44 arrays), then a polynomial path case's POLY (8 more) and a case's with paths in pieces PIECES (7
    more), as contiguous numpy arrays in float type ft / int32, plus bind_dims."""
    from diffneusim.engine import case_tables as KG
    nm = int(case["dims"][2])
    perm = case["perm"] if "perm" in case else np.arange(nm, dtype=np.int32)
    tabs = [np.ascontiguousarray(case[k], dtype=ft if (k in KG.FLOATS or case[k].dtype.kind == "f") else np.int32)
            for k in KG.TABLE]
    tabs.append(np.ascontiguousarray(perm, dtype=np.int32))
    paths = (KG.POLY if KG.path_poly(case) else []) + (KG.PIECES if KG.path_pieces(case) else [])
    tabs += [np.ascontiguousarray(case[k], dtype=ft if k in KG.FLOATS else np.int32) for k in paths]   # by name, as x14cpu's
    assert len(tabs) == 44 + len(paths), len(tabs)
    dims = np.asarray(KG.bind_dims(case), dtype=np.int32)
    return tabs, dims


def _check_body(m, what):
    from diffneusim.engine import d16_body as BODY
    assert m.build == BODY.TAG, (
        f"{what}: model build {m.build!r} != process body build {BODY.TAG!r} (one body build per process)")
    assert (m.nq_body, m.nv_body, m.nmus) == (BODY.NQ, BODY.NV, BODY.NM), (
        f"{what}: model dims {(m.nq_body, m.nv_body, m.nmus)} != process body dims {(BODY.NQ, BODY.NV, BODY.NM)}")
    return BODY


def load_ext(fmad=True):
    """Build and load the per-body transmission CUDA extension (bindings/transmission14_ext.cu) once per content tag;
    fmad matches the engine (True for float32, False for float64)."""
    assert isinstance(fmad, bool), f"load_ext: fmad must be bool, got {fmad!r}"
    if fmad in _GPU_EXT:
        return _GPU_EXT[fmad]
    from diffneusim.engine import build_tag as BT, d16_body as BODY, ext_load, torch_req
    torch_req.check()
    SOFT = ROOT / "core" / "soft"
    h = BODY.HEADER if BODY.EXTERNAL else (SOFT / "gpu" / "generated" / f"body_{BODY.TAG}.cuh")
    assert h.is_file(), f"transmission: missing body header {h}"
    flags = ["-O3", "-std=c++17", "-lineinfo", "-DNDEBUG"] + ([] if fmad else ["-fmad=false"])
    flags += [f"""'-DD16_BODY_HEADER="soft/gpu/generated/{h.name}"'"""]
    if BODY.PHASE_B:
        flags.append("-DD16_NV_GT64")
    if BODY.EXTERNAL:
        srcs = [ROOT / "bindings" / "transmission14_ext.cu", ROOT / "bindings" / "transmission14_kernel.cuh"]
        tag = BT.tag(ROOT, srcs, flags, extra_headers=BODY.HEADERS, include_dirs=(BODY.HEADER_ROOT,))
        inc = [str(BODY.HEADER_ROOT), str(ROOT / "core"), str(ROOT / "core" / "include"), str(ROOT / "bindings")]
    else:
        srcs = [ROOT / "bindings" / "transmission14_ext.cu", ROOT / "bindings" / "transmission14_kernel.cuh", h]
        tag = BT.tag(ROOT, srcs, flags)
        inc = [str(ROOT / "core"), str(ROOT / "core" / "include"), str(ROOT / "bindings")]
    ext = ext_load.load(name=f"dn_transmission14_{tag}", sources=[str(srcs[0])], extra_include_paths=inc,
                        extra_cuda_cflags=flags, extra_cflags=["-O2", "-std=c++17"], verbose=False)
    options.record_build(f"dn_transmission14_{tag}", flags)
    _GPU_EXT[fmad] = ext
    return ext


def _gpu_handle(m, dtype, device_index):
    _check_body(m, "transmission")
    fmad = dtype == torch.float32
    ext = load_ext(fmad=fmad)
    from diffneusim.engine import case_tables as KG
    KG.check_msite_range(m.case, hasattr(ext, "msite_range"), "transmission (GPU extension)")   # the binary's own export
    KG.check_path_poly(m.case, tuple(ext.path_poly()) if hasattr(ext, "path_poly") else None, "transmission (GPU extension)")
    KG.check_path_pieces(m.case, hasattr(ext, "path_pieces"), "transmission (GPU extension)")
    sz = ext.sizes()
    assert tuple(sz[:3]) == (m.nq_body, m.nv_body, m.nmus), (
        f"transmission: GPU extension sizes {tuple(sz[:3])} != model {(m.nq_body, m.nv_body, m.nmus)}")
    key = (id(ext), _case_digest(m), dtype, int(device_index))
    if key in _GPU_HANDLES:
        return ext, _GPU_HANDLES[key]
    ft = np.float32 if dtype == torch.float32 else np.float64
    tabs_np, dims_np = _pack_case_numpy(m.case, ft)
    tabs_t = [torch.from_numpy(a) for a in tabs_np]
    slot_t = torch.from_numpy(np.ascontiguousarray(m._moment_slot_to_csr, dtype=np.int32).copy())
    dims_list = [int(x) for x in dims_np]
    up = ext.upload_f32 if dtype == torch.float32 else ext.upload_f64
    hid = int(up(tabs_t, dims_list, slot_t, int(device_index)))
    _GPU_HANDLES[key] = hid
    return ext, hid


def _extract_kmus_host_tables(out_dir):
    """Extract core/soft/gpu/k_mus_host.cuh's host part verbatim (as core/cpu_engine/build.sh does) into out_dir."""
    src = (ROOT / "core" / "soft" / "gpu" / "k_mus_host.cuh").read_text(encoding="utf-8")
    lines = src.splitlines(keepends=True)
    cut = next((i for i, line in enumerate(lines) if line.startswith(_KMUS_HOST_CUT)), None)
    assert cut is not None, f"transmission: {_KMUS_HOST_CUT!r} not found in k_mus_host.cuh"
    text = "".join(lines[:cut]) + "}  // namespace js::soft::gpu (closed by transmission14.py)\n"
    dst = out_dir / "k_mus_host_tables.inc"
    if not dst.exists() or dst.read_text(encoding="utf-8") != text:
        tmp = dst.with_name(f"k_mus_host_tables.inc.{os.getpid()}.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, dst)
    return dst


def _cpu_lib(m):
    BODY = _check_body(m, "transmission")
    hroot = pathlib.Path(BODY.HEADER_ROOT).resolve() if BODY.EXTERNAL else None
    key = (BODY.TAG, "" if hroot is None else str(hroot))
    if key in _CPU_LIBS:
        return _CPU_LIBS[key]
    from diffneusim.engine import build_tag as BT
    cxx = os.environ.get("CXX", "c++")
    SOFT = ROOT / "core" / "soft"
    h = BODY.HEADER if BODY.EXTERNAL else (SOFT / "gpu" / "generated" / f"body_{BODY.TAG}.cuh")
    assert h.is_file(), f"transmission: missing body header {h}"
    flags = [*_cache.HOST_FLAGS, "-std=c++17", "-O2", "-fPIC", "-shared", f'-DD16_BODY_HEADER="soft/gpu/generated/{h.name}"']
    if BODY.PHASE_B:
        flags.append("-DD16_NV_GT64")
    base_src = [
        ROOT / "bindings" / "transmission14_cpu.cpp",
        ROOT / "bindings" / "transmission14_kernel.cuh",
        ROOT / "core" / "cpu_engine" / "fiber" / "cuda_runtime.h",
        ROOT / "core" / "soft" / "gpu" / "k_mus_host.cuh",
    ]
    tag_flags = flags + _cache.compiler(cxx)
    if BODY.EXTERNAL:
        tag = BT.tag(ROOT, base_src, tag_flags, extra_headers=BODY.HEADERS, include_dirs=(hroot,))
    else:
        tag = BT.tag(ROOT, base_src + [h], tag_flags)
    out = _cache.root() / "transmission14" / tag
    lib_path = out / f"libtransmission14_{BODY.TAG}.so"
    if not lib_path.exists():
        out.mkdir(parents=True, exist_ok=True)
        _extract_kmus_host_tables(out)
        cmd = [cxx] + flags + [
            "-I", str(ROOT / "core" / "cpu_engine" / "fiber"),
            "-I", str(out),
        ]
        if hroot is not None:
            cmd += ["-I", str(hroot)]
        cmd += [
            "-I", str(ROOT / "core"),
            "-I", str(ROOT / "core" / "include"),
            "-I", str(ROOT / "core" / "soft" / "gpu"),
            "-I", str(ROOT / "bindings"),
            str(ROOT / "bindings" / "transmission14_cpu.cpp"),
        ]
        tmp = lib_path.with_name(f"{lib_path.name}.{os.getpid()}.tmp")
        r = subprocess.run(cmd + ["-o", str(tmp)], capture_output=True, text=True)
        assert r.returncode == 0, f"transmission CPU library build failed (rc {r.returncode}):\n{r.stdout}{r.stderr}"
        _cache.publish(tmp, lib_path)
    options.record_build(lib_path.name, flags)
    L = ctypes.CDLL(str(lib_path))
    L.tr14cpu_new.restype = ctypes.c_void_p
    sz_arr = (ctypes.c_int * 7)()
    L.tr14cpu_sizes(sz_arr)
    sizes = tuple(int(x) for x in sz_arr)
    assert sizes[:3] == (m.nq_body, m.nv_body, m.nmus), (
        f"transmission: CPU library sizes {sizes[:3]} != model {(m.nq_body, m.nv_body, m.nmus)}")
    _CPU_LIBS[key] = (L, sizes)
    return L, sizes


def _cpu_handle(m, dtype):
    L, _ = _cpu_lib(m)
    from diffneusim.engine import case_tables as KG
    KG.check_msite_range(m.case, hasattr(L, "tr14cpu_msite_range"), "transmission (CPU library)")   # the binary's own export
    KG.check_path_poly(m.case, (L.tr14cpu_path_poly_nv(), L.tr14cpu_path_poly_deg()) if hasattr(L, "tr14cpu_path_poly_nv") else None,
                       "transmission (CPU library)")
    KG.check_path_pieces(m.case, hasattr(L, "tr14cpu_path_pieces"), "transmission (CPU library)")
    prec = 0 if dtype == torch.float32 else 1
    key = (id(L), _case_digest(m), prec)
    if key in _CPU_HANDLES:
        return L, _CPU_HANDLES[key][0]
    ft = np.float32 if prec == 0 else np.float64
    tabs_np, dims_np = _pack_case_numpy(m.case, ft)
    slot_np = np.ascontiguousarray(m._moment_slot_to_csr, dtype=np.int32).copy()
    VP = ctypes.c_void_p
    tab_ptrs = (VP * len(tabs_np))(*[a.ctypes.data for a in tabs_np])
    h = L.tr14cpu_new(
        prec,
        dims_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        tab_ptrs,
        slot_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(slot_np.shape[0]),
    )
    if not h and hasattr(L, "tr14cpu_error"):   # a polynomial path build says why
        L.tr14cpu_error.restype = ctypes.c_char_p
        raise AssertionError(f"transmission: tr14cpu_new failed: {L.tr14cpu_error().decode()}")
    assert h, "transmission: tr14cpu_new failed"
    _CPU_HANDLES[key] = (VP(h), (tabs_np, dims_np, slot_np))
    return L, VP(h)


def _check_inputs(m, q, what):
    assert hasattr(m, "case") and hasattr(m, "moment_colind") and hasattr(m, "_moment_slot_to_csr"), (
        f"{what}: m must be a muscle Model loaded via Model.load")
    assert isinstance(q, torch.Tensor), f"{what}: q must be a torch.Tensor, got {type(q).__name__}"
    assert q.ndim == 2, f"{what}: q must be 2D [n, nq_body] (or [n, nq]), got shape {tuple(q.shape)}"
    allowed = (m.nq_body,) if m.nq == m.nq_body else (m.nq_body, m.nq)
    assert q.shape[1] in allowed, f"{what}: q width {q.shape[1]}, expected {' or '.join(str(x) for x in allowed)}"
    assert q.dtype in (torch.float32, torch.float64), f"{what}: q dtype {q.dtype}, expected float32 or float64"
    assert q.device.type in ("cpu", "cuda"), f"{what}: q device {q.device}, expected cpu or cuda"
    assert not (q.requires_grad and torch.is_grad_enabled()), (
        f"{what}: forward query only (no gradient through {what}; detach q or run under torch.no_grad())")
    qb = q if q.shape[1] == m.nq_body else q[:, :m.nq_body]
    return qb.contiguous()


def _run(m, q, write_l, write_r, sparse, what):
    assert isinstance(sparse, bool), f"{what}: sparse must be a bool, got {sparse!r}"
    qb = _check_inputs(m, q, what)
    n = int(qb.shape[0])
    L_out = torch.empty((n, m.nmus), dtype=qb.dtype, device=qb.device) if write_l else None
    R_out = torch.empty((n, m.nJmom) if sparse else (n, m.nmus, m.nv_body), dtype=qb.dtype, device=qb.device) if write_r else None
    if n > 0:
        mode = (1 if write_l else 0) | (2 if write_r else 0) | (4 if (write_r and sparse) else 0)
        if qb.is_cuda:
            ext, hid = _gpu_handle(m, qb.dtype, qb.device.index)
            empty = torch.empty(0, dtype=qb.dtype, device=qb.device)
            fn = ext.run_f32 if qb.dtype == torch.float32 else ext.run_f64
            fn(hid, qb, L_out if write_l else empty, R_out if write_r else empty, mode)
        else:
            lib, h = _cpu_handle(m, qb.dtype)
            prec = 0 if qb.dtype == torch.float32 else 1
            VP = ctypes.c_void_p
            q_np = qb.numpy()
            l_ptr = L_out.numpy().ctypes.data_as(VP) if write_l else VP(0)
            r_ptr = R_out.numpy().ctypes.data_as(VP) if write_r else VP(0)
            lib.tr14cpu_run(prec, h, n, q_np.ctypes.data_as(VP), l_ptr, r_ptr, mode)
    if write_l and write_r:
        return L_out, R_out
    return L_out if write_l else R_out


def actuator_length(m, q):
    """Muscle-tendon length l_MTU [n, nu] at body poses q [n, nq_body] (or [n, nq] for a model with objects).
    MuJoCo analogue: mjData.actuator_length (batched, gear 1 only). Runs on q's device (CPU or CUDA) in q's dtype."""
    return _run(m, q, True, False, False, "actuator_length")


def actuator_moment(m, q, sparse=False):
    """Muscle-tendon moment-arm matrix dl/dq at body poses q [n, nq_body] (or [n, nq] for a model with objects).
    MuJoCo analogue: mjData.actuator_moment (batched, gear 1 only; ball columns in the body-frame rotation chart;
    sign convention qfrc_actuator = moment' * (-F)).
    sparse=False (default): dense [n, nu, nv_body].
    sparse=True: CSR [n, nJmom] matching (m.moment_rownnz, m.moment_rowadr, m.moment_colind) sorted ascending per row."""
    return _run(m, q, False, True, sparse, "actuator_moment")


def transmission(m, q, sparse=False):
    """Compute (actuator_length, actuator_moment) from one launch at body poses q [n, nq_body] (or [n, nq] with objects).
    MuJoCo analogue: mj_transmission (batched, gear 1 only). Returns (L [n, nu], R [n, nu, nv_body] or [n, nJmom])."""
    return _run(m, q, True, True, sparse, "transmission")
