"""GPU checks for dn.actuator_length, dn.actuator_moment and dn.transmission (bindings/transmission14_ext.cu).
Run by tests/test_transmission_gpu.py in fresh processes (one body per process). Prints one JSON line.

Usage:
  transmission_gpu.py compiled <row_cf:0|1> <body_dir>
  transmission_gpu.py shipped <body_name>
  transmission_gpu.py shipped_tx <body_name>
  transmission_gpu.py objects
"""
import json
import pathlib
import sys
import tempfile

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import diffneusim as dn  # noqa: E402
from diffneusim._paths import ROOT as PKG  # noqa: E402


def same_bits(a, b):
    it = {np.dtype(np.float32): np.int32, np.dtype(np.float64): np.int64}[a.dtype]
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(np.ascontiguousarray(a).view(it), np.ascontiguousarray(b).view(it))


def kernel_counts(fn):
    from torch.profiler import ProfilerActivity, profile, schedule
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA], schedule=schedule(wait=0, warmup=1, active=1)) as prof:
        fn()                                           # warms the profiler up: a trace can miss its first kernels after a long pause
        torch.cuda.synchronize()
        prof.step()
        fn()
        torch.cuda.synchronize()
    names = {}
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA and "Memcpy" not in e.name and "Memset" not in e.name:
            names[e.name] = names.get(e.name, 0) + 1
    return names


def load_kmus_stage_gpu(m, fmad):
    from diffneusim.engine import build_tag as BT, case_tables as KG, d16_body as BODY, ext_load, torch_req
    torch_req.check()
    h = BODY.HEADER if BODY.EXTERNAL else (PKG / "core" / "soft" / "gpu" / "generated" / f"body_{BODY.TAG}.cuh")
    flags = ["-O3", "-std=c++17", "-lineinfo", "-DNDEBUG"] + ([] if fmad else ["-fmad=false"])
    flags += KG.law_flags(m.case)
    flags += [f"""'-DD16_BODY_HEADER="soft/gpu/generated/{h.name}"'"""]
    if BODY.PHASE_B:
        flags.append("-DD16_NV_GT64")
    src = ROOT / "tests" / "data" / "kmus_stage_gpu.cu"
    if BODY.EXTERNAL:
        tag = BT.tag(PKG, [src], flags, extra_headers=BODY.HEADERS, include_dirs=(BODY.HEADER_ROOT,))
        inc = [str(BODY.HEADER_ROOT), str(PKG / "core"), str(PKG / "core" / "include")]
    else:
        tag = BT.tag(PKG, [src, h], flags)
        inc = [str(PKG / "core"), str(PKG / "core" / "include")]
    ext = ext_load.load(name=f"dn_test_kmus_stage_{tag}", sources=[str(src)], extra_include_paths=inc,
                        extra_cuda_cflags=flags, extra_cflags=["-O2", "-std=c++17"], verbose=False)
    C = m.case
    nm = int(C["dims"][2])
    perm = C["perm"] if "perm" in C else np.arange(nm, dtype=np.int32)
    dims = [int(x) for x in KG.bind_dims(C)]
    for ft, init_fn in ((np.float32, ext.init_f32), (np.float64, ext.init_f64)):
        tabs = [torch.from_numpy(np.ascontiguousarray(C[k], dtype=ft if (k in KG.FLOATS or C[k].dtype.kind == "f") else np.int32))
                for k in KG.TABLE]
        tabs.append(torch.from_numpy(np.ascontiguousarray(perm, dtype=np.int32)))
        tabs += [torch.from_numpy(np.ascontiguousarray(C[k], dtype=ft if C[k].dtype.kind == "f" else np.int32))
                 for k in KG.law_names(C)]
        init_fn(tabs, dims)
    return ext


def tau_in_gpu_kmus_order(R_dense, F, case, info):
    """Recompute -R' F in the exact accumulation order of the GPU muscle stage (single-class k_mus or two-class
    mus_fwd_cls with optional 2-warp snake reduction from k_mus.cuh:775-840 and mus_classes.h:38-51)."""
    ft = R_dense.dtype
    n, nm, nv = R_dense.shape
    ro, rd, so = case["row_off"], case["row_dof"], case["site_off"]
    perm = case["perm"] if "perm" in case else np.arange(nm, dtype=np.int32)
    split, w2, fill, ns0, kd0 = int(info[4]), int(info[5]), int(info[6]), int(info[7]), int(info[8])

    def acc_muscles(acc, mus_list):
        for m_idx in mus_list:
            r0, r1 = int(ro[m_idx]), int(ro[m_idx + 1])
            fm = F[:, m_idx]
            for k in range(r0, r1):
                d = int(rd[k])
                stage = fm * R_dense[:, m_idx, d]
                acc[:, d] = acc[:, d] - stage

    if not split:
        tau = np.zeros((n, nv), dtype=ft)
        acc_muscles(tau, [int(x) for x in perm])
        return tau

    # mus_classes.h mus_class_vec
    cls = [1 if (int(so[m + 1] - so[m]) > ns0 or int(ro[m + 1] - ro[m]) > kd0) else 0 for m in range(nm)]
    n0 = sum(1 for c in cls if c == 0)
    rem = n0 % 32
    n1 = nm - n0
    if fill and rem != 0 and n1 + rem <= 32 and n0 != rem:
        moved = 0
        for i in range(nm - 1, -1, -1):
            if cls[int(perm[i])] == 0:
                cls[int(perm[i])] = 1
                moved += 1
                if moved == rem:
                    break
    perm0 = [int(m) for m in perm if cls[int(m)] == 0]
    perm1 = [int(m) for m in perm if cls[int(m)] == 1]

    if w2:
        acc_w = [np.zeros((n, nv), dtype=ft), np.zeros((n, nv), dtype=ft)]
        nm0 = len(perm0)
        for warp in (0, 1):
            rp = 0
            while 2 * rp * 32 < nm0:
                r = 2 * rp + (warp ^ (rp & 1))
                if r * 32 >= nm0:
                    break
                acc_muscles(acc_w[warp], perm0[r * 32:min(nm0, (r + 1) * 32)])
                rp += 1
        tau = acc_w[0] + acc_w[1]
    else:
        tau = np.zeros((n, nv), dtype=ft)
        acc_muscles(tau, perm0)
    acc_muscles(tau, perm1)
    return tau


def dense_from_sparse(m, R_sp_np):
    import mujoco
    n = R_sp_np.shape[0]
    out = np.zeros((n, m.nmus, m.nv_body), dtype=np.float64)
    for i in range(n):
        mujoco.mju_sparse2dense(out[i], R_sp_np[i].astype(np.float64), m.moment_rownnz, m.moment_rowadr, m.moment_colind)
    return out.astype(R_sp_np.dtype)


def check_stage_bit_for_bit(m, q64_cpu, label_prefix):
    """Compare -R' F from GPU dn.actuator_moment (dense and sparse) against BOTH kmus_stage_gpu and the real
    engine14 control_step(..., record=True, parts=1) rec_tau[0], bit for bit in float32 and float64."""
    n = q64_cpu.shape[0]
    rng = np.random.default_rng(909)
    lce64 = np.repeat(m.case["lopt"][None], n, 0) * rng.uniform(0.9, 1.1, (n, m.nmus))
    a64 = rng.uniform(0.05, 0.7, (n, m.nmus))
    u64 = rng.uniform(0.05, 0.8, (n, m.nmus))
    res = {}
    for dtype, ft, tag in ((torch.float32, np.float32, "f32"), (torch.float64, np.float64, "f64")):
        q = q64_cpu.to(device="cuda", dtype=dtype).contiguous()
        v = torch.zeros((n, m.nv_body), device="cuda", dtype=dtype)
        w = torch.zeros((n, m.nv_body), device="cuda", dtype=dtype)
        lce = torch.tensor(lce64.astype(ft), device="cuda", dtype=dtype)
        a = torch.tensor(a64.astype(ft), device="cuda", dtype=dtype)
        u = torch.tensor(u64.astype(ft), device="cuda", dtype=dtype)

        # Real engine muscle stage (parts=1 runs k_mus / mus_fwd_cls only; rec["tau"][0] is substep 0 on (q, lce, a, u))
        d = dn.Data(m, n=n, dtype=dtype)
        d.engine.control_step(q, v, w, lce, a, u, record=True, parts=1)
        tau_eng = d.engine.rec["tau"][0].cpu().numpy()
        lce_eng = d.engine.rec["lce"][0].cpu().numpy()
        a_eng = d.engine.rec["a"][0].cpu().numpy()

        # Test GPU helper running the exact same k_mus / mus_fwd_cls with non-null F_o
        kmus = load_kmus_stage_gpu(m, fmad=(dtype == torch.float32))
        info = kmus.info()
        tau_k = torch.empty((n, m.nv_body), device="cuda", dtype=dtype)
        lce_k = torch.empty((n, m.nmus), device="cuda", dtype=dtype)
        a_k = torch.empty((n, m.nmus), device="cuda", dtype=dtype)
        F_k = torch.empty((n, m.nmus), device="cuda", dtype=dtype)
        run_fn = kmus.run_f32 if dtype == torch.float32 else kmus.run_f64
        run_fn(q, lce, a, u, float(m.timestep), int(m.opt.fibre_newton_iters), tau_k, lce_k, a_k, F_k)
        tau_k_np = tau_k.cpu().numpy()
        F_k_np = F_k.cpu().numpy()

        # Verify helper's muscle stage matches real engine14 control_step bit for bit
        assert same_bits(tau_k_np, tau_eng), f"{label_prefix} {tag}: kmus_stage_gpu tau != engine14 rec_tau[0]"
        assert same_bits(lce_k.cpu().numpy(), lce_eng), f"{label_prefix} {tag}: kmus_stage_gpu lce != engine14 rec_lce[0]"
        assert same_bits(a_k.cpu().numpy(), a_eng), f"{label_prefix} {tag}: kmus_stage_gpu a != engine14 rec_a[0]"
        assert np.isfinite(tau_eng).all() and np.isfinite(F_k_np).all() and float(np.abs(tau_eng).max()) > 1.0

        # Public GPU transmission API (dense and sparse)
        L_g, R_g = dn.transmission(m, q)
        R_g_sp = dn.actuator_moment(m, q, sparse=True)
        L_g2 = dn.actuator_length(m, q)
        R_g2 = dn.actuator_moment(m, q, sparse=False)
        L_gs, R_g_sp2 = dn.transmission(m, q, sparse=True)
        assert torch.equal(L_g, L_g2) and torch.equal(L_g, L_gs)
        assert torch.equal(R_g, R_g2) and torch.equal(R_g_sp, R_g_sp2)

        R_d_np = R_g.cpu().numpy()
        R_s_dense = dense_from_sparse(m, R_g_sp.cpu().numpy())
        assert same_bits(R_s_dense, R_d_np), f"{label_prefix} {tag}: sparse unpack != dense"

        tau_from_d = tau_in_gpu_kmus_order(R_d_np, F_k_np, m.case, info)
        tau_from_s = tau_in_gpu_kmus_order(R_s_dense, F_k_np, m.case, info)
        assert same_bits(tau_from_d, tau_eng), f"{label_prefix} {tag}: dense -R'F != engine14 tau bit for bit (max {np.abs(tau_from_d - tau_eng).max()})"
        assert same_bits(tau_from_s, tau_eng), f"{label_prefix} {tag}: sparse -R'F != engine14 tau bit for bit"

        tau_mm = -np.einsum("nmv,nm->nv", R_d_np, F_k_np)
        rel_mm = float(np.max(np.abs(tau_mm - tau_eng)) / np.max(np.abs(tau_eng)))
        assert rel_mm < (1e-5 if dtype == torch.float32 else 1e-14), (label_prefix, tag, rel_mm)

        # GPU vs CPU reference
        L_c, R_c = dn.transmission(m, q64_cpu.to(dtype=dtype))
        dl_cpu = float((L_g.cpu() - L_c).abs().max() / L_c.abs().max())
        dr_cpu = float((R_g.cpu() - R_c).abs().max() / R_c.abs().max())
        assert dl_cpu < (1e-5 if dtype == torch.float32 else 1e-14), (label_prefix, tag, "L gpu vs cpu", dl_cpu)
        assert dr_cpu < (1e-5 if dtype == torch.float32 else 1e-14), (label_prefix, tag, "R gpu vs cpu", dr_cpu)

        res[tag] = dict(row_cf=int(info[3]), split=int(info[4]), w2=int(info[5]), bit_for_bit=True, rel_mm=rel_mm,
                        dl_cpu=dl_cpu, dr_cpu=dr_cpu)
    return res


def check_one_launch(m, q32_gpu):
    c = {}
    for name, fn in (
        ("length", lambda: dn.actuator_length(m, q32_gpu)),
        ("moment_dense", lambda: dn.actuator_moment(m, q32_gpu, sparse=False)),
        ("moment_sparse", lambda: dn.actuator_moment(m, q32_gpu, sparse=True)),
        ("tx_dense", lambda: dn.transmission(m, q32_gpu, sparse=False)),
        ("tx_sparse", lambda: dn.transmission(m, q32_gpu, sparse=True)),
    ):
        kn = kernel_counts(fn)
        assert sum(kn.values()) == 1, (name, kn)
        c[name] = kn
    return c


def run_compiled():
    from diffneusim.model import mjcf
    import test_mjcf_muscles as TM
    row_cf = bool(int(sys.argv[2]))
    bdir = pathlib.Path(sys.argv[3])
    out, xml = TM.compile_body(bdir)
    if row_cf:
        bt = out["body_dir"] / "body.toml"
        bt.write_bytes(bt.read_bytes() + b"\n[build]\nrow_cf = true\n")
    law = out["law_dict"]
    raw, m_mj = mjcf.compiled(xml, False), mjcf.compiled(xml, True)
    cpl = mjcf.couplings(m_mj, "muscled")
    _, _, jq, jd, _, _ = mjcf.tree(m_mj, cpl)
    G = mjcf.coupling_matrix(m_mj, cpl, jd, law["nv"])
    B_ctx = dict(m=m_mj, cpl=cpl)
    m = dn.Model.load(out["body_dir"])

    st = TM._states(B_ctx, 24, 15)
    q64_cpu = torch.tensor(np.array([qr for _, qr in st]), dtype=torch.float64)
    q64 = q64_cpu.cuda()
    q32 = q64.float()

    # Against MuJoCo 3.16.0 (fixed sites)
    L64, R64 = dn.transmission(m, q64)
    L32, R32 = dn.transmission(m, q32)
    L64_np, R64_np = L64.cpu().numpy(), R64.cpu().numpy()
    L32_np, R32_np = L32.cpu().numpy(), R32.cpu().numpy()
    wl64 = wr64 = wl32 = wr32 = 0.0
    for i, (q_mj, _) in enumerate(st):
        Lm, Rm = TM._mujoco_paths(raw, q_mj)
        RmG = Rm @ G
        wl64 = max(wl64, float(np.max(np.abs(L64_np[i, TM.FIXED] - Lm[TM.FIXED]) / Lm[TM.FIXED])))
        wr64 = max(wr64, float(np.max(np.abs(R64_np[i, TM.FIXED] - RmG[TM.FIXED])) / np.max(np.abs(Rm[TM.FIXED]))))
        wl32 = max(wl32, float(np.max(np.abs(L32_np[i, TM.FIXED] - Lm[TM.FIXED]) / Lm[TM.FIXED])))
        wr32 = max(wr32, float(np.max(np.abs(R32_np[i, TM.FIXED] - RmG[TM.FIXED])) / np.max(np.abs(Rm[TM.FIXED]))))
    assert wl64 < 1e-14 and wr64 < 1e-14 and wl32 < 1e-5 and wr32 < 1e-5, (wl64, wr64, wl32, wr32)

    # Zero-angle moving sites against MuJoCo
    st0 = TM._states(B_ctx, 12, 16, zero=("knee_r", "knee_l"))
    L0 = dn.actuator_length(m, torch.tensor(np.array([qr for _, qr in st0]), dtype=torch.float64, device="cuda")).cpu().numpy()
    w0 = max(float(np.max(np.abs(L0[i] - TM._mujoco_paths(raw, q_mj)[0]) / L0[i])) for i, (q_mj, _) in enumerate(st0))
    assert w0 < 1e-14, w0

    # Fourth-order central differences on GPU in float64, per muscle
    h, stencil = 1e-3, ((-1 / 12, 2), (8 / 12, 1), (-8 / 12, -1), (1 / 12, -2))
    wfd = 0.0
    for _, qr in st[:8]:
        R_an = dn.actuator_moment(m, torch.tensor(qr[None], dtype=torch.float64, device="cuda"))[0].cpu().numpy()
        qs = np.array([TM._perturb(qr, law, d, s * h) for d in range(m.nv_body) for _, s in stencil])
        Ls = dn.actuator_length(m, torch.tensor(qs, dtype=torch.float64, device="cuda")).cpu().numpy().reshape(m.nv_body, len(stencil), -1)
        fd = (sum(w * Ls[:, k, :] for k, (w, _) in enumerate(stencil)) / h).T
        wfd = max(wfd, float(np.max(np.max(np.abs(R_an - fd), axis=1) / np.max(np.abs(R_an), axis=1))))
    assert wfd < 1e-9, wfd

    stage = check_stage_bit_for_bit(m, q64_cpu, f"compiled_rcf{int(row_cf)}")
    launches = check_one_launch(m, q32)
    print(json.dumps(dict(mode="compiled", row_cf=row_cf, wl64=wl64, wr64=wr64, wl32=wl32, wr32=wr32, w0=w0, wfd=wfd,
                          stage=stage, launches={k: sum(v.values()) for k, v in launches.items()})), flush=True)


def run_shipped():
    import test_mjcf_muscles as TM
    from test_sensors import states
    body_name = sys.argv[2]
    m = dn.Model.load(body_name)
    law = json.loads(pathlib.Path(m.law_path).read_text())
    q64_cpu, _ = states(m, 16, 404)
    q64 = q64_cpu.cuda()
    q32 = q64.float()

    # Fourth-order central differences on GPU in float64 (2 poses across all nv_body dofs, per muscle)
    h, stencil = 1e-4, ((-1 / 12, 2), (8 / 12, 1), (-8 / 12, -1), (1 / 12, -2))
    wfd = 0.0
    nz_rows = m.moment_rownnz > 0
    R64 = dn.actuator_moment(m, q64[:2]).cpu().numpy()
    for i in range(2):
        qr = q64_cpu[i].numpy()
        qs = np.array([TM._perturb(qr, law, d, s * h) for d in range(m.nv_body) for _, s in stencil])
        Ls = dn.actuator_length(m, torch.tensor(qs, dtype=torch.float64, device="cuda")).cpu().numpy().reshape(m.nv_body, len(stencil), -1)
        fd = (sum(w * Ls[:, k, :] for k, (w, _) in enumerate(stencil)) / h).T
        if (~nz_rows).any():
            assert bool((R64[i][~nz_rows] == 0).all()) and float(np.max(np.abs(fd[~nz_rows]))) < 1e-12
        wfd = max(wfd, float(np.max(np.max(np.abs(R64[i][nz_rows] - fd[nz_rows]), axis=1) / np.max(np.abs(R64[i][nz_rows]), axis=1))))
    assert wfd < 1e-9, wfd

    stage = check_stage_bit_for_bit(m, q64_cpu, body_name)
    launches = check_one_launch(m, q32)
    print(json.dumps(dict(mode="shipped", body=body_name, nv=m.nv_body, nm=m.nmus, nJmom=m.nJmom, wfd=wfd,
                          stage=stage, launches={k: sum(v.values()) for k, v in launches.items()})), flush=True)


def run_shipped_tx():
    """GPU transmission checks on a shipped body without loading the GPU engine's Data (used for split-muscle builds
    one whose GPU engine is not wanted here)."""
    import test_mjcf_muscles as TM
    from test_sensors import states
    body_name = sys.argv[2]
    m = dn.Model.load(body_name)
    law = json.loads(pathlib.Path(m.law_path).read_text())
    q64_cpu, _ = states(m, 16, 404)
    q64 = q64_cpu.cuda()
    q32 = q64.float()

    # Fourth-order central differences on GPU in float64 (2 poses across all nv_body dofs, per muscle)
    h, stencil = 1e-4, ((-1 / 12, 2), (8 / 12, 1), (-8 / 12, -1), (1 / 12, -2))
    wfd = 0.0
    nz_rows = m.moment_rownnz > 0
    R64 = dn.actuator_moment(m, q64[:2]).cpu().numpy()
    for i in range(2):
        qr = q64_cpu[i].numpy()
        qs = np.array([TM._perturb(qr, law, d, s * h) for d in range(m.nv_body) for _, s in stencil])
        Ls = dn.actuator_length(m, torch.tensor(qs, dtype=torch.float64, device="cuda")).cpu().numpy().reshape(m.nv_body, len(stencil), -1)
        fd = (sum(w * Ls[:, k, :] for k, (w, _) in enumerate(stencil)) / h).T
        if (~nz_rows).any():
            assert bool((R64[i][~nz_rows] == 0).all()) and float(np.max(np.abs(fd[~nz_rows]))) < 1e-12
        wfd = max(wfd, float(np.max(np.max(np.abs(R64[i][nz_rows] - fd[nz_rows]), axis=1) / np.max(np.abs(R64[i][nz_rows]), axis=1))))
    assert wfd < 1e-9, wfd

    vs_cpu = {}
    for dtype, q_gpu, tag in ((torch.float32, q32, "f32"), (torch.float64, q64, "f64")):
        L_g, R_g = dn.transmission(m, q_gpu)
        R_g_sp = dn.actuator_moment(m, q_gpu, sparse=True)
        assert same_bits(dense_from_sparse(m, R_g_sp.cpu().numpy()), R_g.cpu().numpy())
        L_c, R_c = dn.transmission(m, q64_cpu.to(dtype=dtype))
        dl = float((L_g.cpu() - L_c).abs().max() / L_c.abs().max())
        dr = float((R_g.cpu() - R_c).abs().max() / R_c.abs().max())
        assert dl < (1e-5 if dtype == torch.float32 else 1e-14), (body_name, tag, dl)
        assert dr < (1e-5 if dtype == torch.float32 else 1e-14), (body_name, tag, dr)
        vs_cpu[tag] = dict(dl_cpu=dl, dr_cpu=dr)
    launches = check_one_launch(m, q32)
    print(json.dumps(dict(mode="shipped_tx", body=body_name, nv=m.nv_body, nm=m.nmus, nJmom=m.nJmom, wfd=wfd,
                          vs_cpu=vs_cpu, launches={k: sum(v.values()) for k, v in launches.items()})), flush=True)


def run_objects():
    import copy
    from diffneusim.objects import Object, write_model
    from test_sensors import states
    obj_path = write_model(pathlib.Path(tempfile.mkdtemp()) / "m356_obj_gpu.dnmodel", "M356C-SRC",
                           [Object.sphere("ball", radius=0.1, mass=0.4, inertia="shell")],
                           [dict(object="ball", with_="floor", law="soft")])
    m_obj = dn.Model.load(obj_path)
    m_plain = dn.Model.load("M356C-SRC")
    m_rigid = dn.Model.load("M356R-SRC")
    q_body, _ = states(m_plain, 8, 505)
    q_body = q_body.cuda()
    q_full = torch.cat([q_body, torch.randn(8, 7, device="cuda", dtype=torch.float64)], dim=1)
    Lb, Rb = dn.transmission(m_obj, q_body)
    Lf, Rf = dn.transmission(m_obj, q_full)
    assert torch.equal(Lb, Lf) and torch.equal(Rb, Rf) and Rb.shape == (8, m_obj.nmus, m_obj.nv_body)
    # Handle isolation on GPU across M356C-SRC, M356R-SRC, and a perturbed-path case copy
    Lm = dn.actuator_length(m_plain, q_body)
    assert torch.equal(Lm, dn.actuator_length(m_rigid, q_body))
    m_pert = copy.copy(m_plain)
    m_pert.case = {k: v.copy() for k, v in m_plain.case.items()}
    m_pert.case["site_off3"][0, 0] += 0.005
    diff_mg = float((Lm - dn.actuator_length(m_pert, q_body)).abs().max())
    assert diff_mg > 1e-4, diff_mg
    assert torch.equal(dn.actuator_length(m_plain, q_body), Lm)
    # Empty batch on GPU
    L0, R0 = dn.transmission(m_plain, torch.empty(0, m_plain.nq_body, device="cuda", dtype=torch.float32), sparse=True)
    assert L0.shape == (0, m_plain.nmus) and R0.shape == (0, m_plain.nJmom)
    print(json.dumps(dict(mode="objects", ok=True, diff_mg=diff_mg)), flush=True)


{"compiled": run_compiled, "shipped": run_shipped, "shipped_tx": run_shipped_tx, "objects": run_objects}[sys.argv[1]]()
