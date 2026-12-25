"""GPU checks for the tree scan's 4-wide and 8-wide gather (D16_BODY_FAN4, D16_BODY_FAN8) and the taped forward's clamp words of a body without joint
limits (D16_BODY_NLIM0).

Each body build runs in its own fresh subprocess (one body build per process). Covers:
  1. GPU forward (dn.step, f64 and f32 vs CpuEngine14) and GPU backward (dn.diff.step vs central finite differences in float64)
     on f3, f4, f6, n0 and n0w, exercising live device gDesc14 / t14_gather / t14_kids_add across all 5 branches.
  2. GPU fan4=True vs legacy fan 2 bit-for-bit parity on f2 (taped forward outputs and backward gradients in f64 and f32).
  3. GPU dirty-tape clamp sentinel on n0 (D16_NV_LE32) and n0w (33 <= NV <= 64): tape records filled with 0xDEADBEEF before
     stepping have both clamp words written as 0 across every substep and world in f64 and f32.

    python -m pytest tests/test_scan_fan4_gpu.py -s      (needs a CUDA GPU)
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _run_sub(code):
    env = dict(os.environ, PYTHONPATH=f"{ROOT}{os.pathsep}{ROOT / 'tests'}")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, f"exit {r.returncode}\nSTDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-4000:]}"
    return r.stdout


def _run_forward_and_adjoint_probe(body_dir, key):
    want_fan4 = key in ("f3", "f4", "f6", "n0w")
    want_nlim0 = key in ("n0", "n0w")
    code = f"""
import json, pathlib, numpy as np, torch, diffneusim as dn
import test_scan_fan4 as T

bdir = pathlib.Path({str(body_dir)!r})
mpath = next(bdir.glob("*.dnmodel"))
m = dn.Model.load(mpath)
from diffneusim.engine import cpu14, cpu_lib, d16_body as B
x14_text = B.X14.read_text()
assert ("#define D16_BODY_FAN4" in x14_text) == {want_fan4!r}, ({key!r}, B.X14)
assert ("#define D16_BODY_FAN8" in x14_text) == {key == "f6"!r}, ({key!r}, B.X14)
assert ("#define D16_BODY_NLIM0" in x14_text) == {want_nlim0!r}, ({key!r}, B.X14)
L = json.loads(m.law_path.read_text())
assert B.NLIM == len(L["limits"]) and (B.NLIM == 0) == {want_nlim0!r}, (B.NLIM, len(L["limits"]))
N = 4

lib = cpu_lib.build(B.TAG, flags=["-DD16_X14_MILLARD"], no_varinit=T.NO_VARINIT, header_root=B.HEADER_ROOT, headers=B.HEADERS)
res = dict(key={key!r}, nv=B.NV, nb=B.V["NPOSE"], nlim=B.NLIM)
for prec_name, dtype in (("f64", torch.float64), ("f32", torch.float32)):
    d = dn.Data(m, n=N, dtype=dtype)
    qs, vs = [], []
    for wi in range(N):
        qi, vi, _, _ = T._sample_state(L, seed=100 + wi, low_z=(wi % 2 == 1), past_limit=(bool(L["limits"]) and wi == 2))
        qs.append(qi)
        vs.append(vi)
    q0 = torch.tensor(np.stack(qs), dtype=dtype, device="cuda")
    v0 = torch.tensor(np.stack(vs), dtype=dtype, device="cuda")
    dn.reset(m, d, q0, allow_rom_excess=True)
    d.v.copy_(v0)
    u = torch.full((N, m.nmus), 0.2, dtype=dtype, device="cuda")
    c = cpu14.CpuEngine14(N, dtype, str(bdir / "case"), lib)
    cq, cv, cw, cl, ca = (x.cpu().clone() for x in (d.q, d.v, d.warm, d.lce, d.act))
    with torch.no_grad():
        for _ in range(3):
            dn.step(m, d, u)
            co = c.control_step(cq, cv, cw, cl, ca, u.cpu())
            cq, cv, cw, cl, ca = co["qpos"], co["qvel"], co["warm"], co["lce"], co["a"]
    max_dv = float((d.v.cpu() - cv).abs().max())
    max_v = float(cv.abs().max())
    res[prec_name] = dict(
        max_dq=float((d.q.cpu() - cq).abs().max()),
        max_dv=max_dv,
        max_v=max_v,
        rel_dv=max_dv / (1.0 + max_v),
        max_dlce=float((d.lce.cpu() - cl).abs().max()),
    )

# GPU backward (dn.diff.step) in float64 vs central finite differences
d64 = dn.Data(m, n=1, dtype=torch.float64)
q_st, v_st, _, _ = T._sample_state(L, seed=777, low_z=False)
q_init = torch.tensor(q_st[None], dtype=torch.float64, device="cuda")
dn.reset(m, d64, q_init, allow_rom_excess=True)
v_init = torch.tensor(v_st[None], dtype=torch.float64, device="cuda")
l_init = d64.lce.clone()
a_init = d64.act.clone()
w_init = torch.zeros(1, m.nv, dtype=torch.float64, device="cuda")
u_init = torch.full((1, m.nmus), 0.25, dtype=torch.float64, device="cuda")

rng = np.random.default_rng(778)
wq = torch.tensor(rng.normal(size=(1, m.nq)), dtype=torch.float64, device="cuda")
wv = torch.tensor(rng.normal(size=(1, m.nv)), dtype=torch.float64, device="cuda")
wl = torch.tensor(rng.normal(size=(1, m.nmus)), dtype=torch.float64, device="cuda")

tape = dn.Tape(m, d64, horizon=1)
tape.reset()
q_g = q_init.clone().requires_grad_(True)
v_g = v_init.clone().requires_grad_(True)
l_g = l_init.clone().requires_grad_(True)
a_g = a_init.clone().requires_grad_(True)
u_g = u_init.clone().requires_grad_(True)
qo, vo, lo, ao, _ = dn.diff.step(m, tape, q_g, v_g, l_g, a_g, u_g, w_init)
loss = (qo * wq).sum() + (vo * wv).sum() + (lo * wl).sum()
loss.backward()
gq, gv, gu = q_g.grad[0].cpu().numpy(), v_g.grad[0].cpu().numpy(), u_g.grad[0].cpu().numpy()
tape.reset()

eps = 1e-6
def eval_loss(qq, vv, uu, ll):
    with torch.no_grad():
        tape.reset()
        q1, v1, l1, _, _ = dn.diff.step(m, tape, qq, vv, ll, a_init, uu, w_init)
        return float((q1 * wq).sum() + (v1 * wv).sum() + (l1 * wl).sum())

fd_q = np.zeros(m.nv)
gq_tan = np.zeros(m.nv)
for j in range(m.nv):
    dd = np.zeros(m.nv); dd[j] = eps
    qp = T._perturb_q(L, q_st, dd)
    qm = T._perturb_q(L, q_st, -dd)
    fd_q[j] = (eval_loss(torch.tensor(qp[None], dtype=torch.float64, device="cuda"), v_init, u_init, l_init)
               - eval_loss(torch.tensor(qm[None], dtype=torch.float64, device="cuda"), v_init, u_init, l_init)) / (2.0 * eps)
    gq_tan[j] = float(np.dot(gq, (qp - qm) / (2.0 * eps)))
fd_v = np.zeros(m.nv)
for j in range(m.nv):
    dv = torch.zeros_like(v_init); dv[0, j] = eps
    fd_v[j] = (eval_loss(q_init, v_init + dv, u_init, l_init) - eval_loss(q_init, v_init - dv, u_init, l_init)) / (2.0 * eps)
fd_u = np.zeros(m.nmus)
for j in range(m.nmus):
    du = torch.zeros_like(u_init); du[0, j] = eps
    fd_u[j] = (eval_loss(q_init, v_init, u_init + du, l_init) - eval_loss(q_init, v_init, u_init - du, l_init)) / (2.0 * eps)

res["adj_eq"] = float(np.max(np.abs(gq_tan - fd_q) / np.maximum(1.0, np.abs(fd_q))))
res["adj_ev"] = float(np.max(np.abs(gv - fd_v) / np.maximum(1.0, np.abs(fd_v))))
res["adj_eu"] = float(np.max(np.abs(gu - fd_u) / np.maximum(1.0, np.abs(fd_u))))
print("RESULT " + json.dumps(res))
"""
    out = _run_sub(code)
    return json.loads(out.split("RESULT ", 1)[1])


@pytest.mark.parametrize("key", ["f3", "f4", "f6", "n0", "n0w"])
def test_gpu_forward_and_adjoint(tmp_path, key):
    pytest.importorskip("mujoco")
    import test_scan_fan4 as T
    b = T._build_body(tmp_path / key, key, *T.BODIES[key])
    res = _run_forward_and_adjoint_probe(b["body_dir"], key)
    print(f"[gpu] {key}: {res}")
    assert res["f64"]["max_dq"] < 1e-12 and res["f64"]["max_dv"] < 1e-11 and res["f64"]["max_dlce"] < 1e-12, res
    # f32 GPU (-fmad=true) vs CPU (non-FMA): scale velocity tolerance by (1 + max|v|) as in test_split_gpu.py
    assert res["f32"]["max_dq"] < 1e-5 and res["f32"]["rel_dv"] < 1e-5 and res["f32"]["max_dlce"] < 1e-5, res
    assert res["adj_eq"] < 1e-5 and res["adj_ev"] < 1e-5 and res["adj_eu"] < 1e-5, res


def _run_f2_parity_probe(body_dir, out_pt, *, force_fan4):
    code = f"""
import json, pathlib, numpy as np, torch
from diffneusim.engine import gen_body
if {force_fan4!r}:
    _orig_ensure = gen_body.ensure_headers
    gen_body.ensure_headers = lambda *a, **k: _orig_ensure(*a, **dict(k, fan4=True))
import diffneusim as dn
import test_scan_fan4 as T

bdir = pathlib.Path({str(body_dir)!r})
mpath = next(bdir.glob("*.dnmodel"))
m = dn.Model.load(mpath)
from diffneusim.engine import d16_body as B
x14_text = B.X14.read_text()
assert ("#define D16_BODY_FAN4" in x14_text) == {force_fan4!r}, ({force_fan4!r}, B.X14)
L = json.loads(m.law_path.read_text())

N = 3
qs, vs = [], []
for wi, kw in enumerate((dict(), dict(low_z=True), dict(past_limit=True))):
    qi, vi, _, _ = T._sample_state(L, seed=310 + wi, **kw)
    qs.append(qi)
    vs.append(vi)
rng = np.random.default_rng(320)
wq_np = rng.normal(size=(N, m.nq))
wv_np = rng.normal(size=(N, m.nv))
wl_np = rng.normal(size=(N, m.nmus))

out = dict(header_root=str(B.HEADER_ROOT))
for prec_name, dtype in (("f64", torch.float64), ("f32", torch.float32)):
    d = dn.Data(m, n=N, dtype=dtype)
    q0 = torch.tensor(np.stack(qs), dtype=dtype, device="cuda")
    v0 = torch.tensor(np.stack(vs), dtype=dtype, device="cuda")
    dn.reset(m, d, q0, allow_rom_excess=True)
    l0, a0 = d.lce.clone(), d.act.clone()
    w0 = torch.zeros(N, m.nv, dtype=dtype, device="cuda")
    u0 = torch.full((N, m.nmus), 0.25, dtype=dtype, device="cuda")
    wq = torch.tensor(wq_np, dtype=dtype, device="cuda")
    wv = torch.tensor(wv_np, dtype=dtype, device="cuda")
    wl = torch.tensor(wl_np, dtype=dtype, device="cuda")

    tape = dn.Tape(m, d, horizon=1)
    tape.reset()
    q_g = q0.clone().requires_grad_(True)
    v_g = v0.clone().requires_grad_(True)
    l_g = l0.clone().requires_grad_(True)
    a_g = a0.clone().requires_grad_(True)
    u_g = u0.clone().requires_grad_(True)
    qo, vo, lo, ao, _ = dn.diff.step(m, tape, q_g, v_g, l_g, a_g, u_g, w0)
    loss = (qo * wq).sum() + (vo * wv).sum() + (lo * wl).sum()
    loss.backward()
    tape.reset()
    out[prec_name] = dict(
        q1=qo.detach().cpu(), v1=vo.detach().cpu(), l1=lo.detach().cpu(), a1=ao.detach().cpu(),
        gq=q_g.grad.detach().cpu(), gv=v_g.grad.detach().cpu(), gl=l_g.grad.detach().cpu(),
        ga=a_g.grad.detach().cpu(), gu=u_g.grad.detach().cpu(),
    )
torch.save(out, {str(out_pt)!r})
print("RESULT ok")
"""
    assert "RESULT ok" in _run_sub(code)


def test_gpu_fan4_forced_equals_legacy_on_f2(tmp_path):
    """fan4=True against the legacy fan-2 gather on GPU: taped forward outputs and backward gradients match bit for bit in f64 and f32."""
    pytest.importorskip("mujoco")
    import test_scan_fan4 as T
    b = T._build_body(tmp_path / "f2", "f2", *T.BODIES["f2"])
    pt_leg = tmp_path / "f2_legacy.pt"
    pt_fan4 = tmp_path / "f2_fan4.pt"
    _run_f2_parity_probe(b["body_dir"], pt_leg, force_fan4=False)
    _run_f2_parity_probe(b["body_dir"], pt_fan4, force_fan4=True)
    leg = torch.load(pt_leg, weights_only=True)
    fan4 = torch.load(pt_fan4, weights_only=True)
    assert leg["header_root"] != fan4["header_root"]
    for prec in ("f64", "f32"):
        for k in ("q1", "v1", "l1", "a1", "gq", "gv", "gl", "ga", "gu"):
            assert torch.equal(leg[prec][k], fan4[prec][k]), f"GPU fan4=True diverged from legacy on f2 ({prec}/{k})"


@pytest.mark.parametrize("key", ["n0", "n0w"])
def test_gpu_nlim0_dirty_tape_clamp_words(tmp_path, key):
    """Taped forward on GPU writes both clamp words as zero on a tape pre-filled with 0xDEADBEEF for n0 (NV <= 32) and n0w (33 <= NV <= 64)."""
    pytest.importorskip("mujoco")
    import test_scan_fan4 as T
    b = T._build_body(tmp_path / key, key, *T.BODIES[key])
    code = f"""
import json, pathlib, numpy as np, torch, diffneusim as dn
import test_scan_fan4 as T

bdir = pathlib.Path({str(b['body_dir'])!r})
mpath = next(bdir.glob("*.dnmodel"))
m = dn.Model.load(mpath)
from diffneusim.engine import d16_body as B
assert "#define D16_BODY_NLIM0" in B.X14.read_text() and B.NLIM == 0, (B.X14, B.NLIM)
L = json.loads(m.law_path.read_text())
assert not L["limits"]

SENTINEL_I32 = -0x21524111   # 0xDEADBEEF as signed int32
N = 4
qs, vs = [], []
for wi in range(N):
    qi, vi, _, _ = T._sample_state(L, seed=410 + wi, low_z=(wi % 2 == 1))
    qs.append(qi)
    vs.append(vi)

res = dict(key={key!r}, nv=B.NV)
for prec_name, dtype in (("f64", torch.float64), ("f32", torch.float32)):
    d = dn.Data(m, n=N, dtype=dtype)
    q0 = torch.tensor(np.stack(qs), dtype=dtype, device="cuda")
    v0 = torch.tensor(np.stack(vs), dtype=dtype, device="cuda")
    dn.reset(m, d, q0, allow_rom_excess=True)
    l0, a0 = d.lce.clone(), d.act.clone()
    w0 = torch.zeros(N, m.nv, dtype=dtype, device="cuda")
    u0 = torch.full((N, m.nmus), 0.2, dtype=dtype, device="cuda")

    tape = dn.Tape(m, d, horizon=1)
    layout = tape.window.plan["layout"]
    assert layout["n_clamp"] == 2, layout
    c0, c1 = layout["clamp"], layout["clamp"] + layout["n_clamp"]
    iv = torch.int64 if dtype == torch.float64 else torch.int32

    for rep in range(2):
        tape.window.rec.view(torch.int32).fill_(SENTINEL_I32)
        pre = tape.window.rec[0, :, :, c0:c1].contiguous().view(torch.int32)
        assert bool((pre == SENTINEL_I32).all()), f"sentinel fill failed ({{prec_name}}, rep={{rep}})"
        q_g = q0.clone().requires_grad_(True)
        v_g = v0.clone().requires_grad_(True)
        l_g = l0.clone().requires_grad_(True)
        a_g = a0.clone().requires_grad_(True)
        u_g = u0.clone().requires_grad_(True)
        qo, vo, lo, ao, _ = dn.diff.step(m, tape, q_g, v_g, l_g, a_g, u_g, w0)
        (qo.sum() + vo.sum() + lo.sum()).backward()
        clamp_words = tape.window.rec[0, :, :, c0:c1].contiguous().view(iv)
        nonzero = int((clamp_words != 0).sum().item())
        assert nonzero == 0, f"{{prec_name}} rep={{rep}}: clamp words left nonzero: {{clamp_words.cpu().tolist()}}"
        hdr_words = tape.window.rec[0, :, :, layout["hdr"]].contiguous().view(iv)
        nlim_hdr = (hdr_words >> 16) & 0xFF
        assert int((nlim_hdr != 0).sum().item()) == 0, f"{{prec_name}} rep={{rep}}: hdr nlim nonzero: {{nlim_hdr.cpu().tolist()}}"
        tape.reset()
    res[prec_name] = "ok"
print("RESULT " + json.dumps(res))
"""
    out = _run_sub(code)
    res = json.loads(out.split("RESULT ", 1)[1])
    print(f"[gpu-clamp] {key}: {res}")
    assert res["f64"] == "ok" and res["f32"] == "ok", res
