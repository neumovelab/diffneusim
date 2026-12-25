"""GPU checks for arbitrary ball-joint counts (0, 1, 2, 3), decoupled ball_rom (0, partial, full),
and per-ROM refsafe knees (D16_BODY_BALLS + D16_ROM_KNEE_REFSAFE).

Each body runs in its own fresh subprocess (one body build per process). Covers GPU forward (dn.step,
f32 and f64 vs CpuEngine14), dn.reset, dn.transmission, and GPU backward (dn.diff.step vs central
finite differences in float64) across 0-ball, 1-ball (0/1 ROM), 2-ball (0/1 ROM), and 3-ball (0/2/3 ROM,
unequal ball inertias, both legacy and refsafe).

    python -m pytest tests/test_ball_tables_gpu.py -s      (needs a CUDA GPU)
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


def _run_gpu_probe(body_dir, rom_knee):
    code = f"""
import json, math, pathlib, numpy as np, pytest, torch, diffneusim as dn
from diffneusim.model import write_model
import test_ball_tables as T

bdir = pathlib.Path({str(body_dir)!r})
mpath = next(bdir.glob("*.dnmodel"))
if {rom_knee!r} == "refsafe":
    mpath = write_model(bdir / (mpath.stem + "_refsafe.dnmodel"), mpath, {{"rom_knee": "refsafe"}})
m = dn.Model.load(mpath)
from diffneusim.engine import cpu14, cpu_lib, d16_body as B
L = json.loads(m.law_path.read_text())
nrom = len(m.roms)
N = 4

# 1. Build CPU reference engine on the same cached headers for f64/f32 parity.
flags = ["-DD16_X14_MILLARD"] + (["-DD16_ROM_KNEE_REFSAFE"] if {rom_knee!r} == "refsafe" else [])
lib = cpu_lib.build(B.TAG, flags=flags, no_varinit=T.NO_VARINIT, header_root=B.HEADER_ROOT, headers=B.HEADERS)

res = dict(rom_knee={rom_knee!r}, nball=B.V["NBALL"], nrom=nrom)
for prec_name, dtype in (("f64", torch.float64), ("f32", torch.float32)):
    d = dn.Data(m, n=N, dtype=dtype)
    if prec_name == "f64" and nrom > 0:
        q_past, _, _, _ = T._sample_state(L, seed=99, past_rom_rad=m.rom_tolerance + 0.05, low_z=False)
        q_past_t = torch.tensor(np.repeat(q_past[None], N, axis=0), dtype=dtype, device="cuda")
        with pytest.raises(AssertionError, match="past its angle range"):
            dn.reset(m, d, q_past_t)
        dn.reset(m, d, dn.project_rom(m, q_past_t))
        res["reset_refused"] = True
        res["reset_projected_ok"] = len(d.rom_excess) == 0
    qs = []
    for wi in range(N):
        qi, _, _, _ = T._sample_state(L, seed=100 + wi, past_rom_rad=0.18 if (nrom and wi == 1) else 0.0, low_z=(wi % 2 == 1))
        qs.append(qi)
    q0 = torch.tensor(np.stack(qs), dtype=dtype, device="cuda")
    dn.reset(m, d, q0, allow_rom_excess=bool(nrom))
    u = torch.full((N, m.nmus), 0.2, dtype=dtype, device="cuda")
    c = cpu14.CpuEngine14(N, dtype, str(bdir / "case"), lib)
    cq, cv, cw, cl, ca = (x.cpu().clone() for x in (d.q, d.v, d.warm, d.lce, d.act))
    with torch.no_grad():
        for _ in range(3):
            dn.step(m, d, u)
            co = c.control_step(cq, cv, cw, cl, ca, u.cpu())
            cq, cv, cw, cl, ca = co["qpos"], co["qvel"], co["warm"], co["lce"], co["a"]
    Lg, Rg = dn.transmission(m, d.q)
    Lc, Rc = dn.transmission(m, d.q.cpu())
    res[prec_name] = dict(
        max_dq=float((d.q.cpu() - cq).abs().max()),
        max_dv=float((d.v.cpu() - cv).abs().max()),
        max_dlce=float((d.lce.cpu() - cl).abs().max()),
        tx_dl=float((Lg.cpu() - Lc).abs().max()),
        tx_dr=float((Rg.cpu() - Rc).abs().max()),
    )

# 3. GPU backward (dn.diff.step) in float64 vs central finite differences
d64 = dn.Data(m, n=1, dtype=torch.float64)
q_st, v_st, _, _ = T._sample_state(L, seed=777, past_rom_rad=0.22 if nrom else 0.0, low_z=False)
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
gq, gu, gv = q_g.grad[0].cpu().numpy(), u_g.grad[0].cpu().numpy(), v_g.grad[0].cpu().numpy()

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
    env = dict(os.environ, PYTHONPATH=f"{ROOT}{os.pathsep}{ROOT / 'tests'}")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, f"exit {r.returncode}\nSTDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-4000:]}"
    return json.loads(r.stdout.split("RESULT ", 1)[1])


@pytest.mark.parametrize("name,nball,roms,unequal,rom_knee", [
    ("b0_r0", 0, (), False, "legacy"),
    ("b1_r0", 1, (), False, "legacy"),
    ("b1_r1", 1, (0,), False, "refsafe"),
    ("b2_r0", 2, (), False, "legacy"),
    ("b2_r1", 2, (1,), False, "refsafe"),
    ("b3_r0", 3, (), True, "legacy"),
    ("b3_r2_leg", 3, (0, 2), True, "legacy"),
    ("b3_r2", 3, (0, 2), True, "refsafe"),
    ("b3_r3", 3, (0, 1, 2), True, "legacy"),
    ("b3_r3_rs", 3, (0, 1, 2), True, "refsafe"),
    ("b8_r4", 8, (0, 2, 5, 7), False, "legacy"),
    ("b8_r4_rs", 8, (0, 2, 5, 7), False, "refsafe"),
])
def test_gpu_ball_tables(tmp_path, name, nball, roms, unequal, rom_knee):
    pytest.importorskip("mujoco")
    import test_ball_tables as T
    b = T._build_body(tmp_path / name, name, nball, roms, unequal=unequal)
    res = _run_gpu_probe(b["body_dir"], rom_knee)
    print(f"[gpu] {name}: {res}")
    assert res["f64"]["max_dq"] < 1e-12 and res["f64"]["max_dv"] < 1e-11 and res["f64"]["max_dlce"] < 1e-12, res
    assert res["f32"]["max_dq"] < 1e-5 and res["f32"]["max_dv"] < 1e-4 and res["f32"]["max_dlce"] < 1e-5, res
    assert res["f64"]["tx_dl"] < 1e-13 and res["f64"]["tx_dr"] < 1e-13, res
    assert res["f32"]["tx_dl"] < 1e-5 and res["f32"]["tx_dr"] < 1e-5, res
    if roms:
        assert res["reset_refused"] is True and res["reset_projected_ok"] is True, res
    assert res["adj_eq"] < 1e-5 and res["adj_ev"] < 1e-5 and res["adj_eu"] < 1e-5, res
