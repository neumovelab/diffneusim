"""A terrain build in the GPU engine (skipped without CUDA): the shipped example floor M356C-SRC "stairs" (diffneusim.model.terrain), in
float64.

1. The GPU control step against the CPU reference's substeps (diffneusim.engine.soft14, the same colliders on the host compiler) with the
   feet on a tread, over the first nosing (the heels hanging off it, the capsules' edge contacts), against the first riser and on the
   floor: |dq| < 1e-12, |dv| < 1e-9, and the box contacts present (the CPU law's rows).
2. The gradient through a taped window (dn.Tape, dn.diff.step) of a loss of the root and two joints after H control steps, against
   central finite differences of the untaped forward along random directions: relative error < 1e-4 (the flat floor's own range).
"""
import json
import pathlib
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("no CUDA device", allow_module_level=True)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import diffneusim as dn  # noqa: E402

BODY, FLOOR, N, H = "M356C-SRC", "stairs", 8, 4
f64 = torch.float64


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    torch.manual_seed(0)
    from diffneusim.model import write_model
    m = dn.Model.load(write_model(tmp_path_factory.mktemp("terrain") / f"{BODY}_{FLOOR}.dnmodel", BODY, {"floor": FLOOR}))
    from diffneusim.engine import d16_body as B, soft14
    law = json.loads(pathlib.Path(B.LAW).read_text(encoding="utf-8"))
    T = law["terrain"]
    b0 = T["boxes"][0]
    x_front, z_tread, x_mid = b0["center"][0] - b0["half_size"][0], b0["center"][2] + b0["half_size"][2], b0["center"][0]
    qk = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
    cpu = soft14.Soft14(B.LAW)
    sm = cpu.smooth(qk, np.zeros(m.nv))
    bn = [b["name"] for b in law["bodies"]]
    foot_x = [sm["xpos"][bn.index(k)][0] for k in ("calcn_r", "calcn_l", "toes_r", "toes_l")]
    heel_to_root = qk[0] - min(foot_x[:2])
    kinds, Q = [], []
    for i in range(N):
        kind = ("tread", "nosing", "riser", "floor")[i % 4]
        q = qk.copy()
        if kind == "tread":
            q[0] += x_mid - qk[0] + 0.01 * i; q[2] += z_tread
        elif kind == "nosing":
            q[0] = x_front + heel_to_root - 0.04; q[2] += z_tread           # the heels 4 cm past the edge, hanging over it
        elif kind == "riser":
            q[0] = x_front - (max(foot_x[2:]) - qk[0]) - 0.03 - 1.0           # before the first riser, on the floor
        else:
            q[0] = x_front - 1.5
        kinds.append(kind); Q.append(q)
    Q = np.stack(Q)
    Q[:, 7:] += np.random.default_rng(0).normal(0, 0.01, (N, Q.shape[1] - 7))
    for qa in B.QUATS[1:]:
        Q[:, qa:qa + 4] /= np.linalg.norm(Q[:, qa:qa + 4], axis=1, keepdims=True)
    d = dn.Data(m, n=N, dtype=f64)
    dn.reset(m, d, torch.tensor(Q, dtype=f64, device="cuda"))
    u = torch.full((N, m.nmus), 0.2, dtype=f64, device="cuda") + 0.05 * torch.rand(N, m.nmus, dtype=f64, device="cuda")
    for _ in range(3):
        dn.step(m, d, u)
    S0 = [x.clone() for x in (d.q, d.v, d.warm, d.lce, d.act)]
    return dict(m=m, d=d, u=u, S0=S0, cpu=cpu, law=law, npr0=T["base_pairs"], kinds=kinds)


def test_gpu_vs_cpu(setup):
    m, d, S0, cpu, law, npr0 = (setup[k] for k in ("m", "d", "S0", "cpu", "law", "npr0"))
    o = d.engine.control_step(*[x.clone() for x in S0], setup["u"], record=True)
    torch.cuda.synchronize()
    tau = d.engine.rec["tau"].cpu().numpy()
    qg, vg = o["qpos"].cpu().numpy(), o["qvel"].cpu().numpy()
    q_in, v_in, w_in = (x.cpu().numpy() for x in S0[:3])
    on_boxes, slots = 0, set()
    for i in range(N):
        q, v, w = q_in[i], v_in[i], w_in[i]
        r = cpu.rows(q, v)["con"]
        box = r["pair"] >= npr0
        if setup["kinds"][i] in ("tread", "nosing"):
            assert box.any(), f"world {i} ({setup['kinds'][i]}): no box contact"
        on_boxes += int(box.sum())
        slots |= set(r["slot"][box].tolist())
        for k in range(m.nsub):
            q, v, w, _ = cpu.substep(q, v, w, tau=tau[k, i])
        assert np.abs(q - qg[i]).max() < 1e-12 and np.abs(v - vg[i]).max() < 1e-9, (i, setup["kinds"][i])
    assert on_boxes > 0 and 2 in slots, slots          # the capsules' edge contacts (slot 2) among them


def test_gradient_vs_fd(setup):
    m, d, u, S0 = (setup[k] for k in ("m", "d", "u", "S0"))
    w_loss = torch.zeros(m.nq, dtype=f64, device="cuda")
    w_loss[0], w_loss[2], w_loss[15], w_loss[22] = 1.0, 1.0, 0.5, 0.5

    def loss_untaped(uu):
        q, v, w, l, a = (x.clone() for x in S0)
        for _ in range(H):
            oo = d.engine.control_step(q, v, w, l, a, uu)
            q, v, w, l, a = (oo[k].clone() for k in ("qpos", "qvel", "warm", "lce", "a"))
        return float((q * w_loss).sum())

    tape = dn.Tape(m, d, horizon=H)
    uu = u.clone().requires_grad_()
    q, v, w, l, a = (x.clone() for x in S0)
    for _ in range(H):
        q, v, l, a, w = dn.diff.step(m, tape, q, v, l, a, uu, w)
    (q * w_loss).sum().backward()
    tape.window.check()
    g = uu.grad.clone()
    for _ in range(4):
        du = torch.randn(N, m.nmus, dtype=f64, device="cuda")
        du = du / du.norm()
        eps = 1e-6
        fd = (loss_untaped(u + eps * du) - loss_untaped(u - eps * du)) / (2 * eps)
        an = float((g * du).sum())
        assert abs(an - fd) / max(abs(fd), 1e-12) < 1e-4, (an, fd)
