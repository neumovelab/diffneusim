"""The contact capacity past 128 contacts and 511 rows (a model's option "nconmax": 192, "njmax": 831; engine14 X14_CAPACITY): a body lying
flat on the floor needs more than 128 contacts. M356C has 87 floor pairs (68 capsules at up to 2 contacts, 19 ellipsoids at 1: 155 contacts)
and 68 self pairs; a condim-3 contact is 4 rows, and up to 60 limit rows come on top.

The flat states are made from the body file alone: its qk keyframe turned supine (-90 degrees about the world y axis) and lowered into
the floor, with no velocity. Lowered far enough (root height -0.125 m) every floor geom reaches the floor's margin: 155 contacts and 620
rows, past 128 / 511 and within 192 / 831.

  - the flat body holds every contact at 192/831: no substep overflows, the record's counts (wide: hdr low bits, reserved high bits) are
    the CPU law's at the state, the adjoint flags nothing; at 128/511 the same step overflows and the window is refused
  - the float64 step from flat states past 128 contacts against the CPU law reference (engine/soft14.py), the GPU's own muscle torques
    fed to the reference's substeps
  - 128/511 and 192/831 give the same bits on worlds that stay under 128 contacts (standing worlds and flat ones of 67 to 125 contacts,
    up to 500 rows): the final state and every gradient of a taped window, float32 and float64
  - the float64 gradient of chained control steps from flat states past 128 contacts against central differences of the forward (a
    model copy with option iterations 50 as well: at the law's cap of 6 the first substep's solve of these deep states stops at the
    cap, where the implicit gradient does not hold)
  - a tape filled with 0xFF bytes before the window gives the same bits as a zeroed one (every record word the adjoint reads is written
    by the forward), on flat worlds of the paths past 256 and 512 rows and on standing worlds beside them
Each case runs in a fresh process (the capacity is per process).

    python -m pytest tests/test_capacity_wide_gpu.py -q -s      (a CUDA GPU; the builds exist or are made)
"""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim.model import body_path, read_model  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
BODY = "M356C-SRC"
Z_ALL = -0.125   # every floor geom at the floor (155 contacts)
Z_PAST = (0.025, 0.0, -0.025, -0.05)   # 138, 143, 145 and 149 contacts: past 128 contacts and 511 rows (the giant path)
Z_UNDER = tuple(float(z) for z in np.linspace(0.06, 0.10, 16))   # 67 to about 120 contacts (the big and huge paths)

FLAT = r'''
import json, sys
import numpy as np, torch
sys.path.insert(0, ROOT)
import diffneusim as dn
def flat_q(m, z):
    """the body file's qk keyframe turned supine (-90 degrees about the world y axis), its root at height z, at rest"""
    qk = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
    w1, x1, y1, z1 = np.cos(-np.pi / 4), 0.0, np.sin(-np.pi / 4), 0.0
    w2, x2, y2, z2 = qk[3:7]
    q = qk.copy()
    q[3:7] = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
              w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
    q[2] = z
    return q
def word(x):   # a record word's bits (float32: int32; float64: the low 32 bits of the int64)
    return int(x.contiguous().view(torch.int32 if x.dtype == torch.float32 else torch.int64).item()) & 0xFFFFFFFF
'''


def _model(tmp_path, nconmax, njmax, **more):
    d = read_model(body_path(BODY))
    d["option"] = {"nconmax": nconmax, "njmax": njmax, **more}
    p = tmp_path / f"m356c_cap{nconmax}{''.join(f'_{k}{v}' for k, v in more.items())}.dnmodel"
    p.write_bytes(json.dumps(d).encode())
    return p


def _py(code, ok=True):
    r = subprocess.run([sys.executable, "-c", f"ROOT = {str(ROOT)!r}\n" + FLAT + code], capture_output=True, text=True)
    if ok:
        assert r.returncode == 0, r.stderr[-4000:]
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    assert line, (r.stdout[-3000:], r.stderr[-3000:])
    return json.loads(line[-1][7:]), r


def test_flat_states_need_the_capacity():
    """the CPU law's counts at the flat states: every floor contact at Z_ALL, past 128 / 511 at Z_PAST, under 128 at Z_UNDER"""
    r, _ = _py(f"""
m = dn.Model.load({BODY!r})
from diffneusim.engine.soft14 import Soft14
s = Soft14()
cnt = lambda z: (lambda rr: (len(rr["con"]["pair"]), len(rr["type"])))(s.rows(flat_q(m, z), np.zeros(m.nv), cap=4096))
print("RESULT " + json.dumps(dict(all=cnt({Z_ALL}), past=[cnt(z) for z in {Z_PAST!r}], under=[cnt(z) for z in {Z_UNDER!r}])))
""")
    assert r["all"] == [155, 620], r
    assert all(c > 128 and n > 512 and c <= 192 and n <= 831 for c, n in r["past"]), r
    assert all(c < 128 and n <= 511 for c, n in r["under"]) and max(n for _, n in r["under"]) > 256, r


HOLD = r'''
m = dn.Model.load(MODEL)
from diffneusim.engine import engine14
from diffneusim.engine.soft14 import Soft14
zs = ZS
n = len(zs)
d = dn.Data(m, n=n)
q0 = torch.tensor(np.stack([flat_q(m, z) for z in zs]), dtype=torch.float32, device="cuda")
dn.reset(m, d, q0)
L = engine14.tape_layout()
assert (L["hdr"], L["flags"], L["min_nu"]) == (0, 1, 2)   # tape.h: hdr, flags, min_nu, reserved
L["reserved"] = L["min_nu"] + 1
tape = dn.Tape(m, d, horizon=1)
tape.reset()
g = torch.Generator(device="cuda").manual_seed(3)
u = (0.2 * torch.rand(n, m.nmus, generator=g, device="cuda")).requires_grad_(True)
q, v = d.q.clone().requires_grad_(True), d.v.clone().requires_grad_(True)
q1, v1, l1, a1, w1 = dn.diff.step(m, tape, q, v, d.lce, d.act, u, d.warm)
rec = tape.window.rec[0]   # [nsub, n, words]
s = Soft14()
out = dict(capacity=list(engine14.CAPACITY), worlds=[])
for w in range(n):
    sub = []
    for k in range(m.nsub):
        hdr, res, fl = word(rec[k, w, L["hdr"]]), word(rec[k, w, L["reserved"]]), word(rec[k, w, L["flags"]])
        sub.append(dict(overflow=bool(fl & 1), contacts=(hdr & 255) | (res & 255) << 8, rows=((hdr >> 8) & 255) | ((res >> 8) & 255) << 8))
    rr = s.rows(q0[w].double().cpu().numpy(), np.zeros(m.nv), cap=4096)
    out["worlds"].append(dict(z=zs[w], sub=sub, cpu=[len(rr["con"]["pair"]), len(rr["type"])],
                              held=bool(torch.equal(q1[w].detach(), q0[w]))))
(q1.sum() + v1.sum()).backward()
out.update(adj_flags=tape.window.flags.tolist(), grad_finite=bool(torch.isfinite(u.grad).all() and torch.isfinite(q.grad).all()),
           grad_norm=float(u.grad.norm()))
print("RESULT " + json.dumps(out), flush=True)
tape.reset()   # Window14.check: raises on a flagged world
print("RESET_OK", flush=True)
'''


def test_flat_body_holds_every_contact(tmp_path):
    zs = [Z_ALL, *Z_PAST]
    r, p = _py(f"MODEL = {str(_model(tmp_path, 192, 831))!r}\nZS = {zs!r}\n" + HOLD)
    assert r["capacity"] == [192, 831] and p.returncode == 0 and "RESET_OK" in p.stdout, (r, p.stderr[-2000:])
    for w in r["worlds"]:
        assert not any(s["overflow"] for s in w["sub"]) and not w["held"], w
        assert [w["sub"][0]["contacts"], w["sub"][0]["rows"]] == w["cpu"], w   # substep 0's counts: the CPU law's at the state
    assert r["worlds"][0]["cpu"] == [155, 620] and all(c > 128 and n > 512 for c, n in (w["cpu"] for w in r["worlds"])), r
    assert not any(r["adj_flags"]) and r["grad_finite"] and r["grad_norm"] > 0, r
    print(f"\n192/831, flat M356C: substep 0 contacts / rows {[w['sub'][0]['contacts'] for w in r['worlds']]} / "
          f"{[w['sub'][0]['rows'] for w in r['worlds']]} (the CPU law's), no overflow in any substep, adjoint flags none")
    # the same step at 128/511: every flat world overflows its substep 0, the forward holds it and the window is refused
    r, p = _py(f"MODEL = {str(_model(tmp_path, 128, 511))!r}\nZS = {zs!r}\n" + HOLD, ok=False)
    assert r["capacity"] == [128, 511] and all(w["sub"][0]["overflow"] and w["held"] for w in r["worlds"]), r
    assert all(f & 4 for f in r["adj_flags"]), r
    assert p.returncode != 0 and "RESET_OK" not in p.stdout and "a bad record" in p.stderr, p.stderr[-2000:]


REF = r'''
m = dn.Model.load(MODEL)
from diffneusim.engine import soft14
zs = ZS
n = len(zs)
d = dn.Data(m, n=n, dtype=torch.float64)
dn.reset(m, d, torch.tensor(np.stack([flat_q(m, z) for z in zs]), dtype=torch.float64, device="cuda"))
g = torch.Generator(device="cuda").manual_seed(5)
s = soft14.Soft14()
errs, ncon = [], []
for step in range(2):
    u = 0.3 * torch.rand(n, m.nmus, generator=g, device="cuda", dtype=torch.float64)
    q0, v0, w0 = d.q.cpu().numpy(), d.v.cpu().numpy(), d.warm.cpu().numpy()
    o = d.engine.control_step(d.q, d.v, d.warm, d.lce, d.act, u, record=True)
    ncon.append(o["stats"][:, :, 0].tolist())
    tau = d.engine.rec["tau"].cpu().numpy()
    q1, v1 = o["qpos"].cpu().numpy(), o["qvel"].cpu().numpy()
    e = []
    for w in range(n):
        a = (q0[w], v0[w], w0[w])
        for k in range(m.nsub):
            a = s.substep(*a, tau=tau[k, w])[:3]
        e.append(max(float(np.abs(a[0] - q1[w]).max() / max(1.0, np.abs(q1[w]).max())),
                     float(np.abs(a[1] - v1[w]).max() / max(1.0, np.abs(v1[w]).max()))))
    errs.append(e)
    for k_ in ("qpos", "qvel", "warm", "lce", "a"):
        getattr(d, {"qpos": "q", "qvel": "v", "warm": "warm", "lce": "lce", "a": "act"}[k_]).copy_(o[k_])
print("RESULT " + json.dumps(dict(errs=errs, ncon=ncon)))
'''


def test_flat_step_against_the_cpu_law(tmp_path):
    r, _ = _py(f"MODEL = {str(_model(tmp_path, 192, 831))!r}\nZS = {[Z_ALL, *Z_PAST]!r}\n" + REF)
    worst = max(max(e) for e in r["errs"])
    print(f"\n192/831, flat M356C, float64 control steps against the CPU law reference: worst relative (q, v) {worst:.2e}; "
          f"contacts per substep (first step) {[max(c) for c in r['ncon'][0]]}")
    assert min(r["ncon"][0][w][0] for w in range(len(r["ncon"][0]))) > 128, r["ncon"]
    assert worst < 1e-9, r


SAME = r'''
m = dn.Model.load(MODEL)
from diffneusim.engine import engine14
res = dict(capacity=list(engine14.CAPACITY))
for name, dt in (("f32", torch.float32), ("f64", torch.float64)):
    nflat = len(ZU)
    n, H = 48 + nflat, 4
    d = dn.Data(m, n=n, dtype=dt)
    g = torch.Generator(device="cuda").manual_seed(1207)
    qk = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
    q0 = torch.tensor(np.stack([qk] * 48 + [flat_q(m, z) for z in ZU]), dtype=torch.float64, device="cuda")
    a_init = 0.05 + 0.3 * torch.rand(n, m.nmus, generator=g, device="cuda", dtype=torch.float64)
    v0 = 0.2 * torch.randn(n, m.nv, generator=g, device="cuda", dtype=torch.float64)
    v0[48:] *= 0.1
    U = 0.3 * torch.rand(H, n, m.nmus, generator=g, device="cuda", dtype=torch.float64)
    C = [torch.randn(n, k, generator=g, device="cuda", dtype=torch.float64) for k in (m.nq, m.nv, m.nmus, m.nmus)]
    q0, a_init, v0, U, C = q0.to(dt), a_init.to(dt), v0.to(dt), U.to(dt), [c.to(dt) for c in C]
    dn.reset(m, d, q0.contiguous(), act=a_init.contiguous())
    lce0, a0, w0 = d.lce.clone(), d.act.clone(), d.warm.clone()
    tape = dn.Tape(m, d, horizon=H)
    tape.reset()
    ins = [q0.clone().requires_grad_(True), v0.clone().requires_grad_(True), lce0.clone().requires_grad_(True), a0.clone().requires_grad_(True)]
    us = [U[t].clone().requires_grad_(True) for t in range(H)]
    q, v, l, a, w = ins[0], ins[1], ins[2], ins[3], w0
    mc = torch.zeros(n, dtype=torch.int32, device="cuda"); mr = torch.zeros(n, dtype=torch.int32, device="cuda")
    for t in range(H):
        q, v, l, a, w = dn.diff.step(m, tape, q, v, l, a, us[t], w)
        st = d.engine.i["stats"]
        mc = torch.maximum(mc, st[:, :, 0].amax(1)); mr = torch.maximum(mr, st[:, :, 1].amax(1))
    J = sum((x * c).sum() for x, c in zip((q, v, l, a), C))
    gr = torch.autograd.grad(J, ins + us)
    tape.reset()
    res[name] = dict(out=[x.detach().cpu() for x in (q, v, l, a, w)], grad=[x.cpu() for x in gr], maxcon=mc.cpu(), maxrow=mr.cpu())
torch.save(res, OUT)
print("RESULT " + json.dumps(dict(capacity=res["capacity"])))
'''


def test_builds_agree_under_128_contacts(tmp_path):
    out = {}
    for nc, nr in ((128, 511), (192, 831)):
        f = tmp_path / f"same_{nc}.pt"
        r, _ = _py(f"MODEL = {str(_model(tmp_path, nc, nr))!r}\nZU = {Z_UNDER!r}\nOUT = {str(f)!r}\n" + SAME)
        assert r["capacity"] == [nc, nr], r
        out[nc] = torch.load(f)
    for name in ("f32", "f64"):
        a, b = out[128][name], out[192][name]
        assert int(a["maxcon"].max()) < 128 and int(b["maxcon"].max()) < 128, (a["maxcon"], b["maxcon"])
        assert torch.equal(a["maxcon"], b["maxcon"]) and torch.equal(a["maxrow"], b["maxrow"])
        assert int(a["maxrow"].max()) > 256, a["maxrow"]   # flat worlds on the huge path (257..512 rows) in both builds
        for x, y in zip(a["out"] + a["grad"], b["out"] + b["grad"]):
            assert torch.equal(x, y), name
    print(f"\n128/511 and 192/831, {out[128]['f32']['maxcon'].numel()} worlds x 4 taped control steps, up to "
          f"{int(out[128]['f32']['maxcon'].max())} contacts and {int(out[128]['f32']['maxrow'].max())} rows: final state and every "
          f"gradient bit for bit, float32 and float64")


FD = r'''
m = dn.Model.load(MODEL)
zs = ZS
n, H, dt = len(zs), 2, torch.float64
d = dn.Data(m, n=n, dtype=dt)
g = torch.Generator(device="cuda").manual_seed(11)
dn.reset(m, d, torch.tensor(np.stack([flat_q(m, z) for z in zs]), dtype=dt, device="cuda"),
         act=(0.05 + 0.3 * torch.rand(n, m.nmus, generator=g, device="cuda", dtype=dt)))
v0 = 0.05 * torch.randn(n, m.nv, generator=g, device="cuda", dtype=dt)
q0, l0, a0, w0 = d.q.clone(), d.lce.clone(), d.act.clone(), d.warm.clone()
U = 0.3 * torch.rand(H, n, m.nmus, generator=g, device="cuda", dtype=dt)
C = [torch.randn(n, k, generator=g, device="cuda", dtype=dt) for k in (m.nq, m.nv, m.nmus, m.nmus)]
L = json.loads(m.law_path.read_text())
hinge_q = [b["qadr"] for b in L["bodies"][1:] if b["jtype"] == "hinge" and b["qadr"] >= 0]
mq = torch.zeros(n, m.nq, dtype=dt, device="cuda"); mq[:, hinge_q] = 1.0
for x in L["limits"]:   # a hinge on its limit (the keyframe puts several there) has a kink in the step: no central difference across it
    if x["qadr"] >= 0:
        near = (q0[:, x["qadr"]] - x["range"][0]).abs().minimum((q0[:, x["qadr"]] - x["range"][1]).abs()) < 1e-3
        mq[near, x["qadr"]] = 0.0
D = [torch.randn(n, m.nq, generator=g, device="cuda", dtype=dt) * mq, torch.randn(n, m.nv, generator=g, device="cuda", dtype=dt),
     1e-3 * torch.randn(n, m.nmus, generator=g, device="cuda", dtype=dt), 0.1 * torch.randn(n, m.nmus, generator=g, device="cuda", dtype=dt),
     0.1 * torch.randn(H, n, m.nmus, generator=g, device="cuda", dtype=dt)]
def loss_fwd(q, v, l, a, u):
    w = w0.clone()
    capped = torch.zeros(n, dtype=torch.bool, device="cuda")
    for t in range(H):
        d.engine.zero_flags()
        o = d.engine.control_step(q.contiguous(), v.contiguous(), w, l.contiguous(), a.contiguous(), u[t].contiguous())
        q, v, w, l, a = (o[k].clone() for k in ("qpos", "qvel", "warm", "lce", "a"))
        capped |= (o["stats"][:, :, 5] > 0).any(1)
    return sum((x * c).sum(1) for x, c in zip((q, v, l, a), C)), capped
tape = dn.Tape(m, d, horizon=H)
tape.reset()
ins = [q0.clone().requires_grad_(True), v0.clone().requires_grad_(True), l0.clone().requires_grad_(True), a0.clone().requires_grad_(True)]
us = [U[t].clone().requires_grad_(True) for t in range(H)]
q, v, l, a, w = ins[0], ins[1], ins[2], ins[3], w0.clone()
ncon = []
for t in range(H):
    q, v, l, a, w = dn.diff.step(m, tape, q, v, l, a, us[t], w)
    ncon.append(d.engine.i["stats"][:, :, 0].tolist())
J = sum((x * c).sum() for x, c in zip((q, v, l, a), C))
gr = torch.autograd.grad(J, ins + us)
tape.reset()
ad = sum((gx * dx).sum(1) for gx, dx in zip(gr[:4], D[:4])) + sum((gr[4 + t] * D[4][t]).sum(1) for t in range(H))
h = 1e-6
fp, cp = loss_fwd(q0 + h * D[0], v0 + h * D[1], l0 + h * D[2], a0 + h * D[3], U + h * D[4])
fm, cm = loss_fwd(q0 - h * D[0], v0 - h * D[1], l0 - h * D[2], a0 - h * D[3], U - h * D[4])
fd = (fp - fm) / (2 * h)
rel = ((ad - fd).abs() / fd.abs().clamp_min(1.0)).tolist()
print("RESULT " + json.dumps(dict(rel=rel, ad=ad.tolist(), fd=fd.tolist(), capped=(cp | cm).tolist(), ncon=ncon)))
'''


def test_flat_gradient_against_central_differences(tmp_path):
    # the flat states start deep in the floor: at the law's Newton cap (6) their first substep's solve stops at the cap, where the
    # adjoint's implicit gradient is not the forward's; the model's option iterations lets it reach its stopping test (the CPU law
    # needs fewer than 20 on these states)
    r, _ = _py(f"MODEL = {str(_model(tmp_path, 192, 831, iterations=50))!r}\nZS = {list(Z_PAST)!r}\n" + FD)
    first = [c[0] for c in r["ncon"][0]]
    print(f"\n192/831, flat M356C (substep 0 contacts {first}), 2 taped control steps, float64 gradient against central differences, "
          "relative per world: " + ", ".join(f"{x:.1e}{' (contact solve capped)' if c else ''}" for x, c in zip(r["rel"], r["capped"])))
    assert min(first) > 128 and not any(r["capped"]), r
    assert max(r["rel"]) < 1e-5, r


POISON = r'''
m = dn.Model.load(MODEL)
from diffneusim.engine import engine14
zs = ZS
res = {}
for name, dt in (("f32", torch.float32), ("f64", torch.float64)):
    n, H = len(zs) + 8, 3
    d = dn.Data(m, n=n, dtype=dt)
    qk = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
    q0 = torch.tensor(np.stack([flat_q(m, z) for z in zs] + [qk] * 8), dtype=dt, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(13)
    dn.reset(m, d, q0, act=(0.05 + 0.3 * torch.rand(n, m.nmus, generator=g, device="cuda", dtype=torch.float64)).to(dt))
    v0 = (0.2 * torch.randn(n, m.nv, generator=g, device="cuda", dtype=torch.float64)).to(dt)
    v0[:len(zs)] = 0.0
    U = (0.3 * torch.rand(H, n, m.nmus, generator=g, device="cuda", dtype=torch.float64)).to(dt)
    C = [torch.randn(n, k, generator=g, device="cuda", dtype=torch.float64).to(dt) for k in (m.nq, m.nv, m.nmus, m.nmus)]
    lce0, a0, w0 = d.lce.clone(), d.act.clone(), d.warm.clone()
    tape = dn.Tape(m, d, horizon=H)
    runs = []
    for fill in (0, -1):   # the tape zeroed, then every byte 0xFF (a NaN in every float word) before the window's forward
        tape.reset()
        tape.window.rec.view(torch.int32 if dt == torch.float32 else torch.int64).fill_(fill)
        ins = [q0.clone().requires_grad_(True), v0.clone().requires_grad_(True), lce0.clone().requires_grad_(True), a0.clone().requires_grad_(True)]
        us = [U[t].clone().requires_grad_(True) for t in range(H)]
        q, v, l, a, w = ins[0], ins[1], ins[2], ins[3], w0
        rows = []
        for t in range(H):
            q, v, l, a, w = dn.diff.step(m, tape, q, v, l, a, us[t], w)
            rows.append(d.engine.i["stats"][:, :, 1].amax(1).tolist())
        J = sum((x * c).sum() for x, c in zip((q, v, l, a), C))
        gr = torch.autograd.grad(J, ins + us)
        runs.append(([x.detach() for x in (q, v, l, a, w)] + list(gr), rows))
    tape.reset()
    (A, rows), (B, _) = runs
    same = [bool(torch.equal(x, y)) for x, y in zip(A, B)]
    finite = all(bool(torch.isfinite(x).all()) for x in B)
    res[name] = dict(same=same, finite=finite, rows0=rows[0], flat=len(zs))
print("RESULT " + json.dumps(dict(capacity=list(engine14.CAPACITY), res=res)))
'''


def test_poisoned_tape(tmp_path):
    zs = [Z_ALL, Z_PAST[0], Z_UNDER[0], Z_UNDER[-1]]
    r, _ = _py(f"MODEL = {str(_model(tmp_path, 192, 831))!r}\nZS = {zs!r}\n" + POISON)
    assert r["capacity"] == [192, 831], r
    for name, x in r["res"].items():
        rows = x["rows0"][:x["flat"]]
        assert max(rows) > 512 and any(256 < k <= 512 for k in rows), x   # flat worlds on the giant and the huge path
        assert x["finite"] and all(x["same"]), (name, x)
    print(f"\n192/831, a tape of 0xFF bytes against a zeroed one: the final state and every gradient bit for bit, float32 and float64 "
          f"(flat worlds of {r['res']['f32']['rows0'][:len(zs)]} rows in their first step, and 8 standing worlds)")
