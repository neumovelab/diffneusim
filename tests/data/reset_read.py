"""The reset's readout (dn.reset_imbalance, Engine14.imbalance, X14Cpu.imbalance: k_mus_imbalance in the D16_X14_RESET_READ builds) and
the CPU engine's reset (cpu14.reset_launches, cpu14.reset_lce) against the GPU engine's dn.reset, on a Millard body at moving starts.
Run by tests/test_reset_read_gpu.py in a fresh process. Prints one JSON line.

Usage: reset_read.py <body> <n>
  Starts: n worlds stepped from the keyframe under random controls from random velocities (moving poses), activations 0.05 to 0.45.
  launches: cpu14.reset_launches for the model against the GPU engine's equil_log (the launches its reset ran)
  lce: the CPU engine's float32 reset (cpu14.reset_lce) against dn.reset's on the GPU, relative |x - ref| / (1 + |ref|), beside the
      CPU's own float32 against float64 spread of the same reset; CpuEngine14.equil_lce against reset_lce
  readout: dn.reset_imbalance after dn.reset (GPU), the CPU readout of the CPU reset's state, and the GPU and CPU float64 readouts of
      the same state against each other; the float32 readouts against the float64 ones beside the CPU's float32 spread
  raw: the CPU kernel's own defaults (one launch, 8 rounds at 2 ms, float32), the call that is not the model's reset
  converged: 256 rounds at 0.2 s in float64 (the reset_schedule recipe for moving starts) and its readout; the readout with the
      activation off by 0.1 at that state (a plant: it must not read converged)
  recipes: reset_schedule candidates as a float32 engine runs them (float64 rounds, the result in float32), the readout of each"""
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import diffneusim as dn  # noqa: E402
from diffneusim.engine import cpu14, cpu_lib, x14cpu  # noqa: E402
from diffneusim.model import body_info  # noqa: E402

BODY, N = sys.argv[1], int(sys.argv[2])
gen = torch.Generator(device="cuda").manual_seed(1213)


def rand(*s):
    return torch.rand(*s, generator=gen, device="cuda")


def rel(x, ref):
    return float(np.max(np.abs(np.asarray(x, np.float64) - np.asarray(ref, np.float64)) / (1.0 + np.abs(np.asarray(ref, np.float64)))))


m = dn.Model.load(BODY)
assert m.law == "millard", "a Millard body (the GPU's float64 reset rounds)"
d = dn.Data(m, n=N)
q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device="cuda")
dn.reset(m, d, q0[None].repeat(N, 1).contiguous(), act=torch.full((N, m.nmus), 0.05, device="cuda"))
d.v.copy_(0.5 * (rand(N, m.nv) - 0.5))
for _ in range(8):
    dn.step(m, d, 0.05 + 0.4 * rand(N, m.nmus), allow_diverged=True)
ok = torch.isfinite(d.q).all(1)
assert int(ok.sum()) >= N // 2, int(ok.sum())
q = d.q[ok].contiguous()
a = (0.05 + 0.4 * rand(int(ok.sum()), m.nmus)).contiguous()
n = q.shape[0]
d = dn.Data(m, n=n)
dn.reset(m, d, q, act=a, allow_rom_excess=True)
lce_gpu = d.lce.cpu().numpy()
imb_gpu = dn.reset_imbalance(m, d).cpu().numpy()
log = [(int(r), float(t)) for r, t in d.engine.equil_log]
out = dict(worlds=n)

info = body_info(m.body)
lib = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD", "-DD16_X14_RESET_READ"], no_varinit=True)
E32, E64 = x14cpu.X14Cpu(lib, info["case"], 0), x14cpu.X14Cpu(lib, info["case"], 1)
compliant = bool(not np.all(np.asarray(d.engine.case["rigid"]) != 0))
launches, f64 = cpu14.reset_launches(True, compliant, True, m.opt.reset_rounds, m.opt.reset_schedule, m.opt.reset_f32, E32.law_timestep())
out["launches"] = dict(cpu=launches, gpu=log, f64=f64, same=launches == log)

qn, an = q.cpu().numpy(), a.cpu().numpy()
seed = np.tile(np.asarray(E32.keep[1], np.float64), (n, 1))
lce_cpu = cpu14.reset_lce(E32, qn, seed, an, launches, f64, E64)
lce_64 = cpu14.reset_lce(E64, qn, seed, an, launches, False)
spread = rel(lce_64.astype(np.float32), lce_64)
ce = cpu14.CpuEngine14(n, torch.float32, str(info["case"]), lib)
with torch.no_grad():
    lce_ce = ce.equil_lce(torch.from_numpy(qn), torch.from_numpy(seed.astype(np.float32)), torch.from_numpy(an),
                          torch.ones(n, dtype=torch.bool)).numpy()
out["lce"] = dict(cpu_gpu=rel(lce_cpu, lce_gpu), spread=spread, cpu_engine_same=bool(np.array_equal(lce_ce, lce_cpu)),
                  cpu_engine_log=[list(x) for x in ce.equil_log])

q64, a64 = qn.astype(np.float64), an.astype(np.float64)
r_cpu = E64.imbalance(q64, lce_cpu.astype(np.float64), a64)
r_gpu_same = d.engine.imbalance(torch.from_numpy(q64).cuda(), torch.from_numpy(lce_cpu.astype(np.float64)).cuda(),
                                torch.from_numpy(a64).cuda()).cpu().numpy()
r_cpu32 = E32.imbalance(qn, lce_cpu, an)
r_gpu32 = d.engine.imbalance(q, torch.from_numpy(lce_cpu).cuda(), a).cpu().numpy()
out["readout"] = dict(gpu_max=float(imb_gpu.max()), gpu_median=float(np.median(imb_gpu)),
                      cpu_max=float(np.abs(r_cpu).max(1).max()), cpu_median=float(np.median(np.abs(r_cpu).max(1))),
                      f64_cpu_gpu=float(np.abs(r_cpu - r_gpu_same).max()),
                      f32_cpu=float(np.abs(r_cpu32 - r_cpu).max()), f32_gpu=float(np.abs(r_gpu32 - r_cpu).max()))

raw = E32.equil(qn, seed.astype(np.float32), an, dt=0.002)   # the kernel's Geyer defaults on purpose (raw: not the model's reset)
r_raw = np.abs(E64.imbalance(q64, raw.astype(np.float64), a64)).max(1)
out["raw"] = dict(max=float(r_raw.max()), median=float(np.median(r_raw)))

conv = cpu14.reset_lce(E64, q64, seed, a64, [(256, 0.2)], False)
r_conv = np.abs(E64.imbalance(q64, conv, a64)).max(1)
r_plant = np.abs(E64.imbalance(q64, conv, np.clip(a64 + 0.1, 0.0, 1.0))).max(1)
out["converged"] = dict(max=float(r_conv.max()), median=float(np.median(r_conv)), plant_min=float(r_plant.min()))
recipes = {}
for name, sch in (("256@0.2", [(256, 0.2)]), ("512@0.2", [(512, 0.2)]), ("256@0.2+8@2", [(256, 0.2), (8, 2.0)]), ("64@0.2", [(64, 0.2)])):
    x = cpu14.reset_lce(E32, qn, seed, an, sch, True, E64)   # as the GPU's float32 engine runs a reset_schedule (float64 rounds)
    rr = np.abs(E64.imbalance(q64, x.astype(np.float64), a64)).max(1)
    recipes[name] = dict(max=float(rr.max()), median=float(np.median(rr)))
out["recipes"] = recipes

# fibres on their bound in a float32 Data: every muscle at float32(lce_min), activation 1, over 256 poses around the keyframe (as
# tests/test_reset_read.py's CPU check); the pinned ones (found in float64 on the CPU) read 0 through dn.reset_imbalance (bound32 from
# the Data's dtype), and the same upcast state read as a float64 state (bound32 off: the defect) reads the bound's force
from diffneusim.engine.live14 import LiveSim14  # noqa: E402
from diffneusim.model import read_case, read_model  # noqa: E402
qk = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
sim = LiveSim14(str(m.model_path), read_model(m.model_path), qk)
rng = np.random.default_rng(1213)
qs = np.repeat(qk[None], 256, 0)
qs[:, 7:] += rng.normal(0.0, 0.6, qs[:, 7:].shape)
for k in sim._quats:
    if k > 3:
        qs[:, k:k + 4] /= np.linalg.norm(qs[:, k:k + 4], axis=1, keepdims=True)
case = read_case(info["case"])
lmin = np.repeat(np.asarray(case["lce_min"], np.float64)[None], 256, 0)
a1 = np.ones((256, m.nmus))
r_at, r_above = E64.imbalance(qs, lmin.copy(), a1), E64.imbalance(qs, lmin * (1 + 1e-9), a1)
l32 = lmin.astype(np.float32)
pin = (np.asarray(case["rigid"]) == 0)[None] & (r_at == 0) & (r_above < -1e-4) & (l32.astype(np.float64) > lmin)
d2 = dn.Data(m, n=256)
d2.q.copy_(torch.from_numpy(qs.astype(np.float32)))
d2.act.fill_(1.0)
d2.lce.copy_(torch.from_numpy(l32))
r_api = dn.reset_imbalance(m, d2, per_muscle=True).cpu().numpy()
r_off = d2.engine.imbalance(d2.q.double(), d2.lce.double(), d2.act.double()).cpu().numpy()
out["pinned"] = dict(n=int(pin.sum()), api_max=float(np.abs(r_api[pin]).max()), flag_off_max=float(r_off[pin].max()))
print(json.dumps(out), flush=True)
