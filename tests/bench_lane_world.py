"""GPU time per control step with the default muscle stage and with the lane-per-world one (the model option lane_world): a taped window of
H control steps from random activations, velocities and excitations and its backward, float32, the device time of everything the window
runs on the card (torch's profiler), split into the muscle stage and the rest. Each measurement is its own process (one engine build
per process), and the two builds alternate, so that a card whose clock follows its temperature treats both alike.

    python tests/bench_lane_world.py [--body M356C-SRC] [--n 1024] [--horizon 32] [--rounds 3]
"""
import argparse
import json
import pathlib
import statistics
import subprocess
import sys
import tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--body", default="M356C-SRC")
ap.add_argument("--n", type=int, default=1024)
ap.add_argument("--horizon", type=int, default=32)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--one", choices=("default", "lane_world"), help="one measurement in this process (what the rounds run)")
args = ap.parse_args()


def one(which):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # this checkout's package, not an installed one
    import numpy as np
    import torch
    from torch.profiler import ProfilerActivity, profile

    import diffneusim as dn
    from diffneusim.model import write_model
    with tempfile.TemporaryDirectory() as tmp:
        m = dn.Model.load(write_model(pathlib.Path(tmp) / f"{args.body}_{which}.dnmodel", args.body, {"lane_world": which == "lane_world"}))
        d = dn.Data(m, n=args.n)
    g = torch.Generator(device="cuda").manual_seed(0)
    rand = lambda *s: torch.rand(*s, generator=g, device="cuda")   # noqa: E731
    qk = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device="cuda")
    dn.reset(m, d, qk.expand(args.n, -1).contiguous(), act=0.05 + 0.4 * rand(args.n, m.nmus))
    s0 = (d.q.clone(), 0.2 * torch.randn(args.n, m.nv, generator=g, device="cuda"), d.lce.clone(), d.act.clone())
    u = [rand(args.n, m.nmus) for _ in range(args.horizon)]
    tape = dn.Tape(m, d, horizon=args.horizon)

    def window():
        tape.reset()
        s, w = tuple(x.clone().requires_grad_(True) for x in s0), d.warm.clone()
        for a in u:
            *s, w = dn.diff.step(m, tape, *s, a.clone().requires_grad_(True), w)
        s[0][:, 2].sum().backward()
    for _ in range(2):   # the build, the caches
        window()
    torch.cuda.synchronize()
    ms = []
    for _ in range(3):
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            window()
            torch.cuda.synchronize()
        t = [(e.name, e.device_time / 1e3 / args.horizon) for e in p.events() if e.device_type.name == "CUDA"]
        ms.append((sum(x for _, x in t), sum(x for k, x in t if "k_mus" in k or "muscle_adj" in k or "::lw_" in k)))
    total, muscles = sorted(ms)[1]
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(0), body=args.body, n=args.n, which=which, ms=total, muscles_ms=muscles,
                          peak_gb=torch.cuda.max_memory_allocated() / 1e9)))


if args.one:
    one(args.one)
    sys.exit()
runs = {"default": [], "lane_world": []}
for k in range(args.rounds):
    for which in list(runs)[::1 if k % 2 == 0 else -1]:
        r = subprocess.run([sys.executable, __file__, "--one", which, "--body", args.body, "--n", str(args.n), "--horizon", str(args.horizon)],
                           capture_output=True, text=True)
        assert r.returncode == 0, f"{which}: exit {r.returncode}\n{r.stdout[-1000:]}\n{r.stderr[-3000:]}"
        runs[which].append(json.loads(r.stdout.strip().splitlines()[-1]))
        print(json.dumps(runs[which][-1]), flush=True)
med = {k: statistics.median(x["ms"] for x in v) for k, v in runs.items()}
print(f"{runs['default'][0]['gpu']}, {args.body}, {args.n} worlds: {med['default']:.2f} ms per control step by default, "
      f"{med['lane_world']:.2f} with lane_world ({med['default'] / med['lane_world']:.2f}x)")
