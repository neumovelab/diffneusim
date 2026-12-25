"""The lane-per-world muscle stage (the model option lane_world, core/soft/gpu/k_mus_lw.cuh) against the default stage, through the engine:
a taped window of random states and excitations and its backward, each arm in a fresh process (one engine build per process) with every
uninitialized buffer filled with NaN, so a slot the stage reads and never writes shows; on the four bodies the stage takes, and on one of
them with a sphere on the floor around its right heel, coupled to it in some worlds (the objects' build).
  - float64: every output and gradient of every world equals the default engine's to TOL. 70 worlds: two full chunks of 32 and a partial one,
    the two layouts of the records' MUS blocks.
  - float32: the worlds' errors against the default float64 engine, median and 90 % quantile at most twice the default float32 engine's.
    No single world is compared: a contact or limit row at a switch falls on either side in float32, in either engine and in different
    worlds (the default engine's own gradients jump so when its inputs move by one rounding).
  - the same comparisons refuse the stage with one crossing's site moved by 1e-6 m (float64) and 1e-3 m (float32).
  - a window captured as CUDA graphs and replayed, as a training loop runs it, gives its eager gradients bit for bit (the default stage's
    test: tests/test_window_graph_gpu.py).

    python -m pytest tests/test_lane_world_gpu.py -q      (a CUDA GPU; the builds exist or are made)
"""
import json
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from speed_rule import MEDIAN_X, world_error  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
BODIES = ("M356C-SRC", "M290C-SRC", "M356R-SRC", "M290R-SRC", "M356C-SRC+sphere")   # M356R, M290R: rigid tendons (the same builds)
N, H, TOL = 70, 2, 1e-9
CODE = """import sys
root, body, lane, dtype, plant, out = sys.argv[1:]
sys.path.insert(0, root)
import numpy as np, torch
torch.use_deterministic_algorithms(True, warn_only=True)
torch.utils.deterministic.fill_uninitialized_memory = True
import diffneusim as dn
from diffneusim.objects import Object, write_model
T = getattr(torch, dtype)
body, sphere = body.split("+")[0], "+" in body
IMPACT = dict(object="sphere0", law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
          impact=dict(speed=0.5, restitution=0.6, friction=0.7))
m = dn.Model.load(write_model(out + ".dnmodel", body, [Object.sphere("sphere0", radius=0.11, mass=0.45, inertia="shell")] * sphere,
                              [dict(IMPACT, with_="floor"), dict(IMPACT, with_="body")] * sphere, option={"lane_world": lane == "1"}))
assert m.lane_world == (lane == "1")
if float(plant):
    from diffneusim.engine import lane_world as LW
    build = LW.build
    def moved(*a, **k):
        P, dims = build(*a, **k)
        P["cf"][:, 0] += float(plant) * (np.arange(len(P["cf"])) == 0)
        return P, dims
    LW.build = moved
d = dn.Data(m, n=%d, dtype=T)
g = torch.Generator(device="cuda").manual_seed(3)
rand = lambda *s: torch.rand(*s, generator=g, device="cuda", dtype=torch.float64)
qk = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), device="cuda").expand(d.n, -1)
act = (0.05 + 0.4 * rand(d.n, m.nmus)).to(T).contiguous()
x0 = (qk.to(T).clone(), (0.4 * rand(d.n, m.nv_body) - 0.2).to(T))
if sphere:   # 0.16 to 0.34 m from the heel, rolling toward it at 2 m/s
    dn.reset(m, d, x0[0].contiguous())
    mon = dn.kinematics(m)
    b = [y["name"] for y in mon.jm["bodies"]].index("calcn_r")
    heel = mon._body_poses_subset_eager(qk[:1].T.to(T), [b], False)[0][b].reshape(3).double()
    a, r = 6.283185307179586 * rand(d.n), 0.16 + 0.18 * rand(d.n)
    way = torch.stack([a.cos(), a.sin(), 0 * a], 1)
    pos = heel * way.new_tensor([1.0, 1.0, 0.0]) + r[:, None] * way + way.new_tensor([0.0, 0.0, 0.11])
    dn.reset(m, d, x0[0].contiguous(), act=act, objects={"sphere0": dict(pos=pos.to(T), linvel=(-2.0 * way).to(T))})
    x0 = (torch.cat([x0[0], d.q[:, m.nq_body:]], 1), torch.cat([x0[1], d.v[:, m.nv_body:]], 1))
else:
    dn.reset(m, d, x0[0].contiguous(), act=act)
x = [*x0, d.lce.clone(), d.act.clone()]
u = [rand(d.n, m.nmus).to(T).requires_grad_(True) for _ in range(%d)]
c = [(rand(*y.shape) - 0.5).to(T) for y in x]
for y in x:
    y.requires_grad_(True)
tape = dn.Tape(m, d, horizon=len(u))
s, w, near = tuple(x), d.warm.clone(), 0
for t in range(len(u)):
    *s, w = dn.diff.step(m, tape, *s, u[t], w)
    near += int((d.engine.obj["crec"] & 0x7FFFFFFF).any(0).sum()) if sphere else 0
assert not sphere or near >= 8, f"{near} coupled worlds: too few to say anything"
sum((a * b).sum() for a, b in zip(s, c)).backward()
o = dict(zip(("q", "v", "lce", "act"), (y.detach() for y in s)))
o.update({"d_" + k: y.grad for k, y in zip(("q", "v", "lce", "act"), x)})
o["d_u"] = torch.stack([y.grad for y in u], 1)
assert ("-DD16_X14_LANE_WORLD" in sum(dn.compiled_options().values(), [])) == (lane == "1")
torch.save({k: y.double().cpu() for k, y in o.items()}, out)
""" % (N, H)


def _run(tmp_path, body, arms):
    """the arms' outputs, their processes side by side"""
    ps = {}
    for lane, dtype, plant in arms:
        out = tmp_path / f"{body}_{lane}_{dtype}_{plant}.pt"
        ps[lane, dtype, plant] = out, subprocess.Popen([sys.executable, "-c", CODE, str(ROOT), body, lane, dtype, str(plant), str(out)],
                                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    res = {}
    for k, (out, p) in ps.items():
        log = p.communicate()[0]
        assert p.returncode == 0, f"{body} {k}: exit {p.returncode}\n{log[-3000:]}"
        res[k] = torch.load(out)
    return res


@pytest.mark.parametrize("body", BODIES)
def test_same_results_as_the_default_stage(tmp_path, body):
    r = _run(tmp_path, body, (("0", "float64", 0), ("1", "float64", 0), ("1", "float64", 1e-6)))
    r.update(_run(tmp_path, body, (("0", "float32", 0), ("1", "float32", 0), ("1", "float32", 1e-3))))
    ref = r["0", "float64", 0]
    refused = {"float64": 0, "float32": 0}
    for k, y in ref.items():
        assert torch.isfinite(y).all(), k
        e, p = (float(world_error(r["1", "float64", c][k], y).max()) for c in (0, 1e-6))
        today, new, plant = (world_error(r[a][k], y).quantile(torch.tensor([0.5, 0.9], dtype=torch.float64))
                             for a in (("0", "float32", 0), ("1", "float32", 0), ("1", "float32", 1e-3)))
        print(f"{body} {k}: float64 worst world {e:.1e} (moved site {p:.1e}); float32 median, 90 % " + ", ".join(
            f"{n} {float(x[0]):.1e} {float(x[1]):.1e}" for n, x in (("default", today), ("lane world", new), ("moved site", plant))))
        assert e <= TOL, (k, e)
        assert (new <= MEDIAN_X * today).all(), (k, new, today)
        refused["float64"] += p > TOL
        refused["float32"] += bool((plant > MEDIAN_X * today).any())
    assert min(refused.values()) >= 3, f"the moved site passed ({refused}): the comparison cannot see a fault of that size"


@pytest.mark.parametrize("objects", ([], ["objects"]))
def test_replayed_windows_give_the_eager_gradients(objects):
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "data" / "window_graph.py"), str(N), "4", '{"lane_world": true}', *objects],
                       capture_output=True, text=True)
    assert r.returncode == 0, f"exit {r.returncode}\n{r.stdout[-1000:]}\n{r.stderr[-3000:]}"
    o = json.loads(r.stdout.strip().splitlines()[-1])
    assert o["fwd_rebound"] == o["bwd_rebound"] == [] and len(o["replays"]) == 6, o
    for x in o["replays"]:
        assert x["bit_for_bit"], (x["tag"], x["max_abs_diff"])
