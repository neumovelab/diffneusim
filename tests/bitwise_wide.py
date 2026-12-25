"""Check 4 before a kernel change, against the change's base tree: rollouts of this tree and of the base, on the same machine in the same
run, compared world by world and bit for bit. No stored reference is needed (tests/bitwise.py keeps the one rollout that is compared
with the previous release).

gpu: for each case, in float32 and float64, from the body's standing keyframe with excitations drawn per step from one seeded generator:
  untaped   4,096 worlds, 300 control steps of dn.step (allow_diverged); per step and world a fingerprint of the state (q, v, lce, act,
            warm, each viewed as integers and summed: a changed bit changes it) and the engine's flag word
  taped     4,096 worlds, 6 windows of 16 control steps of dn.diff.step, each followed by the backward of a seeded linear function of the
            window's final state (torch.autograd.grad to the window's initial q, v, lce, act and to every step's excitation); per step
            the state's fingerprint, per window every gradient's fingerprint, and the worlds the tape dropped or found diverged (the
            Tape opts out of refusing them, so every world's record stays comparable: on_adjoint_flag="drop_world", allow_diverged)
  The cases: one body per kernel shape (M290C-SRC, nv 23; M356C-SRC, nv 37; M416C-SRC, nv 77), a Geyer-law body on its own contact
  floor (G356-SRC, the build without a solver suffix) and a rigid-tendon body (M290R-SRC), untaped and taped; and the contact and
  solver variants untaped (M290C-SRC's three other floors, G356-SRC's ramped floor with the 6-iteration, 1e-12 solver).
cpu: the CPU engine (engine/cpu14.py, core/cpu_engine) and the CPU law (engine/soft14.py) for each case's build: the CPU engine 8
  worlds, 20 control steps from an equilibrated keyframe, float32 and float64; the CPU law 4 worlds, 20 substeps from the keyframe with
  seeded velocities and joint torques; every output compared bit for bit.
builds: the extensions the gpu check loads and the host CPU law library its taped runs load (engine14.tape_layout), built for both
  trees (on a CPU node with the GPU's architecture in TORCH_CUDA_ARCH_LIST), each tree's extensions in its own extension folder (ext_dir: torch writes a build's absolute paths into its build file, so trees sharing a folder
  would rebuild each other's builds); `gpu --no-build` then refuses to start if any of them is missing or out of date, so a GPU job
  never compiles. The two trees' builds are separate compiles of their sources.
plant-tree: writes a copy of this tree's package with one constant changed in one variant (IMPRATIO in M290C-SRC's rhlsdef floor's x14
  header, a constant the contact rows read on the device), the check's own test: tests/bitwise_tokens.py, tests/bitwise_sass.py and
  `gpu` must find it in that variant and nowhere else.

    python tests/bitwise_wide.py gpu --tree BASE [--cases NAME,...] [--quick] [--worlds N] [--steps T] [--no-build]   (a CUDA GPU)
    python tests/bitwise_wide.py cpu --tree BASE [--cases NAME,...] [--quick]
    python tests/bitwise_wide.py builds --tree BASE [--cases NAME,...] [--workers N]
    python tests/bitwise_wide.py plant-tree --out DIR
--this TREE runs another tree against BASE (default: this checkout). Each rollout runs in its own process of its tree. Exit 0 when
every compared output is equal, 1 otherwise. --quick: 64 worlds and a few steps, to check the harness, not a result. gpu --worlds N and
--steps T set the rollouts' worlds and the untaped control steps (a smaller card, or one slow in float64); each case prints its runs'
times and torch's peak reserved memory.
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
DTYPES = ("f32", "f64")
# name: (body, model option floor or None, the kinds run)
CASES = {
    "M290C-SRC": ("M290C-SRC", None, ("untaped", "taped")),
    "M290R-SRC": ("M290R-SRC", None, ("untaped", "taped")),
    "M356C-SRC": ("M356C-SRC", None, ("untaped", "taped")),
    "M416C-SRC": ("M416C-SRC", None, ("untaped", "taped")),
    "G356-SRC": ("G356-SRC", None, ("untaped", "taped")),
    "M290C-SRC@rhlsdef_n6t12": ("M290C-SRC", "rhlsdef_n6t12", ("untaped",)),
    "M290C-SRC@rhlsmjd_n6t12": ("M290C-SRC", "rhlsmjd_n6t12", ("untaped",)),
    "M290C-SRC@rhlsd05_n6t12": ("M290C-SRC", "rhlsd05_n6t12", ("untaped",)),
    "G356-SRC@rampsb3l_n6t12": ("G356-SRC", "rampsb3l_n6t12", ("untaped",)),
}
FULL = dict(n=4096, t=300, windows=6, horizon=16, cpu_n=8, cpu_t=20, law_n=4, law_t=20)
QUICK = dict(n=64, t=8, windows=2, horizon=4, cpu_n=2, cpu_t=2, law_n=1, law_t=3)
SEED = 1211
# the plant: one constant in one variant (the check's own test)
PLANT_FILE = "diffneusim/core/soft/gpu/generated/x14_soft_8989b60e4486_mmfloor_rhlsdef_n6t12.cuh"
PLANT_FROM, PLANT_TO = b"constexpr double IMPRATIO = 1.0;\n", b"constexpr double IMPRATIO = 1.0000001;\n"

ROLLOUTS = r'''
import json, os, sys, time
sys.path.insert(0, {tree!r})
import numpy as np, torch
import diffneusim as dn
from diffneusim.model import write_model
CASE = json.loads({case!r})
P = json.loads({params!r})
model = write_model(os.path.join({work!r}, "model.dnmodel"), CASE["body"], {{"floor": CASE["floor"]}} if CASE["floor"] else {{}})
m = dn.Model.load(model)
q0n = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
res, meta = {{}}, dict(build=m.build, law=m.law, gpu=torch.cuda.get_device_name(0), torch=torch.__version__)


def untaped(dtype, key):
    iv = torch.int32 if dtype == torch.float32 else torch.int64
    fpr = lambda x: x.detach().contiguous().view(iv).to(torch.int64).sum(1)
    n, T = P["n"], P["t"]
    d = dn.Data(m, n=n, dtype=dtype)
    dn.reset(m, d, torch.tensor(q0n, dtype=dtype, device="cuda").expand(n, -1).contiguous())
    g = torch.Generator(device="cuda").manual_seed(P["seed"])
    fp = torch.zeros(T, n, 6, dtype=torch.int64, device="cuda")
    for k in range(T):
        u = 0.3 * torch.rand(n, m.nmus, generator=g, dtype=dtype, device="cuda")
        _, flags = dn.step(m, d, u, allow_diverged=True)
        for j, x in enumerate((d.q, d.v, d.lce, d.act, d.warm)):
            fp[k, :, j] = fpr(x)
        fp[k, :, 5] = flags.to(torch.int64)
    res[key + "_fp"] = fp.cpu().numpy()
    meta[key] = dict(diverged=list(d.diverged))


def taped(dtype, key):
    iv = torch.int32 if dtype == torch.float32 else torch.int64
    fpr = lambda x: x.detach().contiguous().view(iv).to(torch.int64).sum(1)
    n, W, H = P["n"], P["windows"], P["horizon"]
    d = dn.Data(m, n=n, dtype=dtype)
    dn.reset(m, d, torch.tensor(q0n, dtype=dtype, device="cuda").expand(n, -1).contiguous())
    g = torch.Generator(device="cuda").manual_seed(P["seed"])
    gc = torch.Generator(device="cuda").manual_seed(P["seed"] + 1)
    tape = dn.Tape(m, d, horizon=H, allow_diverged=True, on_adjoint_flag="drop_world", max_dropped=n * W)
    fpf = torch.zeros(W * H, n, 5, dtype=torch.int64, device="cuda")
    fpg = torch.zeros(W, n, 4 + H, dtype=torch.int64, device="cuda")
    state = [d.q.clone(), d.v.clone(), d.lce.clone(), d.act.clone()]
    w = d.warm.clone()
    for win in range(W):
        tape.reset()
        ins = [x.clone().requires_grad_(True) for x in state]
        us = [(0.3 * torch.rand(n, m.nmus, generator=g, dtype=dtype, device="cuda")).requires_grad_(True) for _ in range(H)]
        C = [torch.randn(n, x.shape[1], generator=gc, dtype=dtype, device="cuda") for x in state]
        x, ww = list(ins), w
        for t in range(H):
            q, v, l, a, ww = dn.diff.step(m, tape, x[0], x[1], x[2], x[3], us[t], ww)
            x = [q, v, l, a]
            for j, y in enumerate(x + [ww]):
                fpf[win * H + t, :, j] = fpr(y)
        J = sum((y * c).sum() for y, c in zip(x, C))
        gr = torch.autograd.grad(J, ins + us)
        for j, y in enumerate(gr):
            fpg[win, :, j] = fpr(y)
        state, w = [y.detach() for y in x], ww.detach()
    tape.reset()
    res[key + "_fpf"], res[key + "_fpg"] = fpf.cpu().numpy(), fpg.cpu().numpy()
    meta[key] = dict(dropped=[[int(r["window"]), int(r["world"]), int(r["reason"])] for r in tape.dropped],
                     diverged=[str(x) for x in tape.window.diverged])


for kind in CASE["kinds"]:
    for name, dtype in (("f32", torch.float32), ("f64", torch.float64)):
        t0 = time.time()
        {{"untaped": untaped, "taped": taped}}[kind](dtype, f"{{kind}}_{{name}}")
        torch.cuda.synchronize()
        meta[f"{{kind}}_{{name}}"]["seconds"] = round(time.time() - t0, 1)
        print(f"{{time.strftime('%H:%M:%S')}} {{CASE['name']}} {{kind}} {{name}}: {{time.time() - t0:.1f}} s", file=sys.stderr, flush=True)
meta["peak_mib"] = torch.cuda.max_memory_reserved() // 2 ** 20   # torch's reserved memory at its peak (the CUDA context not counted)
np.savez({out!r}, meta=json.dumps(meta), **res)
'''

CPU = r'''
import json, os, sys
sys.path.insert(0, {tree!r})
import numpy as np, torch
import diffneusim as dn
from diffneusim.model import write_model
CASE = json.loads({case!r})
P = json.loads({params!r})
model = write_model(os.path.join({work!r}, "model.dnmodel"), CASE["body"], {{"floor": CASE["floor"]}} if CASE["floor"] else {{}})
m = dn.Model.load(model)
from diffneusim.engine import cpu14, cpu_lib, soft14
from diffneusim.model import read_case
out = {{}}
q0 = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
lib = cpu_lib.build(m.build, flags=["-DD16_X14_MILLARD"] if m.law == "millard" else [], no_varinit=True)
lopt = np.asarray(read_case(m.case_dir)["lopt"], np.float64)
for name, dt in (("f32", torch.float32), ("f64", torch.float64)):
    n, T = P["cpu_n"], P["cpu_t"]
    e = cpu14.CpuEngine14(n, dt, str(m.case_dir), lib)
    rng = np.random.default_rng(P["seed"])
    q = torch.tensor(np.tile(q0, (n, 1)), dtype=dt)
    v, w = torch.zeros(n, m.nv, dtype=dt), torch.zeros(n, m.nv, dtype=dt)
    a = torch.full((n, m.nmus), 0.05, dtype=dt)
    with torch.no_grad():
        l = e.equil_lce(q, torch.tensor(np.tile(lopt, (n, 1)), dtype=dt), a, torch.ones(n, dtype=torch.bool))
        rec = [l.numpy().copy()]
        for k in range(T):
            u = torch.tensor(0.3 * rng.random((n, m.nmus)), dtype=dt)
            o = e.control_step(q, v, w, l, a, u)
            q, v, w, l, a = o["qpos"], o["qvel"], o["warm"], o["lce"], o["a"]
            rec += [x.numpy().copy() for x in (q, v, w, l, a)] + [o["flags"].numpy().copy()]
    out["engine_" + name] = rec
s = soft14.Soft14(m.law_path)
rng = np.random.default_rng(P["seed"] + 1)
law = []
for k in range(P["law_n"]):
    q, v, w = q0.astype(np.float64), 0.5 * rng.standard_normal(m.nv), np.zeros(m.nv)
    for t in range(P["law_t"]):
        q, v, w, st = s.substep(q, v, w, tau=5.0 * rng.standard_normal(m.nv))
        law += [q.copy(), v.copy(), w.copy(), st.copy()]
out["law"] = law
np.savez({out_path!r}, **{{k: np.array([x.tobytes() for x in v], dtype=object) for k, v in out.items()}},
         meta=json.dumps(dict(build=m.build, law=m.law, lib=str(lib))))
'''

BUILD = r'''
import json, os, sys
sys.path.insert(0, {tree!r})
import diffneusim as dn
from diffneusim.model import write_model
CASE = json.loads({case!r})
model = write_model(os.path.join({work!r}, "model.dnmodel"), CASE["body"], {{"floor": CASE["floor"]}} if CASE["floor"] else {{}})
m = dn.Model.load(model)
from diffneusim.engine import engine14 as E
e = E.load_ext(fmad=CASE["dtype"] == "f32", millard=m.law == "millard")
from diffneusim.engine import soft14
lib = soft14.build()   # the host CPU law library: the taped run's tape_layout loads it, so a GPU job must not build it either
print("BUILT " + json.dumps(dict(build=m.build, dtype=CASE["dtype"], so=e.__file__, lib=str(lib))), flush=True)
'''


def ext_dir(tree):
    """the tree's own torch extension folder: TORCH_EXTENSIONS_DIR (or torch's default root) / <tree name>_<hash of its path>. torch
    writes a build's absolute source and include paths into its build file, so two trees sharing one folder would rebuild each other's
    builds on every load"""
    import hashlib
    root = os.environ.get("TORCH_EXTENSIONS_DIR") or str(pathlib.Path.home() / ".cache" / "torch_extensions")
    t = pathlib.Path(tree).resolve()
    return str(pathlib.Path(root) / f"bitwise_{t.name}_{hashlib.sha256(str(t).encode()).hexdigest()[:8]}")


def tree_env(tree, env=None):
    """the environment of a process of tree: its own extension folder"""
    return dict(env if env is not None else os.environ, TORCH_EXTENSIONS_DIR=ext_dir(tree))


def _py(template, what, env=None, live=False, **kw):
    """run template (formatted with kw and work, a fresh folder that is also the working directory) in a new process -> its stdout.
    live: the process's stderr goes to this process's stderr as it is written (progress lines), not into the failure message"""
    with tempfile.TemporaryDirectory() as work:
        r = subprocess.run([sys.executable, "-c", template.format(work=work, **kw)], stdout=subprocess.PIPE,
                           stderr=None if live else subprocess.PIPE, text=True, cwd=work, env=env)
    assert r.returncode == 0, f"{what} failed (rc {r.returncode}):\n{r.stdout[-2000:]}{'' if live else r.stderr[-4000:]}"
    return r.stdout


def case_json(name, dtype=None):
    body, floor, _ = CASES[name]
    return json.dumps(dict(name=name, body=body, floor=floor, dtype=dtype))


def rollouts(tree, name, params, outdir):
    """one process of tree runs every kind of the case in float32 and float64 -> the npz path (in outdir, named by the side and case)"""
    out = pathlib.Path(outdir) / f"{name.replace('@', '_')}.npz"
    body, floor, kinds = CASES[name]
    _py(ROLLOUTS, f"the rollouts of {name} in {tree}", tree_env(tree), live=True, tree=str(tree),
        case=json.dumps(dict(name=name, body=body, floor=floor, kinds=list(kinds))), params=json.dumps(dict(params, seed=SEED)), out=str(out))
    return out


def first_world_diff(a, b):
    """(a, b) [steps, worlds, k] -> (the first differing step, 1-based, or None; the number of differing worlds)"""
    import numpy as np
    assert a.shape == b.shape, (a.shape, b.shape)
    diff = (a != b).any(2)
    if not diff.any():
        return None, 0
    return int(np.argmax(diff.any(1))) + 1, int(diff.any(0).sum())


def gpu(base, this, names, params, no_build):
    """this tree's rollouts against base's -> failures (empty: every output equal)"""
    import numpy as np
    bad = []
    if no_build:
        missing = unbuilt([this, base], names)
        assert not missing, "extensions not built (run `builds` on a CPU node first):\n" + "\n".join(missing)
    with tempfile.TemporaryDirectory() as td:
        for side in ("base", "this"):
            (pathlib.Path(td) / side).mkdir()
        for name in names:
            zb = np.load(rollouts(base, name, params, pathlib.Path(td) / "base"))
            zt = np.load(rollouts(this, name, params, pathlib.Path(td) / "this"))
            mb, mt = json.loads(str(zb["meta"])), json.loads(str(zt["meta"]))
            assert mb["build"] == mt["build"], (mb["build"], mt["build"])
            runs = [f"{kind}_{dt}" for kind in CASES[name][2] for dt in DTYPES]
            print(f"case {name} on {mt['gpu']}: " + ", ".join(f"{r} {mb[r]['seconds']} s / {mt[r]['seconds']} s" for r in runs)
                  + f" (base / this); peak reserved {mb['peak_mib']} / {mt['peak_mib']} MiB", flush=True)
            for kind in CASES[name][2]:
                for dt in DTYPES:
                    key = f"{kind}_{dt}"
                    if kind == "untaped":
                        fb, ft = zb[key + "_fp"], zt[key + "_fp"]
                        k, nw = first_world_diff(fb, ft)
                        held = int(((ft[:, :, 5] & 1) != 0).any(0).sum())
                        msg = (f"{name} untaped {dt} ({mt['build']}, {mt['law']}, {ft.shape[1]} worlds x {ft.shape[0]} steps): "
                               + ("equal" if k is None else f"{nw} worlds differ from step {k}") + f"; {held} worlds held for overflow, "
                               f"{sum(mt[key]['diverged'])} diverged world-steps")
                        if mb[key]["diverged"] != mt[key]["diverged"]:
                            k = k or 1
                            msg += f"; diverged counts differ: base {mb[key]['diverged']}, this {mt[key]['diverged']}"
                    else:
                        k, nw = first_world_diff(zb[key + "_fpf"], zt[key + "_fpf"])
                        kg, nwg = first_world_diff(zb[key + "_fpg"], zt[key + "_fpg"])
                        nwin, nst = zt[key + "_fpg"].shape[0], zt[key + "_fpf"].shape[0]
                        msg = (f"{name} taped {dt} ({mt['build']}, {mt['law']}, {zt[key + '_fpf'].shape[1]} worlds x {nwin} windows of "
                               f"{nst // nwin}): forward " + ("equal" if k is None else f"{nw} worlds differ from step {k}")
                               + "; gradients " + ("equal" if kg is None else f"{nwg} worlds differ from window {kg}")
                               + f"; {len(mt[key]['dropped'])} dropped, {len(mt[key]['diverged'])} diverged records")
                        if mb[key]["dropped"] != mt[key]["dropped"] or mb[key]["diverged"] != mt[key]["diverged"]:
                            k = k or 1
                            msg += "; the dropped or diverged records differ"
                        k = k or kg
                    print(("equal   " if k is None else "DIFFERS ") + msg, flush=True)
                    if k is not None:
                        bad.append(msg)
    return bad


def unbuilt(trees, names):
    """the extensions the gpu check would load that are missing or out of date in TORCH_EXTENSIONS_DIR, as strings"""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import bitwise_builds as BB
    assert os.environ.get("TORCH_EXTENSIONS_DIR"), "--no-build needs TORCH_EXTENSIONS_DIR set to the folder the builds were made in"
    import torch
    import torch.utils.cpp_extension as TC
    assert torch.__version__.startswith("2.11."), f"torch {torch.__version__}: the build file is rewritten with torch 2.11's private functions"
    out = []
    for tree in trees:
        ext = ext_dir(tree)
        bbs = BB.body_builds(tree)
        cfgs = []
        for name in names:
            body, floor, _ = CASES[name]
            build = next(b for bb, b, f, _, _ in bbs if bb == body and f == floor)
            cfgs += [dict(label=f"{name}/{dt}", unit="engine", body=body, build=build, floor=floor, variant="default", option={},
                          fmad=dt == "f32") for dt in DTYPES]
        recs = BB.capture_all(tree, cfgs)   # (in parallel: the GPU sits idle meanwhile)
        for c in cfgs:
            rec = recs[c["label"]]
            d = pathlib.Path(ext) / rec["name"]
            if not (d / f"{rec['name']}.so").is_file():
                out.append(f"{tree} {c['label']}: {d / (rec['name'] + '.so')} missing")
                continue
            r = subprocess.run(["ninja", "-C", str(d), "-n"], capture_output=True, text=True)
            if r.returncode != 0 or "no work to do" not in r.stdout:
                out.append(f"{tree} {c['label']}: {rec['name']} is out of date: {r.stdout[-300:]}{r.stderr[-300:]}")
                continue
            # torch rewrites the build file at load: one that would differ here (another CUDA home, architecture list or path) would
            # make it rebuild, so the file it would write is compared with the one the build left
            with tempfile.TemporaryDirectory() as td:
                # as torch's load writes it (torch 2.11's _write_ninja_file_and_build_library: its link flags, then the file)
                ld = TC._prepare_ldflags([], True, False, False, False)
                TC._write_ninja_file_to_build_library(os.path.join(td, "build.ninja"), rec["name"], [rec["source"]], rec["cflags"],
                                                      rec["cuda_flags"], [], ld, rec["includes"], True, False, False)
                if pathlib.Path(td, "build.ninja").read_text() != (d / "build.ninja").read_text():
                    out.append(f"{tree} {c['label']}: {rec['name']}'s build file differs from the one this process would write "
                               f"(TORCH_CUDA_ARCH_LIST, CUDA_HOME or a path): torch would rebuild it")
    return out


def builds(base, this, names, workers=1):
    """build every extension the gpu check loads and the CPU law library its taped runs load, for both trees, each tree's extensions in
    its own extension folder, workers at a time"""
    from concurrent.futures import ThreadPoolExecutor
    assert os.environ.get("TORCH_CUDA_ARCH_LIST"), "set TORCH_CUDA_ARCH_LIST to the GPU's architecture (as torch picks it there, e.g. 8.0+PTX)"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")

    def one(job):
        tree, name, dt = job
        line = [x for x in _py(BUILD, f"the build of {name} {dt} in {tree}", tree_env(tree, env), tree=str(tree), case=case_json(name, dt)).splitlines()
                if x.startswith("BUILT ")]
        print(f"built {tree} {name} {dt}: {line[-1][6:]}", flush=True)
    with ThreadPoolExecutor(workers) as ex:   # each tree builds in its own extension folder (ext_dir)
        list(ex.map(one, [(tree, n, dt) for tree in (this, base) for n in names for dt in DTYPES]))


def cpu(base, this, names, params):
    """the CPU engine's and the CPU law's outputs of this against base's -> failures"""
    import numpy as np
    bad, seen = [], set()
    with tempfile.TemporaryDirectory() as td:
        for name in names:
            body, floor, _ = CASES[name]
            res = {}
            for side, tree in (("base", base), ("this", this)):
                out = pathlib.Path(td) / f"{side}_{name.replace('@', '_')}.npz"
                _py(CPU, f"the CPU rollouts of {name} in {tree}", tree=str(tree), case=case_json(name), params=json.dumps(dict(params, seed=SEED)),
                    out_path=str(out))
                res[side] = np.load(out, allow_pickle=True)
            meta = json.loads(str(res["this"]["meta"]))
            if (meta["build"], meta["law"]) in seen:   # (a build tag runs a Millard and a Geyer body alike: each its own CPU engine)
                continue
            seen.add((meta["build"], meta["law"]))
            for k in ("engine_f32", "engine_f64", "law"):
                a, b = res["base"][k], res["this"][k]
                i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), None if len(a) == len(b) else min(len(a), len(b)))
                what = {"engine_f32": "CPU engine f32", "engine_f64": "CPU engine f64", "law": "CPU law"}[k]
                msg = f"{name} {what} ({meta['build']}, {len(b)} arrays): " + ("equal" if i is None else f"differs from array {i}")
                print(("equal   " if i is None else "DIFFERS ") + msg, flush=True)
                if i is not None:
                    bad.append(msg)
    return bad


def plant_tree(out, tree=ROOT):
    """a copy of tree's package (and tests) with the plant: one constant changed in one variant"""
    out = pathlib.Path(out).resolve()
    assert not out.exists(), f"{out} exists"
    src = (pathlib.Path(tree) / PLANT_FILE).read_bytes()
    assert src.count(PLANT_FROM) == 1, f"{PLANT_FILE}: the constant the plant changes is not there"
    for d in ("diffneusim", "tests"):
        shutil.copytree(pathlib.Path(tree) / d, out / d, ignore=shutil.ignore_patterns("__pycache__"))
    (out / PLANT_FILE).write_bytes(src.replace(PLANT_FROM, PLANT_TO))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("gpu", "cpu", "builds", "plant-tree"))
    ap.add_argument("--tree", help="the base tree (a checkout of the change's base)")
    ap.add_argument("--this", default=str(ROOT), help="the tree under test (default: this checkout)")
    ap.add_argument("--cases", help="comma-separated case names (default: all): " + ", ".join(CASES))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--worlds", type=int, help="gpu: the rollouts' worlds in place of the default's (a card with less memory or time)")
    ap.add_argument("--steps", type=int, help="gpu: the untaped rollouts' control steps in place of the default's")
    ap.add_argument("--no-build", action="store_true", help="gpu: refuse to start unless every extension is built and up to date")
    ap.add_argument("--out", help="plant-tree: the folder to write")
    ap.add_argument("--workers", type=int, default=1, help="builds: how many extensions to build at once")
    a = ap.parse_args()
    if a.cmd == "plant-tree":
        assert a.out, "plant-tree needs --out"
        print("PLANT_TREE", plant_tree(a.out), flush=True)
        return
    assert a.tree, f"{a.cmd} needs --tree BASE"
    base, this = pathlib.Path(a.tree).resolve(), pathlib.Path(a.this).resolve()
    assert base != this, "the base must be another checkout"
    names = a.cases.split(",") if a.cases else list(CASES)
    assert all(n in CASES for n in names), f"unknown case in {names}; the cases: {list(CASES)}"
    params = dict(QUICK if a.quick else FULL)
    assert a.cmd == "gpu" or (a.worlds is None and a.steps is None), "--worlds and --steps are the gpu check's"
    if a.worlds is not None:
        assert a.worlds > 0, a.worlds
        params["n"] = a.worlds
    if a.steps is not None:
        assert a.steps > 0, a.steps
        params["t"] = a.steps
    if a.cmd == "builds":
        builds(base, this, names, a.workers)
        print("BUILDS_DONE", flush=True)
        return
    bad = gpu(base, this, names, params, a.no_build) if a.cmd == "gpu" else cpu(base, this, names, params)
    for b in bad:
        print("  " + b)
    tag = "BITWISE_WIDE_GPU" if a.cmd == "gpu" else "BITWISE_WIDE_CPU"
    print(f"{tag}_OK" if not bad else f"{tag}_DIFFERS: {len(bad)}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
