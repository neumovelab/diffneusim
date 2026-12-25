"""The default build's bit-for-bit check, for every change to the engine (its CUDA, C++ or Python sources, its flags or its build): a
change that is not meant to change results (a speed change, a refactor, an option that is off, code that only another build runs) must
leave the default build's results equal, bit for bit, to the previous release's.

Why a rollout and not the kernels' machine code: an intended speed change rewrites a kernel's SASS while every result stays the same,
so a SASS comparison would refuse those, and SASS moves with the compiler. A rollout tests the results themselves, and this one is long
and wide enough to see a rare rounding change: one such change (a never-taken branch added to the collision dispatch, which made nvcc
fuse one more float32 multiply-add in k_pre14) first moved a single world of 4,096 at control step 141, so a check of 256 worlds and
60 control steps passed it.

The rollout: M356C-SRC, 4,096 worlds from its standing keyframe, 300 untaped control steps at excitations drawn per step (uniform in
[0, 0.3]) from one seeded CUDA generator; per step and per world a fingerprint of the state (q, v, lce, act and warm, each viewed as
integers and summed: a changed bit changes it). It runs in float32 and in float64. The reference is the previous release (1.1.1) on the
same card and toolchain (the card's SASS and the compiler set the bits): one sha256 per step of the per-world fingerprints, in
tests/data/bitwise/<card and toolchain>.json. The larger contact capacities (a model's option nconmax / njmax at 128/511 and 192/831)
are builds of their own, and each must equal the default build's rollout world by world, the worlds the default's capacity held
(overflowed, its state kept) left out.

The objects build (a model whose objects pair with the body builds its own) has no stored reference: `objects --tree BASE` compares
this tree's rollout of a scene with an object against BASE's (a checkout of the change's base), world by world, in float32 and
float64, the worlds either rollout held left out. The scene: M356C-SRC with a sphere whose floor and body pairs have the impact law at round values
(tests/test_objects_impact_coupled_gpu.py's), 4,096 worlds from the standing keyframe, each sphere thrown at the body from 0.4 to 0.7 m
away (seeded draws), the excitations drawn as the default rollout's.

    python tests/bitwise.py check                     this tree against this card's reference, and the capacities (exit 1 on a difference)
    python tests/bitwise.py plant                     the check's own test: a planted fault must fail it (exit 0 when it does)
    python tests/bitwise.py reference --tree TREE     write this card's reference from TREE, a checkout of the previous release
    python tests/bitwise.py objects --tree BASE       the objects build's rollout against BASE's, world by world (exit 1 on a difference)

Each rollout runs in its own process (the engine holds one body's build per process); the builds are the engine's own, cached as usual.
tests/test_bitwise_gpu.py runs check and plant.
"""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REFS = ROOT / "tests" / "data" / "bitwise"
BODY, N, T, SEED = "M356C-SRC", 4096, 300, 1208
DTYPES = ("f32", "f64")
CAPACITIES = ((128, 511), (192, 831))
# the planted fault: the collision dispatch's sphere-ellipsoid branch compiled into the build without objects again, as it was before
# its guard (the change that moved float32 results at step 141)
PLANT_FILE = "diffneusim/core/soft/x14/collide14.h"
PLANT_GUARD = b"#if defined(D16_X14_OBJ) || !defined(__CUDA_ARCH__)\n"
PLANT_END = b"#endif\n"

ROLLOUT = r'''
import json, sys
sys.path.insert(0, {tree!r})
import numpy as np, torch
import diffneusim as dn
dtype = {{"f32": torch.float32, "f64": torch.float64}}[{dtype!r}]
m = dn.Model.load({body!r})
d = dn.Data(m, n={n}, dtype=dtype)
q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=dtype, device="cuda")
dn.reset(m, d, q0.expand({n}, -1).contiguous())
g = torch.Generator(device="cuda").manual_seed({seed})
iv = torch.int32 if dtype == torch.float32 else torch.int64
fp = torch.zeros({t}, {n}, 5, dtype=torch.int64, device="cuda")
held = torch.zeros({t}, {n}, dtype=torch.bool, device="cuda")
for k in range({t}):
    u = 0.3 * torch.rand({n}, m.nmus, generator=g, dtype=dtype, device="cuda")
    _, flags = dn.step(m, d, u)
    held[k] = (flags & 1) != 0                     # bit 0: a substep overflowed the contact capacity, the world's state held
    for j, x in enumerate((d.q, d.v, d.lce, d.act, d.warm)):
        fp[k, :, j] = x.contiguous().view(iv).to(torch.int64).sum(1)
p = torch.cuda.get_device_properties(0)
meta = dict(gpu=torch.cuda.get_device_name(0), sm=f"{{p.major}}{{p.minor}}", torch=torch.__version__)
np.savez({out!r}, fp=fp.cpu().numpy(), held=held.cpu().numpy(), meta=json.dumps(meta))
'''

# the objects rollout (objects --tree BASE): the sphere and its pairs, the throw's ranges
OBJ_PAIR = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
                impact=dict(speed=0.5, restitution=0.6, friction=0.7), margin=0.002)
OBJ_ROLLOUT = r'''
import json, sys
sys.path.insert(0, {tree!r})
import numpy as np, torch
import diffneusim as dn
from diffneusim.model import body_path
from diffneusim.objects import Object, write_model
dtype = {{"f32": torch.float32, "f64": torch.float64}}[{dtype!r}]
pair = json.loads({pair!r})
m = dn.Model.load(write_model({model!r}, {body!r}, [Object.sphere("ball0", radius=0.1, mass=1.0, inertia="shell")],
                              [dict(object="ball0", with_=w, **pair) for w in ("floor", "body")]))
assert m.nq_body + 7 == m.nq, (m.nq_body, m.nq)
d = dn.Data(m, n={n}, dtype=dtype)
assert d.coupling, "the scene's sphere does not pair with the body"
p = body_path({body!r})
q0 = np.loadtxt(p.with_name(p.stem + "_qk.txt"))
rng = np.random.default_rng({seed})
ang = rng.uniform(0.0, 2.0 * np.pi, {n})
r = rng.uniform(0.4, 0.7, {n})
pos = np.stack([q0[0] + r * np.cos(ang), q0[1] + r * np.sin(ang), rng.uniform(0.12, 1.5, {n})], 1)
lin = np.stack([-np.cos(ang), -np.sin(ang), np.zeros({n})], 1) * rng.uniform(1.0, 5.0, ({n}, 1))
lin[:, 2] = rng.uniform(-1.0, 1.0, {n})
spin = rng.normal(0.0, 5.0, ({n}, 3))
T_ = lambda x: torch.tensor(x, dtype=dtype, device="cuda")
dn.reset(m, d, T_(q0).expand({n}, -1).contiguous(), objects={{"ball0": dict(pos=T_(pos), linvel=T_(lin), angvel=T_(spin))}})
g = torch.Generator(device="cuda").manual_seed({seed})
iv = torch.int32 if dtype == torch.float32 else torch.int64
fp = torch.zeros({t}, {n}, 5, dtype=torch.int64, device="cuda")
held = torch.zeros({t}, {n}, dtype=torch.bool, device="cuda")
coupled = torch.zeros({n}, dtype=torch.bool, device="cuda")
for k in range({t}):
    u = 0.3 * torch.rand({n}, m.nmus, generator=g, dtype=dtype, device="cuda")
    _, flags = dn.step(m, d, u, allow_diverged=True)
    held[k] = (flags & 1) != 0
    coupled |= (d.object_coupled != 0).any(0)
    for j, x in enumerate((d.q, d.v, d.lce, d.act, d.warm)):
        fp[k, :, j] = x.contiguous().view(iv).to(torch.int64).sum(1)
p_ = torch.cuda.get_device_properties(0)
meta = dict(gpu=torch.cuda.get_device_name(0), sm=f"{{p_.major}}{{p_.minor}}", torch=torch.__version__, coupled=int(coupled.sum()))
np.savez({out!r}, fp=fp.cpu().numpy(), held=held.cpu().numpy(), meta=json.dumps(meta))
'''


def nvcc_version():
    """the release of the nvcc torch's extensions build with (e.g. V12.8.93)"""
    from torch.utils.cpp_extension import CUDA_HOME
    r = subprocess.run([str(pathlib.Path(CUDA_HOME) / "bin" / "nvcc"), "--version"], capture_output=True, text=True, check=True)
    return next(x for x in r.stdout.splitlines() if "release" in x).split(",")[-1].strip()


def rollout(tree, dtype, workdir, option=None):
    """the rollout of tree (a checkout's root, the diffneusim it imports) -> (fp [T, N, 5] int64, held [T, N] bool, meta), kept in
    workdir; with option, the rollout of a copy of the body's model with that option block (its own build)"""
    import numpy as np
    workdir = pathlib.Path(workdir)
    body = BODY
    tag = "default"
    if option:
        tag = "_".join(f"{k}{v}" for k, v in sorted(option.items()))
        code = (f"import sys; sys.path.insert(0, {str(tree)!r}); from diffneusim.model import write_model; "
                f"write_model({str(workdir / f'{BODY}_{tag}.dnmodel')!r}, {BODY!r}, {json.dumps(option)})")
        subprocess.run([sys.executable, "-c", code], check=True)
        body = str(workdir / f"{BODY}_{tag}.dnmodel")
    out = workdir / f"rollout_{pathlib.Path(tree).name}_{tag}_{dtype}.npz"
    code = ROLLOUT.format(tree=str(tree), body=body, dtype=dtype, out=str(out), n=N, t=T, seed=SEED)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=workdir)
    assert r.returncode == 0, f"the rollout of {tree} ({dtype}, {option or 'default'}) failed:\n{r.stderr[-4000:]}"
    z = np.load(out)
    meta = dict(json.loads(str(z["meta"])), nvcc=nvcc_version())
    return z["fp"], z["held"], meta


def obj_rollout(tree, dtype, workdir):
    """the objects rollout of tree -> (fp [T, N, 5] int64, held [T, N] bool, meta), kept in workdir under a name of tree's path"""
    import numpy as np
    workdir = pathlib.Path(workdir)
    tag = hashlib.sha256(str(pathlib.Path(tree).resolve()).encode()).hexdigest()[:8]
    out = workdir / f"objects_{tag}_{dtype}.npz"
    code = OBJ_ROLLOUT.format(tree=str(tree), body=BODY, dtype=dtype, out=str(out), n=N, t=T, seed=SEED, pair=json.dumps(OBJ_PAIR),
                              model=str(workdir / f"{BODY}_ball_{tag}.dnmodel"))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=workdir)
    assert r.returncode == 0, f"the objects rollout of {tree} ({dtype}) failed:\n{r.stderr[-4000:]}"
    z = np.load(out)
    return z["fp"], z["held"], dict(json.loads(str(z["meta"])), nvcc=nvcc_version())


def objects(workdir, base, tree=ROOT):
    """tree's objects rollouts against base's, world by world, the worlds either held left out -> the failures (empty: bit for bit)"""
    bad = []
    for dt in DTYPES:
        fa, ha, ma = obj_rollout(tree, dt, workdir)
        fb, hb, mb = obj_rollout(base, dt, workdir)
        leave = ha.any(0) | hb.any(0)
        k, worlds = compare_worlds(fa, fb, leave)
        print(f"objects {dt}: " + ("equal to the base world by world" if k is None else f"{len(worlds)} worlds differ from step {k}") +
              f" ({ma['coupled']} worlds coupled to the body at some step; held and left out: {int(ha.any(0).sum())} here, "
              f"{int(hb.any(0).sum())} in the base, {int(leave.sum())} in all)", flush=True)
        if k is not None:
            bad.append(f"the objects build's {dt} rollout differs from the base's in {len(worlds)} worlds from step {k}")
    return bad


def digest(fp):
    """one sha256 per step of the per-world fingerprints"""
    return [hashlib.sha256(fp[k].tobytes()).hexdigest() for k in range(fp.shape[0])]


def reference_path(meta):
    s = f"{meta['gpu']}_sm{meta['sm']}_torch{meta['torch']}_nvcc{meta['nvcc']}".lower()
    return REFS / ("".join(c if c.isalnum() or c in ".-" else "_" for c in s) + ".json")


def first_step(got, want):
    """the first control step (1-based) whose digests differ, None when every step's are equal"""
    assert len(got) == len(want), (len(got), len(want))
    return next((k + 1 for k, (a, b) in enumerate(zip(got, want)) if a != b), None)


def compare_worlds(fp, ref, leave_out):
    """fp against ref ([T, N, 5] each) world by world, the worlds in leave_out ([N] bool) left out -> (the first differing step,
    1-based, or None; the worlds that differ)"""
    import numpy as np
    diff = (fp != ref).any(2)
    diff[:, leave_out] = False
    if not diff.any():
        return None, []
    return int(np.argmax(diff.any(1))) + 1, np.nonzero(diff.any(0))[0].tolist()


def load_reference(meta):
    p = reference_path(meta)
    assert p.is_file(), (f"no bit-for-bit reference for this card and toolchain ({p.name}): make it from a checkout of the previous "
                         f"release, `python tests/bitwise.py reference --tree <that checkout>`")
    ref = json.loads(p.read_bytes())
    m = ref["meta"]
    assert (m["body"], m["worlds"], m["steps"], m["seed"]) == (BODY, N, T, SEED), f"{p.name} was made for another rollout: {m}"
    return ref


def write_reference(tree, workdir):
    """the previous release's rollouts on this card -> tests/data/bitwise/<card and toolchain>.json"""
    rec = {}
    for dt in DTYPES:
        fp, held, meta = rollout(tree, dt, workdir)
        rec[dt] = digest(fp)
        rec[f"{dt}_held_worlds"] = int(held.any(0).sum())
    meta = dict(meta, body=BODY, worlds=N, steps=T, seed=SEED, arch_list=os.environ.get("TORCH_CUDA_ARCH_LIST", ""))
    p = reference_path(meta)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes((json.dumps(dict(meta=meta, **rec), indent=1) + "\n").encode())
    return p


def check(workdir, tree=ROOT, capacities=CAPACITIES):
    """tree's default rollouts against this card's reference, and each larger capacity's against the default's, world by world ->
    the failures (empty: bit for bit)"""
    bad, default = [], {}
    for dt in DTYPES:
        fp, held, meta = rollout(tree, dt, workdir)
        k = first_step(digest(fp), load_reference(meta)[dt])
        print(f"default {dt}: " + ("equal to the previous release at every step" if k is None else f"differs from step {k}"), flush=True)
        if k is not None:
            bad.append(f"the default build's {dt} rollout differs from the previous release's from control step {k}")
        default[dt] = fp, held.any(0)
    for nc, nr in capacities:
        for dt in DTYPES:
            fp, _, _ = rollout(tree, dt, workdir, option={"nconmax": nc, "njmax": nr})
            k, worlds = compare_worlds(fp, default[dt][0], default[dt][1])
            print(f"capacity {nc}/{nr} {dt}: " + ("equal to the default world by world" if k is None else
                  f"{len(worlds)} worlds differ from step {k}") + f" ({int(default[dt][1].sum())} worlds the default held left out)",
                  flush=True)
            if k is not None:
                bad.append(f"the {nc}/{nr} build's {dt} rollout differs from the default build's in {len(worlds)} worlds from step {k}")
    return bad


def plant_tree(tree=ROOT):
    """a copy of tree's package with the planted fault, at a path set by the file's content (its build is cached like any other):
    the collision dispatch's sphere-ellipsoid branch compiled into the default build again"""
    from diffneusim import _cache
    src = (pathlib.Path(tree) / PLANT_FILE).read_bytes()
    assert src.count(PLANT_GUARD) == 1, f"{PLANT_FILE}: the guard the plant removes is not there"
    dst = _cache.root() / "bitwise_plant" / hashlib.sha256(src).hexdigest()[:12]
    if not (dst / PLANT_FILE).is_file():
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(pathlib.Path(tree) / "diffneusim", tmp / "diffneusim", ignore=shutil.ignore_patterns("__pycache__"))
        i = src.index(PLANT_GUARD)
        j = src.index(PLANT_END, i)
        (tmp / PLANT_FILE).write_bytes(src[:i] + src[i + len(PLANT_GUARD):j] + src[j + len(PLANT_END):])
        os.replace(tmp, dst)
    return dst


def plant(workdir, tree=ROOT):
    """the check's own test: the planted fault's default float32 rollout against this card's reference -> the first differing step
    (None: the fault was not caught)"""
    fp, _, meta = rollout(plant_tree(tree), "f32", workdir)
    k = first_step(digest(fp), load_reference(meta)["f32"])
    print("planted fault: " + ("not caught, equal to the previous release" if k is None else f"differs from step {k}"), flush=True)
    return k


def main():
    cmd = sys.argv[1:] or ["check"]
    with tempfile.TemporaryDirectory() as w:
        if cmd == ["check"]:
            bad = check(w)
            print("BITWISE_OK" if not bad else "BITWISE_DIFFERS: " + "; ".join(bad), flush=True)
            sys.exit(1 if bad else 0)
        if cmd == ["plant"]:
            sys.exit(0 if plant(w) is not None else 1)
        if len(cmd) == 3 and cmd[:2] == ["reference", "--tree"]:
            print("wrote", write_reference(pathlib.Path(cmd[2]).resolve(), w), flush=True)
            return
        if len(cmd) == 3 and cmd[:2] == ["objects", "--tree"]:
            base = pathlib.Path(cmd[2]).resolve()
            assert base != ROOT.resolve(), "objects --tree: the base must be another checkout"
            bad = objects(w, base)
            print("BITWISE_OBJECTS_OK" if not bad else "BITWISE_OBJECTS_DIFFER: " + "; ".join(bad), flush=True)
            sys.exit(1 if bad else 0)
    raise SystemExit(f"{' '.join(cmd)}: check, plant, reference --tree TREE, or objects --tree BASE")


if __name__ == "__main__":
    main()
