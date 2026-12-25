"""The engine's compiled code: every shipped build and every option variant a model can select, each with the exact command its loader
compiles it with. The token and machine-code checks (tests/bitwise_tokens.py, tests/bitwise_sass.py) go over this list.

A configuration is captured in a process of the tree it belongs to, as a run sets it up (options and the body are per process): the
variant's model file is loaded (a copy of the body's .dnmodel with the variant's option block, or with a sphere coupled to the body for
the objects build), then the loader that would build the unit is called with its compile step replaced by a recorder, which prints the
loader's own arguments and ends the process. Nothing is compiled and no GPU is used.

The configurations (configs()):
  engine      bindings/soft14_engine_ext.cu for every body build (models/BODIES.toml: each body's tag and floors), float32 (contracting
              multiply-adds) and float64 (-fmad=false), under each option variant: the default; the contact capacities 128/511 and
              192/831 (nv <= 64); the hips' refsafe range law; a Newton cap; the fibre option (a Millard body whose muscle stage is
              single-class: core/soft/gpu/k_mus.cuh refuses it with the muscle split or two warps); 4 substeps of 2.5 ms; the
              activation option (b 0.1); the activation integrator option (the implicit exponential midpoint step); the
              objects build (a sphere coupled to the body; nv <= 64) and that build with the impact phase's cap option; the muscle stage
              with a world per lane (a Millard body of nv <= 64), alone and in the objects build
  sensors     bindings/sensor14_ext.cu for every body build of nv <= 64, float32 and float64
  objects     bindings/objects14_ext.cu (objects that touch only the floor), float32 and float64
  timer       bindings/timer_ext.cu
  g1          bindings/soft_engine_ext.cu, the G1's production (float32) and gate (float64) builds
  cpu_law     the CPU law (bindings/soft14_capi.cpp, engine/soft14.py) for every body build
  g1_cpu_law  the G1's CPU law (bindings/soft_capi.cpp, engine/soft_capi.py)
  cpu_engine  the CPU engine (core/cpu_engine/build.sh and x14_cpu.cpp, engine/cpu_lib.py) for every body build, built --no-varinit (a
              compiler before GCC 12 refuses the variable-initialization pattern; the option changes code generation, not tokens)

    python tests/bitwise_builds.py [TREE]      prints every configuration's label and command (TREE: a checkout; default this one)
"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]

# the option variants of the engine build: (label, the model's option block, which builds take it)
ENGINE_VARIANTS = (
    ("default", {}, "all"),
    ("cap128", {"nconmax": 128, "njmax": 511}, "nv<=64"),
    ("cap192", {"nconmax": 192, "njmax": 831}, "nv<=64"),
    ("refsafe", {"rom_knee": "refsafe"}, "all"),
    ("iter2", {"iterations": 2}, "all"),
    ("fibre", {"fibre_tolerance": 1e-5, "fibre_iterations": 20}, "millard-single"),   # k_mus.cuh refuses it with the muscle split
    ("substep4", {"timestep": 0.0025, "nsub": 4}, "all"),
    ("act", {"activation_smoothing": 0.1}, "all"),
    ("actint", {"activation_integrator": "implicit_exp_midpoint"}, "all"),
    ("objects", {}, "nv<=64"),
    ("objects_impact", {"impact_iterations": 2000}, "nv<=64"),
    ("lane_world", {"lane_world": True}, "millard-nv<=64"),
    ("objects_lane_world", {"lane_world": True}, "millard-nv<=64"),
)
# the sphere the objects builds couple to the body (its pairs with the floor and the body; the values only shape the build's scene)
OBJ_PAIR = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
                impact=dict(speed=0.5, restitution=0.6, friction=0.7), margin=0.002)

# the capture: run as `python -c` in a fresh process with TREE first on sys.path; prints one line "CAPTURED <json>" and exits 0
CAPTURE = r'''
import json, os, sys
sys.path.insert(0, {tree!r})
CFG = json.loads({cfg!r})
WORK = {work!r}

def done(**rec):
    print("CAPTURED " + json.dumps(rec), flush=True)
    os._exit(0)

def cuda_recorder(name, sources, extra_include_paths=(), extra_cuda_cflags=(), extra_cflags=(), **kw):
    done(kind="cuda", name=name, source=str(sources[0]), includes=[str(x) for x in extra_include_paths],
         cuda_flags=list(extra_cuda_cflags), cflags=list(extra_cflags))

import torch.utils.cpp_extension as TC
TC.load = cuda_recorder                      # (sensors.py calls torch's load directly)
import diffneusim.engine.ext_load as XL
XL.load = cuda_recorder                      # (every other extension goes through ext_load)
from diffneusim import _cache

def host_recorder(kind, name, sources, cmd):
    done(kind="host", name=name, cmd=[str(x) for x in cmd])
_cache.build_lib = host_recorder

import diffneusim as dn
from diffneusim.model import write_model, body_info
from diffneusim.objects import Object, write_model as write_objects_model
unit = CFG["unit"]
if unit in ("g1", "g1_cpu_law", "timer", "objects"):
    if unit == "g1":
        from diffneusim.engine import soft_engine
        soft_engine.load_ext(fmad=CFG["fmad"], init=False)
    elif unit == "g1_cpu_law":
        from diffneusim.engine import soft_capi
        soft_capi.build()
    elif unit == "timer":
        from diffneusim.engine import timer14
        timer14.load_ext()
    else:
        from diffneusim.engine import objects14_gpu
        objects14_gpu.load_ext(fmad=CFG["fmad"])
    raise SystemExit("the loader returned without compiling")
opt = dict(CFG["option"])
if CFG["floor"] is not None:
    opt["floor"] = CFG["floor"]
path = os.path.join(WORK, "model.dnmodel")
if unit == "engine" and CFG["variant"].startswith("objects"):
    write_objects_model(path, CFG["body"], [Object.sphere("ball0", radius=0.1, mass=1.0, inertia="shell")],
                        [dict(object="ball0", with_=w, **json.loads({pair!r})) for w in ("floor", "body")], option=opt or None)
else:
    write_model(path, CFG["body"], opt)
m = dn.Model.load(path)
assert m.build == CFG["build"], (m.build, CFG["build"])
if unit == "engine":
    from diffneusim.engine import engine14 as E
    E.load_ext(fmad=CFG["fmad"], millard=m.law == "millard", objects=len(m.objects) if m.objects else None)
elif unit == "sensors":
    from diffneusim import sensors
    sensors.load_ext(fmad=CFG["fmad"])
elif unit == "cpu_law":
    from diffneusim.engine import soft14
    soft14.build()
elif unit == "cpu_engine":
    from diffneusim.engine import cpu_lib
    class Recorder:
        def run(self, args, **kw):
            done(kind="cpu_engine", cmd=[str(x) for x in args])
    cpu_lib.subprocess = Recorder()
    cpu_lib.build(m.build, flags=["-DD16_X14_MILLARD"] if m.law == "millard" else [], no_varinit=True)
raise SystemExit("the loader returned without compiling (a cached build?)")
'''


def body_builds(tree=ROOT):
    """(body, build tag, floor option or None, nv, law) for every build of every shipped muscle body, from TREE's models/BODIES.toml"""
    code = (f"import json, re, sys; sys.path.insert(0, {str(tree)!r})\n"
            "from diffneusim.model import bodies, body_info\n"
            "from diffneusim._paths import ROOT\n"
            "from diffneusim.model import read_case\n"
            "out = []\n"
            "for b in bodies():\n"
            "    i = body_info(b)\n"
            "    if not i.get('tag'):\n"
            "        continue\n"
            "    C = read_case(i['case'])\n"
            "    law = 'millard' if 'law' in C else 'geyer'\n"
            "    for t in [i['tag']] + list(i.get('floors', [])):\n"
            "        h = (ROOT / 'core' / 'soft' / 'gpu' / 'generated' / f'body_{t}.cuh').read_text()\n"
            "        nv = int(re.search(r'#define D16_BODY_NV (\\d+)', h).group(1))\n"
            "        floor = None if t == i['tag'] else t.split('_', 2)[2]   # Model.load's option floor: the build's suffix past <hash>_mmfloor_\n"
            "        out.append([b, t, floor, nv, law])\n"
            "print(json.dumps(out))\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return [tuple(x) for x in json.loads(r.stdout)]


def option_keys(tree=ROOT):
    """the option keys TREE's model files may carry (its diffneusim.model.OPTION_KEYS): a variant needing another key is not TREE's"""
    code = f"import json, sys; sys.path.insert(0, {str(tree)!r})\nfrom diffneusim.model import OPTION_KEYS\nprint(json.dumps(list(OPTION_KEYS)))\n"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return set(json.loads(r.stdout))


def split_muscles(tree, build):
    """the build's body header runs the muscle stage in classes or warps (D16_BODY_MUS_SPLIT, D16_BODY_MUS_W2)"""
    h = (pathlib.Path(tree) / "diffneusim" / "core" / "soft" / "gpu" / "generated" / f"body_{build}.cuh").read_text()
    return "#define D16_BODY_MUS_SPLIT " in h or "#define D16_BODY_MUS_W2 " in h


def takes(which, nv, law, split):
    """whether a build (its nv, law and muscle split) takes an option variant of ENGINE_VARIANTS"""
    return {"all": True, "nv<=64": nv <= 64, "millard-single": law == "millard" and not split,
            "millard-nv<=64": law == "millard" and nv <= 64}[which]


def configs(tree=ROOT):
    """every configuration: dicts with label, unit, body, build, floor, variant, option, fmad"""
    out = []
    builds = body_builds(tree)
    keys = option_keys(tree)
    # a body build appears under several bodies (the M356 bodies run G356-SRC's floor build): one configuration per build and law
    seen = set()
    for body, build, floor, nv, law in builds:
        if (build, law) in seen:
            continue
        seen.add((build, law))
        split = split_muscles(tree, build)
        for v, opt, which in ENGINE_VARIANTS:
            if not takes(which, nv, law, split) or not set(opt) <= keys:   # a variant whose option the tree does not have is not its
                continue
            for fmad in (True, False):
                out.append(dict(label=f"engine/{build}/{law}/{v}/{'f32' if fmad else 'f64'}", unit="engine", body=body, build=build,
                                floor=floor, variant=v, option=opt, fmad=fmad))
        if nv <= 64:
            for fmad in (True, False):
                out.append(dict(label=f"sensors/{build}/{law}/{'f32' if fmad else 'f64'}", unit="sensors", body=body, build=build,
                                floor=floor, variant="default", option={}, fmad=fmad))
        out.append(dict(label=f"cpu_law/{build}/{law}", unit="cpu_law", body=body, build=build, floor=floor, variant="default", option={},
                        fmad=None))
        out.append(dict(label=f"cpu_engine/{build}/{law}", unit="cpu_engine", body=body, build=build, floor=floor, variant="default",
                        option={}, fmad=None))
    for fmad in (True, False):
        out.append(dict(label=f"objects/{'f32' if fmad else 'f64'}", unit="objects", body=None, build=None, floor=None, variant="default",
                        option={}, fmad=fmad))
        out.append(dict(label=f"g1/{'f32' if fmad else 'f64'}", unit="g1", body=None, build=None, floor=None, variant="default", option={},
                        fmad=fmad))
    out.append(dict(label="timer", unit="timer", body=None, build=None, floor=None, variant="default", option={}, fmad=None))
    out.append(dict(label="g1_cpu_law", unit="g1_cpu_law", body=None, build=None, floor=None, variant="default", option={}, fmad=None))
    labels = [c["label"] for c in out]
    assert len(set(labels)) == len(labels), "two configurations share a label"
    return out


def capture(tree, cfg):
    """the loader's command for cfg in tree (a checkout's root) -> the recorded dict, with the configuration's label"""
    tree = pathlib.Path(tree).resolve()
    with tempfile.TemporaryDirectory() as work:
        env = dict(os.environ, XDG_CACHE_HOME=os.path.join(work, "cache"), TORCH_EXTENSIONS_DIR=os.path.join(work, "ext"),
                   CUDA_VISIBLE_DEVICES="")
        for k in [k for k in env if k.startswith(("D16_", "X14_", "SOFT14_EXTRA", "SOFT_CAPI_EXTRA", "D16_ENGINE_EXTRA"))]:
            del env[k]   # a configuration is what its model file selects, never a process option left set
        code = CAPTURE.format(tree=str(tree), cfg=json.dumps(cfg), work=work, pair=json.dumps(OBJ_PAIR))
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=work)
    lines = [x for x in r.stdout.splitlines() if x.startswith("CAPTURED ")]
    assert r.returncode == 0 and len(lines) == 1, f"{cfg['label']} in {tree}: no capture (rc {r.returncode})\n{r.stdout[-2000:]}{r.stderr[-3000:]}"
    return dict(json.loads(lines[0][len("CAPTURED "):]), label=cfg["label"])


def capture_all(tree, cfgs, workers=8):
    """capture(tree, c) for every c in cfgs, in parallel processes -> {label: record}"""
    with ThreadPoolExecutor(workers) as ex:
        recs = list(ex.map(lambda c: capture(tree, c), cfgs))
    return {r["label"]: r for r in recs}


def main():
    tree = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT
    cfgs = configs(tree)
    recs = capture_all(tree, cfgs)
    for c in cfgs:
        r = recs[c["label"]]
        what = r.get("name") or r["cmd"][0]
        print(f"{c['label']}: {r['kind']} {what} {' '.join(r.get('cuda_flags', r.get('cmd', [])))[:240]}")
    print(f"{len(cfgs)} configurations")


if __name__ == "__main__":
    main()
