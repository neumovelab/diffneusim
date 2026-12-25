"""Engine-option integrity: an option the caller set is the option the engine is built and run with, or the run stops.

The failure it reproduces: a training script set X14_ROM_KNEE="refsafe" (diffneusim.options.set), then called
Model.load(body) without opt; Model.load set X14_ROM_KNEE from Options().rom_knee, whose default was "legacy", before the engine's
first import, so the extension was built and run with the legacy law while the run's recipe said refsafe. Nothing raised. The hip
law is now the model option rom_knee: an X14_ROM_KNEE set directly that the model file does not carry is refused, so that run stops.

    1. the extension's name covers every compile-time option: the flags torch's load() gets are exactly the flags the name hashes, its
       other build arguments are the fixed ones, and each compile-time option changes the name (the same set gives the same name in a
       fresh process);
    2. an option set explicitly is never replaced: Model.load(opt=None) keeps it, a different value is refused (options.set);
    3. a compile-time option cannot change once the engine module that reads it is imported;
    4. diffneusim.compiled_options() returns the flags the loaded extension was built with.

    python -m pytest tests/test_option_integrity.py -q      (CPU only: torch's extension build is stubbed, nothing is compiled)

Each case runs in a fresh process, since the options and the engine's import are per process.
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
BODY = "M356C-SRC"
REFSAFE = "-DD16_ROM_KNEE_REFSAFE"

CODE = r'''
import json
import torch.utils.cpp_extension as ce
calls = []
class Ext:   # torch's build stubbed: nothing is compiled; the stub reports the Newton cap, fibre solve, substeps and capacity its flags ask for
    def __init__(self, k):   # (load_ext's readback; without a substep flag, the law's substeps, as a real build reads them from its header)
        cap = [f.split("=", 1)[1] for f in k["extra_cuda_cflags"] if f.startswith("-DD16_X14_ITERATIONS=")]
        self.cap = int(cap[0]) if cap else 6
        ft = [f.split("=", 1)[1] for f in k["extra_cuda_cflags"] if f.startswith("-DD16_X14_FIBRE_TOL=")]
        fi = [f.split("=", 1)[1] for f in k["extra_cuda_cflags"] if f.startswith("-DD16_X14_FIBRE_ITERS=")]
        self.fibre = (float(ft[0]), int(fi[0])) if ft else (0.0, 0)
        ts = [f.split("=", 1)[1] for f in k["extra_cuda_cflags"] if f.startswith("-DD16_X14_TIMESTEP=")]
        ns = [f.split("=", 1)[1] for f in k["extra_cuda_cflags"] if f.startswith("-DD16_X14_NSUB=")]
        self.sub = (float(ts[0]), int(ns[0])) if ts else None
        nc = [int(f.split("=", 1)[1]) for f in k["extra_cuda_cflags"] if f.startswith("-DD16_X14_NC=")]
        nr = [int(f.split("=", 1)[1]) for f in k["extra_cuda_cflags"] if f.startswith("-DD16_X14_NR=")]
        self.cap_cr = (nc[0], nr[0]) if nc else (64, 255)
        ii = [int(f.split("=", 1)[1]) for f in k["extra_cuda_cflags"] if f.startswith("-DD16_X14_IMPACT_ITERS=")]
        it = [float(f.split("=", 1)[1]) for f in k["extra_cuda_cflags"] if f.startswith("-DD16_X14_IMPACT_TOL=")]
        self.imp = (ii[0] if ii else 20000, it[0] if it else 0.0)
        im = [float(f.split("=", 1)[1]) for f in k["extra_cuda_cflags"] if f.startswith("-DD16_X14_IMPACT_MERGE_TOL=")]
        self.merge = im[0] if im else 0.0
    def capacity(self):
        return list(self.cap_cr)
    def impact_iterations(self):
        return self.imp[0]
    def impact_tolerance(self):
        return self.imp[1]
    def impact_merge_tolerance(self):
        return self.merge
    def newton_iterations(self):
        return self.cap
    def law_iterations(self):
        return 6
    def fibre_tolerance(self):
        return self.fibre[0]
    def fibre_iterations(self):
        return self.fibre[1]
    def timestep(self):
        from diffneusim.engine import engine14 as E
        return self.sub[0] if self.sub else E.DT_LAW
    def sizes(self):
        from diffneusim.engine import engine14 as E
        s = [0] * len(E.SIZE_FIELDS)
        s[E.SIZE_FIELDS.index("nsub")] = self.sub[1] if self.sub else E.NSUB_LAW
        return s
ce.load = lambda **k: calls.append(k) or Ext(k)
import diffneusim as dn
import diffneusim.options as O
{pre}
m = dn.Model.load({body!r}{opt})
from diffneusim.engine import engine14 as E
hashed = []
_tag = E.BT.tag
E.BT.tag = lambda root, files, flags, *a, **k: hashed.append(list(flags)) or _tag(root, files, flags, *a, **k)
E.load_ext(fmad=True, millard=True, body=E.BODY.TAG, adj5=False, rowcf=False)   # the build jobs load
k = calls[-1]
{post}
print("RESULT " + json.dumps(dict(name=k["name"], flags=k["extra_cuda_cflags"], hashed=hashed[-1],
                                  other={{x: k[x] for x in k if x not in ("name", "extra_cuda_cflags")}}, rom_knee=m.rom_knee,
                                  kfib=m.opt.fibre_newton_iters, compiled=dn.compiled_options(), options=O.current(),
                                  settings=dn.settings(m))))
'''


def run(pre="", opt="", post="", body=BODY, ok=True):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT))
    r = subprocess.run([sys.executable, "-c", CODE.format(pre=pre, opt=opt, post=post, body=body)], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    if not ok:
        assert r.returncode != 0, r.stdout
        return r.stderr
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.split("RESULT ", 1)[1])


@pytest.fixture(scope="module")
def default():
    return run()


def test_default_build_unchanged(default):
    """no option given: the legacy law and 6 Newton iterations, set in the store as before, and the same name in a fresh process"""
    assert REFSAFE not in default["flags"]
    assert default["rom_knee"] == "legacy" and default["kfib"] == 6
    assert default["options"]["X14_ROM_KNEE"] == "legacy" and default["options"]["ENGINE14_KFIB"] == "6"
    assert run()["name"] == default["name"]


def test_name_hashes_exactly_the_flags_given_to_load(default):
    """a compile-time option can reach the build only through load()'s arguments: its flags are the flags the name hashes, and the
    rest are the fixed ones (a new argument or flag outside the hashed list fails here)"""
    assert default["hashed"] == default["flags"]
    assert default["other"] == dict(sources=[str(ROOT / "diffneusim" / "bindings" / "soft14_engine_ext.cu")],
                                    extra_include_paths=[str(ROOT / "diffneusim" / "core"), str(ROOT / "diffneusim" / "core" / "include")],
                                    extra_cflags=["-O2", "-std=c++17"], verbose=False)
    assert default["name"] == "soft14_engine_" + default["name"].rsplit("_", 1)[1]


def _copy_of(tmp_path, body, option, name="opt"):
    p = str(tmp_path / f"{body}_{name}.dnmodel")
    return p, f'from diffneusim.model import write_model; write_model({p!r}, {body!r}, {option!r})'


@pytest.mark.parametrize("case, option, body, flag", [
    ("capacity", {"nconmax": 128, "njmax": 511}, BODY, "-DD16_X14_NC=128"),
    ("another body", None, "M290C-SRC", None),
])
def test_each_compile_time_option_changes_the_name(default, tmp_path, case, option, body, flag):
    kw = dict(body=body)
    if option is not None:
        kw["body"], kw["pre"] = _copy_of(tmp_path, body, option)
    r = run(**kw)
    assert r["name"] != default["name"], case
    assert r["hashed"] == r["flags"], case
    assert flag is None or (flag in r["flags"] and flag not in default["flags"]), case


def test_substeps_from_the_model_file_change_the_name(default, tmp_path):
    """the control step's substeps (a model file's option block, their only way in): their flags reach the build, change its name and
    are the flags the name hashes; the build's substep readback is checked against them (load_ext)"""
    p = str(tmp_path / "M356C-SRC_sub4.dnmodel")
    r = run(pre=f'from diffneusim.objects import write_model; write_model({p!r}, "M356C-SRC", option={{"timestep": 0.0025, "nsub": 4}})', body=p)
    assert r["name"] != default["name"] and r["hashed"] == r["flags"]
    assert "-DD16_X14_TIMESTEP=0.0025" in r["flags"] and "-DD16_X14_NSUB=4" in r["flags"]
    assert not any(f.startswith(("-DD16_X14_TIMESTEP=", "-DD16_X14_NSUB=")) for f in default["flags"])


def _copy(tmp_path, option):
    p = str(tmp_path / "M356C-SRC_opt.dnmodel")
    return p, f'from diffneusim.model import write_model; write_model({p!r}, "M356C-SRC", {option!r})'


def test_rom_knee_from_the_model_file(default, tmp_path):
    """the hips' law from the model file (its only way in): the refsafe build, its own name, and compiled_options() says so"""
    p, pre = _copy(tmp_path, {"rom_knee": "refsafe"})
    r = run(pre=pre, body=p, post='assert E.ROM_KNEE_FLAGS == [' + repr(REFSAFE) + '], E.ROM_KNEE_FLAGS')
    assert r["rom_knee"] == "refsafe" and r["options"]["X14_ROM_KNEE"] == "refsafe"
    assert REFSAFE in r["flags"] and REFSAFE in r["compiled"][r["name"]] and REFSAFE not in default["flags"]
    assert r["name"] != default["name"] and r["hashed"] == r["flags"]
    p, pre = _copy(tmp_path, {"rom_knee": "legacy"})
    r = run(pre=pre, body=p)
    assert r["name"] == default["name"] and r["rom_knee"] == "legacy"


def test_rom_knee_outside_the_model_file_is_refused(tmp_path):
    """the reproduction: options.set(X14_ROM_KNEE="refsafe") and Model.load of a model without the option: refused, naming the
    option block; dn.Options(rom_knee=...) is refused too; the same value as the model's is accepted"""
    err = run(pre='O.set(X14_ROM_KNEE="refsafe")', ok=False)
    assert "X14_ROM_KNEE='refsafe' is set, but" in err and "\"option\": {\"rom_knee\": 'refsafe'}" in err, err[-2000:]
    err = run(opt=', opt=dn.Options(rom_knee="refsafe")', ok=False)
    assert "Options(rom_knee='refsafe')" in err and "model option rom_knee" in err, err[-2000:]
    p, pre = _copy(tmp_path, {"rom_knee": "refsafe"})
    err = run(pre=pre + '; O.set(X14_ROM_KNEE="legacy")', body=p, ok=False)
    assert "X14_ROM_KNEE='legacy' is set, but" in err, err[-2000:]
    r = run(pre=pre + '; O.set(X14_ROM_KNEE="refsafe")', body=p)
    assert r["rom_knee"] == "refsafe"


def test_a_different_value_is_refused():
    err = run(pre='O.set(X14_ROM_KNEE="refsafe"); O.set(X14_ROM_KNEE="legacy")', ok=False)
    assert "never replaced" in err
    err = run(pre='O.set(ENGINE14_KFIB="8"); O.set(ENGINE14_KFIB="6")', ok=False)
    assert "never replaced" in err and "ENGINE14_KFIB" in err


def test_compile_time_change_after_import_is_refused():
    err = run(post='O.set(X14_CAPACITY="128/511")', ok=False)
    assert "could not take effect" in err and "X14_CAPACITY" in err
    err = run(post='O.set(X14_VARIANT="e0")', ok=False)
    assert "could not take effect" in err and "X14_VARIANT" in err
    run(post='O.set(X14_VARIANT="mm")')   # its default, the value the engine read: no change


# ---- 4b. the settings that change results come from the model file only ----
def test_fibre_count_from_the_model_file(default, tmp_path):
    """the fibre solve's fixed Newton count from the model file (its only way in): ENGINE14_KFIB, m.opt and the CPU reference's count
    follow it; the build is the default's (the count is a run-time argument of the kernels)"""
    p, pre = _copy_of(tmp_path, BODY, {"fibre_newton_iters": 8})
    r = run(pre=pre, body=p, post="from diffneusim.engine import x14cpu; assert (E.KFIB_RUN, x14cpu.KFIB) == (8, 8), (E.KFIB_RUN, x14cpu.KFIB)")
    assert r["kfib"] == 8 and r["options"]["ENGINE14_KFIB"] == "8" and r["name"] == default["name"]


def test_reset_from_the_model_file(tmp_path):
    """the reset's schedule and its precision from the model file: on a Millard case X14_MILLARD_EQUIL_SCHEDULE and X14_MILLARD_RESET_F32
    (the Geyer case's X14_EQUIL_SCHEDULE left unset), m.opt carrying them; m.opt is read-only; reset_f32 is a Millard case's"""
    p, pre = _copy_of(tmp_path, BODY, {"reset_schedule": [[8, 0.002]], "reset_f32": True})
    r = run(pre=pre, body=p, post="assert (m.opt.reset_schedule, m.opt.reset_f32, m.opt.reset_rounds) == (((8, 0.002),), True, 8), m.opt")
    assert r["options"]["X14_MILLARD_EQUIL_SCHEDULE"] == "8:0.002" and r["options"]["X14_MILLARD_RESET_F32"] == "1"
    assert "X14_EQUIL_SCHEDULE" not in r["options"]
    p, pre = _copy_of(tmp_path, BODY, {"reset_rounds": 4}, "rounds")
    assert run(pre=pre, body=p, post="assert m.opt.reset_rounds == 4, m.opt")["options"]["X14_MILLARD_RESET_F32"] == "0"
    err = run(post="m.opt.reset_rounds = 4", ok=False)
    assert "m.opt.reset_rounds = 4: the model's settings are read-only" in err, err[-2000:]
    p, pre = _copy_of(tmp_path, "G356-SRC", {"reset_schedule": [[8, 0.1]], "reset_f32": True})
    err = run(pre=pre, body=p, ok=False)
    assert "option reset_f32 is a Millard case's" in err, err[-2000:]


def test_floor_from_the_model_file(tmp_path):
    """the contact floor from the model file: its build; Model.load(floor=) may only repeat it; a floor the body has no build of is
    refused"""
    p, pre = _copy_of(tmp_path, "G356-SRC", {"floor": "rampsb3l_n6t12"})
    post = "assert (m.build, m.floor) == ('a944653edd64_mmfloor_rampsb3l_n6t12', 'rampsb3l_n6t12'), (m.build, m.floor)"
    r = run(pre=pre, body=p, post=post)
    assert r["options"]["D16_BODY"] == "a944653edd64_mmfloor_rampsb3l_n6t12" and r["settings"]["option"]["floor"] == "rampsb3l_n6t12"
    run(pre=pre, body=p, opt=', floor="rampsb3l_n6t12"', post=post)
    p, pre = _copy_of(tmp_path, "G356-SRC", {"floor": "rhlsdef_n6t12"}, "nofloor")
    err = run(pre=pre, body=p, ok=False)
    assert "no floor 'rhlsdef_n6t12' among G356-SRC's builds" in err, err[-2000:]


def test_settings_outside_the_model_file_are_refused(tmp_path):
    """each such setting given another way is refused, naming its model option: set directly (diffneusim.options.set) to a value the
    model file does not carry, as a former Options field, or as Model.load(floor=); the same value as the model's is accepted"""
    err = run(pre='O.set(ENGINE14_KFIB="8")', ok=False)
    assert "ENGINE14_KFIB='8' is set, but" in err and "fibre_newton_iters" in err, err[-2000:]
    p, pre = _copy_of(tmp_path, BODY, {"fibre_newton_iters": 8})
    assert run(pre=pre + '; O.set(ENGINE14_KFIB="8")', body=p)["kfib"] == 8
    for name, value, key in (("X14_MILLARD_EQUIL_SCHEDULE", "8:0.002", "reset_schedule"), ("X14_MILLARD_RESET_F32", "1", "reset_f32"),
                             ("X14_EQUIL_SCHEDULE", "8:0.1", "reset_schedule"), ("X14_CAPACITY", "128/511", "nconmax"),
                             ("X14_LANE_WORLD", "1", "lane_world")):
        err = run(pre=f"O.set({name}={value!r})", ok=False)
        assert f"{name}={value!r} is set, but" in err and key in err, (name, err[-2000:])
    for field, value, key in (("fibre_newton_iters", 8, "fibre_newton_iters"), ("reset_rounds", 4, "reset_rounds"),
                              ("millard_schedule", ((8, 0.002),), "reset_schedule"), ("millard_f32", True, "reset_f32")):
        err = run(opt=f", opt=dn.Options({field}={value!r})", ok=False)
        assert f"Options({field}={value!r})" in err and f"model option {key}" in err, (field, err[-2000:])
    run(opt=", opt=dn.Options()")   # every field left None: no setting
    err = run(body="G356-SRC", opt=', floor="rampsb3l_n6t12"', ok=False)
    assert "Model.load(floor='rampsb3l_n6t12')" in err and "model option floor" in err, err[-2000:]
    err = run(pre='O.set(X14_VARIANT="e0")', ok=False)
    assert "X14_VARIANT='e0' is set" in err and "model option floor" in err, err[-2000:]


def test_settings_record_every_option(tmp_path):
    """dn.settings(m): every key of the option block with the value the run uses (the defaults filled in), and the model it came from"""
    from diffneusim.model import OPTION_KEYS
    p, pre = _copy_of(tmp_path, BODY, {"fibre_newton_iters": 8, "rom_knee": "refsafe", "nconmax": 128, "njmax": 511})
    s = run(pre=pre, body=p)["settings"]
    assert sorted(s["option"]) == sorted(OPTION_KEYS) and s["model_file"] == p and s["body"] == BODY and "precision" not in s
    assert s["option"] == dict(iterations=6, fibre_newton_iters=8, fibre_tolerance=None, fibre_iterations=None, activation_smoothing=None,
                               activation_integrator="euler",
                               impact_iterations=None, impact_tolerance=None, impact_merge_tol=None, timestep=0.002, nsub=5, control_timestep=0.01,
                               density=None, fk_compile=True, fk_pointwise=True, twist_compile=True, rom_knee="refsafe", nconmax=128,
                               njmax=511, reset_rounds=8, reset_schedule=None, reset_f32=False, floor=None, muscle_read=False,
                               lane_world=False), s["option"]

# ---- 5. every option-like name the package names is one the engine reads, or says what else it is ----
# an option-like name: X14_*, DN_*, D16_*, ENGINE14_*, FULLBODY_*, SOFT14_*, SOFT_CAPI_* in the package's code, docstrings, comments,
# error messages, README and docs. Each must be
#   - an engine option (options.ENGINE_OPTIONS) that a module reads (options.value / get / [] / in on its name), or
#   - a build macro (#define, #if / #ifdef / defined() in the C++ / CUDA sources, or -D<name> given to a compiler), or
#   - a documented process variable (PROCESS, each named in the README), or
#   - a historical name (HISTORICAL, each with what it was), or
#   - a former option that is now a model or render setting (options.MOVED, each with where it went)
# so an option that is documented but read nowhere fails here (as X14_TAPE_BUDGET_GB did from 1.0.0 until its fix: its reader returned the
# default whatever was set).
OPTION_NAME = r"\b(?:X14|DN|D16|ENGINE14|FULLBODY|SOFT14|SOFT_CAPI)_[A-Z0-9_]*[A-Z0-9]\b"
PROCESS = ("D16_ENGINE_EXTRA", "SOFT14_EXTRA", "SOFT_CAPI_EXTRA")   # extra compiler flags for the CPU libraries and the G1 extension
HISTORICAL = {
    "DN_MIRROR_SYM": "the old engine's strike latch for the mirror (engine/kin_contact14.py says what replaced it)",
    "DN_GEYER_RIGID_FIX": "the old engine's fix the rigid = 2 branch reproduces (core/soft/muscle.h), not an option of this engine",
}


def _audit(root):
    import re
    pkg = root / "diffneusim"
    code = [p for p in pkg.rglob("*") if p.is_file() and p.suffix in (".py", ".cu", ".cuh", ".h", ".cpp", ".sh", ".inc")]
    docs = [root / "README.md"] + sorted((root / "docs").glob("*.md")) + sorted(pkg.rglob("*.md"))
    text = {p: p.read_text(encoding="utf-8", errors="replace") for p in code + docs}
    py = "\n".join(t for p, t in text.items() if p.suffix == ".py")
    src = "\n".join(t for p, t in text.items() if p.suffix in (".cu", ".cuh", ".h", ".cpp", ".inc"))
    every = "\n".join(text.values())
    sys.path.insert(0, str(root))
    import importlib
    opts = importlib.import_module("diffneusim.options")
    names = {}
    for p, t in text.items():
        for m in re.finditer(OPTION_NAME, t):
            names.setdefault(m.group(0), set()).add(str(p.relative_to(root)))

    def read(n):
        return re.search(r"(?:get|value)\(\s*[\"']" + n + r"[\"']|\[\s*[\"']" + n + r"[\"']\s*\]|[\"']" + n + r"[\"']\s+(?:not\s+)?in\s", py)

    def macro(n):
        return (re.search(r"#\s*define\s+" + n + r"\b|#\s*if(?:n?def)?\b[^\n]*\b" + n + r"\b|defined\(\s*" + n + r"\s*\)", src)
                or re.search(r"-D" + n + r"\b", every))

    bad = [f"{n}: in ENGINE_OPTIONS but read nowhere" for n in opts.ENGINE_OPTIONS if not read(n)]
    for n, where in sorted(names.items()):
        if n in opts.ENGINE_OPTIONS or macro(n) or n in HISTORICAL or n in PROCESS or n in opts.MOVED:
            continue
        bad.append(f"{n} ({', '.join(sorted(where)[:3])}): not an engine option with a reader, a build macro, a documented process "
                   f"variable or a historical name")
    readme = (root / "README.md").read_text(encoding="utf-8")
    bad += [f"{n}: a process variable the README does not name" for n in PROCESS if n not in readme]
    bad += [f"{n}: a historical name no longer named anywhere (drop it from HISTORICAL)" for n in HISTORICAL if n not in names]
    return bad


def test_every_option_name_is_accounted_for():
    bad = _audit(ROOT)
    assert not bad, "\n".join(bad)
