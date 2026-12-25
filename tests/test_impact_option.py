"""The model's impact options ("option": {"impact_iterations": N, "impact_tolerance": tol}): the impact phase's projected Gauss-Seidel
sweep cap and stopping tolerance (independent and each optional, for a model with objects). Unset keeps 20,000 sweeps and 1e-6 float32 /
1e-13 float64, bit for bit unchanged. This file checks the option block, Model.load, option integrity and build readbacks (no GPU);
tests/test_impact_option_gpu.py checks the GPU engine.
  - a copy of a shipped model with objects and impact_iterations, impact_tolerance, or both resolves to its body
  - invalid values (non-positive, non-integer cap, non-finite tolerance, booleans, strings) are refused, and a body-only model without
    objects refuses both options
  - the loaders' check (options.check_impact): a build whose readback is not what its flags ask for is refused
  - Model.load sets X14_IMPACT_ITERS / X14_IMPACT_TOL independently (m.impact_iterations, m.impact_tolerance, dn.settings,
    options.impact_flags() follow); setting either directly via options.set is refused unless the model carries the same value
  - compile-time integrity: non-objects builds take no impact flags and keep the default name; loading a body-only model before an objects
    model with impact options works; objects builds hash impact_flags() into their name and lock X14_IMPACT_* once loaded

    python -m pytest tests/test_impact_option.py -q
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim import options  # noqa: E402
from diffneusim.model import body_path, model_option, read_model, resolve_body  # noqa: E402
from diffneusim.objects import Object, write_model as write_objects_model  # noqa: E402

BODY = "M356C-SRC"
IMPACT = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
          impact=dict(speed=0.5, restitution=0.6, friction=0.7), margin=0.002)


def obj_model(tmp_path, name, option=None):
    """a copy of BODY's .dnmodel with one impact-law sphere paired with floor and body, and an optional option block"""
    objs = [Object.sphere("sphere0", radius=0.11, mass=0.45, inertia="shell")]
    pairs = [dict(object="sphere0", with_="floor", **IMPACT), dict(object="sphere0", with_="body", **IMPACT)]
    return write_objects_model(tmp_path / name, BODY, objs, pairs, option=option)


def body_copy(tmp_path, name, option):
    d = read_model(body_path(BODY))
    d["option"] = dict(option)
    p = tmp_path / name
    p.write_bytes(json.dumps(d).encode())
    return p


@pytest.mark.parametrize("option", [
    {"impact_iterations": 500},
    {"impact_tolerance": 1e-4},
    {"impact_iterations": 500, "impact_tolerance": 1e-4},
])
def test_copy_resolves_to_its_body(tmp_path, option):
    p = obj_model(tmp_path, "imp.dnmodel", option=option)
    assert resolve_body(p) == (BODY, p)
    assert model_option(p) == option


def test_refusals(tmp_path):
    for i, it in enumerate((0, -10, 500.0, True, "500")):
        p = body_copy(tmp_path, f"it{i}.dnmodel", {"impact_iterations": it})
        with pytest.raises(AssertionError, match="impact_iterations is a positive integer"):
            model_option(p)
    for i, tol in enumerate((0, -1e-5, float("inf"), True, "1e-5")):
        p = body_copy(tmp_path, f"tol{i}.dnmodel", {"impact_tolerance": tol})
        with pytest.raises(AssertionError, match="impact_tolerance is a positive number"):
            model_option(p)


def test_build_readback_mismatch_refused():
    """the loaders' check (engine14.load_ext, objects14_gpu.load_ext, cpu_lib.build): readback against flags"""
    assert options.check_impact(20000, 0.0, ["-O3"], "b") == (20000, 0.0)
    assert options.check_impact(500, 0.0, ["-DD16_X14_IMPACT_ITERS=500"], "b") == (500, 0.0)
    assert options.check_impact(20000, 1e-4, ["-DD16_X14_IMPACT_TOL=0.0001"], "b") == (20000, 1e-4)
    assert options.check_impact(500, 1e-4, ["-DD16_X14_IMPACT_ITERS=500", "-DD16_X14_IMPACT_TOL=0.0001"], "b") == (500, 1e-4)
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_impact(20000, 0.0, ["-DD16_X14_IMPACT_ITERS=500"], "b")
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_impact(500, 0.0, [], "b")
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_impact(20000, 0.0, ["-DD16_X14_IMPACT_TOL=0.0001"], "b")
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_impact(20000, 1e-4, [], "b")
    with pytest.raises(AssertionError, match="the impact flags"):
        options.check_impact(500, 0.0, ["-DD16_X14_IMPACT_ITERS=500", "-DD16_X14_IMPACT_ITERS=200"], "b")


def _load(model, pre="", post=""):
    code = (f"import json, sys; sys.path.insert(0, {str(ROOT)!r})\n{pre}\nimport diffneusim as dn\nfrom diffneusim import options\n"
            f"m = dn.Model.load({str(model)!r})\nfrom diffneusim.engine import engine14 as E\n{post}\n"
            f"s = dn.settings(m)['option']\n"
            f"print('RESULT ' + json.dumps(dict(it=options.value('X14_IMPACT_ITERS'), tol=options.value('X14_IMPACT_TOL'), "
            f"m_it=m.impact_iterations, m_tol=m.impact_tolerance, flags=options.impact_flags(), "
            f"s_it=s['impact_iterations'], s_tol=s['impact_tolerance'])))")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)


def test_model_load_sets_the_options_independently(tmp_path):
    # cap only
    r = _load(obj_model(tmp_path, "cap.dnmodel", {"impact_iterations": 500}))
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads(r.stdout.split("RESULT ", 1)[1])
    assert d == dict(it="500", tol=None, m_it=500, m_tol=None, flags=["-DD16_X14_IMPACT_ITERS=500"], s_it=500, s_tol=None), d

    # tolerance only
    r = _load(obj_model(tmp_path, "tol.dnmodel", {"impact_tolerance": 1e-4}))
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads(r.stdout.split("RESULT ", 1)[1])
    assert d == dict(it=None, tol="0.0001", m_it=20000, m_tol=1e-4, flags=["-DD16_X14_IMPACT_TOL=0.0001"], s_it=20000, s_tol=1e-4), d

    # both together
    r = _load(obj_model(tmp_path, "both.dnmodel", {"impact_iterations": 250, "impact_tolerance": 1e-5}))
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads(r.stdout.split("RESULT ", 1)[1])
    assert d == dict(it="250", tol="1e-05", m_it=250, m_tol=1e-5,
                     flags=["-DD16_X14_IMPACT_ITERS=250", "-DD16_X14_IMPACT_TOL=1e-05"], s_it=250, s_tol=1e-5), d

    # unset on objects model: default 20,000 sweeps, precision-default tolerance (None), zero flags
    r = _load(obj_model(tmp_path, "unset.dnmodel"))
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads(r.stdout.split("RESULT ", 1)[1])
    assert d == dict(it=None, tol=None, m_it=20000, m_tol=None, flags=[], s_it=20000, s_tol=None), d

    # unset on body-only model: None / None, zero flags
    r = _load(BODY)
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads(r.stdout.split("RESULT ", 1)[1])
    assert d == dict(it=None, tol=None, m_it=None, m_tol=None, flags=[], s_it=None, s_tol=None), d


def test_model_without_objects_refuses_impact_options(tmp_path):
    for name, opt in (("cap", {"impact_iterations": 500}), ("tol", {"impact_tolerance": 1e-4})):
        r = _load(body_copy(tmp_path, f"noobj_{name}.dnmodel", opt))
        assert r.returncode != 0 and "need a model with objects" in r.stderr, r.stderr[-3000:]


def test_model_load_refuses_options_set_directly(tmp_path):
    p_unset = obj_model(tmp_path, "unset.dnmodel")
    r = _load(p_unset, pre="import diffneusim.options as o; o.set(X14_IMPACT_ITERS='500')")
    assert r.returncode != 0 and "X14_IMPACT_ITERS='500' is set, but" in r.stderr, r.stderr[-3000:]
    r = _load(p_unset, pre="import diffneusim.options as o; o.set(X14_IMPACT_TOL='0.0001')")
    assert r.returncode != 0 and "X14_IMPACT_TOL='0.0001' is set, but" in r.stderr, r.stderr[-3000:]

    p_cap = obj_model(tmp_path, "cap.dnmodel", {"impact_iterations": 500})
    r = _load(p_cap, pre="import diffneusim.options as o; o.set(X14_IMPACT_ITERS='200')")
    assert r.returncode != 0 and "X14_IMPACT_ITERS='200' is set, but" in r.stderr, r.stderr[-3000:]
    r = _load(p_cap, pre="import diffneusim.options as o; o.set(X14_IMPACT_ITERS='500')")
    assert r.returncode == 0, r.stderr[-3000:]

    p_tol = obj_model(tmp_path, "tol.dnmodel", {"impact_tolerance": 1e-4})
    r = _load(p_tol, pre="import diffneusim.options as o; o.set(X14_IMPACT_TOL='0.001')")
    assert r.returncode != 0 and "X14_IMPACT_TOL='0.001' is set, but" in r.stderr, r.stderr[-3000:]
    r = _load(p_tol, pre="import diffneusim.options as o; o.set(X14_IMPACT_TOL='0.0001')")
    assert r.returncode == 0, r.stderr[-3000:]


def test_compile_time_change_after_objects_load_is_refused(tmp_path):
    """loading a body-only model does not lock impact options (an objects model may follow in the same process), while loading an
    objects extension locks X14_IMPACT_ITERS and X14_IMPACT_TOL"""
    p_cap = obj_model(tmp_path, "cap.dnmodel", {"impact_iterations": 500})
    r = _load(p_cap, pre="import diffneusim as dn; dn.Model.load('M356C-SRC')")
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads(r.stdout.split("RESULT ", 1)[1])
    assert d["m_it"] == 500 and d["flags"] == ["-DD16_X14_IMPACT_ITERS=500"], d

    p = obj_model(tmp_path, "unset.dnmodel")
    r = _load(p, post="options.lock_impact(); options.set(X14_IMPACT_ITERS='500')")
    assert r.returncode != 0 and "could not take effect" in r.stderr and "X14_IMPACT_ITERS" in r.stderr, r.stderr[-3000:]
    r = _load(p, post="options.lock_impact(); options.set(X14_IMPACT_TOL='0.0001')")
    assert r.returncode != 0 and "could not take effect" in r.stderr and "X14_IMPACT_TOL" in r.stderr, r.stderr[-3000:]


STUB_CODE = r'''
import json, sys
sys.path.insert(0, {root!r})
import torch.utils.cpp_extension as ce
calls = []
class Ext:
    def __init__(self, k):
        fl = k["extra_cuda_cflags"]
        cap = [int(f.split("=", 1)[1]) for f in fl if f.startswith("-DD16_X14_ITERATIONS=")]
        self.cap = cap[0] if cap else 6
        ft = [float(f.split("=", 1)[1]) for f in fl if f.startswith("-DD16_X14_FIBRE_TOL=")]
        fi = [int(f.split("=", 1)[1]) for f in fl if f.startswith("-DD16_X14_FIBRE_ITERS=")]
        self.fibre = (ft[0], fi[0]) if ft else (0.0, 0)
        ii = [int(f.split("=", 1)[1]) for f in fl if f.startswith("-DD16_X14_IMPACT_ITERS=")]
        it = [float(f.split("=", 1)[1]) for f in fl if f.startswith("-DD16_X14_IMPACT_TOL=")]
        self.imp = (ii[0] if ii else 20000, it[0] if it else 0.0)
        im = [float(f.split("=", 1)[1]) for f in fl if f.startswith("-DD16_X14_IMPACT_MERGE_TOL=")]
        self.merge = im[0] if im else 0.0
        self.nobj = [int(f.split("=", 1)[1]) for f in fl if f.startswith("-DD16_X14_OBJ=")]
    def capacity(self): return [64, 255]
    def newton_iterations(self): return self.cap
    def law_iterations(self): return 6
    def fibre_tolerance(self): return self.fibre[0]
    def fibre_iterations(self): return self.fibre[1]
    def impact_iterations(self): return self.imp[0]
    def impact_tolerance(self): return self.imp[1]
    def impact_merge_tolerance(self): return self.merge
    def objects(self): return self.nobj[0]
    def timestep(self):
        from diffneusim.engine import engine14 as E
        return E.DT_LAW
    def sizes(self):
        from diffneusim.engine import engine14 as E
        s = [0] * len(E.SIZE_FIELDS)
        s[E.SIZE_FIELDS.index("nsub")] = E.NSUB_LAW
        return s
ce.load = lambda **k: calls.append(k) or Ext(k)
import diffneusim as dn
m = dn.Model.load({model!r})
from diffneusim.engine import engine14 as E
hashed = []
_tag = E.BT.tag
E.BT.tag = lambda root, files, flags, *a, **k: hashed.append(list(flags)) or _tag(root, files, flags, *a, **k)
E.load_ext(fmad=True, millard=True, body=E.BODY.TAG, adj5=False, rowcf=False, objects={objects!r})
k = calls[-1]
print("RESULT " + json.dumps(dict(name=k["name"], flags=k["extra_cuda_cflags"], hashed=hashed[-1], compiled=dn.compiled_options())))
'''


def _stub(model, objects):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT))
    r = subprocess.run([sys.executable, "-c", STUB_CODE.format(root=str(ROOT), model=str(model), objects=objects)],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.split("RESULT ", 1)[1])


def test_objects_build_name_hashes_impact_flags_and_body_build_unchanged(tmp_path):
    """impact options enter only the objects build, change its name and are hashed into it; non-objects builds are untouched"""
    b0 = _stub(obj_model(tmp_path, "u.dnmodel"), objects=None)
    b1 = _stub(obj_model(tmp_path, "c.dnmodel", {"impact_iterations": 500}), objects=None)
    assert b0["name"] == b1["name"] and b0["flags"] == b1["flags"]
    assert not any("IMPACT" in f for f in b0["flags"])

    o0 = _stub(obj_model(tmp_path, "ou.dnmodel"), objects=1)
    oc = _stub(obj_model(tmp_path, "oc.dnmodel", {"impact_iterations": 500}), objects=1)
    ot = _stub(obj_model(tmp_path, "ot.dnmodel", {"impact_tolerance": 1e-4}), objects=1)
    ob = _stub(obj_model(tmp_path, "ob.dnmodel", {"impact_iterations": 500, "impact_tolerance": 1e-4}), objects=1)
    assert len({o0["name"], oc["name"], ot["name"], ob["name"]}) == 4
    for r in (o0, oc, ot, ob):
        assert r["hashed"] == r["flags"]
        assert r["compiled"][r["name"]] == r["flags"]
    assert not any("IMPACT" in f for f in o0["flags"])
    assert "-DD16_X14_IMPACT_ITERS=500" in oc["flags"] and not any("IMPACT_TOL" in f for f in oc["flags"])
    assert "-DD16_X14_IMPACT_TOL=0.0001" in ot["flags"] and not any("IMPACT_ITERS" in f for f in ot["flags"])
    assert "-DD16_X14_IMPACT_ITERS=500" in ob["flags"] and "-DD16_X14_IMPACT_TOL=0.0001" in ob["flags"]


def test_merge_option_block_and_build_readback(tmp_path):
    """impact_merge_tol: a number in [0, 1); the loaders' check refuses a build that does not drop what its flags ask for"""
    p = obj_model(tmp_path, "merge.dnmodel", option={"impact_merge_tol": 1e-3})
    assert model_option(p) == {"impact_merge_tol": 1e-3}
    for i, bad in enumerate((-1e-3, 1.0, 2, True, "1e-3", float("inf"))):
        with pytest.raises(AssertionError, match="impact_merge_tol is a number in"):
            model_option(body_copy(tmp_path, f"mt{i}.dnmodel", {"impact_merge_tol": bad}))
    model_option(body_copy(tmp_path, "mt_zero.dnmodel", {"impact_merge_tol": 0}))   # 0: none dropped
    assert options.check_impact(20000, 0.0, [], "b", merge=0.0) == (20000, 0.0)
    assert options.check_impact(20000, 0.0, ["-DD16_X14_IMPACT_MERGE_TOL=0.001"], "b", merge=1e-3) == (20000, 0.0)
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_impact(20000, 0.0, ["-DD16_X14_IMPACT_MERGE_TOL=0.001"], "b", merge=0.0)
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_impact(20000, 0.0, [], "b", merge=1e-3)
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_impact(20000, 0.0, ["-DD16_X14_IMPACT_MERGE_TOL=0.001"], "b", merge=1e-2)


def _load_merge(model, pre=""):
    code = (f"import json, sys; sys.path.insert(0, {str(ROOT)!r})\n{pre}\nimport diffneusim as dn\nfrom diffneusim import options\n"
            f"m = dn.Model.load({str(model)!r})\ns = dn.settings(m)['option']\n"
            f"print('RESULT ' + json.dumps(dict(v=options.value('X14_IMPACT_MERGE_TOL'), m=m.impact_merge_tol, flags=options.impact_flags(), "
            f"s=s['impact_merge_tol'])))")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)


def test_model_load_sets_the_merge_option(tmp_path):
    r = _load_merge(obj_model(tmp_path, "m.dnmodel", {"impact_merge_tol": 1e-3}))
    assert r.returncode == 0, r.stderr[-3000:]
    assert json.loads(r.stdout.split("RESULT ", 1)[1]) == dict(v="0.001", m=1e-3, flags=["-DD16_X14_IMPACT_MERGE_TOL=0.001"], s=1e-3)
    for name, opt in (("unset", None), ("zero", {"impact_merge_tol": 0})):   # unset or 0: no flag, the solve without the option
        r = _load_merge(obj_model(tmp_path, f"{name}.dnmodel", opt))
        assert r.returncode == 0, r.stderr[-3000:]
        assert json.loads(r.stdout.split("RESULT ", 1)[1]) == dict(v=None, m=None, flags=[], s=None)
    r = _load_merge(obj_model(tmp_path, "unset.dnmodel"), pre="import diffneusim.options as o; o.set(X14_IMPACT_MERGE_TOL='0.001')")
    assert r.returncode != 0 and "X14_IMPACT_MERGE_TOL='0.001' is set, but" in r.stderr, r.stderr[-3000:]
    p = obj_model(tmp_path, "m.dnmodel", {"impact_merge_tol": 1e-3})
    r = _load_merge(p, pre="import diffneusim.options as o; o.set(X14_IMPACT_MERGE_TOL='0.01')")
    assert r.returncode != 0 and "X14_IMPACT_MERGE_TOL='0.01' is set, but" in r.stderr, r.stderr[-3000:]
    for value in (1e-3, 0, 0.0):   # set to a positive value or to zero: a body-only model refuses it the same way
        r = _load_merge(body_copy(tmp_path, f"noobj{value}.dnmodel", {"impact_merge_tol": value}))
        assert r.returncode != 0 and "need a model with objects" in r.stderr, (value, r.stderr[-3000:])


def test_the_merge_fraction_alone_builds_no_cap_flag(tmp_path):
    """the sweep cap's flag and latch (options.impact_cap_built_in; the engine's impact_option) exist only in a build with
    impact_iterations or impact_tolerance: impact_merge_tol alone leaves them out, as the kernel does"""
    for opt, want in (({"impact_merge_tol": 1e-3}, False), ({"impact_iterations": 500}, True), ({"impact_tolerance": 1e-4}, True),
                      ({"impact_iterations": 500, "impact_merge_tol": 1e-3}, True), (None, False)):
        code = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\nimport diffneusim as dn\nfrom diffneusim import options\n"
                f"dn.Model.load({str(obj_model(tmp_path, 'cap%d.dnmodel' % len(str(opt)), opt))!r})\nprint('RESULT', options.impact_cap_built_in())")
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT)),
                           capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout.split("RESULT ", 1)[1].strip() == str(want), (opt, r.stdout, r.stderr[-2000:])


def test_merge_fraction_is_locked_once_an_objects_extension_is_loaded(tmp_path):
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\nimport diffneusim as dn\nfrom diffneusim import options\n"
            f"dn.Model.load({str(obj_model(tmp_path, 'lock.dnmodel'))!r})\noptions.lock_impact()\noptions.set(X14_IMPACT_MERGE_TOL='0.001')")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT)),
                       capture_output=True, text=True)
    assert r.returncode != 0 and "could not take effect" in r.stderr and "X14_IMPACT_MERGE_TOL" in r.stderr, r.stderr[-3000:]


def test_objects_build_name_hashes_the_merge_flag(tmp_path):
    o0 = _stub(obj_model(tmp_path, "mu.dnmodel"), objects=1)
    om = _stub(obj_model(tmp_path, "mm.dnmodel", {"impact_merge_tol": 1e-3}), objects=1)
    oc = _stub(obj_model(tmp_path, "mc.dnmodel", {"impact_iterations": 500, "impact_merge_tol": 1e-3}), objects=1)
    assert len({o0["name"], om["name"], oc["name"]}) == 3
    assert "-DD16_X14_IMPACT_MERGE_TOL=0.001" in om["flags"] and not any("MERGE" in f for f in o0["flags"])
    for r in (om, oc):
        assert r["hashed"] == r["flags"] and r["compiled"][r["name"]] == r["flags"]
    b = _stub(obj_model(tmp_path, "mb.dnmodel", {"impact_merge_tol": 1e-3}), objects=None)   # a body build takes no impact flag
    assert not any("IMPACT" in f for f in b["flags"])


def test_tape_impact_cap_flag_routing_and_header():
    """kTapeImpactCap (1 << 16) in tape.h and step14.py: distinct adjoint bit 16 routing, fail-fast refusal on mismatched records,
    both float32 and float64 tapes (CPU only)"""
    import re

    tape_h = (ROOT / "diffneusim" / "core" / "soft" / "tape.h").read_text(encoding="utf-8")
    assert re.search(r"\bkTapeImpactCap\s*=\s*1u\s*<<\s*16\b", tape_h)

    code = r'''
import re, sys
sys.path.insert(0, {root!r})
import torch
import diffneusim as dn
dn.Model.load({body!r})
from diffneusim.engine.step14 import Step14, Step14Obj, Window14

assert Window14.kTapeImpactCap == (1 << 16) and Window14.kAdjImpactCap == 16

def _run_route(rec_flags_rows, adj_bit, dtype, on_flag="drop_world", obj_path=False):
    n, nsub = len(rec_flags_rows), len(rec_flags_rows[0])
    win = Window14.__new__(Window14)
    win.flag_word = 1
    win.H, win.t, win.n_windows = 1, 1, 0
    win.allow_diverged, win.diverged, win.diverged_grad = False, [], "drop"
    win.div_last = torch.full((n,), -1, dtype=torch.int32)
    win.caller_marked = torch.zeros(n, dtype=torch.bool)
    win.engine_marked = torch.zeros(n, dtype=torch.bool)
    win.flags = torch.zeros(n, dtype=torch.int32)
    win.on_flag, win.max_dropped = on_flag, 10
    win.drop = torch.zeros(n, dtype=torch.int32) if on_flag == "drop_world" else None
    win.dropped, win.n_dropped = [], 0
    win.flag_dump = None
    win.capped_gradients = "keep"
    win.capped = torch.zeros(n, dtype=torch.int32)
    win.cap_capped = torch.zeros(1, n, dtype=torch.bool)
    win.cap_dropped = torch.zeros(1, n, dtype=torch.bool)
    win.capped_log, win.n_capped, win.n_capped_dropped = [], 0, 0
    win.fib_capped = torch.zeros(1, n, dtype=torch.bool)
    win._fib_on, win.fibre_capped_log, win.n_fibre_capped = False, [], 0
    win.imp_capped = torch.zeros(1, n, dtype=torch.bool)
    win._imp_on, win.impact_capped_log, win.n_impact_capped = False, [], 0

    rec = torch.zeros(1, nsub, n, 4, dtype=dtype)
    iv = torch.int32 if dtype == torch.float32 else torch.int64
    rv = rec[0, :, :, win.flag_word].view(iv)
    for w_i, sub_fls in enumerate(rec_flags_rows):
        for s_i, fl_val in enumerate(sub_fls):
            rv[s_i, w_i] = int(fl_val)
    win.rec = rec

    class DummyChart:
        nv = 6

    class DummyEng:
        timer = None

        def adjoint_mus_raw(self, *a, **kw):
            fl = torch.zeros(nsub, n, dtype=torch.int32)
            fl[0] = torch.tensor(adj_bit, dtype=torch.int32)
            q_g = torch.ones(n, 7, dtype=dtype)
            v_g = torch.ones(n, 6, dtype=dtype)
            m_g = torch.ones(n, 2, dtype=dtype)
            return q_g, v_g, m_g, m_g.clone(), m_g.clone(), fl

    class DummyCtx:
        eng = DummyEng()
        slot = 0
        C = DummyChart()
        sens = None
        mread, qfrc, nx = False, False, 0   # (Step14.forward's: no per-muscle read, no torque actuators, no further input)
        pk = None
        coupled = torch.zeros(nsub, n, dtype=torch.int32)

    DummyCtx.win = win
    q = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]] * n, dtype=dtype)
    m = torch.zeros(n, 2, dtype=dtype)
    oq = q[:, None, :].clone()
    DummyCtx.saved_tensors = (q, m, m, q, m, oq, oq) if obj_path else (q, m, m, q, m)
    if obj_path:
        out = Step14Obj._backward(DummyCtx, torch.ones_like(q), torch.ones(n, 6, dtype=dtype),
                                  None, None, None, torch.ones_like(oq), torch.ones(n, 1, 6, dtype=dtype), None)
    else:
        out = Step14._backward(DummyCtx, torch.ones_like(q), torch.ones(n, 6, dtype=dtype), None, None, None)
    return win, out[0]

def _expect_assert(fn, pattern):
    try:
        fn()
    except AssertionError as exc:
        assert re.search(pattern, str(exc)), (pattern, str(exc))
        return
    raise AssertionError(f"expected AssertionError matching {{pattern!r}}")

ovf_only = 1
imp_cap = 1 | (1 << 16)
bad_cap_no_ovf = 1 << 16

for dtype in (torch.float32, torch.float64):
    for obj_path in (False, True):
        # 1. Impact-cap record drops bit 16 with reason=16; overflow-only record drops bit 4 with reason=4; clean world keeps grad
        win, gq = _run_route([[imp_cap, imp_cap], [ovf_only, ovf_only], [0, 0]], [16, 4, 0], dtype, "drop_world", obj_path)
        win.check()
        assert win.dropped == [dict(window=0, world=0, reason=16), dict(window=0, world=1, reason=4)], win.dropped
        assert bool((gq[0] == 0).all()) and bool((gq[1] == 0).all()) and bool((gq[2] != 0).all())

        # 2. Mixed substeps in one control step (one overflow-only + one impact-cap): both 4 and 16 droppable
        win, _ = _run_route([[ovf_only, imp_cap]], [4 | 16], dtype, "drop_world", obj_path)
        win.check()
        assert win.dropped == [dict(window=0, world=0, reason=20)], win.dropped

        # 3. Spurious bit 16 on overflow-only record or cap-without-overflow record is refused
        for bad_rec in ([[ovf_only, ovf_only]], [[bad_cap_no_ovf, bad_cap_no_ovf]], [[0, 0]]):
            win, _ = _run_route(bad_rec, [16], dtype, "drop_world", obj_path)
            _expect_assert(win.check, r"16: impact sweep cap.*world 0 bits 16")

        # 4. Spurious bit 4 on impact-cap-only record is refused
        win, _ = _run_route([[imp_cap, imp_cap]], [4], dtype, "drop_world", obj_path)
        _expect_assert(win.check, r"world 0 bits 4")

        # 5. Default on_adjoint_flag='raise' refuses bit 16 and names impact sweep cap
        win, _ = _run_route([[imp_cap, imp_cap]], [16], dtype, "raise", obj_path)
        _expect_assert(win.check, r"16: impact sweep cap.*world 0 bits 16")

print("TAPE_IMPACT_CAP_ROUTING_OK")
'''
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT))
    r = subprocess.run([sys.executable, "-c", code.format(root=str(ROOT), body=BODY)],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "TAPE_IMPACT_CAP_ROUTING_OK" in r.stdout, f"stderr:\n{r.stderr}\nstdout:\n{r.stdout}"


def test_l3_tape_overflow_and_adj14_cpu_standin(tmp_path):
    """Compile real l3.cuh HandRows::tape_overflow and adj14.cuh k_adj14 through the CPU fiber shim:
    - with -DD16_X14_IMPACT_ITERS=50: hand counts[3]==3 writes kTapeOverflow|kTapeImpactCap and k_adj14 emits flag 16;
      hand counts[3]==1 writes kTapeOverflow only and k_adj14 emits flag 4
    - without IMPACT flags (default): hand counts[3]==3 writes kTapeOverflow only and k_adj14 emits flag 4 (bit-for-bit unchanged)"""
    import shutil
    if shutil.which("g++") is None or sys.platform == "win32":
        pytest.skip("needs Linux/macOS g++ for fiber shim")

    harness = r'''
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include "soft/gpu/generated/body_a944653edd64_mmfloor_rampsb3l_n6t12.cuh"
#include "soft/gpu/body14.cuh"
#include "soft/gpu/l3.cuh"
#undef __shared__
#define __shared__
#include "soft/gpu/adj14.cuh"

namespace d16::adj14 { alignas(16) unsigned char smem[65536]; }

struct TestOpts : js::soft::gpu::l3::ImplicitFastOpts {
  static constexpr bool kEuler = true;
  static constexpr int kNq = D16_BODY_NQ;
  static constexpr int kNpose = D16_BODY_NPOSE;
  static constexpr int kNmus = D16_BODY_NM;
};

int main() {
  using namespace js::soft;
  using namespace js::soft::gpu::l3;
  constexpr int NV = D16_BODY_NV, NC = 64, NRH = 255, KD = 16;
  constexpr HandLayout H = hand_layout(NV, NC, NRH, KD);
  constexpr TapeLayout TL = d16::adj14::TL14;
  std::vector<float> hand(H.words, 0.0f), tape(2 * TL.words, 0.0f);
  Args<float> A{};
  A.tape = tape.data();
  A.tape_stride = TL.words;
  HandRows<float, NV, 128, NC, NRH, KD, TestOpts> R{};
  R.rec = hand.data();
  R.ncon = 5; R.nefc = 26; R.nlim = 0;

  // World 0: contact/row overflow (counts[3] = 1u)
  tape_put_u(hand.data(), H.counts + 3, 1u);
  R.tape_overflow(A, 0, 0);
  const uint32_t f_ovf = tape_get_u(tape.data(), TL.flags);

  // World 1: impact sweep cap (counts[3] = 3u)
  tape_put_u(hand.data(), H.counts + 3, 3u);
  R.tape_overflow(A, 1, 0);
  const uint32_t f_cap = tape_get_u(tape.data() + TL.words, TL.flags);

  std::vector<float> wq(2 * NV, 1.0f), wv(2 * NV, 1.0f), qbar(2 * NV, 0.0f), vbar(2 * NV, 0.0f);
  int adj_flags[2] = {-1, -1};
  for (int w = 0; w < 2; ++w) {
    blockIdx.x = static_cast<unsigned>(w);
    cpu_cuda::run_warp([&](int lane) {
      threadIdx.x = static_cast<unsigned>(lane);
      d16::adj14::k_adj14<float>(nullptr, tape.data(), 0, TL.words, 1, 2, 0.002f,
                                 wq.data(), wv.data(), qbar.data(), vbar.data(), nullptr, adj_flags, nullptr);
    });
  }

  std::printf("%u %u %d %d %d\n", f_ovf, f_cap, TL.words, adj_flags[0], adj_flags[1]);
  return 0;
}
'''
    cpp = tmp_path / "l3_ovf.cpp"
    cpp.write_text(harness, encoding="utf-8")
    inc = [
        "-I", str(ROOT / "diffneusim" / "core" / "cpu_engine" / "fiber"),
        "-I", str(ROOT / "diffneusim" / "core"),
        "-I", str(ROOT / "diffneusim" / "core" / "include"),
        "-I", str(ROOT / "diffneusim" / "core" / "soft" / "gpu"),
    ]
    k_ovf, k_cap = 1, 1 << 16
    words = []
    for tag, extra in (("def", []), ("opt", ["-DD16_X14_IMPACT_ITERS=50"])):
        exe = tmp_path / f"l3_ovf_{tag}"
        rc = subprocess.run(["g++", "-std=c++17", "-O2", *extra, *inc, str(cpp), "-o", str(exe)], capture_output=True, text=True)
        assert rc.returncode == 0, f"compile ({tag}) failed:\n{rc.stderr}"
        rr = subprocess.run([str(exe)], capture_output=True, text=True)
        assert rr.returncode == 0, rr.stderr
        f_ovf, f_cap, tl_words, af0, af1 = (int(x) for x in rr.stdout.strip().split())
        words.append(tl_words)
        assert (f_ovf & k_ovf) != 0 and (f_ovf & k_cap) == 0 and af0 == 4, (tag, f_ovf, af0)
        if tag == "def":
            assert (f_cap & k_ovf) != 0 and (f_cap & k_cap) == 0 and af1 == 4, (tag, f_cap, af1)
        else:
            assert (f_cap & k_ovf) != 0 and (f_cap & k_cap) != 0 and af1 == 16, (tag, f_cap, af1)
    assert words[0] == words[1], words
