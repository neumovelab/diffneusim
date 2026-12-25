"""The model's substep option (a .dnmodel's "option": {"timestep": h, "nsub": N}): the control step runs N substeps of h seconds in place of
the law's 5 of 2 ms, its duration unchanged. This file checks the option block, Model.load and the engine's checks at import (no GPU);
tests/test_substep_option_gpu.py the engine.
  - a copy of a shipped model with both keys resolves to its body; one key alone, and a value that is not a positive number (timestep)
    or a positive integer (nsub), are refused
  - the loaders' check: a build whose readback is not what its flags ask for (else the law's) is refused
  - Model.load of a copy with the option sets X14_TIMESTEP / X14_NSUB (the engine's flags, DT, NSUB, the divergence bound and m.timestep,
    m.nsub follow); the shipped model sets neither (5 of 0.002 s)
  - the option comes only from the model file: X14_TIMESTEP set directly is refused unless the model's option block carries it
  - a control step of another duration, and a timestep over half the law's smallest solref time constant, are refused
  - a model with objects and the option is refused
  - control_timestep, the third key, states another control step: its checks (a positive number, with the other two, nsub x timestep
    equal to it exactly as decimal numbers), and Model.load's m.control_timestep, settings and X14_CONTROL_TIMESTEP, which comes only
    from the model file and is no compiler flag
  - the CPU engine's activation alone (X14Cpu.act, act_vjp) takes the library's substep when no dt is given
  - the viewer's live simulation (engine/live14.py) runs its model file's substep (10 x 1 ms, and 8 x 0.5 ms with a control_timestep of
    4 ms), and refuses another substep or control step set in the process, and a model whose substeps do not make its control step

    python -m pytest tests/test_substep_option.py -q
"""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim import options  # noqa: E402
from diffneusim.model import body_path, model_option, read_model, resolve_body  # noqa: E402

BODY = "M356C-SRC"


def copy_with(tmp_path, name, change):
    """a copy of BODY's .dnmodel (plain JSON) with change(d) applied"""
    d = read_model(body_path(BODY))
    change(d)
    p = tmp_path / name
    p.write_bytes(json.dumps(d).encode())
    return p


def test_copy_resolves_to_its_body(tmp_path):
    p = copy_with(tmp_path, "s.dnmodel", lambda d: d.update(option={"timestep": 0.0025, "nsub": 4}))
    assert resolve_body(p) == (BODY, p)
    assert model_option(p) == {"timestep": 0.0025, "nsub": 4}


def test_refusals(tmp_path):
    for i, bad in enumerate(({"timestep": 0.0025}, {"nsub": 4})):
        p = copy_with(tmp_path, f"one{i}.dnmodel", lambda d, b=bad: d.update(option=b))
        with pytest.raises(AssertionError, match="go together"):
            model_option(p)
    for i, h in enumerate((0, -0.0025, float("inf"), True, "0.0025")):
        p = copy_with(tmp_path, f"h{i}.dnmodel", lambda d, t=h: d.update(option={"timestep": t, "nsub": 4}))
        with pytest.raises(AssertionError, match="timestep is a positive number"):
            model_option(p)
    for i, n in enumerate((0, 4.0, True, "4")):
        p = copy_with(tmp_path, f"n{i}.dnmodel", lambda d, k=n: d.update(option={"timestep": 0.0025, "nsub": k}))
        with pytest.raises(AssertionError, match="nsub is a positive integer"):
            model_option(p)


def test_build_readback_mismatch_refused():
    """the loaders' check (engine14.load_ext, cpu_lib.build): a build's substep readback against its flags, else the law's"""
    law = (0.002, 5)
    assert options.check_substeps(0.002, 5, law, ["-O3"], "b") == law
    assert options.check_substeps(0.0025, 4, law, ["-DD16_X14_TIMESTEP=0.0025", "-DD16_X14_NSUB=4"], "b") == (0.0025, 4)
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_substeps(0.002, 5, law, ["-DD16_X14_TIMESTEP=0.0025", "-DD16_X14_NSUB=4"], "b")
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_substeps(0.0025, 4, law, [], "b")
    with pytest.raises(AssertionError, match="the substep flags"):
        options.check_substeps(0.0025, 4, law, ["-DD16_X14_TIMESTEP=0.0025"], "b")


def _load(model, pre=""):
    """Model.load in a fresh process (the options are per process): its substep options, m.timestep / m.nsub, the engine's flags and
    constants and the divergence bound"""
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\n{pre}\nimport diffneusim as dn\nfrom diffneusim import options\n"
            f"m = dn.Model.load({str(model)!r})\nfrom diffneusim.engine import engine14 as E, divergence as D\n"
            f"print('RESULT', options.value('X14_TIMESTEP'), options.value('X14_NSUB'), m.timestep, m.nsub, E.SUBSTEP_FLAGS, E.DT, E.NSUB, "
            f"D.H, E.DT_LAW, E.NSUB_LAW)")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_model_load_sets_the_option(tmp_path):
    p = copy_with(tmp_path, "s.dnmodel", lambda d: d.update(option={"timestep": 0.0025, "nsub": 4}))
    r = _load(p)
    assert r.returncode == 0, r.stderr[-3000:]
    assert ("RESULT 0.0025 4 0.0025 4 ['-DD16_X14_TIMESTEP=0.0025', '-DD16_X14_NSUB=4'] 0.0025 4 0.0025 0.002 5" in r.stdout), r.stdout
    r = _load(BODY)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT None None 0.002 5 [] 0.002 5 0.002 0.002 5" in r.stdout, r.stdout


def test_model_load_refuses_the_option_set_directly(tmp_path):
    r = _load(BODY, pre="import diffneusim.options as o; o.set(X14_TIMESTEP='0.0025', X14_NSUB='4')")
    assert r.returncode != 0 and "X14_TIMESTEP='0.0025' is set, but" in r.stderr and "come from its model file" in r.stderr, \
        r.stderr[-3000:]
    p = copy_with(tmp_path, "s.dnmodel", lambda d: d.update(option={"timestep": 0.0025, "nsub": 4}))
    r = _load(p, pre="import diffneusim.options as o; o.set(X14_TIMESTEP='0.0025', X14_NSUB='5')")
    assert r.returncode != 0 and "X14_NSUB='5' is set, but" in r.stderr, r.stderr[-3000:]
    r = _load(p, pre="import diffneusim.options as o; o.set(X14_TIMESTEP='0.0025', X14_NSUB='4')")
    assert r.returncode == 0, r.stderr[-3000:]


def test_engine_checks_at_import(tmp_path):
    """the control step keeps the law's duration (5 x 2 ms), and the timestep is at most half the law's smallest solref time constant
    (M356C's contact variant: 0.00754 s), where refsafe leaves the build's precomputed contact terms as they are"""
    p = copy_with(tmp_path, "d.dnmodel", lambda d: d.update(option={"timestep": 0.003, "nsub": 4}))
    r = _load(p)
    assert r.returncode != 0 and "the control step's duration is the law's" in r.stderr, r.stderr[-3000:]
    p = copy_with(tmp_path, "r.dnmodel", lambda d: d.update(option={"timestep": 0.005, "nsub": 2}))
    r = _load(p)
    assert r.returncode != 0 and "under 2 x 0.005" in r.stderr, r.stderr[-3000:]
    p = copy_with(tmp_path, "ok.dnmodel", lambda d: d.update(option={"timestep": 0.001, "nsub": 10}))
    r = _load(p)
    assert r.returncode == 0, r.stderr[-3000:]


def test_control_timestep_block(tmp_path):
    good = [(0.0005, 8, 0.004), (0.0007, 6, 0.0042), (0.002, 5, 0.01), (0.0005, 40, 0.02), (0.0001, 3, 0.0003)]
    assert 0.0001 * 3 != 0.0003   # the binary product rounds (0.00030000000000000003): the comparison is of the decimals as written
    for i, (h, n, c) in enumerate(good):
        o = {"timestep": h, "nsub": n, "control_timestep": c}
        assert model_option(copy_with(tmp_path, f"g{i}.dnmodel", lambda d, o=o: d.update(option=o))) == o
    bad = [({"control_timestep": 0.004}, "control_timestep needs timestep and nsub"),
           ({"timestep": 0.0005, "control_timestep": 0.004}, "go together"),
           ({"timestep": 0.0005, "nsub": 8, "control_timestep": 0.005}, "nsub 8 x timestep 0.0005 = 0.0040 s is not the control_timestep 0.005"),
           ({"timestep": 1 / 3000, "nsub": 12, "control_timestep": 0.004}, "is not the control_timestep 0.004"),
           ({"timestep": 0.0005, "nsub": 8, "control_timestep": 0.004 * (1 + 1e-13)}, "is not the control_timestep")]
    bad += [({"timestep": 0.0005, "nsub": 8, "control_timestep": c}, "control_timestep is a positive number")
            for c in (0, -0.004, float("inf"), float("nan"), True, "0.004", None)]
    for i, (o, match) in enumerate(bad):
        with pytest.raises(AssertionError, match=match):
            model_option(copy_with(tmp_path, f"b{i}.dnmodel", lambda d, o=o: d.update(option=o)))


def _load_control(model, pre=""):
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\n{pre}\nimport diffneusim as dn\nfrom diffneusim import options\n"
            f"m = dn.Model.load({str(model)!r})\nfrom diffneusim.engine import engine14 as E\n"
            f"o = dn.settings(m)['option']\n"
            f"print('RESULT', options.value('X14_CONTROL_TIMESTEP'), m.timestep, m.nsub, m.control_timestep, E.CONTROL_DT, "
            f"o['control_timestep'], E.SUBSTEP_FLAGS)")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_control_timestep_load(tmp_path):
    p = copy_with(tmp_path, "c.dnmodel", lambda d: d.update(option={"timestep": 0.0005, "nsub": 8, "control_timestep": 0.004}))
    r = _load_control(p)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT 0.004 0.0005 8 0.004 0.004 0.004 ['-DD16_X14_TIMESTEP=0.0005', '-DD16_X14_NSUB=8']" in r.stdout, r.stdout
    r = _load_control(BODY)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT None 0.002 5 0.01 0.01 0.01 []" in r.stdout, r.stdout
    # without the key the control step is the law's: the same substeps are refused, and the message names the key
    q = copy_with(tmp_path, "n.dnmodel", lambda d: d.update(option={"timestep": 0.0005, "nsub": 8}))
    r = _load_control(q)
    assert r.returncode != 0 and "without control_timestep the control step's duration is the law's" in r.stderr, r.stderr[-3000:]
    # the key comes from the model file only
    r = _load_control(q, pre="import diffneusim.options as o; o.set(X14_TIMESTEP='0.0005', X14_NSUB='8', X14_CONTROL_TIMESTEP='0.004')")
    assert r.returncode != 0 and "X14_CONTROL_TIMESTEP='0.004' is set, but" in r.stderr, r.stderr[-3000:]
    # the refsafe bound holds at another control step too
    p = copy_with(tmp_path, "t.dnmodel", lambda d: d.update(option={"timestep": 0.004, "nsub": 1, "control_timestep": 0.004}))
    r = _load_control(p)
    assert r.returncode != 0 and "under 2 x 0.004" in r.stderr, r.stderr[-3000:]


def test_objects_refused(tmp_path):
    from diffneusim import objects as O
    pair = dict(condim=3, friction=0.7, solref=(0.02, 1.0), solimp=(0.9, 0.95, 0.001, 0.5, 2.0), margin=0.002, gap=0.0)
    p = O.write_model(tmp_path / "os.dnmodel", BODY, [O.Object.sphere("sphere0", radius=0.1, mass=1.0)],
                      [dict(object="sphere0", with_="floor", law="soft", **pair)], option={"timestep": 0.0025, "nsub": 4})
    r = _load(p)
    assert r.returncode != 0 and "a body without objects" in r.stderr, r.stderr[-3000:]


# ---------------------------------------------------------------------------------------------------------------------------------
# the CPU engine and the viewer at the option's substep (the MJCF test body of tests/test_mjcf_muscles.py, built for the CPU; float64)

def _mjcf_body(tmp_path, option=None):
    """the MJCF test body's directory, its model file carrying `option` (the body's own file, which its body.toml names)"""
    pytest.importorskip("mujoco")
    sys.path.insert(0, str(ROOT / "tests"))
    import test_mjcf_muscles as TM
    out, _ = TM.compile_body(tmp_path / "body", ext=TM.extension())
    if option is not None:
        mp = pathlib.Path(out["model"])
        head, body = mp.read_text(encoding="utf-8").split("\n", 1)
        d = json.loads(body)
        d["option"] = option
        mp.write_bytes((head + "\n" + json.dumps(d, indent=1) + "\n").encode())
    return out


def _run_cpu(code, tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    import test_external_body as T
    return json.loads(T._run_py(code, cache_dir=tmp_path / "cache").split("RESULT ", 1)[1])


def test_cpu_activation_takes_the_library_substep(tmp_path):
    """X14Cpu.act and act_vjp without dt take one activation step of the library's substep (1 ms here), not the law's 2 ms"""
    out = _mjcf_body(tmp_path)
    code = f"""
import json
import numpy as np
import diffneusim.options as dno
dno.set(DN_CPU_NO_VARINIT="1", X14_TIMESTEP="0.001", X14_NSUB="10")
from diffneusim.engine import cpu_lib, gen_body, x14cpu
from diffneusim.model import read_body_dir
from diffneusim.model.case import read_case
spec = read_body_dir({str(out["body_dir"])!r})
hdr = gen_body.ensure_headers(spec["laws"][spec["tag"]], spec["case"], spec["model"], build=spec["build"])
lib = cpu_lib.build(spec["tag"], ["-DD16_X14_MILLARD"] if "law" in read_case(spec["case"]) else [], no_varinit=True,
                    header_root=hdr["header_root"], headers=hdr["headers"])
E = x14cpu.X14Cpu(lib, spec["case"], 1)
rng = np.random.default_rng(3)
u, a0, ab = rng.uniform(0, 1, (3, 4, E.nm))
res = dict(lib_h=E.timestep(), lib_law=E.law_timestep())
for name, dt in (("default", None), ("h", 0.001), ("law", 0.002)):
    a1 = E.act(u, a0) if dt is None else E.act(u, a0, dt=dt)
    ub, abar = E.act_vjp(u, a0, ab) if dt is None else E.act_vjp(u, a0, ab, dt=dt)
    res[name] = [a1.tolist(), ub.tolist(), abar.tolist()]
print("RESULT " + json.dumps(res))
"""
    r = _run_cpu(code, tmp_path)
    assert (r["lib_h"], r["lib_law"]) == (0.001, 0.002), r
    assert r["default"] == r["h"], "act / act_vjp without dt: not the library's substep"
    assert all(np.abs(np.array(x) - np.array(y)).max() > 1e-6 for x, y in zip(r["default"], r["law"]))


@pytest.mark.parametrize("option", [{"timestep": 0.001, "nsub": 10}, {"timestep": 0.0005, "nsub": 8, "control_timestep": 0.004}],
                         ids=["10x1ms", "8x0.5ms_in_4ms"])
def test_viewer_runs_the_models_substep(tmp_path, option):
    """LiveSim14 (the viewer's live simulation) on a model file whose option block has 10 substeps of 1 ms, or 8 of 0.5 ms in a 4 ms
    control step: its library is built with them, fixed_dt is the library's substep, and one step moves the activation by one step of
    it (not 2 ms); an X14_TIMESTEP, or an X14_CONTROL_TIMESTEP, set in the process that is not the model's is refused, and so is the 4 ms
    model without its control_timestep"""
    out = _mjcf_body(tmp_path, option)
    h = option["timestep"]
    code = f"""
import json
import numpy as np
import diffneusim.options as dno
dno.set(DN_CPU_NO_VARINIT="1", DN_VIEW_CPU_F64="1"PRE)
from diffneusim.engine.live14 import LiveSim14
from diffneusim.model import read_body_dir, read_model
spec = read_body_dir({str(out["body_dir"])!r})
L = json.loads(open(spec["law"]).read())
q0 = np.zeros(L["nq"])
q0[2] = 0.93
for b in L["bodies"][1:]:
    if b["jtype"] in ("free", "ball"):
        q0[b["qadr"] + (3 if b["jtype"] == "free" else 0)] = 1.0
sim = LiveSim14(spec["model"], read_model(spec["model"]), q0)
sim.excitation = 0.3
a0 = sim.act_np()
u = np.full((1, sim.nm), 0.3)
sim.step(sim.fixed_dt)
a1 = sim.act_np()
fin = all(sim.step(sim.fixed_dt) is None and sim.finite() for _ in range(99))
want = sim.E.act(u, a0[None], dt=H_)[0]
law = sim.E.act(u, a0[None], dt=0.002)[0]
print("RESULT " + json.dumps(dict(dt=sim.fixed_dt, lib=sim.E.timestep(), err=float(np.abs(a1 - want).max()),
                                  law=float(np.abs(a1 - law).min()), finite=fin, steps=sim.n_steps)))
"""
    code = code.replace("H_", repr(h))
    r = _run_cpu(code.replace("PRE", ""), tmp_path)
    print(f"viewer at the model's substep: {r}")
    assert (r["dt"], r["lib"]) == (h, h), r
    assert r["err"] <= 4 * np.finfo(np.float64).eps and r["law"] > 1e3 * np.finfo(np.float64).eps, r
    assert r["finite"] and r["steps"] == 100, r
    import test_external_body as T
    err = T._run_py(code.replace("PRE", ', X14_TIMESTEP="0.002", X14_NSUB="5"'), cache_dir=tmp_path / "cache", ok=False)
    assert "live14: X14_TIMESTEP / X14_NSUB (0.002, 5) are set in this process" in err, err[-3000:]
    if "control_timestep" not in option:
        return
    pre = ', X14_TIMESTEP="0.0005", X14_NSUB="8", X14_CONTROL_TIMESTEP="0.005"'
    err = T._run_py(code.replace("PRE", pre), cache_dir=tmp_path / "cache", ok=False)
    assert "live14: X14_CONTROL_TIMESTEP='0.005' is set in this process" in err, err[-3000:]
    mp = pathlib.Path(out["model"])   # the same body without its control_timestep: 8 x 0.5 ms is not the law's 10 ms
    head, body = mp.read_text(encoding="utf-8").split("\n", 1)
    d = json.loads(body)
    del d["option"]["control_timestep"]
    mp.write_bytes((head + "\n" + json.dumps(d, indent=1) + "\n").encode())
    err = T._run_py(code.replace("PRE", ""), cache_dir=tmp_path / "cache", ok=False)
    assert "without control_timestep the control step's duration is the law's" in err, err[-3000:]
