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

    python -m pytest tests/test_substep_option.py -q
"""
import json
import pathlib
import subprocess
import sys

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

