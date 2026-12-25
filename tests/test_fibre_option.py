"""The model's fibre option (a .dnmodel's "option": {"fibre_tolerance": tol, "fibre_iterations": N}): the step's Millard fibre solve runs
the fixed count's iterations and, a fibre whose residual before the last of them was at or above tol (F_max units), on until
|R| < tol or N projected Newton iterations in all (N past the fixed count),
and a fibre that ends at the cap flags its world. This file checks the option block and Model.load (no GPU); tests/test_fibre_option_gpu.py
the engine.
  - a copy of a shipped model with both keys resolves to its body; one key alone, and a value that is not a positive number (tolerance)
    or a positive integer (cap), are refused
  - the loaders' check: a build whose readback is not what its flags ask for is refused
  - Model.load of a copy with the option sets X14_FIBRE_TOL / X14_FIBRE_ITERS (the engine's flags and m.fibre follow); the shipped model
    sets neither (the fixed count, m.fibre (0.0, 0))
  - the option comes only from the model file: X14_FIBRE_TOL set directly is refused unless the model's option block carries it
  - a cap at or below the fixed count (ENGINE14_KFIB) is refused

    python -m pytest tests/test_fibre_option.py -q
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
    p = copy_with(tmp_path, "f.dnmodel", lambda d: d.update(option={"fibre_tolerance": 1e-5, "fibre_iterations": 20}))
    assert resolve_body(p) == (BODY, p)
    assert model_option(p) == {"fibre_tolerance": 1e-5, "fibre_iterations": 20}


def test_refusals(tmp_path):
    for i, bad in enumerate(({"fibre_tolerance": 1e-5}, {"fibre_iterations": 20})):
        p = copy_with(tmp_path, f"one{i}.dnmodel", lambda d, b=bad: d.update(option=b))
        with pytest.raises(AssertionError, match="go together"):
            model_option(p)
    for i, tol in enumerate((0, -1e-5, float("inf"), True, "1e-5")):
        p = copy_with(tmp_path, f"tol{i}.dnmodel", lambda d, t=tol: d.update(option={"fibre_tolerance": t, "fibre_iterations": 20}))
        with pytest.raises(AssertionError, match="fibre_tolerance is a positive number"):
            model_option(p)
    for i, it in enumerate((0, 20.0, True, "20")):
        p = copy_with(tmp_path, f"it{i}.dnmodel", lambda d, n=it: d.update(option={"fibre_tolerance": 1e-5, "fibre_iterations": n}))
        with pytest.raises(AssertionError, match="fibre_iterations is a positive integer"):
            model_option(p)


def test_build_readback_mismatch_refused():
    """the loaders' check (engine14.load_ext, cpu_lib.build): a build's fibre readback against its flags"""
    assert options.check_fibre(0.0, 0, ["-O3"], "b") == (0.0, 0)
    assert options.check_fibre(1e-05, 20, ["-DD16_X14_FIBRE_TOL=1e-05", "-DD16_X14_FIBRE_ITERS=20"], "b") == (1e-05, 20)
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_fibre(0.0, 0, ["-DD16_X14_FIBRE_TOL=1e-05", "-DD16_X14_FIBRE_ITERS=20"], "b")
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_fibre(1e-05, 20, [], "b")
    with pytest.raises(AssertionError, match="the fibre flags"):
        options.check_fibre(1e-05, 20, ["-DD16_X14_FIBRE_TOL=1e-05"], "b")


def _load(model, pre=""):
    """Model.load in a fresh process (the options are per process): its fibre options, m.fibre and the engine's fibre flags"""
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\n{pre}\nimport diffneusim as dn\nfrom diffneusim import options\n"
            f"m = dn.Model.load({str(model)!r})\nfrom diffneusim.engine import engine14 as E\n"
            f"print('RESULT', options.value('X14_FIBRE_TOL'), options.value('X14_FIBRE_ITERS'), m.fibre, E.FIBRE_FLAGS)")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_model_load_sets_the_option(tmp_path):
    p = copy_with(tmp_path, "f.dnmodel", lambda d: d.update(option={"fibre_tolerance": 1e-5, "fibre_iterations": 20}))
    r = _load(p)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT 1e-05 20 (1e-05, 20) ['-DD16_X14_FIBRE_TOL=1e-05', '-DD16_X14_FIBRE_ITERS=20']" in r.stdout, r.stdout
    r = _load(BODY)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT None None (0.0, 0) []" in r.stdout, r.stdout


def test_model_load_refuses_the_option_set_directly(tmp_path):
    r = _load(BODY, pre="import diffneusim.options as o; o.set(X14_FIBRE_TOL='1e-05', X14_FIBRE_ITERS='20')")
    assert r.returncode != 0 and "X14_FIBRE_TOL='1e-05' is set, but" in r.stderr and "comes from its model file" in r.stderr, \
        r.stderr[-3000:]
    p = copy_with(tmp_path, "f.dnmodel", lambda d: d.update(option={"fibre_tolerance": 1e-5, "fibre_iterations": 20}))
    r = _load(p, pre="import diffneusim.options as o; o.set(X14_FIBRE_TOL='1e-05', X14_FIBRE_ITERS='30')")
    assert r.returncode != 0 and "X14_FIBRE_ITERS='30' is set, but" in r.stderr, r.stderr[-3000:]
    r = _load(p, pre="import diffneusim.options as o; o.set(X14_FIBRE_TOL='1e-05', X14_FIBRE_ITERS='20')")
    assert r.returncode == 0, r.stderr[-3000:]


def test_cap_past_the_fixed_count(tmp_path):
    """the option's fibre runs the fixed count's iterations (ENGINE14_KFIB, 6) first, so a cap at or below that count is refused"""
    p = copy_with(tmp_path, "f6.dnmodel", lambda d: d.update(option={"fibre_tolerance": 1e-5, "fibre_iterations": 6}))
    r = _load(p)
    assert r.returncode != 0 and "must exceed the fixed count ENGINE14_KFIB=6" in r.stderr, r.stderr[-3000:]
    p = copy_with(tmp_path, "f7.dnmodel", lambda d: d.update(option={"fibre_tolerance": 1e-5, "fibre_iterations": 7}))
    r = _load(p)
    assert r.returncode == 0, r.stderr[-3000:]
