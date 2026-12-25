"""A model's option block (a .dnmodel's "option": {"iterations": N}): the 14x Newton solve's iteration cap stays with
the model, as MuJoCo reads iterations from its <option> (README, "Options").
  - a copy of a shipped model with an option block resolves to its body; a copy that differs elsewhere, an unknown option and a value
    that is not a positive integer are refused
  - Model.load of a copy with iterations 12 sets X14_ITERATIONS to 12 (the engine's build flags and m.iterations follow); without
    the block the law's own cap (6 for M356C)
  - the cap comes only from the model file: Model.load refuses an X14_ITERATIONS set directly that the model's option block does not
    carry (another value, or a model without the block), and accepts it when the block carries the same value
  - a build whose cap (its newton_iterations readback) is not the one its flags ask for is refused
The CPU engine's runs at these caps: tests/test_objects_engine_cpu.py (test_model_cap).

    python -m pytest tests/test_model_option.py -q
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


def test_shipped_models_have_no_option():
    """no shipped model sets an option: every body runs its law's own cap"""
    from diffneusim.model import bodies
    for name, p in bodies().items():
        if p.suffix == ".dnmodel":
            assert model_option(p) == {}, name


def test_copy_resolves_to_its_body(tmp_path):
    p = copy_with(tmp_path, "m12.dnmodel", lambda d: d.update(option={"iterations": 12}))
    assert resolve_body(p) == (BODY, p)
    assert model_option(p) == {"iterations": 12}
    assert resolve_body(BODY) == (BODY, body_path(BODY))


def test_refusals(tmp_path):
    other = copy_with(tmp_path, "other.dnmodel", lambda d: (d.update(option={"iterations": 12}), d["bodies"][1].update(mass=1.0)))
    with pytest.raises(AssertionError, match="differs only in its"):
        resolve_body(other)
    for i, bad in enumerate(({"iterations": 0}, {"iterations": 12.0}, {"iterations": True}, {"iterations": "12"})):
        p = copy_with(tmp_path, f"bad{i}.dnmodel", lambda d, b=bad: d.update(option=b))
        with pytest.raises(AssertionError, match="positive integer"):
            model_option(p)
    p = copy_with(tmp_path, "unknown.dnmodel", lambda d: d.update(option={"tolerance": 1e-8}))
    with pytest.raises(AssertionError, match="unknown option"):
        model_option(p)


def test_build_cap_mismatch_refused():
    """the loaders' check (engine14.load_ext, cpu_lib.build): the cap a build reports against the one its flags ask for"""
    assert options.check_iterations(6, 6, ["-O3"], "b") == 6
    assert options.check_iterations(12, 6, ["-DD16_X14_ITERATIONS=12"], "b") == 12
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_iterations(6, 6, ["-DD16_X14_ITERATIONS=12"], "b")
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_iterations(12, 6, [], "b")
    with pytest.raises(AssertionError, match="more than one"):
        options.check_iterations(12, 6, ["-DD16_X14_ITERATIONS=12", "-DD16_X14_ITERATIONS=6"], "b")


def _load(model, pre=""):
    """Model.load in a fresh process (the options are per process): its X14_ITERATIONS, m.iterations and the engine's cap flags"""
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\n{pre}\nimport diffneusim as dn\nfrom diffneusim import options\n"
            f"m = dn.Model.load({str(model)!r})\nfrom diffneusim.engine import engine14 as E\n"
            f"print('RESULT', options.value('X14_ITERATIONS'), m.iterations, E.ITER_FLAGS, m.body)")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_model_load_sets_the_cap(tmp_path):
    p = copy_with(tmp_path, "m12.dnmodel", lambda d: d.update(option={"iterations": 12}))
    r = _load(p)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT 12 12 ['-DD16_X14_ITERATIONS=12'] M356C-SRC" in r.stdout, r.stdout
    r = _load(BODY)
    assert r.returncode == 0, r.stderr[-3000:]
    assert f"RESULT None 6 [] {BODY}" in r.stdout, r.stdout


def test_model_load_refuses_another_explicit_cap(tmp_path):
    p = copy_with(tmp_path, "m12.dnmodel", lambda d: d.update(option={"iterations": 12}))
    r = _load(p, pre="import diffneusim.options as o; o.set(X14_ITERATIONS='6')")
    assert r.returncode != 0 and "X14_ITERATIONS='6' is set, but" in r.stderr and "comes from its model file" in r.stderr, r.stderr[-3000:]


def test_model_load_refuses_a_cap_set_directly(tmp_path):
    """the shipped model (no option block) with X14_ITERATIONS=12 set directly: refused, pointing to the option block"""
    r = _load(BODY, pre="import diffneusim.options as o; o.set(X14_ITERATIONS='12')")
    assert r.returncode != 0 and "X14_ITERATIONS='12' is set, but" in r.stderr and "has no option block" in r.stderr \
        and '"option": {"iterations": 12}' in r.stderr, r.stderr[-3000:]


def test_model_load_accepts_the_same_cap_set_directly(tmp_path):
    p = copy_with(tmp_path, "m12.dnmodel", lambda d: d.update(option={"iterations": 12}))
    r = _load(p, pre="import diffneusim.options as o; o.set(X14_ITERATIONS='12')")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT 12 12 ['-DD16_X14_ITERATIONS=12'] M356C-SRC" in r.stdout, r.stdout
