"""The substep's contact capacity in the model file: a .dnmodel's "option": {"nconmax": C, "njmax": R} (MuJoCo's <size nconmax njmax>)
builds the engine at C contacts and R constraint rows per substep (X14_CAPACITY "C/R"); without the block, 64/255, as before.
  - the block resolves to its body; nconmax and njmax go together, as integers of the capacities the engine builds: 64 / 255, or 96,
    128, 160 or 192 contacts with 287..1023 rows one short of a 32-row word
  - Model.load sets X14_CAPACITY from the block (the engine's capacity and m.capacity follow) and refuses another X14_CAPACITY set
    directly, with no block too (a run's capacity is its model file's); the same value set directly is accepted
  - a build whose capacity readback is not the one its flags ask for is refused (engine14.load_ext's check)
The engine at 192 / 831: tests/test_capacity_wide_gpu.py.

    python -m pytest tests/test_capacity_option.py -q      (CPU only)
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


def copy_with(tmp_path, name, option):
    d = read_model(body_path(BODY))
    d["option"] = option
    p = tmp_path / name
    p.write_bytes(json.dumps(d).encode())
    return p


def test_block_resolves_and_is_checked(tmp_path):
    p = copy_with(tmp_path, "c.dnmodel", {"nconmax": 192, "njmax": 831})
    assert resolve_body(p) == (BODY, p)
    assert model_option(p) == {"nconmax": 192, "njmax": 831}
    for ok in ((64, 255), (96, 287), (128, 511), (160, 639), (192, 831), (192, 1023)):
        model_option(copy_with(tmp_path, f"ok{ok[0]}_{ok[1]}.dnmodel", {"nconmax": ok[0], "njmax": ok[1]}))
    with pytest.raises(AssertionError, match="go together"):
        model_option(copy_with(tmp_path, "one.dnmodel", {"nconmax": 192}))
    for i, (nc, nr) in enumerate(((256, 831), (192, 830), (192, 1055), (100, 511), (64, 511), (192, 255), (192.0, 831), (True, 831),
                                  (192, "831"))):
        with pytest.raises(AssertionError, match="nconmax"):
            model_option(copy_with(tmp_path, f"bad{i}.dnmodel", {"nconmax": nc, "njmax": nr}))


def test_build_readback_mismatch_refused():
    assert options.check_capacity([64, 255], ["-O3"], "b") == (64, 255)
    assert options.check_capacity([192, 831], ["-DD16_X14_CAP_EXT", "-DD16_X14_NC=192", "-DD16_X14_NR=831"], "b") == (192, 831)
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_capacity([128, 511], ["-DD16_X14_CAP_EXT", "-DD16_X14_NC=192", "-DD16_X14_NR=831"], "b")
    with pytest.raises(AssertionError, match="stale or foreign build"):
        options.check_capacity([192, 831], [], "b")


def _load(model, pre=""):
    """Model.load in a fresh process (the options are per process): X14_CAPACITY, m.capacity and the engine's capacity"""
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\n{pre}\nimport diffneusim as dn\nfrom diffneusim import options\n"
            f"m = dn.Model.load({str(model)!r})\nfrom diffneusim.engine import engine14 as E\n"
            f"print('RESULT', options.value('X14_CAPACITY'), m.capacity, E.CAPACITY, E.CAP_EXT, E.NBIG)")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_model_load_sets_the_capacity(tmp_path):
    r = _load(copy_with(tmp_path, "c.dnmodel", {"nconmax": 192, "njmax": 831}))
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT 192/831 (192, 831) (192, 831) True 3" in r.stdout, r.stdout
    r = _load(copy_with(tmp_path, "c128.dnmodel", {"nconmax": 128, "njmax": 511}))
    assert r.returncode == 0 and "RESULT 128/511 (128, 511) (128, 511) True 2" in r.stdout, (r.stdout, r.stderr[-3000:])
    r = _load(BODY)
    assert r.returncode == 0 and "RESULT 64/255 (64, 255) (64, 255) False 1" in r.stdout, (r.stdout, r.stderr[-3000:])


def test_model_load_and_an_explicit_capacity(tmp_path):
    p = copy_with(tmp_path, "c.dnmodel", {"nconmax": 192, "njmax": 831})
    r = _load(p, pre="import diffneusim.options as o; o.set(X14_CAPACITY='128/511')")
    assert r.returncode != 0 and "X14_CAPACITY='128/511' is set, but" in r.stderr, r.stderr[-3000:]
    r = _load(p, pre="import diffneusim.options as o; o.set(X14_CAPACITY='192/831')")
    assert r.returncode == 0 and "RESULT 192/831 (192, 831)" in r.stdout, r.stderr[-3000:]
    r = _load(BODY, pre="import diffneusim.options as o; o.set(X14_CAPACITY='192/831')")   # no block: 64/255, so refused
    assert r.returncode != 0 and "X14_CAPACITY='192/831' is set, but" in r.stderr and "nconmax" in r.stderr, r.stderr[-3000:]
    r = _load(BODY, pre="import diffneusim.options as o; o.set(X14_CAPACITY='64/255')")    # the default, set directly: no change
    assert r.returncode == 0 and "RESULT 64/255 (64, 255) (64, 255) False 1" in r.stdout, r.stderr[-3000:]
