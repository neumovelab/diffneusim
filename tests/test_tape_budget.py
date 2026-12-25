"""The tape budget (engine14.tape_budget_bytes, the option X14_TAPE_BUDGET_GB): the budget a tape is planned against and where it came
from, read back into the plan (tape_plan's budget_bytes and budget_source, a Tape's .plan). Each case in a fresh process (the options
are per process). CPU only: the plan reads the record layout from the CPU library.
  - unset: 16 GB, "default"; a plan over it is refused at allocation, naming the option
  - set to 70: 70 GB, "X14_TAPE_BUDGET_GB", and the same plan (12,288 worlds, H32, the objects build's one-object stride) is a full tape
  - a malformed value ("abc", "0", "-5", "nan", "1e3", "") is refused when the tape is planned; in the process environment, refused
    at Model.load as every engine option

    python -m pytest tests/test_tape_budget.py -q
"""
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
REC_WORDS = 1792 + 704   # M356C's record and one object's block (the objects build's stride): 19.6 GB at 12,288 worlds x H32


def _plan(budget=None, env=None):
    pre = "" if budget is None else f"import diffneusim.options as o; o.set(X14_TAPE_BUDGET_GB={budget!r})\n"
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\n{pre}import diffneusim as dn\nm = dn.Model.load('M356C-SRC')\n"
            f"from diffneusim.engine import engine14 as E\np = E.tape_plan(12288, 32, rec_words={REC_WORDS})\n"
            f"print('RESULT', p['mode'], round(p['bytes'] / 1e9, 1), p['budget_bytes'], p['budget_source'])\n"
            f"E.alloc_tape(p, device='meta')\nprint('ALLOCATED')\n")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, **(env or {})})


def test_default_budget():
    r = _plan()
    assert "RESULT checkpoint 19.6 16000000000.0 default" in r.stdout, (r.stdout, r.stderr[-2000:])
    assert r.returncode != 0 and "over the 16 GB budget (default)" in r.stderr and "X14_TAPE_BUDGET_GB" in r.stderr, r.stderr[-2000:]


def test_budget_set_is_applied():
    r = _plan("70")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "RESULT full 19.6 70000000000.0 X14_TAPE_BUDGET_GB" in r.stdout and "ALLOCATED" in r.stdout, r.stdout


@pytest.mark.parametrize("bad", ["abc", "0", "-5", "nan", "1e3", ""])
def test_malformed_budget_refused(bad):
    r = _plan(bad)
    assert r.returncode != 0 and f"X14_TAPE_BUDGET_GB={bad!r}: a positive number of GB" in r.stderr, r.stderr[-2000:]


def test_budget_in_environment_refused():
    r = _plan(env={"X14_TAPE_BUDGET_GB": "70"})
    assert r.returncode != 0 and "set in the process environment" in r.stderr, r.stderr[-2000:]
