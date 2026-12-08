"""tests/speed_rule.py, the acceptance rule for a speed change that is not bit for bit: per-world errors against float64, beside
today's and a planted fault's. CPU.

    python -m pytest tests/test_speed_rule.py -q
"""
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from speed_rule import judge, world_error  # noqa: E402

G = torch.Generator().manual_seed(0)
TODAY = 1e-7 * (1 + torch.rand(2048, generator=G, dtype=torch.float64))
PLANT = TODAY + 1e-3                                                         # a dropped term: 1e-3 relative in every world


def test_moved_rounding_passes():
    ok, st = judge(TODAY * 1.3, TODAY, PLANT)
    assert ok and st["plant_refused"], st


def test_added_error_fails():
    assert not judge(TODAY * 2.5, TODAY, PLANT)[0]                           # the median 2.5x today's


def test_one_world_past_the_floor_fails():
    one = TODAY.clone()
    one[7] = 2e-4                                                            # over 10x max(today's, 1e-5)
    ok, st = judge(one, TODAY, PLANT)
    assert not ok and st["worlds_over"] == 1, st
    one[7] = 9e-5                                                            # hundreds of times today's, under 10x the floor
    assert judge(one, TODAY, PLANT)[0]


def test_a_plant_the_rule_passes_fails_the_check():
    ok, st = judge(TODAY * 1.3, TODAY, TODAY * 1.5)
    assert not ok and st["plant_refused"] is False, st


def test_bit_for_bit_needs_no_plant():
    assert judge(TODAY, TODAY, bitwise=True)[0]
    with pytest.raises(AssertionError, match="needs its planted fault"):
        judge(TODAY * 1.3, TODAY)


def test_world_error():
    x64 = torch.randn(64, 3, 4, generator=G, dtype=torch.float64)
    e = world_error(x64.float(), x64)
    assert e.shape == (64,) and float(e.max()) < 1e-7
