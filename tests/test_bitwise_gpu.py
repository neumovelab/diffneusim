"""The default build's bit-for-bit check (tests/bitwise.py), for every change to the engine:
  - must pass: this tree's default build, float32 and float64, equal to the previous release (1.1.1) at every one of 300 control steps
    in each of 4,096 worlds (this card's stored reference); the contact capacity's builds at 128/511 and 192/831 equal to the default
    world by world (the worlds the default held left out)
  - must fail: the same tree with a planted fault that changes only how nvcc compiles the default build (the collision dispatch's
    sphere-ellipsoid branch, which no shipped body takes, compiled in again): its float32 rollout must differ from the reference

    python -m pytest tests/test_bitwise_gpu.py -q -s      (a CUDA GPU and its reference in tests/data/bitwise/; the builds exist or are made)
"""
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bitwise  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_default_bit_for_bit(tmp_path):
    bad = bitwise.check(tmp_path)
    assert not bad, "; ".join(bad)


def test_planted_fault_is_caught(tmp_path):
    assert bitwise.plant(tmp_path) is not None, "the planted fault's rollout equals the previous release's: the check cannot see it"
