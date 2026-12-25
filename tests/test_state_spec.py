"""The state elements (dn.State) against MuJoCo's mjtState, and the spec's refusals; no GPU.

    python -m pytest tests/test_state_spec.py -q
"""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# mjtState (MuJoCo 3.3, include/mujoco/mjdata.h)
MJ = dict(TIME=1 << 0, QPOS=1 << 1, QVEL=1 << 2, ACT=1 << 3, WARMSTART=1 << 4, CTRL=1 << 5, QFRC_APPLIED=1 << 6, XFRC_APPLIED=1 << 7,
          EQ_ACTIVE=1 << 8, MOCAP_POS=1 << 9, MOCAP_QUAT=1 << 10, USERDATA=1 << 11, PLUGIN=1 << 12)
MJ_NSTATE = 13


def test_bits_are_mujocos():
    import diffneusim as dn
    S = dn.State
    for e in ("QPOS", "QVEL", "ACT", "WARMSTART"):
        assert int(S[e]) == MJ[e], e
    own = [S.FIBRE, S.OBJECT_ACTIVE, S.MACT]           # this engine's own elements: past mjNSTATE, no bit of MuJoCo's reused
    assert all(int(e) >= 1 << MJ_NSTATE for e in own)
    assert S.PHYSICS == S.QPOS | S.QVEL | S.ACT | S.FIBRE | S.MACT   # (MACT: the torque actuators' activation, MuJoCo's act after the muscles')
    assert S.INTEGRATION == S.PHYSICS | S.OBJECT_ACTIVE | S.WARMSTART


@pytest.fixture(scope="module")
def m():
    import diffneusim as dn
    return dn.Model.load("M356C-SRC")   # (the suite's in-process CPU body: test_objects_model.py's, test_objects_body.py's)


def test_sizes(m):
    import diffneusim as dn
    S = dn.State
    assert dn.state_size(m, S.QPOS) == m.nq and dn.state_size(m, S.QVEL) == m.nv and dn.state_size(m, S.ACT) == m.nmus
    assert dn.state_size(m, S.WARMSTART) == m.nv and dn.state_size(m, S.FIBRE) == m.nmus and dn.state_size(m, S.OBJECT_ACTIVE) == 0
    assert dn.state_size(m, S.MACT) == 0   # (a body without torque actuators)
    assert dn.state_size(m, S.INTEGRATION) == m.nq + 2 * m.nv + 2 * m.nmus
    assert dn.state_size(m, 0) == 0
    assert dn.state_size(m, MJ["QPOS"] | MJ["ACT"]) == m.nq + m.nmus     # a plain int spec, as MuJoCo's


@pytest.mark.parametrize("bit", ["TIME", "CTRL", "QFRC_APPLIED", "XFRC_APPLIED", "EQ_ACTIVE", "MOCAP_POS", "MOCAP_QUAT", "USERDATA", "PLUGIN"])
def test_elements_the_data_does_not_hold_are_refused(m, bit):
    import diffneusim as dn
    with pytest.raises(AssertionError, match="not in this engine's Data"):
        dn.state_size(m, dn.State.QPOS | MJ[bit])


def test_unknown_bits_refused(m):
    import diffneusim as dn
    with pytest.raises(AssertionError, match="not an mjtState element"):
        dn.state_size(m, 1 << 20)
    with pytest.raises(AssertionError):
        dn.state_size(m, -1)
