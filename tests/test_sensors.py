"""Sensors declared in the model file (diffneusim.sensors, MuJoCo's <sensor>): the block's reading and refusals, and the tests' float64
reference (tests/sensor_ref.py) against MuJoCo 3.16.0 itself on the expanded M356C model with the same sensors. No GPU. The suite loads
one body per process (M356C-SRC for the in-process CPU tests: test_objects_model.py's, test_objects_body.py's): the block is read
here as Model.load reads it (diffneusim.sensors.read on the body's law), and Model.load's own reading is checked once.

    python -m pytest tests/test_sensors.py -q      (mujoco==3.16.0 for the MuJoCo comparison)
"""
import json
import pathlib
import sys
import tempfile
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

# every type, both frames, a free root, a ball, a coupled spine body, a hand; distances with a cutoff that clips, none, and a geom
SENSORS = [
    {"type": "framepos", "objtype": "xbody", "objname": "Full Body"},
    {"type": "framepos", "objtype": "body", "objname": "lumbar1", "name": "trunk_com"},
    {"type": "framequat", "objtype": "xbody", "objname": "femur_r"},
    {"type": "framequat", "objtype": "body", "objname": "lunate_l"},
    {"type": "framelinvel", "objtype": "xbody", "objname": "calcn_r"},
    {"type": "framelinvel", "objtype": "body", "objname": "humerus_r"},
    {"type": "frameangvel", "objtype": "xbody", "objname": "toes_l"},
    {"type": "frameangvel", "objtype": "body", "objname": "Abdomen"},
    {"type": "subtreecom", "body": "Full Body"},
    {"type": "subtreecom", "body": "femur_l"},
    {"type": "distance", "body1": "calcn_r", "geom2": "floor", "cutoff": 1.0},
    {"type": "distance", "body1": "Full Body", "geom2": "floor", "cutoff": 2.0},
    {"type": "distance", "geom1": "sh25", "geom2": "floor", "cutoff": 0.03},
    {"type": "distance", "body1": "lunate_r", "geom2": "floor", "cutoff": 0.0},
    {"type": "distance", "body1": "lumbar1", "geom2": "floor", "cutoff": 3.0},
]


def model_with(sensors, body="M356C-SRC", option=None):
    from diffneusim.objects import write_model
    return write_model(pathlib.Path(tempfile.mkdtemp()) / f"{body}_sensors.dnmodel", body, option=option, sensor=sensors)


def read_only(sensors, body="M356C-SRC"):
    """a shipped body's sensors as Model.load reads them (diffneusim.sensors.read on its law) and the fields the reference reads, without
    loading the body's engine (one body per process)"""
    from diffneusim import sensors as S
    from diffneusim.model import body_info
    info = body_info(body)
    h, _, var = info["tag"].partition("_")
    laws = sorted((ROOT / "diffneusim" / "models" / "derived").glob(f"d16_soft_law_{h}*_{var}.json"))
    assert len(laws) == 1, laws
    law = json.loads(laws[0].read_text())
    ss = S.read(sensors, law, f"{body} (test)")
    return types.SimpleNamespace(build=info["tag"], law_path=laws[0], model_path=pathlib.Path(info["model"]), sensors=ss,
                                 nsensor=len(ss), nsensordata=sum(s["dim"] for s in ss), nq=law["nq"], nv=law["nv"])


@pytest.fixture(scope="module")
def m():
    return read_only(SENSORS)


def test_layout(m):
    """MuJoCo's sensor_adr / sensor_dim: declaration order, the dims of each type"""
    dims = [3, 3, 4, 4, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1]
    assert [s["dim"] for s in m.sensors] == dims and [s["adr"] for s in m.sensors] == list(np.cumsum([0] + dims[:-1]))
    assert m.nsensor == len(SENSORS) and m.nsensordata == sum(dims)
    assert m.sensors[1]["name"] == "trunk_com" and m.sensors[0]["name"] == "sensor0"
    law = json.loads(pathlib.Path(m.law_path).read_text())
    names = [law["bodies"][s["body"]]["name"] for s in m.sensors]
    assert names[:3] == ["Full Body", "lumbar1", "femur_r"]
    assert m.sensors[1]["body"] == 19 and m.sensors[7]["body"] == 7, "a chain of one name: its last body"


@pytest.mark.parametrize("entry, match", [
    ({"type": "touch", "site": "x"}, "type is one of"),
    ({"type": "framepos", "objtype": "xbody", "objname": "femur_r", "reftype": "body", "refname": "Full Body"}, "unsupported attribute"),
    ({"type": "framepos", "objtype": "xbody", "objname": "femur_r", "noise": 0.1}, "unsupported attribute"),
    ({"type": "framepos", "objtype": "xbody", "objname": "femur_r", "cutoff": 1.0}, "unsupported attribute"),
    ({"type": "framepos", "objtype": "site", "objname": "femur_r"}, "objtype"),
    ({"type": "framepos", "objtype": "xbody", "objname": "nobody"}, "no body"),
    ({"type": "distance", "body1": "calcn_r", "geom2": "sh25"}, "geom2 is the floor plane"),
    ({"type": "distance", "body1": "calcn_r", "geom1": "sh25", "geom2": "floor"}, "body1 or geom1"),
    ({"type": "distance", "body1": "talus_r", "geom2": "floor"}, "has no geom"),
    ({"type": "distance", "body1": "calcn_r", "geom2": "floor", "cutoff": -1.0}, "cutoff >= 0"),
])
def test_refused(entry, match):
    with pytest.raises(AssertionError, match=match):
        read_only([entry])


def test_model_load_reads_the_block():
    """Model.load reads a copy's block; the shipped model declares none"""
    import diffneusim as dn
    m = dn.Model.load(model_with([{"type": "framepos", "objtype": "xbody", "objname": "Full Body"},
                                  {"type": "distance", "body1": "calcn_r", "geom2": "floor", "cutoff": 1.0}]))
    assert m.nsensor == 2 and m.nsensordata == 4 and [s["adr"] for s in m.sensors] == [0, 3]
    m0 = dn.Model.load("M356C-SRC")
    assert m0.sensors == [] and m0.nsensor == 0 and m0.nsensordata == 0
    with pytest.raises(AssertionError, match="unsupported attribute"):
        dn.Model.load(model_with([{"type": "framepos", "objtype": "xbody", "objname": "Full Body", "noise": 0.1}]))


def states(m, n, seed):
    """the standing pose with every hinge and ball turned, the root moved and turned, random velocities (float64)"""
    import torch
    rng = np.random.default_rng(seed)
    law = json.loads(pathlib.Path(m.law_path).read_text())
    q0 = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
    q = np.repeat(q0[None], n, 0)
    for b in law["bodies"][1:]:
        qa = b["qadr"]
        if b["jtype"] == "hinge" and qa >= 0:
            q[:, qa] += rng.uniform(-0.4, 0.4, n)
        elif b["jtype"] in ("ball", "free"):
            o = qa + (3 if b["jtype"] == "free" else 0)
            dq = np.concatenate([np.ones((n, 1)), rng.uniform(-0.3, 0.3, (n, 3))], 1)
            w1, x1, y1, z1 = q[:, o:o + 4].T
            w2, x2, y2, z2 = dq.T
            qq = np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                           w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)
            q[:, o:o + 4] = qq / np.linalg.norm(qq, axis=1, keepdims=True)
    q[:, 0:3] += rng.uniform(-0.5, 0.5, (n, 3))
    q[:, 2] = rng.uniform(0.4, 1.2, n)
    v = rng.normal(0.0, 1.5, (n, m.nv))
    return torch.tensor(q), torch.tensor(v)


def test_reference_is_mujocos(m):
    """the tests' float64 reference against MuJoCo's own sensors (mj_forward on the expanded model at the same states): to rounding,
    every type (the distances to ellipsoids too)"""
    mujoco = pytest.importorskip("mujoco")
    from sensor_ref import Ref, mj_xml, to_mujoco
    law = json.loads(pathlib.Path(m.law_path).read_text())
    mj = mujoco.MjModel.from_xml_string(mj_xml(m, law))
    assert mj.nsensordata == m.nsensordata
    md = mujoco.MjData(mj)
    q, v = states(m, 24, 1208)
    ref = Ref(m).sensors(q, v).numpy()
    worst = {}
    for i in range(q.shape[0]):
        md.qpos[:], md.qvel[:] = to_mujoco(law, mj, q[i].numpy(), v[i].numpy())
        mujoco.mj_forward(mj, md)
        for s in m.sensors:
            a, b = ref[i, s["adr"]:s["adr"] + s["dim"]], md.sensordata[s["adr"]:s["adr"] + s["dim"]]
            if s["type"] == "framequat":
                b = b if np.dot(a, b) >= 0 else -b   # (q and -q: one rotation)
            k = (s["type"], s["name"])
            worst[k] = max(worst.get(k, 0.0), float(np.abs(a - b).max()))
    bad = {k: e for k, e in worst.items() if e > 1e-10}
    assert not bad, (bad, worst)
    d = [s for s in m.sensors if s["type"] == "distance"]
    vals = ref[:, [s["adr"] for s in d]]
    assert (vals[:, 2] == 0.03).any() and (vals[:, 2] < 0.03).any(), "the clipping cutoff both clips and passes"
