"""Sensors declared in the model file, as MuJoCo's <sensor> elements: a copy of a shipped body's .dnmodel with a "sensor" block, one
entry per sensor in MuJoCo's XML attributes, e.g.

    "sensor": [{"type": "framepos", "objtype": "xbody", "objname": "pelvis"},
               {"type": "framelinvel", "objtype": "body", "objname": "torso", "name": "torso_vel"},
               {"type": "subtreecom", "body": "Full Body"},
               {"type": "distance", "body1": "calcn_r", "geom2": "floor", "cutoff": 1.0}]

  framepos, framequat, framelinvel, frameangvel   objtype "body" (the body's inertial frame: MuJoCo's xipos / ximat) or "xbody" (the
                                                  body frame: xpos / xquat), objname a body; world coordinates (no reftype)
  subtreecom                                      body: the centre of mass of the body's subtree (MuJoCo's subtree_com)
  distance                                        body1 (every geom of the body) or geom1, and geom2 the floor plane: MuJoCo 3's
                                                  signed geom distance (mjSENS_GEOMDIST), cutoff >= 0 its search distance and clip
A sensor's optional "name" is MuJoCo's. Model.load reads the block (m.sensors, m.nsensor, m.nsensordata, each sensor's adr and dim
as MuJoCo's sensor_adr / sensor_dim, in declaration order); dn.step writes d.sensordata [n, nsensordata] at the step's end state, and on
the taped path diff.step returns it as its sixth output, its cotangent through the engine's adjoint. MuJoCo's mj_step leaves sensordata
at the state the step started from (its mj_forward precedes the integration); the engine's step evaluates them at the state it ends in.
The engine's kernels: bindings/sensor14_ext.cu (one launch each way per step). Body names are the law's (the expanded tree's: a body
with several hinges is a chain of bodies of one name, whose last is the MuJoCo body's frame)."""
import json
import pathlib

import numpy as np
import torch

from diffneusim import options
from diffneusim._paths import ROOT

TYPES = ("framepos", "framequat", "framelinvel", "frameangvel", "subtreecom", "distance")   # sensor14_ext.cu's codes, in order
DIM = {"framepos": 3, "framequat": 4, "framelinvel": 3, "frameangvel": 3, "subtreecom": 3, "distance": 1}
GEOMS = {2: "sphere", 3: "capsule", 4: "ellipsoid", 6: "box"}   # mjtGeom codes the distance sensor takes
KEYS = {"framepos": {"objtype", "objname"}, "framequat": {"objtype", "objname"}, "framelinvel": {"objtype", "objname"},
        "frameangvel": {"objtype", "objname"}, "subtreecom": {"body"}, "distance": {"body1", "geom1", "geom2", "cutoff"}}


def body_index(law, name, what):
    """the law body of a model body's name: the last of the chain of law bodies with that name (a body of several hinges is expanded
    into a chain whose later links sit at its origin, unrotated), checked"""
    hits = [i for i, b in enumerate(law["bodies"]) if b["name"] == name and i > 0]
    assert hits, f"{what}: no body {name!r} (the model's bodies: {sorted({b['name'] for b in law['bodies'][1:]})})"
    for a, b in zip(hits, hits[1:]):
        bb = law["bodies"][b]
        assert bb["parent"] == a and list(bb["pos"]) == [0.0, 0.0, 0.0] and list(bb["quat"]) == [1.0, 0.0, 0.0, 0.0], (
            f"{what}: the bodies named {name!r} are not one expanded chain")
    return hits[-1]


def read(entries, law, path):
    """the model file's "sensor" block -> [dict(name, type, objtype, body, adr, dim, cutoff, aux, decl)], in declaration order; aux: the
    subtree's bodies (subtreecom) or the geoms and their types (distance). Refused: an unknown type or attribute, a reference frame, a
    noise, a cutoff other than the distance sensor's, a geom2 that is not the floor plane"""
    assert isinstance(entries, list), f"{path}: \"sensor\" is a list of sensors, got {type(entries).__name__}"
    B, G = law["bodies"], law["geoms"]
    kids = {i: [] for i in range(len(B))}
    for i, b in enumerate(B[1:], 1):
        kids[b["parent"]].append(i)

    def subtree(b):
        out, todo = [], [b]
        while todo:
            x = todo.pop()
            out.append(x)
            todo += kids[x]
        return sorted(out)
    out, adr = [], 0
    for k, e in enumerate(entries):
        what = f"{path}: sensor {k}"
        assert isinstance(e, dict) and e.get("type") in TYPES, f"{what}: type is one of {TYPES}, got {e!r}"
        t = e["type"]
        extra = set(e) - KEYS[t] - {"type", "name"}
        assert not extra, (f"{what} ({t}): unknown or unsupported attribute(s) {sorted(extra)} (it takes {sorted(KEYS[t])} and a name; "
                           f"no reftype / refname: world coordinates; no noise, user or a cutoff but the distance sensor's)")
        s = dict(name=e.get("name", f"sensor{k}"), type=t, objtype=1, aux=[], cutoff=0.0, decl=dict(e))
        if t.startswith("frame"):
            assert e.get("objtype") in ("body", "xbody"), f"{what}: objtype is \"body\" (the inertial frame) or \"xbody\" (the body frame)"
            s["objtype"] = 0 if e["objtype"] == "body" else 1
            s["body"] = body_index(law, e["objname"], what)
        elif t == "subtreecom":
            s["body"] = body_index(law, e["body"], what)
            s["aux"] = [(b, 0) for b in subtree(s["body"])]
        else:
            assert ("body1" in e) != ("geom1" in e), f"{what}: distance takes body1 or geom1"
            floor = [g["name"] for g in G if g["type"] == 0]
            assert e.get("geom2") in floor, f"{what}: geom2 is the floor plane ({floor}), got {e.get('geom2')!r}"
            assert e.get("geom2") == floor[0], f"{what}: the floor plane is the law's first plane, {floor[0]!r}"
            cut = e.get("cutoff", 0.0)
            assert isinstance(cut, (int, float)) and not isinstance(cut, bool) and 0 <= cut < float("inf"), f"{what}: cutoff >= 0, got {cut!r}"
            s["cutoff"] = float(cut)
            if "body1" in e:
                s["body"] = body_index(law, e["body1"], what)
                gs = [i for i, g in enumerate(G) if g["body"] == s["body"]]
            else:
                gs = [i for i, g in enumerate(G) if g["name"] == e["geom1"]]
                assert len(gs) == 1, f"{what}: geom1 {e['geom1']!r} names {len(gs)} geoms"
                s["body"] = G[gs[0]]["body"]
            assert gs, f"{what}: body {e.get('body1')!r} has no geom"
            bad = sorted({G[i]["type"] for i in gs} - set(GEOMS))
            assert not bad, f"{what}: geom types {bad} (mjtGeom); the distance sensor takes {GEOMS}"
            s["aux"] = [(i, G[i]["type"]) for i in gs]
        s["dim"], s["adr"] = DIM[t], adr
        adr += DIM[t]
        out.append(s)
    return out


def floor_plane(law):
    """the law's first plane (its floor): a point and the unit normal, its frame's z axis"""
    g = next(g for g in law["geoms"] if g["type"] == 0)
    assert g["body"] == 0, "the floor plane is the world's"
    w, x, y, z = g["quat"]
    return list(g["pos"]) + [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]


_EXT = {}


def load_ext(fmad=True):
    """the sensors' extension for the process's body (bindings/sensor14_ext.cu with the engine's body header), built once per content
    tag; fmad as the engine's (the float32 build contracts, the float64 one does not). The engine's build is not touched."""
    if fmad in _EXT:
        return _EXT[fmad]
    import importlib.util
    import re
    from diffneusim.engine.ext_load import load   # torch's load, its build lock waited on with a bound (ext_load.py)
    from diffneusim.engine import d16_body as BODY, torch_req
    torch_req.check()
    s = importlib.util.spec_from_file_location("d16_build_tag", ROOT / "engine" / "build_tag.py")
    BT = importlib.util.module_from_spec(s)
    s.loader.exec_module(BT)
    SOFT = ROOT / "core" / "soft"
    h = BODY.HEADER if BODY.EXTERNAL else (SOFT / "gpu" / "generated" / f"body_{BODY.TAG}.cuh")
    assert int(re.search(r"#define D16_BODY_NV (\d+)", h.read_text()).group(1)) <= 64, (
        f"sensors: {BODY.TAG} is a body of nv > 64; the sensors' kernels run the 14x tree's scans (nv <= 64)")
    flags = ["-O3", "-std=c++17", "-lineinfo", "-DNDEBUG"] + ([] if fmad else ["-fmad=false"])
    flags += [f"""'-DD16_BODY_HEADER="soft/gpu/generated/{h.name}"'"""]   # single quotes: torch's build runs the flags through a shell
    if BODY.EXTERNAL:
        srcs = ([ROOT / "bindings" / "sensor14_ext.cu"]
                + sorted((SOFT / "x14adj").glob("*.h")) + [ROOT / "core" / "include" / "diffneusim" / "macros.h"])
        tag = BT.tag(ROOT, srcs, flags, extra_headers=BODY.HEADERS, include_dirs=(BODY.HEADER_ROOT,))
        inc = [str(BODY.HEADER_ROOT), str(ROOT / "core"), str(ROOT / "core" / "include")]
    else:
        srcs = ([ROOT / "bindings" / "sensor14_ext.cu", h] + sorted((SOFT / "gpu" / "generated").glob("x14_*.cuh"))
                + sorted((SOFT / "x14adj").glob("*.h")) + [ROOT / "core" / "include" / "diffneusim" / "macros.h"])
        tag = BT.tag(ROOT, srcs, flags)
        inc = [str(ROOT / "core"), str(ROOT / "core" / "include")]
    e = load(name=f"dn_sensor14_{tag}", sources=[str(srcs[0])], extra_include_paths=inc,
             extra_cuda_cflags=flags, extra_cflags=["-O2", "-std=c++17"], verbose=False)
    options.record_build(f"dn_sensor14_{tag}", flags)
    _EXT[fmad] = e
    return e


class Sensors:
    """a model's sensors on the device for one Data: the tables, the model's values in the Data's dtype, the extension (set up before
    any capture). forward(q1, v1, out) and backward(q1, v1, gs, gq, gv) -> (gq + J_q' gs, gv + J_v' gs): one launch each"""

    def __init__(self, m, dtype, device):
        assert m.sensors, "Sensors: the model declares none"
        self.ext = load_ext(fmad=dtype == torch.float32)
        self.ext.setup()
        nb, nq, nv, _ = self.ext.sizes()
        law = json.loads(pathlib.Path(m.law_path).read_text())
        assert (nb, nq, nv) == (len(law["bodies"]), m.nq_body, m.nv_body), "sensors: the extension's body is not the model's"
        aux, rows = [], []
        for s in m.sensors:
            rows.append([TYPES.index(s["type"]), s["objtype"], s["body"], s["adr"], len(aux), len(s["aux"])])
            aux += [list(a) for a in s["aux"]]
        I = lambda x: torch.tensor(x, dtype=torch.int32, device=device).contiguous()  # noqa: E731
        self.sint = I(rows)
        self.aux = I(aux or [[0, 0]]).reshape(-1)
        self.cut = torch.tensor([s["cutoff"] for s in m.sensors], dtype=dtype, device=device)
        self.floor = torch.tensor(floor_plane(law), dtype=dtype, device=device)
        self.V = self.ext.values().to(dtype=dtype, device=device)
        self.nsd = m.nsensordata
        self.vel = any(s["type"] in ("framelinvel", "frameangvel") for s in m.sensors)

    def forward(self, q1, v1, out):
        self.ext.forward(self.V, self.sint, self.aux, self.cut, self.floor, self.nsd, self.vel, q1, v1, out)
        return out

    def backward(self, q1, v1, gs, gq, gv):
        gq_out, gv_out = torch.empty_like(gq), torch.empty_like(gv)
        self.ext.backward(self.V, self.sint, self.aux, self.cut, self.floor, self.nsd, self.vel, q1, v1, gs.contiguous(), gq.contiguous(),
                          gv.contiguous(), gq_out, gv_out)
        return gq_out, gv_out
