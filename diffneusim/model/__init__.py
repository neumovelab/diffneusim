"""DiffNeuSim's model files, torch-free (json, numpy): the body, its fused form, the muscle case and the contact law.

    from diffneusim.model import read_model, fuse_fixed_bodies, read_case, read_law
    jm = read_model("models/<body>.dnmodel")            # the body file as a dict (JSON with // and /* */ comments)
    fused, body_map = fuse_fixed_bodies(jm)            # every welded body merged into its moving parent; body_map[i] = (new, pos, quat)
    case = read_case("<case dir>")                     # case.json + case.bin: named numpy arrays (the engine's muscle tables)
    law = read_law("models/derived/<law>.json")        # the body's soft-contact law parameters
    path = body_path("M356C-SRC")                      # a shipped body by name (bodies() lists them) -> its .dnmodel
"""
import json
import pathlib
import sys

from diffneusim._paths import ROOT
from diffneusim.model.case import read_case
from diffneusim.model.fuse_fixed import fuse_fixed_bodies
from diffneusim.model.dnmodel import model_dims, parse as read_model

__all__ = ["read_model", "fuse_fixed_bodies", "read_case", "read_law", "model_dims", "bodies", "body_info", "body_of", "body_path"]


def read_law(path):
    """the soft-contact law file (plain JSON) as a dict"""
    return json.loads(pathlib.Path(path).read_text())


def _table():
    if sys.version_info >= (3, 11):
        import tomllib
    else:                               # Python 3.10: the same parser, as a package
        import tomli as tomllib
    return tomllib.loads((ROOT / "models" / "BODIES.toml").read_text(encoding="utf-8"))


def bodies():
    """the shipped bodies, name -> .dnmodel path (models/BODIES.toml)"""
    return {name: ROOT / "models" / b["model"] for name, b in _table().items()}


def body_info(name):
    """a shipped body's entry: model (path), tag (the engine build, D16_BODY), floors (other contact-floor builds), case (path); a body
    without muscles (the G1) has no tag or case"""
    t = _table()
    assert name in t, f"{name!r} is not a shipped body ({', '.join(sorted(t))})"
    b = dict(t[name])
    b["model"] = ROOT / "models" / b["model"]
    if "case" in b:
        b["case"] = ROOT / "models" / b["case"]
    return b


def body_of(path):
    """the shipped body a .dnmodel path is (by its resolved path), or None"""
    p = pathlib.Path(path).resolve()
    hit = [n for n, m in bodies().items() if m.resolve() == p]
    return hit[0] if hit else None


def body_path(body):
    """a shipped body's name (see bodies()) or a .dnmodel file's path -> the .dnmodel path"""
    known = bodies()
    if str(body) in known:
        return known[str(body)]
    p = pathlib.Path(body)
    assert p.suffix in (".dnmodel", ".jmodel") and p.is_file(),         f"{body!r} is neither a shipped body ({', '.join(sorted(known))}) nor a .dnmodel file"
    return p
