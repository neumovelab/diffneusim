"""The one .dnmodel reader: JSON with `//` line comments, inline trailing `//` and `/* */` blocks, string literals respected. Torch-free and
dependency-free (json, pathlib), so the engine's model tools, the viewer and the record writer read a body through the same code."""
import json
import pathlib


def parse(path):
    """the .dnmodel at `path` as a dict (the scanner moved here verbatim from mtu_gpu._dnmodel_json). A visual mesh the file names
    relative to its own folder ("relative_to": "model", diffneusim.model.mjcf) comes out with its absolute path, so a copy of the
    model or a record made from it, written anywhere, finds it"""
    text = pathlib.Path(path).read_text()
    out = []
    i = 0
    in_string = False
    escaped = False
    while i < len(text):
        c = text[i]
        n = text[i + 1] if i + 1 < len(text) else ""
        if in_string:
            out.append(c)
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
            i += 1
        elif c == '"':
            in_string = True
            out.append(c)
            i += 1
        elif c == "/" and n == "/":
            i += 2
            while i < len(text) and text[i] not in "\r\n":
                i += 1
        elif c == "/" and n == "*":
            end = text.find("*/", i + 2)
            assert end >= 0
            i = end + 2
        else:
            out.append(c)
            i += 1
    assert not in_string
    jm = json.loads("".join(out))
    folder = pathlib.Path(path).resolve().parent
    for v in jm.get("visual_geoms", []):
        for g in v.get("geoms", []):
            if "relative_to" in g:
                assert g.pop("relative_to") == "model", f"{path}: a mesh's file is relative to the model's folder (relative_to: \"model\")"
                g["file"] = str(folder / g["file"])
    return jm


def joint_dims(joint):
    """(nq, nv) of one joint primitive"""
    return {
        "fixed": (0, 0),
        "free": (7, 6),
        "ball": (4, 3),
        "hinge": (1, 1),
        "revolute": (1, 1),
        "slide": (1, 1),
        "prismatic": (1, 1),
    }[joint]


def body_dims(b):
    """(nq, nv) a body adds: 0 for a driven (coupled) joint, the sum of a compound stack's primitives, else its joint's"""
    if "coupled" in b:
        return 0, 0
    if "joints" in b:
        qs = vs = 0
        for p in b["joints"]:
            q, v = joint_dims(p["type"]); qs += q; vs += v
        return qs, vs
    return joint_dims(b["joint"])


def model_dims(jm):
    """(nq, nv, nm, nbody, ncontact, dynamics_backend) of a parsed model"""
    nq = max(int(b["qadr"]) + body_dims(b)[0] for b in jm["bodies"])
    nv = max(int(b["vadr"]) + body_dims(b)[1] for b in jm["bodies"])
    nm = len(jm.get("muscles", []))   # a rigid body (the G1) has none
    nbody = len(jm["bodies"])
    ncontact = len(jm.get("contact", {}).get("geoms", []))
    backend = jm.get("dynamics_backend", "auto")
    assert backend in ("auto", "dense", "aba")
    return nq, nv, nm, nbody, ncontact, backend
