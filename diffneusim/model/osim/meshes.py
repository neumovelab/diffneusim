"""OpenSim's display meshes for the renderer: a .vtp (VTK XML PolyData, ASCII) written as an STL file; .stl and .obj files copied."""
import pathlib
import shutil
import xml.etree.ElementTree as ET

import numpy as np


def read_vtp(path):
    """the points [n, 3] and triangles [m, 3] of an ASCII .vtp file, its polygons cut into fans"""
    root = ET.parse(path).getroot()
    assert root.tag == "VTKFile" and root.get("type") == "PolyData", f"{path}: not a VTK PolyData file"
    pieces = list(root.iter("Piece"))
    assert len(pieces) == 1, f"{path}: {len(pieces)} pieces (one is read)"
    piece = pieces[0]
    for kind in ("Strips", "Lines", "Verts"):
        assert int(piece.get(f"NumberOf{kind}") or 0) == 0, f"{path}: {kind.lower()} (polygons are read)"

    def array(holder, name=None):
        for a in piece.find(holder).iter("DataArray"):
            if name is None or a.get("Name") == name:
                assert a.get("format") == "ascii", f"{path}: {holder} is stored as {a.get('format')}: save the file as ASCII"
                return np.array((a.text or "").split(), dtype=np.float64)
        raise AssertionError(f"{path}: {holder} without {name}")
    x = array("Points").reshape(-1, 3)
    c, end = array("Polys", "connectivity").astype(int), array("Polys", "offsets").astype(int)
    T = [(c[a], c[i], c[i + 1]) for a, b in zip(np.concatenate([[0], end[:-1]]), end) for i in range(a + 1, b - 1)]
    assert T, f"{path}: no polygons"
    return x, np.array(T)


def write_stl(path, P, T):
    v = P[T].astype("<f4")
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30), v
    pathlib.Path(path).write_bytes(b"\0" * 80 + np.uint32(len(T)).tobytes() + rec.tobytes())


def find(file, folders):
    """the mesh file in the first of the folders that has it"""
    name = file.replace("\\", "/")
    for d in folders:
        for k in (name, name.split("/")[-1]):
            if (pathlib.Path(d) / k).is_file():
                return pathlib.Path(d) / k
    return None


def convert(src, out_dir):
    """src written into out_dir in a form MuJoCo reads; its file name there"""
    kind = src.suffix.lower()
    assert kind in (".vtp", ".stl", ".obj"), f"{src.name}: a mesh is a .vtp, .stl or .obj file"
    if kind == ".vtp":
        write_stl(pathlib.Path(out_dir) / f"{src.stem}.stl", *read_vtp(src))
        return f"{src.stem}.stl"
    shutil.copyfile(src, pathlib.Path(out_dir) / src.name)
    return src.name
