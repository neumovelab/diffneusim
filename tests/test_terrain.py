"""Terrain boxes (diffneusim.model.terrain; the colliders in core/soft/x14/collide14.h, their reverse in x14adj/collide14_adj.h).

Torch-free; run with pytest or as a script. Checked:
- the staircase builder's geometry (contiguous steps, tops at k * rise, the landing);
- the header generator on a shipped body, in memory: the new geoms and pairs, every table extended consistently (NG, NPR, the support
  tables cloned from each new pair's floor pair, kValues's blocks, O_PAIR and NVALS, kPairSol's rows), D16_BODY_BOXES defined, the support tables'
  __constant__ copies dropped;
- the shipped example floor (M356C-SRC floor "stairs") equal to a fresh generation from its base body's files;
- the box colliders in double precision on the host compiler (tests/terrain_box_colliders.cpp; skipped without one): every MuJoCo 3.16
  contact of the unit scenes reproduced (tests/data/terrain_box_mujoco.json; sphere and capsule to 1e-9; the ellipsoid, which MuJoCo
  collides by its iterative convex path, its distance to 1e-6 m and its position to 1e-4 m), the reverse against central finite differences (relative error
  below 1e-5), the reverse's held recompute (bit for bit), the forward's broad phase (no contact dropped), the held recompute of the
  floor and self pairs (bit for bit, all four capsule-capsule slots).
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from diffneusim.model import body_info, terrain  # noqa: E402

BODY, FLOOR = "M356C-SRC", "stairs"
STAIRS = dict(rise=0.17, run=0.29, n=3)


def _base():
    tag = body_info(BODY)["tag"]
    law = json.loads(terrain.law_path(tag).read_text(encoding="utf-8"))
    body_h = (terrain.GEN / f"body_{tag}.cuh").read_text(encoding="utf-8")
    x14_name = next(line.split("generated/")[1].split(".cuh")[0] for line in body_h.splitlines() if "x14_soft_" in line and "#include" in line)
    return tag, law, body_h, x14_name, (terrain.GEN / f"{x14_name}.cuh").read_text(encoding="utf-8")


def _int_table(text, name):
    import re
    m = re.search(rf"constexpr int k{name}\[(\d+)\] = \{{(.*?)\}};", text, re.S)
    return [int(x) for x in m.group(2).split(",")]


def test_staircase():
    b = terrain.staircase(0.17, 0.29, 3, landing=2.0, width=1.6, x0=0.5)
    assert [x["name"] for x in b] == ["step1", "step2", "step3", "landing"]
    for k, x in enumerate(b):
        top = x["center"][2] + x["half_size"][2]
        assert abs(top - 0.17 * (k + 1)) < 1e-12
        assert abs(x["center"][2] - x["half_size"][2]) < 1e-12           # solid: down to the floor
        assert abs((x["center"][0] - x["half_size"][0]) - (0.5 + 0.29 * k)) < 1e-12   # contiguous along +x
        assert abs(x["half_size"][1] - 0.8) < 1e-12
    assert abs(b[-1]["half_size"][0] - 1.0) < 1e-12
    t = terrain.staircase(0.17, 0.29, 3, tread=0.06)
    assert all(abs(x["half_size"][2] - 0.03) < 1e-12 for x in t)       # open risers: 6 cm treads


def test_generator_structure():
    tag, law0, body_h, x14_name, x14_text = _base()
    law, clone = terrain.add_boxes(law0, terrain.staircase(**STAIRS))
    ng0, np0 = len(law0["geoms"]), len(law0["pairs"])
    npg = len(law["terrain"]["pair_geoms"])
    assert len(law["geoms"]) == ng0 + 4 and len(law["pairs"]) == np0 + 4 * npg == np0 + len(clone)
    t = terrain.make_x14_terrain(x14_text, law0, law, clone, x14_name + "_x", "law.json")
    assert "#define D16_BODY_BOXES 4" in t
    assert f"NG = {ng0 + 4}, NPR = {np0 + len(clone)}," in t
    assert _int_table(t, "GType")[ng0:] == [terrain.GEOM_BOX] * 4 and _int_table(t, "GBody")[ng0:] == [0] * 4
    assert _int_table(t, "PG1")[np0:] == list(np.repeat(np.arange(ng0, ng0 + 4), npg))
    so, sd, eo, ee, es = (_int_table(t, k) for k in ("SupOff", "SupDof", "SentOff", "SentE", "SentSign"))
    assert len(so) == np0 + len(clone) + 1 and so[-1] == len(sd) and eo[-1] == len(ee) == len(es)
    for i, c in enumerate(clone):            # each new pair's support is its floor pair's
        a, b = so[np0 + i], so[c]
        assert sd[a:so[np0 + i + 1]] == sd[b:so[c + 1]]
        for k in range(so[c + 1] - so[c]):
            assert ee[eo[a + k]:eo[a + k + 1]] == ee[eo[b + k]:eo[b + k + 1]]
            assert es[eo[a + k]:eo[a + k + 1]] == es[eo[b + k]:eo[b + k + 1]]
    for name in ("SupOff", "SupDof", "SentOff", "SentE", "SentSign"):
        assert f"__constant__ int c{name}[" not in t
    import re
    nvals = int(re.search(r"NVALS = (\d+);", t).group(1))
    vals = re.search(r"constexpr double kValues\[(\d+)\] = \{(.*?)\};", t, re.S)
    assert int(vals.group(1)) == nvals == len(vals.group(2).split(","))
    o_pair = int(re.search(r"constexpr int O_PAIR = (\d+);", t).group(1))
    o_geom = int(re.search(r"constexpr int O_GEOM = (\d+);", t).group(1))
    assert o_pair == o_geom + terrain.GEOM_W * (ng0 + 4) and nvals == o_pair + terrain.PAIR_W * (np0 + len(clone))
    sol = re.search(r"constexpr double kPairSol\[(\d+)\] = \{(.*?)\};", t, re.S)   # the timestep option reads one row per pair
    rows = [float(x) for x in sol.group(2).split(",")]
    assert int(sol.group(1)) == len(rows) and rows == [float(x) for p in law["pairs"] for x in (*p["solref"], *p["solimp"])]


def test_shipped_example_floor():
    """the shipped floor is what the generator makes from its base body's files (its law, x14 header and body header)"""
    tag, law0, body_h, x14_name, x14_text = _base()
    new_tag = f"{tag}_{FLOOR}"
    assert new_tag in body_info(BODY).get("floors", []), f"{BODY} floor {FLOOR} is not registered"
    shipped = json.loads(terrain.law_path(new_tag).read_text(encoding="utf-8"))
    law, clone = terrain.add_boxes(law0, terrain.staircase(**STAIRS), note=shipped["terrain"]["note"])
    assert law == shipped
    t = terrain.make_x14_terrain(x14_text, law0, law, clone, f"{x14_name}_{FLOOR}", terrain.law_path(new_tag).name)
    assert t == (terrain.GEN / f"{x14_name}_{FLOOR}.cuh").read_text(encoding="utf-8")
    bh = terrain.make_body_header_terrain(body_h, x14_name, f"{x14_name}_{FLOOR}", len(law["pairs"]))
    assert bh == (terrain.GEN / f"body_{new_tag}.cuh").read_text(encoding="utf-8")
    assert terrain.boxes(BODY, FLOOR) == shipped["terrain"]["boxes"] and terrain.boxes(BODY) == []


def _compiler():
    for c in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if c and shutil.which(c):
            return c
    return None


def test_box_colliders(tmp_path):
    cxx = _compiler()
    if cxx is None:
        import pytest
        pytest.skip("no C++ compiler")
    exe = tmp_path / "terrain_box_colliders"
    subprocess.run([cxx, "-std=c++17", "-O1", f"-I{REPO}", f"-I{REPO / 'diffneusim' / 'core' / 'include'}", f"-I{REPO / 'diffneusim' / 'core'}",
                    str(REPO / "tests" / "terrain_box_colliders.cpp"), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], capture_output=True, text=True)
    lines = [json.loads(x) for x in out.stdout.splitlines() if x.startswith("{")]
    s = lines[-1]
    assert s.get("summary") and out.returncode == 0, out.stdout[-2000:]
    assert s["fd_bad"] == 0 and s["fd_checks"] > 5000 and max(s["worst_rel_dist_only"], s["worst_rel_full"], s["worst_rel_capsule_interior_full"]) < 1e-5
    assert s["hold_mismatch"] == 0 and s["cull_dropped_contacts"] == 0 and s["culled"] > 0
    assert s["held_mismatch"] == 0 and all(k > 0 for k in s["held_slots"])
    ours = [x for x in lines if "t2" in x]
    ref = json.loads((REPO / "tests" / "data" / "terrain_box_mujoco.json").read_text(encoding="utf-8"))["scenes"]
    assert len(ours) == len(ref)
    for o, r in zip(ours, ref):
        assert o["t2"] == r["t2"] and np.allclose(o["p"], r["p"])
        for mj in r["mujoco"]:                # every MuJoCo contact is one of ours
            c = min(o["con"], key=lambda c: np.linalg.norm(np.subtract(c["pos"], mj["pos"])))
            tol_dist, tol_pos = (1e-6, 1e-4) if o["t2"] == 4 else (1e-9, 1e-9)   # MuJoCo's ellipsoid-box: its convex solver's tolerance
            assert abs(c["dist"] - mj["dist"]) < tol_dist, (o["t2"], o["p"], c, mj)
            assert np.linalg.norm(np.subtract(c["pos"], mj["pos"])) < tol_pos, (o["t2"], o["p"], c, mj)
            assert np.dot(c["normal"], mj["normal"]) > 1 - 1e-9, (o["t2"], o["p"], c, mj)


if __name__ == "__main__":
    import tempfile
    test_staircase()
    test_generator_structure()
    test_shipped_example_floor()
    with tempfile.TemporaryDirectory() as d:
        test_box_colliders(pathlib.Path(d))
    print("ok")
