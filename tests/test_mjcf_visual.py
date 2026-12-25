"""The geometry the MJCF compiler writes for the renderer (diffneusim.model.mjcf.visual_geoms: the .dnmodel's visual_geoms block and its
mesh STLs) against MuJoCo on the same files, CPU only.

  1. A body written here (every drawn geom type, a mirrored mesh, materials, groups, welded children, a hinge chain, a slide, a ball, a
     coupled hinge, a static geom and a floor on the world) and the shipped 356-muscle body's expanded MJCF: at random states every
     geom's world pose from fk_poses and the block is MuJoCo's geom_xpos / geom_xmat on the file as written (1e-9); its size and colour
     are mjv_updateScene's; a mesh's triangles are the file's vertices where the file puts them, wound outward.
  2. The block in the renderer: a moved body directory and a copy of the model written elsewhere still find the meshes;
     write_record and to_mp4 make an mp4 (needs the viz extra and an OpenGL context).
  3. The physics does not read it: the fused model and the generated body header are the same with and without the block.

    python -m pytest tests/test_mjcf_visual.py -q
"""
import json
import pathlib
import shutil
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

mujoco = pytest.importorskip("mujoco")
import diffneusim.options as dno  # noqa: E402
from diffneusim.model import body_info, fuse_fixed_bodies, mjcf, model_dims, read_model  # noqa: E402

if "D16_BODY" not in dno.OPTIONS:   # Soft14's import names a body build; every test here passes its own law
    dno.set(D16_BODY=body_info("M356C-SRC")["tag"])
from diffneusim.viz.dnrec_io import fk_poses, load_dnmodel, render_bodies_from_visual_geoms  # noqa: E402

TOL = 1e-9          # a geom's world position (m) and rotation matrix
TOL_VERTEX = 1e-6   # a mesh vertex (m): MuJoCo holds a mesh's vertices in float32

# a wedge off its own origin, so that MuJoCo's recentring and turning of the mesh show in the check; faces wound outward
WEDGE = np.array([[0.02, 0.01, 0.0], [0.12, 0.01, 0.0], [0.02, 0.05, 0.0], [0.02, 0.01, 0.08]])
WEDGE_FACES = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
MESHES = {"wedge": [1.0, 1.0, 1.0], "mirrored": [-1.5, 1.0, 2.0]}   # mesh: its scale
# the mesh geoms: (geom, mesh, the welded or moving body it is on, its pos and quat in the file)
MESH_GEOMS = [("trunk_wedge", "wedge", "trunk", [0.1, 0.0, 0.05], [0.9, 0.1, 0.3, 0.2]),
              ("plate_wedge", "mirrored", "plate", [0.02, -0.03, 0.01], [0.8, -0.2, 0.1, 0.4]),
              ("shin_wedge", "wedge", "shin", [0.0, 0.0, -0.2], [1.0, 0.0, 0.0, 0.0])]


def _nums(v):
    return " ".join(repr(float(x)) for x in v)


def _quat(q):
    q = np.asarray(q, np.float64)
    return q / np.linalg.norm(q)


def _drawn_xml():
    mesh = {n: f'<mesh name="{n}" vertex="{_nums(WEDGE.ravel())}" face="{" ".join(str(i) for f in WEDGE_FACES for i in f)}" '
               f'scale="{_nums(s)}"/>' for n, s in MESHES.items()}
    mg = {g: f'<geom name="{g}" type="mesh" mesh="{k}" pos="{_nums(p)}" quat="{_nums(_quat(q))}"/>' for g, k, _, p, q in MESH_GEOMS}
    return f"""<mujoco model="drawn">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002"><flag eulerdamp="disable"/></option>
  <default><geom contype="0" conaffinity="0"/></default>
  <asset>
    <material name="red" rgba="0.8 0.1 0.1 1"/>
    {"".join(mesh.values())}
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.1"/>
    <geom name="post" type="box" pos="0.6 0.2 0.3" quat="0.9 0.2 0.1 0.3" size="0.05 0.06 0.3" rgba="0.1 0.6 0.2 1"/>
    <body name="trunk" pos="0 0 1">
      <freejoint/>
      <inertial pos="0 0 0" mass="5" diaginertia="0.1 0.1 0.1"/>
      <geom name="ball" type="sphere" pos="0.05 0.02 0.1" size="0.07" material="red"/>
      <geom name="rod" type="capsule" fromto="-0.1 0.02 0 0.15 -0.03 0.06" size="0.03" material="red" rgba="0.2 0.3 0.9 1"/>
      <geom name="block" type="box" pos="0 0 -0.1" quat="0.8 0.3 0.2 0.1" size="0.04 0.05 0.02" group="3"/>
      <geom name="egg" type="ellipsoid" pos="-0.12 0 0.03" quat="0.7 0.1 0.6 0.2" size="0.05 0.03 0.08" group="1"/>
      <geom name="can" type="cylinder" pos="0 0.12 0" quat="0.9 0.4 0.1 0" size="0.04 0.07"/>
      <geom name="grp_neg" type="sphere" pos="0.1 0.1 0.1" size="0.01" group="-1"/>
      <geom name="grp_6" type="sphere" pos="0.1 0.12 0.1" size="0.01" group="6"/>
      <geom name="grp_7" type="sphere" pos="0.1 0.14 0.1" size="0.01" group="7"/>
      {mg["trunk_wedge"]}
      <body name="plate" pos="0.03 -0.1 0.12" quat="0.9 0.1 -0.3 0.2">
        <geom name="plate_box" type="box" pos="0.01 0.02 0.03" size="0.02 0.08 0.01"/>
        {mg["plate_wedge"]}
        <body name="knob" pos="0.0 0.05 0.02" quat="0.6 0.5 0.4 0.3">
          <geom name="knob_can" type="cylinder" pos="0.01 0 0" quat="0.7 0 0.7 0" size="0.015 0.025"/>
        </body>
      </body>
      <body name="thigh" pos="0.02 -0.12 -0.08" quat="0.97 0.1 0.15 -0.1">
        <joint name="hip" type="ball"/>
        <inertial pos="0 0 -0.2" mass="2" diaginertia="0.03 0.03 0.005"/>
        <geom name="femur" type="capsule" fromto="0 0 0 0.02 0 -0.4" size="0.035"/>
        <body name="shin" pos="0.02 0 -0.4">
          <joint name="knee" axis="0 1 0" range="-2.0 0.1"/>
          <joint name="knee_turn" axis="0.2 0 1" range="-0.3 0.3"/>
          <inertial pos="0 0 -0.2" mass="1" diaginertia="0.02 0.02 0.003"/>
          {mg["shin_wedge"]}
          <body name="cap" pos="0.05 0 0">
            <joint name="cap_hinge" axis="0 1 0"/>
            <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
            <geom name="cap_ball" type="sphere" pos="0.01 0 0" size="0.02"/>
          </body>
        </body>
      </body>
      <body name="arm" pos="0 0.15 0.1">
        <joint name="reach" type="slide" axis="0.3 1 0" range="-0.1 0.1"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.002"/>
        <geom name="hand" type="ellipsoid" pos="0 0.05 0" size="0.02 0.05 0.01"/>
      </body>
    </body>
  </worldbody>
  <equality><joint joint1="cap_hinge" joint2="knee" polycoef="0 0.6 0 0 0"/></equality>
</mujoco>
"""


PLANAR_XML = """<mujoco model="planar">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002"><flag eulerdamp="disable"/></option>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.1"/>
    <body name="trunk" pos="0.3 -0.2 0.8" quat="0.9 0.2 -0.3 0.25">
      <joint name="px" type="slide" axis="1 0 0"/>
      <joint name="py" type="slide" axis="0 1 0"/>
      <joint name="pr" type="hinge" axis="0 0 1"/>
      <inertial pos="0.02 0.01 0" mass="6" diaginertia="0.08 0.1 0.06"/>
      <geom name="torso" type="capsule" fromto="-0.2 0 0 0.2 0.03 0.02" size="0.06"/>
      <body name="saddle" pos="0.05 0.04 0.1" quat="0.8 0.1 0.5 -0.3">
        <geom name="saddle_box" type="box" pos="0.01 0.02 0.03" quat="0.9 0.1 0.2 0.3" size="0.05 0.04 0.02" group="2"/>
        <geom name="saddle_ball" type="sphere" pos="0.03 0 0.06" size="0.02"/>
      </body>
      <body name="limb" pos="0.2 0.0 -0.1" quat="0.95 -0.1 0.2 0.1">
        <joint name="hip" type="hinge" axis="0 0 1"/>
        <inertial pos="0 -0.1 0" mass="0.8" diaginertia="0.009 0.001 0.009"/>
        <geom name="foot" type="ellipsoid" pos="0 -0.2 0" size="0.04 0.06 0.03"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _planar(d):
    x = d / "planar.xml"
    x.write_text(PLANAR_XML)
    return x, mjcf.compile(x, d / "out", nsub=5, name="planar")["model"]


def _drawn(d):
    x = d / "drawn.xml"
    x.write_text(_drawn_xml())
    out = mjcf.compile(x, d / "out", nsub=5, name="drawn")
    return x, out["model"]


def _expanded(d):
    from test_mjcf_compiler import _shipped_case
    _shipped_case(d)
    return d / "expanded.xml", d / "out" / "expanded.dnmodel"


@pytest.fixture(scope="module", params=("drawn", "planar", "expanded"))
def case(request, tmp_path_factory):
    xml, model = {"drawn": _drawn, "planar": _planar, "expanded": _expanded}[request.param](tmp_path_factory.mktemp(request.param))
    raw, m, rgeom = mjcf.compiled_both(xml)
    cpl = mjcf.couplings(m, request.param)
    last = mjcf.tree(m, cpl)[5]
    # the drawn geoms: per engine body, the fused model's geoms on it in their order, planes left out; each with its geom as written
    want = {}
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE:
            want.setdefault(last[int(m.geom_bodyid[g])], []).append(rgeom[g])
    return dict(name=request.param, xml=xml, model=model, jm=load_dnmodel(model), raw=raw, m=m, cpl=cpl, want=want)


def _states(c, n, seed):
    """n random states: MuJoCo's qpos (the coupled joints at c q_master) and the engine's q"""
    rng = np.random.default_rng(seed)
    m, cpl = c["m"], c["cpl"]
    size = {"free": 7, "ball": 4, "slide": 1, "hinge": 1}
    out = []
    for _ in range(n):
        q = np.zeros(m.nq)
        for j in range(m.njnt):
            a, jt = m.jnt_qposadr[j], mjcf.JNT[int(m.jnt_type[j])]
            if jt == "free":
                q[a:a + 3] = rng.uniform(-1.0, 1.0, 3)
            if jt in ("free", "ball"):
                u = rng.normal(size=4)
                q[a + size[jt] - 4:a + size[jt]] = u / np.linalg.norm(u)
            elif j not in cpl:
                q[a] = rng.uniform(-1.0, 1.0)
        for j, (mst, k) in cpl.items():
            q[m.jnt_qposadr[j]] = k * q[m.jnt_qposadr[mst]]
        qr = np.concatenate([q[m.jnt_qposadr[j]:m.jnt_qposadr[j] + size[mjcf.JNT[int(m.jnt_type[j])]]] for j in range(m.njnt) if j not in cpl])
        out.append((q, qr))
    return out


def _mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, _quat(q))
    return R.reshape(3, 3)


def _world(pose, g):
    """a block geom's world position and rotation under its body's pose [pos, quat]"""
    R = _mat(pose[3:7])
    return pose[:3] + R @ np.asarray(g["pos"]), R @ _mat(g["quat"])


def test_geom_poses_are_mujocos(case):
    jm, raw = case["jm"], case["raw"]
    blocks = jm["visual_geoms"]
    assert [v["name"] for v in blocks] == [b["name"] for b in jm["bodies"]]
    assert {i: len(v["geoms"]) for i, v in enumerate(blocks) if v["geoms"]} == {i: len(g) for i, g in case["want"].items()}
    d = mujoco.MjData(raw)
    worst_pos = worst_mat = 0.0
    for q, qr in _states(case, 10, 7):
        d.qpos[:] = q
        mujoco.mj_kinematics(raw, d)
        F = fk_poses(jm, qr)
        for i, geoms in case["want"].items():
            for e, r in zip(blocks[i]["geoms"], geoms):
                p, R = _world(F[i], e)
                worst_pos = max(worst_pos, float(np.max(np.abs(p - d.geom_xpos[r]))))
                worst_mat = max(worst_mat, float(np.max(np.abs(R - d.geom_xmat[r].reshape(3, 3)))))
    print(case["name"], f"{sum(map(len, case['want'].values()))} geoms: pos {worst_pos:.1e} m, mat {worst_mat:.1e}")
    assert worst_pos < TOL and worst_mat < TOL, (worst_pos, worst_mat)


def test_types_sizes_colours_and_groups_are_mujocos(case):
    """against mjv_updateScene, MuJoCo's own reading of the model for drawing, with every geom group shown"""
    raw = case["raw"]
    d = mujoco.MjData(raw)
    mujoco.mj_forward(raw, d)
    opt, cam, scene = mujoco.MjvOption(), mujoco.MjvCamera(), mujoco.MjvScene(raw, maxgeom=2 * raw.ngeom + 100)
    opt.geomgroup[:] = 1
    mujoco.mjv_updateScene(raw, d, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
    seen = {int(s.objid): s for s in scene.geoms[:scene.ngeom] if s.objtype == mujoco.mjtObj.mjOBJ_GEOM}
    blocks = case["jm"]["visual_geoms"]
    for i, geoms in case["want"].items():
        for e, r in zip(blocks[i]["geoms"], geoms):
            s, what = seen[r], raw.geom(r).name
            assert e["type"] == mjcf.GEOM[int(raw.geom_type[r])], what
            assert e["group"] == min(max(int(raw.geom_group[r]), 0), 5), what   # MuJoCo draws a group outside 0..5 in the nearest
            assert np.allclose(e["rgba"], s.rgba, rtol=0, atol=1e-7), (what, e["rgba"], s.rgba)
            if e["type"] != "mesh":   # mjvGeom.size: a sphere's radius three times, a capsule's and cylinder's (r, r, half length)
                z = e["size"]
                size = {1: z * 3, 2: z[:1] * 2 + z[1:], 3: z}[len(z)]
                assert np.allclose(size, s.size, rtol=0, atol=1e-7), (what, size, s.size)


def test_groups_are_clamped_as_mujoco_draws_them(tmp_path):
    """a geom group below 0 or above 5 is drawn by MuJoCo in group 0 or 5 (mjv_addGeoms clamps it); written so, group -1 does not
    crash the renderer's block reader and group 7 does not land in the renderer's self-collision group"""
    from diffneusim.viz.dnrec_io import SELFCOL_RENDER_GROUP
    _, model = _drawn(tmp_path)
    jm = load_dnmodel(model)
    got = {g["pos"][1]: g["group"] for v in jm["visual_geoms"] for g in v["geoms"] if g["type"] == "sphere" and g["size"] == [0.01]}
    assert got == {0.1: 0, 0.12: 5, 0.14: 5}, got
    assert SELFCOL_RENDER_GROUP not in {g["group"] for v in jm["visual_geoms"] for g in v["geoms"]}
    bodies = render_bodies_from_visual_geoms(jm)
    assert sorted({g["group"] for b in bodies for g in b["geoms"]}) == [0, 1, 3, 5], "every geom keeps a group in 0..5"


def test_meshes_are_the_files_vertices(tmp_path):
    """each mesh geom's STL triangles, placed by the block and fk_poses, are the file's vertices (scaled) placed by the file's geom pos
    and quat on the file's body, at random states; wound outward, the mirrored mesh too"""
    from diffneusim.viz.meshes import load_stl
    xml, model = _drawn(tmp_path)
    jm = load_dnmodel(model)
    raw, m, rgeom = mjcf.compiled_both(xml)
    cpl = mjcf.couplings(m, "drawn")
    last = mjcf.tree(m, cpl)[5]
    fused = {raw.geom(rgeom[g]).name: g for g in range(m.ngeom)}
    order = {}
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE:
            order.setdefault(last[int(m.geom_bodyid[g])], []).append(g)
    d = mujoco.MjData(raw)
    files = set()
    for q, qr in _states({"m": m, "cpl": cpl}, 5, 11):
        d.qpos[:] = q
        mujoco.mj_kinematics(raw, d)
        F = fk_poses(jm, qr)
        for name, mesh, body, pos, quat in MESH_GEOMS:
            i = last[int(m.geom_bodyid[fused[name]])]
            e = jm["visual_geoms"][i]["geoms"][order[i].index(fused[name])]
            assert e["type"] == "mesh" and e["scale"] == [1.0, 1.0, 1.0]
            files.add(e["file"])
            tris = load_stl(e["file"])[0].astype(np.float64).reshape(-1, 3, 3)
            p, R = _world(F[i], e)
            got = tris @ R.T + p
            b = raw.body(body).id
            Rb = d.xmat[b].reshape(3, 3)
            ref = d.xpos[b] + ((WEDGE * MESHES[mesh]) @ _mat(quat).T + pos) @ Rb.T
            dist = np.linalg.norm(got.reshape(-1, 3)[:, None, :] - ref[None, :, :], axis=2)
            assert len(tris) == len(WEDGE_FACES), name
            assert dist.min(axis=1).max() < TOL_VERTEX and dist.min(axis=0).max() < TOL_VERTEX, (name, dist.min(axis=1).max())
            normal = np.cross(got[:, 1] - got[:, 0], got[:, 2] - got[:, 0])
            assert (np.einsum("ij,ij->i", normal, got.mean(axis=1) - ref.mean(axis=0)) > 0).all(), f"{name}: a face wound inward"
    assert len(files) == len(MESHES), "one file per mesh, shared by its geoms"
    assert all(pathlib.Path(f).parent == model.parent for f in files)


def test_the_model_moves_and_copies_with_its_meshes(tmp_path):
    """the block names a mesh relative to the .dnmodel's folder, so a moved body directory finds it; the reader gives the absolute path,
    so a copy of the model written elsewhere (as write_model writes one) finds it too"""
    _, model = _drawn(tmp_path)
    moved = tmp_path / "moved"
    shutil.move(model.parent, moved)
    jm = read_model(moved / model.name)
    files = [g["file"] for v in jm["visual_geoms"] for g in v["geoms"] if g["type"] == "mesh"]
    assert files and all(pathlib.Path(f).parent == moved and pathlib.Path(f).is_file() for f in files), files
    copy = tmp_path / "elsewhere" / "copy.dnmodel"
    copy.parent.mkdir()
    copy.write_text(json.dumps(jm))
    assert read_model(copy)["visual_geoms"] == jm["visual_geoms"]
    bodies = render_bodies_from_visual_geoms(load_dnmodel(copy))
    assert sum(len(b["geoms"]) for b in bodies) == sum(len(v["geoms"]) for v in jm["visual_geoms"])


def test_record_and_mp4(tmp_path):
    pytest.importorskip("moderngl")
    import imageio.v2 as imageio
    from diffneusim.viz import renderer, write_record
    xml, model = _drawn(tmp_path)
    raw, m, _ = mjcf.compiled_both(xml)
    cpl = mjcf.couplings(m, "drawn")
    q0, q1 = _states({"m": m, "cpl": cpl}, 2, 3)[0][1], _states({"m": m, "cpl": cpl}, 2, 3)[1][1]
    q = np.tile(q0, (10, 1))
    q[:, 0:3] = [0.0, 0.0, 1.0]
    q[:, 7:] += np.linspace(0.0, 0.3, 10)[:, None] * (q1[7:] - q0[7:])
    q[:, 7:11] /= np.linalg.norm(q[:, 7:11], axis=1, keepdims=True)   # the hip's quaternion
    nv = model_dims(read_model(model))[1]
    info = write_record(model, {"q": q, "qd": np.zeros((10, nv)), "dt": 0.02}, tmp_path / "drawn.dnrec")
    assert info["frames"] == 10
    renderer.to_mp4(str(tmp_path / "drawn.dnrec"), str(tmp_path / "drawn.mp4"), renderer.RenderOptions(width=320, height=240, hud=False))
    frames = [f for f in imageio.get_reader(tmp_path / "drawn.mp4")]   # (list() takes the reader's endless len)
    assert len(frames) == 10 and frames[0].shape == (240, 320, 3)
    assert (np.abs(frames[0].astype(int) - 255).max(axis=2) > 60).sum() > 200, "the body is drawn on the white backdrop"


def test_physics_does_not_read_it(tmp_path):
    """the fused model (diffneusim.model.fuse_fixed, which drops the block) and the body header the engine builds from the law, the
    case and the .dnmodel are the same with the block and without it (the law and the case are written before it)"""
    from diffneusim.engine import gen14, gen_body
    from test_mjcf_muscles import compile_body
    out, _ = compile_body(tmp_path / "body")
    jm = read_model(out["model"])
    bare = {k: v for k, v in jm.items() if k != "visual_geoms"}
    assert any(v["geoms"] for v in jm["visual_geoms"])
    # ("source", the compiler's provenance, is not one of fuse_fixed's keys)
    assert fuse_fixed_bodies({k: v for k, v in jm.items() if k != "source"})[0] == fuse_fixed_bodies(
        {k: v for k, v in bare.items() if k != "source"})[0]
    gen = tmp_path / "gen"
    gen.mkdir()
    x14 = gen14.x14_header(out["law"], gen)[0]
    headers = []
    for name, d in (("with", jm), ("without", bare)):
        (tmp_path / name).mkdir()
        path = tmp_path / name / out["model"].name
        path.write_text(json.dumps(d))
        headers.append(gen_body.body_header(x14.stem, out["case"], path, gen_dir=gen, out_dir=tmp_path / name)[0].read_bytes())
    assert headers[0] == headers[1]


def test_height_field_is_refused(tmp_path):
    x = tmp_path / "hf.xml"
    x.write_text(_drawn_xml().replace("<asset>", '<asset><hfield name="h" nrow="2" ncol="2" size="1 1 0.1 0.1"/>')
                 .replace('<geom name="floor" type="plane" size="0 0 0.1"/>', '<geom name="ground" type="hfield" hfield="h"/>'))
    with pytest.raises(AssertionError, match="'ground' is a hfield"):
        mjcf.compile(x, tmp_path / "out", nsub=5, name="hf")
