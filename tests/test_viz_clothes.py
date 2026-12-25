"""Solved clothes on the dressed person (diffneusim/viz/clothes.py) and the tool that prepares them (tools/clothes). Needs the viz extra and an OpenGL
context, the tool's part scipy as well; the solver itself is not run here."""
import argparse
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("moderngl")

from diffneusim import model  # noqa: E402
from diffneusim.viz import clothes, looks, renderer, viewer, write_record  # noqa: E402
from diffneusim.viz import skin as S  # noqa: E402
from diffneusim.viz.dnrec import DnRec  # noqa: E402

N, DT = 5, 0.01
OPT = dict(width=150, height=300, hud=False, look="realistic", place="white", skin="human", subframes=1, aperture=0.0, camera=(0.0, 0.0, 3.0, 0.05), dist_scale=0.75)


def scene_of(clip, **kw):
    opt = renderer.RenderOptions(**{**OPT, **kw})
    ctx, ms, fbo, scene, cam, _, proj = renderer._setup_offscreen(clip, opt)

    def picture(frame):
        scene.realistic._still = None
        return renderer._render_frame(ctx, ms, fbo, scene, cam, proj, 150, 300, frame, opt.background).astype(int)
    return scene, picture


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """The body slides sideways."""
    _, nv, nm, *_ = model.model_dims(model.read_model(model.bodies()["M416C-SRC"]))
    out = tmp_path_factory.mktemp("rec") / "turn.dnrec"
    viewer._dnmodel_to_dnrec(model.bodies()["M416C-SRC"], str(out))
    q = np.tile(DnRec(str(out)).channel("qpos")[:, :, 0].astype(float), (N, 1))
    q[:, 1] += 0.02 * np.arange(N)
    write_record("M416C-SRC", dict(q=q, qd=np.zeros((N, nv)), lce=np.full((N, nm), 0.1), activation=np.full((N, nm), 0.4), dt=DT), out)
    clip = DnRec(str(out))
    clip.where = str(out)
    return clip


@pytest.fixture(scope="module")
def worn(clip, tmp_path_factory):
    """A clothes file whose garments follow the bones, 0.1 m wider about their middle in the last frame; and the garments' own points."""
    scene, _ = scene_of(clip)
    person = scene.realistic.people[0][0]
    points, garments = {}, {n: clothes.Garment(person.surface, person.fitted, person.body, n) for n in clothes.GARMENTS}
    for name, g in garments.items():
        h = np.c_[g.x, np.ones(len(g.x))]
        points[name] = np.stack([np.einsum("vb,bij,vj->vi", g.w, np.where((person.body < 0)[:, None, None], 0.0, person._place(p, None)), h, optimize=True) for p in clip.pose()])
        out = points[name][-1] - points[name][-1].mean(axis=0)
        points[name][-1] += 0.1 * out / np.linalg.norm(out, axis=1, keepdims=True)
    path = tmp_path_factory.mktemp("clothes") / "turn.npz"
    clothes.save(path, DT, points)
    return str(path), points, garments


def test_a_file_keeps_the_points(worn):
    path, points, _ = worn
    track = clothes.Track(path)
    for name in clothes.GARMENTS:
        assert np.abs(track.at(name, 2 * DT) - points[name][2]).max() < 1e-4
        assert np.abs(track.at(name, 2.5 * DT) - 0.5 * (points[name][2] + points[name][3])).max() < 1e-4
        assert np.allclose(track.at(name, 9.0), track.at(name, (N - 1) * DT))


def test_points_come_back_to_their_places(clip, worn):
    """Cloth that follows the bones, put back into the surface's own pose, is the garment that is stored."""
    path, points, garments = worn
    scene, _ = scene_of(clip, clothes=path)
    person = scene.realistic.people[0][0]
    G = np.where((person.body < 0)[:, None, None], 0.0, person._place(clip.pose()[2], None))
    v = S.dress(person.surface, person.fitted, person.body).vertices
    for name, g in garments.items():
        x, n = g.drawn(points[name][2], G)
        mine = v[v["piece"] == S.PIECES.index(name)]
        far = np.linalg.norm(x - mine["x"], axis=1)
        assert len(x) == len(mine) and np.median(far) < 5e-4 and np.quantile(far, 0.99) < 5e-3, (name, np.median(far), np.quantile(far, 0.99))
        assert np.median((n * mine["n"]).sum(axis=1)) > 0.99


def test_the_picture_shows_them(clip, worn):
    picture = scene_of(clip)[1]
    plain = {f: picture(f) for f in (2, N - 1)}                       # one offscreen scene at a time
    scene, picture = scene_of(clip, clothes=worn[0])
    share = lambda a, b: (np.abs(a - b).max(axis=2) > 40).mean()
    same, wide = share(picture(2), plain[2]), picture(N - 1)
    assert same < 0.01 and share(wide, plain[N - 1]) > 0.02 + same, (same, share(wide, plain[N - 1]))
    scene.poses[N - 1, :, 2] += 1e-4                                  # moved by hand: the stored clothes
    assert share(picture(N - 1), plain[N - 1]) < 0.01


def test_a_file_belongs_to_one_record(clip, worn, tmp_path):
    points = worn[1]
    clothes.save(tmp_path / "short.npz", DT, {n: p[:2] for n, p in points.items()})
    clothes.save(tmp_path / "away.npz", DT, {n: p + [3.0, 0.0, 0.0] for n, p in points.items()})
    clothes.save(tmp_path / "other.npz", DT, {n: p[:, :-1] for n, p in points.items()})
    for name, why in (("short", "solved for one record"), ("away", "another record"), ("other", "other clothes")):
        with pytest.raises(AssertionError, match=why):
            scene_of(clip, clothes=str(tmp_path / f"{name}.npz"))


def test_the_option_on_the_command_line():
    ap = argparse.ArgumentParser()
    looks.add_arguments(ap)
    assert looks.options(ap.parse_args(["--look", "realistic", "--skin", "human", "--clothes", "a.npz"]))["clothes"] == "a.npz"
    assert "clothes" not in looks.options(ap.parse_args([]))
    with pytest.raises(AssertionError, match="dressed person"):
        looks.options(ap.parse_args(["--look", "realistic", "--clothes", "a.npz"]))


@pytest.fixture(scope="module")
def tool():
    pytest.importorskip("scipy")
    path = pathlib.Path(__file__).resolve().parents[1] / "tools" / "clothes" / "clothes.py"
    if not path.is_file():
        pytest.skip("the tools are not part of this copy")
    spec = importlib.util.spec_from_file_location("clothes_tool", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_crossings_are_found(tool):
    x, tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), np.array([[0, 1, 2]])
    e = np.array([[0, 1], [2, 3]])
    lines = np.array([[0.2, 0.2, -0.1], [0.2, 0.2, 0.1], [0.9, 0.9, -0.1], [0.9, 0.9, 0.1]])
    assert [k.tolist() for k in tool.crossings(lines, e, x, tri)] == [[0], [0]]


def test_the_scene_starts_clean_and_ends_on_the_record(clip, tool, tmp_path):
    """tools/clothes: nothing crosses at the start (asserted there), the body begins still and arrives at the record's poses."""
    tool.scene(clip.where, tmp_path / "work")
    with np.load(tmp_path / "work" / "body.npz") as z:
        body = z["vertices"]
    lead = round(tool.LEAD / DT)
    assert len(body) == lead + N and np.isfinite(body).all()
    assert np.linalg.norm(body[lead] - body[lead - 1], axis=1).max() < 0.02
    y = np.array([[0.0, 0.0, -0.05], [0.0, 0.0, 0.001], [0.0, 0.0, 0.5]])
    flat, up = np.stack(np.meshgrid(np.linspace(-0.1, 0.1, 21), np.linspace(-0.1, 0.1, 21), [0.0]), axis=-1).reshape(-1, 3), np.tile([0.0, 0.0, 1.0], (441, 1))
    out = tool.pushed(y, tool.cKDTree(flat), flat, up, -0.02)
    assert np.allclose(out[:, 2], [-0.016, tool.GAP, 0.5])            # laid on the floor; moved out of the body; left alone
