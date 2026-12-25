"""The renderer's backdrop: white by default (the look "academic"), dark with RenderOptions.look "studio", a record's skybox,
RenderOptions.background over them. Needs the viz extra and an OpenGL context (no GPU compute)."""
import numpy as np
import pytest

pytest.importorskip("moderngl")

from diffneusim.viz import renderer  # noqa: E402
from diffneusim.viz.dnrec import DnRec  # noqa: E402
from diffneusim.viz.dnrec_io import write_dnrec  # noqa: E402


def _record(path, **kw):
    n = 2
    pose = np.tile(np.array([0, 0, 0.5, 1, 0, 0, 0], np.float32), (n, 1, 1))
    bodies = [{"name": "b", "geoms": [{"type": "sphere", "size": [0.1], "rgba": [0.5, 0.5, 0.5, 1]}]}]
    write_dnrec(str(path), pose, np.zeros((n, 6), np.float32), np.zeros((n, 0, 7), np.float32), np.zeros((n, 0, 4), np.float32),
                np.zeros((n, 1, 7), np.float32), bodies, 0.01, **kw)
    return DnRec(str(path))


def _top_row(clip, tmp_path, **kw):
    """the first row of a level side view: backdrop only, above the floor and the body"""
    import imageio.v2 as imageio
    opt = renderer.RenderOptions(width=64, height=64, hud=False, camera=(-1.57, 0.0, 3.0), **kw)
    png = renderer.snapshots(clip, str(tmp_path / "shot"), frames=[0], opt=opt)[0]
    return imageio.imread(png)[0, :, :3].astype(int)


def test_white_by_default(tmp_path):
    assert (_top_row(_record(tmp_path / "a.dnrec"), tmp_path) >= 250).all()


def test_studio_look_is_a_render_option(tmp_path):
    """the dark studio look is RenderOptions.look, per render: the same process renders both looks"""
    clip = _record(tmp_path / "c.dnrec")
    assert (_top_row(clip, tmp_path, look="studio") <= 60).all()
    assert (_top_row(clip, tmp_path) >= 250).all()
    with pytest.raises(AssertionError, match="one of"):
        _top_row(clip, tmp_path, look="dark")


def test_record_skybox_and_option(tmp_path):
    clip = _record(tmp_path / "b.dnrec", skybox=((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    row = _top_row(clip, tmp_path)
    assert (row[:, 0] > row[:, 2]).all(), row[0]                      # rgb1 (red) at the top
    row = _top_row(clip, tmp_path, background=(0.0, 1.0, 0.0))
    assert (row == [0, 255, 0]).all(), row[0]
