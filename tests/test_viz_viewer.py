"""The interactive viewer (diffneusim/viz/viewer.py), driven without a visible window: what stays when the look changes, and what a photo that cannot be
read does. Needs the gui extra and an OpenGL context (no GPU compute)."""
import numpy as np
import pytest

pytest.importorskip("moderngl")
pytest.importorskip("imgui_bundle")

from diffneusim import model  # noqa: E402

from viz_window import drag, draw, key, picture, press, release  # noqa: E402


def test_another_look_shows_the_same_state(view):
    """Sliders and a live simulation write into the scene that is open: the next look's scene goes on from there, and so does the one after it."""
    v = view(model.bodies()["M416C-SRC"])
    file = v.scene.poses[0].copy()
    joint = v.joint_names.index("knee_angle_r")
    v.set_joint(joint, 1.5)
    v.set_muscle(5, 1.0)
    v.scene.contact = np.array([[[0.1, 0.0, 0.0, 0.0, 0.0, 500.0, 1.0]]], np.float32)            # as a live simulation does
    key(v, "H")
    draw(v)
    pose, shown, shadow = v.scene.poses[0].copy(), v.scene, v.scene.show_shadow
    assert np.abs(pose - file).max() > 0.05 and v.scene.activation[0, 5, 0] == 1.0
    looks = []
    for _ in range(3):
        key(v, "L")
        draw(v)
        assert v.scene is not shown
        shown = v.scene
        looks.append(v._opt.look)
        np.testing.assert_array_equal(v.scene.poses[0], pose)
        assert v.scene.activation[0, 5, 0] == 1.0 and v.scene.contact.shape == (1, 1, 7) and v.scene.show_shadow == shadow
    assert looks == ["studio", "realistic", "academic"]
    v.set_joint(joint, 0.2)                            # and the slider moves what is shown now
    draw(v)
    assert np.abs(v.scene.poses[0] - pose).max() > 0.05


def test_the_slider_that_opens_the_person(view, monkeypatch):
    """It is dragged in the View panel; the line stays in another place, and goes with another skin. It is a share of what no panel covers."""
    from diffneusim.viz import gui
    real, where = gui.imgui.slider_float, {}

    def slider(label, *a, **k):
        out = real(label, *a, **k)
        where[label] = *gui.imgui.get_item_rect_min(), gui.imgui.get_item_rect_max().y
        return out
    monkeypatch.setattr(gui.imgui, "slider_float", slider)
    v = view(model.bodies()["M416C-SRC"], (640, 400), look="realistic", place="white", skin="human")

    def seen():
        """the picture without the panels, below the axes"""
        v.gui.view = False
        draw(v)
        return picture(v)[80:int(v.gui.free[1]) - 2, :-20]
    whole = seen()
    v.gui.view = True
    draw(v)
    x0, y0, y1 = where["Open (skin)"]
    x, y = lambda share: x0 + 8 + share * (150 - 16), (y0 + y1) / 2         # as wide as gui.py makes it, less the grip
    press(v, x(0.2), y)
    assert abs(v._opt.wipe - 0.2) < 0.06
    drag(v, x(0.52), y)
    release(v, x(0.52), y)
    assert abs(v._opt.wipe - 0.52) < 0.06 and v.scene.wipe(0) == v._opt.wipe == v.open_share and v._drag is None
    line, now = round(v._opt.wipe * v.wnd.size[0]), seen()
    assert (now[:, line] == 255).all() and np.abs(now - whole)[:, :line - 5].mean() > 2 and np.abs(now - whole)[:, line + 5:].mean() < 0.2
    v.gui.inspect = True
    draw(v)
    assert v.scene.wipe(0) == pytest.approx(v._opt.wipe * v.gui.free[0] / v.wnd.size[0])
    v.gui.inspect = False
    v._set_look(place="studio")
    draw(v)
    assert v._opt.place == "studio" and v.scene.wipe(0) == v._opt.wipe
    key(v, "S")
    draw(v)
    assert v.scene.skin == "half" and v.scene.wipe is None


def test_a_place_one_comes_back_to(view):
    """has its court or pitch where it was"""
    v = view(model.bodies()["UNITREE-G1"], look="realistic", place="track", place_at=(3.0, -2.0, 0.4))
    r = v.scene.realistic
    first = r.field()
    assert np.allclose(first, (3.0, -2.0, 0.4), atol=1e-6), first
    v._set_look(place="studio")
    draw(v)
    v._set_look(place="track")
    draw(v)
    assert v.scene.realistic is not r and np.allclose(v.scene.realistic.field(), first, atol=1e-6), v.scene.realistic.field()


def test_a_photo_that_cannot_be_read_changes_nothing(view, tmp_path, capsys):
    v = view(model.bodies()["UNITREE-G1"])
    before = picture(v)
    (tmp_path / "broken.hdr").write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 64 +X 128\n" + bytes(100))
    capsys.readouterr()
    v.on_files_dropped_event(5, 5, [str(tmp_path / "broken.hdr")])
    draw(v)
    assert "broken.hdr" in capsys.readouterr().out and "broken.hdr" in v.message
    v._note = "", 0.0                                              # the line that says so
    draw(v)
    assert v._opt.look == "academic" and np.abs(picture(v) - before).max() <= 1
