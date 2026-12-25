"""The viewer's controls (diffneusim/viz/gui.py), used by mouse and keys in a window without a display. Needs the gui extra and an OpenGL context (no GPU
compute)."""
import pathlib
import types

import numpy as np
import pytest

pytest.importorskip("moderngl")
pytest.importorskip("imgui_bundle")

from diffneusim import model  # noqa: E402
from diffneusim.viz import gui, viewer  # noqa: E402

from viz_window import DT, T, click, drag, draw, key, picture, press, record, release  # noqa: E402

SIZE = 1100, 620


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("records")
    return record(d / "walk.dnrec"), record(d / "other.dnrec", lean=0.3, frames=T // 2)


@pytest.fixture
def where(monkeypatch):
    """where[label]: the middle of the last control drawn under that label; where["plot"]: the plots' rectangles, in the last frame."""
    spots = {"plot": {}}

    def watch(name):
        real = getattr(gui.imgui, name)

        def seen(label, *a, **k):
            out = real(label, *a, **k)
            (x0, y0), (x1, y1) = gui.imgui.get_item_rect_min(), gui.imgui.get_item_rect_max()
            spots[label] = (x0 + x1) / 2, (y0 + y1) / 2, x0, x1
            return out
        monkeypatch.setattr(gui.imgui, name, seen)
    for name in ("button", "small_button", "invisible_button", "checkbox", "slider_float", "input_text_with_hint", "selectable", "drag_float"):
        watch(name)
    lines = gui.implot.plot_inf_lines

    def plot(*a):
        spots["plot"][gui.implot.get_current_context() and len(spots["plot"])] = (*gui.implot.get_plot_pos(), *gui.implot.get_plot_size(), gui.implot.get_plot_limits().x.min, gui.implot.get_plot_limits().x.max)
        return lines(*a)
    monkeypatch.setattr(gui.implot, "plot_inf_lines", plot)
    return spots


def at(where, label):
    return where[label][:2]


def controls(v):
    """This test is about the controls: the scene is not drawn, which takes most of the time."""
    v.scene.render = lambda *a: None
    return v


def test_the_picture_is_the_window(view, files):
    """What opens is the bar alone; the rest shows the scene as the renderer draws it, but for the axes and the tab at the edge."""
    v = view(files[0], SIZE)
    v.playing = False
    draw(v)
    w, h = SIZE
    assert not (v.gui.plot or v.gui.view or v.gui.inspect) and np.prod(v.gui.free) / (w * h) > 0.92
    full, real = picture(v), v.gui.draw
    v.gui.draw = lambda *a: gui.imgui.render()
    draw(v)
    bare, v.gui.draw = picture(v), real
    differ = np.abs(full - bare).max(axis=2) > 0
    differ[:70, -70:] = differ[h // 2 - 60:h // 2 + 40, -20:] = False
    assert not differ[:int(v.gui.free[1])].any() and differ[int(v.gui.free[1]) + 1:].mean() > 0.9


def test_the_time_line(view, files, where):
    v = controls(view(files[0], SIZE))
    assert v.playing and v.follow is False
    before = v.frame
    draw(v, 6)
    assert v.frame > before
    click(v, *at(where, "Pause"))
    assert not v.playing
    x, y, x0, x1 = where["time"]
    click(v, x, y)
    assert abs(v.frame - (T - 1) / 2) < 0.6
    press(v, x, y)
    drag(v, x + 100, y)
    drag(v, x1 + 300, y)                                            # beyond the end, it stays at the end
    assert v.frame == T - 1
    drag(v, x0 + 5, y)
    release(v, x0 + 5, y)
    assert v.frame == 0.0
    click(v, *at(where, ">"))
    key(v, "RIGHT")
    assert v.frame == 2.0
    click(v, *at(where, "<"))
    assert v.frame == 1.0
    # the loop: the In handle by mouse, the Out one by key
    grip = 4 * v.gui.s
    press(v, x0 + grip, y)
    drag(v, x0 + grip + 0.25 * (x1 - x0), y)
    release(v, x0 + grip + 0.25 * (x1 - x0), y)
    assert abs(v.loop[0] - 0.25 * T) <= 1 and v.loop[1] == T - 1 and v.frame == 1.0
    v.seek(30)
    key(v, "O")
    assert v.loop[1] == 30
    key(v, "SPACE")
    assert v.playing
    seen = []
    for _ in range(80):
        draw(v, 1)
        seen.append(v.now)
    assert min(seen) == v.loop[0] and max(seen) == 30
    for _ in range(9):
        key(v, "LEFT_BRACKET")
    assert v.speed == pytest.approx(0.1)


def test_the_views(view, files, where):
    v = controls(view(files[0], SIZE))
    click(v, *at(where, "Pause"))
    v.seek(40)
    far = v.cam.distance
    for name, look in (("Front", (-1, 0)), ("Side", (0, 1)), ("Rear", (1, 0))):
        click(v, *at(where, name))
        d = (v.cam.target - v.cam.eye())[:2]
        np.testing.assert_allclose(d / np.linalg.norm(d), look, atol=1e-5)
        assert v.view_name == name and v.cam.distance == far
        np.testing.assert_allclose(v.cam.target, v.scene.com[40, 0], atol=1e-5)
    click(v, *at(where, "Top"))
    assert v.cam.eye()[2] - v.cam.target[2] > 0.99 * far
    click(v, *at(where, "Follow"))
    v.seek(5)
    draw(v)
    assert v.follow
    np.testing.assert_allclose(v.cam.target, v.scene.com[5, 0], atol=1e-5)


def test_a_click_in_the_plot_goes_there(view, files, where):
    v = controls(view(files[0], SIZE))
    click(v, *at(where, "Pause"))
    click(v, *at(where, "Plot"))
    assert list(v.gui.shown.items()) == [(v.curves.first()[0], 0), ("COM height", 1)]
    where["plot"].clear()
    draw(v, 1)
    (x, y, w, h, t0, t1), other = where["plot"].values()
    assert t0 == pytest.approx(0.0, abs=1e-6) and t1 == pytest.approx((T - 1) * DT, abs=1e-6) and other[:2] != (x, y)
    click(v, x + 0.7 * w, y + 0.5 * h)
    assert abs(v.frame - 0.7 * (T - 1)) < 0.6
    press(v, x + 0.2 * w, y + 0.3 * h)
    drag(v, x + 0.4 * w, y + 0.9 * h)
    release(v, x + 0.4 * w, y + 0.9 * h)
    assert abs(v.frame - 0.4 * (T - 1)) < 0.6
    # and by name: typing does not reach the viewer's keys
    muscle = v.muscle_names[0]
    click(v, *at(where, "##add"))
    for c in f"{muscle} act":
        v.wnd.unicode_char_entered_func(c)
        key(v, c.upper()) if c.isalpha() else draw(v, 1)
    assert v.sim is None and v.gui.text["add"] == f"{muscle} act" and f"{muscle} activation" in where
    click(v, *at(where, f"{muscle} activation"))
    assert v.gui.shown[f"{muscle} activation"] == 2 and v.gui.text["add"] == ""
    click(v, *at(where, "x##COM height"))
    v.gui.show("COM x")
    assert v.gui.shown["COM x"] == 1 and v.gui.shown[f"{muscle} activation"] == 2           # the others keep their colours
    key(v, "C")
    assert not v.gui.plot and v.gui.free[1] > 0.9 * SIZE[1]


def test_a_click_on_a_muscle_names_it(view, files, where):
    v = view(files[0], SIZE)
    click(v, *at(where, "Pause"))
    row = v.scene.mtu_poly[v.now]
    spots = [v.gui._project(r[1:1 + 3 * int(r[0])].reshape(-1, 3))[:2, :2].mean(axis=0) for r in row]
    i = next(i for i, p in enumerate(spots) if v.gui.pick(*p) == i)
    click(v, *spots[i])
    assert v.gui.picked == ("muscle", i)
    draw(v)
    shown = picture(v)
    press(v, 40, 40)
    drag(v, 90, 60, 50, 20)                                         # a drag turns the camera, and picks nothing
    release(v, 90, 60)
    assert v.gui.picked == ("muscle", i)
    v.reset_camera()
    click(v, 30, 30)
    assert v.gui.picked is None
    draw(v)
    x, y = (int(k) for k in spots[i])
    assert np.abs(picture(v) - shown)[max(y - 20, 0):y + 20, max(x - 20, 0):x + 20].max() > 60
    key(v, "G")                                                     # hidden muscles are not found
    while v.scene.muscle_mode != "off":
        key(v, "G")
    assert v.gui.pick(*spots[i]) is None


def test_the_force_of_a_muscle(view, tmp_path, monkeypatch):
    """A picked muscle's force is the record's at this moment, and its curve is in the plot under its own axis; without forces the list says so."""
    words, real = [], gui.imgui.text
    monkeypatch.setattr(gui.imgui, "text", lambda s: (words.append(s), real(s))[1])
    nm = len(model.read_model(model.bodies()["M290C-SRC"])["muscles"])
    pull = 40.0 * np.arange(T)[:, None] + np.arange(nm)
    for more, said in ((dict(muscle_force=pull), "1207 N"), ({}, "not in this record")):
        v = controls(view(record(tmp_path / "a.dnrec", **more), SIZE))
        v.seek(30)
        v.gui.inspect, v.gui.picked = True, ("muscle", 7)
        words.clear()
        draw(v)
        assert said in words, words
        name = v.muscle_names[7]
        v.gui.show(f"{name} force")
        v.gui.plot = True
        words.clear()
        draw(v)
        assert (f"{name} force" in v.gui.shown) == bool(more)


def test_sliders_pose_a_body(view, where):
    v = controls(view(model.bodies()["M290C-SRC"], SIZE))
    assert "Plot" not in where and "Play" not in where              # one pose has no time
    click(v, *at(where, "<##tab"))
    assert v.gui.inspect
    click(v, *at(where, "##find"))
    for c in "knee_angle_r":
        v.wnd.unicode_char_entered_func(c)
        draw(v, 1)
    i = v.joint_names.index("knee_angle_r")
    pose = v.scene.poses[0].copy()
    x, y, x0, x1 = where["##value"]
    press(v, x, y)
    drag(v, x0 + 0.8 * (x1 - x0), y)
    release(v, x0 + 0.8 * (x1 - x0), y)
    draw(v)
    c = v._joint_ctl[i]
    assert abs((v._ctrl_q[c["q"]] - c["lo"]) / (c["hi"] - c["lo"]) - 0.8) < 0.08 and np.abs(v.scene.poses[0] - pose).max() > 0.05
    low = v.scene.poses[0, 1:, 2].min()                             # body 0 is the world
    click(v, *at(where, "Hang"))
    draw(v)
    assert v._hang and v.scene.poses[0, 1:, 2].min() > low + 0.1
    click(v, *at(where, "Reset pose"))
    draw(v)
    assert not v._hang
    np.testing.assert_array_equal(v.scene.poses[0], pose)


def test_a_second_record_over_the_first(view, files, where):
    """Dropped on the window it asks, then it is there in step, can be hidden, and leaves nothing behind."""
    v = view(files[0], SIZE)
    click(v, *at(where, "Pause"))
    v.seek(20)
    draw(v)
    alone = picture(v)
    v.wnd.files_dropped_event_func(300, 200, [str(files[1])])
    draw(v)
    assert v.dropped == files[1] and v.ghost is None
    click(v, *at(where, "Compare as ghost"))
    draw(v)
    assert v.ghost.name == "other.dnrec" and v.clip_path == str(files[0]) and v.dropped is None and v.now == 20
    draw(v)
    v.gui.view = True
    both = picture(v)
    top = slice(0, 400), slice(100, 700)
    assert (np.abs(both - alone)[top].max(axis=2) > 12).mean() > 0.002
    v.seek(T - 1)                                                   # the shorter one waits at its end
    draw(v)
    v.seek(20)
    draw(v)
    click(v, *at(where, "Ghost"))
    assert not v.ghost.shown and np.abs(picture(v) - alone)[top].max() <= 8
    v._set_look(look="studio")
    draw(v)
    assert v.scene._extras[0]["enabled_geom_groups"] == set()       # and stays hidden in another look
    click(v, *at(where, "x##ghost"))
    draw(v)
    assert v.ghost is None and not v.scene._extras
    v.wnd.files_dropped_event_func(300, 200, [str(files[1])])
    draw(v)
    click(v, *at(where, "Open"))
    assert v.clip_path == str(files[1]) and v.ghost is None and v.loop == [0, T // 2 - 1]


def test_a_picture_without_the_controls(view, files, where, tmp_path, monkeypatch):
    from PIL import Image
    monkeypatch.setattr(pathlib.Path, "home", lambda: tmp_path)
    v = view(files[0], SIZE)
    v._reveal_in_file_browser = lambda path: None
    click(v, *at(where, "Pause"))
    v.gui.inspect = v.gui.plot = True
    v.gui.picked = "muscle", 0
    draw(v)
    click(v, *at(where, "PNG"))
    out, = (tmp_path / "Pictures" / "diffneusim").iterdir()
    got = np.asarray(Image.open(out)).astype(int)
    v.gui.draw = lambda *a: gui.imgui.render()
    draw(v)
    w, h = (int(k) for k in v.gui.free)
    assert got.shape == (h, w, 3) and np.array_equal(got, picture(v)[:h, :w])


def test_without_the_extra(files, monkeypatch):
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "imgui_bundle" else real(name, *a))
    with pytest.raises(SystemExit, match=r'pip install "diffneusim\[gui\]"$'):
        viewer._run_window(str(files[0]), None, 480, 300, 0)
    monkeypatch.setattr(viewer.sys, "version_info", (3, 10, 4))
    with pytest.raises(SystemExit, match=r"Python 3\.11 or later \(this is 3\.10\)$"):
        viewer._run_window(str(files[0]), None, 480, 300, 0)


def test_a_body_by_its_name(files, tmp_path):
    names = viewer.discover_models()
    assert {"M290C-SRC", "M356C-SRC", "UNITREE-G1"} <= set(names) and len(set(names.values())) == len(names)
    path = names["M290C-SRC"]
    assert viewer.resolve_model("M290C-SRC", names) == viewer.resolve_model(pathlib.Path(path).stem, names) == path
    assert viewer.resolve_model(str(files[0]), names) == str(files[0]) and viewer.resolve_model(None, names) == names["M356C-SRC"]
    with pytest.raises(SystemExit, match="M290: no such file, and no body of that name"):
        viewer.resolve_model("M290", names)


def test_input_after_the_closing_key(view, files, monkeypatch):
    """The release of the key that closes the window comes when the panels are gone."""
    v = view(files[0])
    k, held = v.wnd.keys, types.SimpleNamespace(shift=False, ctrl=False, alt=False)
    v.wnd.key_event_func(k.Q, k.ACTION_PRESS, held)
    assert v.wnd.is_closing
    monkeypatch.setattr(v.gui, "_use", lambda: pytest.fail("the panels are gone"))
    v.wnd.key_event_func(k.Q, k.ACTION_RELEASE, held)
    v.wnd.unicode_char_entered_func("q")
    v.wnd.mouse_position_event_func(5, 5, 1, 1)
    v.wnd.mouse_scroll_event_func(0.0, 1.0)


def test_another_window_size(view, files):
    """moderngl goes on calling the window's framebuffer as large as at the start: the picture, the panels and the PNG take the present size."""
    v, saved = view(files[0]), []
    bar = picture(v)[-3, 3]
    v.wnd._width, v.wnd._height = v.wnd._buffer_width, v.wnd._buffer_height = 400, 260
    v._save_capture = saved.append
    v.capture()
    draw(v)
    p = picture(v)
    assert p.shape == (260, 400, 3)
    assert saved[0].shape == (round(v.gui.free[1]), 400, 3)
    assert (p[-3, 3] == bar).all() and (p[-3, -3] == bar).all() and not (p[3, 3] == bar).all()


def test_a_screen_that_draws_larger(view, files, monkeypatch):
    """The window is moved to a screen at 150 % and back, on Windows or X11."""
    monkeypatch.setattr(viewer, "sys", types.SimpleNamespace(platform="linux"))
    v = view(files[0], size=(900, 600))
    v.playing = False
    v.gui.plot = True
    draw(v)
    before = picture(v)
    v.wnd._window = types.SimpleNamespace(dpi=144)
    draw(v)
    bar = before[-3, 3]
    assert v.gui.s == 1.5 and np.abs(picture(v)[-60:-50, 3] - bar).max() <= 2 and abs(v.gui.free[1] - (600 - 1.5 * (44 + 176))) < 2 + 0.1 * 600
    v.wnd._window.dpi = 96
    draw(v)
    assert v.gui.s == 1.0 and np.abs(picture(v) - before).max() <= 2


def test_a_mac_window_on_another_screen(view, files, where, monkeypatch):
    """A Mac's window keeps its size in points and gets a framebuffer of two pixels a point, or loses it again: the panels stay as large, and a click is
    still on what is seen there."""
    v = view(files[0], SIZE)
    v.playing = False
    draw(v)
    wnd, one, told = v.wnd, v.wnd.fbo, []

    def on_resize(w, h):                                 # as moderngl-window's pyglet window has it
        told.append((w, h))
        wnd._width, wnd._height = w, h
        wnd._buffer_width, wnd._buffer_height = wnd._window.get_framebuffer_size()
    wnd.on_resize = on_resize
    monkeypatch.setattr(viewer, "sys", types.SimpleNamespace(platform="darwin"))
    two = v.ctx.simple_framebuffer((2 * SIZE[0], 2 * SIZE[1]))
    bar = picture(v)[-3, 3]
    for px, fbo in ((2, two), (1, one), (2, two)):
        wnd._window = types.SimpleNamespace(dpi=144, get_size=lambda: SIZE, get_framebuffer_size=lambda px=px: (px * SIZE[0], px * SIZE[1]))
        wnd._fbo = fbo
        draw(v, 1)
        assert v.gui.s == 1.0 and wnd.size == SIZE and wnd.buffer_size == fbo.size       # from the first frame on
        draw(v)
        p = picture(v)
        assert (p[-px * 44 + 2, 3] == bar).all() and not (p[-px * 44 - 3, 3] == bar).all()
        shown = v.gui.plot
        click(v, *at(where, "Plot"))
        assert v.gui.plot is not shown
        click(v, *at(where, "Plot"))
    assert told == [SIZE] * 3
    wnd._fbo = one


def test_a_key_right_after_enter(view, files, where):
    """On a slow screen the next key comes before the plot's field has the keyboard back: it is still for the field."""
    v = view(files[0], SIZE)
    v.gui.plot = True
    draw(v)
    k, held = v.wnd.keys, types.SimpleNamespace(shift=False, ctrl=False, alt=False)
    click(v, *at(where, "##add"))
    for c in "com x":
        v.wnd.unicode_char_entered_func(c)
        draw(v, 1)
    for frames in range(1, 8):
        v.wnd.key_event_func(k.ENTER, k.ACTION_PRESS, held)
        v.wnd.key_event_func(k.ENTER, k.ACTION_RELEASE, held)
        for _ in range(frames):
            draw(v, 1)
            assert v.gui.typing
    assert "COM x" in v.gui.shown
    key(v, "ESCAPE")
    draw(v)
    assert not v.gui.typing and not v.wnd.is_closing
    v.wnd.key_event_func(k.ESCAPE, k.ACTION_PRESS, held)
    assert v.wnd.is_closing
