"""The interactive viewer without a visible window, for the tests: open it on a file, let it draw, and use it by mouse and keys as a person does."""
import time
import types

import numpy as np
import pytest

from diffneusim import model
from diffneusim.viz import signals, write_record

T, DT = 60, 0.02


@pytest.fixture
def view(monkeypatch):
    """view(path, **options) -> the viewer, open on this model or record."""
    mglw = pytest.importorskip("moderngl_window")
    pytest.importorskip("imgui_bundle")
    from moderngl_window.context.headless.window import Window
    from diffneusim.viz import viewer
    made = []

    def run(cls, args=None, timer=None):
        win = Window(title=cls.title, size=cls.window_size, gl_version=cls.gl_version, aspect_ratio=None, vsync=False, resizable=True)
        mglw.activate_context(window=win)
        names = [k for k in dir(win.keys) if k.isupper()]             # a window without a display has no keys: give each its number
        win.keys = types.SimpleNamespace(**{k: 1000 + i for i, k in enumerate(names)})
        made.append(cls(ctx=win.ctx, wnd=win, timer=None))

    def start(path, size=(480, 300), **options):
        viewer._run_window(str(path), None, *size, 0, **options)
        draw(made[-1])
        return made[-1]
    monkeypatch.setattr(mglw, "run_window_config", run)
    yield start
    for v in made:
        v.on_close()
        v.wnd.close()
        v.wnd.destroy()


def draw(v, n=3):
    for _ in range(n):
        v.wnd.use()
        v._last_input_t = time.perf_counter()                      # never idle, so it does not wait
        v.on_render(0.0, 1 / 60)
        v.wnd.swap_buffers()


def picture(v):
    """What the window shows, panels and all."""
    return v._read().astype(int)


def press(v, x, y, button=1):
    v.wnd.mouse_position_event_func(x, y, 1, 1)
    draw(v, 2)                                                     # one frame finds what is under the pointer
    v.wnd.mouse_press_event_func(x, y, button)
    draw(v, 2)


def drag(v, x, y, dx=3, dy=0):
    v.wnd.mouse_drag_event_func(x, y, dx, dy)
    draw(v, 2)


def release(v, x, y, button=1):
    v.wnd.mouse_release_event_func(x, y, button)
    draw(v, 2)


def click(v, x, y, button=1):
    press(v, x, y, button)
    release(v, x, y, button)


def key(v, name, shift=False):
    k = v.wnd.keys
    held = types.SimpleNamespace(shift=shift, ctrl=False, alt=False)
    for action in (k.ACTION_PRESS, k.ACTION_RELEASE):
        v.wnd.key_event_func(getattr(k, name), action, held)
        draw(v, 1)


def record(path, lean=0.0, frames=T, **more):
    """A record of the leg and trunk body that goes 1.2 m along x and bends its right knee by a half sine, one muscle at work."""
    jm = model.read_model(model.bodies()["M290C-SRC"])
    nq, nv, nm = model.model_dims(jm)[:3]
    t = np.linspace(0.0, 1.0, frames)
    knee = next(b for b in jm["bodies"] if "knee" in b.get("joint_name", "") and "coupled" not in b)
    q, qd, act = np.zeros((frames, nq)), np.zeros((frames, nv)), np.full((frames, nm), 0.05)
    q[:, [c["q"] for c in signals.coordinates(jm) if c["kind"] == "turn"]] = 1.0            # no rotation, as a quaternion
    q[:, 0], q[:, 2], q[:, knee["qadr"]] = 1.2 * t, 0.95, lean + np.sin(np.pi * t)
    qd[:, knee["vadr"]] = np.pi * np.cos(np.pi * t) / (DT * (frames - 1))
    act[:, 0] = t
    write_record("M290C-SRC", dict(q=q, qd=qd, lce=np.full((frames, nm), 0.08), activation=act, dt=DT, **more), path)
    return path
