"""Interactive `.dnrec` player (moderngl-window).

Window playback of an engine-produced `.dnrec`: play/pause, scrub the timeline,
change playback speed, orbit/pan/zoom the camera, toggle overlays. Physics is
100% the engine's (poses read from the dump); this only draws.

Run:
  python tools/viz/play.py <in.dnrec>

Controls (printed at startup):
  Space        play / pause
  Left/Right   step one frame (paused) ; Home/End jump to start/end
  [ / ]        playback speed down / up
  Drag LMB     orbit ; Drag RMB (or Shift+LMB) pan ; Wheel zoom
  F            toggle contact force arrow / G cycle muscle render mode / T COM trail / H shadow
  0-9          toggle geom render group N
  C            toggle caption HUD
  R            reset camera
  Esc / Q      quit
A scrub bar at the bottom shows the timeline; click/drag it to seek.
"""
from __future__ import annotations

import sys

import numpy as np
import moderngl
import moderngl_window as mglw
from moderngl_window import geometry  # noqa: F401 (ensures GL bootstrap)

from diffneusim.viz.dnrec import DnRec
from diffneusim.viz.camera import OrbitCamera
from diffneusim.viz import renderer


class Player(mglw.WindowConfig):
    gl_version = (3, 3)
    title = "diffneusim .dnrec player"
    window_size = (1280, 720)
    aspect_ratio = None
    resizable = True
    # dnrec path injected via argv (mglw passes unknown args through to us).
    clip_path: str | None = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        path = self.clip_path or (self.argv.filename if hasattr(self, "argv") else None)
        if path is None:
            # moderngl-window stores leftover args in self.argv
            extra = getattr(self, "argv", None)
            path = getattr(extra, "dnrec", None)
        assert path, "no .dnrec path (set Player.clip_path before run)"
        self.clip = DnRec(path)
        print(f"loaded {path}: scene={self.clip.header['scene']} "
              f"frames={self.clip.n_frames} channels={list(self.clip.channels)}")
        self._print_help()

        # ONE renderer: identical Scene defaults + camera policy as to_mp4/snapshot (renderer.py),
        # so the interactive view matches the offscreen output. G/0-9 still cycle modes/groups live.
        self._opt = renderer.RenderOptions()
        self.scene = renderer.make_scene(self.ctx, self.clip, self._opt)
        self.cam = renderer.resolve_camera(self.clip, self._opt)
        self._home = (self.cam.target.copy(), self.cam.distance,
                      self.cam.yaw, self.cam.pitch)

        # playback state
        self.frame = 0.0
        self.playing = True
        self.speed = 1.0            # 1.0 = realtime per the clip dt
        self.fps_clip = 1.0 / self.clip.dt if self.clip.dt > 0 else 60.0

        # input state
        self._drag = None           # 'orbit' | 'pan' | 'scrub'
        self._last = (0, 0)
        self._shift = False

        # scrub-bar geometry (overlay, NDC-ish via flat shader)
        self._bar_prog = self.ctx.program(
            vertex_shader="""
                #version 330
                in vec2 in_pos; uniform vec4 u_rect;  // x,y,w,h in [0,1]
                void main(){
                    vec2 p = u_rect.xy + in_pos * u_rect.zw;
                    gl_Position = vec4(p*2.0-1.0, 0.0, 1.0);
                }""",
            fragment_shader="""
                #version 330
                uniform vec4 u_color; out vec4 f; void main(){ f = u_color; }""")
        quad = np.array([0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1], dtype="f4")
        self._bar_vbo = self.ctx.buffer(quad.tobytes())
        self._bar_vao = self.ctx.vertex_array(
            self._bar_prog, [(self._bar_vbo, "2f", "in_pos")])

    def _print_help(self):
        print(__doc__.split("Controls")[1] if "Controls" in __doc__ else "")

    # --- per-frame --------------------------------------------------------
    def on_render(self, t: float, dt: float):
        if self.playing:
            self.frame += dt * self.fps_clip * self.speed
            if self.frame >= self.clip.n_frames:
                self.frame = 0.0  # loop
        fi = int(self.frame) % self.clip.n_frames

        self.ctx.clear(0.10, 0.11, 0.13, 1.0)
        w, h = self.wnd.buffer_size
        proj = self.cam.proj(w / h)
        view = self.cam.view()
        self.scene.render(fi, view, proj, self.cam.eye())
        self.scene.draw_hud(w, h, fi, view, proj)
        self._draw_scrub(fi)

    def _draw_scrub(self, fi):
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        # track
        self._bar_prog["u_rect"].value = (0.04, 0.03, 0.92, 0.018)
        self._bar_prog["u_color"].value = (0.25, 0.25, 0.30, 0.8)
        self._bar_vao.render(moderngl.TRIANGLES)
        # progress
        frac = fi / max(1, self.clip.n_frames - 1)
        self._bar_prog["u_rect"].value = (0.04, 0.03, 0.92 * frac, 0.018)
        col = (1.0, 0.7, 0.1, 0.95) if self.playing else (0.6, 0.6, 0.65, 0.95)
        self._bar_prog["u_color"].value = col
        self._bar_vao.render(moderngl.TRIANGLES)
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.DEPTH_TEST)

    # --- input ------------------------------------------------------------
    def on_key_event(self, key, action, modifiers):
        keys = self.wnd.keys
        self._shift = modifiers.shift
        if action != keys.ACTION_PRESS:
            return
        digit = self._digit_key(key, keys)
        if digit is not None:
            groups = set(self.scene.enabled_geom_groups)
            if digit in groups:
                if len(groups) == 1:
                    print(f"geom groups: {sorted(groups)} (refusing to hide the last group)")
                    return
                groups.remove(digit)
            else:
                groups.add(digit)
            self.scene.set_enabled_geom_groups(groups)
            print(f"geom groups: {sorted(groups)}")
            return
        if key in (keys.ESCAPE, keys.Q):
            self.wnd.close()
        elif key == keys.SPACE:
            self.playing = not self.playing
        elif key == keys.RIGHT:
            self.playing = False; self.frame = min(self.clip.n_frames - 1, int(self.frame) + 1)
        elif key == keys.LEFT:
            self.playing = False; self.frame = max(0, int(self.frame) - 1)
        elif key == keys.HOME:
            self.frame = 0
        elif key == keys.END:
            self.frame = self.clip.n_frames - 1
        elif key == keys.RIGHT_BRACKET:
            self.speed = min(8.0, self.speed * 1.5); print(f"speed {self.speed:.2f}x")
        elif key == keys.LEFT_BRACKET:
            self.speed = max(0.05, self.speed / 1.5); print(f"speed {self.speed:.2f}x")
        elif key == keys.F:
            self.scene.show_contact = not self.scene.show_contact
            print(f"contact arrow: {self.scene.show_contact}")
        elif key == keys.G:
            mode = self.scene.cycle_muscle_mode()
            print(f"muscle render: {mode}")
        elif key == keys.T:
            self.scene.show_trail = not self.scene.show_trail
            print(f"COM trail: {self.scene.show_trail}")
        elif key == keys.H:
            self.scene.show_shadow = not self.scene.show_shadow
            print(f"shadow: {self.scene.show_shadow}")
        elif key == keys.C:
            self.scene.show_hud = not self.scene.show_hud
            print(f"caption HUD: {self.scene.show_hud}")
        elif key == keys.R:
            c, d, yaw, pitch = self._home
            self.cam = OrbitCamera(c.copy(), distance=d, yaw=yaw, pitch=pitch)

    def on_mouse_press_event(self, x, y, button):
        self._last = (x, y)
        # bottom 8% of the window is the scrub bar
        if y > self.wnd.size[1] * 0.92:
            self._drag = "scrub"
            self._scrub_to(x)
        elif button == self.wnd.mouse.left and not self._shift:
            self._drag = "orbit"
        else:
            self._drag = "pan"

    def on_mouse_release_event(self, x, y, button):
        self._drag = None

    def on_mouse_drag_event(self, x, y, dx, dy):
        if self._drag == "orbit":
            self.cam.orbit(-dx * 0.01, dy * 0.01)
        elif self._drag == "pan":
            self.cam.pan(dx, dy)
        elif self._drag == "scrub":
            self._scrub_to(x)

    def on_mouse_scroll_event(self, x_offset, y_offset):
        self.cam.zoom(0.9 ** y_offset)

    @staticmethod
    def _digit_key(key, keys):
        for n in range(10):
            for name in (f"NUMBER_{n}", f"KEY_{n}", f"NUM_{n}", f"DIGIT_{n}"):
                if getattr(keys, name, None) == key:
                    return n
            if key == ord(str(n)):
                return n
        return None

    def _scrub_to(self, x):
        w = self.wnd.size[0]
        frac = np.clip((x / w - 0.04) / 0.92, 0.0, 1.0)
        self.frame = frac * (self.clip.n_frames - 1)
        self.playing = False


def main():
    if len(sys.argv) < 2:
        print("usage: python tools/viz/play.py <in.dnrec>")
        sys.exit(1)
    Player.clip_path = sys.argv[1]
    # hand the rest to moderngl-window (strip our positional arg)
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    mglw.run_window_config(Player)


if __name__ == "__main__":
    main()
