"""The viewer's controls, with Dear ImGui and ImPlot (imgui-bundle, the `gui` extra): a bar along the bottom, and what opens from it on demand: the plot,
the view options and the inspector. They read and change the viewer they belong to (viewer.py) and are drawn over its finished picture; sizes are in
points, times the screen's scale."""
import pathlib

import imgui_bundle
import numpy as np
from imgui_bundle import imgui, implot

from diffneusim.viz import looks, places, signals
from diffneusim.viz.dnrec_io import SELFCOL_RENDER_GROUP
from diffneusim.viz.imgui_gl import ImguiDraw

BAR, DRAWER, INSPECT, TAB, LINE = 44, 176, 270, (18, 56), 28            # heights of the bar and the plot, width of the inspector, its tab, one control
AGAIN = 4                                                               # frames a field needs at most to get the keyboard back
SURFACE, INK, DIM, RAISED, EDGE = (0x19,) * 3, (0xef,) * 3, (0x9c,) * 3, (0x2a,) * 3, (0x47,) * 3
SERIES = [(0x33, 0x8c, 0xed), (0xe7, 0x66, 0x24), (0x00, 0xa8, 0x88), (0xd2, 0x8e, 0x05), (0xe2, 0x4d, 0x8b), (0x0a, 0xac, 0x23), (0x98, 0x87, 0xef), (0xeb, 0x62, 0x63)]
ON, MARK = SERIES[0], SERIES[1]
AXES = (((222, 62, 68), "X"), ((74, 194, 94), "Y"), ((60, 126, 232), "Z"))
FONT = pathlib.Path(imgui_bundle.__file__).parent / "assets/fonts/Roboto/Roboto-Regular.ttf"
WF, PF, AF, CF = imgui.WindowFlags_, implot.Flags_, implot.AxisFlags_, imgui.Col_
# no_focus_on_appearing: a list or a line of text that comes up must not take the keyboard from the field one types in
PLAIN = WF.no_title_bar | WF.no_resize | WF.no_move | WF.no_saved_settings | WF.no_scrollbar | WF.no_scroll_with_mouse | WF.no_focus_on_appearing
CLICK = 4                                                               # points: a press that moves less is a click


def _rgba(c, a=1.0):
    return imgui.ImVec4(c[0] / 255, c[1] / 255, c[2] / 255, a)


def _ink(c, a=1.0):
    return imgui.color_convert_float4_to_u32(_rgba(c, a))


def short(x):
    """A number in three figures, and a large one whole."""
    return f"{x:.0f}" if abs(x) >= 1000.0 else f"{x:.3g}"


class Gui:
    def __init__(self, viewer, scale: float = 1.0):
        self.v = viewer
        self.contexts = imgui.create_context(), implot.create_context()
        self._use()
        io, style = imgui.get_io(), imgui.get_style()
        self.rescale(scale)
        io.set_ini_filename(None)
        io.fonts.add_font_from_file_ttf(str(FONT), 16.0)
        imgui.style_colors_dark()
        for col, c, a in ((CF.window_bg, SURFACE, 0.95), (CF.popup_bg, SURFACE, 0.98), (CF.text, INK, 1), (CF.text_disabled, DIM, 1), (CF.button, RAISED, 1),
                          (CF.button_hovered, (0x3a,) * 3, 1), (CF.button_active, EDGE, 1), (CF.frame_bg, RAISED, 1), (CF.frame_bg_hovered, (0x3a,) * 3, 1),
                          (CF.frame_bg_active, (0x3a,) * 3, 1), (CF.border, EDGE, 1), (CF.slider_grab, ON, 1), (CF.slider_grab_active, ON, 1), (CF.check_mark, ON, 1),
                          (CF.header, RAISED, 1), (CF.header_hovered, (0x3a,) * 3, 1), (CF.header_active, EDGE, 1), (CF.scrollbar_bg, SURFACE, 0)):
            style.set_color_(col, _rgba(c, a))
        plot = implot.get_style()
        plot.set_color_(implot.Col_.frame_bg, _rgba(SURFACE, 0))
        plot.set_color_(implot.Col_.plot_bg, _rgba(SURFACE, 0))
        implot.get_input_map().pan = imgui.MouseButton_.right           # the left button moves the playhead
        self.gl = ImguiDraw(viewer.ctx)
        self.plot = self.view = self.inspect = False                    # what is open
        self.shown = {}                                                 # the curves in the plot: name -> its colour's number
        self.picked = None                                              # ("muscle" | "joint", number)
        self.text = {"add": "", "find": ""}
        self._again = 0                                             # frames until the plot's field has the keyboard back
        self.span, self._jump = (0.0, 1.0), True                        # the plot's time window, and whether it is set anew
        self._rects, self._held, self._lane, self._listed, self._sight = [], None, None, False, None
        keys = viewer.wnd.keys
        self._keys = {getattr(keys, a): getattr(imgui.Key, b) for a, b in (("BACKSPACE", "backspace"), ("DELETE", "delete"), ("ENTER", "enter"), ("ESCAPE", "escape"),
                      ("LEFT", "left_arrow"), ("RIGHT", "right_arrow"), ("HOME", "home"), ("END", "end"), ("TAB", "tab"))}

    def rescale(self, scale):
        """All sizes for a screen that draws things `scale` times as large; a window can be moved to another one."""
        self.s, style, plain, plot = scale, imgui.get_style(), imgui.Style(), implot.get_style()
        for k in dir(plain):                                            # back to the plain sizes, since scaling adds up
            if not k.startswith("_") and k != "font_size_base" and not callable(getattr(plain, k)):
                setattr(style, k, getattr(plain, k))
        style.window_rounding, style.frame_rounding, style.window_border_size, style.frame_border_size = 0, 4, 0, 1
        style.window_padding, style.item_spacing, style.frame_padding, style.scrollbar_size = (10, 8), (6, 6), (8, 6), 10
        style.scale_all_sizes(scale)
        style.font_scale_dpi = scale
        plot.plot_padding, plot.label_padding, plot.plot_border_size = (6 * scale, 4 * scale), (4 * scale, 3 * scale), 0

    def _use(self):
        imgui.set_current_context(self.contexts[0])
        implot.set_current_context(self.contexts[1])

    def close(self):
        self._use()
        self.gl.release()
        implot.destroy_context(self.contexts[1])
        imgui.destroy_context(self.contexts[0])

    # --- what the window hands on ---------------------------------------------
    def over(self, x, y) -> bool:
        """Is this point of the window on a panel?"""
        self._use()
        return any(a <= x < a + w and b <= y < b + h for a, b, w, h in self._rects) or imgui.is_popup_open("", imgui.PopupFlags_.any_popup)

    @property
    def typing(self) -> bool:
        self._use()
        return imgui.get_io().want_text_input or (self._again > 0 and self.plotting)

    @property
    def dragging(self) -> bool:
        self._use()
        return imgui.is_any_item_active()

    def on_mouse(self, x, y):
        self._use()
        imgui.get_io().add_mouse_pos_event(x, y)

    def on_button(self, button, down):
        self._use()
        imgui.get_io().add_mouse_button_event(button - 1, down)         # left, right, middle: 1, 2, 3 there and 0, 1, 2 here

    def on_wheel(self, dx, dy):
        self._use()
        imgui.get_io().add_mouse_wheel_event(dx, dy)

    def on_key(self, key, down, modifiers):
        self._use()
        io = imgui.get_io()
        io.add_key_event(imgui.Key.mod_ctrl, bool(modifiers.ctrl))      # with it a click on a slider lets a number be typed
        io.add_key_event(imgui.Key.mod_shift, bool(modifiers.shift))
        if key in self._keys:
            io.add_key_event(self._keys[key], down)

    def on_text(self, text):
        self._use()
        imgui.get_io().add_input_characters_utf8(text)

    # --- one frame ------------------------------------------------------------
    @property
    def free(self) -> tuple:
        """Width and height of the part of the window, from its upper left corner, that no open panel covers."""
        w, h = self.v.wnd.size
        return w - (INSPECT * self.s if self.inspect else 0), h - BAR * self.s - (self._deep if self.plotting else 0)

    @property
    def plotting(self) -> bool:
        """Is the plot open? A body that stands still has no curves."""
        return self.plot and self.v.moving

    @property
    def _deep(self):
        return min(DRAWER * self.s, 0.4 * self.v.wnd.size[1])

    def lens(self, proj):
        """The camera's projection, moved and scaled so that the middle of its picture is the middle of the free part of the window."""
        (w, h), (fw, fh) = self.v.wnd.size, self.free
        m = np.eye(4)
        m[0, 0] = m[1, 1] = fh / h
        m[0, 3], m[1, 3] = fw / w - 1, 1 - fh / h
        return (m @ proj).astype(np.float32)

    def build(self, dt):
        """This frame's panels, and what they change in the viewer; `draw` puts them on the picture."""
        self._use()
        if self.v.screen_scale != self.s:
            self.rescale(self.v.screen_scale)
        io, wnd = imgui.get_io(), self.v.wnd
        io.display_size, io.delta_time = wnd.size, max(float(dt), 1e-4)
        io.display_framebuffer_scale = tuple(b / a for a, b in zip(wnd.size, wnd.buffer_size))
        imgui.new_frame()
        self._rects = []
        self._bar()
        if self.plotting:
            self._drawer()
        self._inspector()
        if self.view:
            self._popover()
        if self.v.dropped is not None:
            self._ask()
        if self.v.message:
            self._panel("message", 10 * self.s, 10 * self.s)
            imgui.text(self.v.message)
            self._end()

    def draw(self, view, proj):
        """The panels and the marks on the body, on the finished picture."""
        self._use()
        self._sight = proj @ view
        self._marks(view)
        imgui.render()
        self.gl.draw(imgui.get_draw_data(), self.v.wnd.fbo, self.v.wnd.buffer_size)

    def _panel(self, name, x, y, w=0.0, h=0.0, pivot=(0, 0)):
        imgui.set_next_window_pos((x, y), pivot=pivot)
        imgui.set_next_window_size((w, h))
        imgui.begin(name, None, PLAIN | (WF.always_auto_resize if not w and not h else 0))

    def _end(self):
        self._rects.append((*imgui.get_window_pos(), *imgui.get_window_size()))
        imgui.end()

    def _button(self, label, on=False, w=0.0, tip=""):
        if on:
            for col in (CF.button, CF.button_hovered, CF.button_active):
                imgui.push_style_color(col, _rgba(ON, 0.85))
        hit = imgui.button(label, (w * self.s, LINE * self.s))
        if on:
            imgui.pop_style_color(3)
        if tip:
            imgui.set_item_tooltip(tip)
        return hit

    # --- the bar --------------------------------------------------------------
    def _bar(self):
        v, s, (w, h) = self.v, self.s, self.v.wnd.size
        self._panel("bar", 0, h - BAR * s, w, BAR * s)
        views = v.VIEWS if w > 860 * s else ()
        wide = lambda *labels: sum(imgui.calc_text_size(k).x + 2 * imgui.get_style().frame_padding.x for k in labels)  # noqa: E731
        rest = ("Follow", "Plot", "View", "PNG") if v.moving else ("Follow", "View", "PNG")
        right = w - wide(*views, *rest) - (2 * len(views) + 6 + 12 + 2 * (len(rest) - 2) + 10) * s
        if v.moving:
            self._player(right)
        else:
            imgui.align_text_to_frame_padding()
            imgui.text_disabled(v.status)
        imgui.same_line(right)
        for k in views:
            if self._button(k, v.view_name == k):
                v.set_view(k)
            imgui.same_line(0, 2 * s)
        imgui.same_line(0, 6 * s)
        if self._button("Follow", v.follow, tip="Keep the body's centre of mass in the middle (K)"):
            v.follow = not v.follow
        imgui.same_line(0, 12 * s)
        if v.moving:
            if self._button("Plot", self.plot, tip="Curves over time (C)"):
                self.toggle_plot()
            imgui.same_line(0, 2 * s)
        if self._button("View", self.view):
            self.view = not self.view
        imgui.same_line(0, 2 * s)
        if self._button("PNG", tip="Save the picture without the controls (P)"):
            v.capture()
        self._end()

    def _player(self, right):
        """Play, step, speed, and the time line with the two handles of the loop."""
        v, s = self.v, self.s
        if self._button("Pause" if v.playing else "Play", w=54):
            v.playing = not v.playing
        for k, step in (("<", -1), (">", 1)):
            imgui.same_line()
            if self._button(k, w=26):
                v.seek(int(v.frame) + step)
        imgui.same_line()
        imgui.set_next_item_width(72 * s)
        changed, speed = imgui.drag_float("##speed", v.speed, 0.01, *v.SPEEDS, "%.2fx", imgui.SliderFlags_.always_clamp)
        imgui.set_item_tooltip("Speed: drag, or [ and ]")
        if changed:
            v.speed = speed
        imgui.same_line()
        n = v.clip.n_frames - 1
        clock = f"{min(v.frame, n) * v.clip.dt:.2f} / {n * v.clip.dt:.2f} s"
        x, y = imgui.get_cursor_screen_pos()
        room = max(right - x - imgui.calc_text_size(clock).x - 24 * s, 40 * s)
        grip = 8 * s                                                    # a handle's width: they stand outside of what they enclose
        x0, wide, mid = x + grip, room - 2 * grip, y + LINE * s / 2
        at = lambda f: x0 + wide * f / n  # noqa: E731
        imgui.invisible_button("time", (room, LINE * s))
        mouse = imgui.get_io().mouse_pos
        near = next((k for k, a in ((0, at(v.loop[0]) - grip), (1, at(v.loop[1]))) if a <= mouse.x <= a + grip), None)
        if imgui.is_item_activated():
            self._held = near
            if near is not None and imgui.is_mouse_double_clicked(0):
                v.loop[near] = (0, n)[near]
        if imgui.is_item_active():
            f = float(np.clip((mouse.x - x0) / wide, 0.0, 1.0)) * n
            if self._held is None:
                v.seek(f)
            elif not imgui.is_mouse_double_clicked(0) and imgui.is_mouse_dragging(0, 1.0):
                v.set_loop(self._held, f)
        elif imgui.is_item_hovered() and near is not None:
            imgui.set_tooltip(("Loop from here (I)", "Loop to here (O)")[near])
        d = imgui.get_window_draw_list()
        d.add_rect_filled((x0, mid - 3 * s), (x0 + wide, mid + 3 * s), _ink((0x38,) * 3), 3 * s)
        d.add_rect_filled((at(v.loop[0]), mid - 3 * s), (at(v.loop[1]), mid + 3 * s), _ink((0x6a,) * 3), 3 * s)
        for a in (at(v.loop[0]) - 4 * s, at(v.loop[1])):
            d.add_rect_filled((a, mid - 9 * s), (a + 4 * s, mid + 9 * s), _ink((0xc2,) * 3), 1.5 * s)
        now = at(min(v.frame, n))
        d.add_line((now, y + 1), (now, y + LINE * s - 1), _ink(INK), 2.5 * s)
        imgui.same_line(0, 10 * s)
        imgui.align_text_to_frame_padding()
        imgui.text(clock)
        imgui.set_item_tooltip(f"Frame {int(v.frame)} of {n}")

    # --- the plot -------------------------------------------------------------
    def toggle_plot(self):
        self.plot = not self.plot
        if self.plotting and not self.shown:
            for name in self.v.curves.first():
                self.show(name)

    def show(self, name):
        """One more curve; it keeps its colour while others come and go."""
        free = set(range(len(SERIES))) - set(self.shown.values())
        if name in self.v.curves and name not in self.shown and free:
            self.shown[name] = min(free)

    def new_clip(self):
        """Another record: the curves it has stay in the plot, over its whole time."""
        c = self.v.curves
        self.shown = {k: i for k, i in self.shown.items() if k in c}
        if self.plot and not self.shown:
            self.plot = False
            self.toggle_plot()
        self.picked, self.span, self._jump = None, (0.0, max((c.n - 1) * c.dt, c.dt)), True

    def _add(self):
        """The field that finds a curve by name, and what it finds, listed above it."""
        s = self.s
        imgui.set_next_item_width(240 * s)
        if self._again == AGAIN:                                        # Enter took one: the field waits for the next
            imgui.set_keyboard_focus_here()
        entered, self.text["add"] = imgui.input_text_with_hint("##add", "Add: joint, muscle, GRF, COM", self.text["add"], imgui.InputTextFlags_.enter_returns_true)
        x, y = imgui.get_item_rect_min()
        full = len(self.shown) == len(SERIES)
        hits = [] if full else signals.find([k for k in self.v.curves.units if k not in self.shown], self.text["add"])
        self._again = AGAIN if entered else max(0, self._again - 1)
        chosen = hits[0] if entered and hits and self.text["add"].strip() else None
        if imgui.is_item_active() or self._listed or self.text["add"]:
            self._panel("found", x, y - 4 * s, 240 * s, 0.0, pivot=(0, 1))
            for k in hits:
                imgui.selectable(k, False)
                if imgui.is_item_hovered() and imgui.is_mouse_clicked(0):
                    chosen = k
            if not hits:
                imgui.text_disabled("Eight curves at most" if full else "No such curve")
            self._listed = imgui.is_window_hovered()
            self._end()
        if chosen:
            self.show(chosen)
            self.text["add"], self._listed = "", False

    def _drawer(self):
        v, s, c, h = self.v, self.s, self.v.curves, self.v.wnd.size[1]
        fw, fi = self.free[0], v.now
        self._panel("plot", 0, h - BAR * s - self._deep, fw, self._deep)
        self._add()
        for name, slot in list(self.shown.items()):                     # the legend: colour, name, the value now, and a cross
            label, value = name, short(c[name][fi])
            size = imgui.calc_text_size(label + value).x + 62 * s
            imgui.same_line(0, 14 * s)
            if imgui.get_cursor_screen_pos().x + size > fw:
                imgui.new_line()
            x, y = imgui.get_cursor_screen_pos()
            imgui.get_window_draw_list().add_line((x, y + LINE * s / 2), (x + 14 * s, y + LINE * s / 2), _ink(SERIES[slot]), 2.5 * s)
            imgui.dummy((14 * s, 1))
            imgui.same_line(0, 6 * s)
            imgui.align_text_to_frame_padding()
            imgui.text(label)
            imgui.same_line(0, 6 * s)
            imgui.text_disabled(value)
            imgui.same_line(0, 4 * s)
            if imgui.small_button(f"x##{name}"):
                del self.shown[name]
        lanes = {}
        for name in self.shown:
            lanes.setdefault(c.units[name], []).append(name)
        flags = implot.SubplotFlags_
        now, (x0, x1) = v.frame * c.dt, self.span
        if v.playing and not x0 <= now <= x1:                           # zoomed in: the window goes along
            self.span, self._jump = (now, now + x1 - x0), True
        if lanes and implot.begin_subplots(f"##lanes{len(lanes)}", 1, len(lanes), (-1, -1), flags.no_title | flags.no_resize | flags.link_all_x | flags.no_legend):
            for i, (unit, names) in enumerate(lanes.items()):
                self._plot_lane(i, unit, names, now)
            implot.end_subplots()
            self._jump = False
        if not imgui.is_mouse_down(0):
            self._lane = None
        self._end()

    def _plot_lane(self, i, unit, names, now):
        v, c, other = self.v, self.v.curves, self.v.ghost
        if not implot.begin_plot(unit, (-1, -1), PF.no_legend | PF.no_menus | PF.no_mouse_text | PF.no_box_select):
            return
        own = [(np.arange(c.n) * c.dt, c[k], _rgba(SERIES[self.shown[k]]), 2.0) for k in names]
        if other is not None and other.shown:                           # the ghost's in the same colours, fainter
            g = other.curves
            own = [(np.arange(g.n) * g.dt, g[k], _rgba(SERIES[self.shown[k]], 0.5), 1.4) for k in names if k in g] + own
        lo, hi = min(float(y.min()) for _, y, _, _ in own), max(float(y.max()) for _, y, _, _ in own)
        pad = 0.06 * (hi - lo) or 0.5
        X, Y = implot.ImAxis_.x1, implot.ImAxis_.y1
        implot.setup_axes("", "", AF.no_label, AF.no_label)
        implot.setup_axis_format(X, "%g s")
        implot.setup_axis_limits(Y, lo - pad, hi + pad, implot.Cond_.always)
        implot.setup_axis_limits(X, *self.span, implot.Cond_.always if self._jump else implot.Cond_.once)
        implot.setup_axis_limits_constraints(X, 0.0, max((c.n - 1) * c.dt, c.dt))
        implot.setup_finish()
        spec = implot.Spec()
        for k, (t, y, spec.line_color, width) in enumerate(own):
            spec.line_weight = width * self.s
            implot.plot_line(f"##{k}", t, y, spec)
        spec.line_color, spec.line_weight = _rgba(INK), 1.5 * self.s
        implot.plot_inf_lines("##now", np.array([now]), spec)
        if implot.is_plot_hovered() and imgui.is_mouse_clicked(0):
            self._lane = i
        if self._lane == i and imgui.is_mouse_down(0):
            v.seek(implot.get_plot_mouse_pos().x / c.dt)
        lim = implot.get_plot_limits().x
        self.span = lim.min, lim.max
        implot.end_plot()

    # --- the inspector --------------------------------------------------------
    def _inspector(self):
        v, s, (w, h) = self.v, self.s, self.v.wnd.size
        if not self.inspect:
            tw, th = TAB[0] * s, TAB[1] * s
            imgui.push_style_var(imgui.StyleVar_.window_padding, (0, 0))
            self._panel("tab", w - tw, (h - BAR * s - th) / 2, tw, th)
            if imgui.button("<##tab", (tw, th)):
                self.inspect = True
            imgui.set_item_tooltip("Muscles and joints (U)")
            self._end()
            imgui.pop_style_var()
            return
        self._panel("inspector", w - INSPECT * s, 0, INSPECT * s, h - BAR * s)
        imgui.set_next_item_width(-36 * s)
        entered, self.text["find"] = imgui.input_text_with_hint("##find", "Find a muscle or joint", self.text["find"], imgui.InputTextFlags_.enter_returns_true)
        imgui.same_line()
        if self._button(">##tab", w=26):
            self.inspect = False
        text = self.text["find"]
        found = {kind: [i for i, k in enumerate(names) if all(p in k.lower() for p in text.lower().split())]
                 for kind, names in (("joint", v.joint_names), ("muscle", v.muscle_names))}
        if entered and text:
            self.picked = next(((kind, i[0]) for kind, i in found.items() if i), self.picked)
        if self.picked is not None:
            self._facts(*self.picked)
        if v.meta["jm"] is not None and v.sim is None and v.clip.n_frames == 1:
            if self._button("Reset pose"):
                v.reset_pose()
            if not v._hang_why_not():
                imgui.same_line(0, 12 * s)
                if imgui.checkbox("Hang", v._hang)[0]:
                    v.toggle_hang()
                imgui.set_item_tooltip("Hold the body in the air (Y)")
        imgui.begin_child("list")
        for kind, title in (("joint", "Joints"), ("muscle", "Muscles")):
            if found[kind]:
                if text:
                    imgui.set_next_item_open(True)
                if imgui.collapsing_header(f"{title} ({len(found[kind])})", imgui.TreeNodeFlags_.default_open if kind == "joint" else 0):
                    self._rows(kind, found[kind])
        imgui.end_child()
        self._end()

    def _rows(self, kind, which):
        """Names and their values now; sliders where the body can be posed."""
        v, s = self.v, self.s
        if not imgui.begin_table(kind, 2):
            return
        imgui.table_setup_column("name", imgui.TableColumnFlags_.width_stretch)
        imgui.table_setup_column("value", imgui.TableColumnFlags_.width_fixed, 112 * s)
        clipper = imgui.ListClipper()
        clipper.begin(len(which))
        while clipper.step():
            for i in which[clipper.display_start:clipper.display_end]:
                imgui.table_next_row()
                imgui.table_next_column()
                imgui.push_id(i)
                imgui.align_text_to_frame_padding()
                name = (v.joint_names if kind == "joint" else v.muscle_names)[i]
                if imgui.selectable(name, self.picked == (kind, i))[0]:
                    self.picked = (kind, i)
                imgui.set_item_tooltip(name)
                imgui.table_next_column()
                value, lo, hi, form, change = v.coordinate(kind, i)
                if change is None:
                    imgui.align_text_to_frame_padding()
                    imgui.text_disabled(form % value)
                else:
                    imgui.set_next_item_width(-1)
                    moved, value = imgui.slider_float("##value", value, lo, hi, form)
                    if moved:
                        change(value)
                imgui.pop_id()
        imgui.end_table()

    def _facts(self, kind, i):
        """What is known about the picked muscle or joint at this moment."""
        v, s, fi = self.v, self.s, self.v.now
        name = (v.joint_names if kind == "joint" else v.muscle_names)[i]
        imgui.dummy((1, 2 * s))
        imgui.text_colored(_rgba(MARK), name)
        value, _, _, form, _ = v.coordinate(kind, i)
        if kind == "joint":
            rows, curve = [("Now", form % value)], name
            if f"{name} speed" in v.curves and v.moving:
                rows.append(("Speed", short(v.curves[f"{name} speed"][fi]) + (" m/s" if form.endswith("m") else " deg/s")))
        else:
            force, curve = f"{name} force", f"{name} activation"
            rows = [("Activation", form % value), ("Force", f"{v.curves[force][fi]:.0f} N" if force in v.curves else "not in this record" if v.moving else "needs a record"),
                    ("Fibre length", f"{100 * v.scene.activation[fi, i, 3]:.1f} cm")]
        for a, b in rows:
            imgui.text_disabled(a)
            imgui.same_line(112 * s)
            imgui.text(b)
        if v.moving and curve not in self.shown and self._button("Plot it", w=(INSPECT - 20)):
            self.show(curve)
            self.plot = True
        imgui.dummy((1, 2 * s))
        imgui.separator()

    # --- the view options -----------------------------------------------------
    def _popover(self):
        v, s, scene, (fw, fh) = self.v, self.s, self.v.scene, self.free
        self._panel("view", fw - (10 if self.inspect else 10 + TAB[0]) * s, fh - 8 * s, pivot=(1, 1))      # clear of the inspector's tab
        if scene.contact is not None and scene.contact.shape[1] > 0:
            scene.show_contact = imgui.checkbox("Ground reaction", scene.show_contact)[1]
        if scene._has_muscle_data():
            if imgui.checkbox("Muscles", scene.muscle_mode != "off")[0]:
                scene.set_muscle_mode("off" if scene.muscle_mode != "off" else "mtu")
            if scene.muscle_mode != "off":
                imgui.same_line(0, 14 * s)
                if imgui.checkbox("Activation colour", v.coloured)[0]:
                    v.coloured = not v.coloured
                    scene.mark_muscle_dirty()
        groups = {int(g["group"]) for g in scene.geoms if g["collider"]}
        switches = ("Contact shapes", groups - {SELFCOL_RENDER_GROUP}), ("Self colliders", groups & {SELFCOL_RENDER_GROUP})
        for label, some in (k for k in switches if k[1]):
            if label != switches[0][0] and switches[0][1]:
                imgui.same_line(0, 14 * s)
            on = some <= scene.enabled_geom_groups
            if imgui.checkbox(label, on)[0]:
                scene.set_enabled_geom_groups(scene.enabled_geom_groups - some or {0} if on else scene.enabled_geom_groups | some)
        opt = v._next or v._opt
        for i, look in enumerate(looks.LOOKS):
            if i:
                imgui.same_line(0, 2 * s)
            if self._button(look.capitalize(), opt.look == look):
                v._set_look(look=look)
        if v._opt.look == "realistic":
            imgui.set_next_item_width(150 * s)
            if imgui.begin_combo("Place", places.get(opt.place).label):
                for k in places.PLACES:
                    if imgui.selectable(places.get(k).label, k == opt.place)[0]:
                        v._set_look(place=k)
                imgui.end_combo()
            if v._can_dress():
                imgui.set_next_item_width(150 * s)
                moved, share = imgui.slider_float("Open (skin)", v.open_share, 0.0, 1.0, "%.2f")
                if moved:
                    v.open_share = share
        imgui.separator()
        if v.ghost is None:
            imgui.text_disabled("Ghost: drop a second .dnrec")
        else:
            if imgui.checkbox("Ghost", v.ghost.shown)[0]:
                v.show_ghost(not v.ghost.shown)
            imgui.same_line()
            imgui.text_disabled(v.ghost.name)
            imgui.same_line()
            if imgui.small_button("x##ghost"):
                v.set_ghost(None)
        self._end()

    def _ask(self):
        """A second record has been dropped: in place of the first one, or over it?"""
        v, (fw, fh) = self.v, self.free
        self._panel("dropped", fw / 2, fh / 2, pivot=(0.5, 0.5))
        imgui.text(v.dropped.name)
        for label, act in (("Open", v.load), ("Compare as ghost", v.set_ghost), ("Cancel", None)):
            if self._button(label):
                path, v.dropped = v.dropped, None
                if act:
                    act(path)
            imgui.same_line()
        self._end()

    # --- on the body ----------------------------------------------------------
    def _project(self, points):
        """(N, 3) points of the world -> x, y in the window and the distance."""
        w, h = self.v.wnd.size
        c = np.c_[points, np.ones(len(points))] @ self._sight.T
        return np.c_[(c[:, 0] / c[:, 3] + 1) / 2 * w, (1 - c[:, 1] / c[:, 3]) / 2 * h, c[:, 3]]

    def pick(self, x, y, reach=7.0):
        """The muscle at this point of the window: of those whose path passes near it, the one nearest to the eye."""
        v = self.v
        poly = v.scene.mtu_poly
        if self._sight is None or poly is None or poly.shape[1] == 0 or v.scene.muscle_mode == "off" or (v.scene.skin == "human" and x > v.open_share * self.free[0]):
            return None
        rows = poly[v.now]
        n, pts = np.rint(rows[:, 0]).astype(int), rows[:, 1:].reshape(len(rows), -1, 3)
        p = self._project(pts.reshape(-1, 3)).reshape(pts.shape)
        a, b = p[:, :-1], p[:, 1:]
        d, off = (b - a)[..., :2], np.array([x, y]) - a[..., :2]
        u = np.clip((off * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-9), 0, 1)
        near, depth = np.linalg.norm(off - u[..., None] * d, axis=-1), a[..., 2] + u * (b - a)[..., 2]
        ok = (near < reach * self.s) & (np.arange(a.shape[1]) < n[:, None] - 1) & (depth > 0)
        return int(np.unravel_index(np.where(ok, depth, np.inf).argmin(), ok.shape)[0]) if ok.any() else None

    def click(self, x, y):
        """A click in the picture picks the muscle there, or nothing."""
        i = self.pick(x, y)
        self.picked = None if i is None else ("muscle", i)

    def _marks(self, view):
        """The axes in the corner, and the picked muscle or joint with its name."""
        v, s, d = self.v, self.s, imgui.get_background_draw_list()
        o = np.array([self.free[0] - 34 * s, 34 * s])
        for k in np.argsort(view[2, :3]):                               # the farthest first
            tip = o + 20 * s * np.array([view[0, k], -view[1, k]])
            rgb, name = AXES[k]
            d.add_line(tuple(o), tuple(tip), _ink(rgb), 2 * s)
            size = imgui.calc_text_size(name)
            d.add_text((*(tip + 8 * s * np.array([view[0, k], -view[1, k]]) - 0.5 * np.array([size.x, size.y])),), _ink(rgb), name)
        if self.picked is None:
            return
        kind, i = self.picked
        value, _, _, form, _ = v.coordinate(kind, i)
        if kind == "muscle":
            row = v.scene.mtu_poly[v.now, i]
            p = self._project(row[1:1 + 3 * int(row[0])].reshape(-1, 3))
            if (p[:, 2] <= 0).any():
                return
            path = [imgui.ImVec2(float(a), float(b)) for a, b, _ in p]
            d.add_polyline(path, _ink((255, 255, 255), 0.9), 7 * s, 0)
            d.add_polyline(path, _ink(MARK), 3.5 * s, 0)
            at = p[len(p) // 2]
        else:
            at = self._project(v.scene.poses[v.now, v._joint_ctl[i]["body"], :3][None])[0]
            if at[2] <= 0:
                return
            d.add_circle((at[0], at[1]), 9 * s, _ink((255, 255, 255), 0.9), 0, 5 * s)
            d.add_circle((at[0], at[1]), 9 * s, _ink(MARK), 0, 2.5 * s)
        label = f"{(v.joint_names if kind == 'joint' else v.muscle_names)[i]}  {form % value}"
        size, x, y = imgui.calc_text_size(label), at[0] + 18 * s, at[1] - 9 * s
        d.add_rect_filled((x - 6 * s, y - 3 * s), (x + size.x + 6 * s, y + size.y + 3 * s), _ink(SURFACE, 0.8), 4 * s)
        d.add_text((x, y), _ink(INK), label)
