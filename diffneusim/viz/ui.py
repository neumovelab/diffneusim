"""Modern on-screen control panel for the interactive viewer (`tools/view.py`).

Blender/MuJoCo-style: instead of hiding every action behind a memorized keystroke, this draws a
docked panel that shows EVERY control with its current state, and each row is clickable (the keyboard
shortcut still works as an accelerator, shown as a chip on the right). It is overlay chrome only --
rasterized with Pillow into one RGBA texture (re-rendered only when the rows or hover change) and
blitted through the same screen-fraction quad shader the text HUD uses, so it needs no extra GL
pipeline and stays crisp on retina when the caller lays it out in framebuffer pixels.

A panel can be given a `viewport_h` (a maximum on-screen height): when its content is taller it becomes
SCROLLABLE -- only a window of rows is rasterized (so the GL texture never exceeds the viewport, no
matter how many rows), a slim scrollbar is drawn, and `scroll` (in content px) offsets the window. The
left control panel leaves `viewport_h=None` (unbounded, unchanged); the right joint/muscle panel sets it
so its hundreds of DOF/muscle sliders scroll. Hit-testing accounts for the scroll offset.

Layout + hit-testing live here; the viewer supplies a flat list of `Row`s each frame (built from its
live state) and maps a clicked row's `action` id back to a handler. Nothing here touches physics.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from diffneusim.viz.hud import HUD_VS, HUD_FS, _load_font


@dataclass
class Row:
    """One line in the panel. `action` (non-empty) makes the row clickable; `key` is the shortcut chip.

    A `value` row is directly EDITABLE: it draws a `[-] value [+]` stepper (click -/+ to nudge) and
    clicking the value box opens an inline numeric editor (the viewer types into it and commits on Enter).
    A `slider` row draws a horizontal track (`frac` in [0,1]) with a draggable handle + the numeric
    `value`; click/drag the track to set it, or click the value box to type an exact number (inline
    editor, same as a `value` row). A `progress` row draws a filled bar (`frac`) with `label`/`value`
    centred (bake progress)."""
    kind: str = "text"          # 'header'|'toggle'|'button'|'value'|'slider'|'text'|'gap'|'segmented'|'progress'
    label: str = ""
    key: str = ""
    value: str = ""
    checked: bool = False
    enabled: bool = True
    action: str = ""
    accent: tuple = ()          # optional (r,g,b) swatch drawn before the label (e.g. geom-group color)
    options: tuple = ()         # 'segmented': the horizontal option pills; `value` marks the active one
    frac: float = 0.0           # 'progress'/'slider': fill fraction in [0,1]


# palette (RGBA)
_BG      = (24, 26, 32, 236)
_BORDER  = (66, 70, 82, 255)
_ACCENT  = (255, 181, 46, 255)
_TEXT    = (233, 236, 242, 255)
_MUTED   = (139, 146, 160, 255)
_DISABLED= (92, 97, 110, 255)
_HOVER   = (255, 255, 255, 22)
_CHIPBG  = (44, 48, 58, 255)
_ROWSEP  = (40, 43, 52, 255)
_TRACK   = (52, 56, 68, 255)
_HANDLE  = (210, 214, 222, 255)


class ControlPanel:
    """A clickable, always-visible control panel. Call `layout(rows)` -> on-screen pixel height, then
    `draw(screen_w, screen_h, x_px, y_px)` to blit at a framebuffer-pixel top-left anchor. `hit(mx,my)`
    returns the row index under a framebuffer-pixel mouse position (top-origin), or -1. Set `viewport_h`
    (px) to cap the on-screen height and make it scrollable (`scroll` in content px)."""

    def __init__(self, ctx, width_px: int = 320, font_size: int = 16, viewport_h: int | None = None):
        self.ctx = ctx
        self.W = int(width_px)
        self.font = _load_font(font_size)
        self.hfont = _load_font(max(11, int(font_size * 0.78)))   # small caps for headers
        self.cfont = _load_font(max(10, int(font_size * 0.72)))   # key chips
        self.pad = 14
        self.row_h = int(font_size * 1.85)
        self.head_h = int(font_size * 1.7)
        self.gap_h = int(font_size * 0.6)
        self.viewport_h = viewport_h      # None -> unbounded (no scroll); else max on-screen height (px)
        self.scroll = 0.0                 # scroll offset in CONTENT px (0 = top)
        self.max_scroll = 0.0
        self.prog = ctx.program(vertex_shader=HUD_VS, fragment_shader=HUD_FS)
        quad = np.array([0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0,
                         0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0], dtype="f4")
        self.vbo = ctx.buffer(quad.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "2f 2f", "in_pos", "in_uv")])
        # solid-colour quad: the hover highlight is drawn as a cheap overlay AFTER the panel texture is
        # blitted, so moving the mouse over the panel never invalidates (re-rasterizes) the Pillow texture
        # -- rasterizing ~26 visible rows is ~12 ms, far too slow to run on every hover/mouse-move event.
        self.solid = ctx.program(
            vertex_shader="""#version 330
                in vec2 in_pos; uniform vec4 u_rect;
                void main(){ vec2 p=u_rect.xy+in_pos*u_rect.zw; gl_Position=vec4(p*2.0-1.0,0.0,1.0); }""",
            fragment_shader="""#version 330
                uniform vec4 u_color; out vec4 f; void main(){ f=u_color; }""")
        self.solid_vao = ctx.vertex_array(
            self.solid, [(ctx.buffer(np.array([0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1], "f4").tobytes()),
                          "2f", "in_pos")])
        self._tex = None
        self._tex_wh = (0, 0)
        self._cache_key = None
        # raster throttle: re-rasterize immediately on a STRUCTURAL change (rows added/removed, scroll,
        # inline-editor), but cap value-only changes (slider drag, live tracking) so the 12 ms Pillow pass
        # never runs faster than this -- the cheap cached texture is re-blitted on the skipped frames.
        self._min_raster_dt = 1.0 / 30.0
        self._last_raster_t = 0.0
        self._last_struct = None
        self._rows: list[Row] = []
        self._row_y: list[tuple[int, int]] = []   # (y_top_px, y_bot_px) per row, panel-local CONTENT coords
        self._anchor = (0, 0)                      # last blit top-left in framebuffer px
        self.H = 0                                 # full CONTENT height
        self.vh = 0                                # on-screen (viewport) height actually blitted

    # --- layout ---------------------------------------------------------------
    def _row_height(self, r: Row) -> int:
        return {"header": self.head_h, "gap": self.gap_h}.get(r.kind, self.row_h)

    def layout(self, rows: list[Row]) -> int:
        self._rows = rows
        y = self.pad
        self._row_y = []
        for r in rows:
            h = self._row_height(r)
            self._row_y.append((y, y + h))
            y += h
        self.H = y + self.pad                                   # full content height
        self.vh = min(self.H, self.viewport_h) if self.viewport_h else self.H
        self.max_scroll = max(0.0, self.H - self.vh)
        self.scroll = min(max(0.0, self.scroll), self.max_scroll)
        return self.vh

    # --- raster ---------------------------------------------------------------
    def _key(self, edit_action, edit_buf):
        # what the rasterized texture depends on (hover is NOT here -- it is a separate overlay quad).
        return (tuple((r.kind, r.label, r.key, r.value, r.checked, r.enabled, r.accent, r.options,
                       round(r.frac, 4)) for r in self._rows),
                edit_action, edit_buf, self.W, self.H, self.vh, round(self.scroll, 1))

    def _structural_key(self, edit_action, edit_buf):
        """The part of the panel whose change must re-raster IMMEDIATELY (never throttled): the row
        structure, scroll position, and inline-editor state. Value/frac/label/checked changes are 'minor'
        (throttled) -- so a slider drag or live value-tracking can't spam the 12 ms Pillow pass."""
        return (len(self._rows), tuple((r.kind, r.action) for r in self._rows),
                int(self.scroll), edit_action, edit_buf, self.W, self.vh)

    def _value_layout(self, r: Row, y0: int, y1: int):
        """Panel-local boxes for an editable `value` row: (dec, val, inc), each [x0,y0,x1,y1].
        `dec`/`inc` are the -/+ stepper squares; `val` is the value box (click -> inline editor).
        Right-anchored, leaving room for the key chip. Deterministic from `r` so the raster and the
        hit-test agree (mirrors `_seg_layout`)."""
        cy = (y0 + y1) // 2
        rx = self.W - self.pad
        if r.key:
            kb = self.cfont.getbbox(r.key); rx -= (kb[2] - kb[0] + 14) + 8
        bs = int(self.row_h * 0.56)
        top = cy - bs // 2
        vb = self.font.getbbox(r.value or "0")
        vw = max(74, (vb[2] - vb[0]) + 18)
        inc = [rx - bs, top, rx, top + bs]
        val = [inc[0] - 5 - vw, top, inc[0] - 5, top + bs]
        dec = [val[0] - 5 - bs, top, val[0] - 5, top + bs]
        return dec, val, inc

    def _slider_layout(self, r: Row):
        """Panel-local x-extents of a `slider` row: (label_x0, label_x1, track_x0, track_x1, val_x0,
        val_x1). The value box sits at the right, the track fills the middle-right, the label the left.
        Deterministic from `r` (only x depends on `r`; y comes from the row) so raster + hit-test agree."""
        px = self.pad
        vb = self.cfont.getbbox(r.value or "0.00")
        vw = max(40, (vb[2] - vb[0]) + 10)
        vx1 = self.W - px
        vx0 = vx1 - vw
        tx1 = vx0 - 8
        tx0 = int(self.W * 0.46)
        if tx0 > tx1 - 24:
            tx0 = max(px + 8, tx1 - 24)
        return px, tx0 - 6, tx0, tx1, vx0, vx1

    def _seg_layout(self, r: Row):
        """Panel-local x-extents of a segmented row's option pills: [(option, x0, x1), ...]."""
        ox = self.pad
        out = []
        for opt in r.options:
            bb = self.cfont.getbbox(opt)
            w = (bb[2] - bb[0]) + 14
            out.append((opt, ox, ox + w))
            ox += w + 6
        return out

    @staticmethod
    def _rrect(d, box, radius, **kw):
        # Pillow requires x1>=x0, y1>=y0; a scrolled/degenerate box can invert -> skip it.
        if box[2] < box[0] or box[3] < box[1]:
            return
        d.rounded_rectangle(box, radius=max(0, int(radius)), **kw)

    @staticmethod
    def _fit(text, font, maxw):
        """Truncate `text` with an ellipsis so it fits within `maxw` px (slider/label overflow guard)."""
        if maxw <= 0 or font.getbbox(text)[2] <= maxw:
            return text
        ell = "…"
        while text and font.getbbox(text + ell)[2] > maxw:
            text = text[:-1]
        return (text + ell) if text else ell

    def _raster(self, edit_action: str = "", edit_buf: str = "") -> np.ndarray:
        # The texture is only the VIEWPORT tall (never the full content) so a many-row panel never
        # blows past the GL max texture size; rows are drawn shifted up by `scroll` and clipped. The
        # hover highlight is NOT drawn here -- it is a cheap overlay quad (see `_draw_hover`).
        img = Image.new("RGBA", (self.W, self.vh), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        self._rrect(d, [0, 0, self.W - 1, self.vh - 1], 12, fill=_BG, outline=_BORDER, width=1)
        px = self.pad
        for i, (r, (cy0, cy1)) in enumerate(zip(self._rows, self._row_y)):
            y0 = cy0 - int(self.scroll)
            y1 = cy1 - int(self.scroll)
            if y1 < 0 or y0 > self.vh:                                     # scrolled out of the viewport
                continue
            cy = (y0 + y1) // 2
            fg = _TEXT if r.enabled else _DISABLED
            if r.kind == "gap":
                continue
            if r.kind == "header":
                d.text((px, cy), r.label.upper(), font=self.hfont, fill=_ACCENT, anchor="lm")
                d.line([px, y1 - 2, self.W - px, y1 - 2], fill=_ROWSEP, width=1)
                continue
            if r.kind == "progress":                                       # filled progress bar (bake)
                bar = [px - 4, y0 + 4, self.W - px + 4, y1 - 4]
                self._rrect(d, bar, 6, fill=_CHIPBG)
                frac = min(1.0, max(0.0, float(r.frac)))
                if frac > 0.0:
                    self._rrect(d, [bar[0], bar[1], bar[0] + (bar[2] - bar[0]) * frac, bar[3]], 6, fill=_ACCENT)
                lbl = r.label + (f"   {r.value}" if r.value else "")
                d.text(((bar[0] + bar[2]) / 2, cy), lbl, font=self.cfont, fill=_TEXT, anchor="mm")
                continue
            if r.kind == "slider":                                         # label + track + handle + value
                lx0, lx1, tx0, tx1, vx0, vx1 = self._slider_layout(r)
                d.text((lx0, cy), self._fit(r.label, self.font, lx1 - lx0), font=self.font, fill=fg, anchor="lm")
                if edit_action and r.action == edit_action:                # inline numeric editor (typing)
                    box = [tx0, cy - int(self.row_h * 0.28), vx1, cy + int(self.row_h * 0.28)]
                    self._rrect(d, box, 5, fill=(14, 16, 22, 255), outline=_ACCENT, width=2)
                    d.text((box[2] - 8, cy), (edit_buf + "│") if edit_buf else "│",
                           font=self.cfont, fill=_TEXT, anchor="rm")
                    if not edit_buf:
                        d.text((box[0] + 8, cy), r.value, font=self.cfont, fill=_MUTED, anchor="lm")
                else:
                    th = 3
                    self._rrect(d, [tx0, cy - th, tx1, cy + th], th, fill=_TRACK)
                    frac = min(1.0, max(0.0, float(r.frac)))
                    hx = tx0 + (tx1 - tx0) * frac
                    if hx > tx0:
                        self._rrect(d, [tx0, cy - th, hx, cy + th], th, fill=_ACCENT)
                    hr = max(4, int(self.row_h * 0.22))                    # handle
                    self._rrect(d, [hx - hr, cy - hr, hx + hr, cy + hr], hr, fill=_HANDLE)
                    d.text(((vx0 + vx1) / 2, cy), r.value, font=self.cfont, fill=fg, anchor="mm")
                continue
            if r.kind == "value":                                          # editable [-] value [+] stepper
                d.text((px, cy), r.label, font=self.font, fill=fg, anchor="lm")
                dec, val, inc = self._value_layout(r, y0, y1)
                if edit_action and r.action == edit_action:                # inline numeric editor (typing)
                    box = [dec[0], dec[1], inc[2], inc[3]]
                    self._rrect(d, box, 5, fill=(14, 16, 22, 255), outline=_ACCENT, width=2)
                    if edit_buf:
                        d.text((box[2] - 8, cy), edit_buf + "│", font=self.cfont, fill=_TEXT, anchor="rm")
                    else:                                                  # empty buffer -> dim current value + cursor
                        d.text((box[2] - 8, cy), "│", font=self.cfont, fill=_TEXT, anchor="rm")
                        d.text((box[0] + 8, cy), r.value, font=self.cfont, fill=_MUTED, anchor="lm")
                else:
                    for bx, sym in ((dec, "−"), (inc, "+")):          # -/+ stepper squares
                        self._rrect(d, bx, 5, fill=_CHIPBG)
                        d.text(((bx[0] + bx[2]) / 2, cy - 1), sym, font=self.font,
                               fill=(_TEXT if r.enabled else _DISABLED), anchor="mm")
                    self._rrect(d, val, 5, fill=(18, 20, 26, 255))
                    d.text(((val[0] + val[2]) / 2, cy), r.value, font=self.cfont, fill=fg, anchor="mm")
                if r.key:                                                  # accelerator chip (far right)
                    kb = self.cfont.getbbox(r.key); kw = kb[2] - kb[0] + 14
                    chip = [self.W - px - kw, cy - self.row_h * 0.30, self.W - px, cy + self.row_h * 0.30]
                    self._rrect(d, chip, 5, fill=_CHIPBG)
                    d.text(((chip[0] + chip[2]) / 2, cy), r.key, font=self.cfont, fill=_MUTED, anchor="mm")
                continue
            if r.kind == "segmented":                                      # horizontal option pills
                for opt, x0, x1 in self._seg_layout(r):
                    active = (opt == r.value)
                    self._rrect(d, [x0, y0 + 4, x1, y1 - 4], 5, fill=_ACCENT if active else _CHIPBG)
                    d.text(((x0 + x1) / 2, cy), opt, font=self.cfont,
                           fill=((24, 26, 32, 255) if active else _MUTED), anchor="mm")
                if r.key:                                                  # accelerator chip (far right)
                    kb = self.cfont.getbbox(r.key); kw = kb[2] - kb[0] + 14
                    chip = [self.W - px - kw, cy - self.row_h * 0.30, self.W - px, cy + self.row_h * 0.30]
                    self._rrect(d, chip, 5, fill=_CHIPBG)
                    d.text(((chip[0] + chip[2]) / 2, cy), r.key, font=self.cfont, fill=_MUTED, anchor="mm")
                continue
            tx = px
            if r.kind == "toggle":                                         # checkbox
                bs = int(self.row_h * 0.52); by0 = cy - bs // 2
                box = [px, by0, px + bs, by0 + bs]
                if r.checked:
                    self._rrect(d, box, 4, fill=_ACCENT)
                    d.line([px + bs * 0.24, by0 + bs * 0.52, px + bs * 0.42, by0 + bs * 0.72],
                           fill=(24, 26, 32, 255), width=2)
                    d.line([px + bs * 0.42, by0 + bs * 0.72, px + bs * 0.78, by0 + bs * 0.28],
                           fill=(24, 26, 32, 255), width=2)
                else:
                    self._rrect(d, box, 4, outline=(_MUTED if r.enabled else _DISABLED), width=2)
                tx = px + bs + 10
            elif r.kind == "button":                                       # pill background (full width - chip)
                pill_r = self.W - px - (34 if r.key else 4)
                self._rrect(d, [px - 4, y0 + 3, pill_r, y1 - 3], 6,
                            fill=_CHIPBG if r.enabled else (34, 36, 44, 255))
                tx = px + 6
            if r.accent:                                                   # color swatch (geom group)
                sw = int(self.row_h * 0.34); sy = cy - sw // 2
                self._rrect(d, [tx, sy, tx + sw, sy + sw], 3,
                            fill=tuple(int(255 * c) for c in r.accent[:3]) + (255,))
                tx += sw + 8
            d.text((tx, cy), r.label, font=self.font, fill=fg, anchor="lm")
            rx = self.W - px
            if r.key:                                                      # key chip (right)
                kb = self.cfont.getbbox(r.key); kw = kb[2] - kb[0] + 14
                chip = [rx - kw, cy - self.row_h * 0.30, rx, cy + self.row_h * 0.30]
                self._rrect(d, chip, 5, fill=_CHIPBG)
                d.text(((chip[0] + chip[2]) / 2, cy), r.key, font=self.cfont, fill=_MUTED, anchor="mm")
                rx -= kw + 10
            if r.value and r.kind != "button":                             # value (right, before chip)
                d.text((rx, cy), r.value, font=self.font,                  # (buttons carry their note in the label)
                       fill=(fg if r.enabled else _DISABLED), anchor="rm")
        if self.max_scroll > 0:                                            # scrollbar (content taller than viewport)
            sx = self.W - 6
            self._rrect(d, [sx, 4, sx + 3, self.vh - 4], 2, fill=(60, 64, 76, 170))
            thumb = max(24.0, self.vh * self.vh / max(1.0, self.H))
            ty = 4 + (self.vh - 8 - thumb) * (self.scroll / self.max_scroll)
            self._rrect(d, [sx, ty, sx + 3, ty + thumb], 2, fill=_ACCENT)
        return np.asarray(img, dtype=np.uint8)

    def draw(self, screen_w: int, screen_h: int, x_px: int, y_px: int, hover: int = -1,
             edit_action: str = "", edit_buf: str = ""):
        """Blit at framebuffer-pixel top-left (x_px, y_px). screen_w/h are the framebuffer size.
        `edit_action`/`edit_buf` render the inline numeric editor on the matching value/slider row.
        The (cheap) blit + hover overlay run every call; the (expensive) Pillow raster is cached and, for
        value-only changes, throttled to `_min_raster_dt` so a drag / live tracking can't stall the loop."""
        self._anchor = (int(x_px), int(y_px))
        key = self._key(edit_action, edit_buf)
        if key != self._cache_key:
            struct = self._structural_key(edit_action, edit_buf)
            now = time.perf_counter()
            if (self._tex is None or struct != self._last_struct
                    or (now - self._last_raster_t) >= self._min_raster_dt):
                data = self._raster(edit_action, edit_buf)
                h, w = data.shape[:2]
                if self._tex is None or self._tex_wh != (w, h):
                    if self._tex is not None:
                        self._tex.release()
                    self._tex = self.ctx.texture((w, h), 4, data.tobytes())
                    self._tex.filter = (self.ctx.LINEAR, self.ctx.LINEAR)
                    self._tex_wh = (w, h)
                else:
                    self._tex.write(data.tobytes())
                self._cache_key = key
                self._last_raster_t = now
                self._last_struct = struct
            # else: throttled -- re-blit the slightly-stale cached texture (value lags <= _min_raster_dt).
        fw, fh = self.W / screen_w, self.vh / screen_h
        fx = x_px / screen_w
        fy = 1.0 - (y_px + self.vh) / screen_h        # HUD y is bottom-origin
        ctx = self.ctx
        ctx.enable(ctx.BLEND)
        ctx.blend_func = ctx.SRC_ALPHA, ctx.ONE_MINUS_SRC_ALPHA
        ctx.disable(ctx.DEPTH_TEST)
        self._tex.use(0)
        self.prog["u_tex"].value = 0
        self.prog["u_rect"].value = (fx, fy, fw, fh)
        self.vao.render()
        ctx.enable(ctx.DEPTH_TEST)
        ctx.disable(ctx.BLEND)
        self._draw_hover(screen_w, screen_h, x_px, y_px, hover)

    def _draw_hover(self, sw: int, sh: int, x_px: int, y_px: int, hover: int):
        """Translucent highlight over the hovered row, drawn as a solid quad ON TOP of the cached panel
        texture (never re-rasterizes it). Skips a row scrolled out of the viewport."""
        if hover is None or not (0 <= hover < len(self._row_y)):
            return
        y0, y1 = self._row_y[hover]
        sy0 = y0 - self.scroll
        sy1 = y1 - self.scroll
        if sy1 <= 1.0 or sy0 >= self.vh - 1.0:
            return
        sy0 = max(0.0, sy0); sy1 = min(float(self.vh), sy1)
        rx0 = x_px + self.pad - 6; rx1 = x_px + self.W - self.pad + 6
        ry0 = y_px + sy0; ry1 = y_px + sy1
        ctx = self.ctx
        ctx.enable(ctx.BLEND)
        ctx.blend_func = ctx.SRC_ALPHA, ctx.ONE_MINUS_SRC_ALPHA
        ctx.disable(ctx.DEPTH_TEST)
        self.solid["u_rect"].value = (rx0 / sw, 1.0 - ry1 / sh, (rx1 - rx0) / sw, (ry1 - ry0) / sh)
        self.solid["u_color"].value = (1.0, 1.0, 1.0, 0.10)
        self.solid_vao.render()
        ctx.enable(ctx.DEPTH_TEST)
        ctx.disable(ctx.BLEND)

    # --- hit-testing (all in framebuffer px, top-origin; scroll-aware) ---------
    def _local(self, mx: float, my: float):
        """(lx, content_y) for a mouse pos inside the on-screen panel, else None. `content_y` maps the
        viewport-relative y back into full-content coords (adding the scroll offset) so it indexes
        `_row_y` directly."""
        ax, ay = self._anchor
        lx, ly = mx - ax, my - ay
        if not (0 <= lx <= self.W and 0 <= ly <= self.vh):
            return None
        return lx, ly + self.scroll

    def hit(self, mx: float, my: float) -> int:
        """Row index under a framebuffer-pixel mouse position (top-origin y), or -1."""
        loc = self._local(mx, my)
        if loc is None:
            return -1
        _lx, cy = loc
        for i, (y0, y1) in enumerate(self._row_y):
            if y0 <= cy <= y1 and self._rows[i].action and self._rows[i].enabled:
                return i
        return -1

    def value_hit(self, mx: float, my: float):
        """If (mx,my) is over an editable `value` row, return (zone, action) where zone is
        'dec' | 'inc' | 'edit'. None if not over a value row."""
        loc = self._local(mx, my)
        if loc is None:
            return None
        lx, cy = loc
        for i, (y0, y1) in enumerate(self._row_y):
            r = self._rows[i]
            if r.kind == "value" and r.action and r.enabled and y0 <= cy <= y1:
                dec, val, inc = self._value_layout(r, y0, y1)
                if dec[0] <= lx <= dec[2]:
                    return ("dec", r.action)
                if inc[0] <= lx <= inc[2]:
                    return ("inc", r.action)
                return ("edit", r.action)
        return None

    def slider_hit(self, mx: float, my: float):
        """If (mx,my) is over a `slider` row, return (zone, action, frac, (track_x0, track_x1)):
        zone 'edit' when over the value box (open the inline editor), else 'set' with the clamped
        track fraction. None if not over a slider's track/value (a click on the bare label falls
        through, so it never nudges the value)."""
        loc = self._local(mx, my)
        if loc is None:
            return None
        lx, cy = loc
        for i, (y0, y1) in enumerate(self._row_y):
            r = self._rows[i]
            if r.kind == "slider" and r.action and r.enabled and y0 <= cy <= y1:
                _lx0, _lx1, tx0, tx1, vx0, vx1 = self._slider_layout(r)
                if vx0 - 4 <= lx <= vx1 + 4:
                    return ("edit", r.action, 0.0, (tx0, tx1))
                if lx < tx0 - 8:                                # click on the label area -> no change
                    return None
                frac = min(1.0, max(0.0, (lx - tx0) / max(1.0, tx1 - tx0)))
                return ("set", r.action, frac, (tx0, tx1))
        return None

    def segmented_option_at(self, mx: float, my: float):
        """If (mx,my) is over an option pill of a segmented row, return that option string, else None."""
        loc = self._local(mx, my)
        if loc is None:
            return None
        lx, cy = loc
        for i, (y0, y1) in enumerate(self._row_y):
            r = self._rows[i]
            if r.kind == "segmented" and y0 <= cy <= y1:
                for opt, x0, x1 in self._seg_layout(r):
                    if x0 <= lx <= x1:
                        return opt
        return None

    def contains(self, mx: float, my: float) -> bool:
        ax, ay = self._anchor
        return 0 <= mx - ax <= self.W and 0 <= my - ay <= self.vh
