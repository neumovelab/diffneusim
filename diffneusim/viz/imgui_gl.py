"""Draws Dear ImGui's draw lists with moderngl, on ImGui's own texture protocol (its 1.92 and later). Needs imgui-bundle and nothing else: the
backends that come with it draw through PyOpenGL."""
import ctypes

import moderngl
import numpy as np
from imgui_bundle import imgui

VERTEX = """#version 330
uniform vec2 u_size;
in vec2 in_pos; in vec2 in_uv; in vec4 in_color;
out vec2 v_uv; out vec4 v_color;
void main() { v_uv = in_uv; v_color = in_color; gl_Position = vec4(2.0 * in_pos.x / u_size.x - 1.0, 1.0 - 2.0 * in_pos.y / u_size.y, 0.0, 1.0); }"""
FRAGMENT = """#version 330
uniform sampler2D u_tex;
in vec2 v_uv; in vec4 v_color; out vec4 color;
void main() { color = v_color * texture(u_tex, v_uv); }"""


class ImguiDraw:
    """The renderer of the current ImGui context, on `ctx`."""

    def __init__(self, ctx: moderngl.Context):
        self.ctx, self.textures = ctx, {}
        self.prog = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self._room(1 << 14, 1 << 15)
        imgui.get_io().backend_flags |= imgui.BackendFlags_.renderer_has_textures
        platform = imgui.get_platform_io()
        platform.renderer_texture_max_width = platform.renderer_texture_max_height = ctx.info["GL_MAX_TEXTURE_SIZE"]

    def _room(self, vertices: int, indices: int) -> None:
        self.vbo = self.ctx.buffer(reserve=vertices * imgui.VERTEX_SIZE, dynamic=True)
        self.ibo = self.ctx.buffer(reserve=indices * imgui.INDEX_SIZE, dynamic=True)
        self.vao = self.ctx.vertex_array(self.prog, [(self.vbo, "2f 2f 4f1", "in_pos", "in_uv", "in_color")], self.ibo, index_element_size=imgui.INDEX_SIZE)

    def _update_textures(self) -> None:
        """What ImGui asks for: its font atlas grows as new letters and sizes turn up."""
        for t in imgui.get_platform_io().textures:
            if t.status == imgui.ImTextureStatus.want_create:
                assert t.format == imgui.ImTextureFormat.rgba32, t.format
                tex = self.ctx.texture((t.width, t.height), 4, np.asarray(t.get_pixels_array()).tobytes(), alignment=1)
                self.textures[tex.glo] = tex
                t.set_tex_id(tex.glo)
                t.status = imgui.ImTextureStatus.ok
            elif t.status == imgui.ImTextureStatus.want_updates:
                image = np.asarray(t.get_pixels_array()).reshape(t.height, t.width, 4)
                for r in t.updates:
                    self.textures[t.tex_id].write(image[r.y:r.y + r.h, r.x:r.x + r.w].tobytes(), viewport=(r.x, r.y, r.w, r.h), alignment=1)
                t.status = imgui.ImTextureStatus.ok
            elif t.status == imgui.ImTextureStatus.want_destroy and t.unused_frames > 0:
                self._drop(t)

    def _drop(self, t) -> None:
        self.textures.pop(t.tex_id).release()
        t.set_tex_id(0)
        t.status = imgui.ImTextureStatus.destroyed

    def draw(self, data, target: moderngl.Framebuffer, size: tuple[int, int]) -> None:
        """Draw onto the whole of `target`, `size` pixels large (a window's framebuffer keeps the size it began with); blending, culling and the scissor are off afterwards and the depth test is on, as the scene expects."""
        self._update_textures()
        ctx, (w, h), (sx, sy) = self.ctx, size, data.framebuffer_scale
        target.use()
        target.viewport = 0, 0, w, h
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA, moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        self.prog["u_size"].value = tuple(data.display_size)
        for cl in data.cmd_lists:
            nv, ni = cl.vtx_buffer.size(), cl.idx_buffer.size()
            if nv * imgui.VERTEX_SIZE > self.vbo.size or ni * imgui.INDEX_SIZE > self.ibo.size:
                self._room(2 * nv, 2 * ni)
            self.vbo.orphan()
            self.ibo.orphan()
            self.vbo.write(ctypes.string_at(cl.vtx_buffer.data_address(), nv * imgui.VERTEX_SIZE))
            self.ibo.write(ctypes.string_at(cl.idx_buffer.data_address(), ni * imgui.INDEX_SIZE))
            for c in cl.cmd_buffer:
                x0, y0, x1, y1 = c.clip_rect
                x0, y0, x1, y1 = max(0, int(x0 * sx)), max(0, int(y0 * sy)), min(w, int(x1 * sx)), min(h, int(y1 * sy))
                if x1 > x0 and y1 > y0:
                    target.scissor = x0, h - y1, x1 - x0, y1 - y0
                    self.textures[c.tex_ref.get_tex_id()].use(0)
                    self.vao.render(moderngl.TRIANGLES, vertices=c.elem_count, first=c.idx_offset)
        target.scissor = None
        ctx.disable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        ctx.enable(moderngl.DEPTH_TEST)

    def release(self) -> None:
        """Before the ImGui context goes: its textures are given back."""
        for t in imgui.get_platform_io().textures:
            if t.tex_id in self.textures:
                self._drop(t)
        imgui.get_io().backend_flags &= ~imgui.BackendFlags_.renderer_has_textures
