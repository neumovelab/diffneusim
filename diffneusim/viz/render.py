"""ModernGL scene renderer for `.dnrec` clips.

A thin GPU layer (ModernGL) with our own shaders / scene graph / overlays: no
hand-written rasterizer, no fake physics (poses come straight from the engine
dump). Works headless (standalone context -> mp4) or inside a moderngl-window
(interactive viewer); both call `Scene.render(frame_idx, view, proj, eye)`.

Shading: directional light + Lambert diffuse + ambient + small Blinn specular,
depth-tested. Shadows use real SHADOW MAPPING: each frame the scene depth is
rendered from the light's point of view into a depth texture, then the lit pass
transforms every fragment (bodies AND the ground) into light space and compares
its depth against the shadow map (with PCF for soft edges and a slope-scaled
depth bias against acne) to decide shaded vs lit. The shadow therefore lands on
the ground exactly where the light is actually occluded (glued under a resting
body at its contact footprint and directly beneath an airborne one), for ANY
geometry (box included) and ANY camera, which the earlier planar-projection
decals could not do robustly. Overlays (contact force arrow / MTU activation
line / COM trail) are drawn from declared .dnrec channels and toggleable.
"""
from __future__ import annotations

import os
from diffneusim.options import OPTIONS as _OPT
import pathlib

import numpy as np

from diffneusim.viz.dnrec import DnRec
from diffneusim.viz import meshes as M
from diffneusim.viz.hud import TextHUD, LabelAtlas, AxisGizmo, SCENE_CAPTIONS, JOINT_DOF, live_lines, MapHUD, task_lines

# Muscle render modes (the G-key cycle). "mtu" = smooth fusiform swept tube (belly/tendon split);
# "capsule" = the older plain capsule-chain MTU split (chunkier). Both split the path by l_ce.
MUSCLE_RENDER_MODES = ("off", "mtu", "capsule")

# Series tendon radius as a fraction of the belly radius scaled at the full MTU path length: keeps the
# tendon thin and, referenced to the slowly varying l_mtu (not l_ce), non-bulging when the fiber contracts.
MTU_TENDON_R_FRAC = 0.4
# The belly volumetric coefficient rad_vol = V/pi (m^3) is O(1e-6..1e-3). A legacy .dnrec stored a
# sqrt(Fmax) RADIUS (a length, O(1e-3..1e-2 m)) in this slot instead; anything above this bound is that
# stale convention, not a volume -> fail fast so the file gets regenerated. (Checked on rad_vol itself,
# NOT the l_ce-amplified belly radius, so a legitimately over-contracted fiber never trips it.)
MTU_LEGACY_RADVOL_MAX = 2.0e-3
# Physical belly-radius clamp [m]. The lower bound keeps thin muscles visible; the upper bound saturates
# the isovolumetric bulge sqrt(V/(pi*l_ce)) as l_ce -> 0 (a real belly cannot fatten without bound).
MTU_BELLY_R_MIN, MTU_BELLY_R_MAX = 0.002, 0.11
# The backdrop is the record's skybox, MuJoCo's <texture type="skybox" builtin="gradient" rgb1=".." rgb2=".."/>: a vertical gradient from
# rgb1 (top) to rgb2 (the horizon, which the ground dissolves into). RenderOptions.background replaces it with one flat colour. A record
# without a "skybox" header gets the look's own: white (the default look) or, with the look "studio", the dark studio gradient.
STUDIO_BG_TOP = (0.045, 0.050, 0.065)
STUDIO_BG_BOT = (0.140, 0.150, 0.180)
# The look, a render option (RenderOptions.look, Scene(look=...)): "paper" (the default: a white page, a light floor grid, soft
# shadows) or "studio" (the dark backdrop and its lighting).
RENDER_LOOKS = ("paper", "studio")
PAPER_BACKGROUND = (0.985, 0.985, 0.985)   # near white: the ground, faded, lands on the same value, so no horizon line shows
PAPER_FLOOR = (3.0, 3.0, 3.0)       # above 1, so the tonemap takes the lit floor to near white and its grid and shadows to light grey
RECORD_FLOOR = (0.42, 0.43, 0.48)   # the floor colour a record gets when its writer names none (dnrec_io); another colour is kept
FADE_MAX = 3.0                      # the ground's fade colour before the tonemap is capped here: white maps to about 0.98
PAPER_AMBIENT = 0.32
PAPER_BODY_FILL = 0.20
PAPER_MUSCLE_FILL = 0.15
PAPER_KEY = (-0.50, 0.70, 0.60)     # the key light in (camera right, world up, toward the camera)
MODEL_BONE = (0.90, 0.87, 0.80)     # the bone meshes' own colour in a record
PAPER_BONE = (0.78, 0.68, 0.52)     # a tan, darker and warmer than the pale muscles, so bones separate from them; a mesh with any other colour keeps it
PAPER_CREASE = 0.55                 # depth darkening between overlapping parts, renderer._paper_crease
# Contact-arrow legibility floor: skip the arrow when the witness normal-z force is below this. A
# swing/airborne foot carries a ~0.5 N penalty residual (+ shear); stance is 100s-1000s N, so this
# cleanly separates stance from swing. Applied at DRAW time so the stored .dnrec keeps the RAW contact
# force (the record does not bake in a rendering threshold; matches rl_env_render).
CONTACT_NORMAL_MIN_N = 20.0

from diffneusim._paths import ROOT as _ROOT   # the package directory


def _resolve_mesh_path(f: str) -> str:
    """Resolve a visual-geom mesh 'file' to an absolute path (absolute as-is, else repo-relative)."""
    p = pathlib.Path(f)
    if not p.is_absolute():
        p = _ROOT / f
    assert p.exists(), f"mesh geom file not found: {p} (from {f!r})"
    return str(p)

# ----------------------------------------------------------------------------
# Shaders
# ----------------------------------------------------------------------------
# Lit pass: shared by bodies and the ground. The ground is just a lit geom with a
# grid overlay, so it RECEIVES shadows through the exact same shadow-map sampling
# as the bodies (one code path, no separate decal).
LIT_VS = """
#version 330
uniform mat4 u_mvp;
uniform mat4 u_model;
uniform mat3 u_normal_mat;
uniform mat4 u_light_vp;      // light view-projection (world -> light clip)
in vec3 in_pos;
in vec3 in_normal;
out vec3 v_world;
out vec3 v_normal;
out vec4 v_light_pos;         // fragment position in light clip space
void main() {
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_world = wp.xyz;
    v_normal = normalize(u_normal_mat * in_normal);
    v_light_pos = u_light_vp * wp;
    gl_Position = u_mvp * wp;
}
"""

LIT_FS = """
#version 330
uniform vec3 u_light_dir;     // direction TO the light (normalized)
uniform vec3 u_color;
uniform vec3 u_eye;
uniform float u_ambient;
uniform float u_alpha;
uniform float u_spec;         // specular strength
uniform int   u_grid;         // 1 = draw a grid on this surface (ground)
uniform float u_grid_step;
uniform int   u_recv_shadow;  // 1 = sample the shadow map for this draw
uniform sampler2DShadow u_shadow;  // light-space depth (hardware PCF compare)
uniform float u_shadow_texel; // 1 / shadow_map_size (PCF step)
uniform vec3  u_bg;           // studio backdrop colour (the ground dissolves into it with distance)
out vec4 f_color;
in vec3 v_world;
in vec3 v_normal;
in vec4 v_light_pos;

vec3 tonemap(vec3 c) {
    c = 1.0 - exp(-c * 1.35);                          // gentle exposure + smooth highlight rolloff
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return clamp(mix(vec3(l), c, 1.10), 0.0, 1.0);     // slight saturation lift
}

float shadow_factor(vec3 N, vec3 L) {
    // perspective divide -> NDC -> [0,1] light-space uv + depth
    vec3 p = v_light_pos.xyz / v_light_pos.w;
    p = p * 0.5 + 0.5;
    // outside the light frustum (incl. behind the far plane) -> fully lit.
    if (p.z > 1.0 || p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0)
        return 1.0;
    // slope-scaled depth bias: surfaces grazing the light need a larger bias to
    // avoid self-shadow acne; near-facing ones a small one.
    float ndl = max(dot(N, L), 0.0);
    float bias = mix(0.0018, 0.0004, ndl);
    // 3x3 PCF for a soft edge. sampler2DShadow returns the comparison result
    // (1 = lit, 0 = occluded), so the average is the lit fraction.
    float lit = 0.0;
    for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy) {
            vec2 off = vec2(dx, dy) * u_shadow_texel;
            lit += texture(u_shadow, vec3(p.xy + off, p.z - bias));
        }
    return lit / 9.0;
}

void main() {
    vec3 N = normalize(v_normal);
    vec3 L = normalize(u_light_dir);
    vec3 V = normalize(u_eye - v_world);
    float diff = max(dot(N, L), 0.0);
    float vis = (u_recv_shadow == 1) ? shadow_factor(N, L) : 1.0;
    // Hemispheric ambient: a cool "sky" tint from above, a warm dim "bounce" from below -- a unit-ish
    // luminance TINT (not a dimming) so overall brightness matches the old flat ambient but gains form.
    float hemi = 0.5 + 0.5 * N.z;
    vec3 ambTint = mix(vec3(0.62, 0.55, 0.50), vec3(0.80, 0.86, 1.02), hemi);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 40.0) * u_spec * vis;
    float fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);        // grazing-angle rim
    vec3 col = u_color * (ambTint * u_ambient + (1.0 - u_ambient) * diff * vis)
             + vec3(spec)
             + u_color * fres * 0.22 * step(0.01, u_spec);   // rim on bodies (u_spec>0), not the ground
    if (u_grid == 1) {
        float r = length(v_world.xy);
        vec2 g = abs(fract(v_world.xy / u_grid_step - 0.5) - 0.5) / fwidth(v_world.xy / u_grid_step);
        float line = min(g.x, g.y);
        float grid = (1.0 - min(line, 1.0)) * (1.0 - smoothstep(1.5, 6.0, r));  // grid only near the subject
        col = mix(col, vec3(0.34, 0.34, 0.40), 0.5 * grid);
        col = mix(col, u_bg, smoothstep(2.0, 9.5, r));       // floor dissolves into the backdrop
    }
    f_color = vec4(tonemap(col), u_alpha);
}
"""

# Depth-only pass: render the scene from the light to fill the shadow map. No
# fragment work needed: depth is written automatically.
DEPTH_VS = """
#version 330
uniform mat4 u_light_vp;
uniform mat4 u_model;
in vec3 in_pos;
void main() {
    gl_Position = u_light_vp * u_model * vec4(in_pos, 1.0);
}
"""

DEPTH_FS = """
#version 330
void main() { }
"""

# Backdrop: a full-screen vertical gradient (the skybox); the studio's own backdrop adds a soft glow behind the subject and a corner
# vignette. Drawn first, depth
# test off (behind everything). One implementation shared by the mp4 and the interactive window.
BG_VS = """
#version 330
in vec2 in_pos;                       // fullscreen quad in NDC
out vec2 v_uv;
void main() { v_uv = in_pos * 0.5 + 0.5; gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

BG_FS = """
#version 330
uniform vec3 u_top;
uniform vec3 u_bot;
uniform float u_studio;               // 1 = add the studio glow and vignette
out vec4 f_color;
in vec2 v_uv;
void main() {
    vec3 c = mix(u_bot, u_top, smoothstep(-0.15, 1.05, v_uv.y));   // vertical gradient
    float glow = 1.0 - smoothstep(0.0, 0.78, distance(v_uv, vec2(0.5, 0.60)));
    c += u_studio * vec3(0.05, 0.055, 0.07) * glow;                          // soft light pool behind the subject
    c *= 1.0 - u_studio * 0.34 * smoothstep(0.45, 1.15, distance(v_uv, vec2(0.5, 0.5)));  // corner vignette
    f_color = vec4(c, 1.0);
}
"""

# Muscle pass: a swept tube (meshes.swept_tube) carrying a fibre parametrisation. The fragment shader
# draws PROGRAMMATIC muscle fascicles -- longitudinal bundle striations (a periodic function of the
# around-coordinate uv.x, so the bands run along the fibre) with per-band amplitude + a slow length
# wave for organic variation -- and a Kajiya-Kay anisotropic highlight keyed on the fibre tangent, the
# wet fibrous sheen that reads as real muscle. No texture assets: everything is computed in-shader, so
# it is identical on Mac/Windows. (CPU/software raster falls back to the flat lit path; see the docs.)
MUSCLE_VS = """
#version 330
uniform mat4 u_mvp;
uniform mat3 u_normal_mat;
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
in vec3 in_tangent;
in vec3 in_color;
out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_tangent;
out vec3 v_color;
void main() {
    v_world = in_pos;                        // swept_tube emits world-space vertices
    v_normal = normalize(u_normal_mat * in_normal);
    v_tangent = normalize(u_normal_mat * in_tangent);
    v_uv = in_uv;
    v_color = in_color;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

MUSCLE_FS = """
#version 330
uniform vec3 u_light_dir;
uniform vec3 u_eye;
uniform float u_ambient;
uniform float u_fascicle_n;         // number of longitudinal fascicle bundles around the circumference
uniform float u_fascicle_strength;  // 0 = smooth, 1 = full fibre relief
out vec4 f_color;
in vec3 v_world;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_tangent;
in vec3 v_color;

float hash(float x) { return fract(sin(x * 127.1) * 43758.5453); }

vec3 tonemap(vec3 c) {
    c = 1.0 - exp(-c * 1.35);
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return clamp(mix(vec3(l), c, 1.12), 0.0, 1.0);
}

void main() {
    vec3 N = normalize(v_normal);
    vec3 L = normalize(u_light_dir);
    vec3 V = normalize(u_eye - v_world);
    vec3 T = normalize(v_tangent);
    // redness (0 at tendon, 1 at belly) gates fibre texture + subsurface glow + sheen strength
    float belly = clamp((v_color.r - v_color.g) * 3.0, 0.0, 1.0);
    float fasc = belly * u_fascicle_strength;
    // programmatic fascicle striations (opt-in; two octaves; belly-gated so the tendon stays smooth)
    float bands = v_uv.x * u_fascicle_n;
    float bi = floor(bands);
    float coarse = smoothstep(0.35, 1.0, abs(fract(bands) - 0.5) * 2.0);
    float fine   = smoothstep(0.20, 1.0, abs(fract(bands * 3.0) - 0.5) * 2.0);
    float bandtint = 0.85 + 0.30 * hash(bi);
    float lengthwave = 1.0 + 0.05 * sin(v_uv.y * 46.0 + 10.0 * hash(bi));
    float shade = (1.0 - fasc * (0.34 * coarse + 0.12 * fine)) * mix(1.0, bandtint * lengthwave, fasc);
    vec3 base = v_color * shade;
    // WET MUSCLE shading: wrapped diffuse (soft terminator) + fake subsurface (light through the thin
    // belly re-emerges reddened) + anisotropic fibre sheen + broad glossy + a pink fresnel wet rim.
    float ndl = max(dot(N, L), 0.0);
    float wrap = clamp((dot(N, L) + 0.4) / 1.4, 0.0, 1.0);   // soft wrapped diffuse
    float back = pow(clamp(dot(V, -L), 0.0, 1.0), 3.0);
    vec3 sss = vec3(0.60, 0.07, 0.06) * back * belly;        // reddened back-scatter through the belly
    vec3 Hh = normalize(L + V);
    float sinTH = sqrt(max(1.0 - dot(T, Hh) * dot(T, Hh), 0.0));
    float sheen = (pow(sinTH, 64.0) * 0.45 + pow(max(dot(N, Hh), 0.0), 28.0) * 0.42) * ndl;  // wet glossy
    float fres = pow(1.0 - max(dot(N, V), 0.0), 3.5);
    vec3 rim = vec3(0.95, 0.42, 0.40) * fres * (0.40 + 0.45 * belly);   // pink wet edge
    // warm reddish ambient fill (muscle glows red even in shadow, cooler from above) -- brighter than
    // the shared u_ambient so bellies never sink to near-black maroon on the dark side.
    vec3 amb = mix(vec3(0.44, 0.24, 0.22), vec3(0.60, 0.50, 0.50), 0.5 + 0.5 * N.z);
    vec3 col = base * (amb + 0.90 * wrap) + sss + vec3(sheen) + rim;
    f_color = vec4(tonemap(col), 1.0);
}
"""

# The paper look's shaders (PAPER_LIT_FS, PAPER_MUSCLE_FS); the studio look keeps LIT_FS and MUSCLE_FS.
# A white page shows every view a reader may get, so one key light follows the camera (Scene.render), above it and to its left, and casts the shadows:
# form reads from shading in every view. A low ambient and a small headlight fill keep the dark side from black. On muscles every term scales the base
# colour by one neutral factor and the view-dependent red back-scatter and pink rim are off, so hue depends on activation alone and shadow only darkens it.
# Bodies only (u_spec > 0): the ground keeps its own shading.
def _swap(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)

PAPER_LIT_FS = _swap(LIT_FS, "    vec3 col = u_color * (ambTint * u_ambient + (1.0 - u_ambient) * diff * vis)\n",
               "    float body = step(0.01, u_spec);\n"
               "    vec3 amb = mix(vec3(0.82), mix(ambTint, vec3(1.0), 0.75), body);\n"
               "    float fill = body * PAPER_BODY_FILL * (0.25 + 0.75 * max(dot(N, V), 0.0));\n"
               "    vec3 col = u_color * (amb * u_ambient + (1.0 - u_ambient) * diff * vis + fill)\n".replace("PAPER_BODY_FILL", f"{PAPER_BODY_FILL:.3f}"))
PAPER_LIT_FS = _swap(PAPER_LIT_FS, "col = mix(col, vec3(0.34, 0.34, 0.40), 0.5 * grid);", "col = mix(col, vec3(0.36), 0.5 * grid);")
PAPER_LIT_FS = _swap(PAPER_LIT_FS, "             + u_color * fres * 0.22 * step(0.01, u_spec);   // rim on bodies (u_spec>0), not the ground\n",
               "             ;\n    col *= 1.0 - body * 0.45 * pow(1.0 - max(dot(N, V), 0.0), 1.8);   // edges darken, so each bone stands out from what lies behind it\n")
PAPER_MUSCLE_FS = _swap(MUSCLE_FS, "    vec3 amb = mix(vec3(0.44, 0.24, 0.22), vec3(0.60, 0.50, 0.50), 0.5 + 0.5 * N.z);\n",
                  "    vec3 amb = vec3(mix(0.40, 0.48, 0.5 + 0.5 * N.z));\n")
PAPER_MUSCLE_FS = _swap(PAPER_MUSCLE_FS, "    vec3 col = base * (amb + 0.90 * wrap) + sss + vec3(sheen) + rim;\n",
                  "    vec3 col = base * (amb + 0.80 * clamp((dot(N, L) + 0.2) / 1.2, 0.0, 1.0) + PAPER_MUSCLE_FILL * max(dot(N, V), 0.0) + 0.30 * fres) + vec3(sheen);\n".replace("PAPER_MUSCLE_FILL", f"{PAPER_MUSCLE_FILL:.3f}"))


class _Mesh:
    """An uploaded GPU mesh (vbo/ibo) reusable across many draws.

    Lit meshes also get a second VAO bound to a depth-only program (sharing the
    same vbo/ibo, reading just in_pos) so the shadow pass can render them without
    re-uploading geometry or rebinding attributes."""
    def __init__(self, ctx, prog, verts, normals, idx, lit=True, depth_prog=None):
        self.ctx = ctx
        self.n_idx = idx.size
        self.lit = lit
        self.depth_vao = None
        if lit:
            inter = np.hstack([verts, normals]).astype("f4")
            self.vbo = ctx.buffer(inter.tobytes())
            self.ibo = ctx.buffer(idx.astype("i4").tobytes())
            self.vao = ctx.vertex_array(
                prog, [(self.vbo, "3f 3f", "in_pos", "in_normal")], self.ibo)
            if depth_prog is not None:
                # same interleaved buffer; depth program reads only in_pos, so pad
                # the normal slot with a 3-float skip.
                self.depth_vao = ctx.vertex_array(
                    depth_prog, [(self.vbo, "3f 3x4", "in_pos")], self.ibo)
        else:
            self.vbo = ctx.buffer(verts.astype("f4").tobytes())
            self.ibo = ctx.buffer(idx.astype("i4").tobytes())
            self.vao = ctx.vertex_array(
                prog, [(self.vbo, "3f", "in_pos")], self.ibo)

    def render(self):
        self.vao.render()

    def render_depth(self):
        self.depth_vao.render()


def _rotate_rows(q: np.ndarray, v) -> np.ndarray:
    """rotate the vector v by each unit quaternion row q[k] = (w, x, y, z): (K, 3)"""
    v = np.asarray(v, dtype=np.float64)
    u, w = q[:, 1:4], q[:, 0:1]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _mat_gl(m: np.ndarray) -> tuple:
    """numpy row-major 4x4 -> column-major tuple for moderngl uniform write."""
    return tuple(m.T.astype("f4").reshape(-1))


_ortho = M.ortho


class Scene:
    """Owns GPU resources for one `.dnrec` clip; render(frame, view, proj) draws it."""

    def __init__(self, ctx, clip: DnRec, light_dir=(0.4, 0.5, 0.85),
                 shadow_size=2048, look="paper"):
        assert look in RENDER_LOOKS, f"look {look!r}: one of {RENDER_LOOKS}"
        self.look = look
        self.paper = look == "paper"   # the paper look (the default): white page, key light at the camera, tan bones
        self.ctx = ctx
        self.clip = clip
        self.light_dir = np.array(light_dir, dtype=np.float32)
        self.light_dir /= np.linalg.norm(self.light_dir)
        self.ambient = PAPER_AMBIENT if self.paper else 0.35

        self.lit_prog = ctx.program(vertex_shader=LIT_VS, fragment_shader=PAPER_LIT_FS if self.paper else LIT_FS)
        self.depth_prog = ctx.program(vertex_shader=DEPTH_VS, fragment_shader=DEPTH_FS)
        self.muscle_prog = ctx.program(vertex_shader=MUSCLE_VS, fragment_shader=PAPER_MUSCLE_FS if self.paper else MUSCLE_FS)
        # studio backdrop (fullscreen gradient quad, drawn first each frame)
        self.bg_prog = ctx.program(vertex_shader=BG_VS, fragment_shader=BG_FS)
        _bgq = np.array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1], dtype="f4")
        self._bg_vbo = ctx.buffer(_bgq.tobytes())
        self._bg_vao = ctx.vertex_array(self.bg_prog, [(self._bg_vbo, "2f", "in_pos")])
        self.fascicle_n = 9.0          # longitudinal fibre bundles drawn around a muscle belly
        self.fascicle_strength = 0.0   # 0 = smooth muscle (default; texture reads as mush at body scale),
        #                                1 = full fibre relief (opt-in for close-up single-muscle shots)
        self.muscle_bundle = 1         # mtu mode: 1 = single fusiform tube; >1 = VIPER-style rod BUNDLE
        #                                (K sub-rods filling the belly cross-section; geometric fascicles)
        self.muscle_aspect = 1.0       # belly cross-section ellipse ratio. 1.0 = CIRCULAR (default; the
        #                                oriented radial flatten kept mis-orienting, so it's off). >1 would
        #                                flatten the belly (area/volume preserved) but the direction is fiddly.
        # mtu muscle geometry is BATCHED into one buffer + CACHED: rebuilt only when the pose/params
        # change (key below), so a camera-only move just re-draws (the geometry is world-space, camera
        # independent). This is the fix for the per-frame 416-tube rebuild being CPU-bound.
        self._mtu_vbo = self._mtu_ibo = self._mtu_vao = None
        self._mtu_nidx = 0
        self._mtu_cache_key = None

        # --- Shadow map: depth-only FBO rendered from the light's POV. ----------
        # A directional light is a parallel projection, so the light "camera" is an
        # orthographic box aimed along -light_dir at the scene. Each lit fragment is
        # transformed by u_light_vp and its depth compared against this texture (PCF
        # + slope bias) to decide shaded vs lit. This replaces the old planar-
        # projection decal entirely: the shadow is wherever the light is genuinely
        # occluded, so it sits glued under a resting body and beneath an airborne
        # one, for any geom (box too) and any camera. See _build_light_vp / render.
        self.shadow_size = int(shadow_size)
        self.shadow_tex = ctx.depth_texture((self.shadow_size, self.shadow_size))
        # hardware depth-compare sampling (sampler2DShadow) + clamp so off-map
        # lookups read the far plane (= lit), never wrap.
        self.shadow_tex.compare_func = "<="
        self.shadow_tex.repeat_x = False
        self.shadow_tex.repeat_y = False
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow_tex)
        self._shadow_unit = 1

        # overlay toggles
        self.show_shadow = True
        self.show_contact = clip.has_channel("contact")
        has_muscle_channel = any(
            name in clip.channels and clip.channels[name].count > 0
            for name in ("mtu_poly", "mtu_path")
        )
        self.muscle_mode = "mtu" if has_muscle_channel else "off"
        assert self.muscle_mode in MUSCLE_RENDER_MODES
        self.show_trail = clip.has_channel("com")
        group_default = clip.header.get("geom_groups_default")
        if group_default is None:
            group_default = sorted({int(g.get("group", 0))
                                    for b in clip.bodies for g in b.get("geoms", [])}) or [0]
        self.enabled_geom_groups = set(int(g) for g in group_default)
        if _OPT.get("DN_GEOM_DEBUG"):
            from collections import Counter
            c = Counter(int(g.get("group", 0)) for b in clip.bodies for g in b.get("geoms", []))
            print(f"[GEOM] clip groups {dict(c)}  enabled {sorted(self.enabled_geom_groups)}", flush=True)
        assert all(g >= 0 for g in self.enabled_geom_groups), self.enabled_geom_groups

        # --- build per-geom meshes (one entry per (body, geom)) ----------
        # geom_instances: list of dict(body_idx, mesh, scale, local_pos, local_quat, rgba, group)
        self.geoms = []
        import os as _os; _DBG = _OPT.get("DN_GEOM_DEBUG")
        for bi, body in enumerate(clip.bodies):
            for g in body.get("geoms", []):
                group = int(g.get("group", 0))
                assert group >= 0, f"geom group must be non-negative, got {group}"
                if g["type"] == "mesh":
                    # STL bone mesh: raw verts loaded once (cached by path); the per-axis
                    # 'scale' (may be negative for mirrored left-side bones) is applied by
                    # the shared TRS path, exactly like a primitive's size scale.
                    mesh_cpu = M.load_stl(_resolve_mesh_path(g["file"]))
                    scale = np.array(g.get("scale", [1.0, 1.0, 1.0]), dtype=np.float32)
                else:
                    mesh_cpu, scale = M.build_geom_mesh(g["type"], g["size"])
                mesh = _Mesh(ctx, self.lit_prog, *mesh_cpu, lit=True,
                             depth_prog=self.depth_prog)
                # rotation-invariant outer radius of the geom from its center, used
                # to skip drawing geoms that have sunk far below the floor.
                reach = float(np.max(np.linalg.norm(mesh_cpu[0] * scale, axis=1)))
                self.geoms.append(dict(
                    body=bi, mesh=mesh, scale=scale, reach=reach,
                    group=group, collider=g.get("collider", ""), terrain=bool(g.get("terrain")),
                    local_pos=np.array(g.get("pos", [0, 0, 0]), dtype=np.float32),
                    local_quat=np.array(g.get("quat", [1, 0, 0, 0]), dtype=np.float32),
                    rgba=np.array(g.get("rgba", [0.8, 0.8, 0.85, 1]), dtype=np.float32),
                ))
                if self.paper and g["type"] == "mesh" and np.allclose(self.geoms[-1]["rgba"][:3], MODEL_BONE, atol=1e-3):
                    self.geoms[-1]["rgba"][:3] = PAPER_BONE

        sky = clip.header.get("skybox")
        if sky is not None:
            self.set_skybox(sky["rgb1"], sky["rgb2"])
        else:
            self.skybox = (PAPER_BACKGROUND, PAPER_BACKGROUND) if self.paper else (STUDIO_BG_TOP, STUDIO_BG_BOT)
            self.studio_backdrop = not self.paper

        # ground (a LIT geom so it receives shadows through the same shader path)
        self.ground = None
        self.ground_z = 0.0          # fallback used by the light-frustum fit
        self.ground_half = 1.0
        g = clip.ground
        if g is not None:
            self.ground_z = float(g["z"])
            self.ground_rgba = np.array(g.get("rgba", [0.5, 0.5, 0.55, 1]), dtype=np.float32)
            self.ground_half = float(g["half_extent"])
            if self.paper and np.allclose(self.ground_rgba[:3], RECORD_FLOOR, atol=1e-3):
                self.ground_rgba[:3] = PAPER_FLOOR
            self.ground = _Mesh(ctx, self.lit_prog, *M.ground_quad(self.ground_half), lit=True)
            for gd in self.geoms:                       # a terrain build's boxes (rl_env_render terrain=): the floor's colour
                if gd["terrain"]:
                    gd["rgba"][:3] = self.ground_rgba[:3]

        # overlay meshes (built once)
        self.arrow = _Mesh(ctx, self.lit_prog, *M.arrow(), lit=True)
        self.trail_sphere = _Mesh(ctx, self.lit_prog, *M.unit_sphere(), lit=True)
        # MTU line uses a capless cylinder so its drawn extent equals exactly the
        # origin->insertion distance (capsule caps would overshoot when stretched).
        self.mtu_cyl = _Mesh(ctx, self.lit_prog, *M.unit_cylinder(), lit=True)

        # precompute pose + channels
        self.poses = clip.pose()                     # (B, 7)
        self.contact = clip.channel("contact")       # (1, 7) or None
        self.activation = clip.channel("activation") # (M, 4)=[A,F_mtu,l_mtu,l_ce] or None
        self.mtu_path = clip.channel("mtu_path")     # (1, 6)=[org_xyz, ins_xyz] or None
        self.mtu_poly = clip.channel("mtu_poly")     # (M, 1+3*MAXPTS)=[npts, pts...] multi-site or None
        self.com = clip.channel("com")               # (1, 3) or None
        # TASKWALK_FOOTSTEPS records: the footstep plan per frame in the task block (world p0x, p0y, p1x, p1y, heading, provisional,
        # left stance; the heading task's stamp), drawn as translucent target spheres on the ground (as DeepLoco draws them)
        _fs = (clip.header.get("task") or {}).get("footsteps")
        self.footsteps = np.asarray(_fs, dtype=np.float32) if _fs else None
        self.show_footsteps = self.footsteps is not None

        # Fixed light view-projection for the whole clip, fit to the ground patch +
        # the bodies that stay near/above it (so shadows never pop or clip frame to
        # frame). Bodies that fall far through the floor are excluded from the fit.
        # Built after poses are available (needs the swept body positions).
        self.light_vp = self._build_light_vp()

        # trail history buffer (filled progressively in interactive mode)
        self._trail_pts = []

        # text HUD (scene caption + live readouts). Toggleable.
        self.show_hud = True
        self.scene_name = clip.header.get("scene", "")
        self._hud = TextHUD(ctx, font_size=20)
        self._labels = LabelAtlas(ctx, font_size=16)
        # Blender-style orientation gizmo (top-right); shown on every view, independent of the
        # text-HUD toggle, so the world-axis orientation is always legible.
        self.show_gizmo = True
        self._gizmo = AxisGizmo(ctx, size_px=108)
        # the steering task's live map (bottom-right, above a title band) when the clip carries header["task"]
        self._map = MapHUD(ctx, size_px=300) if clip.header.get("task") else None

    def set_enabled_geom_groups(self, groups):
        groups = set(int(g) for g in groups)
        assert groups, "at least one geom group must be enabled"
        assert all(g >= 0 for g in groups), groups
        self.enabled_geom_groups = groups
        if hasattr(self, "light_vp"):
            self.light_vp = self._build_light_vp()

    def set_muscle_mode(self, mode):
        assert mode in MUSCLE_RENDER_MODES, (mode, MUSCLE_RENDER_MODES)
        if mode != "off":
            assert self._has_muscle_data(), (
                f"muscle mode {mode!r} requested, but this .dnrec has no mtu_poly/mtu_path channel")
        self.muscle_mode = mode

    def cycle_muscle_mode(self):
        cur = MUSCLE_RENDER_MODES.index(self.muscle_mode)
        for off in range(1, len(MUSCLE_RENDER_MODES) + 1):
            mode = MUSCLE_RENDER_MODES[(cur + off) % len(MUSCLE_RENDER_MODES)]
            if mode == "off" or self._has_muscle_data():
                self.muscle_mode = mode
                return mode
        raise AssertionError("unreachable muscle mode cycle")

    def toggle_fascicle(self):
        """Flip the programmatic fibre-bundle texture on the muscle bellies on/off (default off:
        it reads as mush at body scale, useful for close-up single-muscle shots). Returns 'on'/'off'."""
        self.fascicle_strength = 0.0 if self.fascicle_strength > 0.0 else 1.0
        return "on" if self.fascicle_strength > 0.0 else "off"

    def toggle_bundle(self):
        """Flip the VIPER-style muscle rod BUNDLE (mtu mode) between a single fusiform tube and a
        6-rod fascicle bundle. Returns the sub-rod count."""
        self.muscle_bundle = 1 if self.muscle_bundle > 1 else 6
        self.mark_muscle_dirty()
        return self.muscle_bundle

    def mark_muscle_dirty(self):
        """Invalidate the cached mtu tube batch. MUST be called when the muscle channel data is mutated
        IN PLACE at the current frame index (e.g. live-sim writes mtu_poly[0] every step) -- otherwise the
        cache (keyed on the frame index) would keep drawing the stale initial-pose muscles while the bones
        move. Playback (which advances the frame index) invalidates on its own."""
        self._mtu_cache_key = None

    def _has_muscle_data(self):
        return ((self.mtu_poly is not None and self.mtu_poly.shape[1] > 0)
                or (self.mtu_path is not None and self.mtu_path.shape[1] > 0))

    def _geom_visible(self, gi: int) -> bool:
        return self.geoms[gi]["group"] in self.enabled_geom_groups

    # --- shadow-map light camera ----------------------------------------
    def _caster_aabb(self) -> tuple[np.ndarray, np.ndarray]:
        """World AABB of the shadow-casting region for the whole clip: every geom's
        swept position padded by its reach, but EXCLUDING geoms that fall far below
        the floor (the no-collider box/ellipsoid that honestly pass through), so a
        body plummeting to z=-16 doesn't blow the light frustum out. The lower face
        is pulled down to the ground plane so the ground surface is inside the box
        and receives the shadow."""
        poses = self.poses                                  # (B, 7)
        lo = np.array([1e9, 1e9, 1e9], dtype=np.float64)
        hi = -lo.copy()
        floor = self.ground_z if self.ground is not None else 0.0
        any_kept = False
        for gi, g in enumerate(self.geoms):
            if not self._geom_visible(gi):
                continue
            bi = g["body"]
            reach = g["reach"]
            # the geom's own centre (its body's origin + its rotated local offset): a world box 2 m from the origin (a terrain step)
            # fell outside the light frustum and cast no shadow when the fit took the body origin alone
            c = poses[:, bi, 0:3].astype(np.float64) + _rotate_rows(poses[:, bi, 3:7].astype(np.float64), g["local_pos"])
            # keep only frames where this geom is near/above the floor (a body deep
            # under the floor casts nothing useful and would distort the fit).
            near = c[:, 2] > (floor - (reach + 1.0))
            if not near.any():
                continue
            any_kept = True
            cc = c[near]
            lo = np.minimum(lo, cc.min(axis=0) - reach)
            hi = np.maximum(hi, cc.max(axis=0) + reach)
        if not any_kept:                                    # degenerate: keep all
            c = poses[:, :, 0:3].reshape(-1, 3).astype(np.float64)
            lo, hi = c.min(axis=0) - 1.0, c.max(axis=0) + 1.0
        # include the ground plane region directly under the bodies (bounded by the
        # ground half-extent) so the receiving surface is covered without sizing the
        # frustum to a possibly huge floor.
        if self.ground is not None:
            h = self.ground_half
            lo[0] = max(lo[0], -h); hi[0] = min(hi[0], h)
            lo[1] = max(lo[1], -h); hi[1] = min(hi[1], h)
            lo[2] = min(lo[2], floor)
            hi[2] = max(hi[2], floor)
        # small margin so PCF taps near the frustum edge stay in-map.
        margin = 0.05 * float(np.linalg.norm(hi - lo)) + 0.05
        return lo - margin, hi + margin

    def _build_light_vp(self) -> np.ndarray:
        """Orthographic light view-projection covering `_caster_aabb`, aimed along
        -light_dir. Fit the ortho bounds to the AABB's 8 corners in light space so
        the shadow map packs the scene tightly (sharp shadows) without clipping."""
        lo, hi = self._caster_aabb()
        center = (0.5 * (lo + hi)).astype(np.float32)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0])
                            for y in (lo[1], hi[1])
                            for z in (lo[2], hi[2])], dtype=np.float32)
        radius = float(np.max(np.linalg.norm(corners - center, axis=1))) + 1e-3
        L = self.light_dir
        # an up vector not parallel to L (light is mostly +z here; use +z unless L
        # is nearly vertical, then fall back to +y).
        up = np.array([0, 0, 1.0], dtype=np.float32)
        if abs(float(np.dot(L, up))) > 0.95:
            up = np.array([0, 1.0, 0], dtype=np.float32)
        eye = center + L * (radius * 2.0)                   # back the light off
        view = M.look_at(eye, center, up)
        # transform corners into light (view) space to get tight ortho extents.
        cw = np.hstack([corners, np.ones((8, 1), dtype=np.float32)])
        cv = (view @ cw.T).T[:, :3]
        mn = cv.min(axis=0)
        mx = cv.max(axis=0)
        # view looks down -z, so depth spans [-mx_z, -mn_z] (positive near..far).
        near = -mx[2] - 0.05
        far = -mn[2] + 0.05
        proj = _ortho(mn[0], mx[0], mn[1], mx[1], near, far)
        return (proj @ view).astype(np.float32)

    def draw_hud(self, screen_w: int, screen_h: int, frame: int,
                 view: np.ndarray | None = None, proj: np.ndarray | None = None):
        """Blit the scene caption + live numeric readout (call after render).
        When view/proj are given, also draw the scene's labels/legend overlay."""
        # Orientation gizmo first, always on when a view matrix is available, regardless of the
        # text-HUD toggle (it is navigation chrome, not scene annotation).
        if view is not None and self.show_gizmo:
            self._gizmo.draw(screen_w, screen_h, view)
        if not self.show_hud:
            return
        # header["caption"] (a producer-stamped list[str], see dnrec_io.write_dnrec) lets a clip
        # declare its own caption; SCENE_CAPTIONS (keyed on scene name) is a generic fallback for a
        # clip that omits it.
        lines = list(self.clip.header.get("caption") or SCENE_CAPTIONS.get(self.scene_name, [self.scene_name]))
        lines.append("")  # spacer
        if self._has_muscle_data():
            lines.append(f"muscle render = {self.muscle_mode}")
        lines += live_lines(self.clip, frame)
        lines += task_lines(self.clip, frame)
        self._hud.set_lines(lines)
        self._hud.draw(screen_w, screen_h, corner="tl")
        if self._map is not None and self._map.set_frame(self.clip, frame):
            self._map.draw(screen_w, screen_h, corner="br", margin_px=16, margin_y_px=96)
        if view is not None and proj is not None:
            self.draw_labels(screen_w, screen_h, frame, view, proj)

    # --- scene labels / legends -----------------------------------------
    def _world_to_screen(self, p_world, vp, screen_w, screen_h):
        """World point -> (cx_frac, top_frac) screen fraction (y from bottom).
        Returns None if behind the camera."""
        clip = vp @ np.array([p_world[0], p_world[1], p_world[2], 1.0], dtype=np.float32)
        if clip[3] <= 1e-6:
            return None
        ndc = clip[:3] / clip[3]
        return (0.5 * (ndc[0] + 1.0), 0.5 * (ndc[1] + 1.0))

    def draw_labels(self, screen_w, screen_h, frame, view, proj):
        """Per-body annotation overlay: floating joint/DOF labels + a right-side legend. Driven by
        .dnrec header metadata -- each body's optional 'label' / 'role' string (see
        dnrec_io.write_dnrec) -- when the clip declares it, so any model can opt in without a viewer
        edit. For clips that carry neither (predate the fields), falls back to the built-in
        joint-gallery / contact-legend scenes (keyed on scene name) so they keep rendering exactly as
        before."""
        vp = proj @ view
        if any(b.get("label") for b in self.clip.bodies) or self.scene_name == "joints":
            self._draw_joint_labels(screen_w, screen_h, frame, vp)
        if any(b.get("role") for b in self.clip.bodies) or self.scene_name == "contact":
            self._draw_contact_legend(screen_w, screen_h)

    def _draw_joint_labels(self, screen_w, screen_h, frame, vp):
        """Label each moving child body. Prefers a body's own declared header 'label' (a string, or a
        list of lines); falls back to a JOINT_DOF-derived "type (DOF)" label (joint type read from the
        .dnrec body's 'joint' entry) for a clip that declares no labels at all -- the built-in joint
        gallery. Each label is anchored at its body's parent MOUNT x (stationary, so labels stay in a
        clean row and under the right body even as the child swings/tumbles) and pinned to a fixed
        bottom row."""
        for bi, body in enumerate(self.clip.bodies):
            if body.get("parent", -1) < 0:
                continue  # only label the moving children (skip Fixed mounts / the world root)
            declared = body.get("label")
            if declared is not None:
                lines = [declared] if isinstance(declared, str) else list(declared)
            else:
                jt = body.get("joint", "")
                if jt not in JOINT_DOF:
                    continue
                title, dof, desc = JOINT_DOF[jt]
                lines = [f"{title}  ({dof})", desc]
            # horizontal anchor = the parent mount's (fixed) world position.
            mount_p = self.poses[frame, body["parent"], 0:3]
            scr = self._world_to_screen(mount_p, vp, screen_w, screen_h)
            if scr is None:
                continue
            accent = tuple(self.geoms[self._first_geom_of(bi)]["rgba"][:3])
            self._labels.draw_at(lines, accent,
                                 screen_w, screen_h, scr[0], 0.20, anchor="center")

    def _first_geom_of(self, body_idx):
        for gi, g in enumerate(self.geoms):
            if g["body"] == body_idx:
                return gi
        return 0

    def _draw_contact_legend(self, screen_w, screen_h):
        """Right-side legend: each body's color -> geom type + role, its collider, and the joint
        linking it to its parent. Role text prefers a body's own declared header 'role' string; for a
        clip that declares no roles at all, falls back to a name-keyed hint for the built-in gallery's
        kinematic chain (base -> thigh -> shank+foot). Every other field (joint, collider, geom type)
        already comes straight from the generic .dnrec body/geom entries."""
        bodies = self.clip.bodies
        legacy_role = {"base": "torso / free base", "thigh": "upper leg link",
                       "shank": "lower leg + foot"}
        rows = []  # (lines, accent)
        for bi, body in enumerate(bodies):
            jt = body.get("joint", "?")
            parent = body.get("parent", -1)
            pname = bodies[parent]["name"] if parent >= 0 else "world"
            for g in body.get("geoms", []):
                col = tuple(g.get("rgba", [0.8, 0.8, 0.85, 1])[:3])
                coll = g.get("collider", "")
                coll_txt = ("collider: sphere-plane" if coll == "sphere"
                            else "collider: capsule(2-sphere)" if coll == "sphere2"
                            else "no collider")
                what = g["type"]
                rr = body.get("role", legacy_role.get(body["name"], ""))
                l1 = f"{body['name']}: {what}" + (f"  ({rr})" if rr else "")
                l2 = f"joint to {pname}: {jt}   |   {coll_txt}"
                rows.append(([l1, l2], col))
        # stack rows down the right edge
        top = 0.96
        for lines, accent in rows:
            self._labels.draw_at(lines, accent, screen_w, screen_h,
                                 0.985, top, anchor="right")
            top -= 0.085

    # --- helpers ---------------------------------------------------------
    def _body_pose(self, frame, bi):
        p = self.poses[frame, bi, 0:3]
        q = self.poses[frame, bi, 3:7]
        return p, q

    def _geom_model(self, frame, gi):
        g = self.geoms[gi]
        bp, bq = self._body_pose(frame, g["body"])
        # world = body_pose ∘ local_geom ; then scale the unit mesh
        wq = M.quat_mul(bq, g["local_quat"])
        wp = bp + M.quat_rotate(bq, g["local_pos"])
        return M.trs(wp, wq, g["scale"]), wq, wp

    # --- main draw -------------------------------------------------------
    def _shadow_pass(self, frame: int):
        """Render the scene depth from the light into the shadow map. The caller's
        framebuffer is restored afterwards."""
        ctx = self.ctx
        prev_fbo = ctx.fbo                       # caller's (MSAA) target to restore
        self.shadow_fbo.use()
        ctx.clear(depth=1.0)
        ctx.enable(ctx.DEPTH_TEST)
        # Front-face cull during the depth pass: shadow depth is taken from the
        # geom's BACK faces (away from the light), which pushes self-shadow acne to
        # the unlit side and largely removes it on the lit side (peter-panning is
        # negligible here vs. the bias). Restored to default after.
        ctx.enable(ctx.CULL_FACE)
        ctx.cull_face = "back"
        self.depth_prog["u_light_vp"].value = _mat_gl(self.light_vp)
        for gi in range(len(self.geoms)):
            if not self._geom_visible(gi):
                continue
            model, _, _ = self._geom_model(frame, gi)
            self.depth_prog["u_model"].value = _mat_gl(model)
            self.geoms[gi]["mesh"].render_depth()
        ctx.disable(ctx.CULL_FACE)
        prev_fbo.use()

    def set_skybox(self, rgb1, rgb2):
        """The backdrop as a vertical gradient from rgb1 (top) to rgb2 (the horizon); equal colours give a flat one."""
        sky = tuple(tuple(float(x) for x in c) for c in (rgb1, rgb2))
        assert all(len(c) == 3 and all(0.0 <= x <= 1.0 for x in c) for c in sky), sky
        self.skybox = sky
        self.studio_backdrop = False

    def _ground_fade(self):
        """The colour the ground dissolves into, before the tonemap (LIT_FS applies 1 - exp(-1.35 c)), so it lands on the horizon's."""
        if self.studio_backdrop:
            return STUDIO_BG_BOT                              # the studio look's own value
        top = 1.0 - np.exp(-1.35 * FADE_MAX)
        return tuple(float(-np.log(1.0 - min(x, top)) / 1.35) for x in self.skybox[1])

    def _draw_background(self):
        """A fullscreen gradient quad behind everything (depth test + write off)."""
        ctx = self.ctx
        ctx.disable(ctx.DEPTH_TEST)
        ctx.depth_mask = False
        self.bg_prog["u_top"].value = self.skybox[0]
        self.bg_prog["u_bot"].value = self.skybox[1]
        self.bg_prog["u_studio"].value = 1.0 if self.studio_backdrop else 0.0
        self._bg_vao.render()
        ctx.depth_mask = True
        ctx.enable(ctx.DEPTH_TEST)

    def render(self, frame: int, view: np.ndarray, proj: np.ndarray, eye: np.ndarray):
        ctx = self.ctx
        vp = proj @ view
        if self.paper:   # the key light follows the camera, so it holds in every view; it casts the shadows
            key = PAPER_KEY[0] * view[0, :3] + PAPER_KEY[1] * np.array([0.0, 0.0, 1.0]) + PAPER_KEY[2] * view[2, :3]
            self.light_dir = (key / np.linalg.norm(key)).astype(np.float32)
            self.light_vp = self._build_light_vp()

        # PASS 1: fill the shadow map from the light's POV (skipped if disabled).
        if self.show_shadow:
            self._shadow_pass(frame)

        # the backdrop first (covers the clear colour), then the lit scene on top
        self._draw_background()

        # PASS 2: lit scene. Bind the shadow map + shared light uniforms once.
        # Bound unconditionally so the sampler always has a valid texture unit even
        # when shadows are off (then u_recv_shadow=0 so it is simply never sampled).
        ctx.enable(ctx.DEPTH_TEST)
        self.shadow_tex.use(location=self._shadow_unit)
        self.lit_prog["u_light_dir"].value = tuple(self.light_dir)
        self.lit_prog["u_eye"].value = tuple(eye)
        self.lit_prog["u_light_vp"].value = _mat_gl(self.light_vp)
        self.lit_prog["u_shadow"].value = self._shadow_unit
        self.lit_prog["u_shadow_texel"].value = 1.0 / float(self.shadow_size)
        self.lit_prog["u_mvp"].value = _mat_gl(vp)
        self.lit_prog["u_alpha"].value = 1.0
        self.lit_prog["u_bg"].value = self._ground_fade()         # ground fades into the backdrop horizon

        # ground (a lit receiver: flat-shaded with grid, sampling the shadow map)
        if self.ground is not None:
            gm = np.eye(4, dtype=np.float32)
            gm[2, 3] = self.ground_z
            self.lit_prog["u_model"].value = _mat_gl(gm)
            self.lit_prog["u_normal_mat"].value = (1, 0, 0, 0, 1, 0, 0, 0, 1)
            self.lit_prog["u_color"].value = tuple(self.ground_rgba[:3])
            self.lit_prog["u_ambient"].value = 0.62   # brighter ground so shadows read
            self.lit_prog["u_spec"].value = 0.0
            self.lit_prog["u_grid"].value = 1
            self.lit_prog["u_grid_step"].value = 0.25
            self.lit_prog["u_recv_shadow"].value = 1 if self.show_shadow else 0
            self.ground.render()
            self.lit_prog["u_grid"].value = 0

        # lit geoms (cast AND receive: a body in another's shadow darkens correctly). Two passes:
        # OPAQUE first, then TRANSLUCENT (rgba alpha<1) with alpha-blending + depth-write OFF.
        self.lit_prog["u_ambient"].value = self.ambient
        self.lit_prog["u_spec"].value = 0.25
        self.lit_prog["u_recv_shadow"].value = 1 if self.show_shadow else 0

        def _draw_geom(gi):
            model, _, _ = self._geom_model(frame, gi)
            nm = np.linalg.inv(model[:3, :3]).T
            self.lit_prog["u_model"].value = _mat_gl(model)
            self.lit_prog["u_normal_mat"].value = tuple(nm.T.astype("f4").reshape(-1))
            self.lit_prog["u_color"].value = tuple(self.geoms[gi]["rgba"][:3])
            self.geoms[gi]["mesh"].render()

        alpha = [float(self.geoms[gi]["rgba"][3]) if len(self.geoms[gi]["rgba"]) > 3 else 1.0
                 for gi in range(len(self.geoms))]
        for gi in range(len(self.geoms)):
            if not self._geom_visible(gi):
                continue
            if alpha[gi] >= 0.999:
                _draw_geom(gi)
        if _OPT.get("DN_GEOM_DEBUG"):
            from collections import Counter
            drawn = Counter(self.geoms[gi]["group"] for gi in range(len(self.geoms))
                            if self._geom_visible(gi) and alpha[gi] >= 0.999)
            print(f"[GEOM] opaque drawn by group {dict(drawn)}", flush=True)
        trans = [gi for gi in range(len(self.geoms)) if self._geom_visible(gi) and alpha[gi] < 0.999]
        if trans:
            ctx.enable(ctx.BLEND)
            ctx.blend_func = ctx.SRC_ALPHA, ctx.ONE_MINUS_SRC_ALPHA
            ctx.depth_mask = False
            # CULL BACK FACES. Every translucent geom here is a CLOSED shell (collider capsules and
            # spheres; the bone meshes are opaque and went out in the pass above), so its far side is
            # never wanted -- and without culling each shell blends TWICE. That doubling is what made
            # `rgba alpha 0.35` behave like an opaque paint: the thigh region carries four overlapping
            # self-collision capsules, so 8 layers at 0.35 leave 1 - 0.65^8 = 3% of what is behind them.
            # Culled it is 4 layers, and with the alpha now at 0.12 the muscles read through at 60%.
            ctx.enable(ctx.CULL_FACE)
            ctx.cull_face = "back"
            for gi in trans:
                self.lit_prog["u_alpha"].value = alpha[gi]
                _draw_geom(gi)
            self.lit_prog["u_alpha"].value = 1.0
            ctx.disable(ctx.CULL_FACE)
            ctx.depth_mask = True
            ctx.disable(ctx.BLEND)

        if self.show_footsteps:
            self._draw_footsteps(frame, vp)

        # overlays do not sample the shadow map (thin markers; keep them crisp).
        self.lit_prog["u_recv_shadow"].value = 0
        if self.muscle_mode != "off":
            if self.mtu_poly is not None and self.mtu_poly.shape[1] > 0:
                self._draw_mtu_poly(frame, vp, eye, self.muscle_mode)
            elif self.mtu_path is not None and self.mtu_path.shape[1] > 0:
                self._draw_mtu_line(frame, vp, eye, self.muscle_mode)
        if self.show_contact and self.contact is not None:
            self._draw_contact_arrow(frame, vp, eye)
        if self.show_trail and self.com is not None:
            self._draw_trail(frame, vp, eye)

    # --- overlay draws ---------------------------------------------------
    def _draw_footsteps(self, frame, vp):
        """The footstep plan as translucent spheres resting on the ground: the swing foot's target (p0) the strongest, the next one
        (p1) fainter, the last few swing targets fading out; left-foot targets cyan, right magenta (the map's colours). A
        provisional plan (before the first strike after a reset) is not drawn."""
        fs = self.footsteps
        if frame >= len(fs) or fs[frame, 5] > 0.5:
            return
        ctx = self.ctx
        r = 0.09
        z = self.ground_z + r * 0.35                                  # the sphere sits slightly sunk into the floor
        cyan, mag = (0.24, 0.86, 0.90), (0.92, 0.31, 0.86)
        left_stance = fs[frame, 6] > 0.5
        col_p0, col_p1 = (mag, cyan) if left_stance else (cyan, mag)   # the swing foot is the other one
        marks = [(fs[frame, 0:2], col_p0, 0.45), (fs[frame, 2:4], col_p1, 0.22)]
        past, last = [], None
        for k in range(frame, max(-1, frame - 600), -1):                # the previous swing targets, newest first
            if fs[k, 5] > 0.5:
                break
            if last is None or float(np.abs(fs[k, 0:2] - last).max()) > 1e-4:
                if last is not None:
                    past.append((fs[k, 0:2], mag if fs[k, 6] > 0.5 else cyan))
                last = fs[k, 0:2]
            if len(past) >= 4:
                break
        marks += [(p, c, 0.10 * (1.0 - 0.2 * i)) for i, (p, c) in enumerate(past)]
        self.lit_prog["u_mvp"].value = _mat_gl(vp)
        self.lit_prog["u_recv_shadow"].value = 0
        ctx.enable(ctx.BLEND)
        ctx.blend_func = ctx.SRC_ALPHA, ctx.ONE_MINUS_SRC_ALPHA
        ctx.depth_mask = False
        ctx.enable(ctx.CULL_FACE)
        ctx.cull_face = "back"
        for xy, col, a in reversed(marks):                             # far (faint) first, the current target last
            model = M.trs(np.array([xy[0], xy[1], z], np.float32), np.array([1, 0, 0, 0], np.float32),
                          np.array([r, r, r], np.float32))
            nm = np.linalg.inv(model[:3, :3]).T
            self.lit_prog["u_model"].value = _mat_gl(model)
            self.lit_prog["u_normal_mat"].value = tuple(nm.T.astype("f4").reshape(-1))
            self.lit_prog["u_color"].value = col
            self.lit_prog["u_alpha"].value = a
            self.trail_sphere.render()
        self.lit_prog["u_alpha"].value = 1.0
        ctx.disable(ctx.CULL_FACE)
        ctx.depth_mask = True
        ctx.disable(ctx.BLEND)

    def _draw_contact_arrow(self, frame, vp, eye):
        # one arrow per contact entry (count may be >1, e.g. multibody scene).
        self.lit_prog["u_mvp"].value = _mat_gl(vp)
        self.lit_prog["u_alpha"].value = 1.0
        self.lit_prog["u_spec"].value = 0.25
        n_contacts = self.contact.shape[1]
        for ci in range(n_contacts):
            c = self.contact[frame, ci]
            witness = c[0:3]
            force = c[3:6]
            fmag = float(np.linalg.norm(force))
            if fmag < 1e-3 or float(c[5]) < CONTACT_NORMAL_MIN_N:   # skip degenerate + sub-floor (swing) arrows
                continue
            # length: log-compressed so an impact spike and the settled weight are
            # both legible; thin constant-world-radius shaft.
            length = 0.10 + 0.10 * np.log1p(fmag / 80.0)
            length = float(min(length, 0.45))
            model = self._align_z_to(force, witness, length, radius_scale=0.10)
            nm = np.linalg.inv(model[:3, :3]).T
            self.lit_prog["u_model"].value = _mat_gl(model)
            self.lit_prog["u_normal_mat"].value = tuple(nm.T.astype("f4").reshape(-1))
            self.lit_prog["u_color"].value = (1.0, 0.85, 0.1)
            self.arrow.render()

    def _muscle_split(self, frame, mi):
        """Per-muscle geometry inputs shared by both render modes: the world via-point polyline, its
        segment lengths + total length, activation A, and the belly arc-length band [belly_lo, belly_hi]
        (= l_ce mapped onto the drawn path). Returns None for a degenerate muscle to skip."""
        row = self.mtu_poly[frame, mi]
        npts = int(round(float(row[0])))
        if npts < 2:
            return None
        pts = np.array([row[1 + s * 3: 4 + s * 3] for s in range(npts)], np.float64)
        seglen = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
        L_poly = float(seglen.sum())
        if L_poly < 1e-6:
            return None
        assert self.activation is not None, (
            ".dnrec has mtu_poly but no activation channel; regenerate it via rl_env_render.muscle_channels")
        A = float(self.activation[frame, mi, 0])
        rad_vol = float(self.activation[frame, mi, 1])       # V/pi (m^3)
        l_mtu_r = float(self.activation[frame, mi, 2])
        l_ce_r = float(self.activation[frame, mi, 3])
        assert l_mtu_r > 1e-6, f"invalid l_mtu={l_mtu_r:g} for muscle {mi}; cannot render MTU split"
        assert l_ce_r > 1e-6, f"invalid l_ce={l_ce_r:g} for muscle {mi}; cannot render MTU split"
        if rad_vol > 1e-12:
            assert rad_vol < MTU_LEGACY_RADVOL_MAX, (
                f"muscle {mi}: activation slot-1 = {rad_vol:.3e} is a length, not the volumetric "
                f"coefficient V/pi (m^3) from the current rl_env_render.muscle_channels; regenerate this .dnrec.")
        s_scale = L_poly / l_mtu_r
        l_se = max(l_mtu_r - l_ce_r, 0.0)
        belly_lo = 0.5 * l_se * s_scale
        belly_hi = belly_lo + min(l_ce_r, l_mtu_r) * s_scale
        return dict(pts=pts, seglen=seglen, A=A, rad_vol=rad_vol, l_mtu_r=l_mtu_r, l_ce_r=l_ce_r,
                    belly_lo=belly_lo, belly_hi=belly_hi, belly_col=np.array(_mtu_activation_color(A)))

    def _draw_mtu_poly(self, frame, vp, eye, mode):
        """Draw the muscles. Mode "mtu" = smooth fusiform swept tubes (volume-conserving flattened belly)
        rendered by the muscle/fascicle shader; "capsule" = the older chunky capsule chain. The mtu tube
        geometry is BATCHED into one buffer and CACHED per (pose, bundle, aspect): a camera-only move
        just re-draws (world-space geometry is camera independent), so only a POSE change rebuilds."""
        self.muscle_prog["u_mvp"].value = _mat_gl(vp)
        self.muscle_prog["u_normal_mat"].value = (1, 0, 0, 0, 1, 0, 0, 0, 1)
        self.muscle_prog["u_light_dir"].value = tuple(self.light_dir)
        self.muscle_prog["u_eye"].value = tuple(eye)
        self.muscle_prog["u_fascicle_n"].value = float(self.fascicle_n)
        self.muscle_prog["u_fascicle_strength"].value = float(self.fascicle_strength)
        assert mode in ("mtu", "capsule"), mode
        if mode == "capsule":
            self._draw_mtu_capsule_mode(frame, vp)
            return
        key = (int(frame), int(self.muscle_bundle), round(float(self.muscle_aspect), 4))
        if key != self._mtu_cache_key:
            self._build_mtu_batch(frame)
            self._mtu_cache_key = key
        if self._mtu_nidx > 0 and self._mtu_vao is not None:
            self._mtu_vao.render()

    def _draw_mtu_capsule_mode(self, frame, vp):
        """Older plain-capsule look: per-muscle base radius ~sqrt(Fmax) (= sqrt(rad_vol/l_ce)), clipped to
        the original 2.5-12mm calibration, belly swelling with activation, series tendon a touch thinner."""
        tendon_col = np.array([0.94, 0.94, 0.92])
        for mi in range(self.mtu_poly.shape[1]):
            m = self._muscle_split(frame, mi)
            if m is None:
                continue
            base = float(np.sqrt(m["rad_vol"] / m["l_ce_r"])) if m["rad_vol"] > 1e-12 else 0.006
            base = float(np.clip(base, 0.0025, 0.012))
            self._draw_mtu_capsules(m["pts"], m["seglen"], vp, m["belly_lo"], m["belly_hi"],
                                    base * (1.0 + 0.6 * m["A"]), base * 0.55, m["belly_col"], tendon_col)

    def _mtu_belly_radii(self, m):
        """Volume-conserving belly + series-tendon radius for the fusiform tube (mtu mode)."""
        rad_vol, l_ce_r, l_mtu_r, A = m["rad_vol"], m["l_ce_r"], m["l_mtu_r"], m["A"]
        if rad_vol > 1e-12:
            belly_r = float(np.sqrt(rad_vol / l_ce_r)) * (1.0 + 0.12 * A)   # isovolumetric + small active bulge
            tendon_r = MTU_TENDON_R_FRAC * float(np.sqrt(rad_vol / l_mtu_r))
            belly_r = float(np.clip(belly_r, MTU_BELLY_R_MIN, MTU_BELLY_R_MAX))
            # the free tendon end must read clearly THINNER than the belly -> cap at 0.4*belly_r (a
            # voluminous muscle whose raw tendon_r would otherwise saturate near the belly ends fat).
            tendon_r = float(np.clip(tendon_r, 0.0015, 0.4 * belly_r))
        else:
            belly_r, tendon_r = 0.017 + 0.014 * A, 0.007
        belly_r = min(belly_r, 0.25 * max(m["belly_hi"] - m["belly_lo"], 1e-6))  # spindle cap (no round beads)
        return belly_r, tendon_r

    def _build_mtu_batch(self, frame):
        """Build ALL muscle tubes for this pose into ONE interleaved vertex buffer + index buffer and
        upload once (instead of a VBO/VAO per muscle per frame -- the CPU-bound cost). Rebuilt only on a
        pose/param change (see the cache in _draw_mtu_poly)."""
        tendon_col = np.array([0.94, 0.94, 0.92])
        center = self.poses[frame, :, :2].mean(axis=0)       # subject horizontal centre (for radial flatten)
        V, N, U, T, C, F = [], [], [], [], [], []
        voff = 0
        for mi in range(self.mtu_poly.shape[1]):
            m = self._muscle_split(frame, mi)
            if m is None:
                continue
            belly_r, tendon_r = self._mtu_belly_radii(m)
            skew = 0.36 + 0.28 * ((np.sin(mi * 12.9898) * 43758.5453) % 1.0)   # per-muscle asymmetric belly
            centerline, arc = self._resample_centerline(m["pts"], m["seglen"])
            radii, colors = self._tube_profile(arc, m["belly_lo"], m["belly_hi"], belly_r, tendon_r,
                                               m["belly_col"], tendon_col, skew=skew)
            rods = (self._bundle_centerlines(centerline, radii, int(self.muscle_bundle))
                    if self.muscle_bundle > 1 else [(centerline, radii, self.muscle_aspect)])
            for cl, rr, asp in rods:
                v, n, uv, t, col, f = self._tube_arrays(cl, rr, colors, asp, center=center)
                V.append(v); N.append(n); U.append(uv); T.append(t); C.append(col); F.append(f + voff)
                voff += len(v)
        if self._mtu_vao is not None:
            self._mtu_vao.release(); self._mtu_vbo.release(); self._mtu_ibo.release()
            self._mtu_vao = self._mtu_vbo = self._mtu_ibo = None
        if not V:
            self._mtu_nidx = 0
            return
        inter = np.hstack([np.concatenate(V), np.concatenate(N), np.concatenate(U),
                           np.concatenate(T), np.concatenate(C)]).astype("f4")
        idx = np.concatenate(F).astype("i4")
        self._mtu_vbo = self.ctx.buffer(inter.tobytes())
        self._mtu_ibo = self.ctx.buffer(idx.tobytes())
        self._mtu_vao = self.ctx.vertex_array(
            self.muscle_prog,
            [(self._mtu_vbo, "3f 3f 2f 3f 3f", "in_pos", "in_normal", "in_uv", "in_tangent", "in_color")],
            self._mtu_ibo)
        self._mtu_nidx = len(idx)

    def _draw_mtu_capsules(self, pts, seglen, vp, belly_lo, belly_hi, belly_r, tendon_r,
                           belly_col, tendon_col):
        """Older muscle style: draw the via-point polyline as a chain of CAPSULES (lit_prog), split by
        arc-length into belly (thick, activation-red) vs tendon (thin, pale) at [belly_lo, belly_hi].
        Kept as the `capsule` render mode alongside the smooth fusiform tube."""
        self.lit_prog["u_mvp"].value = _mat_gl(vp)
        self.lit_prog["u_alpha"].value = 1.0
        self.lit_prog["u_spec"].value = 0.25
        self.lit_prog["u_recv_shadow"].value = 0
        bcol, tcol = tuple(belly_col), tuple(tendon_col)
        acc = 0.0
        for s in range(len(pts) - 1):
            ln = float(seglen[s])
            if ln < 1e-6:
                continue
            a, b = pts[s], pts[s + 1]
            seg_lo, seg_hi = acc, acc + ln
            acc = seg_hi
            cuts = [c for c in (belly_lo, belly_hi) if seg_lo < c < seg_hi]
            bounds = [seg_lo] + sorted(cuts) + [seg_hi]
            for k in range(len(bounds) - 1):
                pa = a + (b - a) * ((bounds[k] - seg_lo) / ln)
                pb = a + (b - a) * ((bounds[k + 1] - seg_lo) / ln)
                mid = 0.5 * (bounds[k] + bounds[k + 1])
                if belly_lo <= mid <= belly_hi:
                    self._draw_capsule_seg(pa, pb, belly_r, bcol)
                else:
                    self._draw_capsule_seg(pa, pb, tendon_r, tcol)

    def _resample_centerline(self, pts, seglen, target=0.010, smooth_iters=12):
        """Densify the via-point polyline to ~`target` m spacing and Laplacian-smooth the interior so the
        swept tube rounds the via-point kinks into a natural muscle belly (no visible per-segment beads).
        Returns (points (K,3), arc (K,)) with arc = arc-length along the ORIGINAL polyline so the
        belly/tendon split maps onto the smoothed centerline unchanged."""
        P, S, acc = [], [], 0.0
        for s in range(len(pts) - 1):
            a, b, ln = pts[s], pts[s + 1], float(seglen[s])
            k = max(1, int(np.ceil(ln / target)))
            for t in range(k):
                f = t / k
                P.append(a + (b - a) * f)
                S.append(acc + ln * f)
            acc += ln
        P.append(pts[-1])
        S.append(acc)
        P = np.asarray(P, np.float64)
        for _ in range(smooth_iters):                          # rounds the sharp via-point corners
            Q = P.copy()
            Q[1:-1] = 0.5 * P[1:-1] + 0.25 * P[:-2] + 0.25 * P[2:]
            P = Q
        return P, np.asarray(S, np.float64)

    def _tube_profile(self, S, belly_lo, belly_hi, belly_r, tendon_r, belly_col, tendon_col, skew=0.5):
        """Per-centerline-point radius + colour along the arc-length S. The WHOLE muscle-tendon unit is ONE
        smooth fusiform SPINDLE: thin (tendon_r) at the free tendon ends, swelling to the peak belly_r at the
        belly centre, tapering gradually across the tendons (Scheepers 1997; Wilhelms & Van Gelder 1997). So
        the tendon is thick where it meets the belly and taper to a THIN free end -- no thin-string-with-a-lump
        (the tendon thickens toward the belly) and no blunt fat termination (the ends taper to tendon_r).
        `skew` in (0,1) biases the belly PEAK proximal/distal. Radius and colour are DECOUPLED: the RADIUS is
        the isovolumetric spindle (peak == belly_r keeps volume readable), while the fibre(red)/tendon(white)
        COLOUR is a separate l_ce-band split, so the red length still reads l_ce."""
        S = np.asarray(S, np.float64)
        L = float(S[-1]) if S.size else 0.0
        band = max(belly_hi - belly_lo, 1e-6)
        sk = min(max(skew, 0.15), 0.85)
        c = belly_lo + sk * band                           # belly peak location along the arc

        def _smoother(x):                                  # C2 smootherstep, flat slope at BOTH ends
            x = np.clip(x, 0.0, 1.0)
            return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)

        # single spindle: rise over [0,c], fall over [c,L]; the product peaks (==1) at c and -> 0 at the ends,
        # so R == belly_r at the belly centre (volume) and tapers smoothly to tendon_r at both free ends.
        prox = _smoother(S / c) if c > 1e-9 else np.ones_like(S)
        dist = _smoother((L - S) / (L - c)) if (L - c) > 1e-9 else np.ones_like(S)
        R = tendon_r + (belly_r - tendon_r) * (prox * dist)

        # colour: fibre(belly_col) over the l_ce band, tendon(tendon_col) elsewhere, with a short smooth
        # transition centred on each junction (half-max == l_ce boundary). Independent of the radius spindle.
        def _ss(e0, e1, x):
            tt = np.clip((x - e0) / max(e1 - e0, 1e-9), 0.0, 1.0)
            return tt * tt * (3.0 - 2.0 * tt)
        tw = float(np.clip(0.04 * band, 0.003, 0.010))     # colour-transition half-width [m]
        w = _ss(belly_lo - tw, belly_lo + tw, S) * (1.0 - _ss(belly_hi - tw, belly_hi + tw, S))
        C = tendon_col[None, :] + (belly_col - tendon_col)[None, :] * w[:, None]
        return R, C

    def _tube_arrays(self, centerline, radii, colors, aspect=1.0, seg=14, center=None):
        """Build one swept tube's (verts, normals, uv, tangents, per-vertex colour, faces) for the
        BATCH. `aspect`>1 = flattened elliptical belly; when `center` (subject horizontal centre) is given,
        the flatten is ORIENTED so the thin axis points radially outward from the body's vertical axis
        (the muscle hugs the limb). Colour is per centerline point, repeated to every ring vertex."""
        radial = None
        if center is not None and abs(aspect - 1.0) > 1e-6:
            radial = centerline.copy()
            radial[:, 0] -= center[0]
            radial[:, 1] -= center[1]
            radial[:, 2] = 0.0                              # outward in the horizontal (limb-wrapping) plane
        verts, norms, uv, tang, faces = M.swept_tube(centerline, radii, seg=seg, aspect=aspect, radial=radial)
        row = seg + 1
        col = np.repeat(colors.astype(np.float32), row, axis=0)
        n_caps = verts.shape[0] - len(centerline) * row              # 0 or 2 cap-centre vertices
        if n_caps > 0:
            col = np.vstack([col, np.stack([colors[0], colors[-1]])[:n_caps].astype(np.float32)])
        return verts, norms, uv, tang, col, faces

    def _bundle_centerlines(self, centerline, radii, K):
        """VIPER-style muscle BUNDLE: fill the belly cross-section with K thinner sub-rods (a centre rod +
        a ring of K-1) offset in the parallel-transport frame. Sub-rod radius = R/sqrt(K) (K rods keep ~the
        same total cross-section area/volume); the ring offset = R - r_sub tapers with R so the bundle
        converges at the tendon ends. Returns a list of (sub_centerline, sub_radii, aspect=1.0)."""
        T, Nrm = M.parallel_frames(centerline)
        Bin = np.cross(T, Nrm)
        R = np.asarray(radii, np.float64)
        sub_r = np.clip(R / np.sqrt(float(K)), 0.0015, None)
        offsets = [(0.0, 0.0)] + [(np.cos(2 * np.pi * k / (K - 1)), np.sin(2 * np.pi * k / (K - 1)))
                                  for k in range(K - 1)]
        rods = []
        for ox, oy in offsets:
            mag = np.maximum(R - sub_r, 0.0) * float(np.hypot(ox, oy))    # 0 for centre rod, tapers on ring
            rods.append((centerline + (Nrm * ox + Bin * oy) * mag[:, None], sub_r, 1.0))
        return rods

    def _draw_mtu_line(self, frame, vp, eye, mode):
        """Draw the muscle-tendon unit as a belly/tendon split (diffneusim-main
        convention, src/diffneusim/mtu_render.py): a straight origin->insertion path
        split along its length into proximal tendon + muscle belly + distal tendon.
        Belly = fiber length l_ce (thick, activation-colored pale->red); the two
        tendons = series-elastic length l_se = l_mtu - l_ce, split 50/50 (thin,
        near-white). All lengths come from the engine (activation channel)."""
        if self.mtu_path is None:
            return
        assert mode in ("mtu", "capsule"), mode          # both draw the belly/tendon split as capsules
        self.lit_prog["u_mvp"].value = _mat_gl(vp)
        for mi in range(self.mtu_path.shape[1]):   # one MTU per channel item (1 or N muscles)
            org = self.mtu_path[frame, mi, 0:3]
            ins = self.mtu_path[frame, mi, 3:6]
            A = float(self.activation[frame, mi, 0]) if self.activation is not None else 0.5
            d = ins - org
            L = float(np.linalg.norm(d))
            if L < 1e-5:
                continue
            u = d / L
            tendon_r = 0.008
            belly_r = 0.018 + 0.018 * A      # belly swells with activation
            belly_col = _mtu_activation_color(A)
            tendon_col = (0.94, 0.94, 0.92)  # near-white series tendon
            assert self.activation is not None, (
                ".dnrec has mtu_path but no activation channel; regenerate it via rl_env_render.muscle_channels")
            l_mtu = float(self.activation[frame, mi, 2])
            l_ce = float(self.activation[frame, mi, 3])
            assert l_mtu > 1e-5, (
                f"invalid l_mtu={l_mtu:g} for MTU {mi}; cannot render MTU split")
            assert l_ce > 1e-6, (
                f"invalid l_ce={l_ce:g} for MTU {mi}; refusing to render an accidental tendon-only MTU. "
                "Fix the .dnrec producer (rl_env_render.muscle_channels).")
            # belly occupies l_ce of the path, centered; tendons take the rest 50/50.
            l_se = max(l_mtu - l_ce, 0.0)
            belly_len = float(np.clip(l_ce, 0.0, l_mtu))
            prox = 0.5 * l_se
            # map along-path distances (in MTU-length units) onto the drawn segment of
            # world length L (path is straight here, so world == path scaling 1:1).
            s = L / l_mtu  # world-per-mtu-length
            p0 = org
            p1 = org + u * (prox * s)
            p2 = org + u * ((prox + belly_len) * s)
            p3 = ins
            if prox * s > 1e-4:
                self._draw_capsule_seg(p0, p1, tendon_r, tendon_col)
            if belly_len * s > 1e-4:
                self._draw_capsule_seg(p1, p2, belly_r, belly_col)
            if prox * s > 1e-4:
                self._draw_capsule_seg(p2, p3, tendon_r, tendon_col)

    def _draw_polyline(self, pts, radius, color):
        for i in range(len(pts) - 1):
            if float(np.linalg.norm(pts[i + 1] - pts[i])) < 1e-6:
                continue
            self._draw_capsule_seg(pts[i], pts[i + 1], radius, color)

    def _draw_capsule_seg(self, a, b, radius, color):
        """Draw a CAPSULE spanning world points a->b at the given radius: a
        capless cylinder for the shaft + a hemisphere-grade sphere cap at each
        end (rounded ends, matching the bone capsules)."""
        col = tuple(color)
        # shaft (capless cylinder scaled [r, r, |b-a|])
        model = self._capsule_between(a, b, radius)
        nm = np.linalg.inv(model[:3, :3]).T
        self.lit_prog["u_model"].value = _mat_gl(model)
        self.lit_prog["u_normal_mat"].value = tuple(nm.T.astype("f4").reshape(-1))
        self.lit_prog["u_color"].value = col
        self.mtu_cyl.render()
        # rounded end caps (unit spheres scaled by radius)
        sscale = np.array([radius, radius, radius], dtype=np.float32)
        ident = np.array([1, 0, 0, 0], dtype=np.float32)
        for end in (a, b):
            cm = M.trs(end.astype(np.float32), ident, sscale)
            cnm = np.linalg.inv(cm[:3, :3]).T
            self.lit_prog["u_model"].value = _mat_gl(cm)
            self.lit_prog["u_normal_mat"].value = tuple(cnm.T.astype("f4").reshape(-1))
            self.lit_prog["u_color"].value = col
            self.trail_sphere.render()

    def _draw_trail(self, frame, vp, eye):
        # small spheres along the COM track, faded by recency. Two sources: a live-sim progressively
        # accumulates `_trail_pts` (frame is pinned at 0, so the com channel can't provide history);
        # playback reads the past track straight from the com channel up to the current frame.
        if self._trail_pts:
            pts = list(self._trail_pts)
        elif self.com is not None:
            n_back = 60
            step = max(1, frame // n_back) if frame > 0 else 1
            pts = [self.com[fi, 0] for fi in range(0, frame + 1, step)]
        else:
            return
        self.lit_prog["u_mvp"].value = _mat_gl(vp)
        s = 0.02
        for k, p in enumerate(pts):
            model = M.trs(np.asarray(p, np.float32), np.array([1, 0, 0, 0], dtype=np.float32),
                          np.array([s, s, s], dtype=np.float32))
            nm = np.linalg.inv(model[:3, :3]).T
            recency = (k + 1) / max(1, len(pts))
            col = (0.2 + 0.6 * recency, 0.9 * recency, 0.3 + 0.5 * recency)
            self.lit_prog["u_model"].value = _mat_gl(model)
            self.lit_prog["u_normal_mat"].value = tuple(nm.T.astype("f4").reshape(-1))
            self.lit_prog["u_color"].value = col
            self.trail_sphere.render()

    # --- geometry helpers for overlays -----------------------------------
    def _align_z_to(self, vec, origin, length, radius_scale=1.0):
        """Model matrix orienting a +z unit-arrow to `vec`, placed at `origin`,
        scaled to `length` along the arrow and radius_scale across."""
        v = vec / (np.linalg.norm(vec) + 1e-9)
        q = _quat_from_to(np.array([0, 0, 1.0]), v)
        scale = np.array([radius_scale, radius_scale, length], dtype=np.float32)
        return M.trs(origin.astype(np.float32), q, scale)

    def _capsule_between(self, a, b, radius):
        """Model matrix for the unit capsule (radius 1, half_len 0.5, along z)
        stretched/oriented to span a->b with the given world radius."""
        d = b - a
        L = np.linalg.norm(d) + 1e-9
        q = _quat_from_to(np.array([0, 0, 1.0]), d / L)
        mid = 0.5 * (a + b)
        # unit capsule spans z in [-0.5-1, 0.5+1] (hemispheres add radius). We want
        # the cylindrical part length = L; scale z by L (caps then stick out by
        # radius*scale_z which is fine visually for a thin muscle line).
        scale = np.array([radius, radius, L], dtype=np.float32)
        return M.trs(mid.astype(np.float32), q, scale)


def _mtu_activation_color(value: float):
    """Muscle-belly activation colormap: LIGHT PINK (a=0) -> DEEP RED (a=1).

    The old map ran [0.85,0.24,0.22] -> [0.87,0.07,0.08] -- two nearly identical reds, so activation was
    invisible (every belly read as the same red regardless of a). This spans a wide, perceptually clear
    pink->crimson ramp so a is legible at a glance. The low endpoint is a clear PINK (green/blue well
    below red), NOT the pale cream near-white ([0.94,0.94,0.92]) that used to be confusable with the
    tendon colour -- so a belly always reads as muscle, and activation drives the pink->red saturation."""
    value = float(np.clip(value, 0.0, 1.0))
    low = np.array([1.00, 0.80, 0.82])   # light pink  (a=0)  -- clearly muscle, not tendon
    high = np.array([0.60, 0.00, 0.02])  # deep red    (a=1)
    c = low + value * (high - low)
    return (float(c[0]), float(c[1]), float(c[2]))


def _quat_from_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest-arc quaternion [w,x,y,z] rotating unit a -> unit b."""
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    d = float(np.dot(a, b))
    if d > 0.999999:
        return np.array([1, 0, 0, 0], dtype=np.float32)
    if d < -0.999999:
        # 180 deg: pick any orthogonal axis
        axis = np.cross(a, np.array([1.0, 0, 0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, np.array([0, 1.0, 0]))
        axis /= np.linalg.norm(axis)
        return np.array([0.0, axis[0], axis[1], axis[2]], dtype=np.float32)
    axis = np.cross(a, b)
    w = 1.0 + d
    q = np.array([w, axis[0], axis[1], axis[2]], dtype=np.float32)
    return q / np.linalg.norm(q)
