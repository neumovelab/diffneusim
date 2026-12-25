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

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from diffneusim.options import OPTIONS as _OPT
import pathlib
from typing import Callable, Optional, Sequence, Union

import numpy as np

from diffneusim.viz.dnrec import DnRec
from diffneusim.viz.dnrec_io import CONTACT_RGB
from diffneusim.viz import batch as B
from diffneusim.viz.batch import pose_at
from diffneusim.viz import bones, clothes, places, props, realistic
from diffneusim.viz import meshes as M
from diffneusim.viz.markers import (
    MARKER_TYPES, MATERIALS, SceneMarker, RingMarker, ArrowMarker, TrailMarker, SphereMarker, TriangleMarker, BoxMarker, CylinderMarker, ConeMarker, LineSetMarker, QuadMarker,
    marker_models, spheres, along, shafts, z_rot_quat,
)
from diffneusim.viz.looks import LOOKS as RENDER_LOOKS, SKINS as SKIN_MODES, look_name
from diffneusim.viz.hud import TextHUD, LabelAtlas, AxisGizmo, SCENE_CAPTIONS, JOINT_DOF, live_lines, MapHUD, task_lines

# Muscle render modes (the G-key cycle). "mtu" = smooth fusiform swept tube (belly/tendon split);
# "capsule" = the older plain capsule-chain MTU split (chunkier). Both split the path by l_ce.
MUSCLE_RENDER_MODES = ("off", "mtu", "capsule")

# The backdrop is the record's skybox, MuJoCo's <texture type="skybox" builtin="gradient" rgb1=".." rgb2=".."/>: a vertical gradient from
# rgb1 (top) to rgb2 (the horizon, which the ground dissolves into). RenderOptions.background replaces it with one flat colour. A record
# without a "skybox" header gets the look's own: white (the default look) or, with the look "studio", the dark studio gradient.
STUDIO_BG_TOP = (0.045, 0.050, 0.065)
STUDIO_BG_BOT = (0.140, 0.150, 0.180)
# The look, a render option (RenderOptions.look, Scene(look=...)): "academic" (the default, for figures: a white page, a light floor grid,
# soft shadows), "studio" (the dark backdrop and its lighting) or "realistic" (physically based light in one of places.PLACES: realistic.py).
ACADEMIC_BACKGROUND = (0.985, 0.985, 0.985)   # near white: the ground, faded, lands on the same value, so no horizon line shows
ACADEMIC_FLOOR = (3.0, 3.0, 3.0)       # above 1, so the tonemap takes the lit floor to near white and its grid and shadows to light grey
RECORD_FLOOR = (0.42, 0.43, 0.48)   # the floor colour a record gets when its writer names none (dnrec_io); another colour is kept
FADE_MAX = 3.0                      # the ground's fade colour before the tonemap is capped here: white maps to about 0.98
ACADEMIC_AMBIENT = 0.32
ACADEMIC_BODY_FILL = 0.20
ACADEMIC_MUSCLE_FILL = 0.15
ACADEMIC_KEY = (-0.50, 0.70, 0.60)     # the key light in (camera right, world up, toward the camera)
MODEL_BONE = (0.90, 0.87, 0.80)     # the bone meshes' own colour in a record
ACADEMIC_BONE = (0.78, 0.68, 0.52)     # a tan, darker and warmer than the pale muscles, so bones separate from them; a mesh with any other colour keeps it
ACADEMIC_CREASE = 0.55                 # depth darkening between overlapping parts, renderer._Crease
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
uniform vec2  u_grid_center;  // world XY centre of the ground grid fade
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
        float r = length(v_world.xy - u_grid_center);
        vec2 g = abs(fract(v_world.xy / u_grid_step - 0.5) - 0.5) / fwidth(v_world.xy / u_grid_step);
        float line = min(g.x, g.y);
        float grid = (1.0 - min(line, 1.0)) * (1.0 - smoothstep(1.5, 6.0, r));  // grid only near the subject
        col = mix(col, vec3(0.34, 0.34, 0.40), 0.5 * grid);
        col = mix(col, u_bg, smoothstep(2.0, 9.5, r));       // floor dissolves into the backdrop
    }
    f_color = vec4(tonemap(col), u_alpha);
}
"""

# The same surface for a batch (batch.RigidBatch): one draw call renders many geoms, and the vertex shader reads the model matrix, normal
# matrix and colour of its geom from a float texture. gl_InstanceID selects the row when one mesh is drawn many times.
GEOM_GLSL = B.TABLE_GLSL + """
uniform sampler2D u_geoms;    // one row per geom: the model matrix's 4 columns, the normal matrix's 3 columns, the colour (alpha < 0: hidden)
in int in_geom;
vec4 geom_texel(int k) { return table_cell(u_geoms, in_geom + gl_InstanceID, k); }
mat4 geom_model() { return mat4(geom_texel(0), geom_texel(1), geom_texel(2), geom_texel(3)); }
mat3 geom_normal() { return mat3(geom_texel(4).xyz, geom_texel(5).xyz, geom_texel(6).xyz); }
vec4 geom_rgba() { return geom_texel(7); }
const vec4 NOWHERE = vec4(2.0, 2.0, 2.0, 1.0);   // outside the clip volume: a geom with all its vertices here is not drawn
"""

LIT_BATCH_VS = """
#version 330
uniform mat4 u_mvp;
uniform mat4 u_light_vp;
uniform int u_opaque;         // 1 = the opaque geoms only (the translucent ones are drawn after them, one by one)
in vec3 in_pos;
in vec3 in_normal;
out vec3 v_world;
out vec3 v_normal;
out vec4 v_light_pos;
flat out vec4 v_rgba;
""" + GEOM_GLSL + """
void main() {
    v_rgba = geom_rgba();
    vec4 wp = geom_model() * vec4(in_pos, 1.0);
    v_world = wp.xyz;
    v_normal = normalize(geom_normal() * in_normal);
    v_light_pos = u_light_vp * wp;
    gl_Position = v_rgba.a < 0.0 || (u_opaque == 1 && v_rgba.a < 0.999) ? NOWHERE : u_mvp * wp;
}
"""

# Depth-only pass: render the scene from the light to fill the shadow map. No
# fragment work needed: depth is written automatically.
DEPTH_BATCH_VS = """
#version 330
uniform mat4 u_light_vp;
in vec3 in_pos;
""" + GEOM_GLSL + """
void main() { gl_Position = geom_rgba().a < 0.0 ? NOWHERE : u_light_vp * geom_model() * vec4(in_pos, 1.0); }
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

TEX_VS = """
#version 330
uniform mat4 u_mvp;
uniform mat4 u_model;
in vec3 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = u_mvp * u_model * vec4(in_pos, 1.0);
}
"""

TEX_FS = """
#version 330
uniform sampler2D u_tex;
uniform float u_alpha;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec3 c = texture(u_tex, v_uv).rgb;
    f_color = vec4(c, u_alpha);
}
"""

# Muscle pass: swept tubes (batch.TubeBatch) carrying a fibre parametrisation. The fragment shader
# draws PROGRAMMATIC muscle fascicles -- longitudinal bundle striations (a periodic function of the
# around-coordinate uv.x, so the bands run along the fibre) with per-band amplitude + a slow length
# wave for organic variation -- and a Kajiya-Kay anisotropic highlight keyed on the fibre tangent, the
# wet fibrous sheen that reads as real muscle. No texture assets: everything is computed in-shader, so
# it is identical on Mac/Windows. (CPU/software raster falls back to the flat lit path; see the docs.)
MUSCLE_VS = """
#version 330
uniform mat4 u_mvp;
out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_tangent;
out vec3 v_color;
""" + B.TUBE_GLSL + """
void main() {
    Tube t = tube_vertex();
    v_world = t.pos;
    v_normal = t.normal;
    v_tangent = t.tangent;
    v_uv = t.uv;
    v_color = t.color;
    gl_Position = t.ok ? u_mvp * vec4(t.pos, 1.0) : vec4(2.0, 2.0, 2.0, 1.0);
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

# The academic look's shaders (ACADEMIC_LIT_FS, ACADEMIC_MUSCLE_FS); the studio look keeps LIT_FS and MUSCLE_FS.
# A white page shows every view a reader may get, so one key light follows the camera (Scene.render), above it and to its left, and casts the shadows:
# form reads from shading in every view. A low ambient and a small headlight fill keep the dark side from black. On muscles every term scales the base
# colour by one neutral factor and the view-dependent red back-scatter and pink rim are off, so hue depends on activation alone and shadow only darkens it.
# Bodies only (u_spec > 0): the ground keeps its own shading.
def _swap(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)

ACADEMIC_LIT_FS = _swap(LIT_FS, "    vec3 col = u_color * (ambTint * u_ambient + (1.0 - u_ambient) * diff * vis)\n",
               "    float body = step(0.01, u_spec);\n"
               "    vec3 amb = mix(vec3(0.82), mix(ambTint, vec3(1.0), 0.75), body);\n"
               "    float fill = body * ACADEMIC_BODY_FILL * (0.25 + 0.75 * max(dot(N, V), 0.0));\n"
               "    vec3 col = u_color * (amb * u_ambient + (1.0 - u_ambient) * diff * vis + fill)\n".replace("ACADEMIC_BODY_FILL", f"{ACADEMIC_BODY_FILL:.3f}"))
ACADEMIC_LIT_FS = _swap(ACADEMIC_LIT_FS, "col = mix(col, vec3(0.34, 0.34, 0.40), 0.5 * grid);", "col = mix(col, vec3(0.36), 0.5 * grid);")
ACADEMIC_LIT_FS = _swap(ACADEMIC_LIT_FS, "             + u_color * fres * 0.22 * step(0.01, u_spec);   // rim on bodies (u_spec>0), not the ground\n",
               "             ;\n    col *= 1.0 - body * 0.45 * pow(1.0 - max(dot(N, V), 0.0), 1.8);   // edges darken, so each bone stands out from what lies behind it\n")
ACADEMIC_MUSCLE_FS = _swap(MUSCLE_FS, "    vec3 amb = mix(vec3(0.44, 0.24, 0.22), vec3(0.60, 0.50, 0.50), 0.5 + 0.5 * N.z);\n",
                  "    vec3 amb = vec3(mix(0.40, 0.48, 0.5 + 0.5 * N.z));\n")
ACADEMIC_MUSCLE_FS = _swap(ACADEMIC_MUSCLE_FS, "    vec3 col = base * (amb + 0.90 * wrap) + sss + vec3(sheen) + rim;\n",
                  "    vec3 col = base * (amb + 0.80 * clamp((dot(N, L) + 0.2) / 1.2, 0.0, 1.0) + ACADEMIC_MUSCLE_FILL * max(dot(N, V), 0.0) + 0.30 * fres) + vec3(sheen);\n".replace("ACADEMIC_MUSCLE_FILL", f"{ACADEMIC_MUSCLE_FILL:.3f}"))


def _batch_fs(src):
    """A lit fragment shader with the colour and alpha of the geom instead of uniforms (LIT_BATCH_VS)."""
    src = _swap(src, "uniform vec3 u_color;", "flat in vec4 v_rgba;\n#define u_color v_rgba.rgb")
    return _swap(src, "uniform float u_alpha;", "#define u_alpha v_rgba.a")


class _Mesh:
    """An uploaded GPU mesh (vbo/ibo) reusable across many draws."""
    def __init__(self, ctx, prog, verts, normals, idx, lit=True):
        self.ctx = ctx
        self.lit = lit
        if lit:
            inter = np.hstack([verts, normals]).astype("f4")
            self.vbo = ctx.buffer(inter.tobytes())
            self.ibo = ctx.buffer(idx.astype("i4").tobytes())
            self.vao = ctx.vertex_array(
                prog, [(self.vbo, "3f 3f", "in_pos", "in_normal")], self.ibo)
        else:
            self.vbo = ctx.buffer(verts.astype("f4").tobytes())
            self.ibo = ctx.buffer(idx.astype("i4").tobytes())
            self.vao = ctx.vertex_array(
                prog, [(self.vbo, "3f", "in_pos")], self.ibo)

    def render(self):
        self.vao.render()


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


@dataclass(frozen=True)
class ExtraClip:
    """Additional recorded body drawn in the same Scene (MuJoCo mjvScene multi-model analogue)."""
    clip: Union[DnRec, str, pathlib.Path]
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw: float = 0.0
    tint: Optional[tuple[float, float, float]] = None
    muscle: str = "auto"
    geom_groups: Optional[Sequence[int]] = None
    frame_offset: int = 0


def recorded_groups(clip: DnRec) -> set:
    """The geom groups that a record's header lists as shown, or all that its bodies have."""
    groups = clip.header.get("geom_groups_default")
    if groups is None:
        groups = {g.get("group", 0) for b in clip.bodies for g in b.get("geoms", [])} or {0}
    return {int(g) for g in groups}


def _validate_tint(tint: Optional[Sequence[float]]) -> Optional[np.ndarray]:
    if tint is None:
        return None
    arr = np.asarray(tint, dtype=np.float32)
    assert arr.shape == (3,) and np.all(np.isfinite(arr)) and np.all((arr >= 0.0) & (arr <= 1.0)), (
        f"tint must be 3 floats in [0, 1], got {tint!r}"
    )
    return arr


def _z_rot_mat(yaw: float) -> np.ndarray:
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


@lru_cache(maxsize=1024)
def _geom_mesh(kind: str, source, finish: str = "", unit: float = 1.0) -> tuple:
    """((vertices, normals, faces), scale) of a mesh file (`source`: its path; its numbers times `unit` are metres) or a primitive (its size). `finish`:
    "" as it is, "smooth" with smooth normals, "bone" with a smooth surface. Kept: the same body is often drawn again, in another look or as an extra clip."""
    mesh, scale = (M.load_stl(source), None) if kind == "mesh" else M.build_geom_mesh(kind, source)
    if finish and kind == "mesh":
        mesh = (bones.rounded(mesh[0], mesh[2], 0.004 / unit) if finish == "bone" else None) or M.smooth_normals(*mesh)
    for a in mesh:
        a.flags.writeable = False
    return mesh, scale


class _Rig:
    """The geoms of one recorded body as arrays, and the batch that draws them."""

    def __init__(self, ctx, geoms: list[dict], meshes: list[tuple], progs: dict):
        self.geoms = geoms
        col = lambda key, n: np.array([g[key] for g in geoms], dtype=np.float32).reshape(-1, n)
        self.body = np.array([g["body"] for g in geoms], dtype=int)
        self.group = np.array([g["group"] for g in geoms], dtype=int)
        self.reach = np.array([g["reach"] for g in geoms], dtype=np.float64)
        self.local_pos, self.local_quat, self.scale = col("local_pos", 3), col("local_quat", 4), col("scale", 3)
        self.kind = np.array([MATERIALS.index(g["material"]) for g in geoms], dtype=np.float32)
        self.edge = np.array([props.edges(g["scale"]) if g["type"] == "box" else 0.0 for g in geoms], dtype=np.float32)
        self.ball = np.array([-1.0 if g["type"] == "sphere" else 0.0 for g in geoms], dtype=np.float32)       # for ground.RIGID_TREAD_VS
        self.bone = np.array([g["bone"] for g in geoms], dtype=bool)
        self.free = np.array([g["free"] for g in geoms], dtype=bool)          # a free object's (DnRec.figure)
        self.terrain = np.array([g["terrain"] for g in geoms], dtype=bool)    # a terrain floor's box, fixed to the world
        bodies = self.body[self.bone]                                         # a record's figure is made of bones; what has none beside it is a thing: a ball, a box
        self.thing = self.free | (~np.isin(self.body, bodies) & np.array([not g["collider"] for g in geoms], dtype=bool) & (len(bodies) > 0))
        self.at = np.zeros((len(geoms), 3))                                   # where `pose` has put the geoms last
        self.covered = np.zeros(len(geoms), dtype=bool)                       # bones inside a person's skin (Scene.set_skin),
        self.side = np.zeros(len(geoms), dtype=int)                           # and on which side of the body they lie: 1 left, -1 right, 0 across the middle
        self.batch = B.RigidBatch(ctx, meshes, progs) if geoms else None
        self.colour = np.array([tuple(g["rgba"]) + (1.0,) * (4 - len(g["rgba"])) for g in geoms], dtype=np.float32).reshape(-1, 4)
        self.rows = list(self.colour)
        for g, row in zip(geoms, self.rows):
            g["rgba"] = row                                                   # a caller may change the colours in Scene.geoms: in place, or see `rgba`
        self.loaded = b""                                                     # the table that `pose` wrote last
        self.ctx, self.meshes, self.rough, self._anatomy = ctx, meshes, None, None

    def anatomy(self, clip: DnRec, poly: np.ndarray, act: np.ndarray, poses: np.ndarray, style: B.MuscleStyle) -> bones.Anatomy:
        """How the muscles of this record lie on the bones, found once, in its first pose."""
        if self._anatomy is None:
            turned = lambda g, x: x.astype(float) @ B.quat_to_mat3(g["local_quat"].astype(float)).T
            self._anatomy = bones.Anatomy(clip.header.get("model"), [(g["body"], turned(g, m[0] * g["scale"]) + g["local_pos"], turned(g, m[1] / g["scale"]))
                                                                     for g, m in zip(self.geoms, self.meshes) if g["bone"]], poly[0], act.mean(axis=0), poses[0], style)
        return self._anatomy

    def thin(self, cell: float) -> None:
        """Make `rough`: the geoms once more with far fewer triangles, drawn with the table of `batch`. Vertices closer than `cell` [m] become one."""
        if self.rough is None and self.geoms:
            wide = [np.ptp(m[0], axis=0) for m in self.meshes]
            cells = [np.minimum(cell / np.maximum(np.abs(s), 1e-9), np.maximum(w.min(), 1e-9) / 4) for s, w in zip(self.scale, wide)]
            self.rough = B.RigidBatch(self.ctx, [M.thinned(*m, c) for m, c in zip(self.meshes, cells)], {})

    def rgba(self, tint) -> np.ndarray:
        for row, g in zip(self.rows, self.geoms):
            if g["rgba"] is not row:                                          # another colour in its place
                row[:] = 1.0
                row[:len(g["rgba"])] = g["rgba"]
        c = self.colour.copy()
        if tint is not None:
            c[:, :3] *= tint
        return c

    def pose(self, body_pose: np.ndarray, visible: np.ndarray, tint, place=None) -> np.ndarray:
        """Load one pose (B, 7) into the batch; `place` = (rotation matrix, its quaternion, offset) moves the body. Returns the colours."""
        p, q = body_pose[self.body, 0:3], body_pose[self.body, 3:7]
        if place is not None:
            rot_m, rot_q, offset = place
            p, q = offset + p @ rot_m.T, B.quat_mul(np.broadcast_to(rot_q, q.shape), q)
        rgba = self.rgba(tint)
        shown = rgba.copy()
        shown[~visible, 3] = -1.0
        models = B.geom_models(p, q, self.local_pos, self.local_quat, self.scale)
        self.at = models[:, :3, 3].astype(np.float64)
        table = B.geom_table(models, shown, self.kind, self.edge)
        table[:, 6, 3] = self.ball
        self.batch.update(table)
        self.loaded = table.tobytes()
        return rgba


class Scene:
    """Owns GPU resources for one `.dnrec` clip; render(frame, view, proj) draws it."""

    def __init__(self, ctx, clip: DnRec, light_dir=(0.4, 0.5, 0.85),
                 shadow_size=2048, look="academic", place="studio", subframes=1):
        look = look_name(look)
        assert look in RENDER_LOOKS, f"look {look!r}: one of {RENDER_LOOKS}"
        self.look = look
        self.academic = look == "academic"   # the academic look (the default): white page, key light at the camera, tan bones
        self.ctx = ctx
        self.clip = clip
        self.realistic = None             # what draws the realistic look, made last
        self.light_dir = np.array(light_dir, dtype=np.float32)
        self.light_dir /= np.linalg.norm(self.light_dir)
        self.ambient = ACADEMIC_AMBIENT if self.academic else 0.35

        self.lit_prog = ctx.program(vertex_shader=LIT_VS, fragment_shader=ACADEMIC_LIT_FS if self.academic else LIT_FS)
        self.batch_prog = ctx.program(vertex_shader=LIT_BATCH_VS, fragment_shader=_batch_fs(ACADEMIC_LIT_FS if self.academic else LIT_FS))
        self.depth_batch_prog = ctx.program(vertex_shader=DEPTH_BATCH_VS, fragment_shader=DEPTH_FS)
        self.muscle_prog = ctx.program(vertex_shader=MUSCLE_VS, fragment_shader=ACADEMIC_MUSCLE_FS if self.academic else MUSCLE_FS)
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
        self.muscle_aspect = 1.6 if look == "realistic" else 1.0       # width over thickness of a muscle's cross-section; the area stays the same.
        #                                In the older looks the thin side faces away from the body's middle, in the realistic one away from the bone.
        self.muscle_style = B.MuscleStyle(merge=(0.32, 0.010, 0.070), lead=0.25, tendon=0.28, thin=0.0012, tip=6.0, slender=10.0, stout=3.4) if look == "realistic" else B.MuscleStyle()
        # The muscles of a pose are one array of cross-sections (batch.muscle_rings), CACHED: rebuilt only when the pose or a parameter
        # changes (key below), so a camera-only move just re-draws (the geometry is world-space, camera independent).
        self._tubes = B.TubeBatch(ctx, {"lit": self.muscle_prog})
        self._mtu_cache_key = None
        self._motion: dict = {}                      # what muscle_motion keeps from one picture to the next
        self.muscle_mask: Optional[np.ndarray] = None   # (M,) bool: the primary clip's muscles to draw; None = all. Call mark_muscle_dirty() after a change
        self.geom_mask: Optional[np.ndarray] = None     # (G,) bool: which of `geoms` to draw, of the groups that are on; None = all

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
        self._geom_unit = 3                       # texture unit of a batch's geom table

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
        self.enabled_geom_groups = recorded_groups(clip)
        if _OPT.get("DN_GEOM_DEBUG"):
            from collections import Counter
            c = Counter(int(g.get("group", 0)) for b in clip.bodies for g in b.get("geoms", []))
            print(f"[GEOM] clip groups {dict(c)}  enabled {sorted(self.enabled_geom_groups)}", flush=True)
        assert all(g >= 0 for g in self.enabled_geom_groups), self.enabled_geom_groups

        # --- build per-geom meshes (one entry per (body, geom)) ----------
        # geoms: list of dict(body, scale, local_pos, local_quat, rgba, group), drawn in one call by their batch
        self._rig = self._build_clip_geoms(clip)
        self.geoms = self._rig.geoms
        self._tint: Optional[np.ndarray] = None
        self.skin = "off"                                                     # one of SKIN_MODES: set_skin
        self.clothes = None                                                   # a clothes.Track the dressed person wears: set_clothes
        self.skin_picture = None                                              # the path of a picture for its skin: set_skin_picture
        self.wipe, self.wipe_skin = None, "off"                               # frame -> the share of the picture, from the left, that shows another skin mode, and which: set_wipe
        self.glasses = True                                                   # the dressed person wears sunglasses
        self._extras: list[dict] = []

        sky = clip.header.get("skybox")
        if sky is not None:
            self.set_skybox(sky["rgb1"], sky["rgb2"])
        else:
            self.skybox = (ACADEMIC_BACKGROUND, ACADEMIC_BACKGROUND) if self.academic else (STUDIO_BG_TOP, STUDIO_BG_BOT)
            self.studio_backdrop = not self.academic

        # ground (a LIT geom so it receives shadows through the same shader path)
        self.ground = None
        self.ground_z = 0.0          # fallback used by the light-frustum fit
        self.ground_half = 1.0
        g = clip.ground
        if g is not None:
            self.ground_z = float(g["z"])
            self.ground_rgba = np.array(g.get("rgba", [0.5, 0.5, 0.55, 1]), dtype=np.float32)
            self.ground_half = float(g["half_extent"])
            if self.academic and np.allclose(self.ground_rgba[:3], RECORD_FLOOR, atol=1e-3):
                self.ground_rgba[:3] = ACADEMIC_FLOOR
            self.ground = _Mesh(ctx, self.lit_prog, *M.ground_quad(self.ground_half), lit=True)
            for gd in self.geoms:                       # a terrain build's boxes (rl_env_render terrain=): the floor's colour
                if gd["terrain"]:
                    gd["rgba"][:3] = self.ground_rgba[:3]

        # overlay meshes (built once)
        self.arrow = _Mesh(ctx, self.lit_prog, *M.arrow(), lit=True)
        self.trail_sphere = _Mesh(ctx, self.lit_prog, *M.unit_sphere(), lit=True)
        self._many = {name: B.RigidBatch(ctx, [mesh], {"lit": self.batch_prog}) for name, mesh in
                      (("sphere", M.unit_sphere()), ("cylinder", M.unit_cylinder()), ("arrow", M.arrow()))}   # one mesh drawn many times: _draw_many
        # MTU line uses a capless cylinder so its drawn extent equals exactly the
        # origin->insertion distance (capsule caps would overshoot when stretched).
        self.mtu_cyl = _Mesh(ctx, self.lit_prog, *M.unit_cylinder(), lit=True)
        self._marker_meshes = dict(sphere=self.trail_sphere, cylinder=self.mtu_cyl, arrow=self.arrow, triangle=_Mesh(ctx, self.lit_prog, *M.unit_triangle(), lit=True),
                                   box=_Mesh(ctx, self.lit_prog, *M.unit_box(), lit=True))
        self._ring_meshes: dict[float, _Mesh] = {}
        self._frustum_meshes: dict[float, _Mesh] = {}
        self.tex_prog = ctx.program(vertex_shader=TEX_VS, fragment_shader=TEX_FS)
        qv, quv, qidx = M.unit_quad()
        qinter = np.hstack([qv, quv]).astype("f4")
        self._quad_vbo = ctx.buffer(qinter.tobytes())
        self._quad_ibo = ctx.buffer(qidx.astype("i4").tobytes())
        self._quad_vao = ctx.vertex_array(
            self.tex_prog, [(self._quad_vbo, "3f 2f", "in_pos", "in_uv")], self._quad_ibo)
        self._tex_cache: OrderedDict[tuple, object] = OrderedDict()
        self._tex_cache_max: int = 16
        self.grid_center = (0.0, 0.0)

        # precompute pose + channels
        self.poses = clip.pose()                     # (B, 7)
        self._moves = clip.moves
        self.contact = clip.channel("contact")       # (1, 7) or None
        self.activation = clip.channel("activation") # (M, 4)=[A,radius,l_mtu,l_ce] or None
        self.mtu_path = clip.channel("mtu_path")     # (1, 6)=[org_xyz, ins_xyz] or None
        self.mtu_poly = clip.channel("mtu_poly")     # (M, 1+3*MAXPTS)=[npts, pts...] multi-site or None
        self.com = clip.channel("com")               # (1, 3) or None
        self._boxes: dict = {}                       # per body, what it shows and the box of its shadow casters at each frame (_swept_box)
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
        if look == "realistic":
            self.realistic = realistic.Realistic(self, places.get(place), subframes)

    def _build_clip_geoms(self, clip: DnRec) -> _Rig:
        geoms, meshes = [], []
        alone = all(b.get("free") for b in clip.bodies)                       # nothing but free objects: then they are what the picture is of (DnRec.figure)
        for bi, body in enumerate(clip.bodies):
            for g in body.get("geoms", []):
                if self.look == "realistic" and g["type"] == "sphere" and not {"group", "collider"} & set(g) and np.allclose(g.get("rgba", (0, 0, 0))[:3], CONTACT_RGB, atol=1e-3) \
                        and any(o["type"] == "mesh" for o in body["geoms"]):
                    g = dict(g, group=1, collider="sphere")               # a record without the flags: a ball of this colour on a bone is a contact ball
                group = int(g.get("group", 0))
                assert group >= 0, f"geom group must be non-negative, got {group}"
                bone = g["type"] == "mesh" and np.allclose(g.get("rgba", [0, 0, 0])[:3], MODEL_BONE, atol=1e-3)
                if g["type"] == "mesh":
                    scale = np.array(g.get("scale", [1.0, 1.0, 1.0]), dtype=np.float32)
                    finish = "" if self.look != "realistic" else "bone" if g.get("material", "bone" if bone else "") == "bone" else "smooth"
                    mesh_cpu, _ = _geom_mesh("mesh", str(_resolve_mesh_path(g["file"])), finish, float(np.abs(scale).mean()))
                else:
                    mesh_cpu, scale = _geom_mesh(g["type"], tuple(float(x) for x in g["size"]))
                meshes.append(mesh_cpu)
                reach = float(np.max(np.linalg.norm(mesh_cpu[0] * scale, axis=1)))
                material = g.get("material") or ("bone" if bone else "plastic")
                assert material in MATERIALS, f"body {body['name']!r}: material {material!r}: one of {', '.join(MATERIALS)}"
                geoms.append(dict(
                    body=bi, scale=scale, reach=reach, material=material,
                    group=group, collider=g.get("collider", ""), free=bool(body.get("free")) and not alone, terrain=bool(g.get("terrain")),
                    local_pos=np.array(g.get("pos", [0, 0, 0]), dtype=np.float32),
                    local_quat=np.array(g.get("quat", [1, 0, 0, 0]), dtype=np.float32),
                    rgba=np.array(g.get("rgba", [0.8, 0.8, 0.85, 1]), dtype=np.float32),
                    type=g["type"], points=mesh_cpu[0],
                    bone=bone,
                ))
                if self.academic and geoms[-1]["bone"]:
                    geoms[-1]["rgba"][:3] = ACADEMIC_BONE
        return _Rig(self.ctx, geoms, meshes, {"lit": self.batch_prog, "depth": self.depth_batch_prog})

    def set_tint(self, tint: Optional[Sequence[float]]) -> None:
        """Apply an RGB tint multiplier in [0, 1] to the primary clip's geoms and muscles (None clears it)."""
        self._tint = _validate_tint(tint)
        self.mark_muscle_dirty()

    def add_clip(self, extra: ExtraClip) -> None:
        """Add another recorded body to this Scene (shared shadow map, rigid offset/yaw, optional RGB tint)."""
        assert isinstance(extra, ExtraClip), f"expected ExtraClip, got {type(extra).__name__}"
        clip = extra.clip if isinstance(extra.clip, DnRec) else DnRec(str(extra.clip))
        off = np.asarray(extra.offset, dtype=np.float32)
        assert off.shape == (3,) and np.all(np.isfinite(off)), f"invalid offset {extra.offset!r}"
        yaw = float(extra.yaw)
        assert np.isfinite(yaw), f"invalid yaw {extra.yaw!r}"
        tint = _validate_tint(extra.tint)
        groups = recorded_groups(clip) if extra.geom_groups is None else {int(g) for g in extra.geom_groups}
        assert groups and all(g >= 0 for g in groups), groups
        mtu_poly = clip.channel("mtu_poly")
        mtu_path = clip.channel("mtu_path")
        has_m = ((mtu_poly is not None and mtu_poly.shape[1] > 0)
                 or (mtu_path is not None and mtu_path.shape[1] > 0))
        if extra.muscle == "auto":
            mmode = "mtu" if has_m else "off"
        else:
            assert extra.muscle in MUSCLE_RENDER_MODES, (extra.muscle, MUSCLE_RENDER_MODES)
            if extra.muscle != "off":
                assert has_m, f"muscle mode {extra.muscle!r} requested, but extra .dnrec has no mtu_poly/mtu_path channel"
            mmode = extra.muscle
        subj = dict(
            clip=clip,
            n_frames=int(clip.n_frames),
            poses=clip.pose(),
            moves=clip.moves,
            activation=clip.channel("activation"),
            mtu_poly=mtu_poly,
            mtu_path=mtu_path,
            rig=self._build_clip_geoms(clip),
            enabled_geom_groups=groups,
            muscle_mode=mmode,
            offset=off,
            yaw=yaw,
            rot_m=_z_rot_mat(yaw),
            rot_q=z_rot_quat(yaw),
            tint=tint,
            frame_offset=int(extra.frame_offset),
            tubes=B.TubeBatch(self.ctx, {"lit": self.muscle_prog}),
            _mtu_cache_key=None, _motion={},
        )
        self._extras.append(subj)
        if self.realistic is not None:
            self.realistic.add_rig(subj["rig"])
            self.realistic.add_tubes(subj["tubes"])
            self._dress()
        if hasattr(self, "light_vp"):
            self.light_vp = self._build_light_vp()

    def set_enabled_geom_groups(self, groups):
        groups = set(int(g) for g in groups)
        assert groups, "at least one geom group must be enabled"
        assert all(g >= 0 for g in groups), groups
        self.enabled_geom_groups = groups
        if hasattr(self, "light_vp"):
            self.light_vp = self._build_light_vp()

    def show_state_of(self, other: "Scene") -> None:
        """Show the poses, muscles and contacts that `other`, a scene of the same record, holds now: a live program writes its state into these arrays."""
        assert other.poses.shape == self.poses.shape, (other.poses.shape, self.poses.shape)
        for name in ("poses", "mtu_poly", "activation", "contact", "_trail_pts"):
            setattr(self, name, getattr(other, name))
        self.mark_muscle_dirty()
        self.light_vp = self._build_light_vp()

    def set_place(self, place: str) -> None:
        """Another place for the realistic look: a name in places.PLACES, or the path of a 360-degree photo. The bodies and what was switched stay."""
        assert self.realistic is not None, "places belong to the realistic look: look='realistic'"
        self.realistic = self.realistic.moved(places.get(place))

    def set_skin(self, mode: str) -> None:
        """Skin and clothes over the skeleton, in the realistic look (MuJoCo: mjVIS_SKIN). "off" | "human": a dressed person, bones and muscles hidden |
        "half": the side toward the camera stays open | "glass": a clear shell. Needs the record of a full-body model."""
        assert mode in SKIN_MODES, (mode, SKIN_MODES)
        assert mode == "off" or self.realistic is not None, "skin is drawn by the realistic look only: look='realistic'"
        assert mode != "half" or self.wipe is None, "skin 'half' is open on one side already: no wipe with it"
        self.skin = mode
        self._dress()

    def set_clothes(self, path) -> None:
        """Shirt and shorts of the clip's dressed person from a clothes file, solved beforehand for this record (tools/clothes). Before set_skin."""
        assert self.realistic is not None and not self.realistic.people, "solved clothes belong to the realistic look and are set before the skin"
        track, need = clothes.Track(path), (len(self.poses) - 1) * float(self.clip.dt)
        assert abs(track.seconds - need) < 1.5 * float(self.clip.dt), f"{path} lasts {track.seconds:.2f} s, the record {need:.2f} s: clothes are solved for one record"
        middle, at = self.poses[:, self.clip.figure, :3].mean(axis=1), np.arange(len(self.poses)) * float(self.clip.dt)
        off = np.linalg.norm(middle - np.stack([np.interp(at, np.arange(len(track.centre)) * track.dt, c) for c in track.centre.T], axis=1), axis=1).max()
        assert off < 0.7, f"{path} was solved for another record: its clothes are up to {off:.1f} m from this body"
        self.clothes, self._solved_poses = track, self.poses.copy()

    def set_skin_picture(self, path) -> None:
        """A picture of your own for the skin of the dressed persons, in the layout of MakeHuman's base mesh (tools/humanskin/skin_picture.py). Before set_skin."""
        assert self.realistic is not None and self.realistic.pictures is None, "a skin picture belongs to the realistic look and is set before the skin"
        self.skin_picture = str(path)

    def set_wipe(self, wipe, skin: str = "off") -> None:
        """Two skin modes in one picture, a thin upright line between them: `skin` left of the line, set_skin's right of it. `wipe`: where the line is, as a share of
        the picture's width; or two clip times [s], between which it runs across from the left; or a function frame -> share. None: the whole picture is set_skin's."""
        assert self.realistic is not None, "a wipe belongs to the realistic look: look='realistic'"
        assert wipe is None or skin in SKIN_MODES and skin != self.skin and "half" not in (skin, self.skin), \
            f"a wipe joins two of {[k for k in SKIN_MODES if k != 'half']}: skin {self.skin!r}, left of the line {skin!r}"
        self.wipe, self.wipe_skin = _wipe_of(wipe, float(self.clip.dt)), skin
        self._dress()

    def _dress(self) -> None:
        for mode in {self.skin, self.wipe_skin if self.wipe is not None else "off"} - {"off"}:
            self.realistic.dress(mode)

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

    def _shown(self, rig: _Rig, groups) -> np.ndarray:
        """Per geom: is its group switched on, and is it not a bone inside a dressed person, or inside the dressed half of one?"""
        shown = np.isin(rig.group, list(groups))
        return shown & ~rig.covered if self.skin == "human" else shown & (rig.side * self.realistic.cut >= 0) if self.skin == "half" else shown

    @contextmanager
    def without_terrain(self):
        """Draw without a terrain floor's boxes while this is open."""
        rig, group = self._rig, self._rig.group
        rig.group = np.where(rig.terrain, -1, group)
        yield
        rig.group = group

    def _visible(self) -> np.ndarray:
        shown = self._shown(self._rig, self.enabled_geom_groups)
        if self.geom_mask is None:
            return shown
        mask = np.asarray(self.geom_mask, dtype=bool)
        assert mask.shape == shown.shape, (mask.shape, shown.shape)
        return shown & mask

    # --- shadow-map light camera ----------------------------------------
    def _swept_box(self, slot, poses: np.ndarray, body: np.ndarray, reach: np.ndarray, subj: Optional[dict], floor: float, frame: int,
                   within: Optional[np.ndarray] = None) -> np.ndarray:
        """(2, 3) low and high corner of these geoms' balls over the whole clip, but for those deep under the floor, which cast nothing useful and would
        distort the fit, and those outside the box `within`; (1e9, -1e9) when none is left. The box of every frame is kept, and that of `frame` made anew: a
        live simulation writes its poses in place, also into the first frame of a longer clip."""
        rot, off = (None, None) if subj is None else (subj["rot_m"].astype(np.float64), subj["offset"].astype(np.float64))
        key = (floor, body.tobytes(), reach.tobytes(), None if subj is None else rot.tobytes() + off.tobytes(), None if within is None else within.tobytes())
        reach = reach[:, None]

        def boxes(first: int, last: int) -> np.ndarray:
            c = poses[first:last, body, 0:3].astype(np.float64)              # (T, geoms, 3) their bodies' origins
            if subj is not None:
                c = c @ rot.T + off
            near = c[:, :, 2:] > floor - (reach + 1.0)
            if within is not None:
                near &= ((c > within[0]) & (c < within[1])).all(axis=2, keepdims=True)
            return np.stack([np.where(near, c - reach, 1e9).min(axis=1), np.where(near, c + reach, -1e9).max(axis=1)], axis=1)
        kept = self._boxes.get(slot)
        if kept is None or kept[0] is not poses or kept[1] != key:
            kept = self._boxes[slot] = poses, key, np.concatenate([boxes(i, i + 256) for i in range(0, len(poses), 256)])       # a long record in parts
        else:
            kept[2][frame] = boxes(frame, frame + 1)[0]
        return np.stack([kept[2][:, 0].min(axis=0), kept[2][:, 1].max(axis=0)])

    def _caster_aabb(self, frame: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """World AABB of the shadow-casting region for the whole clip: every geom's
        swept position padded by its reach, but EXCLUDING geoms that fall far below
        the floor (the no-collider box/ellipsoid that honestly pass through), so a
        body plummeting to z=-16 doesn't blow the light frustum out, and free objects
        while they are away from the figure (a ball in flight). The lower face
        is pulled down to the ground plane so the ground surface is inside the box
        and receives the shadow."""
        floor = float(self.ground_z) if self.ground is not None else 0.0
        bodies = [(0, self.poses, self._rig, self._visible(), None, frame)]
        for i, s in enumerate(self._extras, 1):
            bodies.append((i, s["poses"], s["rig"], self._shown(s["rig"], s["enabled_geom_groups"]), s, self._extra_frame(s, frame)))
        box = []
        for i, poses, rig, vis, subj, f in bodies:
            room = None
            for part, mine in ((i, vis & ~rig.free & ~rig.terrain), ((i, "free"), vis & rig.free)):
                if mine.any():
                    box.append(self._swept_box(part, poses, rig.body[mine], rig.reach[mine], subj, floor, f, room))
                    room = box[-1] + [[-2.0], [2.0]]
        if not box or max(b[1, 0] for b in box) < min(b[0, 0] for b in box):                   # degenerate: keep all
            n = self.poses.shape[1]
            box = [self._swept_box("origins", self.poses, np.arange(n), np.ones(n), None, -np.inf, frame)]
        ter = self._visible() & self._rig.terrain
        if ter.any():                                                         # a terrain's boxes stand still: their own places, not their body's origin
            at, reach = self._rig.local_pos[ter].astype(np.float64), self._rig.reach[ter, None]
            box.append(np.stack([(at - reach).min(axis=0), (at + reach).max(axis=0)]))
        lo, hi = np.min([b[0] for b in box], axis=0), np.max([b[1] for b in box], axis=0)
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

    def _build_light_vp(self, frame: int = 0) -> np.ndarray:
        """Orthographic light view-projection covering `_caster_aabb`, aimed along
        -light_dir. Fit the ortho bounds to the AABB's 8 corners in light space so
        the shadow map packs the scene tightly (sharp shadows) without clipping."""
        lo, hi = self._caster_aabb(frame)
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
    def _extra_frame(self, subj: dict, frame: int) -> int:
        return int(np.clip(int(frame) + subj["frame_offset"], 0, subj["n_frames"] - 1))

    @staticmethod
    def _extra_time(subj: dict, t: float) -> float:
        return min(max(t + subj["frame_offset"], 0), subj["n_frames"] - 1)

    def pose_of(self, subj: Optional[dict], t: float) -> np.ndarray:
        """(B, 7) poses of the clip's bodies (None) or of an extra clip's at this frame, or between two."""
        if subj is None:
            return pose_at(self.poses, t, **self._moves)
        return pose_at(subj["poses"], self._extra_time(subj, t), **subj["moves"])

    def bodies_at(self, frame: float) -> list[tuple]:
        """(rig, body poses (B, 7), which geoms show, extra clip or None) of every body at this frame, or between two."""
        return [(self._rig, self.pose_of(None, frame), self._visible(), None)] + [
            (s["rig"], self.pose_of(s, frame), self._shown(s["rig"], s["enabled_geom_groups"]), s) for s in self._extras]

    def _pose_batches(self, bodies: list[tuple]) -> list[tuple]:
        """Load the poses of `bodies_at` into the batches; one (rig, colours, visible) per body that has geoms."""
        out = []
        for rig, pose, visible, subj in bodies:
            if rig.geoms:
                tint, place = (self._tint, None) if subj is None else (subj["tint"], (subj["rot_m"], subj["rot_q"], subj["offset"]))
                out.append((rig, rig.pose(pose, visible, tint, place), visible))
        return out

    # --- main draw -------------------------------------------------------
    def _shadow_pass(self, bodies: list[tuple]):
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
        self.depth_batch_prog["u_light_vp"].value = _mat_gl(self.light_vp)
        self.depth_batch_prog["u_geoms"].value = self._geom_unit
        for rig, _, _ in bodies:
            rig.batch.table.use(self._geom_unit)
            rig.batch.draw("depth")
        ctx.disable(ctx.CULL_FACE)
        prev_fbo.use()

    def set_skybox(self, rgb1, rgb2):
        """The backdrop as a vertical gradient from rgb1 (top) to rgb2 (the horizon); equal colours give a flat one. In the realistic look it hides the
        place's surroundings, whose light stays."""
        sky = tuple(tuple(float(x) for x in c) for c in (rgb1, rgb2))
        assert all(len(c) == 3 and all(0.0 <= x <= 1.0 for x in c) for c in sky), sky
        self.skybox = sky
        self.studio_backdrop = False
        if self.realistic is not None:
            self.realistic.show_backdrop(horizon=sky[1], zenith=sky[0])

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

    def render(self, frame: int, view: np.ndarray, proj: np.ndarray, eye: np.ndarray, markers: Optional[Sequence[SceneMarker]] = None):
        """Draw this frame into the framebuffer in use, with the caller's markers. The realistic look makes them things in the scene, but for arrows and trails;
        the other looks draw them over the picture (`draw_markers`)."""
        if self.realistic is not None:
            return self._render_realistic(frame, view, proj, eye, list(markers or ()))
        self._render_plain(frame, view, proj, eye)
        self.draw_markers(markers, view, proj)

    def _render_plain(self, frame: int, view: np.ndarray, proj: np.ndarray, eye: np.ndarray) -> None:
        ctx = self.ctx
        vp = proj @ view
        if self.academic:   # the key light follows the camera, so it holds in every view; it casts the shadows
            key = ACADEMIC_KEY[0] * view[0, :3] + ACADEMIC_KEY[1] * np.array([0.0, 0.0, 1.0]) + ACADEMIC_KEY[2] * view[2, :3]
            self.light_dir = (key / np.linalg.norm(key)).astype(np.float32)
            self.light_vp = self._build_light_vp(int(frame))

        # PASS 1: fill the shadow map from the light's POV (skipped if disabled).
        bodies = self._pose_batches(self.bodies_at(frame))
        if self.show_shadow:
            self._shadow_pass(bodies)

        # the backdrop first (covers the clear colour), then the lit scene on top
        self._draw_background()

        # PASS 2: lit scene. Bind the shadow map + shared light uniforms once.
        # Bound unconditionally so the sampler always has a valid texture unit even
        # when shadows are off (then u_recv_shadow=0 so it is simply never sampled).
        ctx.enable(ctx.DEPTH_TEST)
        self.shadow_tex.use(location=self._shadow_unit)
        for prog in (self.lit_prog, self.batch_prog):
            prog["u_light_dir"].value = tuple(self.light_dir)
            prog["u_eye"].value = tuple(eye)
            prog["u_light_vp"].value = _mat_gl(self.light_vp)
            prog["u_shadow"].value = self._shadow_unit
            prog["u_shadow_texel"].value = 1.0 / float(self.shadow_size)
            prog["u_mvp"].value = _mat_gl(vp)
        self.batch_prog["u_geoms"].value = self._geom_unit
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
            self.lit_prog["u_grid_center"].value = (float(self.grid_center[0]), float(self.grid_center[1]))
            self.lit_prog["u_recv_shadow"].value = 1 if self.show_shadow else 0
            self.ground.render()
            self.lit_prog["u_grid"].value = 0

        # lit geoms (cast AND receive: a body in another's shadow darkens correctly). Two passes:
        # OPAQUE first, then TRANSLUCENT (rgba alpha<1) with alpha-blending + depth-write OFF.
        for prog in (self.lit_prog, self.batch_prog):
            prog["u_ambient"].value = self.ambient
            prog["u_spec"].value = 0.25
            prog["u_recv_shadow"].value = 1 if self.show_shadow else 0
        self.batch_prog["u_opaque"].value = 1
        for rig, _, _ in bodies:
            rig.batch.table.use(self._geom_unit)
            rig.batch.draw("lit")
        if _OPT.get("DN_GEOM_DEBUG") and self.geoms:
            from collections import Counter
            _, rgba, visible = bodies[0]
            print(f"[GEOM] opaque drawn by group {dict(Counter(self._rig.group[visible & (rgba[:, 3] >= 0.999)].tolist()))}", flush=True)
        self._draw_translucent(bodies)

        # overlays do not sample the shadow map (thin markers; keep them crisp).
        self.lit_prog["u_recv_shadow"].value = 0
        self.batch_prog["u_recv_shadow"].value = 0
        self._draw_overlays(frame, vp, eye)

    def _draw_translucent(self, bodies: list[tuple]) -> None:
        ctx = self.ctx
        self.batch_prog["u_opaque"].value = 0
        trans = [(rig, int(gi)) for rig, rgba, visible in bodies for gi in np.flatnonzero(visible & (rgba[:, 3] < 0.999))]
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
            for rig, gi in trans:
                rig.batch.table.use(self._geom_unit)
                rig.batch.draw("lit", gi)
            ctx.disable(ctx.CULL_FACE)
            ctx.depth_mask = True
            ctx.disable(ctx.BLEND)

    def _draw_overlays(self, frame: int, vp, eye) -> None:
        if self.show_footsteps:
            self._draw_footsteps(frame, vp)
        self._draw_muscles(frame, vp, eye)
        if self.show_contact and self.contact is not None:
            self._draw_contact_arrows(frame)
        if self.show_trail and self.com is not None:
            self._draw_trail(frame)

    def _render_realistic(self, frame: int, view, proj, eye, markers: list) -> None:
        """The realistic picture, then the overlays (translucent geoms, capsule muscles, arrows, trails) with the studio look's plain shading."""
        for m in markers:
            if not isinstance(m, MARKER_TYPES):
                raise TypeError(f"unsupported scene marker type: {type(m).__name__}")
        notes = [m for m in markers if isinstance(m, (ArrowMarker, TrailMarker))]
        vp, outer, target = proj @ view, self.skin, self.ctx.fbo
        x, y, w, h = target.viewport
        cut = 0 if self.wipe is None else round(float(np.clip(self.wipe(frame), 0.0, 1.0)) * w)
        self.realistic.before(frame, eye)
        parts = []
        for skin, lo, hi in ((self.wipe_skin, 0, cut), (outer, cut, w)):
            if hi > lo:
                self.skin = skin
                parts.append((skin, lo, hi, [b for b in self._muscle_bodies(frame) if b["mode"] == "mtu" and b["poly"] is not None and b["poly"].shape[1] > 0]))
        self.skin, was = outer, target.scissor
        self.realistic.render(frame, view, proj, eye, parts, [m for m in markers if not isinstance(m, (ArrowMarker, TrailMarker))])
        for skin, lo, hi, _ in parts:
            self.skin = skin
            if len(parts) > 1:
                target.scissor = x + lo, y, hi - lo, h
                target.use()
            bodies = self._pose_batches(self.bodies_at(frame))
            for prog in (self.lit_prog, self.batch_prog):
                prog["u_light_dir"].value, prog["u_eye"].value, prog["u_mvp"].value = tuple(self.light_dir), tuple(eye), _mat_gl(vp)
                prog["u_ambient"].value, prog["u_spec"].value, prog["u_recv_shadow"].value = self.ambient, 0.25, 0
            self.batch_prog["u_geoms"].value = self._geom_unit
            self.lit_prog["u_alpha"].value, self.lit_prog["u_grid"].value = 1.0, 0
            self._draw_translucent(bodies)
            self._draw_overlays(frame, vp, eye)
            self.draw_markers(notes, view, proj)
            if self.realistic.veiled:
                self.realistic.veil(frame, view, proj, eye)
        self.skin = outer
        if len(parts) > 1:
            target.scissor = None if tuple(was) == (0, 0, target.width, target.height) else was
            target.use()
            wide = max(round(h / 400), 1)
            target.clear(1.0, 1.0, 1.0, 1.0, depth=0.0, viewport=(x + min(max(cut - wide // 2, 0), w - wide), y, wide, h))

    def _ring_mesh(self, inner_frac: float) -> _Mesh:
        key = round(float(np.clip(inner_frac, 0.01, 0.99)), 3)
        mesh = self._ring_meshes.get(key)
        if mesh is None:
            mesh = _Mesh(self.ctx, self.lit_prog, *M.unit_ring(inner_r=key), lit=True)
            self._ring_meshes[key] = mesh
        return mesh

    def _frustum_mesh(self, top_frac: float) -> _Mesh:
        key = round(float(max(0.0, top_frac)), 3)
        mesh = self._frustum_meshes.get(key)
        if mesh is None:
            mesh = _Mesh(self.ctx, self.lit_prog, *M.frustum(1.0, key), lit=True)
            self._frustum_meshes[key] = mesh
        return mesh

    def _quad_texture(self, image: np.ndarray):
        arr = np.ascontiguousarray(image, dtype=np.uint8)
        assert arr.ndim == 3 and arr.shape[2] == 3 and arr.shape[0] > 0 and arr.shape[1] > 0, arr.shape
        key = (arr.shape, hashlib.blake2b(arr.tobytes(), digest_size=8).digest())
        tex = self._tex_cache.get(key)
        if tex is not None:
            self._tex_cache.move_to_end(key)
            return tex
        tex = self.ctx.texture((arr.shape[1], arr.shape[0]), 3, arr.tobytes())
        tex.filter = (self.ctx.LINEAR, self.ctx.LINEAR)
        tex.repeat_x = False
        tex.repeat_y = False
        self._tex_cache[key] = tex
        while len(self._tex_cache) > self._tex_cache_max:
            _, evicted = self._tex_cache.popitem(last=False)
            evicted.release()
        return tex

    def draw_markers(self, markers: Optional[Sequence[SceneMarker]], view: np.ndarray, proj: np.ndarray) -> None:
        """Draw user 3D markers into the active framebuffer (MuJoCo mjvScene user-geom analogue), over the picture that is there, with plain shading in
        every look. Hand them to `render` instead to have them in the scene."""
        markers = list(markers or ())
        if not markers:
            return
        ctx = self.ctx
        vp = proj @ view
        self.lit_prog["u_mvp"].value = _mat_gl(vp)
        self.batch_prog["u_mvp"].value = _mat_gl(vp)
        self.lit_prog["u_grid"].value = 0

        def draw_one(m: SceneMarker) -> None:
            mesh, models = marker_models(m, self.ground_z)
            if len(models) == 0:
                return
            if isinstance(m, QuadMarker):
                self._quad_texture(m.image).use(location=2)
                self.tex_prog["u_mvp"].value = _mat_gl(vp)
                self.tex_prog["u_model"].value = _mat_gl(models[0])
                self.tex_prog["u_tex"].value = 2
                self.tex_prog["u_alpha"].value = float(m.alpha)
                self._quad_vao.render()
                return
            spec, ambient = next(light for kind, light in (((RingMarker, TriangleMarker, LineSetMarker), (0.0, 0.85)), ((ArrowMarker, TrailMarker), (0.15, 0.70)),
                                                           (SphereMarker, (0.25, self.ambient)), (BoxMarker, (0.15, 0.65)), ((CylinderMarker, ConeMarker), (0.20, 0.65)))
                                 if isinstance(m, kind))
            if isinstance(m, BoxMarker) and np.float32(m.size[2]) < 0.01:       # a line painted on the ground
                spec, ambient = 0.0, 0.85
            if isinstance(m, (TrailMarker, LineSetMarker)):
                k = np.arange(1, len(models) + 1) / len(models)
                self._draw_many(mesh[0], models, m.color[:3], float(m.alpha) * (0.2 + 0.8 * k) if getattr(m, "fade", False) else float(m.alpha), spec=spec, ambient=ambient)
                return
            self.lit_prog["u_recv_shadow"].value = 1 if getattr(m, "receive_shadow", False) and self.show_shadow else 0
            self.lit_prog["u_spec"].value = spec
            self.lit_prog["u_ambient"].value = ambient
            self.lit_prog["u_alpha"].value = float(m.alpha)
            self.lit_prog["u_model"].value = _mat_gl(models[0])
            self.lit_prog["u_normal_mat"].value = tuple(np.linalg.inv(models[0][:3, :3]).astype("f4").reshape(-1))
            self.lit_prog["u_color"].value = tuple(float(x) for x in m.color[:3])
            {"ring": self._ring_mesh, "cone": self._frustum_mesh}[mesh[0]](mesh[1]).render() if len(mesh) > 1 else self._marker_meshes[mesh[0]].render()

        for m in markers:
            if not isinstance(m, MARKER_TYPES):
                raise TypeError(f"unsupported scene marker type: {type(m).__name__}")
        sheer = lambda m: m.alpha < 0.999 or getattr(m, "fade", False)
        for m in markers:
            if not sheer(m):
                draw_one(m)
        trans = [m for m in markers if sheer(m)]
        if trans:
            ctx.enable(ctx.BLEND)
            ctx.blend_func = ctx.SRC_ALPHA, ctx.ONE_MINUS_SRC_ALPHA
            ctx.depth_mask = False
            for m in trans:
                draw_one(m)
            ctx.depth_mask = True
            ctx.disable(ctx.BLEND)
        self.lit_prog["u_alpha"].value = 1.0
        self.lit_prog["u_spec"].value = 0.25
        self.lit_prog["u_ambient"].value = self.ambient
        self.lit_prog["u_recv_shadow"].value = 0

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

    def _draw_many(self, mesh: str, models: np.ndarray, rgb, alpha=1.0, spec: float = 0.25, ambient: Optional[float] = None) -> None:
        """One unit mesh ("sphere", "cylinder", "arrow") drawn once per model matrix (N, 4, 4) in a single call; `rgb` and `alpha` per item or shared."""
        if len(models) == 0:
            return
        rgba = np.empty((len(models), 4), dtype=np.float32)
        rgba[:, :3], rgba[:, 3] = rgb, alpha
        many = self._many[mesh]
        many.update(B.geom_table(models, rgba))
        many.table.use(self._geom_unit)
        self.batch_prog["u_spec"].value = spec
        self.batch_prog["u_ambient"].value = self.ambient if ambient is None else ambient
        many.draw("lit", instances=len(models))

    def _draw_capsules(self, a, b, radius, rgb) -> None:
        """Capsules from a to b (N, 3): a shaft and a ball at each end."""
        if len(a) == 0:
            return
        self._draw_many("cylinder", shafts(a, b, radius), rgb)
        self._draw_many("sphere", spheres(np.concatenate([a, b]), np.concatenate([radius, radius])), np.concatenate([rgb, rgb]))

    def _draw_contact_arrows(self, frame: int) -> None:
        """One arrow per contact that carries weight. The length is log-compressed, so an impact spike and the settled weight are both legible."""
        c = self.contact[frame]
        fmag = np.linalg.norm(c[:, 3:6], axis=1)
        on = (fmag >= 1e-3) & (c[:, 5] >= CONTACT_NORMAL_MIN_N)        # no degenerate and no swing-phase arrows
        length = np.minimum(0.10 + 0.10 * np.log1p(fmag[on] / 80.0), 0.45)
        self._draw_many("arrow", along(c[on, 0:3], c[on, 3:6], 0.10, length), (1.0, 0.85, 0.1))

    def _muscle_bodies(self, frame: int) -> list[dict]:
        """The channels, placement and tint of every body whose muscles are shown, at this frame."""
        if self.skin == "human":
            return []
        out = [dict(mode=self.muscle_mode, poly=self.mtu_poly, path=self.mtu_path, act=self.activation, poses=self.poses, frame=int(frame),
                    tubes=self._tubes, tint=self._tint, mask=self.muscle_mask, rot=None, offset=None, owner=None, clip=self.clip, rig=self._rig)]
        for subj in self._extras:
            out.append(dict(mode=subj["muscle_mode"], poly=subj["mtu_poly"], path=subj["mtu_path"], act=subj["activation"], poses=subj["poses"],
                            frame=self._extra_frame(subj, frame), tubes=subj["tubes"], tint=subj["tint"], mask=None, rot=subj["rot_m"],
                            offset=subj["offset"], owner=subj, clip=subj["clip"], rig=subj["rig"]))
        if self.skin == "half":
            for b in out:
                b["mask"] = self.realistic.in_sight(b["owner"]) if b["mask"] is None else self.realistic.in_sight(b["owner"]) & b["mask"].astype(bool)
        return [b for b in out if b["mode"] != "off"]

    def _paths(self, b: dict, i: int) -> tuple:
        """The muscles' paths at recorded frame i, in the realistic look led on into the bones, and what else is known about them (bones.Anatomy)."""
        if self.look != "realistic" or b["act"] is None:
            return b["poly"][i], {}
        return b["rig"].anatomy(b["clip"], b["poly"], b["act"], b["poses"], self.muscle_style).paths(b["poly"][i], b["poses"][i])

    def _split(self, b: dict) -> Optional[B.MuscleSplit]:
        act, (poly, more) = None if b["act"] is None else b["act"][b["frame"]], self._paths(b, b["frame"])
        return B.muscle_split(poly, act, b["rot"], b["offset"], b["mask"], self.muscle_style.lead, **more)

    def _update_tubes(self, b: dict) -> bool:
        """The muscle cross-sections of this pose, rebuilt only when the pose or a tube parameter changed. Returns whether they were."""
        key = (b["frame"], int(self.muscle_bundle), round(float(self.muscle_aspect), 4), None if b["mask"] is None else np.asarray(b["mask"], bool).tobytes())
        if key == (self._mtu_cache_key if b["owner"] is None else b["owner"]["_mtu_cache_key"]):
            return False
        center = b["poses"][b["frame"], :, :3].mean(axis=0).astype(np.float64)
        if b["rot"] is not None:
            center = b["rot"].astype(np.float64) @ center + b["offset"]
        split = self._split(b)
        b["tubes"].upload(None if split is None else B.muscle_rings(split, b["tint"], int(self.muscle_bundle), float(self.muscle_aspect), center[:2], style=self.muscle_style))
        if b["owner"] is None:
            self._mtu_cache_key = key
        else:
            b["owner"]["_mtu_cache_key"] = key
        return True

    def muscle_motion(self, b: dict, lo: float, hi: float) -> Callable[[float], Optional[np.ndarray]]:
        """The muscle cross-sections of one of `_muscle_bodies` as a function of clip time in [lo, hi] (frames), blended between recorded frames.
        A muscle whose number of path points changes meanwhile keeps the path of the frame shown, and those of a body that was put elsewhere are as in the
        nearer frame. The next picture mostly needs the same recorded frames again, so they are kept; one number of cross-sections serves every 32
        frames, whichever of them are asked for."""
        when = (lambda t: t) if b["owner"] is None else (lambda t: self._extra_time(b["owner"], t))
        poly, shown, block = b["poly"], b["poly"][b["frame"]], b["frame"] // 32
        key = (block, int(self.muscle_bundle), float(self.muscle_aspect), *(None if b[k] is None else np.asarray(b[k]).tobytes() for k in ("mask", "tint", "rot", "offset")))
        memo, moves = (self._motion, self._moves) if b["owner"] is None else (b["owner"]["_motion"], b["owner"]["moves"])
        if memo.get("poly") is not poly or memo["key"] != key:
            near = range(max(32 * block - 2, 0), min(32 * block + 34, len(poly)))
            memo.update(poly=poly, key=key, pieces=B.path_pieces(np.stack([self._paths(b, i)[0] for i in near])), rings={})

        def cut(i: int) -> Optional[np.ndarray]:
            same = poly[i][:, :1] == shown[:, :1]
            if i in memo["rings"] and same.all():
                return memo["rings"][i]
            (path, more), (still, held) = self._paths(b, i), self._paths(b, b["frame"])
            split = B.muscle_split(np.where(same, path, still), np.where(same, b["act"][i], b["act"][b["frame"]]), b["rot"], b["offset"], b["mask"],
                                   self.muscle_style.lead, **{k: np.where(same[:, 0] if v.ndim == 1 else same, v, held[k]) for k, v in more.items()})
            if split is None:
                return None
            center = b["poses"][i, :, :3].mean(axis=0).astype(np.float64)
            center = center if b["rot"] is None else b["rot"].astype(np.float64) @ center + b["offset"]
            return B.muscle_rings(split, b["tint"], int(self.muscle_bundle), float(self.muscle_aspect), center[:2], pieces=split.pick(memo["pieces"]), style=self.muscle_style)
        first, last = int(when(lo)), int(np.ceil(when(hi)))
        rings = [cut(i) for i in range(first, last + 1)]
        if rings[0] is None:
            return lambda t: None
        memo["rings"] = {i: r for i, r in enumerate(rings, first) if (poly[i][:, 0] == shown[:, 0]).all()}
        for i, (p, q) in enumerate(zip(rings, rings[1:]), 1):                # the frame round a path may start from another axis: then the last one serves on
            turned = np.einsum("ij,ij->i", p[:, 8:11], q[:, 8:11]) < 0.7
            if turned.any():
                rings[i] = q = q.copy()
                q[turned, 8:11] = p[turned, 8:11]

        jumps = [B.put_elsewhere(p, q, **moves)[moves["figure"]].any() for p, q in zip(b["poses"][first:last], b["poses"][first + 1:last + 1])]

        def at(t: float) -> np.ndarray:
            i = min(int(when(t)) - first, max(len(rings) - 2, 0))
            u = when(t) - first - i
            return rings[i] if len(rings) == 1 else rings[i + (u >= 0.5)] if jumps[i] else rings[i] + np.float32(u) * (rings[i + 1] - rings[i])
        return at

    def _draw_muscles(self, frame: int, vp, eye) -> None:
        """Every shown body's muscles. Mode "mtu" = smooth fusiform tubes (volume-conserving belly) in the muscle shader; "capsule" = the older
        capsule chain. A record without via points (mtu_path) draws each muscle as a straight belly / tendon capsule split in both modes."""
        for b in self._muscle_bodies(frame):
            assert b["mode"] in ("mtu", "capsule"), b["mode"]
            if b["poly"] is not None and b["poly"].shape[1] > 0:
                if b["mode"] == "capsule":
                    self._draw_capsules(*_poly_capsules(self._split(b), b["tint"]))
                if b["mode"] == "capsule" or self.realistic is not None:          # the realistic look has drawn the tubes itself
                    continue
                self._update_tubes(b)
                p = self.muscle_prog
                p["u_mvp"].value = _mat_gl(vp)
                p["u_seg"].value = float(b["tubes"].seg)
                p["u_axes"].value = (float(np.sqrt(self.muscle_aspect)), float(1.0 / np.sqrt(self.muscle_aspect)))
                p["u_light_dir"].value = tuple(self.light_dir)
                p["u_eye"].value = tuple(eye)
                p["u_fascicle_n"].value = float(self.fascicle_n)
                p["u_fascicle_strength"].value = float(self.fascicle_strength)
                b["tubes"].draw("lit")
            elif b["path"] is not None and b["path"].shape[1] > 0:
                self._draw_capsules(*_line_capsules(b))

    def _draw_trail(self, frame: int) -> None:
        # small spheres along the COM track, faded by recency. Two sources: a live-sim progressively
        # accumulates `_trail_pts` (frame is pinned at 0, so the com channel can't provide history);
        # playback reads the past track straight from the com channel up to the current frame.
        if self._trail_pts:
            pts = np.asarray(self._trail_pts, dtype=np.float32)
        elif self.com is not None:
            pts = np.asarray(self.com[0:frame + 1:max(1, frame // 60), 0], dtype=np.float32)
        else:
            return
        recency = np.arange(1, len(pts) + 1) / len(pts)
        self._draw_many("sphere", spheres(pts, 0.02), np.stack([0.2 + 0.6 * recency, 0.9 * recency, 0.3 + 0.5 * recency], axis=1))


def _wipe_of(wipe, dt: float) -> Optional[Callable[[int], float]]:
    """Scene.set_wipe's `wipe` as a function frame -> share of the picture's width; dt: the time between two frames [s]."""
    if wipe is None or callable(wipe):
        return wipe
    if np.ndim(wipe) == 0:
        assert 0.0 <= wipe <= 1.0, f"a wipe is a share of the picture's width, 0 to 1, or two times: {wipe}"
        return lambda frame: float(wipe)
    first, last = (float(t) for t in wipe)
    assert first < last, f"a wipe runs from an earlier to a later time [s]: {tuple(wipe)}"

    def share(frame: int) -> float:
        t = min(max((frame * dt - first) / (last - first), 0.0), 1.0)
        return t * t * (3.0 - 2.0 * t)
    return share


def _poly_capsules(m: Optional[B.MuscleSplit], tint) -> tuple:
    """The capsule chain of via-point muscles: each path piece cut at the belly's ends, thick and activation-red inside, thin and pale outside."""
    if m is None:
        return (np.zeros((0, 3)),) * 4
    who = np.repeat(np.arange(len(m.muscle)), np.diff(m.start))
    i = np.flatnonzero(m.seglen >= 1e-6)
    k, a, d = who[i], m.pts[i], m.pts[np.minimum(i + 1, len(m.pts) - 1)] - m.pts[i]
    lo, hi = m.arc[i], m.arc[i] + m.seglen[i]
    c = np.stack([lo, np.clip(m.belly_lo[k], lo, hi), np.clip(m.belly_hi[k], lo, hi), hi], axis=1)
    base = np.clip(np.where(m.rad_vol > 1e-12, np.sqrt(m.rad_vol / m.l_ce), 0.006), 0.0025, 0.012)
    tint = np.ones(3) if tint is None else np.asarray(tint, np.float64)
    belly_col, tendon_col = B.activation_color(m.activation) * tint, B.TENDON_COLOR * tint
    out = []
    for piece, inside in ((0, False), (1, True), (2, False)):
        on = c[:, piece + 1] - c[:, piece] > 1e-9
        f0, f1 = ((c[on, piece + e] - lo[on]) / m.seglen[i][on] for e in (0, 1))
        r = base[k[on]] * (1.0 + 0.6 * m.activation[k[on]] if inside else 0.55)
        col = belly_col[k[on]] if inside else np.broadcast_to(tendon_col, (int(on.sum()), 3))
        out.append((a[on] + d[on] * f0[:, None], a[on] + d[on] * f1[:, None], r, col))
    return tuple(np.concatenate(x) for x in zip(*out))


def _line_capsules(b: dict) -> tuple:
    """Straight origin-to-insertion muscles (mtu_path): tendon, belly over l_ce, tendon, all lengths from the record's activation channel."""
    path = b["path"][b["frame"]].astype(np.float64)
    used = np.linalg.norm(path[:, 3:6] - path[:, 0:3], axis=1) >= 1e-5          # a row whose two ends meet holds no muscle, whatever its lengths say
    if not used.any():
        return (np.zeros((0, 3)),) * 4
    assert b["act"] is not None, ".dnrec has mtu_path but no activation channel; regenerate it via rl_env_render.muscle_channels"
    path = path[used]
    A, _, l_mtu, l_ce = b["act"][b["frame"]][used].astype(np.float64).T
    assert (l_mtu > 1e-5).all(), f"invalid l_mtu={l_mtu.min():g}; cannot render the belly / tendon split"
    assert (l_ce > 1e-6).all(), (f"invalid l_ce={l_ce.min():g}; refusing to render an accidental tendon-only muscle. "
                                 "Fix the .dnrec producer (rl_env_render.muscle_channels).")
    org, ins = path[:, 0:3], path[:, 3:6]
    if b["rot"] is not None:
        R, off = b["rot"].astype(np.float64), b["offset"].astype(np.float64)
        org, ins = org @ R.T + off, ins @ R.T + off
    L = np.linalg.norm(ins - org, axis=1)
    u = (ins - org) / L[:, None]
    s = L / l_mtu                                                   # world length per unit of muscle-tendon length
    c1 = 0.5 * np.maximum(l_mtu - l_ce, 0.0) * s
    c2 = c1 + np.clip(l_ce, 0.0, l_mtu) * s
    cuts = (np.zeros_like(L), c1, c2, L)
    tint = np.ones(3) if b["tint"] is None else np.asarray(b["tint"], np.float64)
    out = []
    for piece, r, col in ((0, np.full(len(L), 0.008), np.broadcast_to(B.TENDON_COLOR * tint, (len(L), 3))),
                          (1, 0.018 + 0.018 * A, B.activation_color(A) * tint),
                          (2, np.full(len(L), 0.008), np.broadcast_to(B.TENDON_COLOR * tint, (len(L), 3)))):
        on = cuts[piece + 1] - cuts[piece] > 1e-4
        out.append((org[on] + u[on] * cuts[piece][on, None], org[on] + u[on] * cuts[piece + 1][on, None], r[on], col[on]))
    return tuple(np.concatenate(x) for x in zip(*out))
