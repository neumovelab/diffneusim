"""The realistic look: `render.Scene(look="realistic")` hands its geoms, muscles and ground to `Realistic`, which draws them with physically based
light in a place (`places.py`). One picture is the mean of `subframes` renders with shifted pixels, lens points and light samples.

One render: the poses go into the batches; two shadow atlases are filled, the key light's and one tile per ambient direction drawn from the
dome's light; a depth and normal pass feeds the visibility pass (ambient occlusion, sky occlusion, soft key shadow), which is denoised; the
floor's mirror image is drawn where the floor is glossy; the lit pass goes to a multisampled float target; bloom and the tone curve finish it.

Sources: GGX, clear coat, split-sum light, wrapped light, widened highlights and specular occlusion are adapted from Filament (Apache-2.0), ambient
occlusion from XeGTAO (MIT), the tone curve from Khronos PBR Neutral (Apache-2.0); NOTICE lists what is taken from each and what was changed. Soft
shadows after Fernando 2005 (PCSS). Every texture is computed here; the person's skin and brow pictures (person.py) and a photo the user gives as
the place are the only picture files."""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

import numpy as np

from diffneusim.viz import batch as B
from diffneusim.viz import ground as G, hair, person, places
from diffneusim.viz import props as P
from diffneusim.viz.sky import EYE, FULLSCREEN_VS, HALL_GLSL, MATH_GLSL, Dome

DEPTH_CLAMP, CLIP_DISTANCE = 0x864F, 0x3000                    # GL_DEPTH_CLAMP, GL_CLIP_DISTANCE0
SIDES = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])      # a view's left, right, bottom and top
AMBIENT = 16                                                  # ambient shadow directions, 4 x 4 tiles
EYE_AT = 16 * 4 + 20 * AMBIENT + 4 * 9                        # where u_eye begins in the block Frame [numbers],
SCREEN_AT = EYE_AT + 12                                       # and u_screen
TILE = 512
KEY_MAP = 2048
NEAR = 0.7                                                    # what stands this close to the bodies is in their light boxes, too [m]
REACH = 25.0                                                  # and this far from them things still cast a shadow [m]
AROUND = 12.0                                                 # what stands at a field's end farther from them than this casts no shadow on them [m]
SOFTEST = 0.45                                                # the key light's shadows have edges no softer than this [m]
ROOM_FREE = 4.0                                               # bodies that come closer than this to a wall push the room along [m]
THIN = 12                                                     # lines on the place's field thinner than this part of a pixel are left out
GAP = 1.5                                                     # renders of one picture that lie further apart than this along a smear show as copies [px]
UNIT = dict(u_geoms=3, u_key_map=4, u_key_cmp=5, u_amb_map=6, u_amb_cmp=7, u_glossy=8, u_dfg=9, u_vis=10, u_gbuf=11, u_mirror=12, u_sky=13, u_print=14, u_were=18)   # texture units; person.UNIT has 15 to 17

FRAME_GLSL = f"const float EYE = {EYE};" + """          // the height open country's dome is seen from [m]
layout(std140) uniform Frame {
    mat4 u_vp, u_view, u_key_vp[2];
    mat4 u_amb_vp[16];
    vec4 u_amb_dir[16];
    vec4 u_sh[9];
    vec4 u_eye;                              // position; time [s]
    vec4 u_key;                              // toward the key light; tangent of its angular radius
    vec4 u_key_rgb;                          // irradiance; 1 = the surfaces mirror it as a disc (a lamp's image is in the dome)
    vec4 u_screen;                           // one pixel in x and y; noise phase; 1 = the visibility texture is this view's
    vec4 u_key_fit[2];                       // the key light's boxes, about the bodies and about all that stands round them (0: nothing does): width, height, depth [m]; texel [m]
    vec4 u_amb_fit;                          // ambient light boxes: side, depth [m]; texel [m]; tan of the half angle a direction stands for
    vec4 u_floor;                            // ground height; dome yaw / 2 pi; places.Place.haze [m]; footprints on
    vec4 u_unproj;                           // eye ray: xy = scale, zw = shift
    vec4 u_actor;                            // centre of the bodies, radius
    vec4 u_back[2];                          // the backdrop at the horizon and overhead instead of the dome (w = 1)
    vec4 u_spot;                             // the middle of the clip's path, where a photo was taken: x, y, height above the ground [m]
    vec4 u_lens;                             // out of focus: this render's share of the lens radius [m]; 1 / distance in focus [1/m]. Which of the picture's renders this is
    vec4 u_room;                             // walls round the scene: half length, half width, height [m]; none: 0, and how far an open plain goes, places.Place.plain [m]
    vec4 u_room_at;                          // the room's middle: x, y; cosine and sine of the azimuth of its length
    vec4 u_field;                            // the same of the place's field (places.Field), which stays where it is
};
vec2 field(vec2 p) { vec2 d = p - u_field.xy; return vec2(dot(d, u_field.zw), dot(d, vec2(-u_field.w, u_field.z))); }       // a place on the ground in the field's own coordinates
vec3 afar(vec3 p, vec3 d) {                  // where to look up the dome for what a ray from p meets: in a room, the direction from its middle to that place on the walls
    if (u_room.w > 0.0) return normalize(vec3(d.xy, d.z + length(d.xy) * (p.z - u_floor.x - EYE) / u_room.w));        // at the end of a plain, the direction from the dome's eye to that height there
    if (u_room.x <= 0.0) return d;           // (parallax-corrected environment maps, Lagarde and Zanuttini 2012)
    mat2 T = mat2(u_room_at.z, -u_room_at.w, u_room_at.w, u_room_at.z);
    vec3 o = vec3(T * (p.xy - u_room_at.xy), p.z - u_floor.x - 0.5 * u_room.z), r = vec3(T * d.xy, d.z), s = 2.0 * step(0.0, r) - 1.0;
    vec3 way = (s * vec3(u_room.xy, 0.5 * u_room.z) - o) / (s * max(abs(r), 1e-6));
    o += r * max(min(way.x, min(way.y, way.z)), 0.0);
    return normalize(vec3(o.xy * T, o.z + 0.5 * u_room.z - u_spot.z));
}
"""

LIGHT_GLSL = MATH_GLSL + FRAME_GLSL + """
uniform sampler2D u_glossy, u_dfg, u_vis, u_gbuf, u_sky;

struct Surface {
    vec3 p, n;                               // position, shading normal
    vec3 color;                              // albedo, or the reflectance of a metal
    float rough, f0, metal;                  // perceptual roughness, reflectance head on (below 0: all its light is in glow)
    float coat, coat_rough, coat_f0;         // a clear layer on top: how much of it, its roughness, its reflectance head on
    vec3 cn;                                 // and its normal
    vec3 wrap;                               // light spreading under the surface, per channel (0 = none)
    vec4 fibre;                              // direction of parallel fibres, strength of the streaked highlight
    float cavity;                            // occlusion painted by the material, 1 = none
    vec3 glow;                               // light it gives off
};
Surface surface(vec3 p, vec3 n, vec3 color) { return Surface(p, n, color, 0.5, 0.04, 0.0, 0.0, 0.2, 0.04, n, vec3(0.0), vec4(0.0), 1.0, vec3(0.0)); }

vec2 dome_uv(vec3 d) { return dir_uv(d) - vec2(u_floor.y, 0.0); }
vec3 glossy(vec3 r, float rough) {           // the dome blurred by a rough reflection
    vec2 uv = dome_uv(r);
    float y = clamp(uv.y * 128.0, 0.5, 127.5), l = clamp(rough, 0.0, 1.0) * 5.0, k = min(floor(l), 4.0);
    vec3 c = mix(textureLod(u_glossy, vec2(uv.x, (y + k * 128.0) / 768.0), 0.0).rgb, textureLod(u_glossy, vec2(uv.x, (y + (k + 1.0) * 128.0) / 768.0), 0.0).rgb, l - k);
    return rough < 0.2 ? mix(textureLod(u_sky, uv, 1.0 + 22.0 * rough).rgb, c, smoothstep(0.08, 0.2, rough)) : c;        // near mirrors: the dome itself
}
vec3 sky_diffuse(vec3 n, vec3 one, vec3 two) {               // irradiance / pi; one, two: what is left of its first and second harmonics where light spreads under the surface
    vec3 a = 0.488603 * (u_sh[1].rgb * n.y + u_sh[2].rgb * n.z + u_sh[3].rgb * n.x), b = 1.092548 * (u_sh[4].rgb * n.x * n.y + u_sh[5].rgb * n.y * n.z + u_sh[7].rgb * n.x * n.z);
    b += u_sh[6].rgb * 0.315392 * (3.0 * n.z * n.z - 1.0) + u_sh[8].rgb * 0.546274 * (n.x * n.x - n.y * n.y);
    return max(u_sh[0].rgb * 0.282095 + a * one + b * two, vec3(0.0));
}
vec3 sky_diffuse(vec3 n) { return sky_diffuse(n, vec3(1.0), vec3(1.0)); }
vec3 visibility(float z) {                   // ambient, sky, key: from the pixel, or the neighbour, that lies at this depth
    if (u_screen.w < 0.5) return vec3(1.0);
    ivec2 p = ivec2(gl_FragCoord.xy), top = textureSize(u_vis, 0) - 1;
    vec3 best = vec3(1.0);
    float gap = 1e9;
    for (int i = 0; i < 5; ++i) {
        ivec2 q = clamp(p + ivec2(i == 1 ? 1 : i == 2 ? -1 : 0, i == 3 ? 1 : i == 4 ? -1 : 0), ivec2(0), top);
        float g = abs(texelFetch(u_gbuf, q, 0).a - z) + (i == 0 ? 0.0 : 0.002 * z);
        if (g < gap) { gap = g; best = texelFetch(u_vis, q, 0).rgb; }
    }
    return best;
}
#ifdef SHADOWED
float key_light(vec3 p, vec3 n, float under, float turn);
float sky_light(vec3 p, vec3 n, float turn);
vec3 shadowed(Surface s) {                   // straight from the shadow maps
    float turn = fract(dot(gl_FragCoord.xy, vec2(0.7548776662, 0.5698402910)) + u_screen.z);
    return vec3(1.0, sky_light(s.p, s.n, turn), key_light(s.p, s.n, s.wrap.r > 0.0 ? 0.012 : 0.0, turn));
}
vec3 visibility(Surface s, float z) { return u_screen.w > 0.5 ? visibility(z) : shadowed(s); }       // a mirror image has no visibility pass
#endif
float fresnel(float f0, float u) { float x = 1.0 - u; return f0 + (1.0 - f0) * x * x * x * x * x; }
float ggx(float nh, float nl, float nv, float a) {           // D V of Filament's documentation
    float s = nh * a, k = a / (1.0 - nh * nh + s * s), a2 = a * a;
    return k * k / PI * 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2));
}
float ggx_fibre(vec3 h, vec3 l, vec3 v, vec3 n, vec3 t, float at, float ab, float nh, float nl, float nv) {
    vec3 b = cross(n, t), q = vec3(ab * dot(t, h), at * dot(b, h), at * ab * nh);
    float w = at * ab / dot(q, q);
    return at * ab * w * w / PI * 0.5 / (nl * length(vec3(at * dot(t, v), ab * dot(b, v), nv)) + nv * length(vec3(at * dot(t, l), ab * dot(b, l), nl)));
}
vec3 bounce(float v, vec3 albedo) { return v / (1.0 - albedo * (1.0 - v)); }          // light between equal walls, all orders (a geometric series)

vec3 shade(Surface s, vec3 vis, vec4 mirror) {               // mirror: a picture of the bodies in this surface (premultiplied), over the dome's
    vec3 V = normalize(u_eye.xyz - s.p), N = s.n, L = u_key.xyz, H = normalize(V + L), R = reflect(-V, N), Rc = reflect(-V, s.cn);
    R.z = N.z > 0.99 ? abs(R.z) : R.z;
    Rc.z = s.cn.z > 0.9 ? abs(Rc.z) : Rc.z;                  // a level surface mirrors no ground
    float cv = max(dot(s.cn, V), 1e-3), cl = dot(s.cn, L), nv = max(dot(N, V), 1e-3), nl = dot(N, L), nh = clamp(dot(N, H), 0.0, 1.0), lh = clamp(dot(L, H), 0.0, 1.0);
    vec3 dx = dFdx(N), dy = dFdy(N), ex = dFdx(s.cn), ey = dFdy(s.cn);
    float spread = min(dot(dx, dx) + dot(dy, dy), 0.35), spread_c = min(dot(ex, ex) + dot(ey, ey), 0.35);     // normals that differ within the pixel widen the highlight (as in Filament, after Tokuyoshi and Kaplanyan 2019)
    float a = sqrt(clamp(pow(s.rough, 4.0) + spread, 4e-6, 1.0)), ac = sqrt(clamp(pow(s.coat_rough, 4.0) + spread_c, 4e-6, 1.0)), pr = sqrt(a), pc = sqrt(ac);
    vec3 base = s.color * (1.0 - s.metal), f0 = mix(vec3(s.f0), s.color, s.metal);
    float ao = min(vis.x, s.cavity), open = ao * vis.y;

    // key light
    vec3 lit = clamp((nl + s.wrap) / ((1.0 + s.wrap) * (1.0 + s.wrap)), 0.0, 1.0) * u_key_rgb.rgb * vis.z;
    vec3 diffuse = base / PI * lit, spec = vec3(0.0);
    vec2 dfg = textureLod(u_dfg, vec2(nv, pr), 0.0).rg, dfc = textureLod(u_dfg, vec2(cv, pc), 0.0).rg;
    float cf = s.coat * fresnel(s.coat_f0, lh), ce = s.coat * mix(dfc.x, dfc.y, s.coat_f0);
    if (nl > 0.0 && u_key_rgb.w > 0.0) {
        vec3 F = f0 + (1.0 - f0) * pow(1.0 - lh, 5.0);
        float d = s.fibre.w > 0.0 ? ggx_fibre(H, L, V, N, s.fibre.xyz, max(a * (1.0 - 0.8 * s.fibre.w), 0.002), a * (1.0 + s.fibre.w), nh, nl, nv) : ggx(nh, nl, nv, a);
        spec += F * d * (1.0 - cf) * nl * u_key_rgb.rgb * vis.z;
    }
    if (cl > 0.0 && cf > 0.0 && u_key_rgb.w > 0.0) spec += cf * ggx(clamp(dot(s.cn, H), 0.0, 1.0), cl, cv, ac) * cl * u_key_rgb.rgb * vis.z;
    // the dome
    diffuse += base * sky_diffuse(N) * bounce(open, base) * mix(1.0, 0.92, s.metal);
    float so = clamp(pow(nv + open, exp2(-16.0 * a - 1.0)) - 1.0 + open, 0.0, 1.0);       // specular occlusion (as in Filament, after Lagarde and de Rousiers 2014)
    vec3 image = glossy(afar(s.p, R), pr) * (1.0 - mirror.a) * so + mirror.rgb;
    spec += image * mix(dfg.xxx, dfg.yyy, f0) * (1.0 + f0 * (1.0 / max(dfg.y, 1e-3) - 1.0)) * (1.0 - ce) * (1.0 - ce);
    if (s.coat > 0.0) spec += (glossy(afar(s.p, Rc), pc) * (1.0 - mirror.a) * so + mirror.rgb) * ce;
    return s.f0 < 0.0 ? s.glow : diffuse * (1.0 - ce) + spec + s.glow;
}
vec3 hazed(vec3 c, vec3 p) {                 // where the ground ends it dissolves into what is behind it; a room's floor ends at its walls
    if (u_room.x > 0.0) return c;
    vec3 d = p - u_eye.xyz;
    float r = length(d);
    if (u_room.w > 0.0) return mix(c, min(textureLod(u_sky, dome_uv(afar(u_eye.xyz, d / r)), 0.0).rgb, 400.0), smoothstep(0.75, 1.0, r / u_room.w));
    return mix(u_back[0].rgb, c, exp(-pow(r / u_floor.z, 3.0)));
}
vec4 dnoise(vec3 p) {                        // value noise and its gradient
    ivec3 cell = ivec3(floor(p));
    vec3 f = fract(p), u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0), du = 30.0 * f * f * (1.0 - f) * (1.0 - f);
    vec4 lo, hi;                             // the cell's lower and upper corners, x fastest
    for (int c = 0; c < 4; ++c) { lo[c] = hash3(cell + ivec3(c & 1, c >> 1, 0)).x; hi[c] = hash3(cell + ivec3(c & 1, c >> 1, 1)).x; }
    vec4 level = mix(lo, hi, u.z), rise = hi - lo;             // blended upward, then along x, then along y; the gradient is what each blend mixes
    vec2 row = mix(level.xz, level.yw, u.x), climb = mix(rise.xz, rise.yw, u.x);
    return vec4(mix(row.x, row.y, u.y), du * vec3(mix(level.y - level.x, level.w - level.z, u.y), row.y - row.x, mix(climb.x, climb.y, u.y)));
}
vec3 bumped(vec3 n, vec3 slope) { return normalize(n - (slope - n * dot(slope, n))); }
float line(float d, float w, float px) { return clamp((0.5 * (w + px) - abs(d)) / px, 0.0, min(1.0, w / px)); }       // a stripe's share of the pixel
float detail(float size, vec3 p) { return 1.0 - smoothstep(0.25, 0.7, length(fwidth(p)) / size); }       // fades a pattern before it is finer than the pixels
"""

COVER_GLSL = """
bool lost = false;                           // main() ends with `if (lost) discard;`, not earlier: what comes after a discard has no derivatives
#ifdef GL_ARB_sample_shading
void cover(int mask) { gl_SampleMask[0] = mask; }            // what covers only a share of the pixel, or lets light by, takes some of the target's samples
int samples(int all) { return max(all, 1); }
#else
void cover(int mask) { lost = mask == 0; }
int samples(int all) { return 1; }
#endif
int some(float share, vec2 any, int all) {   // that share of the samples, by chance: things behind each other add up
    int n = min(int(share * float(all) + any.x), all), from = int(any.y * float(all)) % all, m = (1 << n) - 1;
    return ((m << from) | (m >> (all - from))) & ((1 << all) - 1);
}
"""

# --- geometry: one vertex stage per kind, shared by the lit, depth-and-normal and shadow programs
VIEW_GLSL = f"const int AMBIENT = {AMBIENT};" + """
uniform mat4 u_cam;
uniform int u_own;                           // 1: seen by the light, u_cam; 0: by the frame's camera
#ifdef TILED                                 // seen from all ambient directions in one draw: everything AMBIENT times, each time in another tile of their map
#define COPY (gl_InstanceID / AMBIENT)
vec4 seen(vec3 p) {
    int i = gl_InstanceID % AMBIENT;
    vec4 c = u_amb_vp[i] * vec4(p, 1.0);
    gl_ClipDistance[1] = 1.0 + c.x; gl_ClipDistance[2] = 1.0 - c.x; gl_ClipDistance[3] = 1.0 + c.y; gl_ClipDistance[4] = 1.0 - c.y;
    return vec4((c.xy + 1.0 + 2.0 * vec2(i & 3, i >> 2)) / 4.0 - 1.0, c.zw);
}
#else
#define COPY gl_InstanceID
vec4 seen(vec3 p) { return (u_own == 1 ? u_cam : u_vp) * vec4(p, 1.0); }
#endif
"""
RIGID_VS = "#version 330\n" + FRAME_GLSL + VIEW_GLSL + B.TABLE_GLSL + """
uniform sampler2D u_geoms;
uniform float u_least, u_lift, u_texel;      // what is more transparent than this is left out; how high paint lies on the ground [m]; the light's map's texel [m]
uniform int u_first, u_walls;                // the number of the first of these things among all that one sees through; how many walls each has
in vec3 in_pos, in_normal;
in int in_geom;
out vec3 v_pos, v_normal, v_local, v_unit;
flat out vec4 v_rgba;
flat out vec3 v_more, v_size;                // its material, the radius of a box's edges [m] (-1: a cord), which one it is; its axes' lengths
flat out mat3 v_turn;                        // and their directions
flat out int v_walls;                        // how many of its walls one looks through; 0: it lies on the ground, only its top shows
LAWN
void main() {
    int g = in_geom + COPY;
    vec4 c0 = table_cell(u_geoms, g, 0), c1 = table_cell(u_geoms, g, 1), c2 = table_cell(u_geoms, g, 2), c3 = table_cell(u_geoms, g, 3);
    vec4 n0 = table_cell(u_geoms, g, 4), n1 = table_cell(u_geoms, g, 5), n2 = table_cell(u_geoms, g, 6);
    v_rgba = table_cell(u_geoms, g, 7);
    v_more = vec3(n0.w, n1.w, float(u_first + g));
    v_walls = u_walls == 2 && n2.w > 0.0 ? 0 : u_walls;
    v_size = vec3(length(c0.xyz), length(c1.xyz), length(c2.xyz));
    v_turn = mat3(c0.xyz / v_size.x, c1.xyz / v_size.y, c2.xyz / v_size.z);
    v_unit = in_pos;
    if (n1.w < 0.0) {                        // a cord is drawn a pixel wide at least, and lets the more light by
        float pixel = u_own == 1 ? 1.5 * u_texel : 2.0 * length(u_eye.xyz - c3.xyz - c2.xyz * in_pos.z) * u_unproj.y * u_screen.y, wider = max(1.0, 0.5 * pixel / v_size.x);
        v_unit.xy *= wider;
        v_rgba.a /= wider;
    }
    v_local = v_size * v_unit;
    v_pos = (mat4(c0, c1, c2, c3) * vec4(v_unit, 1.0)).xyz;
    v_pos.z += n2.w > 0.0 ? u_lift * lawn(v_pos.xy) : 0.0;
    v_normal = mat3(n0.xyz, n1.xyz, n2.xyz) * in_normal;
    if (determinant(mat3(c0.xyz, c1.xyz, c2.xyz)) < 0.0) v_normal = -v_normal;           // a mirrored geom shows its triangles' backs, whose normals the pixel shaders turn round
    gl_Position = seen(v_pos);
    if (v_rgba.a < u_least) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_ClipDistance[0] = v_pos.z - u_floor.x;
}
"""
TUBE_VS = "#version 330\n" + FRAME_GLSL + VIEW_GLSL + B.TUBE_GLSL + """
out vec3 v_pos, v_normal, v_tangent, v_color;
out vec2 v_uv;
out vec4 v_extra;
out vec2 v_size;
out float v_radius;
void main() {
    Tube t = tube_vertex();
    v_pos = t.pos; v_normal = t.normal; v_tangent = t.tangent; v_color = t.color; v_uv = t.uv; v_extra = t.extra; v_size = t.size; v_radius = t.radius;
    gl_Position = seen(t.pos);
    if (!t.ok) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_ClipDistance[0] = t.pos.z - u_floor.x;
}
"""
TILED = lambda vs: vs.replace("\n", "\n#define TILED\n", 1)
FLOOR_VS = "#version 330\n" + FRAME_GLSL + G.TRACES_GLSL + """
uniform vec3 u_hole;                         // the square the fine mesh covers: centre, half side (0: none)
out vec3 v_pos, v_normal;
void main() {                                // a square frame to the haze, about the camera, and on a plain a second one, from there to its end
    int k = (gl_VertexID % 10 >> 1) & 3;
    vec2 c = vec2(k == 1 || k == 2, k >= 2) * 2.0 - 1.0;
    float near = u_room.w > 0.0 ? min(u_floor.z, u_room.w) : 1.7 * u_floor.z;
    v_pos = vec3(gl_VertexID == 0 || gl_VertexID > 9 || (gl_VertexID & 1) == 1 ? u_eye.xy + c * near : u_eye.xy, u_floor.x + u_layer);
    if ((gl_VertexID & 1) == 0 && gl_VertexID < 10) v_pos.xy = (u_hole.z > 0.0 ? u_hole.xy : u_eye.xy) + c * u_hole.z;
    if ((gl_VertexID & 1) == 1 && gl_VertexID > 9) v_pos.xy = u_eye.xy + c * u_room.w;
    if (u_room.x > 0.0) {                    // or from wall to wall
        c *= u_room.xy * float(gl_VertexID & 1);
        v_pos.xy = u_room_at.xy + c.x * u_room_at.zw + c.y * vec2(-u_room_at.w, u_room_at.z);
    }
    v_normal = vec3(0.0, 0.0, 1.0);
    gl_Position = u_vp * vec4(v_pos, 1.0);
}
"""
SOFT_N = G.SIZE                              # cells across the fine mesh of sand or snow: ground.Traces' own, over its whole square, so a print keeps its depth while the bodies walk away
SOFT_VS = "#version 330\n" + FRAME_GLSL + G.TRACES_GLSL + """
uniform vec3 u_hole;
uniform float u_cells;
out vec3 v_pos, v_normal;
float top(vec2 p) { float low = traces(p, 0.5).r; return low + 0.45 * max(low - traces(p, 4.0).r, 0.0); }        // places.HEAD: soft_height
void main() {
    vec2 c = vec2(gl_VertexID >> 1, gl_InstanceID + 1 - (gl_VertexID & 1)) / u_cells * 2.0 - 1.0, p = u_hole.xy + c * u_hole.z;
    float e = u_window.w * 2.0;
    v_pos = vec3(p, u_floor.x + u_layer);
    v_normal = vec3(0.0, 0.0, 1.0);
    gl_Position = u_vp * vec4(v_pos, 1.0);
    if (any(greaterThan(abs(gl_Position.xy), gl_Position.w + (0.1 + 2.0 * u_layer) / u_unproj.xy))) return;        // outside the picture
    v_pos.z = u_floor.x + top(p);
    v_normal = normalize(vec3(top(p - vec2(e, 0.0)) - top(p + vec2(e, 0.0)), top(p - vec2(0.0, e)) - top(p + vec2(0.0, e)), 2.0 * e));
    gl_Position = u_vp * vec4(v_pos, 1.0);
}
"""
FLOOR_FS = """
uniform float u_pool;                        // radius of the light's pool on the ground, 0: everywhere
uniform int u_mirrors;
void main() {
    float z = -(u_view * vec4(v_pos, 1.0)).z;
    vec3 vis = visibility(z);
#ifdef PHOTO
    vec3 sun = u_key_rgb.rgb * max(u_key.z, 0.0), sky = PI * sky_diffuse(vec3(0.0, 0.0, 1.0)), v = v_pos - u_eye.xyz;
    float far = 1.0 - exp(-pow(length(v) / u_floor.z, 3.0));
    o = vec4(mix(photo(v_pos) * (sun * vis.z + sky * vis.x * vis.y) / (sun + sky), min(textureLod(u_sky, dome_uv(normalize(v)), 0.0).rgb, 400.0), far), 1.0);
    return;
#endif
    vis.z *= u_pool > 0.0 ? 1.0 - 0.96 * smoothstep(0.35, 1.0, length(v_pos.xy - u_actor.xy) / u_pool) : 1.0;
    Surface s = ground(v_pos, z);
    vec4 m = u_mirrors == 0 ? vec4(0.0) : mirrored((mat3(u_view) * vec3(s.cn.xy, 0.0)).xy * 0.8 / (z * u_unproj.xy), s.coat_rough);
    o = vec4(hazed(shade(s, vis, m), v_pos), 1.0);
}
"""
GRASS_LIGHT = """
uniform sampler2D u_vis, u_gbuf;
vec3 light_at(vec3 p, vec4 foot) {           // the light at a blade's root: what the ground there gets, if one sees it; else, for the few behind a shoe or the picture's edge, one look into the shadow maps
    ivec2 at = ivec2(floor((foot.xy / max(foot.w, 1e-3) * 0.5 + 0.5) / u_screen.xy)), size = textureSize(u_vis, 0);
    if (at.x >= 0 && at.y >= 0 && at.x < size.x && at.y < size.y && abs(texelFetch(u_gbuf, at, 0).a - foot.w) < 0.02 * foot.w) return texelFetch(u_vis, at, 0).rgb;
    for (int box = 0; box < 2; ++box) {
        vec3 c = (u_key_vp[box] * vec4(p, 1.0)).xyz * 0.5 + 0.5;
        if (u_key_fit[box].x > 0.0 && all_in(c.xy, 0.0)) return vec3(1.0, 1.0, textureLod(u_key_cmp, vec3(key_uv(c.xy, box), min(c.z - 0.0015 / u_key_fit[box].z, OPEN)), 0.0));
    }
    return vec3(1.0);
}
"""
SHADOW_FS = "#version 330\nvoid main() {}\n"
GBUF_FS = "#version 330\n" + FRAME_GLSL + """
uniform float u_soft;                        // the stored normal's length says how far light spreads below: 0.5 tissue, 0.75 skin, 1 not at all
in vec3 v_pos, v_normal;
out vec4 o;
void main() { o = vec4(normalize(gl_FrontFacing ? v_normal : -v_normal) * u_soft, -(u_view * vec4(v_pos, 1.0)).z); }
"""

BONE_FS = "#version 330\n#define SHADOWED\n" + LIGHT_GLSL + "SHADOWS" + P.SHARE_GLSL + P.MATERIAL_GLSL + "#ifdef SHEER" + COVER_GLSL + "#endif" + """
in vec3 v_pos, v_normal, v_local, v_unit;
flat in vec3 v_size;
flat in mat3 v_turn;
out vec4 o;
uniform int u_samples;                       // of the target
uniform sampler2D u_panel;
void main() {
    float z = -(u_view * vec4(v_pos, 1.0)).z;
    Surface s = surface(v_pos, normalize(gl_FrontFacing ? v_normal : -v_normal), pow(v_rgba.rgb, vec3(2.2)));
#ifdef PANEL
    s.color = pow(texture(u_panel, vec2(v_unit.x + 0.5, 0.5 - v_unit.y)).rgb, vec3(2.2));
#endif
#ifdef SHEER
    cover(covered(samples(u_samples)));
    vec3 vis = v_rgba.a < 0.999 || v_more.y < 0.0 ? shadowed(s) : visibility(s, z);
#elif defined(PANE)
    vec3 vis = shadowed(s);
#else
    vec3 vis = visibility(s, z);
#endif
    if (v_more.x == 1.0) {                   // bone: clean and bright, as an anatomical model's, a little warmer in its hollows, with a soft sheen
        vec3 at = v_local + 0.37 * v_more.z;
        float cloud = fbm(at * 22.0, 3);
        vec4 lump = dnoise(at * 85.0);
        s.color = vec3(0.90, 0.845, 0.735) * (0.95 + 0.10 * cloud) * mix(vec3(0.90, 0.80, 0.68), vec3(1.0), smoothstep(0.10, 0.70, vis.x));
        s.n = bumped(s.n, 0.012 * lump.yzw);
        s.rough = 0.46; s.coat = 0.22; s.coat_rough = 0.30; s.cn = s.n;
        s.wrap = vec3(0.20, 0.16, 0.12);
    } else make(s, int(v_more.x), Thing(v_local, v_unit, v_size, v_turn, v_more.y));
#ifdef PANE                                  // clear glass: what it mirrors, a little colour, and the rest of the light from behind
    s.color *= v_rgba.a;
    o = vec4(shade(s, vis, vec4(0.0)), mix(v_rgba.a, 1.0, fresnel(s.f0, max(dot(s.n, normalize(u_eye.xyz - v_pos)), 0.0))));
    return;
#endif
    o = vec4(shade(s, vis, vec4(0.0)), 1.0);
    if (v_more.x != 1.0 && u_key_rgb.w > 0.0) o.rgb = hazed(o.rgb, v_pos);           // in open country what is far off fades as the ground does
#ifdef SHEER
    if (lost) discard;
#endif
}
"""

MUSCLE_FS = "#version 330\n#define SHADOWED\n" + LIGHT_GLSL + "SHADOWS" + """
uniform vec3 u_tint;
in vec3 v_pos, v_normal, v_tangent, v_color;
in vec2 v_uv, v_size;
in vec4 v_extra;                             // belly weight, activation, muscle, path length
in float v_radius;
out vec4 o;

struct Fibres { float slope, edge, tone, cavity, tip; };
Fibres fibres(float turn, float along, float id, float count, float show) {      // `count` bundles side by side round the muscle
    vec3 ring = vec3(cos(turn * 2.0 * PI), sin(turn * 2.0 * PI), id * 7.31);
    float sway = vnoise(ring * 1.7 + vec3(0.0, 0.0, along * 22.0)) - 0.5, x = turn * count + 1.1 * sway, cell = mod(floor(x), count);
    float shift = hash3(ivec3(int(cell), int(id), 5)).x, e = 2.0 * fract(x) - 1.0, g = e * e * e;
    float at = along * 9.0 + 5.0 * shift;
    ivec3 k = ivec3(int(cell), int(id), int(floor(at)));
    float tone = mix(hash3(k).x, hash3(k + ivec3(0, 0, 1)).x, smoothstep(0.0, 1.0, fract(at))) - 0.5;            // changes slowly along a bundle
    return Fibres(-g * show, smoothstep(0.62, 1.0, abs(e)) * show, tone * show, g * g * show, (0.5 - abs(e)) * show);      // tip: a bundle reaches farthest in its middle, so it ends in a point
}

void main() {
    float z = -(u_view * vec4(v_pos, 1.0)).z, along = v_uv.y * v_extra.w, id = floor(v_extra.z + 0.5);
    vec3 N = normalize(v_normal), T = normalize(v_tangent - N * dot(N, v_tangent) + 1e-5), W = cross(N, T), V = normalize(u_eye.xyz - v_pos);        // an end cap faces along the tangent

    // fascicles: bundles 2 mm wide at the belly, gathered two by two into coarser ones as they get finer than 5 pixels; they wind about the belly
    float around = 2.0 * PI * v_size.x, pixel = 2.0 * z * u_unproj.y * u_screen.y, fine_count = max(around / 0.002, 8.0);
    float level = log2(max(fine_count * 5.0 * pixel / around, 1.0)), k = floor(level), mixing = smoothstep(0.2, 0.8, level - k);
    float turn = v_uv.x + 0.7 * (fract(id * 0.754877) - 0.5) * along / max(v_extra.w, 0.02);
    float c0 = max(floor(fine_count * exp2(-k) + 0.5), 5.0), c1 = max(floor(fine_count * exp2(-k - 1.0) + 0.5), 5.0), c2 = clamp(floor(around / 0.011 + 0.5), 4.0, max(c1 * 0.5, 4.0));
    float tilt = clamp(dot(N, V), 0.0, 1.0), show = smoothstep(0.10, 0.45, tilt);        // bundles crowd together near the outline
    Fibres a = fibres(turn, along, id, c0, show * (1.0 - mixing)), b = fibres(turn, along, id, c1, show * mixing), g = fibres(turn + 0.013, along, id + 0.5, c2, show);       // g: the large bundles, with furrows between them
    float slope = a.slope + b.slope + 0.7 * g.slope, edge = a.edge + b.edge, tone = 0.7 * (a.tone + b.tone) + 0.7 * g.tone, dent = 0.5 * (a.cavity + b.cavity) + 0.9 * g.cavity, tip = a.tip + b.tip + 0.6 * g.tip;
    float strand = vnoise(vec3(cos(turn * 2.0 * PI) * c0 * 0.8, sin(turn * 2.0 * PI) * c0 * 0.8, along * 55.0 + id)) - 0.5;
    float belly = v_extra.x, w = smoothstep(0.10, 0.90, belly + (3.2 * tone + 1.3 * tip) * belly * (1.0 - belly));      // the tendon's fibres run into the muscle's

    float drive = clamp(v_extra.y, 0.0, 1.0);                                     // activation: dull resting flesh to a vivid red
    vec3 body = vec3(cos(turn * 2.0 * PI), sin(turn * 2.0 * PI), 0.0) * v_size.x + vec3(0.0, 0.0, along) + id * 0.71;        // a place on the muscle that stays put as it moves and swells
    vec4 swell = dnoise(body * 62.0), wet = dnoise(body * 230.0);
    vec3 flesh = mix(vec3(0.60, 0.235, 0.195), vec3(0.62, 0.012, 0.012), sqrt(drive) * (1.5 - 0.5 * drive)) * u_tint, white = vec3(0.92, 0.89, 0.83) * u_tint;
    vec3 red = flesh * (1.0 + 0.35 * tone + 0.30 * strand) * (1.0 - 0.26 * g.edge * show);
    red = mix(red, red * 1.2 + vec3(0.10, 0.075, 0.065) * u_tint, 0.45 * edge);                            // the pale sheath between bundles
    vec3 cord = white * (0.96 + 0.26 * strand + 0.20 * tone);       // tendon: pearly, combed
    // outside the fibres' length the belly is still thick: there the flesh lies under the tendon's thin sheet, seen through it in streaks
    float thick = clamp((v_radius - v_size.y) / max(v_size.x - v_size.y, 1e-4), 0.0, 1.0), sheet = smoothstep(0.10, 0.90, 1.30 - 1.10 * thick + 0.9 * tone - 0.6 * tip + 0.9 * strand * show);
    vec3 under = flesh * (0.85 + 0.4 * tone);
    Surface s = surface(v_pos, N, mix(mix(under, cord, sheet), red, w));
    w = mix(1.0 - sheet, 1.0, w);            // from here on: how much of the surface is flesh
    s.n = normalize(N + W * (slope * mix(0.30, 0.55, w) + 0.22 * strand * show) + 0.05 * w * (T * swell.w + W * swell.x - W * 0.5));
    s.rough = mix(0.36, 0.47, w);
    s.f0 = 0.038;
    s.coat = mix(0.30, 0.85, w); s.coat_rough = mix(0.34, 0.17 + 0.16 * wet.x, w);
    s.cn = normalize(N + W * (0.30 * slope + 0.16 * strand * show) + show * w * (0.10 * (W * swell.y + T * swell.w) + 0.055 * (W * wet.y + T * wet.w)));       // the wet film follows the bundles and breaks the highlight up
    s.wrap = mix(vec3(0.22, 0.19, 0.15), vec3(0.42, 0.09, 0.06), w);
    s.fibre = vec4(T, mix(0.90, 0.45, w));
    s.cavity = 1.0 - (0.18 + 0.27 * w) * dent;
    s.color = mix(s.color, vec3(0.46, 0.30, 0.27) * u_tint, 0.28 * pow(1.0 - tilt, 3.0) * w);              // fascia seen edge on
    o = vec4(shade(s, visibility(s, z), vec4(0.0)), 1.0);
}
"""

SKY_FS = "#version 330\n#define FLOOR vec3(0.0)\n" + MATH_GLSL + HALL_GLSL + FRAME_GLSL + """
uniform sampler2D u_sky;
uniform float u_lod;
uniform vec3 u_disc;                         // radiance of the sun's disc
out vec4 o;
void main() {
    vec2 ndc = gl_FragCoord.xy * u_screen.xy * 2.0 - 1.0;
    vec3 v = vec3((ndc + u_unproj.zw) * u_unproj.xy, -1.0), d = normalize(transpose(mat3(u_view)) * v);
    float unsharp = log2(max(1.7 * u_lens.x * u_lens.y * float(textureSize(u_sky, 0).x) / (2.0 * PI), 1.0));
    if (u_room.x > 0.0) {                    // a hall as it looks from here, sharp
        mat2 T = mat2(u_room_at.z, -u_room_at.w, u_room_at.w, u_room_at.z);
        vec3 blur = vec3(2.0 * u_unproj.y * u_screen.y, 1.7 * u_lens.x, u_lens.y);
        o = vec4(hall(vec3(T * (u_eye.xy - u_room_at.xy), u_eye.z - u_floor.x), vec3(T * d.xy, d.z), u_room.xyz, blur).rgb, 1.0);
        return;
    }
    vec3 there = afar(u_eye.xyz, d);
    vec4 c = textureLod(u_sky, dir_uv(there) - vec2(u_floor.y, 0.0), max(u_lod, unsharp));
    if (u_back[0].w > 0.0) { o = vec4(mix(u_back[0].rgb, u_back[1].rgb, smoothstep(0.0, 0.75, d.z)), 1.0); return; }
    float a = acos(clamp(dot(there, u_key.xyz), -1.0, 1.0));
    o = vec4(min(c.rgb + u_disc * c.a * (1.0 - smoothstep(0.0042, 0.0052, a)), 400.0), 1.0);
}
"""

SHADOW_GLSL = f"const int KEY_MAP = {KEY_MAP}; const float SOFTEST = {SOFTEST};" + """
uniform sampler2D u_key_map, u_amb_map;
uniform sampler2DShadow u_key_cmp, u_amb_cmp;
const float OPEN = 0.99999;                  // where nothing was drawn a map holds 1: compared with less, it never blocks
bool all_in(vec2 c, float e) { return c.x > e && c.y > e && c.x < 1.0 - e && c.y < 1.0 - e; }
vec2 disc(float i, float n, float turn) { float r = sqrt((i + 0.5) / n), a = i * 2.39996323 + turn * 6.2831853; return r * vec2(cos(a), sin(a)); }
vec2 key_uv(vec2 c, int box) { const float edge = 0.5 / float(KEY_MAP); return vec2(0.5 * (clamp(c.x, edge, 1.0 - edge) + float(box)), c.y); }       // the two maps lie side by side
float key_light(vec3 p, vec3 n, float under, float turn) {         // under: how far light spreads below this surface [m]; a blocker that thin casts no shadow
    float nl = dot(n, u_key.xyz);
    if (nl < (under > 0.0 ? -0.35 : 0.0)) return 0.0;
    int box = 0;                             // the bodies' own, sharp; beyond its border, and now and then a little before it, the wide one
    vec3 c = (u_key_vp[0] * vec4(p + n * (2.0 * u_key_fit[0].w) + u_key.xyz * under, 1.0)).xyz * 0.5 + 0.5;
    if (min(min(c.x, c.y), 1.0 - max(c.x, c.y)) < (u_key_fit[1].x > 0.0 ? 0.04 * fract(turn * 13.0) : 0.0)) {
        if (u_key_fit[1].x <= 0.0) return 1.0;
        box = 1;
        c = (u_key_vp[1] * vec4(p + n * (2.0 * u_key_fit[1].w) + u_key.xyz * under, 1.0)).xyz * 0.5 + 0.5;
        if (any(lessThan(c.xy, vec2(0.0))) || any(greaterThan(c.xy, vec2(1.0)))) return 1.0;
    }
    vec4 fit = u_key_fit[box];
    // depth change per unit of map offset along this surface's plane, so a wide filter does not shadow the surface it is on
    vec3 m = mat3(u_key_vp[box]) * n, k = vec3(m.x * fit.x * fit.x, m.y * fit.y * fit.y, m.z * fit.z * fit.z);
    vec2 tilt = abs(k.z) > 1e-6 ? clamp(-vec2(k.x, k.y) / k.z, -3.0, 3.0) : vec2(0.0);
    float z = min(c.z, 0.9999), sum = 0.0, hits = 0.0, bias = 0.0015 / fit.z;
    vec2 metre = 1.0 / fit.xy;
    float search = min(max(u_key.w * z * fit.z, 3.0 * fit.w), SOFTEST);
    for (float i = 0.0; i < 14.0; ++i) {
        vec2 d = disc(i, 14.0, turn) * search * metre;
        float b = textureLod(u_key_map, key_uv(c.xy + d, box), 0.0).r;
        if (b < min(z + dot(d, tilt) - bias, OPEN)) { sum += b; hits += 1.0; }
    }
    if (hits < 0.5) return 1.0;
    float w = clamp(u_key.w * (z - sum / hits) * fit.z, 1.2 * fit.w, search), lit = 0.0;
    for (float i = 0.0; i < 20.0; ++i) {
        vec2 d = disc(i, 20.0, turn) * w * metre;
        lit += textureLod(u_key_cmp, vec3(key_uv(c.xy + d, box), min(z + dot(d, tilt) - bias, OPEN)), 0.0);
    }
    return lit / 20.0;
}

float sky_light(vec3 p, vec3 n, float turn) {            // share of the ambient light, drawn as directions from the dome, that reaches p
    float seen = 0.06, all = 0.06;
    vec3 q = p + n * (1.6 * u_amb_fit.z);
    float edge = 1.5 * u_amb_fit.z / u_amb_fit.x;
    for (int i = 0; i < 16; ++i) {
        float nl = dot(n, u_amb_dir[i].xyz);
        if (nl <= 0.0) continue;
        vec3 c = (u_amb_vp[i] * vec4(q, 1.0)).xyz * 0.5 + 0.5;
        float v = 1.0;
        if (all_in(c.xy, edge)) {
            vec2 tile = vec2(i & 3, i >> 2), d = disc(5.0 * fract(turn + float(i) * 0.381966), 5.0, fract(turn * 7.0 + float(i) * 0.7549));
            float z = min(c.z, 0.9999), bias = (0.006 + 0.004 / max(nl, 0.2)) / u_amb_fit.y;
            float b = textureLod(u_amb_map, (clamp(c.xy + d * 0.05 / u_amb_fit.x, edge, 1.0 - edge) + tile) * 0.25, 0.0).r;       // the blocker sets how far the light spreads
            float w = clamp((z - b) * u_amb_fit.y, 0.02, 1.2) * u_amb_fit.w / u_amb_fit.x;
            for (float k = 0.0; k < 3.0; ++k) {
                vec2 e = disc(k, 3.0, fract(turn + float(i) * 0.7549)) * w;
                v = k == 0.0 ? 0.0 : v;
                v += textureLod(u_amb_cmp, vec3((clamp(c.xy + e, edge, 1.0 - edge) + tile) * 0.25, z - bias - length(e) * u_amb_fit.x * 0.5 / u_amb_fit.y), 0.0) / 3.0;
            }
        }
        seen += nl * v;
        all += nl;
    }
    return seen / all;
}
"""

VIS_FS = "#version 330\n" + MATH_GLSL + FRAME_GLSL + SHADOW_GLSL + """
uniform sampler2D u_gbuf;
uniform float u_reach;                       // ambient occlusion radius [m]
out vec4 o;
float grain(float k) { return fract(gl_FragCoord.x * 0.7548776662466927 + gl_FragCoord.y * 0.5698402909980532 + u_screen.z + k * 0.618033988749895); }   // plastic-number lattice
vec3 eye_pos(vec2 uv, float z) { return vec3((uv * 2.0 - 1.0 + u_unproj.zw) * u_unproj.xy * z, -z); }

float nearby(vec2 uv, vec3 p, vec3 n) {      // ground-truth ambient occlusion: horizons in screen-space slices
    vec3 V = normalize(-p);
    float px = u_reach / (-p.z * u_unproj.y * u_screen.y * 2.0), sum = 0.0, t0 = grain(3.0), t1 = grain(4.0);
    if (px < 1.5) return 1.0;
    px = min(px, 0.25 / u_screen.y);
    const float SLICES = 3.0, STEPS = 4.0;
    for (float s = 0.0; s < SLICES; ++s) {
        float phi = (s + t0) / SLICES * PI;
        vec2 w = vec2(cos(phi), sin(phi));
        vec3 D = vec3(w, 0.0), ortho = D - dot(D, V) * V, axis = normalize(cross(ortho, V)), pn = n - axis * dot(n, axis);
        float len = length(pn), cn = clamp(dot(pn, V) / max(len, 1e-5), 0.0, 1.0), g = sign(dot(ortho, pn)) * acos(cn);
        float low0 = cos(g + 0.5 * PI), low1 = cos(g - 0.5 * PI), h0 = low0, h1 = low1;
        for (float k = 0.0; k < STEPS; ++k) {
            float r = (k + fract(t1 + s * 0.618034 + k * 0.7548777)) / STEPS;
            vec2 off = w * (r * r * px + 1.3);
            for (int side = 0; side < 2; ++side) {
                ivec2 q = ivec2(gl_FragCoord.xy + (side == 0 ? off : -off));
                vec2 uq = (vec2(q) + 0.5) * u_screen.xy;
                if (any(lessThan(uq, vec2(0.0))) || any(greaterThan(uq, vec2(1.0)))) continue;
                vec3 d = eye_pos(uq, texelFetch(u_gbuf, q, 0).a) - p;
                float l = length(d), k2 = clamp((u_reach - l) / (0.615 * u_reach), 0.0, 1.0), c = dot(d / max(l, 1e-6), V);
                if (side == 0) h0 = max(h0, mix(low0, c, k2)); else h1 = max(h1, mix(low1, c, k2));
            }
        }
        float a0 = -acos(clamp(h1, -1.0, 1.0)), a1 = acos(clamp(h0, -1.0, 1.0));
        sum += len * ((cn + 2.0 * a0 * sin(g) - cos(2.0 * a0 - g)) + (cn + 2.0 * a1 * sin(g) - cos(2.0 * a1 - g))) * 0.25;
    }
    return clamp(pow(max(sum, 0.0) / SLICES, 1.4), 0.03, 1.0);
}

void main() {
    vec4 g = texelFetch(u_gbuf, ivec2(gl_FragCoord.xy), 0);
    if (g.a > 1e4) { o = vec4(1.0); return; }
    float len = length(g.xyz), under = len < 0.6 ? 0.012 : len < 0.85 ? 0.003 : 0.0;
    vec2 uv = gl_FragCoord.xy * u_screen.xy;
    vec3 n = normalize(g.xyz), e = eye_pos(uv, g.a), p = transpose(mat3(u_view)) * (e - u_view[3].xyz);
    o = vec4(nearby(uv, e, mat3(u_view) * n), sky_light(p, n, grain(2.0)), key_light(p, n, under, grain(1.0)), 1.0);
}
"""

SMOOTH_FS = "#version 330\n" + """
uniform sampler2D u_vis, u_gbuf;
uniform int u_step;
out vec4 o;
void main() {                                // an a-trous step that stops at edges (after Dammertz et al. 2010, here with a bell-shaped kernel and the distance from the pixel's plane)
    ivec2 p = ivec2(gl_FragCoord.xy), top = textureSize(u_vis, 0) - 1;
    vec4 g = texelFetch(u_gbuf, p, 0), sum = vec4(0.0);
    vec3 n = normalize(g.xyz);
    float all = 0.0;
    if (g.a > 1e4) { o = vec4(1.0); return; }
    vec2 slope = vec2(dFdx(g.a), dFdy(g.a));
    slope = length(slope) < 0.03 * g.a ? slope : vec2(0.0);
    for (int y = -2; y <= 2; ++y) for (int x = -2; x <= 2; ++x) {
        ivec2 q = clamp(p + ivec2(x, y) * u_step, ivec2(0), top);
        vec4 k = texelFetch(u_gbuf, q, 0);
        float w = exp(-0.35 * float(x * x + y * y)) * exp(-abs(k.a - g.a - dot(slope, vec2(q - p))) / (0.006 * g.a)) * pow(max(dot(normalize(k.xyz + 1e-6), n), 0.0), 12.0) + (x == 0 && y == 0 ? 1e-4 : 0.0);
        sum += w * texelFetch(u_vis, q, 0);
        all += w;
    }
    o = sum / all;
}
"""

RESOLVE_FS = """#version 330
uniform sampler2DMS u_src;
uniform int u_samples;
uniform float u_gain;
out vec4 o;
void main() {                                // light adds up, as on a sensor; a sample brighter than white weighs as white, so a glint leaves no string of dots
    o = vec4(0.0);
    for (int i = 0; i < u_samples; ++i) {
        vec3 c = texelFetch(u_src, ivec2(gl_FragCoord.xy), i).rgb;
        c = max(c, 0.0);                     // also drops a stray not-a-number
        o += vec4(c, 1.0) / max(1.0, u_gain * max(c.r, max(c.g, c.b)));
    }
}
"""
COPY_FS = "#version 330\nuniform sampler2D u_src;\nout vec4 o;\nvoid main() { vec4 c = texelFetch(u_src, ivec2(gl_FragCoord.xy), 0); o = vec4(c.rgb / c.a, 1.0); }\n"
DOWN_FS = """#version 330
uniform sampler2D u_src;
uniform int u_first;
out vec4 o;
vec3 block(vec2 at) {                        // the mean of the 4 x 4 pixels about a corner, by four reads between pixels
    vec3 c = vec3(0.0);
    for (int i = 0; i < 4; ++i) c += min(textureLod(u_src, (at + vec2((i & 1) * 2 - 1, (i & 2) - 1)) / vec2(textureSize(u_src, 0)), 0.0).rgb, 60.0);
    return 0.25 * c;
}
void main() {                                // overlapping blocks, half the weight on the middle one, so a moving light does not pulse (after Jimenez 2014)
    vec3 sum = vec3(0.0);
    float all = 0.0;
    for (int i = -1; i < 4; ++i) {
        vec3 c = block(gl_FragCoord.xy * 2.0 + (i < 0 ? vec2(0.0) : vec2((i & 1) * 2 - 1, (i & 2) - 1)));
        float w = (i < 0 ? 0.5 : 0.125) / (u_first == 1 ? 1.0 + dot(c, vec3(0.2126, 0.7152, 0.0722)) : 1.0);       // the first level holds bright pixels back, or they flash
        sum += w * c;
        all += w;
    }
    o = vec4(sum / all, 1.0);
}
"""
UP_FS = """#version 330
uniform sampler2D u_src;
uniform vec2 u_px;                           // one pixel of the target
out vec4 o;
void main() {
    vec2 uv = gl_FragCoord.xy * u_px, r = 1.0 / vec2(textureSize(u_src, 0));
    vec3 s = vec3(0.0);
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) s += textureLod(u_src, uv + r * vec2(x, y), 0.0).rgb * float((2 - abs(x)) * (2 - abs(y)));
    o = vec4(s / 16.0, 1.0);
}
"""
FINISH_FS = "#version 330\n" + MATH_GLSL + """
uniform sampler2D u_hdr, u_bloom, u_depth;
uniform float u_gain, u_glow, u_vignette, u_contrast, u_grain;
uniform int u_picture;
uniform vec3 u_tone;                         // white balance
out vec4 o;
vec3 neutral(vec3 c) {                       // Khronos PBR Neutral: colours unchanged up to 0.76, highlights rolled off toward white
    const float start = 0.8 - 0.04, d = 1.0 - start;
    float x = min(c.r, min(c.g, c.b));
    c -= x < 0.08 ? x - 6.25 * x * x : 0.04;
    float peak = max(c.r, max(c.g, c.b));
    if (peak < start) return c;
    float np = 1.0 - d * d / (peak + d - start), g = 1.0 - 1.0 / (0.15 * (peak - np) + 1.0);
    return mix(c * np / peak, vec3(np), g);
}
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec2 size = vec2(textureSize(u_hdr, 0)), uv = gl_FragCoord.xy / size, q = (uv - 0.5) * vec2(size.x / size.y, 1.0);
    vec3 c = mix(texelFetch(u_hdr, p, 0).rgb, textureLod(u_bloom, uv, 0.0).rgb, u_glow) * u_gain * u_tone;
    c *= 1.0 - u_vignette * smoothstep(0.25, 1.1, length(q));
    c = 0.18 * pow(max(c, 0.0) / 0.18, vec3(u_contrast));
    c = clamp(neutral(c), 0.0, 1.0);
    c = mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722)), n = 0.0;                      // film grain: a little wider than a pixel, strongest in the mid tones
    for (int i = 0; i < 4; ++i) n += (hash3(ivec3(p + ivec2(i & 1, i >> 1), 2 * u_picture)).y - 0.5) * (i == 0 ? 0.55 : 0.30);
    c += u_grain * n * 2.0 * sqrt(max(l * (1.0 - l), 0.0));
    o = vec4(c + (hash3(ivec3(p, 2 * u_picture + 1)).x - 0.5) / 255.0, 1.0);
    gl_FragDepth = texelFetch(u_depth, p, 0).r;
}
"""


@lru_cache(maxsize=1)
def dfg_table(n: int = 64, samples: int = 256) -> np.ndarray:
    """(n, n, 2) float32: the split-sum scale terms over (n.v along x, perceptual roughness along y), GGX with the height-correlated Smith term."""
    nv = ((np.arange(n) + 0.5) / n)[None, :, None]
    a = np.maximum(((np.arange(n) + 0.5) / n) ** 2, 0.002)[:, None, None]
    x, phi = (np.arange(samples) + 0.5) / samples, 2 * np.pi * ((np.arange(samples) * 0.61803398875) % 1.0)
    c = np.sqrt((1 - x) / (1 + (a * a - 1) * x))
    s = np.sqrt(1 - c * c)
    vh = np.maximum(np.sqrt(1 - nv * nv) * s * np.cos(phi) + nv * c, 1e-6)
    nl = 2 * vh * c - nv
    on = nl > 0
    nl = np.where(on, nl, 1.0)
    v = 0.5 / (nl * np.sqrt(nv * nv * (1 - a * a) + a * a) + nv * np.sqrt(nl * nl * (1 - a * a) + a * a))
    g = np.where(on, 4 * v * nl * vh / c, 0.0)
    return np.stack([(g * (1 - vh) ** 5).mean(axis=2), g.mean(axis=2)], axis=-1).astype("f4")


def not_world(poses: np.ndarray) -> np.ndarray:
    """(..., B) which of the bodies posed (..., B, 7) are not the world, which a record holds as one more body, at the origin and never turned: the
    middle of the others is where the figure is. All of them when there is nothing else."""
    own = (poses != np.array([0, 0, 0, 1, 0, 0, 0], poses.dtype)).any(axis=-1)
    return own | ~own.any(axis=-1, keepdims=True)


def _light_axes(d: np.ndarray) -> np.ndarray:
    """(N, 3) directions toward the lights -> (N, 3, 3) their axes as rows: right, up, toward the light."""
    x, y, z = d.T
    o = np.zeros(len(d))
    r = np.where(np.abs(z)[:, None] > 0.95, np.stack([z, o, -x], axis=1), np.stack([-y, x, o], axis=1))      # across y for a steep light, else across z
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    return np.stack([r, np.cross(d, r), d], axis=1)


def _set(prog, **values) -> None:
    for k, v in values.items():
        member = prog.get(k, None)
        if member is not None:
            member.value = v


class Realistic:
    """Draws one Scene in one place. `subframes` renders are averaged into each picture (1 while the viewer moves; a still picture keeps refining)."""

    def __init__(self, scene, place, subframes: int = 1):
        self.scene, self.ctx, self.place, self.subframes = scene, scene.ctx, place, int(subframes)
        self.yaw: Optional[float] = None                              # azimuth of the place's x axis; None: the line of sight of the first picture
        self.aperture = 0.0                                           # lens radius [m]: what is off the bodies' distance blurs, with subframes > 1 or in a still view
        self.shutter = 0.0                                            # exposure time [s]: what moves blurs, with subframes > 1
        self.most = 0                                                 # a picture may take up to so many renders where something goes far across it meanwhile
        self.renders = self.subframes                                 # how many this one takes
        self.camera_motion = None                                     # a camera that moves meanwhile: (frame, opens, closes) -> clip time in frames -> (view, eye, proj)
        self.refine = 0                                               # pictures already averaged into a still view
        self.at: Optional[tuple] = None                               # the middle of the place's field (x, y), and the azimuth of its length if it is not the place's own
        self.props: Optional[P.Props] = None                          # the solid markers of the picture
        self.ends, self.end_at, self.stood = [], [], None             # what stands at the field's two ends, where these are, and where the field lay then
        self.standing, self.in_view, self.far = None, [True] * 2, [0.0] * 2        # what holds it, as `hulls`; which end the camera in use can see; how far each is from the bodies [m]
        self.people, self.pictures, self.cut = [], None, 0            # the dressed bodies as (person, extra clip or None, skin mode), their textures, which half is open (1: the left, 0: not chosen yet)
        ctx = self.ctx
        self.frame_ubo = ctx.buffer(reserve=self._pack_size(), dynamic=True)
        self.floor_z = scene.ground_z                                 # the ground of the simulation
        self.layer = place.soft + place.water                         # what is seen lies this much above it: the feet sink into it
        tall = 1.7 * place.grass
        self.traces = G.Traces(ctx, max(self.layer, tall), recover=0.05 if place.grass else 0.0, water=place.water > 0.0) if self.layer + tall > 0.0 else None
        self.dome = place.dome(ctx)
        self.sky_light = _SkyLight(self.dome)
        self.key_dir0 = self.dome.sun_dir
        path = self._middle(np.arange(len(scene.poses)))              # a photo is taken half-way along the clip
        path = path[np.isfinite(path).all(axis=1)]                    # NaN where the simulation blew up
        self.spot = 0.5 * (path.min(axis=0) + path.max(axis=0)) if len(path) else np.zeros(2)
        self.key_rgb, self.key_disc = self.dome.sun_rgb, place.studio is None
        up = self.dome.irradiance((0, 0, 1)) + self.key_rgb * max(self.key_dir0[2], 0.0)
        side = self.dome.irradiance((self.key_dir0[0], self.key_dir0[1], 0.0)) + self.key_rgb * np.hypot(*self.key_dir0[:2])
        self.gain = place.exposure * np.pi / float(np.mean(0.5 * (up + side)))
        self.back = np.zeros((2, 4)) if place.backdrop is None else np.array([[*(np.asarray(c) / self.gain), 1.0] for c in place.backdrop])
        self._programs()
        self._maps()
        self.size, self.targets = None, {}

    def _middle(self, f) -> np.ndarray:
        """The middle (x, y) of the clip's bodies at frame f, or (F, 2) for an array of frames."""
        poses = self.scene.poses[f][..., self.scene.clip.figure, :]
        return poses[..., :2].mean(axis=-2, where=not_world(poses)[..., None])

    def moved(self, place) -> "Realistic":
        """The same bodies and people in another place."""
        new = Realistic(self.scene, place, self.subframes)
        for k in ("aperture", "shutter", "most", "camera_motion", "people", "pictures", "cut"):
            setattr(new, k, getattr(self, k))
        new.prog.update({k: p for k, p in self.prog.items() if k not in new.prog})          # what draws the people knows no place
        return new

    def show_backdrop(self, horizon, zenith) -> None:
        """Two display colours in the place of the surroundings one sees; the light and the reflections stay the place's."""
        self.back = np.array([[*self._light_of(c), 1.0] for c in (horizon, zenith)])

    def _light_of(self, colour) -> np.ndarray:
        """The light that FINISH_FS shows as a display colour: its curves run backwards. White ends a little short of 1, which only endless light reaches."""
        c = np.asarray(colour, float)
        c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        start, d = 0.76, 0.24                                         # Khronos PBR Neutral, from its end to its beginning
        c = c * min(1.0, 0.93 / max(c.max(), 1e-6))
        top = c.max()
        if top >= start:
            peak = d * d / (1.0 - top) - d + start
            g = 1.0 - 1.0 / (0.15 * (peak - top) + 1.0)
            c = (c - g * top) / (1.0 - g) * peak / top
        low = max(c.min(), 0.0)
        c = np.maximum(c, 0.0) + (0.4 * np.sqrt(low) - low if low < 0.04 else 0.04)
        return 0.18 * (c / 0.18) ** (1.0 / self.place.contrast) / (self.gain * np.asarray(self.place.tone))

    # --- resources
    def _programs(self) -> None:
        ctx = self.ctx
        place = self.place
        rigid_vs = RIGID_VS.replace("LAWN", place.lawn)
        lawn = place.lawn + place.blades + f"const float BLADE = {place.grass};" + G.TURF_GLSL
        floor_fs = "#version 330\n" + LIGHT_GLSL + G.TRACES_GLSL + places.HEAD + (lawn if place.grass else "") + place.ground + FLOOR_FS
        self.prog = {
            "rigid_lit": (rigid_vs, BONE_FS.replace("SHADOWS", SHADOW_GLSL)), "rigid_g": (rigid_vs, GBUF_FS), "rigid_shadow": (rigid_vs, SHADOW_FS), "rigid_tiles": (TILED(rigid_vs), SHADOW_FS),
            "tube_lit": (TUBE_VS, MUSCLE_FS.replace("SHADOWS", SHADOW_GLSL)), "tube_g": (TUBE_VS, GBUF_FS), "tube_shadow": (TUBE_VS, SHADOW_FS), "tube_tiles": (TILED(TUBE_VS), SHADOW_FS),
            "floor_lit": (FLOOR_VS, floor_fs), "floor_g": (FLOOR_VS, GBUF_FS),
            "sky": (FULLSCREEN_VS, SKY_FS), "vis": (FULLSCREEN_VS, VIS_FS), "smooth": (FULLSCREEN_VS, SMOOTH_FS), "copy": (FULLSCREEN_VS, COPY_FS), "resolve": (FULLSCREEN_VS, RESOLVE_FS),
            "down": (FULLSCREEN_VS, DOWN_FS), "up": (FULLSCREEN_VS, UP_FS), "finish": (FULLSCREEN_VS, FINISH_FS)}
        if place.soft:
            self.prog.update(soft_lit=(SOFT_VS, floor_fs), soft_g=(SOFT_VS, GBUF_FS))
        if self.traces is not None:
            self.prog["rigid_tread"] = (G.RIGID_TREAD_VS, G.TREAD_FS, G.TREAD_GS)
        if place.grass:
            self.prog["grass"] = ("#version 330\n" + MATH_GLSL + FRAME_GLSL + G.TRACES_GLSL + SHADOW_GLSL + G.GRASS_VS_HEAD + place.lawn + GRASS_LIGHT + G.GRASS_VS,
                                  "#version 330\n" + LIGHT_GLSL + lawn + G.GRASS_FS)
        self.prog = {k: self._program(*stages) for k, stages in self.prog.items()}
        for p in self.prog.values():
            _set(p, u_soft=1.0, u_seg=float(B.TUBE_SEG))
        _set(self.prog["tube_g"], u_soft=0.5)
        self.full = {k: ctx.vertex_array(self.prog[k], []) for k in ("sky", "vis", "smooth", "resolve", "copy", "down", "up", "finish")}
        self.floor_vao = {k: ctx.vertex_array(self.prog[k], []) for k in ("floor_lit", "floor_g", "soft_lit", "soft_g") if k in self.prog}
        self.grass = G.Grass(ctx, self.prog["grass"], place.grass) if place.grass else None
        for p in self.prog.values():
            _set(p, u_layer=self.layer, u_pool=place.pool, u_mirrors=int(place.mirror > 0.0), u_cells=float(SOFT_N))
        if self.grass is not None:                                    # the ground lies at the blades' feet; the map reaches up to their tips
            _set(self.prog["grass"], u_layer=self.traces.layer)
        s = self.scene
        for rig in [s._rig] + [x["rig"] for x in s._extras]:
            self.add_rig(rig)
        for tubes in [s._tubes] + [x["tubes"] for x in s._extras]:
            self.add_tubes(tubes)

    def _program(self, vs: str, fs: str, gs: Optional[str] = None):
        p = self.ctx.program(vertex_shader=vs, geometry_shader=gs, fragment_shader=fs)
        for block, at in (("Frame", 1), ("Bones", 2), ("Before", 3)):
            if block in p:
                p[block].binding = at
        _set(p, **UNIT, **person.UNIT, u_least=0.999, u_lift=self.layer or 0.6 * self.place.grass, u_panel=P.PANEL_UNIT)
        return p

    def take(self, things: list, frame: int) -> None:
        """The solid markers of the picture of this frame (markers.py)."""
        if self.props is None:
            if not things:
                return
            self._sheer_programs()
            self.props = P.Props(self.ctx, self.prog)
        self.props.set(things, frame, float(self.scene.clip.dt), self.floor_z)

    def _sheer_programs(self) -> None:
        """What draws markers one can see through, and panels."""
        if "sheer_lit" not in self.prog:
            lit = BONE_FS.replace("SHADOWS", SHADOW_GLSL).replace("\n", "\n#extension GL_ARB_sample_shading : enable\n#define SHEER\n", 1)
            vs, shadow = RIGID_VS.replace("LAWN", self.place.lawn), "#version 330\n" + MATH_GLSL + FRAME_GLSL + P.SHEER_SHADOW_FS
            for k, *stages in (("sheer_lit", vs, lit), ("panel_lit", vs, lit.replace("SHEER\n", "SHEER\n#define PANEL\n", 1)), ("glass_lit", vs, lit.replace("SHEER\n", "PANE\n", 1)), ("sheer_shadow", vs, shadow), ("sheer_tiles", TILED(vs), shadow),
                                ("sheer_veil", vs, "#version 330\n" + MATH_GLSL + FRAME_GLSL + P.VEIL_FS)):
                self.prog[k] = self._program(*stages)
                _set(self.prog[k], u_least=0.0, u_done=1)

    def dress(self, figure: str) -> None:
        """Put a person around every body that has none yet for this skin mode (Scene.set_skin)."""
        s = self.scene
        if self.pictures is None:
            self.pictures = person.Pictures(self.ctx, s.skin_picture)
            light, surface, strand = "#version 330\n#define SHADOWED\n" + LIGHT_GLSL + SHADOW_GLSL, "#version 330\n" + FRAME_GLSL + VIEW_GLSL + person.PERSON_VS, "#version 330\n" + FRAME_GLSL + VIEW_GLSL + hair.STRAND_VS
            self.prog.update({k: self._program(*stages) for k, *stages in (
                ("skin_lit", surface, light + person.LIT_FS), ("skin_g", surface, "#version 330\n" + FRAME_GLSL + person.G_FS), ("skin_shadow", surface, person.SHADOW_FS), ("skin_tiles", TILED(surface), person.SHADOW_FS), ("skin_tread", G.SKIN_TREAD_VS, G.TREAD_FS, G.TREAD_GS),
                ("hair_lit", strand, light.replace("\n", "\n#extension GL_ARB_sample_shading : enable\n", 1) + COVER_GLSL + hair.STRAND_FS), ("hair_shadow", strand, hair.SHADOW_FS))})
            _set(self.prog["hair_lit"], u_dye=hair.DYE)
        for owner in [None] + s._extras:
            if any(o is owner and k == figure for _, o, k in self.people):
                continue
            clip, rig, act, poses = (s.clip, s._rig, s.activation, s.poses) if owner is None else (owner["clip"], owner["rig"], owner["activation"], owner["poses"])
            p = person.Person(self.ctx, clip.header.get("model"), rig.geoms, None if act is None else act.mean(axis=0), poses[np.linspace(0, len(poses) - 1, 9).astype(int)], figure, s.muscle_style,
                              s.clothes if owner is None and figure != "glass" else None)
            for k in ("skin_lit", "skin_g", "skin_shadow", "skin_tiles", "skin_tread"):
                p.add_program(k, self.prog[k])
            for k in ("hair_lit", "hair_shadow") if p.hair is not None else ():
                p.hair.add_program(k, self.prog[k])
            rig.covered, rig.side = np.isin(rig.body, list(p.covered)) & rig.bone, p.geom_side * rig.bone
            self.people.append((p, owner, figure))

    def _worn(self) -> list:
        """(person, extra clip or None) of the figures the skin mode shows."""
        return [(p, o) for p, o, figure in self.people if figure == self.scene.skin]

    def in_sight(self, owner) -> np.ndarray:
        """(M,) the muscles of a clip (`owner`: an extra one or None) that its half dressed person leaves in sight: all but those of the dressed side."""
        return next(p for p, o in self._worn() if o is owner).muscle_side * self.cut >= 0

    def add_rig(self, rig) -> None:
        if rig.geoms:
            for k in ("rigid_lit", "rigid_g", "rigid_shadow", "rigid_tread"):
                if k in self.prog:
                    rig.batch.add_program(k, self.prog[k])
            size = max(float(np.ptp(self.scene.poses[0][self.scene.clip.figure, :3], axis=0).max()), 2.0 * float(np.median(rig.reach)))       # a record may hold a single body
            rig.thin(size / 200)                                      # about two texels of the ambient directions' maps
            for k in ("rigid_shadow", "rigid_tiles"):
                rig.rough.add_program(k, self.prog[k])

    def add_tubes(self, tubes) -> None:
        for k in ("tube_lit", "tube_g", "tube_shadow", "tube_tiles"):
            tubes.add_program(k, self.prog[k], AMBIENT if k == "tube_tiles" else 1)

    def _maps(self) -> None:
        ctx = self.ctx
        self.key_map, self.amb_map = ctx.depth_texture((2 * KEY_MAP, KEY_MAP)), ctx.depth_texture((4 * TILE, 4 * TILE))
        self.key_fbo, self.amb_fbo = (ctx.framebuffer(depth_attachment=t) for t in (self.key_map, self.amb_map))
        self.raw = ctx.sampler(repeat_x=False, repeat_y=False, filter=(ctx.NEAREST, ctx.NEAREST))
        self.cmp = ctx.sampler(repeat_x=False, repeat_y=False, filter=(ctx.LINEAR, ctx.LINEAR), compare_func="<=")
        self.dfg = ctx.texture((64, 64), 2, data=dfg_table().tobytes(), dtype="f4")
        self.dfg.repeat_x = self.dfg.repeat_y = False

    def _resize(self, w: int, h: int, samples: int) -> None:
        if self.size == (w, h, samples):
            return
        ctx, T = self.ctx, self.targets
        for x in T.values():
            x.release()
        T.clear()
        self.size, self.refine = (w, h, samples), 0
        tex = lambda size, c, dtype: ctx.texture(size, c, dtype=dtype)
        T["ms_color"], T["ms_depth"] = ctx.texture((w, h), 4, samples=samples, dtype="f2"), ctx.depth_renderbuffer((w, h), samples=samples)
        T["ms"] = ctx.framebuffer(color_attachments=[T["ms_color"]], depth_attachment=T["ms_depth"])
        T["hdr_t"], T["sum_t"], T["gbuf_t"], T["depth_t"] = tex((w, h), 4, "f2"), tex((w, h), 4, "f4"), tex((w, h), 4, "f4"), ctx.depth_texture((w, h))
        T["depth_t"].compare_func = ""
        T["gbuf_t"].filter = (ctx.NEAREST, ctx.NEAREST)
        T["hdr"], T["sum"] = ctx.framebuffer(color_attachments=[T["hdr_t"]]), ctx.framebuffer(color_attachments=[T["sum_t"]])
        T["gbuf"] = ctx.framebuffer(color_attachments=[T["gbuf_t"]], depth_attachment=T["depth_t"])
        T["done_t"] = tex((w, h), 4, "f1")
        T["done"] = ctx.framebuffer(color_attachments=[T["done_t"]])
        for k in ("vis0", "vis1"):
            T[k + "_t"] = tex((w, h), 4, "f1")
            T[k] = ctx.framebuffer(color_attachments=[T[k + "_t"]])
        if self.place.mirror:
            size = (max(int(w * self.place.mirror), 1), max(int(h * self.place.mirror), 1))
            T["mirror_t"], T["mirror_d"] = tex(size, 4, "f2"), ctx.depth_renderbuffer(size)
            T["mirror"] = ctx.framebuffer(color_attachments=[T["mirror_t"]], depth_attachment=T["mirror_d"])
            T["mirror_t"].repeat_x = T["mirror_t"].repeat_y = False
        self.levels = 0
        while self.levels == 0 or min(w, h) >> (self.levels + 1) >= 8 and self.levels < 7:
            self.levels += 1
            for k in ("down", "up"):
                T[f"{k}{self.levels}_t"] = t = tex((max(w >> self.levels, 1), max(h >> self.levels, 1)), 4, "f2")
                t.repeat_x = t.repeat_y = False
                T[f"{k}{self.levels}"] = ctx.framebuffer(color_attachments=[t])

    # --- the frame's constants
    @staticmethod
    def _pack_size() -> int:
        return 4 * (16 * 4 + 16 * AMBIENT + 4 * AMBIENT + 4 * 9 + 4 * 17)

    def lay(self, yaw: Optional[float], at: Optional[tuple]) -> None:
        """Turn the place, and put its field somewhere: RenderOptions.place_yaw and place_at."""
        f = self.place.field
        self.yaw, self.at = None if yaw is None else float(yaw), None if at is None else tuple(float(x) for x in at)
        if at is None:
            return
        assert f is not None, f"place_at: {self.place.label!r} has no field; one of {', '.join(k for k, p in places.PLACES.items() if p.field is not None)}"
        assert len(self.at) in (2, 3) and np.isfinite(self.at).all(), f"place_at is (x, y) or (x, y, azimuth), got {at}"
        if self.place.room is not None and len(self.at) == 3:         # the walls stand along its lines, and the lamps hang from the roof
            assert yaw is None, "in a room place_yaw and the azimuth in place_at say the same thing: give one of them"
            self.yaw, self.at = self.at[2] - f.turn, self.at[:2]

    def field(self) -> tuple:
        """Where the place's field lies: (x, y of its middle, azimuth of its length)."""
        f, at = self.place.field, self.at
        if f is None:
            return 0.0, 0.0, 0.0
        a = at[2] if at is not None and len(at) == 3 else 0.0 if f.turn is None else self.yaw + f.turn
        x, y = at[:2] if at is not None else (0.0, 0.0) if f.turn is None else self.spot + f.ahead * np.array([np.cos(a), np.sin(a)])
        return float(x), float(y), float(a)

    def _stand(self) -> None:
        """Set up what stands at the two ends of the place's field."""
        things = None if self.place.field is None else self.place.field.things
        if things is None or self.stood == (at := self.field()):
            return
        self.stood = at
        self._sheer_programs()
        self.ends, self.end_at, held = self.ends or [P.Props(self.ctx, self.prog) for _ in range(2)], [], []
        for end, a in zip(self.ends, (at[2], at[2] + np.pi)):
            c, s = np.cos(a), np.sin(a)
            self.end_at.append(np.array([at[0] + self.place.field.half * c, at[1] + self.place.field.half * s, self.floor_z]))
            end.set(things(), 0, 0.0, 0.0, np.array([[c, -s, 0.0, at[0]], [s, c, 0.0, at[1]], [0.0, 0.0, 1.0, self.floor_z], [0.0, 0.0, 0.0, 1.0]]))
            held += [P.about(h, np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])) if g.mesh[0] == "cord" else h for g, h in zip(end.groups, end.pose(0.0))]
        self.standing = tuple(np.concatenate(x) for x in zip(*held))
        self.first_end = len(self.standing[2]) // 2                   # how many of them are the first end's

    def _look(self, vp: np.ndarray) -> None:
        """Find out which of the field's ends the camera `vp` can see."""
        if self.ends:
            (at, _, reach), sides = self.standing, vp[3] + SIDES @ vp[:2]
            normal = sides[:, :3]
            inside = (at @ normal.T + sides[:, 3] + reach[:, None] * np.sqrt((normal * normal).sum(axis=1)) > 0.0).all(axis=1)
            self.in_view = [inside[:self.first_end].any(), inside[self.first_end:].any()]

    def _plain(self) -> float:
        """How far one sees the ground go in open country [m]; 0: a backdrop, a photo or walls end it."""
        return 0.0 if self.back.any() else self.place.plain

    def _room(self) -> np.ndarray:
        """The walls and the field for the shaders: (half length, half width, height, 0, middle x and y, cosine and sine of the length's azimuth), and the last four
        once more for the field. Bodies that come close to a wall push the room along."""
        x, y, a = self.field()
        middle, turn = np.array([x, y]), np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        if self.place.room is None or self.back.any():
            return np.array([0.0, 0.0, 0.0, self._plain(), *np.zeros(4), *middle, *turn[0]])
        size = np.array(self.place.room)
        off, free = turn @ (self.actor[:2] - middle), size[:2] - ROOM_FREE
        return np.array([*size, 0.0, *(middle + (off - np.clip(off, -free, free)) @ turn), *turn[0], *middle, *turn[0]])

    def _upload(self, c: dict) -> np.ndarray:
        """Hand the shaders the block Frame for a render with this camera (`_camera`); returns it."""
        cols = lambda m: np.asarray(m, "f4").T.reshape(-1)
        out = [cols(c["vp"]), cols(c["view"]), self.key_vp.transpose(0, 2, 1).reshape(-1), self.amb_vp.transpose(0, 2, 1).reshape(-1)]
        sh = _turn_sh(self.dome.sh, self.yaw)
        out += [np.c_[self.amb_dir, np.zeros(AMBIENT)].reshape(-1), np.c_[sh, np.zeros(9)].reshape(-1)]
        out += [np.array([*c["eye"], c["time"]]), np.array([*self.key_dir, self.dome.sun_tan]), np.array([*self.key_rgb, float(self.key_disc)]),
                np.array(c["screen"]), self.key_fit.reshape(-1), self.amb_fit, np.array([self.floor_z, self.yaw / (2 * np.pi), self.place.haze, 0.0]), np.array(c["unproj"]), self.actor, self.back.reshape(-1), np.array([*self.spot, self.place.height, 0.0]),
                np.array([self.lens * c["lens_share"], 1.0 / self.focus, c["render"], 0.0]), self._room()]
        data = np.concatenate(out).astype("f4")
        assert data.nbytes == self._pack_size(), (data.nbytes, self._pack_size())
        self._load(data)
        return data

    def _load(self, data: np.ndarray) -> None:
        self.frame_ubo.write(data.tobytes())
        self.frame_ubo.bind_to_uniform_block(1)

    def _fit_lights(self, phase: int) -> None:
        """The light's boxes. The key light's first one, in its own axes, and those of the ambient directions, about a ball, hold the bodies, and grow by up
        to NEAR toward things that come close; the key light's second one holds all things within REACH as well, and is there only if the first one leaves
        some out. Along the light a box reaches down to the floor: how far a shadow falls sets how soft it is, and across it holds the soft edges."""
        p, r = self.casters
        lo, hi = (p - r[:, None]).min(axis=0), (p + r[:, None]).max(axis=0)
        center = 0.5 * (lo + hi)
        radius = float((np.linalg.norm(p - center, axis=1) + r).max()) + 0.05
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        self.key_dir = turn @ self.key_dir0
        self.amb_dir = self.sky_light.draw(AMBIENT, phase) @ turn.T
        R = _light_axes(np.concatenate([self.key_dir[None], self.amb_dir]))
        q = (p - center) @ R[0].T
        fall = lambda top: np.clip((top - self.floor_z) / max(self.key_dir[2], 1e-3), 0.0, REACH)         # the light's way from a height to the floor
        lo, hi = (q - r[:, None]).min(axis=0) - 0.05, (q + r[:, None]).max(axis=0) + 0.05
        lo[2] = min(lo[2], (q[:, 2] - fall(p[:, 2] + r)).min() - 0.05)
        soft = lambda lo, hi: min(self.dome.sun_tan * (hi[2] - lo[2]), SOFTEST)
        lo[:2], hi[:2] = lo[:2] - soft(lo, hi), hi[:2] + soft(lo, hi)

        close = lambda gap: 1.0 - _ease((gap - NEAR) / NEAR)          # 1 up to NEAR, 0 from twice that on
        self.key_vp, self.key_fit = np.stack([np.eye(4)] * 2), np.zeros((2, 4))
        at, axes, reach = self.things
        away = np.linalg.norm(at - center, axis=1) - radius
        at, axes, reach, away = (x[away - reach < REACH] for x in (at, axes, reach, away))
        if len(at):
            radius += float((close(away - reach) * np.clip(away + reach, 0.0, NEAR)).max())
            under, at = fall(at[:, 2] + reach), (at - center) @ R[0].T
            half = np.minimum(np.abs(R[0] @ axes).sum(axis=2), reach[:, None]) + 0.05
            first, last = at - half, at + half
            first[:, 2] -= under
            w = close(np.linalg.norm(np.maximum(np.maximum(first - hi, lo - last)[:, :2], 0.0), axis=1))[:, None]
            grown = hi[:2] + (w * np.clip(last[:, :2] - hi[:2], 0.0, NEAR)).max(axis=0)
            lo[:2] -= (w * np.clip(lo[:2] - first[:, :2], 0.0, NEAR)).max(axis=0)
            hi[:2] = grown
            over = (first[:, :2] < hi[:2]).all(axis=1) & (last[:, :2] > lo[:2]).all(axis=1)
            if over.any():
                lo[2], hi[2] = min(lo[2], first[over, 2].min()), max(hi[2], last[over, 2].max())
            if (first[:, :2] < lo[:2]).any() or (last[:, :2] > hi[:2]).any():
                a, b = np.minimum(lo, first.min(axis=0)), np.maximum(hi, last.max(axis=0))
                a[:2], b[:2] = np.maximum(a[:2] - soft(a, b), -REACH), np.minimum(b[:2] + soft(a, b), REACH)
                self._key_box(1, R[:1], center, a, b)
        self._key_box(0, R[:1], center, lo, hi)
        self.actor = np.array([*center, radius])
        if self.ends:
            off = self.standing[0] - center
            away = np.sqrt((off * off).sum(axis=1)) - self.standing[2]
            self.far = [away[:self.first_end].min(), away[self.first_end:].min()]
        self.amb_vp = _boxes(R[1:], center, np.full(3, -radius), np.full(3, radius))
        self.amb_fit = np.array([2 * radius, 2 * radius, 2 * radius / TILE, 0.36])

    def _key_box(self, i: int, R: np.ndarray, center: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> None:
        self.key_vp[i], self.key_fit[i] = _boxes(R, center, lo, hi)[0], [*(hi - lo), max(hi[0] - lo[0], hi[1] - lo[1]) / KEY_MAP]

    def _use_maps(self) -> None:
        T = self.targets
        for tex, unit, sampler in ((self.key_map, "u_key_map", self.raw), (self.key_map, "u_key_cmp", self.cmp), (self.amb_map, "u_amb_map", self.raw), (self.amb_map, "u_amb_cmp", self.cmp)):
            tex.use(UNIT[unit])
            sampler.use(UNIT[unit])
        self.dome.glossy.use(UNIT["u_glossy"])
        self.dome.sky.use(UNIT["u_sky"])
        self.dfg.use(UNIT["u_dfg"])
        if self.pictures is not None:
            self.pictures.use()
        T["gbuf_t"].use(UNIT["u_gbuf"])
        if self.traces is not None:
            self.traces.map.use(UNIT["u_print"])

    def _free_maps(self) -> None:
        for unit in ("u_key_map", "u_key_cmp", "u_amb_map", "u_amb_cmp"):
            self.raw.clear(UNIT[unit])

    # --- drawing
    def _pose(self, t: float, props: bool = True) -> list:
        """Everything where it is at clip time t (frames), and what holds it: balls about the bodies, boxes about the things that stand round them. Returns the
        rigs."""
        scene = self.scene
        bodies = scene.bodies_at(t)
        rigs = [rig for rig, _, visible in scene._pose_batches(bodies) if visible.any()]
        balls, things = [], [(np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros(0))]
        for rig, pose, visible, owner in bodies:
            c, own = pose[:, :3].astype(np.float64), not_world(pose)
            own[rig.body[rig.free]] = False
            if owner is not None:
                c = c @ owner["rot_m"].astype(np.float64).T + owner["offset"]
            if visible.any():
                mine, other = visible & ~rig.thing, visible & rig.thing
                balls.append((rig.at[mine], rig.reach[mine]))
                things.append((rig.at[other], rig.reach[other, None, None] * np.eye(3), rig.reach[other]))
                own[rig.body[rig.thing]] = False
            balls.append((c[own], np.full(int(own.sum()), 0.08)))      # room for the muscles, which may be shown without bones
        for p, owner in self._worn():
            balls.append(p.pose(scene.pose_of(owner, t), None if owner is None else (owner["rot_m"], owner["rot_q"], owner["offset"])))
        if props:
            things += ([] if self.props is None else self.props.pose(t)) + ([self.standing] if self.ends else [])
        c, r = (np.concatenate(x) for x in zip(*balls))
        there = np.isfinite(c).all(axis=1)
        self.casters = (c[there], r[there]) if there.any() else (np.array([[*self.spot, self.floor_z + 1.0]]), np.ones(1))        # nobody left: the empty place
        self.things = tuple(np.concatenate(x).astype(float) for x in zip(*things))
        self.things = tuple(x[np.isfinite(self.things[0]).all(axis=1)] for x in self.things)
        return rigs

    def _figures(self, kind: str) -> None:
        """The dressed bodies, whole or the half that is not open."""
        prog, cut = self.prog["skin_" + kind], float(self.cut) if self.scene.skin == "half" else 0.0
        _set(prog, u_cut=cut)
        for p, owner in self._worn():
            tint = self.scene._tint if owner is None else owner["tint"]
            _set(prog, u_tread=p.tread, u_shorts=person.SHORTS, u_shirt=person.SHIRT if tint is None else tuple(float(c) for c in 0.6 * np.asarray(tint[:3]) ** 2.2 + 0.01))
            if "u_ball" in prog:
                prog["u_ball"].write(p.balls.astype("f4").tobytes())
            p.draw("skin_" + kind, self.scene.glasses, AMBIENT if kind == "tiles" else 1)
            if kind != "lit" or self.scene.skin == "glass":
                continue
            _set(self.prog["hair_lit"], u_cut=cut, u_samples=int(self.ctx.fbo.samples))
            p.draw_hair("hair_lit", self.sight[1] * float(np.linalg.norm(self.sight[0] - p.face)))

    def _shell(self) -> None:
        """The bodies' outer surface as clear glass over the picture: its depth first, then the layer nearest to the eye."""
        ctx, target = self.ctx, self.targets["ms"]
        for write in (False, True):                                   # a mask takes hold when the target is bound
            target.color_mask = (write,) * 4
            target.use()
            if not write:
                self._figures("g")
        ctx.enable(ctx.BLEND)
        ctx.blend_func, ctx.depth_func = (ctx.ONE, ctx.ONE_MINUS_SRC_ALPHA), "<="
        self._figures("lit")
        ctx.disable(ctx.BLEND)
        ctx.depth_func = "<"

    def _bodies(self, kind: str, rough: bool = False, least: float = 0.0) -> None:
        """All that stands in the scene, drawn with the programs of a pass: "lit" | "g" | "shadow" | "tiles", the ambient directions' shadows. `rough`: with fewer
        triangles; `least`: without lines thinner than this [m]."""
        copies = AMBIENT if kind == "tiles" else 1
        if self.people and self.scene.skin in ("human", "half"):
            self._figures(kind)
        for rig in self.live_rigs:
            rig.batch.table.use(UNIT["u_geoms"])
            (rig.rough if rough else rig.batch).draw("rigid_" + kind, instances=copies)
        for t, tint in self.live_tubes:
            _set(self.prog["tube_" + kind], u_tint=tint)
            t.draw("tube_" + kind, rough)
        self._solid(kind, least, copies, wide=rough and kind == "shadow")

    def _solid(self, kind: str, least: float = 0.0, copies: int = 1, wide: bool = False) -> None:
        """The solid markers, and what stands on the place's field; "glass": the panes among them, for which all else has to be there. `wide`: for the key light's
        second box."""
        for k in ("sheer_lit", "panel_lit") if kind == "lit" and "sheer_lit" in self.prog else ():
            _set(self.prog[k], u_samples=int(self.ctx.fbo.samples))
        if self.props is not None:
            self.props.draw(kind, UNIT["u_geoms"], least, copies)
        casts, limit = kind in ("shadow", "tiles"), REACH if wide else AROUND
        for end, at, seen, far in zip(self.ends, self.end_at, self.in_view, self.far):
            if far < limit if casts else seen:
                end.draw(kind, UNIT["u_geoms"], least if casts else max(least, self.sight[1] / THIN * float(np.linalg.norm(at - self.sight[0]))), copies)

    def _ground(self, kind: str) -> None:
        ctx, hole = self.ctx, (0.0, 0.0, 0.0)
        if self.place.soft:
            x, y, *_ = self.traces.window
            hole = (x + 0.5 * G.SPAN, y + 0.5 * G.SPAN, 0.5 * G.SPAN)
            _set(self.prog["soft_" + kind], u_hole=hole)
            self.floor_vao["soft_" + kind].render(ctx.TRIANGLE_STRIP, vertices=2 * (SOFT_N + 1), instances=SOFT_N)
            hole = (*hole[:2], hole[2] - 0.02)                        # the plain begins under the mesh's rim, where both are as high: no gaps between their edges
        _set(self.prog["floor_" + kind], u_hole=hole)
        ctx.enable_direct(DEPTH_CLAMP)                                # a plain goes on behind the camera's far plane
        ctx.depth_func = "<="
        self.floor_vao["floor_" + kind].render(ctx.TRIANGLE_STRIP, vertices=20 if self._plain() else 10)
        ctx.depth_func = "<"
        ctx.disable_direct(DEPTH_CLAMP)

    def _advance(self, frame: int) -> None:
        """Bring the footprints, the trodden grass and the ripples to this frame."""
        scene, worn = self.scene, self._worn() if self.scene.skin in ("human", "half") else []

        def draw(f, m, swept):
            for k in ("rigid_tread", "skin_tread"):
                if k in self.prog:
                    _set(self.prog[k], u_cam=_gl(m), u_high=self.floor_z + self.traces.layer, u_cut=float(self.cut) if scene.skin == "half" else 0.0)
            for rig in self._pose(f, props=False):
                rig.batch.table.use(UNIT["u_geoms"])
                (rig.batch.was if swept else rig.batch.table).use(UNIT["u_were"])
                rig.batch.draw("rigid_tread")
                rig.batch.turn()
            for p, _ in worn:
                (p.was if swept else p.ubo).bind_to_uniform_block(3)
                p.draw("skin_tread")
                p.turn()
        mask = None if scene.geom_mask is None else np.asarray(scene.geom_mask).tobytes()
        who = scene.skin, tuple(sorted(scene.enabled_geom_groups)), mask, tuple((s["frame_offset"], tuple(sorted(s["enabled_geom_groups"]))) for s in scene._extras)
        self.traces.advance(frame, float(scene.clip.dt), self.floor_z, self._middle, draw,
                            key=scene.poses[frame].tobytes(), who=who)
        for k in ("floor_lit", "floor_g", "soft_lit", "soft_g", "grass"):
            if k in self.prog:
                _set(self.prog[k], u_window=self.traces.window)

    def _shadows(self) -> None:
        ctx = self.ctx
        ctx.enable(ctx.DEPTH_TEST)
        ctx.polygon_offset = 1.5, 2.0
        ctx.enable_direct(DEPTH_CLAMP)                                # what stands between a box and the light casts its shadow into it
        self.key_fbo.use()
        ctx.clear(depth=1.0)
        progs = [self.prog[k + "_shadow"] for k in ("rigid", "sheer", "tube", "skin", "hair") if k + "_shadow" in self.prog]
        for i in (1, 0) if self.key_fit[1, 0] > 0.0 else (0,):
            self.key_fbo.viewport = (i * KEY_MAP, 0, KEY_MAP, KEY_MAP)
            cam = _gl(self.key_vp[i])
            for p in progs:
                _set(p, u_own=1, u_cam=cam, u_texel=float(self.key_fit[i, 3]))
            self._bodies("shadow", rough=i == 1)
        if self.scene.skin in ("human", "half"):                      # hair is too fine for the ambient directions' maps
            _set(self.prog["hair_shadow"], u_cut=float(self.cut) if self.scene.skin == "half" else 0.0)
            for p, _ in self._worn():
                p.draw_hair("hair_shadow", 1.5 * float(self.key_fit[0, 3]), 0.7)
        self.amb_fbo.use()
        ctx.clear(depth=1.0)
        for i in range(1, 5):                                         # each direction within its tile
            ctx.enable_direct(CLIP_DISTANCE + i)
        self._bodies("tiles", rough=True, least=3.0 * self.amb_fit[2])
        for i in range(1, 5):
            ctx.disable_direct(CLIP_DISTANCE + i)
        ctx.disable_direct(DEPTH_CLAMP)
        ctx.polygon_offset = 0.0, 0.0

    def _pass(self, name: str, target, tex: dict, **uniforms) -> None:
        for unit, (key, t) in enumerate(tex.items()):
            t.use(unit)
            self.prog[name][key].value = unit
        _set(self.prog[name], **uniforms)
        target.use()
        self.full[name].render(self.ctx.TRIANGLES, vertices=3)

    def _camera(self, view: np.ndarray, proj: np.ndarray, eye: np.ndarray, time: float, w: int, h: int, k: int) -> dict:
        """What `_upload` wants to know about the camera of a picture's render k."""
        return dict(vp=proj @ view, view=view, eye=eye, time=time, screen=[1.0 / w, 1.0 / h, _halton(k + 1, 7) if k else 0.0, 1.0],
                    unproj=[1 / proj[0, 0], 1 / proj[1, 1], proj[0, 2], proj[1, 2]],
                    lens_share=self.renders ** -0.5 if self.subframes > 1 else 0.125 * (k > 0), render=k)       # each lens point stands for a part of the lens

    def _subframe(self, k: int, view, eye, proj, time: float, w: int, h: int) -> None:
        """One render into `ms`; k picks the pixel shift, the lens point and the noise."""
        ctx, T, scene = self.ctx, self.targets, self.scene
        jx, jy = ((_halton(k + 1, 2) - 0.5, _halton(k + 1, 3) - 0.5) if k or self.subframes > 1 else (0.0, 0.0))
        view, proj, eye = np.array(view, float), np.array(proj, float), np.array(eye, float)
        proj[0, 2] += 2 * jx / w
        proj[1, 2] += 2 * jy / h
        if self.lens > 0.0 and (k or self.subframes > 1):             # a point on the lens; the plane through the bodies stays sharp
            a, r = 2.399963 * k, self.lens * np.sqrt(_halton(k + 1, 5))
            lx, ly, focus = r * np.cos(a), r * np.sin(a), self.focus
            eye = eye + view[0, :3] * lx + view[1, :3] * ly
            view[:3, 3] -= np.array([lx, ly, 0.0])
            proj[0, 2] -= proj[0, 0] * lx / focus
            proj[1, 2] -= proj[1, 1] * ly / focus
        cam = self._camera(view, proj, eye, time, w, h, k)
        self.sight = eye, 2.0 / (proj[1, 1] * h)                      # the camera, and the width of a pixel one metre away
        self._fit_lights(k)
        block = self._upload(cam)
        self._shadows()
        for kind in ("lit", "g"):
            for k in ("rigid", "sheer", "panel", "glass", "tube", "skin", "hair"):
                if k + "_" + kind in self.prog:
                    _set(self.prog[k + "_" + kind], u_own=0, u_glass=float(scene.skin == "glass"))
        self._use_maps()
        floor = scene.ground is not None

        T["gbuf"].use()
        ctx.clear(0.0, 0.0, 0.0, 1e9, depth=1.0)
        ctx.enable(ctx.DEPTH_TEST)
        self._look(cam["vp"])
        self._bodies("g")
        if floor:
            self._ground("g")

        ctx.disable(ctx.DEPTH_TEST)
        self.full["vis"].program["u_reach"].value = 0.22
        T["vis0"].use()
        self.full["vis"].render(ctx.TRIANGLES, vertices=3)
        for i, step in enumerate((1, 2)):
            self._pass("smooth", T["vis1" if i == 0 else "vis0"], {"u_vis": T["vis0_t" if i == 0 else "vis1_t"], "u_gbuf": T["gbuf_t"]}, u_step=step)

        if self.place.mirror and floor:
            flip = np.diag([1.0, 1.0, -1.0, 1.0])
            flip[2, 3] = 2 * (self.floor_z + self.layer)
            vp, turned, there = proj @ view @ flip, block.copy(), self.in_view
            turned[:16], turned[EYE_AT:EYE_AT + 3], turned[SCREEN_AT + 2:SCREEN_AT + 4] = vp.T.reshape(-1), flip[:3, :3] @ eye + flip[:3, 3], 0.0
            self._load(turned)
            self._look(vp)
            T["mirror"].use()
            ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            ctx.enable(ctx.DEPTH_TEST)
            ctx.enable_direct(CLIP_DISTANCE)                          # nothing below the floor
            ctx.front_face = "cw"                                     # a mirror turns every triangle round
            self._bodies("lit")
            ctx.front_face = "ccw"
            ctx.disable_direct(CLIP_DISTANCE)
            T["mirror_t"].build_mipmaps()
            T["mirror_t"].use(UNIT["u_mirror"])
            self._load(block)
            self.in_view = there

        T["ms"].use()
        T["vis0_t"].use(UNIT["u_vis"])
        T["gbuf_t"].use(UNIT["u_gbuf"])
        ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        ctx.disable(ctx.DEPTH_TEST)
        _set(self.prog["sky"], u_lod=self.place.sky_blur, u_disc=tuple(self.key_rgb / (np.pi * 0.00465 ** 2)) if self.place.air else (0.0, 0.0, 0.0))
        self.full["sky"].render(ctx.TRIANGLES, vertices=3)
        ctx.enable(ctx.DEPTH_TEST)
        self._bodies("lit")
        if floor:
            self._ground("lit")
            if self.grass is not None:
                self.grass.draw(cam["vp"], *self.sight, self.floor_z)
        if self.people and scene.skin == "glass":
            self._shell()
        if "glass_lit" in self.prog:                                  # panes come last: what is behind them shows through
            T["ms"].use()
            ctx.enable(ctx.BLEND)
            ctx.blend_func, T["ms"].depth_mask = (ctx.ONE, ctx.ONE_MINUS_SRC_ALPHA), False
            T["ms"].use()
            self._solid("glass")
            ctx.disable(ctx.BLEND)
            T["ms"].depth_mask = True
            T["ms"].use()
        self._free_maps()

    def _smear(self, camera, opens: float, closes: float, w: int, h: int) -> float:
        """The longest way across the picture [px] while the shutter is open: of the bodies' outer points, of what stands still where they are, and of what is
        far ahead."""
        views, ends, star = [camera(t) for t in (opens, closes)], [], np.concatenate([np.zeros((1, 3)), np.eye(3), -np.eye(3)])
        for t in (opens, closes):
            at = []
            for rig, pose, _, owner in self.scene.bodies_at(t):           # shown or not: the skin moves with the bones it hides
                body, local = np.r_[np.arange(len(pose)), np.repeat(rig.body, 7)], (rig.local_pos[:, None] + rig.reach[:, None, None] * star).reshape(-1, 3)
                p = pose[body].astype(float)
                c = p[:, :3] + np.einsum("nij,nj->ni", B.quat_to_mat3(p[:, 3:]), np.concatenate([np.zeros((len(pose), 3)), local]))
                at.append(c if owner is None else c @ owner["rot_m"].astype(float).T + owner["offset"])
            ends.append(np.concatenate(at))
        still = np.concatenate([ends[0], [views[0][1] - 1e4 * views[0][0][2, :3]]])
        at, shown = [], []
        for (view, _, proj), moving in zip(views, ends):
            q = np.c_[np.concatenate([moving, still]), np.ones(len(moving) + len(still))] @ (proj @ view).T
            at.append(0.5 * q[:, :2] / np.maximum(q[:, 3:], 0.05) * [w, h])
            shown.append((np.abs(q[:, :2]) < q[:, 3:]).all(axis=1))       # not a body without a pose (NaN)
        return float(np.linalg.norm(at[1] - at[0], axis=1).max(where=shown[0] | shown[1], initial=0.0))

    def before(self, frame: int, eye) -> None:
        """What has to happen before the muscles are chosen, and while the batches may still hold other frames' poses."""
        if self.cut == 0 and self.people:                             # the open half is the one toward the first picture's camera
            hip, left = self.people[0][0].across
            p = self.scene.poses[frame, hip].astype(float)
            self.cut = 1 if (np.asarray(eye) - p[:3]) @ person.S.quat_matrix(p[3:]) @ left > 0.0 else -1
        if self.traces is not None:
            target, view = self.ctx.fbo, self.ctx.fbo.viewport
            self._advance(frame)
            target.use()
            target.viewport = view

    def render(self, frame: int, view, proj, eye, parts: list, things: list) -> None:
        """Draw the picture into the framebuffer in use, with its depth, so overlays and labels can follow. `parts`: its upright strips from left to right, each
        a skin mode, its first and its end column and its rows of Scene._muscle_bodies; `things`: the solid markers.
        With a shutter time each of the subframes shows its own instant: bodies, muscles and camera between the recorded frames."""
        ctx, T, scene, dt = self.ctx, self.targets, self.scene, float(self.scene.clip.dt)
        target = ctx.fbo
        x, y, w, h = target.viewport
        self._resize(w, h, 4)
        half = 0.5 * self.shutter / dt if self.subframes > 1 and dt > 0.0 else 0.0
        opens, closes = max(frame - half, 0.0), min(frame + half, len(scene.poses) - 1.0)
        moving = closes > opens
        camera = self.camera_motion(frame, opens, closes) if moving and self.camera_motion is not None else None
        if self.yaw is None:
            self.yaw = float(np.arctan2(-view[2, 1], -view[2, 0]))
        self.take(things, frame)
        self._stand()
        outer, muscles, motion, rebuilt, loaded = scene.skin, [m for *_, m in parts], [], [], []
        for skin, _, _, mine in parts:
            scene.skin = skin
            for p, owner in self._worn():
                if owner is None:
                    p.wear(frame * dt, scene.poses[frame], scene.clothes is not None and np.array_equal(scene.poses[frame], scene._solved_poses[frame]))
            self.live_rigs = self._pose(frame)
            loaded += [rig.loaded for rig in self.live_rigs]
            motion.append([scene.muscle_motion(b, opens, closes) for b in mine] if moving else [])
            rebuilt += [scene._update_tubes(b) for b in mine] if not moving else []
        p, r = self.casters
        middle = 0.5 * ((p - r[:, None]).min(axis=0) + (p + r[:, None]).max(axis=0))
        self.focus = max(float(-(view[2, :3] @ middle + view[2, 3])), 0.2)
        self.lens = min(self.aperture, 0.0025 * self.focus)           # a close view stops down, as a photographer does: the body itself stays sharp
        for k in ("tube_lit", "tube_g", "tube_shadow", "tube_tiles"):
            _set(self.prog[k], u_axes=(float(np.sqrt(scene.muscle_aspect)), float(1.0 / np.sqrt(scene.muscle_aspect))))
        key = (int(frame), np.asarray(view).tobytes(), np.asarray(proj).tobytes(), self.yaw, self.at, self.aperture, self.shutter, scene.poses[frame].tobytes(), tuple(loaded),
               None if scene._tint is None else scene._tint.tobytes(), tuple((*part, len(mine)) for *part, mine in parts), scene.glasses, self.cut, self.back.tobytes(), self.props.key if self.props is not None else b"")
        if key != getattr(self, "_still", None) or any(rebuilt):          # muscles in one pose may change too, in colour or in form
            self._still, self.refine = key, 0
            T["sum"].use()
            ctx.clear(0.0, 0.0, 0.0, 0.0)
        n = self.subframes if self.subframes > 1 or self.refine == 0 else 1
        if moving and self.most > n:
            n = int(np.clip(np.ceil(self._smear(camera or (lambda t: (view, eye, proj)), opens, closes, w, h) / GAP), n, self.most))
        self.renders = n
        if len(parts) > 1 and self.refine == 0:                       # corners near the line look a little way into the other part, as the render before left it
            T["gbuf"].scissor = None
            T["gbuf"].use()
            ctx.clear(0.0, 0.0, 0.0, 1e9, depth=1.0)
        if self.refine < 256:
            for k in range(self.refine, self.refine + n):
                t = opens + (closes - opens) * ((k + 0.5) / n % 1.0) if moving else frame
                seen = (view, eye, proj) if camera is None else camera(t)
                for (skin, lo, hi, mine), rings in zip(parts, motion):
                    scene.skin = skin
                    if moving or len(parts) > 1:
                        self.live_rigs = self._pose(t)
                    for b, at in zip(mine, rings):
                        b["tubes"].upload(at(t))
                    self.live_tubes = [(b["tubes"], (1.0, 1.0, 1.0) if b["tint"] is None else tuple(float(c) for c in b["tint"][:3])) for b in mine]
                    for name in ("gbuf", "vis0", "vis1", "ms"):       # each part draws its own columns; a mirror shows more than those
                        T[name].scissor = None if len(parts) == 1 else (lo, 0, hi - lo, h)
                    self._subframe(k, *seen, t * dt, w, h)
                ctx.disable(ctx.DEPTH_TEST)
                ctx.enable(ctx.BLEND)
                ctx.blend_func = ctx.ONE, ctx.ONE
                self._pass("resolve", T["sum"], {"u_src": T["ms_color"]}, u_gain=self.gain, u_samples=self.size[2])
                ctx.disable(ctx.BLEND)
            self.refine += n
        scene.skin = outer
        if moving:                                                    # the batches hold the last instant: load this frame before they are used again
            scene.mark_muscle_dirty()
            for b in sum(muscles, []):
                if b["owner"] is not None:
                    b["owner"]["_mtu_cache_key"] = None
        ctx.disable(ctx.DEPTH_TEST)
        self._pass("copy", T["hdr"], {"u_src": T["sum_t"]})
        src = T["hdr_t"]
        for i in range(1, self.levels + 1):
            self._pass("down", T[f"down{i}"], {"u_src": src}, u_first=int(i == 1))
            src = T[f"down{i}_t"]
        ctx.enable(ctx.BLEND)
        ctx.blend_func = ctx.ONE, ctx.ONE
        for i in range(self.levels - 1, 0, -1):                       # each level adds the wider one below it
            t = T[f"down{i}"]
            self._pass("up", t, {"u_src": T[f"down{i + 1}_t"]}, u_px=(1.0 / t.width, 1.0 / t.height))
        ctx.disable(ctx.BLEND)
        ctx.enable(ctx.DEPTH_TEST)
        ctx.depth_func = "1"
        for t in (T["done"], target) if self.veiled else (target,):
            self._pass("finish", t, {"u_hdr": T["hdr_t"], "u_bloom": T["down1_t"], "u_depth": T["depth_t"]}, u_gain=self.gain, u_glow=self.place.glow / self.levels,
                       u_vignette=self.place.vignette, u_contrast=self.place.contrast, u_grain=self.place.grain, u_picture=int(frame), u_tone=tuple(self.place.tone))
        ctx.depth_func = "<"

    @property
    def veiled(self) -> bool:
        """Whether there are things in the picture that one sees through."""
        return self.props is not None and self.props.sheer

    def veil(self, frame: int, view, proj, eye) -> None:
        """Put what was drawn over the picture since `render` behind the things one sees through: each of their walls that is in front of it brings its share of
        the picture without it back. The framebuffer in use holds the depth of both."""
        ctx, target = self.ctx, self.ctx.fbo
        x, y, w, h = target.viewport
        self.props.pose(frame)
        self._upload(self._camera(np.array(view, float), np.array(proj, float), np.array(eye, float), frame * float(self.scene.clip.dt), w, h, 0))
        self.targets["done_t"].use(1)
        _set(self.prog["sheer_veil"], u_corner=(x, y))
        ctx.enable(ctx.BLEND)
        ctx.blend_func = ctx.ONE, ctx.ONE_MINUS_SRC_ALPHA
        for write in (False, True):                                   # a mask takes hold when the target is bound
            target.depth_mask = write
            target.use()
            if not write:
                self.props.draw("veil", UNIT["u_geoms"], 0.0, 1)
        ctx.disable(ctx.BLEND)


def _ease(x) -> np.ndarray:
    """GLSL's smoothstep(0, 1, x)."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _gl(m) -> tuple:
    return tuple(np.asarray(m, "f4").T.reshape(-1))


def _boxes(R: np.ndarray, center: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """(N, 4, 4) world -> clip space of lights with the axes R (N, 3, 3): the box [lo, hi] about `center` in those axes, the side toward the light nearest."""
    size = np.array([2.0, 2.0, -2.0]) / (hi - lo)
    out = np.zeros((len(R), 4, 4))
    out[:, :3, :3] = size[:, None] * R
    out[:, :3, 3] = -size * (R @ center + 0.5 * (hi + lo))
    out[:, 3, 3] = 1.0
    return out


def _halton(i: int, b: int) -> float:
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


def _turn_sh(c: np.ndarray, a: float) -> np.ndarray:
    """Rotate (9, 3) spherical harmonics about z by the angle a."""
    o = np.array(c, float)
    c1, s1, c2, s2 = np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)
    o[3], o[1] = c1 * c[3] - s1 * c[1], s1 * c[3] + c1 * c[1]
    o[7], o[5] = c1 * c[7] - s1 * c[5], s1 * c[7] + c1 * c[5]
    o[8], o[4] = c2 * c[8] - s2 * c[4], s2 * c[8] + c2 * c[4]
    return o


class _SkyLight:
    """Directions of the upper half, dense where the dome is bright: equal shares of its light, so each stands for the same irradiance."""

    def __init__(self, dome: Dome):
        lum = np.maximum(dome.low @ np.array([0.2126, 0.7152, 0.0722]), 0.0)
        up, wide = dome.low_dir[:, :, 2] > 0.03, dome.low.shape[1]
        p = np.where(up, np.minimum(lum, np.quantile(lum[up], 0.995)) + 0.15 * lum[up].mean(), 0.0) * dome.low_solid
        i = np.arange(p.size)
        order = np.argsort(np.floor(i // wide / 6) * 1e4 + i % wide, kind="stable")      # bands of the sky, each swept round
        self.dirs = dome.low_dir.reshape(-1, 3)[order]
        self.share = np.cumsum(p.reshape(-1)[order])
        self.share /= self.share[-1]

    def draw(self, n: int, phase: int) -> np.ndarray:
        """n of them; each phase draws others."""
        u = (np.arange(n) + 0.5 + (_halton(phase + 1, 2) - 0.5 if phase else 0.0)) / n
        return self.dirs[np.searchsorted(self.share, np.clip(u, 1e-6, 1 - 1e-6))]
