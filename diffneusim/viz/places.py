"""The places of the realistic look (realistic.py): each has its light, its surroundings (sky.Dome) and its ground.

A ground is a GLSL function `Surface ground(vec3 p, float z)` (p: world position, z: distance from the camera) over the helpers of
realistic.LIGHT_GLSL and HEAD below. To add a place, add an entry to PLACES; it then appears in the viewer and the command lines."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from diffneusim.viz import goals
from diffneusim.viz.sky import ROOF_LIGHT, ROOF_RGB, Dome


def _toward(elevation: float, azimuth: float) -> tuple:
    """Unit direction from degrees above the horizon and degrees counter-clockwise from the camera's line of sight."""
    e, a = np.radians([elevation, azimuth])
    return float(np.cos(e) * np.cos(a)), float(np.cos(e) * np.sin(a)), float(np.sin(e))


HEAD = """
uniform sampler2D u_mirror;
in vec3 v_pos, v_normal;
out vec4 o;
vec4 mirrored(vec2 shift, float rough) {     // the bodies' reflection, blurred by the roughness
    vec2 uv = gl_FragCoord.xy * u_screen.xy + shift, r = u_screen.xy * (0.4 + 100.0 * rough);
    float turn = fract(gl_FragCoord.x * 0.7548776662 + gl_FragCoord.y * 0.5698402910 + u_screen.z), lod = log2(1.0 + 34.0 * rough);
    vec4 s = vec4(0.0);
    for (float i = 0.0; i < 8.0; ++i) { float a = (i + turn) * 2.39996323; s += textureLod(u_mirror, uv + r * sqrt((i + 0.5) / 8.0) * vec2(cos(a), sin(a)), lod); }
    return s / 8.0;
}
float soft_height(vec2 p, float lod) {       // top of the soft layer: pressed down where something has been, heaped up around it
    float low = traces(p, lod).r;
    return low + 0.45 * max(low - traces(p, lod + 3.5).r, 0.0);
}
vec3 soft_normal(vec2 p, float z) {
    float e = max(u_window.w, 2.0 * z * u_unproj.y * u_screen.y), l = log2(e / u_window.w);
    return normalize(vec3(soft_height(p - vec2(e, 0.0), l) - soft_height(p + vec2(e, 0.0), l), soft_height(p - vec2(0.0, e), l) - soft_height(p + vec2(0.0, e), l), 2.0 * e));
}
vec3 ripple_normal(vec2 p) {
    float e = 1.5 * u_window.w;
    return normalize(vec3(traces(p - vec2(e, 0.0), 0.0).g - traces(p + vec2(e, 0.0), 0.0).g, traces(p - vec2(0.0, e), 0.0).g - traces(p + vec2(0.0, e), 0.0).g, 2.0 * e));
}
"""

BOARD = """
Surface ground(vec3 p, float z) {            // a seamless sweep of painted board, faintly glossy
    float cloud = fbm(p.xy * 1.3, 4), fine = fbm(p.xy * 21.0, 3);
    Surface s = surface(p, vec3(0.0, 0.0, 1.0), vec3(BOARD) * (0.93 + 0.10 * cloud + 0.05 * fine));
    s.rough = 0.42 + 0.10 * fine;
    s.coat = 0.55; s.coat_rough = 0.13 + 0.10 * cloud;
    return s;
}
"""

GRID = """
Surface ground(vec3 p, float z) {            // black glass with lines of light every metre
    float px = 2.0 * z * u_unproj.y * u_screen.y, fx = fwidth(p.x), fy = fwidth(p.y);
    vec2 a = p.xy - round(p.xy), b = p.xy * 5.0 - round(p.xy * 5.0);
    float major = max(line(a.x, 0.012, fx), line(a.y, 0.012, fy)), minor = max(line(b.x / 5.0, 0.003, fx), line(b.y / 5.0, 0.003, fy));
    float around = exp(-pow(length(p.xy - u_actor.xy) / 7.0, 2.0));
    Surface s = surface(p, vec3(0.0, 0.0, 1.0), vec3(0.012, 0.014, 0.018));
    s.rough = 0.35; s.coat = 1.0; s.coat_rough = 0.045 + 0.05 * fbm(p.xy * 3.0, 3);
    s.glow = vec3(0.10, 0.55, 1.0) * (6.0 * major + 0.5 * minor) * around;
    return s;
}
"""

COURT = """
Surface ground(vec3 at, float z) {           // maple boards under lacquer, painted lines
    vec3 p = vec3(field(at.xy), at.z);
    float row = floor(p.y / 0.057), along = p.x + 3.7 * hash3(ivec3(int(row), 3, 1)).x, board = floor(along / 0.86);
    vec3 r = hash3(ivec3(int(row), int(board), 2));
    float near = detail(0.057, p), fibre = fbm(vec2(p.x * 5.0 + 40.0 * r.y, p.y * 170.0), 4), pore = vnoise(vec2(p.x * 30.0, p.y * 900.0 + 9.0 * r.x));
    vec3 c = mix(vec3(0.50, 0.29, 0.13), vec3(0.62, 0.39, 0.20), mix(0.5, r.x, near)) * (0.86 + 0.28 * mix(0.5, fibre, near));
    c *= 1.0 - 0.10 * detail(0.004, p) * smoothstep(0.62, 0.8, pore);
    float gap = max(line(p.y - (row + 0.5) * 0.057 - sign(p.y - (row + 0.5) * 0.057) * 0.0285, 0.0009, fwidth(p.y)), line(along - round(along / 0.86) * 0.86, 0.0009, fwidth(p.x)));
    // FIBA's lines (Official Basketball Rules 2026, article 2), 5 cm wide: 28 x 15 m inside them, all else measured to their outer edges: circles of 1.8 m,
    // a key 4.9 m wide and 5.8 m deep, the arc 6.75 m from the ring's middle and 0.9 m from the side lines, a half circle of 1.3 m under the ring
    float fy = fwidth(p.y), fx = fwidth(p.x), x = abs(p.x), y = abs(p.y), ring = length(p.xy), fr = fwidth(ring), top = length(vec2(x - 8.2, y)), ft = fwidth(top), arc = length(vec2(x - 12.425, y)), fa = fwidth(arc);
    float court = step(y, 7.55) * step(x, 14.05), key = clamp((2.45 - y) / fy + 0.5, 0.0, 1.0) * clamp((x - 8.2) / fx + 0.5, 0.0, 1.0) * step(x, 14.0);
    float white = max(line(ring - 1.775, 0.05, fr), max(line(y - 7.525, 0.05, fy), line(x - 14.025, 0.05, fx)) * court);
    white = max(white, max(line(p.x, 0.05, fx), line(x - 5.7, 0.05, fx) * step(7.5, y)) * step(y, 7.7));             // the middle, and where a ball is thrown in
    white = max(white, max(line(y - 2.425, 0.05, fy) * step(8.2, x), max(line(x - 8.225, 0.05, fx) * step(y, 2.45), line(top - 1.775, 0.05, ft) * step(x, 8.2))) * court);
    white = max(white, line(y - 2.5, 0.10, fy) * max(max(line(x - 9.175, 0.05, fx), line(x - 10.075, 0.05, fx)), max(line(x - 11.15, 0.40, fx), line(x - 12.225, 0.05, fx))));       // places along the key
    white = max(white, (x < 11.0126 ? line(arc - 6.725, 0.05, fa) : line(y - 6.575, 0.05, fy)) * court);
    white = max(white, x < 12.425 ? line(arc - 1.275, 0.05, fa) : line(y - 1.275, 0.05, fy) * step(x, 12.8));
    float blue = max(clamp((1.8 - ring) / fr + 0.5, 0.0, 1.0), max(key, 1.0 - clamp((7.5 - y) / fy + 0.5, 0.0, 1.0) * clamp((14.0 - x) / fx + 0.5, 0.0, 1.0)));
    c = mix(c, c * vec3(0.10, 0.30, 0.75) + vec3(0.004, 0.02, 0.06), 0.85 * blue);
    c = mix(c * (1.0 - 0.75 * gap * near), vec3(0.80), 0.95 * white);
    Surface s = surface(at, vec3(0.0, 0.0, 1.0), c);
    s.rough = 0.45;
    s.coat = 1.0; s.coat_rough = 0.055 + 0.05 * fbm(p.xy * 1.7, 4);
    vec4 wave = dnoise(vec3(p.xy * vec2(2.3, 18.0), r.z * near));
    vec2 tilt = -0.004 * near * wave.yz * vec2(0.3, 1.0);                                  // boards are never quite level
    s.cn = normalize(vec3(tilt.x * u_field.zw + tilt.y * vec2(-u_field.w, u_field.z), 1.0));
    return s;
}
"""

LAWN_GROUND = """
Surface grass_floor(vec3 p, float z) {       // earth between the blades near by, and what a lawn looks like as a whole
    float big = fbm(p.xy * 0.35, 4), mid = fbm(p.xy * 2.3, 3), fine = fbm(p.xy * vec2(60.0, 60.0), 3), whole = lawned(p.xy).x;
    float dry = smoothstep(0.52, 0.8, fbm(p.xy * 0.9 + 31.0, 3));
    vec3 V = normalize(u_eye.xyz - p), c = blade_color(fine, dry, p.xy, fwidth(field(p.xy))) * (0.95 + 0.30 * (mid - 0.45) + 0.30 * (big - 0.45)), vis = visibility(z);
    vec3 N = normalize(vec3(V.xy / max(length(V.xy), 1e-3) * 0.9, 1.1));                      // the blades one sees face the eye
    Surface s = surface(p, vec3(0.0, 0.0, 1.0), vec3(0.0));
    s.f0 = -1.0;                             // lit here
    s.glow = mix(turf(mix(vec3(0.034, 0.034, 0.014), c, 0.85), N, V, 0.35, vis, 1.0), whole_lawn(V) * turf(c, N, V, seen(V), vis, 1.0), whole);
    return s;
}
"""
BLADES = """
vec3 blade_color(float hue, float dry, vec2 p, vec2 px) {     // at a place on the ground, over so much of it along the field's axes
    return mix(mix(vec3(0.054, 0.112, 0.023), vec3(0.114, 0.182, 0.037), hue), vec3(0.27, 0.24, 0.10), 0.55 * dry * step(0.35, hue));
}
"""

MEADOW = LAWN_GROUND + "Surface ground(vec3 p, float z) { return grass_floor(p, z); }\n"

TRACK_LAWN = """
float lane_of(float y) { return y / 1.22 + 0.5; }
float lawn(vec2 p) { float l = lane_of(field(p).y); return smoothstep(0.02, 0.06, max(-2.0 - l, l - 6.0)); }
vec2 combed(vec2 dir, vec2 p) { return dir; }
"""
TRACK = LAWN_GROUND + """
Surface ground(vec3 p, float z) {            // rubber crumb with lane lines, grass on both sides
    float y = field(p.xy).y, l = lane_of(y), fy = fwidth(y), out_ = max(-2.0 - l, l - 6.0) * 1.22;
    if (out_ > 0.08) return grass_floor(p, z);
    vec4 crumb = dnoise(vec3(p.xy * 380.0, 1.0)), lump = dnoise(vec3(p.xy * 120.0, 4.0));
    float near = detail(0.0035, p), mid = detail(0.012, p);
    vec3 c = mix(vec3(0.36, 0.060, 0.030), vec3(0.46, 0.095, 0.050), fbm(p.xy * 0.8, 4)) * (1.0 + 0.5 * near * (crumb.x - 0.5) + 0.25 * mid * (lump.x - 0.5));
    float line_ = line((l - clamp(round(l), -2.0, 6.0)) * 1.22, 0.05, fy);
    c = mix(c, vec3(0.78) * (0.92 + 0.16 * near * crumb.x), 0.93 * line_);
    c = mix(c, vec3(0.30), smoothstep(0.0, fy, out_ - 0.025));                                // the kerb
    Surface s = surface(p, normalize(vec3(-0.22 * near * crumb.yz - 0.12 * mid * lump.yz, 1.0)), c);
    s.rough = 0.80;
    s.cavity = 1.0 - 0.35 * near * (1.0 - smoothstep(0.2, 0.55, crumb.x));
    return s;
}
"""

# A football pitch of 105 x 68 m with the lines of law 1 of the Laws of the Game (IFAB): all 12 cm wide, each a part of the area it bounds.
PITCH_LAWN = """
float mown(vec2 q) {                         // which way the mower went across the pitch, in bands as wide as the goal area is deep: 1, -1, or 0 beyond the pitch
    vec2 a = abs(q);
    return a.x > 57.0 || a.y > 38.0 ? 0.0 : a.x < 3.0 ? -1.0 : 1.0 - 2.0 * mod(floor((52.5 - a.x) / 5.5 + 20.0), 2.0);
}
float worn(vec2 q) {                         // trodden bare: the goal mouths and round the penalty marks
    vec2 a = abs(q), g = (a - vec2(51.2, 0.0)) / vec2(1.5, 2.6), k = (a - vec2(41.5, 0.0)) / vec2(0.45, 0.35);
    return max(exp(-dot(g, g)), 0.8 * exp(-dot(k, k)));
}
float lawn(vec2 p) { return 1.0 - 0.72 * worn(field(p)); }
vec2 combed(vec2 dir, vec2 p) { return normalize(dir + 0.9 * mown(field(p)) * vec2(-u_field.w, u_field.z) + 1e-4); }
"""
PITCH_BLADES = """
float paint(vec2 q, vec2 px) {               // the white lines
    vec2 a = abs(q), c = a - vec2(52.5, 34.0);
    float spot = length(vec2(a.x - 41.5, q.y)), mid = length(q), corner = length(c), far = max(px.x, px.y);
    float white = max(max(line(a.x - 52.44, 0.12, px.x), line(q.x, 0.12, px.x)), line(a.y - 33.94, 0.12, px.y));
    white = max(white, max(line(a.x - 36.06, 0.12, px.x) * step(a.y, 20.16), line(a.y - 20.10, 0.12, px.y) * step(36.0, a.x)));       // 16.5 m from the posts and from the goal line
    white = max(white, max(line(a.x - 47.06, 0.12, px.x) * step(a.y, 9.16), line(a.y - 9.10, 0.12, px.y) * step(47.0, a.x)));         // 5.5 m
    white = max(white, max(line(mid - 9.09, 0.12, dot(px, a) / max(mid, 1e-3)), line(spot - 9.09, 0.12, dot(px, abs(vec2(a.x - 41.5, q.y))) / max(spot, 1e-3)) * step(a.x, 36.0)));
    white = max(white, max(line(corner - 0.94, 0.12, far), clamp((0.11 - min(mid, spot)) / far + 0.5, 0.0, 1.0)));
    return white * step(a.x, 52.5 + px.x) * step(a.y, 34.0 + px.y);
}
vec3 blade_color(float hue, float dry, vec2 p, vec2 px) {
    vec2 q = field(p), v = normalize(q - field(u_eye.xy) + 1e-4);
    float bare = worn(q);
    vec3 c = mix(vec3(0.042, 0.088, 0.018), vec3(0.096, 0.165, 0.032), hue);
    c *= 1.0 + mown(q) * (0.06 + 0.16 * v.y);                                                 // blades that lean away show their lit side
    c = mix(c, vec3(0.20, 0.165, 0.075), min(0.75 * bare * step(0.25, hue) + 0.25 * dry * step(0.45, hue), 1.0));
    return mix(c, vec3(0.80), paint(q, px) * (0.84 + 0.30 * (hue - 0.5)) * (1.0 - 0.5 * bare));
}
"""

SAND = """
Surface ground(vec3 p, float z) {            // wind ripples, grains, footprints
    float low = traces(p.xy, 0.0).r, pressed = clamp(1.0 - low / u_layer, 0.0, 1.0), px = 2.0 * z * u_unproj.y * u_screen.y;
    vec2 q = p.xy + 0.35 * vec2(fbm(p.xy * 0.9, 3), fbm(p.xy * 0.9 + 9.0, 3));
    float a = 6.2831853 * (q.x * 9.0 + 1.6 * fbm(p.xy * vec2(1.2, 2.2), 3)), keep = (1.0 - smoothstep(0.012, 0.05, px)) * (1.0 - smoothstep(0.0, 0.35, pressed)) * (0.35 + 0.65 * smoothstep(0.35, 0.6, fbm(p.xy * 0.45, 3)));
    vec3 n = soft_normal(p.xy, z);
    n = normalize(n + vec3(-0.17 * keep * (cos(a) + 0.35 * cos(2.0 * a + 0.8)), -0.03 * keep * cos(a), 0.0));
    vec4 grain = dnoise(vec3(p.xy * 1100.0, 2.0)), clod = dnoise(vec3(p.xy * 160.0, 5.0));
    float near = detail(0.0012, p), mid = detail(0.008, p);
    n = normalize(n - vec3((0.20 * near * grain.yz + 0.10 * mid * (0.4 + pressed) * clod.yz), 0.0));
    vec3 c = mix(vec3(0.42, 0.30, 0.175), vec3(0.56, 0.43, 0.275), fbm(p.xy * 0.6, 4)) * (1.0 + 0.45 * near * (grain.x - 0.5)) * (1.0 - 0.18 * pressed);
    Surface s = surface(p, n, c);
    s.rough = 0.92; s.f0 = 0.03;
    s.cavity = clamp(1.0 - 0.45 * clamp((traces(p.xy, 4.0).r - low) / u_layer, 0.0, 1.0), 0.0, 1.0);
    return s;
}
"""

SNOW = """
Surface ground(vec3 p, float z) {            // soft drifts, footprints, crystals that catch the sun
    float low = traces(p.xy, 0.0).r, pressed = clamp(1.0 - low / u_layer, 0.0, 1.0);
    vec4 drift = dnoise(vec3(p.xy * vec2(0.9, 0.55), 3.0)), lump = dnoise(vec3(p.xy * 14.0, 6.0)), crust = dnoise(vec3(p.xy * 210.0, 8.0));
    float near = detail(0.006, p), mid = detail(0.09, p);
    vec3 n = normalize(soft_normal(p.xy, z) - vec3(0.10 * drift.yz + 0.045 * mid * lump.yz + (0.05 + 0.12 * pressed) * near * crust.yz, 0.0));
    Surface s = surface(p, n, mix(vec3(0.86, 0.88, 0.90), vec3(0.74, 0.80, 0.87), 0.5 * pressed));
    s.rough = 0.75; s.f0 = 0.02;
    s.wrap = vec3(0.22, 0.28, 0.36);                                                          // light travels through snow, blue the farthest
    s.cavity = clamp(1.0 - 0.35 * clamp((traces(p.xy, 4.0).r - low) / u_layer, 0.0, 1.0), 0.0, 1.0);
    vec3 v = normalize(u_eye.xyz - p), h = normalize(v + u_key.xyz);
    for (int k = 0; k < 2; ++k) {                                                             // crystals: a few facets per cell happen to face half-way
        float cell = k == 0 ? 0.004 : 0.011;
        vec3 r = hash3(ivec3(floor(p.xy / cell), 90 + k)), f = normalize(vec3((r.xy - 0.5) * 1.3, 1.0));
        vec2 at = fract(p.xy / cell) - 0.5;
        s.glow += u_key_rgb.rgb * 26.0 * smoothstep(0.9975, 0.9998, dot(f, h)) * (1.0 - smoothstep(0.1, 0.32, length(at))) * detail(cell * 0.7, p) * step(0.55, r.z) * visibility(z).z;
    }
    return s;
}
"""

SHALLOWS = """
Surface ground(vec3 p, float z) {            // a salt pan under a finger of water: the sky at your feet
    vec2 q = p.xy * 0.75, cell = floor(q);
    float d1 = 9.0, d2 = 9.0;
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
        vec2 c = cell + vec2(x, y);
        float d = length(c + 0.15 + 0.7 * hash3(ivec3(c, 21)).xy - q + 0.10 * (fbm(p.xy * 3.0, 3) - 0.45));
        if (d < d1) { d2 = d1; d1 = d; } else d2 = min(d2, d);
    }
    float ridge = 1.0 - smoothstep(0.0, 0.10, d2 - d1), px = 2.0 * z * u_unproj.y * u_screen.y;
    vec3 c = mix(vec3(0.42, 0.40, 0.36), vec3(0.62, 0.61, 0.58), fbm(p.xy * 4.0, 4)) * (1.0 + 0.35 * ridge) * (0.85 + 0.3 * vnoise(p.xy * 60.0) * detail(0.02, p));
    Surface s = surface(p, vec3(0.0, 0.0, 1.0), c * exp(-vec3(3.0, 1.2, 0.8) * 0.12));        // the light has gone through the water twice
    s.rough = 0.9;
    vec3 n = ripple_normal(p.xy);
    vec4 w1 = dnoise(vec3(p.xy * vec2(6.0, 9.0) - vec2(0.5, 0.2) * u_eye.w, 0.35 * u_eye.w)), w2 = dnoise(vec3(p.xy * vec2(21.0, 27.0) + vec2(0.3, 0.8) * u_eye.w, 0.8 * u_eye.w));
    float breeze = smoothstep(0.45, 0.75, fbm(p.xy * 0.16 + 0.03 * u_eye.w, 3)), far = 1.0 - smoothstep(0.01, 0.06, px);
    n = normalize(n - vec3((0.0022 * w1.yz + 0.0016 * w2.yz) * (0.35 + 1.8 * breeze) * far, 0.0));
    s.coat = 1.0; s.coat_f0 = 0.02; s.cn = n; s.coat_rough = 0.012 + 0.05 * breeze * (1.0 - far);
    return s;
}
"""

# The ground of a photo: what the photo shows below the horizon, laid on the floor as seen from the height it was taken at. The bodies take
# from it the share of the light they block.
PHOTO = """
#define PHOTO
vec3 photo(vec3 p) {
    vec3 d = normalize(vec3(p.xy - u_spot.xy, -u_spot.z));
    vec2 uv = dome_uv(d), a = dFdx(uv), b = dFdy(uv);
    a.x -= round(a.x); b.x -= round(b.x);    // the photo's seam
    float z = -(u_view * vec4(p, 1.0)).z, unsharp = max(1.7 * u_lens.x * abs(z * u_lens.y - 1.0) / (2.0 * z * u_unproj.y * u_screen.y), 1.0);        // pixels the lens blurs this point over
    return min(textureGrad(u_sky, uv, a * unsharp, b * unsharp).rgb, vec3(400.0));
}
Surface ground(vec3 p, float z) { return surface(p, vec3(0.0, 0.0, 1.0), vec3(0.3)); }
"""


@dataclass(frozen=True)
class Field:
    """A court, a pitch, a track: lines on the ground in coordinates of their own (GLSL: field(p.xy)), x along the length from its middle, and what stands
    at its two ends. RenderOptions.place_at puts it somewhere."""
    turn: Optional[float] = None              # without that, the azimuth of its length from the place's [rad]; None: along the world's x axis, its middle at the origin
    ahead: float = 0.0                        # and how far its middle lies ahead of the clip's [m]
    half: float = 0.0                         # half its length [m]
    things: Optional[Callable] = None         # markers (goals.py) at the end x > 0; the other end has them, too, turned half round


@dataclass(frozen=True)
class Place:
    """One place. Directions are relative to the camera's line of sight when the clip opens, so the light falls well on the first view."""
    key_dir: tuple                            # toward the key light (the sun or a lamp)
    ground: str                               # GLSL: Surface ground(vec3 p, float z)
    label: str = ""                           # what the viewer shows
    air: Optional[dict] = None                # sky.Dome's air parameters
    studio: Optional[dict] = None             # or its lamps, the key first
    room: Optional[tuple] = None              # walls round the scene, along its field: half length, half width, height [m]
    field: Optional[Field] = None
    photo: Optional[str] = None               # or a 360-degree photo with its real brightness (.hdr, .exr)
    height: float = 1.6                       # and the height above the ground it was taken at [m]
    backdrop: Optional[tuple] = None          # (horizon, zenith) display colours behind the scene instead of the dome
    exposure: float = 0.85                    # the display value of a white surface half facing up, half facing the light
    haze: float = 110.0                       # distance over which the ground dissolves into the backdrop or the photo [m]; an open plain goes on to its end
    pool: float = 0.0                         # radius of the light's pool on the ground [m]; 0: everywhere
    mirror: float = 0.0                       # the ground reflects the bodies: resolution of that image over the picture's
    soft: float = 0.0                         # thickness of sand or snow that keeps footprints [m]
    water: float = 0.0                        # depth of water that ripples [m]
    grass: float = 0.0                        # height of the blades [m]
    lawn: str = "float lawn(vec2 p) { return 1.0; }\nvec2 combed(vec2 dir, vec2 p) { return dir; }\n"       # GLSL: where they grow, 0 to 1, and which way a blade leans that would lean toward dir
    blades: str = BLADES                      # GLSL: vec3 blade_color(float hue, float dry, vec2 p, vec2 px)
    sky_blur: float = 0.0                     # mip level of the backdrop
    glow: float = 0.05                        # bloom
    vignette: float = 0.12
    contrast: float = 1.06
    grain: float = 0.0                        # film grain in the mid tones, display values
    tone: tuple = (1.0, 1.0, 1.0)             # white balance; outdoors by day it takes out about half of the sunlight's warm tint

    @property
    def plain(self) -> float:
        """How far the ground goes in open country, to the woods or the hills [m]; 0: not in open country."""
        if self.air is None:
            return 0.0
        woods = self.air.get("woods", (0.0, 0.0))
        return 1000.0 * (woods[0] if woods[1] > 0.0 else self.air["hills"][1])

    def dome(self, ctx) -> Dome:
        return Dome(ctx, self.key_dir, air=self.air, studio=self.studio, photo=self.photo)


def _studio(label: str, board: float, wall: float, back: tuple, ground: str = BOARD, bank: float = 34, **kw) -> Place:
    lamps = [dict(dir=_toward(46, 125), half=(0.40, 0.52, 0.05), rgb=(21.5, 20.8, 19.9)),        # key: a softbox in front, to the left
             dict(dir=_toward(14, -128), half=(0.85, 0.85, 0.35), rgb=(2.1, 2.1, 2.15)),          # a large, weak fill on the other side
             dict(dir=_toward(bank, 4), half=(1.1, 0.24, 0.10), rgb=(7.6, 7.8, 8.2)),             # a wide bank behind the body, for its edges and a sheen on the floor
             dict(dir=_toward(38, -62), half=(0.12, 0.6, 0.05), rgb=(10.5, 10.8, 11.4))]
    kw = dict(dict(haze=9.0, mirror=0.5), **kw)
    return Place(key_dir=_toward(46, 125), label=label, studio=dict(lamps=lamps, wall=(wall,) * 3, ground=(0.6 * wall,) * 3),
                 ground=ground.replace("BOARD", str(board)), backdrop=back, **kw)


def _gym() -> Place:
    room, turn, eye = (15.6, 11.0, 8.0), 0.30, 1.6
    x, y, wide, long = ROOF_LIGHT
    up, far = room[2] - eye, np.hypot(x, y)
    key = _toward(np.degrees(np.arctan2(up, far)), np.degrees(np.arctan2(y, x) + turn))
    lamps = [dict(dir=key, half=(wide / np.hypot(up, far), long * key[2] / np.hypot(up, far), 0.0), rgb=ROOF_RGB)]
    return Place(key_dir=key, label="Court", room=room, field=Field(turn, 2.6, 14.0, goals.basketball), height=eye, studio=dict(lamps=lamps, ground=(1.1, 0.75, 0.42), hall=(*room, eye), along=turn),
                 ground=COURT, haze=26.0, mirror=1.0, sky_blur=1.8, exposure=0.85, glow=0.06)


PHOTOS = (".hdr", ".exr")


def get(name: str) -> Place:
    """A place by its name in PLACES, or the path of a 360-degree photo."""
    if name in PLACES:
        return PLACES[name]
    assert Path(name).suffix.lower() in PHOTOS, f"place must be one of {', '.join(PLACES)}, or a 360-degree photo (.hdr, .exr); got {name!r}"
    return Place(key_dir=(0.0, 0.0, 1.0), label=Path(name).stem, photo=str(name), ground=PHOTO, exposure=0.90, haze=70.0, glow=0.04, grain=0.025)


PLACES = {
    "studio": _studio("Studio", 0.10, 0.10, ((0.060, 0.064, 0.072), (0.012, 0.013, 0.016)), exposure=0.95, vignette=0.22, pool=4.5),
    "white": _studio("White", 0.78, 0.55, ((0.80, 0.81, 0.82), (0.93, 0.94, 0.95)), exposure=0.80, glow=0.03, vignette=0.05),
    "grid": _studio("Grid", 0.0, 0.05, ((0.012, 0.016, 0.026), (0.002, 0.003, 0.006)), ground=GRID, bank=72, exposure=0.95, vignette=0.25, haze=14.0, mirror=1.0, glow=0.10),        # the bank overhead: black glass would mirror it as a grey field
    "court": _gym(),
    "track": Place(key_dir=_toward(38, 118), label="Track", air=dict(haze=1.6, clouds=(0.50, 1.0, 1.9, 40.0), hills=(1.1, 3.4, 3.4, 9.0), green=(0.06, 0.10, 0.03), ground=(0.06, 0.09, 0.03), woods=(0.13, 0.017, 0.0), ice=(0.35, 1.9), seed=5.0),
                   ground=TRACK, field=Field(), lawn=TRACK_LAWN, grass=0.035, tone=(0.96, 1.0, 1.07), exposure=1.25),
    "pitch": Place(key_dir=_toward(36, 122), label="Pitch", air=dict(haze=1.6, clouds=(0.50, 1.0, 1.9, 40.0), hills=(1.1, 3.0, 3.0, 9.0), green=(0.06, 0.10, 0.03), ground=(0.06, 0.09, 0.03), woods=(0.20, 0.030, 0.0), ice=(0.35, 1.9), seed=14.0),
                   ground=MEADOW, field=Field(0.25, -38.5, 52.5, goals.football), lawn=PITCH_LAWN, blades=PITCH_BLADES, grass=0.025, tone=(0.96, 1.0, 1.07), exposure=1.25),
    "meadow": Place(key_dir=_toward(34, 62), label="Meadow", air=dict(haze=1.6, clouds=(0.52, 1.0, 1.9, 40.0), hills=(2.4, 4.4, 4.2, 1.25), green=(0.07, 0.11, 0.035), ground=(0.06, 0.09, 0.03), woods=(0.30, 0.016, 0.0), ice=(0.35, 0.4), seed=2.0),
                    ground=MEADOW, grass=0.060, tone=(0.96, 1.0, 1.07), exposure=1.30),
    "sand": Place(key_dir=_toward(24, 72), label="Sand", air=dict(haze=1.5, hills=(0.8, 2.6, 3.0, 9.0), green=(0.36, 0.26, 0.15), ground=(0.42, 0.31, 0.19), ice=(0.5, 0.3), seed=11.0),
                  ground=SAND, soft=0.014, exposure=1.05),
    "snow": Place(key_dir=_toward(19, 64), label="Snow", air=dict(haze=0.9, hills=(2.6, 4.6, 4.4, -0.6), ground=(0.74, 0.77, 0.82), woods=(0.42, 0.014, 1.0), ice=(0.45, 0.9), seed=4.0),
                  ground=SNOW, soft=0.035, exposure=1.10, tone=(0.95, 1.0, 1.08)),
    "water": Place(key_dir=_toward(5, 35), label="Shallow water", air=dict(haze=1.6, clouds=(0.50, 1.4, 2.2, 34.0), hills=(1.3, 3.0, 2.6, 9.0), ice=(0.6, 1.2), seed=8.0),
                   ground=SHALLOWS, water=0.012, mirror=1.0, exposure=0.62, glow=0.07),
}
