"""The surroundings of the realistic look, seen from the origin and baked once: `Dome` holds the radiance over all directions (a sky with
clouds and distant terrain, a photo studio's lamps, or a photo the user gives), blurred copies of it for rough reflections, and its irradiance.

Sky: single scattering plus the isotropic multiple-scattering term of Hillaire 2020 ("A Scalable and Production Ready Sky and Atmosphere
Rendering Technique"), with the coefficients of its reference code (MIT, see NOTICE). Lengths in the bake are kilometres. Clouds: sunlight scattered
once, and light that has wandered through the cloud, of which a thick layer without absorption lets 1 / (1.07 + 0.75 (1 - g) tau) through (Kokhanovsky
2005, "Statistical properties of light reflected and transmitted by a thick horizontally inhomogeneous turbid layer", J. Opt. Soc. Am. A 22, 2419), so
their undersides are light grey. Blurred copies: the split-sum prefilter of Epic Games' "Real Shading in Unreal Engine 4" (2013), sampled from mip
levels. No photo of a place is shipped.
MuJoCo analogue: a skybox texture (mjTEXTURE_SKYBOX), which carries no light."""
from __future__ import annotations

from pathlib import Path

import numpy as np

EYE = 1.7                                    # height above the ground that open country is seen from [m]
FULLSCREEN_VS = """
#version 330
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0); }
"""

# Directions <-> texture: longitude along x (wraps), the zenith at y = 0. Noise: hashed lattices (pcg3d of Jarzynski and Olano, MIT, see NOTICE).
MATH_GLSL = """
const float PI = 3.14159265358979;
const mat2 TURN = 2.03 * mat2(-0.737369, 0.675490, -0.675490, -0.737369);        // the next octave of a noise: twice as fine, turned by the golden angle
vec2 dir_uv(vec3 d) { return vec2(atan(d.y, d.x) / (2.0 * PI) + 0.5, acos(clamp(d.z, -1.0, 1.0)) / PI); }
vec3 uv_dir(vec2 uv) { float a = (uv.x - 0.5) * 2.0 * PI, b = uv.y * PI; return vec3(cos(a) * sin(b), sin(a) * sin(b), cos(b)); }
uvec3 pcg3d(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
vec3 hash3(ivec3 p) { return vec3(pcg3d(uvec3(p + 32768))) * (1.0 / 4294967296.0); }
float vnoise(vec3 p) {                       // value noise in [0, 1]
    ivec3 i = ivec3(floor(p));
    vec3 f = fract(p), u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = mix(hash3(i).x, hash3(i + ivec3(1, 0, 0)).x, u.x), b = mix(hash3(i + ivec3(0, 1, 0)).x, hash3(i + ivec3(1, 1, 0)).x, u.x);
    float c = mix(hash3(i + ivec3(0, 0, 1)).x, hash3(i + ivec3(1, 0, 1)).x, u.x), d = mix(hash3(i + ivec3(0, 1, 1)).x, hash3(i + ivec3(1, 1, 1)).x, u.x);
    return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}
float vnoise(vec2 p) {
    ivec2 i = ivec2(floor(p));
    vec2 f = fract(p), u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return mix(mix(hash3(ivec3(i, 7)).x, hash3(ivec3(i + ivec2(1, 0), 7)).x, u.x), mix(hash3(ivec3(i + ivec2(0, 1), 7)).x, hash3(ivec3(i + ivec2(1, 1), 7)).x, u.x), u.y);
}
float fbm(vec2 p, int n) { float s = 0.0, a = 0.5; for (int i = 0; i < n; ++i) { s += a * vnoise(p); p = TURN * p + 17.3; a *= 0.5; } return s; }
float fbm(vec3 p, int n) { float s = 0.0, a = 0.5; for (int i = 0; i < n; ++i) { s += a * vnoise(p); p = p * 2.03 + 11.7; a *= 0.5; } return s; }
"""

AIR_GLSL = """
const float R0 = 6360.0, R1 = 6460.0;
const vec3 RAYLEIGH = vec3(0.005802, 0.013558, 0.033100), OZONE = vec3(0.000650, 0.001881, 0.000085);
const float MIE_S = 0.003996, MIE_E = 0.004440;
uniform float u_haze;                        // aerosol amount, 1 = clear air
vec3 air(float h) { return vec3(exp(-h / 8.0), exp(-h / 1.2) * u_haze, clamp(h < 25.0 ? h / 15.0 - 2.0 / 3.0 : -h / 15.0 + 8.0 / 3.0, 0.0, 1.0)); }
vec3 air_ext(vec3 d) { return RAYLEIGH * d.x + MIE_E * d.y + OZONE * d.z; }
bool below(float r, float mu) { return mu < 0.0 && r * r * (mu * mu - 1.0) + R0 * R0 > 0.0; }                 // the ray meets the ground
float reach(float r, float mu) { return below(r, mu) ? -r * mu - sqrt(max(r * r * (mu * mu - 1.0) + R0 * R0, 0.0)) : -r * mu + sqrt(max(r * r * (mu * mu - 1.0) + R1 * R1, 0.0)); }
vec3 sun_through(float r, float mu) {        // transmittance to the sun
    if (below(r, mu)) return vec3(0.0);
    float t = reach(r, mu), n = 40.0;
    vec3 tau = vec3(0.0);
    for (float i = 0.0; i < n; ++i) { float s = (i + 0.5) / n * t; tau += air_ext(air(sqrt(r * r + s * s + 2.0 * r * s * mu) - R0)); }
    return exp(-tau * t / n);
}
"""

# Psi of Hillaire 2020: L2 / (1 - f_ms) over (cos of the sun's zenith angle, height)
MULTI_FS = "#version 330\n" + MATH_GLSL + AIR_GLSL + """
out vec4 o;
void main() {
    float mu_s = gl_FragCoord.x / 32.0 * 2.0 - 1.0, r = R0 + 0.01 + (gl_FragCoord.y - 0.5) / 31.0 * (R1 - R0 - 0.02);
    vec3 sun = vec3(sqrt(max(0.0, 1.0 - mu_s * mu_s)), 0.0, mu_s), L2 = vec3(0.0), F = vec3(0.0);
    for (int k = 0; k < 64; ++k) {
        float z = 1.0 - (2.0 * float(k) + 1.0) / 64.0, a = 2.39996323 * float(k);
        vec3 d = vec3(cos(a) * sqrt(1.0 - z * z), sin(a) * sqrt(1.0 - z * z), z), T = vec3(1.0);
        float t = reach(r, z), dt = t / 20.0;
        for (float i = 0.0; i < 20.0; ++i) {
            vec3 x = vec3(0.0, 0.0, r) + d * (i + 0.5) * dt;
            float rx = length(x);
            vec3 q = air(rx - R0), S = RAYLEIGH * q.x + MIE_S * q.y, E = air_ext(q), dT = exp(-E * dt);
            L2 += T * (S - S * dT) / E * sun_through(rx, dot(x, sun) / rx) / (4.0 * PI);
            F += T * (S - S * dT) / E;
            T *= dT;
        }
        if (below(r, z)) { vec3 x = vec3(0.0, 0.0, r) + d * t; float m = dot(x, sun) / length(x); L2 += T * sun_through(R0 + 0.01, m) * max(m, 0.0) * 0.3 / PI; }
    }
    o = vec4(L2 / 64.0 / (1.0 - F / 64.0), 1.0);
}
"""

DOME_FS = "#version 330\n" + MATH_GLSL + AIR_GLSL + f"const float EYE = {0.001 * EYE};" + """
uniform sampler2D u_multi;
uniform vec2 u_size;
uniform vec3 u_sun, u_ground;                // toward the sun; the far ground's albedo
uniform vec4 u_cloud;                        // coverage, base and top height, optical density
uniform vec4 u_hill;                         // highest peak, nearest foot, wavelength, snow line (km)
uniform vec3 u_green;                        // vegetation colour of the lower slopes
uniform float u_overcast, u_seed;
uniform sampler2D u_trans;
uniform sampler3D u_noise;
uniform vec3 u_tree;                         // woods: distance, height [km]; 1 = firs with snow on them
uniform vec2 u_ice;                          // veils of ice cloud high up: how thick, which way they are drawn out
uniform vec4 u_sub;                          // shift within the texel, pass number, 1 / passes
out vec4 o;

vec3 sun_at(float r, float mu) { return below(r, mu) ? vec3(0.0) : textureLod(u_trans, vec2((mu + 0.25) / 1.25, sqrt(clamp((r - R0) / (R1 - R0), 0.0, 1.0))), 0.0).rgb; }
vec3 multi(float h, float mu) { return texture(u_multi, vec2(mu * 0.5 + 0.5, clamp(h / (R1 - R0), 0.0, 1.0) * (31.0 / 32.0) + 0.5 / 32.0)).rgb; }
float ray_phase(float c) { return 3.0 / (16.0 * PI) * (1.0 + c * c); }
float hg(float c, float g) { return (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * c, 1.5)); }
float mie_phase(float c) { const float g = 0.8; return 3.0 / (8.0 * PI) * (1.0 - g * g) / (2.0 + g * g) * (1.0 + c * c) / pow(1.0 + g * g - 2.0 * g * c, 1.5); }

// light scattered into the ray over [0, tmax] km, and what it lets through
vec3 scatter(vec3 d, float tmax, out vec3 T) {
    vec3 L = vec3(0.0), p = vec3(0.0, 0.0, R0 + 0.05);
    float c = dot(d, u_sun), last = 0.0, n = 48.0;
    T = vec3(1.0);
    for (float i = 1.0; i <= n; ++i) {
        float t = tmax * (i / n) * (i / n), dt = t - last;
        vec3 x = p + d * (last + 0.5 * dt);
        float r = length(x), mu = dot(x, u_sun) / r;
        vec3 q = air(r - R0), E = air_ext(q), dT = exp(-E * dt), R = RAYLEIGH * q.x;
        float M = MIE_S * q.y;
        vec3 S = sun_at(r, mu) * (R * ray_phase(c) + M * mie_phase(c)) + multi(r - R0, mu) * (R + M);
        L += T * (S - S * dT) / E;
        T *= dT;
        last = t;
    }
    return L;
}

vec3 sky_light(vec3 n) {                     // coarse irradiance / pi of the sky, for the terrain and the clouds
    vec3 T, s = vec3(0.0);
    s += scatter(normalize(n + vec3(0.0, 0.0, 0.6)), reach(R0 + 0.05, normalize(n + vec3(0.0, 0.0, 0.6)).z), T);
    return s;
}

float hill(vec2 p, int n) {
    float d = length(p), m = smoothstep(u_hill.y, u_hill.y * 2.6, d);
    if (m <= 0.0 || u_hill.x <= 0.0) return 0.0;
    vec2 q = p / u_hill.z + u_seed;
    float s = 0.0, a = 0.55, w = 1.0;
    for (int i = 0; i < n; ++i) {            // ridges: folded noise, each octave weighted by the one above it
        float v = 1.0 - abs(2.0 * vnoise(q) - 1.0);
        v *= v * w;
        w = clamp(v * 1.5 + 0.22, 0.0, 1.0);
        s += a * v;
        q = TURN * q + 5.1;
        a *= 0.47;
    }
    return u_hill.x * m * s * (0.35 + 0.95 * vnoise(p / u_hill.z * 0.37 + u_seed * 3.0));
}

float cnoise(vec3 p) { vec3 i = floor(p), f = p - i; return textureLod(u_noise, (i + f * f * (3.0 - 2.0 * f) + 0.5) / 64.0, 0.0).r; }
float cfbm(vec3 p, int n) { float s = 0.0, a = 0.5; for (int i = 0; i < n; ++i) { s += a * cnoise(p); p = p * 2.03 + 11.7; a *= 0.5; } return s; }
const mat3 TUMBLE = mat3(0.8047, 0.5059, -0.3106, -0.3106, 0.8047, 0.5059, 0.5059, -0.3106, 0.8047);        // an eighth of a turn about the diagonal: no octave lies along the last one's lattice
float puffs(vec3 p, int n) {                 // folded noise: round billows with creases between them
    float s = 0.0, a = 0.55;
    for (int i = 0; i < n; ++i) { p = TUMBLE * p; s += a * abs(2.0 * cnoise(p) - 1.0); p = p * 2.17 + 7.3; a *= 0.5; }
    return s;
}

float cloud(vec3 p, int n) {                 // density at p (km): coarse shapes, flat below and domed above, with billows cut out of their edges
    float h = (p.z - u_cloud.y) / (u_cloud.z - u_cloud.y);
    if (h < 0.0 || h > 1.0) return 0.0;
    float base = cfbm(p * vec3(0.75, 0.75, 0.4) + u_seed, 3) * 1.14, top = 1.0 - h * h;
    float cover = clamp((base - 1.0 + u_cloud.x * (0.55 + 0.45 * top)) / 0.16, 0.0, 1.0) * smoothstep(0.0, 0.07, h) * top;
    return cover <= 0.0 ? 0.0 : smoothstep(0.0, 0.5, cover - (1.0 - cover) * max(1.25 - 2.2 * puffs(p * 3.1 + 3.7, n), 0.0));
}

float veil(vec2 p) {                         // optical depth of the ice clouds over p [km]: patches of long fibres, bent as the wind bends them
    vec2 q = mat2(cos(u_ice.y), sin(u_ice.y), -sin(u_ice.y), cos(u_ice.y)) * p + u_seed * 7.0;
    q += vec2(10.0, 12.0) * vec2(fbm(q * 0.021, 3), fbm(q * 0.021 + 31.0, 3)) + 2.8 * vec2(fbm(q * 0.09 + 5.0, 3), fbm(q * 0.09 + 47.0, 3));
    float patch_ = smoothstep(0.36, 0.72, fbm(q * vec2(0.016, 0.040), 4)), fibre = fbm(q * vec2(0.10, 0.75), 6), fine = fbm(q * vec2(0.45, 4.2) + 9.0, 4);
    return u_ice.x * patch_ * smoothstep(0.22, 0.80, fibre * (0.70 + 0.55 * fine));
}

float crowns(vec2 p, out float tone) {       // tree tops [km]: a dome per tree, woods with clearings
    vec2 q = p / 0.0075 + 0.35 * vec2(vnoise(p / 0.0021), vnoise(p / 0.0021 + 7.0)), c = floor(q);
    float best = 0.0;
    tone = 0.5;
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
        vec3 r = hash3(ivec3(c + vec2(x, y), 5));
        vec2 o_ = c + vec2(x, y) + 0.2 + 0.6 * r.xy - q;
        float h = mix(sqrt(max(1.0 - dot(o_, o_) * 1.15, 0.0)), max(1.0 - 1.25 * length(o_), 0.0), u_tree.z) * (0.55 + 0.45 * r.z);
        if (h > best) { best = h; tone = r.x; }
    }
    float wood = smoothstep(0.40, 0.50, vnoise(p / 0.11 + u_seed) * 0.7 + 0.3 * vnoise(p / 0.035 + 3.0));
    float twig = 0.16 * (vnoise(p / 0.0011) - 0.5) + 0.10 * (vnoise(p / 0.0005) - 0.5);
    return u_tree.y * wood * (0.30 + 0.70 * best + twig) * (0.70 + 0.6 * vnoise(p / 0.04 + 9.0));
}

void main() {
    vec2 uv = (gl_FragCoord.xy + u_sub.xy) / u_size;
    vec3 d = uv_dir(uv), jit = hash3(ivec3(gl_FragCoord.xy, 3 + int(u_sub.z)));
    float mu = d.z;
    if (u_overcast > 0.0) {                  // even cloud, three times as bright at the zenith as at the horizon
        float w = smoothstep(-0.02, 0.0, mu), cl = 0.85 + 0.3 * fbm(d.xy / (abs(mu) + 0.25) * 2.2 + u_seed, 5);
        o = vec4(mix(u_ground * (7.0 / 9.0), vec3(0.93, 0.97, 1.03) * (1.0 + 2.0 * max(mu, 0.0)) / 3.0 * mix(1.0, cl, smoothstep(0.0, 0.25, mu)), w), 1.0) * u_sub.w;
        return;
    }
    vec3 T, E_sun = sun_at(R0 + 0.05, u_sun.z), amb = sky_light(vec3(0.0, 0.0, 1.0));
    float far = reach(R0 + 0.05, mu);
    vec3 L = scatter(d, far, T);
    float solid = 0.0;
    if (mu < 0.0) {                          // the plain to the horizon
        vec3 ground = u_ground / PI * (E_sun * max(u_sun.z, 0.0) + PI * amb);
        float t = min(EYE / max(-mu, 1e-5), far);
        vec3 Tg;
        vec3 Lg = scatter(d, max(t, 0.02), Tg);
        L = ground * Tg + Lg;
        solid = 1.0;
    }
    if (mu > -0.004 && mu < 0.2 && u_tree.y > 0.0) {          // woods at the edge of the plain
        float flat_ = length(d.xy), dt = 0.0022, tone;
        for (float t = u_tree.x + jit.y * dt; t < u_tree.x * 3.5; t += dt) {
            vec2 x = d.xy / flat_ * t;
            float z = EYE + t * mu / flat_, h = crowns(x, tone) * smoothstep(1.0, 1.25, t / u_tree.x);
            if (z > u_tree.y * 1.3) break;
            if (z < h) {
                float e = 0.0012, un;
                vec3 n = normalize(vec3(h - crowns(x + vec2(e, 0.0), un), h - crowns(x + vec2(0.0, e), un), e * 0.8));
                float leaf = fbm(vec3(x, z) * 900.0, 3), deep = clamp(z / max(h, 1e-5), 0.0, 1.0), white = u_tree.z * 0.75 * smoothstep(0.35, 0.85, 0.8 * leaf + 0.7 * n.z);
                n = normalize(n + 1.3 * (hash3(ivec3(vec3(x, z) * 1500.0)) - 0.5));
                vec3 leafy = mix(mix(vec3(0.030, 0.052, 0.014), vec3(0.075, 0.095, 0.022), tone), mix(vec3(0.020, 0.030, 0.021), vec3(0.042, 0.055, 0.037), tone), u_tree.z) * (0.5 + 1.1 * leaf);
                leafy = mix(leafy, vec3(0.74, 0.77, 0.82), white);
                vec3 surf = leafy / PI * (E_sun * (max(dot(n, u_sun), 0.0) + 0.12) * mix(0.25, 1.0, deep) + PI * amb * mix(0.25, 0.9, deep));
                vec3 Th;
                vec3 Lh = scatter(d, t, Th);
                L = surf * Th + Lh;
                solid = 1.0;
                break;
            }
            dt = 0.0022 * t / u_tree.x;
        }
    }
    if (solid < 0.5 && mu < 0.5 && u_hill.x > 0.0) {
        float t = u_hill.y * (0.8 + 0.01 * jit.x), last = t;
        bool hit = false;
        for (int i = 0; i < 420 && t < 60.0; ++i) {
            vec3 x = d * t;
            float gap = x.z - hill(x.xy, 7);
            if (gap < 0.0) { hit = true; break; }
            if (x.z > u_hill.x * 1.35) break;
            last = t;
            t += max(0.0055 * t, 0.35 * gap);
        }
        if (hit) {
            for (int i = 0; i < 10; ++i) { float m = 0.5 * (last + t); if (d.z * m < hill(d.xy * m, 9)) t = m; else last = m; }
            vec2 x = d.xy * t;
            float e = max(0.0012 * t, 0.004), h = hill(x, 11);
            vec3 n = normalize(vec3(h - hill(x + vec2(e, 0.0), 11), h - hill(x + vec2(0.0, e), 11), e));
            float lit = 1.0;
            for (float s = 0.05 * (1.0 + 0.35 * jit.z); s < 3.5; s *= 1.3) lit = min(lit, clamp(1.0 + (h + 0.012 + s * u_sun.z - hill(x + u_sun.xy * s, 6)) / (0.03 * s), 0.0, 1.0));
            float grain = fbm(x * 9.0, 5), rock = 1.0 - smoothstep(0.55, 0.74, n.z + 0.25 * (grain - 0.5));
            vec3 alb = mix(u_green * (0.6 + 0.9 * grain), vec3(0.20, 0.18, 0.165) * (0.6 + 0.8 * grain), rock);
            alb = mix(alb, vec3(0.80, 0.83, 0.88), smoothstep(-0.12, 0.10, h - u_hill.w + 0.5 * (grain - 0.5)) * smoothstep(0.42, 0.62, n.z));
            vec3 surf = alb / PI * (E_sun * max(dot(n, u_sun), 0.0) * lit + PI * amb * (0.55 + 0.45 * n.z));
            vec3 Th;
            vec3 Lh = scatter(d, t, Th);
            L = surf * Th + Lh;
            solid = 1.0;
        }
    }
    if (solid < 0.5 && mu > 0.0 && u_ice.x > 0.0) {
        const float r = R0 + 9.0;
        float t = -R0 * mu + sqrt(R0 * R0 * (mu * mu - 1.0) + r * r), c = dot(d, u_sun), slant = (R0 * mu + t) / r;
        float keep = exp(-veil(d.xy * t) / max(slant, 0.12) * smoothstep(0.0, 0.10, mu));
        vec3 Tc, Lc = scatter(d, t, Tc);
        vec3 E = sun_at(r, u_sun.z) * (0.55 * hg(c, 0.80) + 0.65 * hg(c, 0.15)) + amb * 0.8;
        L = Lc + (L - Lc) * keep + Tc * E * (1.0 - keep);
    }
    if (solid < 0.5 && mu > 0.012 && u_cloud.x > 0.0) {
        float t0 = u_cloud.y / mu, t1 = min(u_cloud.z / mu, t0 + 14.0), n = 100.0, dt = (t1 - t0) / n, c = dot(d, u_sun), keep = 1.0;
        vec3 sum = vec3(0.0), E = sun_at(R0 + u_cloud.y, u_sun.z);
        for (float i = 0.0; i < n && keep > 0.01; ++i) {
            vec3 x = d * (t0 + (i + jit.x) * dt);
            float rho = cloud(x, 5) * u_cloud.w;
            if (rho <= 0.0) continue;
            float tau = 0.0;
            for (float s = 0.02; s < 1.0; s *= 1.7) tau += cloud(x + u_sun * s, 4) * u_cloud.w * s * 0.7;
            float h = (x.z - u_cloud.y) / (u_cloud.z - u_cloud.y), dT = exp(-rho * dt);
            // tau: the way to the sun. Light that wandered through the cloud is weaker close under its skin, and deep down depends on the sun's height alone
            float steep = mix(0.95, max(u_sun.z, 0.1), 1.0 - exp(-0.15 * tau)), wander = 0.95 * steep / PI / (1.07 + 0.11 * tau) * (1.0 - 0.55 * exp(-0.45 * tau));
            vec3 below_ = dot(u_ground, vec3(0.3, 0.5, 0.2)) / PI * (E * max(u_sun.z, 0.0) + PI * amb);        // from the ground
            sum += keep * (1.0 - dT) * (E * (0.9 * exp(-tau) * hg(c, 0.8) + wander) + amb * mix(0.5, 0.9, h) + below_ * mix(0.9, 0.3, h));
            keep *= dT;
        }
        vec3 Tc;
        vec3 Lc = scatter(d, t0, Tc);
        float fade = smoothstep(0.012, 0.09, mu);        // the far ones melt into the haze
        L = mix(L, L * keep + sum * Tc + Lc * (1.0 - keep), fade);
    }
    o = vec4(L, 1.0 - solid) * u_sub.w;
}
"""

# The way out of the air toward the sun, over (cos of its zenith angle from -0.25, square root of the height)
TRANS_FS = "#version 330\n" + MATH_GLSL + AIR_GLSL + """
out vec4 o;
void main() {
    float mu = gl_FragCoord.x / 256.0 * 1.25 - 0.25, h = gl_FragCoord.y / 64.0, r = R0 + h * h * (R1 - R0), t = -r * mu + sqrt(r * r * (mu * mu - 1.0) + R1 * R1);
    vec3 tau = vec3(0.0);
    for (float i = 0.0; i < 80.0; ++i) { float s = (i + 0.5) / 80.0 * t; tau += air_ext(air(max(sqrt(r * r + s * s + 2.0 * r * s * mu) - R0, 0.0))); }
    o = vec4(exp(-tau * t / 80.0), 1.0);
}
"""

# A dark room with rectangular lamps: each lamp is a centre direction, half sizes (tangents), a colour and an edge softness.
# A sports hall, for the dome and, straight from where the camera is, for what stands behind the scene. FLOOR: the colour of its light from the floor. Its
# key light falls through a window in the roof: the middle along and across the hall, half its size [m], radiance.
ROOF_LIGHT, ROOF_RGB = (-1.45, 5.0, 1.2, 1.6), (124.0, 121.0, 115.0)
HALL_GLSL = f"const vec4 ROOF_LIGHT = vec4{ROOF_LIGHT}; const vec3 ROOF_RGB = vec3{ROOF_RGB};" + """
float within(float d, float w, float px) { px = max(px, 0.01); return clamp((w + 0.5 * px - abs(d)) / px, 0.0, min(1.0, 2.0 * w / px)); }     // a stripe's share of the pixel, w to both sides
// What one sees from a point in the direction d, both along the hall's length, across it and up from the middle of its floor; half its length, half its width,
// its height [m]; the pixel's angle [rad], the lens' radius [m] and 1 / the distance in focus. Radiance, a white floor's being about 5, and the roof window's share.
vec4 hall(vec3 from, vec3 d, vec3 size, vec3 blur) {
    float L = size.x, W = size.y, H = size.z, bay = L / 3.0;
    vec3 a = max(abs(d), vec3(1e-5)), t3 = (vec3(L, W, d.z > 0.0 ? H : 0.0) - vec3(from.xy * sign(d.xy), from.z)) * vec3(1.0, 1.0, d.z > 0.0 ? 1.0 : -1.0) / a;
    float t = min(t3.x, min(t3.y, t3.z));
    vec3 p = from + d * t;
    bool end = t == t3.x, side = t == t3.y;
    vec3 q = d / (end ? a.x : side ? a.y : a.z), px = max(blur.x, blur.y * abs(blur.z - 1.0 / t)) * t * sqrt(1.0 + q * q);        // what a pixel covers along each axis [m]
    float corner = 1.0 - 0.32 * exp(-min(end ? 99.0 : L - abs(p.x), side ? 99.0 : W - abs(p.y)) / 0.8);
    if (!end && !side) {
        if (d.z < 0.0) return vec4(FLOOR, 0.0);
        // the roof: ribbed sheet on steel beams, and rows of lamps between them
        float m = (fract(p.x / bay) - 0.5) * bay, cross_ = within((fract(p.y / 1.8) - 0.5) * 1.8, 0.05, px.y), beam = max(within(abs(m) - 0.5 * bay, 0.17, px.x), 0.8 * cross_);
        float ribs = 0.88 + 0.12 * (1.0 - smoothstep(0.06, 0.25, px.y)) * cos(2.0 * PI * p.y / 0.25);
        vec2 off = p.xy - ROOF_LIGHT.xy;
        float open_ = within(off.x, ROOF_LIGHT.z, px.x) * within(off.y, ROOF_LIGHT.w, px.y), frame = within(off.x, ROOF_LIGHT.z + 0.10, px.x) * within(off.y, ROOF_LIGHT.w + 0.10, px.y);
        float lamp = within(m, 0.65, px.x) * within((fract(p.y / 3.6) - 0.5) * 3.6, 0.22, px.y) * step(abs(p.y), W - 1.0) * (floor(p.xy / vec2(bay, 3.6)) == floor(ROOF_LIGHT.xy / vec2(bay, 3.6)) ? 0.0 : 1.0);
        vec3 c = mix(mix(mix(vec3(0.62, 0.61, 0.59) * ribs, vec3(0.30, 0.31, 0.33), beam) * corner, vec3(0.75), frame * (1.0 - cross_)), vec3(70.0, 68.0, 64.5), lamp);
        open_ *= 1.0 - cross_;
        return vec4(mix(c, ROOF_RGB, open_), open_);
    }
    float u = end ? p.y : p.x, z = p.z, pu = end ? px.y : px.x, pz = px.z, seam = abs(fract(u / 1.2) - 0.5) * 1.2;
    float h = (z - 3.4) / 2.8, light = (0.70 + 0.30 * exp(-h * h)) * corner * (1.0 - 0.35 * exp(-z / 0.35)) * (1.0 - 0.25 * exp(-(H - z) / 0.7));
    float block = hash3(ivec3(floor(vec2(u / 0.40 + 0.5 * mod(floor(z / 0.20), 2.0), z / 0.20)), 5)).x;
    vec3 c = vec3(1.28, 1.24, 1.16) * (0.95 + 0.07 * mix(block, 0.5, smoothstep(0.1, 0.4, max(pu, 2.0 * pz))) + 0.06 * (fbm(vec2(u, z) * 0.6, 4) - 0.45));       // painted blocks
    c = mix(c, vec3(0.12, 0.22, 0.52), within(z - 2.75, 0.22, pz));
    c = mix(c, vec3(0.075, 0.15, 0.36) * (1.0 - 0.38 * within(seam - 0.6, 0.035, pu)) * (1.0 + 0.6 * within(z - 1.86, 0.04, pz)), within(z, 1.90, pz));             // pads
    if (side) {
        float m = (fract(u / bay) - 0.5) * bay, wide = bay - 1.6, post = within(abs(m) - 0.5 * bay, 0.21, pu);
        c = mix(c, vec3(1.36, 1.33, 1.26) * (0.80 + 0.20 * (1.0 - smoothstep(0.12, 0.21, abs(abs(m) - 0.5 * bay)))), post);
        float opening = within(m, 0.5 * wide, pu) * within(z - 5.9, 1.2, pz);
        vec2 bar = (abs(fract(vec2(m + 0.5 * wide, z - 4.7) / vec2(wide / 4.0, 1.2)) - 0.5) - 0.5) * vec2(wide / 4.0, 1.2);                                          // the window's frames
        c *= 1.0 - 0.25 * within(m, 0.5 * wide + 0.12, pu) * within(z - 5.9, 1.32, pz) * (1.0 - opening);
        vec3 sky = mix(mix(vec3(5.6, 6.2, 6.9), vec3(8.2, 8.7, 9.4), (z - 4.7) / 2.4), vec3(1.0, 1.15, 0.85) * (0.6 + 0.9 * fbm(vec2(u, z) * 5.0, 3)), 0.85 * smoothstep(0.36, 0.62, fbm(vec2(u, 1.5 * z) * 1.3 + 20.0 * step(0.0, p.y), 5) + 0.30 * (5.5 - z)));      // trees outside
        return vec4(mix(c * light, mix(sky, vec3(0.55), max(within(bar.x, 0.042, pu), within(bar.y, 0.042, pz))), opening), 0.0);
    }
    float door = within(u - 7.4, 0.95, pu) * within(z, 2.12, pz), leaf = abs(abs(u - 7.4) - 0.475);
    c = mix(c, vec3(0.20, 0.25, 0.24) * (1.0 - 0.6 * within(u - 7.4, 0.015, pu)), door);
    vec3 o = mix(c * light, vec3(2.4, 2.5, 2.3), door * within(leaf, 0.11, pu) * within(z - 1.55, 0.28, pz));
    return vec4(mix(o, vec3(0.35, 2.6, 0.9), within(u - 7.4, 0.26, pu) * within(z - 2.36, 0.09, pz)), 0.0);      // the way out
}
"""
STUDIO_FS = "#version 330\n#define FLOOR u_ground\nuniform vec3 u_ground;\n" + MATH_GLSL + HALL_GLSL + """
uniform vec2 u_size;
uniform vec3 u_dir[6], u_rgb[6];
uniform vec3 u_half[6];                      // half width, half height, edge softness
uniform int u_lamps;
uniform vec3 u_wall;
uniform vec4 u_hall;                         // a sports hall round the lamps instead of plain walls: half its length, half its width, its height, the eye's height [m]; 0: none
uniform float u_along;                       // azimuth of its length
out vec4 o;
void main() {
    vec3 d = uv_dir(gl_FragCoord.xy / u_size);
    vec3 L = mix(u_ground, u_wall * (0.55 + 0.45 * smoothstep(-0.1, 0.9, d.z)), smoothstep(-0.06, 0.06, d.z));
    float key = 0.0;
    if (u_hall.x > 0.0) {                    // the first lamp is its roof window
        vec4 sum = vec4(0.0);
        for (int i = 0; i < 4; ++i) {
            vec3 v = uv_dir((gl_FragCoord.xy + (vec2(i & 1, i >> 1) - 0.5) * 0.5) / u_size);
            sum += 0.25 * hall(vec3(0.0, 0.0, u_hall.w), vec3(cos(u_along) * v.x + sin(u_along) * v.y, cos(u_along) * v.y - sin(u_along) * v.x, v.z), u_hall.xyz, vec3(2.0 * PI / u_size.x, 0.0, 0.0));
        }
        L = sum.rgb;
        key = sum.a;
    }
    for (int i = u_hall.x > 0.0 ? 1 : 0; i < u_lamps; ++i) {
        vec3 f = u_dir[i], r = normalize(cross(f, abs(f.z) > 0.95 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0))), u = cross(r, f);
        float c = dot(d, f);
        if (c <= 0.05) continue;
        vec2 q = abs(vec2(dot(d, r), dot(d, u)) / c);
        vec2 e = 1.0 - smoothstep(u_half[i].xy - u_half[i].z, u_half[i].xy + u_half[i].z, q);
        float k = e.x * e.y * (0.75 + 0.25 * exp(-dot(q / u_half[i].xy, q / u_half[i].xy)));
        L += u_rgb[i] * k;
        key += i == 0 ? k : 0.0;
    }
    o = vec4(L, key);
}
"""

GLOSSY_FS = "#version 330\n" + MATH_GLSL + """
uniform sampler2D u_sky;
uniform vec2 u_tile;                         // size of this level's tile
uniform float u_y0, u_alpha, u_lods;
out vec4 o;
void main() {
    vec2 uv = vec2(gl_FragCoord.x, gl_FragCoord.y - u_y0) / u_tile;
    vec3 n = uv_dir(uv), up = abs(n.z) < 0.99 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0), t = normalize(cross(up, n)), b = cross(n, t), sum = vec3(0.0);
    float w = 0.0;
    vec2 size = vec2(textureSize(u_sky, 0));
    float texel = 4.0 * PI / (size.x * size.y);
    const int N = 256;
    for (int i = 0; i < N; ++i) {            // GGX half vectors around n (view = normal), each sample read from the mip level its density asks for
        float x = (float(i) + 0.5) / float(N), a = 2.0 * PI * fract(float(i) * 0.61803398875);
        float a2 = u_alpha * u_alpha, s2 = a2 * x / (1.0 - x + a2 * x), c = sqrt(1.0 - s2), s = sqrt(s2);          // from the sine: 1 - cosine^2 loses its digits near 0
        vec3 h = t * (s * cos(a)) + b * (s * sin(a)) + n * c, l = 2.0 * c * h - n;
        float nl = dot(n, l);
        if (nl <= 0.0) continue;
        float k = a2 + s2 * (1.0 - a2), pdf = a2 / (PI * k * k) * 0.25;
        float lod = clamp(0.5 * log2(1.0 / (float(N) * pdf * texel)) + 1.0, 0.0, u_lods);
        sum += textureLod(u_sky, dir_uv(l), lod).rgb * nl;
        w += nl;
    }
    o = vec4(sum / w, 1.0);
}
"""


LUMA = np.array([0.2126, 0.7152, 0.0722], "f4")
PHOTO_SUN = 115.0                                                      # the azimuth a photo's sun is turned to: over the camera's left shoulder at the first view


class UnreadablePhoto(ValueError):
    """The file given as a place is not a whole 360-degree photo."""


def read_photo(path) -> np.ndarray:
    """(h, 2 h, 3) float32, h at least 64: the linear radiance in a 360-degree photo (.hdr or .exr, equirectangular), first row straight up."""
    import imageio_ffmpeg
    if not Path(path).is_file():
        raise UnreadablePhoto(f"no such photo: {path}")
    frames = imageio_ffmpeg.read_frames(str(path), pix_fmt="gbrpf32le", bits_per_pixel=96)
    try:
        w, h = next(frames)["size"]
    except OSError as e:
        raise UnreadablePhoto(f"{path}: not a picture that ffmpeg can read") from e
    data = next(frames, None)
    frames.close()
    if data is None:
        raise UnreadablePhoto(f"{path}: the picture is damaged or cut off")
    if w != 2 * h:
        raise UnreadablePhoto(f"{path}: a 360-degree photo is twice as wide as high, this one is {w} x {h}")
    L = np.stack(list(np.frombuffer(data, "<f4").reshape(3, h, w)[[2, 0, 1]]), axis=-1)
    if not np.isfinite(L).all():
        raise UnreadablePhoto(f"{path}: some of its pixels are no numbers")
    if not (L[:(h + 1) // 2] > 0.0).any():
        raise UnreadablePhoto(f"{path}: no light comes from its upper half")
    n = -(-128 // w)                                                      # a tiny one in larger pixels: the maps made from it have 128 columns or more
    return L.repeat(n, axis=0).repeat(n, axis=1) if n > 1 else L


def split_key(L: np.ndarray) -> tuple:
    """Take the sun (or the brightest lamp) out of a photo: the picture without it, the direction toward it, its irradiance on a surface that
    faces it, and its angular radius. What outshines the surroundings of the brightest spot four times, within 4 degrees, is the lamp."""
    h, w = L.shape[:2]
    n, lum = max(w // 512, 1), L @ LUMA
    a, b = ((np.arange(w) + 0.5) / w - 0.5) * 2 * np.pi, (np.arange(h) + 0.5) / h * np.pi
    solid = np.sin(b) * (2 * np.pi / w) * (np.pi / h)
    rows, cols = int(0.53 * h) // n, w // n
    blocks = (lum[:rows * n, :cols * n] * solid[:rows * n, None]).reshape(rows, n, cols, n).sum(axis=(1, 3))
    i, j = np.unravel_index(int(blocks.argmax()), blocks.shape)
    at = lambda a, b: np.stack(np.broadcast_arrays(np.cos(a) * np.sin(b), np.sin(a) * np.sin(b), np.cos(b)), axis=-1)
    toward = at(a[j * n + n // 2], b[i * n + n // 2])
    for _ in range(4):                                                    # the brightest spot may lie at the lamp's edge: go on to its middle
        center, polar = toward, np.arccos(toward[2]) / np.pi
        y0, y1 = max(int((polar - 7 / 180) * h), 0), min(int((polar + 7 / 180) * h) + 1, h)
        d = at(a[None], b[y0:y1, None])
        c, part = d @ center, lum[y0:y1]
        cap = 4.0 * float(np.median(part[(c <= np.cos(np.radians(4))) & (c > np.cos(np.radians(6)))]))
        keep = np.where(c > np.cos(np.radians(4)), np.minimum(cap / np.maximum(part, 1e-9), 1.0), 1.0)
        taken = L[y0:y1] * ((1.0 - keep) * solid[y0:y1, None])[..., None]
        weight = taken @ LUMA
        if weight.sum() <= 0.0:
            return L.copy(), center, np.zeros(3), 0.005
        toward = np.einsum("hw,hwk->k", weight, d)
        toward /= np.linalg.norm(toward)
    rest = L.copy()
    rest[y0:y1] *= keep[..., None]
    radius = np.sqrt(2.0 * float((weight * 2.0 * (1.0 - d @ toward)).sum() / weight.sum()))         # of the even disc with this mean square angle
    return rest, toward, taken.sum(axis=(0, 1)).astype(float), float(np.clip(radius, 0.0047, 0.3))


def sh_basis(d: np.ndarray) -> np.ndarray:
    """(..., 3) unit directions -> (..., 9) real spherical harmonics up to degree 2."""
    x, y, z = np.moveaxis(d, -1, 0)
    return np.stack([0.282095 * np.ones_like(x), 0.488603 * y, 0.488603 * z, 0.488603 * x, 1.092548 * x * y, 1.092548 * y * z,
                     0.315392 * (3 * z * z - 1), 1.092548 * x * z, 0.546274 * (x * x - y * y)], axis=-1)


class Dome:
    """The baked surroundings: `sky` (equirectangular radiance), `glossy` (LEVELS blurred copies stacked in one texture), `sh` (9, 3), the
    coefficients that give irradiance / pi in a direction by a dot product with `sh_basis`). The key light (the sun, or the first lamp) is kept
    apart: `sun_rgb`, its irradiance, and `sun_tan`, the tangent of its angular radius; `sh` leaves it out, a lamp's image stays in `glossy`."""
    LEVELS = 6                                                        # perceptual roughness 0, 0.2, ... 1
    TILE = (256, 128)

    def __init__(self, ctx, sun_dir, air: dict | None = None, studio: dict | None = None, photo=None, width: int = 4096, passes: int = 4):
        self.ctx = ctx
        self.sun_dir = np.asarray(sun_dir, np.float64) / np.linalg.norm(sun_dir)
        self.sun_rgb, self.sun_tan, self.lamp_rgb = np.zeros(3), 0.00465, np.zeros(3)
        if photo is not None:
            self._load_photo(photo)
            return
        size = (width, width // 2)
        self.sky = self._sky_texture(size)
        if studio is None:
            self._bake_air(size, passes, **air)
        else:
            self._bake_studio(size, **studio)
        self.sky.build_mipmaps()
        self._irradiance()
        self._blur(self.sky)

    def _sky_texture(self, size, data=None):
        t = self.ctx.texture(size, 4, data, dtype="f2")
        t.repeat_x, t.repeat_y = True, False
        return t

    def _load_photo(self, path) -> None:
        """The photo is what is seen; the light comes from it with its sun taken out, which then shines as the key light and casts the shadows."""
        L, most = read_photo(path)[:, ::-1], self.ctx.info["GL_MAX_TEXTURE_SIZE"]          # seen from inside, a photo's columns run clockwise
        if L.shape[1] > most:
            raise UnreadablePhoto(f"{path}: {L.shape[1]} pixels wide, this graphics card takes {most}")
        rest, sun, self.sun_rgb, radius = split_key(L)
        h, w = L.shape[:2]
        turn = int(round((np.radians(PHOTO_SUN) - np.arctan2(sun[1], sun[0])) / (2 * np.pi) * w))
        a = 2 * np.pi * turn / w
        self.sun_dir = np.array([np.cos(a) * sun[0] - np.sin(a) * sun[1], np.sin(a) * sun[0] + np.cos(a) * sun[1], sun[2]])
        self.sun_tan = float(np.tan(radius))
        turned = lambda x: np.ascontiguousarray(np.minimum(np.roll(x, turn, axis=1), 6e4))
        self.sky = self.ctx.texture((w, h), 3, turned(rest), dtype="f4", internal_format=0x881B)        # GL_RGB16F
        self.sky.repeat_x, self.sky.repeat_y = True, False
        self.sky.build_mipmaps()
        self._irradiance()
        self._blur(self.sky)
        self.sky.write(turned(L))
        self.sky.build_mipmaps()
        self.sky.anisotropy = 16.0

    def _pass(self, fs: str, target, strips: int = 1, tex: dict | None = None, passes: int = 1, **uniforms) -> None:
        """A fullscreen pass, or the mean of `passes` with shifted samples, cut into strips so that no single draw keeps a slow GPU busy for long."""
        ctx = self.ctx
        prog = ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=fs)
        vao = ctx.vertex_array(prog, [])
        for key, v in uniforms.items():
            if key in prog:
                prog[key].value = v
        for unit, (key, t) in enumerate((tex or {}).items()):
            t.use(unit)
            prog[key].value = unit
        fbo = ctx.framebuffer(color_attachments=[target])
        w, h = target.size
        with ctx.scope(fbo, ctx.NOTHING):
            if passes > 1:
                ctx.clear(0.0, 0.0, 0.0, 0.0)
                ctx.enable(ctx.BLEND)
                ctx.blend_func = ctx.ONE, ctx.ONE
            for k in range(passes):
                if "u_sub" in prog:
                    prog["u_sub"].value = ((k + 0.5) / passes - 0.5, (0.754877 * (k + 0.5)) % 1.0 - 0.5, float(k), 1.0 / passes)
                for i in range(strips):
                    y0, y1 = h * i // strips, h * (i + 1) // strips
                    fbo.scissor = (0, y0, w, y1 - y0)
                    vao.render(ctx.TRIANGLES, vertices=3)
                    if strips > 1:
                        ctx.finish()
        for x in (fbo, vao, prog):
            x.release()

    def _bake_air(self, size, passes, haze=1.0, clouds=(0.0, 1.2, 2.2, 20.0), hills=(0.0, 3.0, 4.0, 9.0), green=(0.07, 0.10, 0.04),
                  ground=(0.25, 0.24, 0.2), woods=(0.0, 0.0, 0.0), ice=(0.0, 0.0), overcast=False, seed=0.0) -> None:
        multi = self.ctx.texture((32, 32), 4, dtype="f4")
        multi.repeat_x = multi.repeat_y = False
        self._pass(MULTI_FS, multi, u_haze=float(haze))
        trans = self.ctx.texture((256, 64), 4, dtype="f4")
        trans.repeat_x = trans.repeat_y = False
        self._pass(TRANS_FS, trans, u_haze=float(haze))
        noise = self.ctx.texture3d((64, 64, 64), 1, np.random.default_rng(0).random((64, 64, 64), "f4").tobytes(), dtype="f4")
        self._pass(DOME_FS, self.sky, strips=16, passes=passes, tex=dict(u_multi=multi, u_trans=trans, u_noise=noise), u_size=size, u_tree=tuple(woods), u_ice=tuple(ice), u_haze=float(haze), u_sun=tuple(self.sun_dir), u_ground=tuple(ground),
                   u_cloud=tuple(clouds), u_hill=tuple(hills), u_green=tuple(green), u_overcast=float(overcast), u_seed=float(seed))
        for t in (multi, trans, noise):
            t.release()
        if not overcast:
            self.sun_rgb = _sun_through(self.sun_dir[2], haze)

    def _bake_studio(self, size, lamps, wall=(0.05, 0.05, 0.055), ground=(0.05, 0.05, 0.05), hall=(0.0, 0.0, 0.0, 0.0), along=0.0) -> None:
        pad = lambda rows, n=6: [tuple(float(x) for x in r) for r in rows] + [(0.0, 0.0, 0.0)] * (n - len(rows))
        unit = [np.asarray(l["dir"], float) / np.linalg.norm(l["dir"]) for l in lamps]
        self._pass(STUDIO_FS, self.sky, u_size=size, u_dir=pad(unit), u_rgb=pad([l["rgb"] for l in lamps]), u_half=pad([l["half"] for l in lamps]),
                   u_lamps=len(lamps), u_wall=tuple(wall), u_ground=tuple(ground), u_hall=tuple(hall), u_along=float(along))
        self.lamp_rgb, self.sun_tan = np.asarray(lamps[0]["rgb"], float), float(np.sqrt(4 / np.pi * lamps[0]["half"][0] * lamps[0]["half"][1]))

    def read(self, level: int) -> np.ndarray:
        w, h, t = max(1, self.sky.width >> level), max(1, self.sky.height >> level), self.sky
        return np.frombuffer(t.read(level=level), t.dtype).reshape(h, w, t.components).astype(np.float64)

    def _irradiance(self) -> None:
        level = int(np.log2(self.sky.width // 128))
        low = self.read(level)
        self.low = low[:, :, :3] - (low[:, :, 3:] * self.lamp_rgb if self.lamp_rgb.any() else 0.0)       # (64, 128, 3), also what the ambient shadow directions are drawn from
        h, w = self.low.shape[:2]
        a, b = ((np.arange(w) + 0.5) / w - 0.5) * 2 * np.pi, (np.arange(h) + 0.5) / h * np.pi
        self.low_dir = np.stack([np.cos(a)[None] * np.sin(b)[:, None], np.sin(a)[None] * np.sin(b)[:, None], np.broadcast_to(np.cos(b)[:, None], (h, w))], axis=-1)
        self.low_solid = np.broadcast_to((np.sin(b) * (2 * np.pi / w) * (np.pi / h))[:, None], (h, w))
        if self.lamp_rgb.any():
            self.sun_rgb = self.lamp_rgb * float((low[:, :, 3] * np.maximum(self.low_dir @ self.sun_dir, 0.0) * self.low_solid).sum())
        c = np.einsum("hwc,hwk,hw->kc", self.low, sh_basis(self.low_dir), self.low_solid)
        self.sh = c * np.array([1.0] + [2.0 / 3.0] * 3 + [0.25] * 5)[:, None]           # the clamped cosine's factors over pi (Ramamoorthi and Hanrahan 2001)

    def _blur(self, sky) -> None:
        w, h = self.TILE
        self.glossy = self.ctx.texture((w, h * self.LEVELS), 4, dtype="f2")
        self.glossy.repeat_x, self.glossy.repeat_y = True, False
        ctx, prog = self.ctx, self.ctx.program(vertex_shader=FULLSCREEN_VS, fragment_shader=GLOSSY_FS)
        vao, fbo = ctx.vertex_array(prog, []), ctx.framebuffer(color_attachments=[self.glossy])
        sky.filter = (ctx.LINEAR_MIPMAP_LINEAR, ctx.LINEAR)
        sky.use(0)
        prog["u_sky"].value, prog["u_tile"].value, prog["u_lods"].value = 0, (float(w), float(h)), float(np.log2(sky.width) - 4)
        with ctx.scope(fbo, ctx.NOTHING):
            for k in range(self.LEVELS):
                fbo.scissor = (0, k * h, w, h)
                prog["u_y0"].value, prog["u_alpha"].value = float(k * h), max((k / (self.LEVELS - 1)) ** 2, 0.002)
                vao.render(ctx.TRIANGLES, vertices=3)
        for x in (fbo, vao, prog):
            x.release()

    def irradiance(self, n) -> np.ndarray:
        """The sky's irradiance (without the sun) on a surface facing n."""
        return np.pi * np.maximum(sh_basis(np.asarray(n, float)) @ self.sh, 0.0)


def _sun_through(mu: float, haze: float) -> np.ndarray:
    """The atmosphere's transmittance from the ground toward the sun (sun_through in AIR_GLSL)."""
    r = 6360.05
    t = -r * mu + np.sqrt(r * r * (mu * mu - 1.0) + 6460.0 ** 2)
    s = (np.arange(200) + 0.5) / 200 * t
    h = np.sqrt(r * r + s * s + 2 * r * s * mu) - 6360.0
    rho = np.stack([np.exp(-h / 8.0), np.exp(-h / 1.2) * haze, np.clip(np.where(h < 25, h / 15 - 2 / 3, -h / 15 + 8 / 3), 0, 1)])
    ext = np.array([0.005802, 0.013558, 0.033100])[:, None] * rho[0] + 0.004440 * rho[1] + np.array([0.000650, 0.001881, 0.000085])[:, None] * rho[2]
    return np.exp(-ext.sum(axis=1) * t / 200)
