#pragma once
// The lane-per-world muscle stage: k_mus.cuh's substep and its VJP with the roles of warp and lane exchanged.
//
// k_mus.cuh runs one world per warp and gives each lane its own muscle, so a round of 32 muscles costs its longest path, every table
// read is 32 addresses, and the row of moment arms is summed entry by entry. Here a warp is 32 worlds (a chunk) and its 32 lanes run
// the same muscle: the control flow and the table reads are uniform, and what a warp does is a list written down when the model is
// loaded (engine/lane_world.py, which explains the lists). Per substep and chunk, three kernels:
//
//   lw_fk    the slots' poses (k_mus.cuh's slot table: body poses relative to a muscle's common ancestor), one warp per list of trees,
//            depth first, into pose [chunk][slot][7][lane].
//   lw_mus   the muscles, one warp per list: the activation step, the path length (a constant plus the segments that cross a joint),
//            the fibre, and the tendon force as a wrench F (p x u, u) about the common ancestor's origin, summed per slot pair in
//            registers and written as entries, part [chunk][entry][6][lane].
//   lw_tau   the generalized force: the entries' wrenches go up each tree and every joint takes its axis' share (tau = -F dl/dq), one
//            warp per list of trees, one block per chunk. The few slots with many entries have them summed first, by all its warps.
//
// Layouts: q and tau are world-major as in the rest of the step. lce, the activations and the excitations are chunk-major,
// [chunk][muscle][lane], the layout a warp reads and writes as one 128-byte line. Every sum has a fixed order (no atomics).
//
// The fibre is muscle.h's section 4m solve (backward Euler in l_ce, Newton from the previous l_ce projected onto [lce_min, inf)) with
// the same root, written for few instructions:
//   - the residual is divided by cos(phi), R / cos = sec f_T - (A f_L f_V + f_PE + beta v0), whose pennation needs one reciprocal
//     square root: with h the fibre's width, w = sqrt(l_ce^2 - h^2) = l_ce cos(phi) and sec = l_ce / w;
//   - a curve is one polynomial per cell (lane_world.py curve_cells) in cell units, value and slope together, and a lane keeps its four
//     cells between iterations and loads one again only when an iterate leaves it (after the second iteration, rarely);
//   - a lane stops when its step is under kLwStep l_opt: Newton's error after such a step is below the type's resolution.
#include <type_traits>

#include "diffneusim/macros.h"
#include "../../math/so3.h"
#include "../muscle.h"

namespace js::soft::gpu {

// the program (engine/lane_world.py build), shared by every world
template <class T> struct LwProg {
  int nq, nv, nm, ns, nlist, nwalk, nent, nx, npart, ncell, nshare, nxg;
  const int* lists;    // [nlist + 1] the muscles (in the program's order) of each warp of lw_mus
  const int4* mi;      // [nm][2] {muscle, first crossing, crossings, 1 rigid tendon | 2 pennate | 4 a moving site}, {the cells of T, L, P, V}
  const T* mf;         // [nm][28] LwFib's values, then zeros
  const int4* ci;      // [ncross] {slot a, slot b, entry, (moving site of a) + 1 | (moving site of b) + 1 << 16}
  const T* cf;         // [ncross][8] the two ends' offsets
  const int4* msi;     // [nmsite] {coordinate, scalar partial, the coordinate's dof, 0}
  const T* msf;        // [nmsite][16] the offset's quartic, 3 values per power, and 0
  const int* wo;       // [nwalk + 1] the slot walks
  const int4* si;      // [ns - 1][2] {slot, parent, 2 parent is the ancestor | 1 parent just computed | 0 read it, joint}, {q, coupled, dof, 0}
  const T* sf;         // [ns - 1][16] rest quaternion, rest position, axis, coupling polynomial
  const int* go;       // [ns] the groups of each step of the way up
  const int4* gs;      // a group: four entries + 1 each, negative: subtracted, 0: none
  const int4* up;      // [ns - 1] {the child's wrench is in registers, parked wrench to add, where to park (+ 256: add), 0}
  const int2* ti;      // [ns - 1] {its first partial, 1 for a ball (three partials)}
  const int* dof_off;  // [nv + 1]
  const int* dof_src;  // the partials of a dof
  const T* cell;       // [cells][kLwCell] the forward's cells
  const T* cell6;      // [cells][8] the baked quintic's (float64: cell)
  const int* ho;       // [nwalk + 1] the shares each warp sums before the way up
  const int4* hs;      // [nshare] {its first group, one past its last, the entry its sum becomes, 0}
  const int* xo;       // [nwalk + 1] the groups of the moving sites' scalars each warp sums
  const int4* xg;      // [nxg] four scalars + 1 each, 0: none; group g's sum is partial npart + g
};

template <class T> struct LwV4 { T x, y, z, w; };
__device__ __forceinline__ LwV4<float> lw_ld4(const float* p) {
  const float4 v = __ldg(reinterpret_cast<const float4*>(p));
  return {v.x, v.y, v.z, v.w};
}
__device__ __forceinline__ LwV4<double> lw_ld4(const double* p) {
  const double2 a = __ldg(reinterpret_cast<const double2*>(p)), b = __ldg(reinterpret_cast<const double2*>(p) + 1);
  return {a.x, a.y, b.x, b.y};
}
// 1 / sqrt(x) and a / b to a couple of units in the last place (a Newton step's factors; normal numbers only)
__device__ __forceinline__ float lw_rsqrt(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ double lw_rsqrt(double x) { return 1.0 / sqrt(x); }
__device__ __forceinline__ float lw_div(float a, float b) { return __fdividef(a, b); }
__device__ __forceinline__ double lw_div(double a, double b) { return a / b; }
// sqrt(x) with its approximate reciprocal: one correction step, so the root is good to the last place
template <class T> __device__ __forceinline__ T lw_sqrt(T x, T& inv) {
  inv = lw_rsqrt(x);
  const T s = x * inv;
  return s + T(0.5) * inv * (x - s * s);
}

// ---- arrays by chunks ---------------------------------------------------------------------------------------------------------------
// an [n][NM] array held as [chunk][muscle][lane]: a buffer of its own (rs = 0), or in place in the muscle blocks of a substep's records,
// which lie rs words apart: a full chunk keeps muscle m's 32 lanes together in the block of its world m / L (L = NM / 32 lines a block),
// and the last NM % 32 muscles, and every muscle of a chunk with fewer than 32 worlds, stay where the world-major block has them.
template <class T, int NM> struct LwArr {
  T* p;
  long long rs;
  int n;
  __device__ __forceinline__ T* at(int c, int m, int lane) const {
    if (rs == 0) return p + (static_cast<long long>(c) * NM + m) * 32 + lane;
    constexpr int L = NM / 32, D = L > 0 ? L : 1;   // (D: with under 32 muscles the first test is false)
    const long long w0 = static_cast<long long>(c) * 32;
    if (m < 32 * L && w0 + 32 <= n) return p + (w0 + m / D) * rs + (m % D) * 32 + lane;
    return p + (w0 + lane) * rs + m;
  }
};
// world-major x [n][NM] into chunks and back: a warp per 32 muscles of a chunk, turned in shared memory, so that a global access is 32
// words in a row on either side (s: 33 words a row, so that a column's 32 words lie in 32 banks)
template <class T, int NM> __global__ void lw_in(int n, const T* __restrict__ x, LwArr<T, NM> o) {
  constexpr int G = (NM + 31) / 32;
  __shared__ T s[32][33];
  const int c = blockIdx.x / G, m0 = 32 * (blockIdx.x % G), lane = threadIdx.x;
  const long w0 = static_cast<long>(c) * 32;
  const int nw = n - w0 < 32 ? static_cast<int>(n - w0) : 32, nm = NM - m0 < 32 ? NM - m0 : 32;
  if (lane < nm)
    for (int i = 0; i < nw; ++i) s[i][lane] = x[(w0 + i) * NM + m0 + lane];
  __syncthreads();
  if (lane < nw)
    for (int m = 0; m < nm; ++m) *o.at(c, m0 + m, lane) = s[lane][m];
}
template <class T, int NM> __global__ void lw_out(int n, LwArr<T, NM> x, T* __restrict__ o) {
  constexpr int G = (NM + 31) / 32;
  __shared__ T s[32][33];
  const int c = blockIdx.x / G, m0 = 32 * (blockIdx.x % G), lane = threadIdx.x;
  const long w0 = static_cast<long>(c) * 32;
  const int nw = n - w0 < 32 ? static_cast<int>(n - w0) : 32, nm = NM - m0 < 32 ? NM - m0 : 32;
  if (lane < nw)
    for (int m = 0; m < nm; ++m) s[m][lane] = *x.at(c, m0 + m, lane);
  __syncthreads();
  if (lane < nm)
    for (int i = 0; i < nw; ++i) o[(w0 + i) * NM + m0 + lane] = s[lane][i];
}

// ---- the poses --------------------------------------------------------------------------------------------------------------------
template <class T> struct LwPose { T w, x, y, z, px, py, pz; };
constexpr int kLwPose = 7;
template <class T> __device__ __forceinline__ LwPose<T> lw_pose(const T* p) {   // p: the slot's block at this lane
  return {p[0], p[32], p[64], p[96], p[128], p[160], p[192]};
}
// slot 0, the common ancestor itself: the identity, at rest. No walk holds it; a crossing between two of its own sites reads it (one of
// them a moving site: the others are constants).
template <int M, class T> __device__ __forceinline__ void lw_root(T* o) {
  o[0] = T(1);
  for (int i = 1; i < M; ++i) o[32 * i] = T(0);
}
template <class T> __device__ __forceinline__ so3::Vec3<T> lw_rot(const LwPose<T>& b, T x, T y, T z) {
  const T tx = T(2) * (b.y * z - b.z * y), ty = T(2) * (b.z * x - b.x * z), tz = T(2) * (b.x * y - b.y * x);
  return {x + b.w * tx + (b.y * tz - b.z * ty), y + b.w * ty + (b.z * tx - b.x * tz), z + b.w * tz + (b.x * ty - b.y * tx)};
}
__device__ __forceinline__ void lw_sincos(float x, float& s, float& c) { sincosf(x, &s, &c); }
__device__ __forceinline__ void lw_sincos(double x, double& s, double& c) { sincos(x, &s, &c); }

// one slot's pose from its parent's (mus_slot_pose's composition: parent o rest o joint); th: a hinge's angle
// a joint's kind is si's a.w: 1 a hinge, 2 a slide (a body without one has no branch for it), 3 a ball
template <class T>
__device__ __forceinline__ LwPose<T> lw_slot(const LwProg<T>& P, int k, const int4 a, const int4 b, const T* q, const LwPose<T>& pp) {
  const LwV4<T> qt = lw_ld4(P.sf + 16 * k), e = lw_ld4(P.sf + 16 * k + 4), g = lw_ld4(P.sf + 16 * k + 8);   // quat | pos, ax | ay, az, c0, c1
  so3::Quat<T> Rj;
  so3::Vec3<T> pt{e.x, e.y, e.z};
  if (a.w == 1) {
    T th = q[b.x];
    if (b.y) {
      const LwV4<T> h = lw_ld4(P.sf + 16 * k + 12);   // c2, c3, c4, 0
      th = g.z + th * (g.w + th * (h.x + th * (h.y + th * h.z)));
    }
    T s, c;
    lw_sincos(T(0.5) * th, s, c);
    Rj = {c, s * e.w, s * g.x, s * g.y};
#if defined(D16_BODY_SLIDE)
  } else if (a.w == 2) {   // no rotation, a displacement along the axis
    const T x = q[b.x];
    const so3::Vec3<T> d = lw_rot(LwPose<T>{qt.x, qt.y, qt.z, qt.w, T(0), T(0), T(0)}, e.w * x, g.x * x, g.y * x);
    pt = {pt.x + d.x, pt.y + d.y, pt.z + d.z};
    Rj = {T(1), T(0), T(0), T(0)};
#endif
  } else {
    Rj = so3::quat_normalize(so3::Quat<T>{q[b.x], q[b.x + 1], q[b.x + 2], q[b.x + 3]});
  }
  so3::Quat<T> R = so3::quat_mul(so3::Quat<T>{qt.x, qt.y, qt.z, qt.w}, Rj);
  LwPose<T> o;
  if (a.z == 2) {
    o.px = pt.x; o.py = pt.y; o.pz = pt.z;
  } else {
    R = so3::quat_mul(so3::Quat<T>{pp.w, pp.x, pp.y, pp.z}, R);
    const so3::Vec3<T> p = lw_rot(pp, pt.x, pt.y, pt.z);
    o.px = p.x + pp.px; o.py = p.y + pp.py; o.pz = p.z + pp.pz;
  }
  // unit to rounding already (a product of unit quaternions): one step of the normalization is exact here
  const T s = T(1.5) - T(0.5) * (R.w * R.w + R.x * R.x + R.y * R.y + R.z * R.z);
  o.w = R.w * s; o.x = R.x * s; o.y = R.y * s; o.z = R.z * s;
  return o;
}

template <class T>
__global__ void lw_fk(LwProg<T> P, int n, const T* __restrict__ q_g, long long qs, T* __restrict__ pose_g) {
  const int c = blockIdx.x / P.nwalk, wk = blockIdx.x % P.nwalk, lane = threadIdx.x;
  const long w = static_cast<long>(c) * 32 + lane;
  if (w >= n) return;
  const T* q = q_g + w * qs;
  T* pose = pose_g + static_cast<long>(c) * P.ns * (kLwPose * 32) + lane;
  LwPose<T> cur{T(1), T(0), T(0), T(0), T(0), T(0), T(0)};
  if (wk == 0) lw_root<kLwPose>(pose);
  for (int k = P.wo[wk]; k < P.wo[wk + 1]; ++k) {
    const int4 a = __ldg(P.si + 2 * k), b = __ldg(P.si + 2 * k + 1);
    if (a.z == 0) cur = lw_pose(pose + a.y * (kLwPose * 32));
    cur = lw_slot(P, k, a, b, q, cur);
    T* o = pose + a.x * (kLwPose * 32);
    o[0] = cur.w; o[32] = cur.x; o[64] = cur.y; o[96] = cur.z; o[128] = cur.px; o[160] = cur.py; o[192] = cur.pz;
  }
}

// ---- the curves -------------------------------------------------------------------------------------------------------------------
// a cell's polynomial in u in [-1/2, 1/2]: the cubic in float32 (one 16-byte load), the baked quintic in float64
template <class T> struct LwCell;
template <> struct LwCell<float> {
  static constexpr int N = 4;
  float4 c;
  __device__ __forceinline__ void load(const float* p) { c = __ldg(reinterpret_cast<const float4*>(p)); }
  __device__ __forceinline__ void eval(float u, float& y, float& d) const {
    const float a = c.w * u + c.z, b = a * u + c.y;
    d = (c.w * u + a) * u + b;
    y = b * u + c.x;
  }
  __device__ __forceinline__ float value(float u) const { return ((c.w * u + c.z) * u + c.y) * u + c.x; }
};
template <> struct LwCell<double> {
  static constexpr int N = 8;
  double c[6];
  __device__ __forceinline__ void load(const double* p) {
    for (int k = 0; k < 3; ++k) { const double2 v = __ldg(reinterpret_cast<const double2*>(p) + k); c[2 * k] = v.x; c[2 * k + 1] = v.y; }
  }
  __device__ __forceinline__ void eval(double u, double& y, double& d) const {
    y = c[5]; d = 0.0;
    for (int k = 4; k >= 0; --k) { d = d * u + y; y = y * u + c[k]; }
  }
  __device__ __forceinline__ double value(double u) const { double y, d; eval(u, y, d); return y; }
};
template <class T> constexpr int kLwCell = LwCell<T>::N;

// the nearest cell r of the coordinate s, in [-1, n], and its index
__device__ __forceinline__ float lw_near(float s, float n, int& i) {
  const float t = fminf(fmaxf(s, -1.0f), n) + 12582912.0f;   // 1.5 2^23: the sum's last bit is one cell
  i = __float_as_int(t) - 0x4b400000;
  return t - 12582912.0f;
}
__device__ __forceinline__ double lw_near(double s, double n, int& i) {
  const double t = fmin(fmax(s, -1.0), n) + 6755399441055744.0;
  i = __double2loint(t);
  return t - 6755399441055744.0;
}
// a lane's view of one curve: the cell it holds
template <class T> struct LwCurve {
  LwCell<T> cell;
  int held;
  __device__ __forceinline__ T at(const T* cells, T s, T n) {   // u, with the cell of s held
    int i;
    const T r = lw_near(s, n, i);
    if (i != held) { cell.load(cells + i * kLwCell<T>); held = i; }
    return s - r;
  }
};

// ---- the fibre --------------------------------------------------------------------------------------------------------------------
template <class T> struct LwFib {
  T l0, fmax, h2, lmin;      // (the path's constant part) - l_slack, F_max, h^2, lce_min
  T kT, sT, kL, sL;          // cell coordinates: tendon kT (l_T - l_slack) + sT, active kL l_ce + sL,
  T kP, sP, kV, sV;          // passive kP l_ce + sP, velocity kV (l_ce - l_prev) + sV
  T bv, lopt, ta, td;        // beta / (dt v_max l_opt), l_opt, tau_act, tau_deact
  T ts;                      // tausmooth
};
template <class T> __device__ __forceinline__ LwFib<T> lw_fib(const T* p) {
  const LwV4<T> a = lw_ld4(p), b = lw_ld4(p + 4), c = lw_ld4(p + 8), d = lw_ld4(p + 12), e = lw_ld4(p + 16);
  return {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w, e.x};
}
template <class T> constexpr T kLwStep = sizeof(T) == 4 ? T(2e-5) : T(1e-9);   // of l_opt: the next error is about 55 steps^2

// l_ce and the tendon force from l (the path length less l_slack), the previous l_ce and the activation
template <class T>
__device__ __forceinline__ T lw_fibre(const LwFib<T>& f, const T* cells, const int4 at, T n, T l, T lp, T A, int niter, T& F) {
  LwCurve<T> tn, al, pl, fv;
  tn.held = al.held = pl.held = fv.held = -2;
  T x = lp > f.lmin ? lp : f.lmin;
  const T tol = kLwStep<T> * f.lopt;
  bool last = false;
  for (int it = 0;; ++it) {
    const T d2 = x * x - f.h2;
    T iw;
    const T w = lw_sqrt(d2, iw);
    const T uT = tn.at(cells + at.x * kLwCell<T>, f.kT * (l - w) + f.sT, n);
    if (last || it == niter) { F = f.fmax * tn.cell.value(uT); return x; }
    T t, dt, L, dL, Pv, dP, V, dV;
    tn.cell.eval(uT, t, dt);
    const T dx = x - lp;
    const T uL = al.at(cells + at.y * kLwCell<T>, f.kL * x + f.sL, n);
    const T uP = pl.at(cells + at.z * kLwCell<T>, f.kP * x + f.sP, n);
    const T uV = fv.at(cells + at.w * kLwCell<T>, f.kV * dx + f.sV, n);
    al.cell.eval(uL, L, dL);
    pl.cell.eval(uP, Pv, dP);
    fv.cell.eval(uV, V, dV);
    const T c = x * iw, cc = c * c, AV = A * V;
    const T R = c * t - (AV * L + Pv + f.bv * dx);
    const T dR = iw * (T(1) - cc) * t - cc * f.kT * dt - (AV * (f.kL * dL) + A * L * (f.kV * dV) + f.kP * dP + f.bv);
    T y = x - lw_div(R, dR);
    y = y > f.lmin ? y : f.lmin;
    const T s = y - x;
    last = s <= tol && s >= -tol;
    x = y;
  }
}
// the rigid tendon (millard_rigid_c): the fibre follows the path
template <class T>
__device__ __forceinline__ T lw_rigid(const LwFib<T>& f, const T* cells, const int4 at, T n, T l, T lp, T A, T& F) {
  T iw;
  T x = f.h2 > T(0) ? lw_sqrt(l * l + f.h2, iw) : l;
  const bool clamped = !(x > f.lmin);
  if (clamped) x = f.lmin;
  LwCurve<T> al, pl, fv;
  al.held = pl.held = fv.held = -2;
  const T dx = x - lp;
  const T uL = al.at(cells + at.y * kLwCell<T>, f.kL * x + f.sL, n), uP = pl.at(cells + at.z * kLwCell<T>, f.kP * x + f.sP, n);
  const T uV = fv.at(cells + at.w * kLwCell<T>, f.kV * dx + f.sV, n);
  const T w = lw_sqrt(x * x - f.h2, iw);
  const T fr = f.fmax * (A * al.cell.value(uL) * fv.cell.value(uV) + pl.cell.value(uP) + f.bv * dx) * lw_div(w, x);
  F = clamped || !(fr > T(0)) ? T(0) : fr;
  return x;
}

// ---- the path ---------------------------------------------------------------------------------------------------------------------
// one crossing: its length, its unit vector from a to b, the point on b, and a moving end's dl / d(coordinate)
template <class T> struct LwSeg { T len, ux, uy, uz, px, py, pz, xa, xb; };

template <class T>   // a moving site's offset at the coordinate th, its derivative and (d2) its second one
__device__ __forceinline__ void lw_msite(const T* c, T th, T* o, T* d, T* d2 = nullptr) {
  const LwV4<T> a = lw_ld4(c), b = lw_ld4(c + 4), e = lw_ld4(c + 8), h = lw_ld4(c + 12);
  const T c4[3] = {h.x, h.y, h.z};
  const T k[4][3] = {{a.x, a.y, a.z}, {a.w, b.x, b.y}, {b.z, b.w, e.x}, {e.y, e.z, e.w}};
  JS_MUS_UNROLL
  for (int i = 0; i < 3; ++i) {
    T y = c4[i], v = T(0), a2 = T(0);
    JS_MUS_UNROLL
    for (int j = 3; j >= 0; --j) { a2 = a2 * th + v; v = v * th + y; y = y * th + k[j][i]; }
    o[i] = y; d[i] = v;
    if (d2) d2[i] = T(2) * a2;
  }
}

template <class T>
__device__ __forceinline__ LwSeg<T> lw_seg(const LwProg<T>& P, int e, const int4 ci, const T* pose, const T* q, LwPose<T>& hb, int& hs) {
  const LwV4<T> f0 = lw_ld4(P.cf + 8 * e), f1 = lw_ld4(P.cf + 8 * e + 4);   // a's offset, b's offset
  T oa[3] = {f0.x, f0.y, f0.z}, ob[3] = {f0.w, f1.x, f1.y}, da[3], db[3];
  const int ma = ci.w & 0xffff, mb = ci.w >> 16;
  if (ma) lw_msite(P.msf + 16 * (ma - 1), q[P.msi[ma - 1].x], oa, da);
  if (mb) lw_msite(P.msf + 16 * (mb - 1), q[P.msi[mb - 1].x], ob, db);
  if (ci.y != hs) { hb = lw_pose(pose + ci.y * (kLwPose * 32)); hs = ci.y; }
  so3::Vec3<T> b = lw_rot(hb, ob[0], ob[1], ob[2]);
  b.x = b.x + hb.px; b.y = b.y + hb.py; b.z = b.z + hb.pz;
  LwSeg<T> g;
  g.xa = g.xb = T(0);
  so3::Vec3<T> a{oa[0], oa[1], oa[2]}, sa{T(0), T(0), T(0)};
  if (ci.x) {
    const LwPose<T> A = ci.x == ci.y ? hb : lw_pose(pose + ci.x * (kLwPose * 32));
    a = lw_rot(A, oa[0], oa[1], oa[2]);
    a.x = a.x + A.px; a.y = a.y + A.py; a.z = a.z + A.pz;
    if (ma) sa = lw_rot(A, da[0], da[1], da[2]);
  } else if (ma) {
    sa = {da[0], da[1], da[2]};
  }
  const T dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
  T iv;
  g.len = lw_sqrt(dx * dx + dy * dy + dz * dz, iv);
  g.ux = dx * iv; g.uy = dy * iv; g.uz = dz * iv;
  g.px = b.x; g.py = b.y; g.pz = b.z;
  if (ma) g.xa = -(g.ux * sa.x + g.uy * sa.y + g.uz * sa.z);
  if (mb) { const so3::Vec3<T> sb = lw_rot(hb, db[0], db[1], db[2]); g.xb = g.ux * sb.x + g.uy * sb.y + g.uz * sb.z; }
  return g;
}

// the wrenches of consecutive crossings on one slot pair, summed in registers
template <class T, int M> struct LwRun {
  int e = -1;
  T w[M];
  __device__ __forceinline__ void flush(T* part) const {   // part: the chunk's entries at this lane
    if (e < 0) return;
    T* o = part + e * (M * 32);
    JS_MUS_UNROLL
    for (int k = 0; k < M; ++k) o[32 * k] = w[k];
  }
  __device__ __forceinline__ void open(int ne, T* part) {
    if (ne == e) return;
    flush(part);
    e = ne;
    JS_MUS_UNROLL
    for (int k = 0; k < M; ++k) w[k] = T(0);
  }
};

template <class T, int NM>
__global__ void lw_mus(LwProg<T> P, int n, const T* __restrict__ q_g, long long qs, const T* __restrict__ pose_g, LwArr<T, NM> lce_g,
                       const T* __restrict__ a_g, const T* __restrict__ u_g, T dt, int niter, LwArr<T, NM> lce_o, T* __restrict__ a_o,
                       T* __restrict__ part_g, T* __restrict__ xp_g) {
  const int c = blockIdx.x / P.nlist, li = blockIdx.x % P.nlist, lane = threadIdx.x;
  const long w = static_cast<long>(c) * 32 + lane;
  if (w >= n) return;
  const T* q = q_g + w * qs;
  const T* pose = pose_g + static_cast<long>(c) * P.ns * (kLwPose * 32) + lane;
  const long mb = static_cast<long>(c) * P.nm * 32 + lane;
  T* part = part_g + static_cast<long>(c) * (P.nent + P.nshare) * (6 * 32) + lane;
  T* xp = xp_g + static_cast<long>(c) * P.nx * 32 + lane;
  const T nc = T(P.ncell);
  LwPose<T> hb{};
  int hs = -1;
  LwRun<T, 6> run;
  const auto put = [&](const int4 ci, const LwSeg<T>& g, T F) {
    const T fx = F * g.ux, fy = F * g.uy, fz = F * g.uz;
    run.open(ci.z, part);
    run.w[0] = run.w[0] + (g.py * fz - g.pz * fy); run.w[1] = run.w[1] + (g.pz * fx - g.px * fz); run.w[2] = run.w[2] + (g.px * fy - g.py * fx);
    run.w[3] = run.w[3] + fx; run.w[4] = run.w[4] + fy; run.w[5] = run.w[5] + fz;
    if (ci.w & 0xffff) xp[32 * P.msi[(ci.w & 0xffff) - 1].y] = F * g.xa;
    if (ci.w >> 16) xp[32 * P.msi[(ci.w >> 16) - 1].y] = F * g.xb;
  };
  const int k1 = P.lists[li + 1];
  for (int k = P.lists[li]; k < k1; ++k) {
    const int4 h = __ldg(P.mi + 2 * k), at = __ldg(P.mi + 2 * k + 1);
    const LwFib<T> f = lw_fib(P.mf + 28 * k);
    const long im = mb + 32 * h.x;
    const T lp = *lce_g.at(c, h.x, lane);
    const T A = gmath::activation_step<T>(u_g[im], a_g[im], dt, f.ta, f.td, f.ts);
    a_o[im] = A;
    T l = f.l0;
    LwSeg<T> g{};
    int4 ci{};
    for (int e = h.y; e < h.y + h.z; ++e) {
      ci = __ldg(P.ci + e);
      g = lw_seg(P, e, ci, pose, q, hb, hs);
      l = l + g.len;
    }
    T F;
    *lce_o.at(c, h.x, lane) = h.w & 1 ? lw_rigid(f, P.cell, at, nc, l, lp, A, F) : lw_fibre(f, P.cell, at, nc, l, lp, A, niter, F);
    if (h.z == 1) {
      put(ci, g, F);
    } else {
      for (int e = h.y; e < h.y + h.z; ++e) {
        const int4 d = __ldg(P.ci + e);
        put(d, lw_seg(P, e, d, pose, q, hb, hs), F);
      }
    }
  }
  run.flush(part);
}

// ---- the generalized force ----------------------------------------------------------------------------------------------------------
// f += the entries of one group (M values each), B of them asked for together, so that their loads overlap
template <int M, int B, class T> __device__ __forceinline__ void lw_group(const T* part, const int4 g, T* f) {
  const int r[4] = {g.x, g.y, g.z, g.w};
  JS_MUS_UNROLL
  for (int b = 0; b < 4; b += B) {
    T v[B][M];
    JS_MUS_UNROLL
    for (int j = 0; j < B; ++j)
      if (r[b + j]) {
        const T* o = part + ((r[b + j] > 0 ? r[b + j] : -r[b + j]) - 1) * (M * 32);
        JS_MUS_UNROLL
        for (int i = 0; i < M; ++i) v[j][i] = o[32 * i];
      }
    JS_MUS_UNROLL
    for (int j = 0; j < B; ++j) {
      if (r[b + j] > 0) { JS_MUS_UNROLL for (int i = 0; i < M; ++i) f[i] = f[i] + v[j][i]; }
      if (r[b + j] < 0) { JS_MUS_UNROLL for (int i = 0; i < M; ++i) f[i] = f[i] - v[j][i]; }
    }
  }
}
// what a warp sums before the way up: its shares of the slots with many entries, into entries of their own, and its groups of the moving
// sites' scalars, into partials (their negative: neg)
template <int M, int B, class T>
__device__ __forceinline__ void lw_early(const LwProg<T>& P, int wk, int lane, T* part, const T* xp, bool neg, T (*tp)[32]) {
  for (int h = P.ho[wk]; h < P.ho[wk + 1]; ++h) {
    const int4 s = __ldg(P.hs + h);
    T f[M];
    JS_MUS_UNROLL for (int i = 0; i < M; ++i) f[i] = T(0);
    for (int g = s.x; g < s.y; ++g) lw_group<M, B>(part, __ldg(P.gs + g), f);
    T* o = part + s.z * (M * 32);
    JS_MUS_UNROLL for (int i = 0; i < M; ++i) o[32 * i] = f[i];
  }
  for (int g = P.xo[wk]; g < P.xo[wk + 1]; ++g) {
    const int4 r = __ldg(P.xg + g);
    T a = T(0), b = T(0), c = T(0), d = T(0);
    if (r.x) a = xp[32 * (r.x - 1)];
    if (r.y) b = xp[32 * (r.y - 1)];
    if (r.z) c = xp[32 * (r.z - 1)];
    if (r.w) d = xp[32 * (r.w - 1)];
    const T t = ((a + b) + c) + d;
    tp[P.npart + g][lane] = neg ? -t : t;
  }
}
// a block: nwalk warps; its dynamic shared memory: lw_up_shared(P) bytes, the partials and the dofs' sums of the chunk's worlds
template <class T> size_t lw_up_shared(const LwProg<T>& P) { return sizeof(T) * 32 * static_cast<size_t>(P.npart + P.nxg + P.nv); }
template <class T>
__global__ void lw_tau(LwProg<T> P, int n, const T* __restrict__ q_g, long long qs, const T* __restrict__ pose_g, T* __restrict__ part_g,
                       const T* __restrict__ xp_g, T* __restrict__ tau_g) {
  extern __shared__ char sh_[];
  T (*tp)[32] = reinterpret_cast<T(*)[32]>(sh_), (*tau)[32] = tp + P.npart + P.nxg;
  const int NW = P.nwalk, NP = P.npart, NV = P.nv;
  const int c = blockIdx.x, wk = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const long w0 = static_cast<long>(c) * 32, w = w0 + lane < n ? w0 + lane : n - 1;
  const T* q = q_g + w * qs;
  const T* pose = pose_g + static_cast<long>(c) * P.ns * (kLwPose * 32) + lane;
  T* part = part_g + static_cast<long>(c) * (P.nent + P.nshare) * (6 * 32) + lane;
  const T* xp = xp_g + static_cast<long>(c) * P.nx * 32 + lane;
  for (int i = wk; i < NP; i += NW) tp[i][lane] = T(0);
  lw_early<6, 4>(P, wk, lane, part, xp, true, tp);
  __syncthreads();
  T f[6], pk[6];   // the wrench on its way up, and one parked for a slot with two children (never two at once)
  const int k0 = P.wo[wk], k1 = P.wo[wk + 1];
  for (int j = k0; j < k1; ++j) {   // the way up: the walk's slots from last to first
    const int k = k0 + k1 - 1 - j;
    const int4 u = __ldg(P.up + j), a = __ldg(P.si + 2 * k), b = __ldg(P.si + 2 * k + 1);
    if (!u.x) { JS_MUS_UNROLL for (int i = 0; i < 6; ++i) f[i] = T(0); }
    if (u.y >= 0) { JS_MUS_UNROLL for (int i = 0; i < 6; ++i) f[i] = f[i] + pk[i]; }
    const LwPose<T> s = lw_pose(pose + a.x * (kLwPose * 32));   // asked for before the entries: one wait for both
    for (int g = P.go[j]; g < P.go[j + 1]; ++g) lw_group<6, 4>(part, __ldg(P.gs + g), f);
    const T mx = f[0] - (s.py * f[5] - s.pz * f[4]), my = f[1] - (s.pz * f[3] - s.px * f[5]), mz = f[2] - (s.px * f[4] - s.py * f[3]);
    const int tk = P.ti[j].x;
    if (a.w == 1) {
      const LwV4<T> e = lw_ld4(P.sf + 16 * k + 4), g = lw_ld4(P.sf + 16 * k + 8);
      const so3::Vec3<T> ax = lw_rot(s, e.w, g.x, g.y);
      T t = ax.x * mx + ax.y * my + ax.z * mz;
      if (b.y) {   // coupled: d(slave) / d(master)
        const LwV4<T> h = lw_ld4(P.sf + 16 * k + 12);
        const T qm = q[b.x];
        t = t * (g.w + qm * (T(2) * h.x + qm * (T(3) * h.y + qm * T(4) * h.z)));
      }
      tp[tk][lane] = tp[tk][lane] - t;
#if defined(D16_BODY_SLIDE)
    } else if (a.w == 2) {   // a slide: its axis' share of the force
      const LwV4<T> e = lw_ld4(P.sf + 16 * k + 4), g = lw_ld4(P.sf + 16 * k + 8);
      const so3::Vec3<T> ax = lw_rot(s, e.w, g.x, g.y);
      tp[tk][lane] = tp[tk][lane] - (ax.x * f[3] + ax.y * f[4] + ax.z * f[5]);
#endif
    } else {
      const LwPose<T> r{s.w, -s.x, -s.y, -s.z, T(0), T(0), T(0)};
      const so3::Vec3<T> m = lw_rot(r, mx, my, mz);
      tp[tk][lane] = tp[tk][lane] - m.x; tp[tk + 1][lane] = tp[tk + 1][lane] - m.y; tp[tk + 2][lane] = tp[tk + 2][lane] - m.z;
    }
    if (u.z >= 0) {
      if (u.z >> 8) { JS_MUS_UNROLL for (int i = 0; i < 6; ++i) pk[i] = pk[i] + f[i]; }
      else { JS_MUS_UNROLL for (int i = 0; i < 6; ++i) pk[i] = f[i]; }
    }
  }
  __syncthreads();
  for (int d = wk; d < NV; d += NW) {
    T t = T(0);
    for (int g = P.dof_off[d]; g < P.dof_off[d + 1]; ++g) t = t + tp[__ldg(P.dof_src + g)][lane];
    tau[d][lane] = t;
  }
  __syncthreads();
  for (int i = wk; i < 32; i += NW) {   // world-major, a lane per dof
    if (w0 + i >= n) break;
    for (int d = lane; d < NV; d += 32) tau_g[(w0 + i) * NV + d] = tau[d][i];
  }
}

// ---- the adjoint --------------------------------------------------------------------------------------------------------------------
// The substep's VJP: (q, l_ce, a, u, the new l_ce; tau_bar, l_ce_bar, a_bar) -> (q_bar, l_ce_prev_bar, a_prev_bar, u_bar), muscle_adj's.
// With F and l_bar (the fibre's VJP) held, q_bar is the gradient of sum_m l_bar l - F l', where l' = dl/dt with the coordinates moving
// at tau_bar, and F_bar = -l'. So three kernels again:
//
//   lw_fk_adj    the slots' poses and velocities (angular, and linear at the ancestor's origin), into move [chunk][slot][13][lane].
//   lw_mus_adj   per muscle l and l', the fibre's VJP at the stored root, the activation's VJP, and per crossing the wrenches
//                A = l_bar W - F W' and B = F W with W = (p x u, u), as entries part [chunk][entry][12][lane].
//   lw_q_adj     the entries go up each tree: a joint of axis w in a slot at p, moving with (w_s, v at p), takes w . Z,
//                Z = m_A - m_B x w_s + v x f_B with m = the moment about p; a coupled joint adds its polynomial's second derivative
//                and a ball the term -tau_bar x (F dl/dq) of its chart. A slide along w takes w . (f_A - f_B x w_s).
constexpr int kLwMove = 13;
// lw_q_adj's entries asked for together (12 values each; float64: one at a time, or a block needs more registers than a core has)
template <class T> constexpr int kLwAdjTogether = sizeof(T) == 8 ? 1 : 4;
template <class T> struct LwMove { LwPose<T> b; so3::Vec3<T> w, v; };
template <class T> __device__ __forceinline__ LwMove<T> lw_move(const T* p) {
  return {lw_pose(p), {p[224], p[256], p[288]}, {p[320], p[352], p[384]}};
}
template <class T> __device__ __forceinline__ so3::Vec3<T> lw_cross(const so3::Vec3<T>& a, const so3::Vec3<T>& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
template <class T> __device__ __forceinline__ T lw_dot(const so3::Vec3<T>& a, const so3::Vec3<T>& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
template <class T> __device__ __forceinline__ so3::Vec3<T> lw_axpy(const so3::Vec3<T>& a, T s, const so3::Vec3<T>& b) {
  return {a.x + s * b.x, a.y + s * b.y, a.z + s * b.z};
}

// a_1 .. a_K of a control step from a_0 and u (the adjoint's: the forward's activation steps again), a [K + 1][chunk][muscle][lane]
template <class T, int NM>
__global__ void lw_act(LwProg<T> P, int n, const T* __restrict__ u_g, T dt, int K, T* __restrict__ a_g) {
  const int c = blockIdx.x / P.nlist, li = blockIdx.x % P.nlist, lane = threadIdx.x;
  if (static_cast<long>(c) * 32 + lane >= n) return;
  const long long step = static_cast<long long>((n + 31) / 32) * NM * 32;
  for (int k = P.lists[li]; k < P.lists[li + 1]; ++k) {
    const LwV4<T> d = lw_ld4(P.mf + 28 * k + 12), e = lw_ld4(P.mf + 28 * k + 16);
    T* a = a_g + (static_cast<long long>(c) * NM + P.mi[2 * k].x) * 32 + lane;
    const T u = u_g[a - a_g];
    T x = *a;
    for (int j = 1; j <= K; ++j) { x = gmath::activation_step<T>(u, x, dt, d.z, d.w, e.x); a[j * step] = x; }
  }
}

template <class T>
__global__ void lw_fk_adj(LwProg<T> P, int n, const T* __restrict__ q_g, long long qs, const T* __restrict__ tb_g, T* __restrict__ move_g) {
  const int c = blockIdx.x / P.nwalk, wk = blockIdx.x % P.nwalk, lane = threadIdx.x;
  const long w = static_cast<long>(c) * 32 + lane;
  if (w >= n) return;
  const T* q = q_g + w * qs;
  const T* tb = tb_g + w * P.nv;
  T* move = move_g + static_cast<long>(c) * P.ns * (kLwMove * 32) + lane;
  LwMove<T> m{};
  if (wk == 0) lw_root<kLwMove>(move);
  for (int k = P.wo[wk]; k < P.wo[wk + 1]; ++k) {
    const int4 a = __ldg(P.si + 2 * k), b = __ldg(P.si + 2 * k + 1);
    if (a.z == 0) m = lw_move(move + a.y * (kLwMove * 32));
    if (a.z == 2) m.w = m.v = {T(0), T(0), T(0)};
    m.b = lw_slot(P, k, a, b, q, m.b);
    so3::Vec3<T> wj;   // the joint's angular velocity
    if (a.w == 1) {
      const LwV4<T> e = lw_ld4(P.sf + 16 * k + 4), g = lw_ld4(P.sf + 16 * k + 8);
      T r = tb[b.z];
      if (b.y) {
        const LwV4<T> h = lw_ld4(P.sf + 16 * k + 12);
        const T qm = q[b.x];
        r = r * (g.w + qm * (T(2) * h.x + qm * (T(3) * h.y + qm * T(4) * h.z)));
      }
      wj = lw_rot(m.b, e.w * r, g.x * r, g.y * r);
#if defined(D16_BODY_SLIDE)
    } else if (a.w == 2) {   // a slide: a velocity along its axis, the same at every point
      const LwV4<T> e = lw_ld4(P.sf + 16 * k + 4), g = lw_ld4(P.sf + 16 * k + 8);
      const T r = tb[b.z];
      m.v = lw_axpy(m.v, T(1), lw_rot(m.b, e.w * r, g.x * r, g.y * r));
      wj = {T(0), T(0), T(0)};
#endif
    } else {
      wj = lw_rot(m.b, tb[b.z], tb[b.z + 1], tb[b.z + 2]);
    }
    m.w = lw_axpy(m.w, T(1), wj);
    m.v = lw_axpy(m.v, T(1), lw_cross(so3::Vec3<T>{m.b.px, m.b.py, m.b.pz}, wj));
    T* o = move + a.x * (kLwMove * 32);
    o[0] = m.b.w; o[32] = m.b.x; o[64] = m.b.y; o[96] = m.b.z; o[128] = m.b.px; o[160] = m.b.py; o[192] = m.b.pz;
    o[224] = m.w.x; o[256] = m.w.y; o[288] = m.w.z; o[320] = m.v.x; o[352] = m.v.y; o[384] = m.v.z;
  }
}

// the baked quintic of a cell (8 values a cell, two of them 0): the adjoint reads the curves' slopes, which the cubic holds less well
template <class T> struct LwCell6;
template <> struct LwCell6<float> {
  float4 a, b;
  __device__ __forceinline__ void load(const float* p) {
    a = __ldg(reinterpret_cast<const float4*>(p)); b = __ldg(reinterpret_cast<const float4*>(p) + 1);
  }
  __device__ __forceinline__ void eval(float u, float& y, float& d) const {
    y = b.y; d = 0.0f;
    d = d * u + y; y = y * u + b.x;
    d = d * u + y; y = y * u + a.w;
    d = d * u + y; y = y * u + a.z;
    d = d * u + y; y = y * u + a.y;
    d = d * u + y; y = y * u + a.x;
  }
};
template <> struct LwCell6<double> : LwCell<double> {};
template <class T> __device__ __forceinline__ void lw_curve(const T* cells6, int at, T s, T n, T& y, T& d) {
  int i;
  const T r = lw_near(s, n, i);
  LwCell6<T> c;
  c.load(cells6 + (at + i) * 8);
  c.eval(s - r, y, d);
}

// one crossing with its motion: the length and its rate, the unit vector and its rate, the point on b and its velocity
template <class T> struct LwSegD { T len, rate; so3::Vec3<T> u, du, p, dp; };
template <class T> struct LwEnds {   // the two slots' moves, held between crossings
  LwMove<T> a, b;
  int ia = -1, ib = -1;
};
template <class T>   // a site's position and velocity; ms: its moving record + 1 (0: fixed); g, dg: d(position)/d(coordinate) and its rate
__device__ __forceinline__ void lw_point(const LwProg<T>& P, const LwMove<T>& m, bool fixed, T x, T y, T z, int ms, const T* q, const T* tb,
                                         so3::Vec3<T>& p, so3::Vec3<T>& dp, so3::Vec3<T>* g, so3::Vec3<T>* dg) {
  T o[3] = {x, y, z}, d1[3], d2[3], r = T(0);
  if (ms) {
    const int4 mi = __ldg(P.msi + ms - 1);
    lw_msite(P.msf + 16 * (ms - 1), q[mi.x], o, d1, d2);
    r = tb[mi.z];
  }
  so3::Vec3<T> s{T(0), T(0), T(0)}, s2{T(0), T(0), T(0)};
  if (fixed) {   // on the ancestor
    p = {o[0], o[1], o[2]}; dp = {T(0), T(0), T(0)};
    if (ms) { s = {d1[0], d1[1], d1[2]}; s2 = {d2[0], d2[1], d2[2]}; }
  } else {
    p = lw_rot(m.b, o[0], o[1], o[2]);
    p.x = p.x + m.b.px; p.y = p.y + m.b.py; p.z = p.z + m.b.pz;
    dp = lw_axpy(lw_cross(m.w, p), T(1), m.v);
    if (ms) { s = lw_rot(m.b, d1[0], d1[1], d1[2]); s2 = lw_rot(m.b, d2[0], d2[1], d2[2]); }
  }
  if (ms) {
    dp = lw_axpy(dp, r, s);
    if (g) { *g = s; *dg = fixed ? so3::Vec3<T>{r * s2.x, r * s2.y, r * s2.z} : lw_axpy(lw_cross(m.w, s), r, s2); }
  }
}
template <class T>
__device__ __forceinline__ LwSegD<T> lw_segd(const LwProg<T>& P, int e, const int4 ci, const T* move, const T* q, const T* tb, LwEnds<T>& h,
                                             so3::Vec3<T>* g, so3::Vec3<T>* dg) {
  const LwV4<T> f0 = lw_ld4(P.cf + 8 * e), f1 = lw_ld4(P.cf + 8 * e + 4);
  if (ci.y != h.ib) { h.b = lw_move(move + ci.y * (kLwMove * 32)); h.ib = ci.y; }
  if (ci.x && ci.x != h.ia) { h.a = lw_move(move + ci.x * (kLwMove * 32)); h.ia = ci.x; }
  LwSegD<T> s;
  so3::Vec3<T> a, da;
  lw_point(P, h.b, false, f0.w, f1.x, f1.y, ci.w >> 16, q, tb, s.p, s.dp, g ? g + 1 : nullptr, g ? dg + 1 : nullptr);
  lw_point(P, h.a, ci.x == 0, f0.x, f0.y, f0.z, ci.w & 0xffff, q, tb, a, da, g, dg);
  const so3::Vec3<T> d = lw_axpy(s.p, T(-1), a), dd = lw_axpy(s.dp, T(-1), da);
  T iv;
  s.len = lw_sqrt(lw_dot(d, d), iv);
  s.u = {d.x * iv, d.y * iv, d.z * iv};
  s.rate = lw_dot(s.u, dd);
  s.du = {(dd.x - s.u.x * s.rate) * iv, (dd.y - s.u.y * s.rate) * iv, (dd.z - s.u.z * s.rate) * iv};
  return s;
}

// lb, ab: the cotangents of the new l_ce and a in, of the previous ones out, in place; ub: u's, added to (add) or set
template <class T, int NM>
__global__ void lw_mus_adj(LwProg<T> P, int n, const T* __restrict__ q_g, long long qs, const T* __restrict__ tb_g, const T* __restrict__ move_g,
                           LwArr<T, NM> lce_g, const T* __restrict__ a_g, const T* __restrict__ u_g, LwArr<T, NM> lnew_g, T* __restrict__ lb_g,
                           T* __restrict__ ab_g, T dt, T* __restrict__ ub_g, bool add, T* __restrict__ part_g, T* __restrict__ xp_g) {
  const int c = blockIdx.x / P.nlist, li = blockIdx.x % P.nlist, lane = threadIdx.x;
  const long w = static_cast<long>(c) * 32 + lane;
  if (w >= n) return;
  const T* q = q_g + w * qs;
  const T* tb = tb_g + w * P.nv;
  const T* move = move_g + static_cast<long>(c) * P.ns * (kLwMove * 32) + lane;
  const long mb = static_cast<long>(c) * P.nm * 32 + lane;
  T* part = part_g + static_cast<long>(c) * (P.nent + P.nshare) * (12 * 32) + lane;
  T* xp = xp_g + static_cast<long>(c) * P.nx * 32 + lane;
  const T nc = T(P.ncell);
  LwEnds<T> ends;
  LwRun<T, 12> run;
  const auto put = [&](const int4 ci, const LwSegD<T>& s, T F, T lb, const so3::Vec3<T>* g, const so3::Vec3<T>* dg) {
    const so3::Vec3<T> fb{F * s.u.x, F * s.u.y, F * s.u.z}, fa{lb * s.u.x - F * s.du.x, lb * s.u.y - F * s.du.y, lb * s.u.z - F * s.du.z};
    const so3::Vec3<T> mB = lw_cross(s.p, fb), m0 = lw_cross(s.p, fa), m1 = lw_cross(s.dp, fb);
    run.open(ci.z, part);
    const T v[12] = {m0.x - m1.x, m0.y - m1.y, m0.z - m1.z, fa.x, fa.y, fa.z, mB.x, mB.y, mB.z, fb.x, fb.y, fb.z};
    JS_MUS_UNROLL
    for (int i = 0; i < 12; ++i) run.w[i] = run.w[i] + v[i];
    if (g) {   // the moving ends' own coordinates
      const int ma = ci.w & 0xffff, me = ci.w >> 16;
      if (ma) xp[32 * P.msi[ma - 1].y] = lw_dot(fb, dg[0]) - lw_dot(fa, g[0]);
      if (me) xp[32 * P.msi[me - 1].y] = lw_dot(fa, g[1]) - lw_dot(fb, dg[1]);
    }
  };
  const int k1 = P.lists[li + 1];
  for (int k = P.lists[li]; k < k1; ++k) {
    const int4 h = __ldg(P.mi + 2 * k), at = __ldg(P.mi + 2 * k + 1);
    const LwFib<T> f = lw_fib(P.mf + 28 * k);
    const long im = mb + 32 * h.x;
    T l = f.l0, rate = T(0);
    LwSegD<T> s{};
    int4 ci{};
    for (int e = h.y; e < h.y + h.z; ++e) {
      ci = __ldg(P.ci + e);
      s = lw_segd<T>(P, e, ci, move, q, tb, ends, nullptr, nullptr);
      l = l + s.len; rate = rate + s.rate;
    }
    // the fibre's VJP at the stored root (millard_fiber_vjp_at), with the residual G = sec f_T - fib of lw_fibre
    const T lp = *lce_g.at(c, h.x, lane), ap = a_g[im], u = u_g[im], x = *lnew_g.at(c, h.x, lane), xb = lb_g[im], Fb = -rate;
    const T A = gmath::activation_step<T>(u, ap, dt, f.ta, f.td, f.ts);
    const T dx = x - lp;
    T iw, L, dL, Pv, dP, V, dV, F, lb = T(0), Ab = T(0), lpb = T(0);
    const T wd = lw_sqrt(x * x - f.h2, iw);
    lw_curve(P.cell6, at.y, f.kL * x + f.sL, nc, L, dL);
    lw_curve(P.cell6, at.z, f.kP * x + f.sP, nc, Pv, dP);
    lw_curve(P.cell6, at.w, f.kV * dx + f.sV, nc, V, dV);
    const T LV = L * V, fib = A * LV + Pv + f.bv * dx, gp = A * L * (f.kV * dV) + f.bv, dfib = A * V * (f.kL * dL) + f.kP * dP + gp;
    if (h.w & 1) {
      const T cs = lw_div(wd, x), Fr = f.fmax * fib * cs;
      F = T(0);
      if (x > f.lmin) {
        const T dl = f.h2 > T(0) ? lw_div(l, x) : T(1);
        lb = xb * dl;
        if (Fr > T(0)) {
          F = Fr;
          lb = lb + Fb * f.fmax * (dfib * cs + fib * lw_div(T(1) - cs * cs, wd)) * dl;
          Ab = Fb * f.fmax * cs * LV;
          lpb = -Fb * f.fmax * cs * gp;
        }
      }
    } else {
      T t, dt_;
      lw_curve(P.cell6, at.x, f.kT * (l - wd) + f.sT, nc, t, dt_);
      const T dT = f.kT * dt_, sc = x * iw, cc = sc * sc;
      F = f.fmax * t;
      lb = Fb * f.fmax * dT;
      const T G = sc * t - fib, Gx = iw * (T(1) - cc) * t - cc * dT - dfib;
      if ((x > f.lmin || !(G < T(0))) && Gx != T(0)) {   // not held at its lower bound
        const T mu = lw_div(xb - lb * sc, Gx);
        lb = lb - mu * sc * dT; Ab = mu * LV; lpb = -mu * gp;
      }
    }
    T ub = T(0), apb = T(0);
    gmath::activation_step_vjp<T>(u, ap, dt, f.ta, f.td, f.ts, Ab + ab_g[im], ub, apb);
    lb_g[im] = lpb; ab_g[im] = apb; ub_g[im] = add ? ub_g[im] + ub : ub;
    if (h.z == 1 && !(h.w & 4)) {
      put(ci, s, F, lb, nullptr, nullptr);
    } else {
      so3::Vec3<T> g[2], dg[2];
      for (int e = h.y; e < h.y + h.z; ++e) {
        const int4 d = __ldg(P.ci + e);
        const LwSegD<T> z = h.w & 4 ? lw_segd<T>(P, e, d, move, q, tb, ends, g, dg) : lw_segd<T>(P, e, d, move, q, tb, ends, nullptr, nullptr);
        put(d, z, F, lb, h.w & 4 ? g : nullptr, dg);
      }
    }
  }
  run.flush(part);
}

template <class T>
__global__ void lw_q_adj(LwProg<T> P, int n, const T* __restrict__ q_g, long long qs, const T* __restrict__ tb_g, const T* __restrict__ move_g,
                         T* __restrict__ part_g, const T* __restrict__ xp_g, T* __restrict__ qb_g) {
  extern __shared__ char sh_[];
  T (*tp)[32] = reinterpret_cast<T(*)[32]>(sh_), (*qb)[32] = tp + P.npart + P.nxg;
  const int NW = P.nwalk, NP = P.npart, NV = P.nv;
  const int c = blockIdx.x, wk = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const long w0 = static_cast<long>(c) * 32, w = w0 + lane < n ? w0 + lane : n - 1;
  const T* q = q_g + w * qs;
  const T* tb = tb_g + w * P.nv;
  const T* move = move_g + static_cast<long>(c) * P.ns * (kLwMove * 32) + lane;
  T* part = part_g + static_cast<long>(c) * (P.nent + P.nshare) * (12 * 32) + lane;
  const T* xp = xp_g + static_cast<long>(c) * P.nx * 32 + lane;
  for (int i = wk; i < NP; i += NW) tp[i][lane] = T(0);
  lw_early<12, kLwAdjTogether<T>>(P, wk, lane, part, xp, false, tp);
  __syncthreads();
  T f[12], pk[12];   // the wrench on its way up, and one parked for a slot with two children (never two at once)
  const int k0 = P.wo[wk], k1 = P.wo[wk + 1];
  for (int j = k0; j < k1; ++j) {
    const int k = k0 + k1 - 1 - j;
    const int4 u = __ldg(P.up + j), a = __ldg(P.si + 2 * k), b = __ldg(P.si + 2 * k + 1);
    if (!u.x) { JS_MUS_UNROLL for (int i = 0; i < 12; ++i) f[i] = T(0); }
    if (u.y >= 0) { JS_MUS_UNROLL for (int i = 0; i < 12; ++i) f[i] = f[i] + pk[i]; }
    const LwMove<T> m = lw_move(move + a.x * (kLwMove * 32));
    for (int g = P.go[j]; g < P.go[j + 1]; ++g) lw_group<12, kLwAdjTogether<T>>(part, __ldg(P.gs + g), f);
    const so3::Vec3<T> p{m.b.px, m.b.py, m.b.pz}, fB{f[9], f[10], f[11]};
    const so3::Vec3<T> mA = lw_axpy(so3::Vec3<T>{f[0], f[1], f[2]}, T(-1), lw_cross(p, so3::Vec3<T>{f[3], f[4], f[5]}));
    const so3::Vec3<T> mB = lw_axpy(so3::Vec3<T>{f[6], f[7], f[8]}, T(-1), lw_cross(p, fB));
    const so3::Vec3<T> dp = lw_axpy(lw_cross(m.w, p), T(1), m.v), c1 = lw_cross(mB, m.w), c2 = lw_cross(dp, fB);
    const so3::Vec3<T> Z{mA.x - c1.x + c2.x, mA.y - c1.y + c2.y, mA.z - c1.z + c2.z};
    const int tk = P.ti[j].x;
    if (a.w == 1) {
      const LwV4<T> e = lw_ld4(P.sf + 16 * k + 4), g = lw_ld4(P.sf + 16 * k + 8);
      const so3::Vec3<T> ax = lw_rot(m.b, e.w, g.x, g.y);
      T t = lw_dot(ax, Z);
      if (b.y) {
        const LwV4<T> h = lw_ld4(P.sf + 16 * k + 12);
        const T qm = q[b.x];
        t = t * (g.w + qm * (T(2) * h.x + qm * (T(3) * h.y + qm * T(4) * h.z)))
            - (T(2) * h.x + qm * (T(6) * h.y + qm * T(12) * h.z)) * tb[b.z] * lw_dot(ax, mB);
      }
      tp[tk][lane] = tp[tk][lane] + t;
#if defined(D16_BODY_SLIDE)
    } else if (a.w == 2) {
      const LwV4<T> e = lw_ld4(P.sf + 16 * k + 4), g = lw_ld4(P.sf + 16 * k + 8);
      const so3::Vec3<T> ax = lw_rot(m.b, e.w, g.x, g.y);
      tp[tk][lane] = tp[tk][lane] + lw_dot(ax, lw_axpy(so3::Vec3<T>{f[3], f[4], f[5]}, T(-1), lw_cross(fB, m.w)));
#endif
    } else {
      const LwPose<T> r{m.b.w, -m.b.x, -m.b.y, -m.b.z, T(0), T(0), T(0)};
      const so3::Vec3<T> z = lw_rot(r, Z.x, Z.y, Z.z), y = lw_cross(so3::Vec3<T>{tb[b.z], tb[b.z + 1], tb[b.z + 2]}, lw_rot(r, mB.x, mB.y, mB.z));
      tp[tk][lane] = tp[tk][lane] + z.x - y.x; tp[tk + 1][lane] = tp[tk + 1][lane] + z.y - y.y; tp[tk + 2][lane] = tp[tk + 2][lane] + z.z - y.z;
    }
    if (u.z >= 0) {
      if (u.z >> 8) { JS_MUS_UNROLL for (int i = 0; i < 12; ++i) pk[i] = pk[i] + f[i]; }
      else { JS_MUS_UNROLL for (int i = 0; i < 12; ++i) pk[i] = f[i]; }
    }
  }
  __syncthreads();
  for (int d = wk; d < NV; d += NW) {
    T t = T(0);
    for (int g = P.dof_off[d]; g < P.dof_off[d + 1]; ++g) t = t + tp[__ldg(P.dof_src + g)][lane];
    qb[d][lane] = t;
  }
  __syncthreads();
  for (int i = wk; i < 32; i += NW) {
    if (w0 + i >= n) break;
    for (int d = lane; d < NV; d += 32) qb_g[(w0 + i) * NV + d] = qb[d][i];
  }
}

}  // namespace js::soft::gpu
