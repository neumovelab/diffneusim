#pragma once
// Portions of this file are derived from NablaEngine (https://github.com/sailab-ai/NablaEngine at
// 70d0c8c6c5b6a8d8978d542c4c76f755cca0b820, src/nablaengine/g1_engine/source.py: chol_solve_bcast's register-row factor with
// the transposed tail rows, the column broadcast, the pivot lookahead and the rsqrt + Newton reciprocal; chol_resolve /
// chol_back32's blocked triangular solve), Copyright 2026 The NablaEngine Authors, licensed under the Apache License, Version
// 2.0. Changed by this project: templated on the scalar (double keeps sqrt and division), a pivot under mindiag clamped to
// mindiag with a count and its column below zeroed (as MuJoCo's mju_cholFactor does, see below; NablaEngine floors the pivot
// at 1e-30 and keeps the column), the factor separate from the solve with stored reciprocal pivots, a caller-provided
// double-buffered column. See core/soft/NOTICE.md.
// D16 shared Cholesky for one world per 32-thread block (for L3's Newton and implicitfast factors,
// kernel P's chol(M) and the adjoint's L_H / L_Q solves). A symmetric positive matrix of order NV, 32 < NV <= 37 (the G1's 35,
// the 14x's 37), as its
// packed lower triangle TRI(i, j) = i (i + 1) / 2 + j in shared memory. Templated on the scalar T.
//
//   factor_regs  the factor from row registers (pivot lookahead, rsqrt + Newton for float, a double-buffered column) (lane r: row r < 32; the tail rows 32.. transposed; their NT x NT block on
//                every lane), so a caller that assembles the matrix in registers skips the shared round trip
//   factor       the same, loading the registers from L
//   factor_fwd   the factor with the forward solve fused in (v3g); solve_bwd the backward half after it (column by
//                column, v3i); solve_fwd the forward half alone, column by column (v3j)
//   set_rinv     the reciprocal pivots of a factor computed elsewhere (e.g. kernel P's chol(M) in the hand)
//   update       a rank-1 update / downdate of a factor in place (mju_cholUpdate's operations)
//   solve        x = (L L')^-1 x, blocked by 8 rows (one shuffle round per block, the diagonal block solved redundantly on
//                every lane), multiplying by the stored reciprocal pivots
//
// A pivot under mindiag (the engine's kernels pass 1e-15, mjMINVAL) becomes mindiag and is counted, and its column below is then
// zeroed, as in MuJoCo 3.16.0's mju_cholFactor and mju_cholFactorNumeric (engine_util_solve.c:56-60, :498-499);
// mju_cholFactorSparse keeps the off-diagonal entries of a clamped pivot, scaled by 1 / sqrt(mindiag) (:164-174). newton.h's
// chol_factor, the host reference, zeroes the column as this does. The number of clamped pivots is returned.
// update below keeps the column, as mju_cholUpdate does. Right-looking:
// at step k, lane r holds row r shifted so that a[m] is entry (r, k + m) (every register index a compile-time constant); the
// column below the pivot goes through shared memory once (col, 16-byte aligned) and is read back four entries per load
// (NablaEngine's chol_solve_bcast scheme). The factor writes L (true diagonal) and rinv[k] = 1 / L[k][k]. Deterministic: fixed
// lanes, no atomics; the summation order differs from MuJoCo's left-looking dots (roundoff only).
#include <cuda_runtime.h>

namespace js::soft::gpu::chol {

constexpr unsigned kFull = 0xffffffffu;
__host__ __device__ constexpr int tri(int i, int j) { return i * (i + 1) / 2 + j; }

__device__ __forceinline__ void load4(const float* p, float* o) {
#if defined(D16_CPU_STANDIN)   // (the CPU stand-in: a device's vector access faults on a misaligned address, a CPU's does not)
  cpu_cuda_align16(p, "chol::load4");
#endif
  const float4 v = *reinterpret_cast<const float4*>(p);
  o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
}
__device__ __forceinline__ void load4(const double* p, double* o) {
#if defined(D16_CPU_STANDIN)
  cpu_cuda_align16(p, "chol::load4");
#endif
  const double2 a = *reinterpret_cast<const double2*>(p), b = *reinterpret_cast<const double2*>(p + 2);
  o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y;
}

__device__ __forceinline__ void store4(float* p, const float* v) {
#if defined(D16_CPU_STANDIN)
  cpu_cuda_align16(p, "chol::store4");
#endif
  *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void store4(double* p, const double* v) {
#if defined(D16_CPU_STANDIN)
  cpu_cuda_align16(p, "chol::store4");
#endif
  reinterpret_cast<double2*>(p)[0] = make_double2(v[0], v[1]);
  reinterpret_cast<double2*>(p)[1] = make_double2(v[2], v[3]);
}

// a pivot's square root and its reciprocal: float rsqrt + one Newton step (the pivot chain's latency; ~1 ulp); double the
// correctly rounded sqrt and division (the f64 correctness gate)
__device__ __forceinline__ void pivot_inv(float piv, float& d, float& inv) {
  float r = rsqrtf(piv);
  r = r * fmaf(-0.5f * piv * r, r, 1.5f);
  inv = r;
  d = piv * r;
}
__device__ __forceinline__ void pivot_inv(double piv, double& d, double& inv) {
  d = sqrt(piv);
  inv = 1.0 / d;
}

#if defined(D16_NV_LE32)   // a body with no tail rows
#include "chol_small.cuh"
#else
template <int NV> struct Dims {
  static_assert(NV > 32 && NV <= 37, "rows 0..31 on the lanes, a tail of 1..5 rows (on every lane: NT + NT (NT + 1) / 2 registers)");
  static constexpr int NT = NV - 32, NTB = NT * (NT + 1) / 2;
};

// Factor from registers; a, tt, tb are consumed. L (shared, packed) receives the factor, rinv (shared, NV) the reciprocal
// pivots, col0 / col1 (shared, 32 entries each, 16-byte aligned) the column broadcast's double buffer. Returns the number of
// pivots clamped to mindiag (uniform). The pivot chain does not wait for the broadcast: lane k + 1 forms its next pivot
// dn = a[1] - l l from its own entries as soon as it has its l (NablaEngine's chol_solve_bcast); the trailing update forms the
// same entry with the same fused operation, so both are the same bits.
// RHS (compile time, v3g): the forward solve fused in (NablaEngine's chol_solve_bcast form): lane k scales its y_k by the
// pivot's reciprocal and y_k is broadcast with the step; on return b (shared NV vector) holds L^-1 b, and solve_bwd finishes
// x = (L L')^-1 b. A compile-time flag, not a runtime test: v3c-b's `if (b)` made every shuffle of the Newton loop a WARPSYNC
// call stub.
template <class T, int NV, bool RHS = false>
__device__ __forceinline__ int factor_regs(T (&a)[32], T (&tt)[Dims<NV>::NT], T (&tb)[Dims<NV>::NTB], T* L, T* rinv, T* col0,
                                           T* col1, T mindiag, int lane, T* b = nullptr) {
  constexpr int NT = Dims<NV>::NT;
  const int r = lane;
  int nlow = 0;
  T dn = a[0];   // lane k's pivot at step k: its diagonal after the updates of columns < k
  T y = T(0), yt[NT];
  if constexpr (RHS) {
    y = b[r];
#pragma unroll
    for (int t = 0; t < NT; ++t) yt[t] = b[32 + t];
  }
  __syncwarp();
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    T piv = __shfl_sync(kFull, dn, k);
    const bool low = piv < mindiag;   // the same on every lane
    if (low) { piv = mindiag; ++nlow; }
    T d, inv;
    pivot_inv(piv, d, inv);
    T l = r > k && !low ? a[0] * inv : T(0);
    if (k + 1 < 32) dn = fma(-l, l, a[1]);   // lane k + 1: entry (k + 1, k + 1) after column k
    if (r == k) { L[tri(k, k)] = d; rinv[k] = inv; }
    else if (r > k) L[tri(r, k)] = l;
    T lt[NT];
#if defined(D16_CPU_STANDIN)
    for (int t = 0; t < NT; ++t) lt[t] = tt[t];
    __cpu_broadcast_n<NT>(k, lt);
    for (int t = 0; t < NT; ++t) lt[t] = low ? T(0) : lt[t] * inv;
#else
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const T v = __shfl_sync(kFull, tt[t], k);
      lt[t] = low ? T(0) : v * inv;
    }
#endif
    if (r == k) {
#pragma unroll
      for (int t = 0; t < NT; ++t) L[tri(32 + t, k)] = lt[t];
    }
    if constexpr (RHS) {   // forward: y_k = (b_k - ...) / L_kk on lane k, then every later row loses l_r y_k
      if (r == k) y *= inv;
      const T yk = __shfl_sync(kFull, y, k);
      if (r > k) y = fma(-l, yk, y);
#pragma unroll
      for (int t = 0; t < NT; ++t) yt[t] = fma(-lt[t], yk, yt[t]);
    }
    T* col = (k & 1) ? col1 : col0;   // double buffer: this one is rewritten at step k + 2, after step k + 1's __syncwarp
    col[r] = l;   // column k below the diagonal (0 on lanes r <= k)
    __syncwarp();
#pragma unroll
    for (int g = 0; g < 32; g += 4) {
      if (g + 4 <= k + 1) continue;   // compile time: the group lies at or left of the pivot
      T c[4];
      load4(col + g, c);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int j = g + m;
        if (j > k) a[j - k - 1] = fma(-l, c[m], a[j - k]);   // entry (r, j) -= l_r l_j, shifted left by one
      }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) tt[t] = r > k ? tt[t] - lt[t] * l : tt[t];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int u = 0; u <= t; ++u) tb[t * (t + 1) / 2 + u] -= lt[t] * lt[u];
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {   // the tail block, the same on every lane
    T piv = tb[t * (t + 1) / 2 + t];
    const bool low = piv < mindiag;
    if (low) { piv = mindiag; ++nlow; }
    T d, inv;
    pivot_inv(piv, d, inv);
    tb[t * (t + 1) / 2 + t] = d;
    if (lane == 0) rinv[32 + t] = inv;
    if constexpr (RHS) {   // the tail's forward: its row t of the tail block is final here
#pragma unroll
      for (int u = 0; u < t; ++u) yt[t] = fma(-tb[t * (t + 1) / 2 + u], yt[u], yt[t]);
      yt[t] *= inv;
    }
#pragma unroll
    for (int v = t + 1; v < NT; ++v) tb[v * (v + 1) / 2 + t] = low ? T(0) : tb[v * (v + 1) / 2 + t] * inv;
#pragma unroll
    for (int v = t + 1; v < NT; ++v)
#pragma unroll
      for (int u = t + 1; u <= v; ++u) tb[v * (v + 1) / 2 + u] -= tb[v * (v + 1) / 2 + t] * tb[u * (u + 1) / 2 + t];
  }
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int u = 0; u <= t; ++u) L[tri(32 + t, 32 + u)] = tb[t * (t + 1) / 2 + u];
  }
  if constexpr (RHS) {
    b[r] = y;
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < NT; ++t) b[32 + t] = yt[t];
    }
  }
  __syncwarp();
  return nlow;
}

// Factor of the matrix held in L (in place)
template <class T, int NV> __device__ __noinline__ int factor(T* L, T* rinv, T* col0, T* col1, T mindiag, int lane) {
  constexpr int NT = Dims<NV>::NT, NTB = Dims<NV>::NTB;
  const int r = lane;
  T a[32], tt[NT], tb[NTB];
#pragma unroll
  for (int j = 0; j < 32; ++j) a[j] = j <= r ? L[tri(r, j)] : T(0);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    tt[t] = L[tri(32 + t, r)];
#pragma unroll
    for (int u = 0; u <= t; ++u) tb[t * (t + 1) / 2 + u] = L[tri(32 + t, 32 + u)];
  }
  return factor_regs<T, NV>(a, tt, tb, L, rinv, col0, col1, mindiag, lane);
}

// The factor of the matrix held in L (in place) with the forward solve fused in: on return b = L^-1 b (v3g; solve_bwd finishes)
template <class T, int NV>
__device__ __noinline__ int factor_fwd(T* L, T* rinv, T* col0, T* col1, T mindiag, int lane, T* b) {
  constexpr int NT = Dims<NV>::NT, NTB = Dims<NV>::NTB;
  const int r = lane;
  T a[32], tt[NT], tb[NTB];
#pragma unroll
  for (int j = 0; j < 32; ++j) a[j] = j <= r ? L[tri(r, j)] : T(0);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    tt[t] = L[tri(32 + t, r)];
#pragma unroll
    for (int u = 0; u <= t; ++u) tb[t * (t + 1) / 2 + u] = L[tri(32 + t, 32 + u)];
  }
  return factor_regs<T, NV, true>(a, tt, tb, L, rinv, col0, col1, mindiag, lane, b);
}

// rinv[k] = 1 / L[k][k] for a factor computed elsewhere
template <class T, int NV> __device__ __forceinline__ void set_rinv(const T* L, T* rinv, int lane) {
  for (int k = lane; k < NV; k += 32) rinv[k] = T(1) / L[tri(k, k)];
  __syncwarp();
}

// Rank-1 update or downdate of a factor in place, L L' +- x x' (mju_cholUpdate, engine_util_solve.c:104-144; MuJoCo's
// HessianIncremental calls it per row whose zone changed). x is held by row owner: lane r has x[r] in x0 and, for r < NV - 32,
// x[32 + r] in x1; both are consumed. Column k in order: skipped when x[k] is exactly 0 (a voted uniform branch: x[k] is
// broadcast); tmp = L_kk^2 +- x_k^2, clamped to mindiag with a count; r = sqrt(tmp); each row i > k: L_ik = (L_ik +- s x_i) / c,
// then x_i = c x_i - s L_ik, with c = r / L_kk and s = x_k / L_kk. MuJoCo's operations, with the stored reciprocal pivot in
// place of the divisions and pivot_inv on the chain. Returns the clamped count (uniform; MuJoCo's caller then refactors).
// v2 (no divergent regions: predicated stores and selects; an unrolled loop is priced by its instructions on the
// path): every lane owns row A = lane; lanes 0..NT-1 also own a tail row B = 32 + lane through columns 0..NT-1, where their
// own rows finish, and then take it as row A, so columns NT..NV-1 update one row per lane. Row k's owner (lane k & 31, its row
// A) keeps L_kk and 1 / L_kk in registers and broadcasts them with x_k, so no lane reads a shared word another lane writes.
template <class T, int NV>
__device__ __noinline__ int update(T* L, T* rinv, T x0, T x1, bool plus, T mindiag, int lane) {
  constexpr int NT = Dims<NV>::NT;
  const bool hasB = lane < NT;
  int rA = lane, bA = tri(lane, 0);
  const int rB = hasB ? 32 + lane : 32, bB = tri(rB, 0);
  T xA = x0, xB = hasB ? x1 : T(0);
  T dA = L[tri(rA, rA)], iA = rinv[rA];
  T dB = L[tri(rB, rB)], iB = rinv[rB];
  T eA = L[bA], eB = L[bB];   // column 0's entries (row A's is its diagonal on lane 0: unused there)
  const T sg = plus ? T(1) : T(-1);
  int nlow = 0;
  auto step = [&](int k, bool two) {
    const T cA = eA, cB = eB;
    eA = L[bA + (k + 1 < rA ? k + 1 : rA)];   // the next column's entry (a valid address of row A; column k never writes it)
    if (two) eB = L[bB + k + 1];
    const int src = k & 31;
    const T xk = __shfl_sync(kFull, xA, src), Lkk = __shfl_sync(kFull, dA, src), rk = __shfl_sync(kFull, iA, src);
    if (__all_sync(kFull, xk == T(0))) return;
    T tmp = Lkk * Lkk + sg * (xk * xk);
    const bool low = tmp < mindiag;
    nlow += low;
    tmp = low ? mindiag : tmp;
    T rr, ri;
    pivot_inv(tmp, rr, ri);
    const T c = rr * rk, sv = xk * rk, cinv = Lkk * ri;
    const bool below = rA > k, diag = rA == k;
    const T lA = (cA + sg * (sv * xA)) * cinv;
    if (below || diag) L[bA + k] = below ? lA : rr;
    if (diag) rinv[k] = ri;
    xA = below ? c * xA - sv * lA : xA;
    dA = diag ? rr : dA;
    iA = diag ? ri : iA;
    if (two) {   // the tail row B: always below column k < NT
      const T lB = (cB + sg * (sv * xB)) * cinv;
      if (hasB) L[bB + k] = lB;
      xB = c * xB - sv * lB;
    }
  };
#pragma unroll
  for (int k = 0; k < NT; ++k) step(k, true);
  if (hasB) { rA = rB; bA = bB; xA = xB; dA = dB; iA = iB; eA = eB; }   // row A finished: lanes 0..NT-1 take their tail row
#pragma unroll 1
  for (int k = NT; k < NV; ++k) step(k, false);
  __syncwarp();
  return nlow;
}

// x = (L L')^-1 x in place; L and rinv in shared memory, x a shared NV vector
template <class T, int NV> __device__ __noinline__ void solve(const T* L, const T* rinv, T* x, int lane) {
  constexpr int NT = Dims<NV>::NT;
  const int r = lane;
  T y = x[r], yt[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) yt[t] = x[32 + t];   // the tail rows on every lane
  __syncwarp();
  // forward, L y = b: per block of 8 rows the block's own triangle on every lane, then each lane updates its row
#pragma unroll
  for (int kb = 0; kb < 32; kb += 8) {
    T yb[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) yb[j] = __shfl_sync(kFull, y, kb + j);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      T t = yb[j];
#pragma unroll
      for (int i = 0; i < j; ++i) t -= L[tri(kb + j, kb + i)] * yb[i];
      yb[j] = t * rinv[kb + j];
    }
    if (r >= kb + 8) {
      const T* Lr = L + tri(r, kb);
#pragma unroll
      for (int j = 0; j < 8; ++j) y -= Lr[j] * yb[j];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (r == kb + j) y = yb[j];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const T* Lt = L + tri(32 + t, kb);
#pragma unroll
      for (int j = 0; j < 8; ++j) yt[t] -= Lt[j] * yb[j];
    }
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {   // the tail's own triangle
#pragma unroll
    for (int u = 0; u < t; ++u) yt[t] -= L[tri(32 + t, 32 + u)] * yt[u];
    yt[t] *= rinv[32 + t];
  }
  // backward, L' x = y: the tail first, then blocks of 8 from the bottom
#pragma unroll
  for (int t = NT - 1; t >= 0; --t) {
#pragma unroll
    for (int u = t + 1; u < NT; ++u) yt[t] -= L[tri(32 + u, 32 + t)] * yt[u];
    yt[t] *= rinv[32 + t];
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) y -= L[tri(32 + t, r)] * yt[t];
#pragma unroll
  for (int kb = 24; kb >= 0; kb -= 8) {
    T xb[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) xb[j] = __shfl_sync(kFull, y, kb + j);
#pragma unroll
    for (int j = 7; j >= 0; --j) {
      T t = xb[j];
#pragma unroll
      for (int i = j + 1; i < 8; ++i) t -= L[tri(kb + i, kb + j)] * xb[i];
      xb[j] = t * rinv[kb + j];
    }
    if (r < kb) {
#pragma unroll
      for (int j = 0; j < 8; ++j) y -= L[tri(kb + j, r)] * xb[j];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (r == kb + j) y = xb[j];
  }
  __syncwarp();
  x[r] = y;
  if (r == 0) {
#pragma unroll
    for (int t = 0; t < NT; ++t) x[32 + t] = yt[t];
  }
  __syncwarp();
}

// the forward half: x = L^-1 x in place (v3j, for the iterations that reuse a factor). Rows 0..31 column by column: y_k / L_kk
// broadcast from lane k, rows r > k lose L_rk y_k (one shuffle and one row load per column); the tail rows then subtract their
// sums over rows 0..31 by warp reductions (3 row loads and 15 shuffles, against 96 broadcast loads column by column) and solve
// their own block. solve_fwd then solve_bwd replaces solve's 8-row blocks
// Tag (binding v10b): a caller outside k_post (the adjoint, Tag 1) gets its own instantiation. In the binding's
// one translation unit a noinline function shared by k_post (<= 128 registers) and the adjoint (168) is compiled once for
// both, and v10's shared solve_fwd / solve_bwd rescheduled k_post (SASS 1,884 lines different, +3% time, the same source).
template <class T, int NV, int Tag = 0> __device__ __noinline__ void solve_fwd(const T* L, const T* rinv, T* x, int lane) {
  constexpr int NT = Dims<NV>::NT;
  const int r = lane;
  T y = x[r], yt[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) yt[t] = x[32 + t];
  const T myinv = rinv[r];
  __syncwarp();
#pragma unroll 4
  for (int k = 0; k < 32; ++k) {
    const T yk = __shfl_sync(kFull, y * myinv, k);
    const T lk = r > k ? L[tri(r, k)] : T(0);
    y = r == k ? yk : fma(-lk, yk, y);
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    T v = L[tri(32 + t, r)] * y;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
    yt[t] -= v;
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {
#pragma unroll
    for (int u = 0; u < t; ++u) yt[t] -= L[tri(32 + t, 32 + u)] * yt[u];
    yt[t] *= rinv[32 + t];
  }
  __syncwarp();
  x[r] = y;
  if (r == 0) {
#pragma unroll
    for (int t = 0; t < NT; ++t) x[32 + t] = yt[t];
  }
  __syncwarp();
}

// the backward half: x = L'^-1 y in place (y = L^-1 b, from factor_fwd). The tail rows first (every lane), then rows 0..31
// column by column (v3i, NablaEngine's chol_solve_bcast backward): x_k = y_k / L_kk broadcast from lane k, rows r < k lose
// L_kr x_k; one shuffle and one row load per column (~70 MIO operations against the 8-row blocks' ~196)
template <class T, int NV, int Tag = 0> __device__ __noinline__ void solve_bwd(const T* L, const T* rinv, T* x, int lane) {
  constexpr int NT = Dims<NV>::NT;
  const int r = lane;
  T y = x[r], yt[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) yt[t] = x[32 + t];
  const T myinv = rinv[r];
  __syncwarp();
#pragma unroll
  for (int t = NT - 1; t >= 0; --t) {
#pragma unroll
    for (int u = t + 1; u < NT; ++u) yt[t] -= L[tri(32 + u, 32 + t)] * yt[u];
    yt[t] *= rinv[32 + t];
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) y -= L[tri(32 + t, r)] * yt[t];
#pragma unroll 4
  for (int k = 31; k >= 0; --k) {
    const T xk = __shfl_sync(kFull, y * myinv, k);
    const T lk = r < k ? L[tri(k, r)] : T(0);
    y = r == k ? xk : fma(-lk, xk, y);
  }
  __syncwarp();
  x[r] = y;
  if (r == 0) {
#pragma unroll
    for (int t = 0; t < NT; ++t) x[32 + t] = yt[t];
  }
  __syncwarp();
}
#if defined(D16_NV_GT64)   // a body with finger chains: the split factor over the dense core above
#include "chol_split.cuh"
#endif
#endif  // D16_NV_LE32

}  // namespace js::soft::gpu::chol
