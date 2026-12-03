// Portions of this file are derived from NablaEngine (https://github.com/sailab-ai/NablaEngine at
// 70d0c8c6c5b6a8d8978d542c4c76f755cca0b820, src/nablaengine/g1_engine/source.py: chol_solve_bcast's register-row factor, column
// broadcast and pivot lookahead, its fused forward solve and its column-by-column backward solve), through chol_rn.cuh, whose
// factor and solves these are without the tail rows. Copyright 2026 The NablaEngine Authors, licensed under the Apache License,
// Version 2.0. Changed by this project: the changes chol_rn.cuh's notice states, and the restriction to NV <= 32 (no tail rows,
// lanes >= NV own no row). See core/soft/NOTICE.md.
// chol_rn.cuh's factor and solves for NV <= 32. Included by chol_rn.cuh inside
// its namespace, in a build with -DD16_NV_LE32 only, in place of the 32 < NV <= 37 versions, so a build without it (the G1, the 14x)
// has the same tokens as before. The same algorithm with no tail rows: rows 0..NV-1 on lanes 0..NV-1, and the lanes >= NV own no row.
// Those lanes join every shuffle and sync, form l = 0 and write nothing: L, rinv and the second column buffer (the solver's Mv) hold
// exactly NV rows or entries, so a write from a lane >= NV would land past them. A column group's read past entry NV - 1 is ignored.
// solve and update are not here: no NV <= 32 path uses them, and a use fails at compile time.
template <int NV> struct Dims {
  static_assert(NV >= 1 && NV <= 32, "chol_small.cuh is for NV <= 32 (-DD16_NV_LE32); NV 33..37 is chol_rn.cuh's");
  static constexpr int NT = 1, NTB = 1;   // the callers' tail arrays: length 1, unused here
};

template <class T, int NV, bool RHS = false>
__device__ __forceinline__ int factor_regs(T (&a)[32], T (&)[1], T (&)[1], T* L, T* rinv, T* col0, T* col1, T mindiag, int lane,
                                           T* b = nullptr) {
  const int r = lane;
  const bool own = r < NV;
  int nlow = 0;
  T dn = a[0];   // lane k's pivot at step k: its diagonal after the updates of columns < k
  T y = T(0);
  if constexpr (RHS) {
    if (own) y = b[r];
  }
  __syncwarp();
#pragma unroll
  for (int k = 0; k < NV; ++k) {
    T piv = __shfl_sync(kFull, dn, k);
    const bool low = piv < mindiag;   // the same on every lane
    if (low) { piv = mindiag; ++nlow; }
    T d, inv;
    pivot_inv(piv, d, inv);
    T l = own && r > k && !low ? a[0] * inv : T(0);
    if (k + 1 < NV) dn = fma(-l, l, a[1]);   // lane k + 1: entry (k + 1, k + 1) after column k
    if (r == k) { L[tri(k, k)] = d; rinv[k] = inv; }
    else if (own && r > k) L[tri(r, k)] = l;
    if constexpr (RHS) {   // forward: y_k = (b_k - ...) / L_kk on lane k, then every later row loses l_r y_k
      if (r == k) y *= inv;
      const T yk = __shfl_sync(kFull, y, k);
      if (own && r > k) y = fma(-l, yk, y);
    }
    T* col = (k & 1) ? col1 : col0;   // double buffer: this one is rewritten at step k + 2, after step k + 1's __syncwarp
    if (own) col[r] = l;   // column k below the diagonal (0 on lanes r <= k)
    __syncwarp();
#pragma unroll
    for (int g = 0; g < NV; g += 4) {
      if (g + 4 <= k + 1) continue;   // compile time: the group lies at or left of the pivot
      T c[4];
      load4(col + g, c);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int j = g + m;
        if (j > k && j < NV) a[j - k - 1] = fma(-l, c[m], a[j - k]);   // entry (r, j) -= l_r l_j, shifted left by one
      }
    }
  }
  if constexpr (RHS) {
    if (own) b[r] = y;
  }
  __syncwarp();
  return nlow;
}

// a lane's row of the matrix held in L, into the registers factor_regs takes (lanes >= NV: zeros)
template <class T, int NV> __device__ __forceinline__ void load_row(const T* L, T (&a)[32], int lane) {
#pragma unroll
  for (int j = 0; j < 32; ++j) a[j] = lane < NV && j <= lane ? L[tri(lane, j)] : T(0);
}

// Factor of the matrix held in L (in place)
template <class T, int NV> __device__ __noinline__ int factor(T* L, T* rinv, T* col0, T* col1, T mindiag, int lane) {
  T a[32], tt[1], tb[1];
  load_row<T, NV>(L, a, lane);
  return factor_regs<T, NV>(a, tt, tb, L, rinv, col0, col1, mindiag, lane);
}

// The factor of the matrix held in L (in place) with the forward solve fused in: on return b = L^-1 b
template <class T, int NV>
__device__ __noinline__ int factor_fwd(T* L, T* rinv, T* col0, T* col1, T mindiag, int lane, T* b) {
  T a[32], tt[1], tb[1];
  load_row<T, NV>(L, a, lane);
  return factor_regs<T, NV, true>(a, tt, tb, L, rinv, col0, col1, mindiag, lane, b);
}

// rinv[k] = 1 / L[k][k] for a factor computed elsewhere
template <class T, int NV> __device__ __forceinline__ void set_rinv(const T* L, T* rinv, int lane) {
  for (int k = lane; k < NV; k += 32) rinv[k] = T(1) / L[tri(k, k)];
  __syncwarp();
}

// the forward half: x = L^-1 x in place, column by column (chol_rn.cuh's, rows 0..NV-1)
template <class T, int NV, int Tag = 0> __device__ __noinline__ void solve_fwd(const T* L, const T* rinv, T* x, int lane) {
  const int r = lane;
  const bool own = r < NV;
  T y = own ? x[r] : T(0);
  const T myinv = own ? rinv[r] : T(0);
  __syncwarp();
#pragma unroll 4
  for (int k = 0; k < NV; ++k) {
    const T yk = __shfl_sync(kFull, y * myinv, k);
    const T lk = own && r > k ? L[tri(r, k)] : T(0);
    y = r == k ? yk : fma(-lk, yk, y);
  }
  __syncwarp();
  if (own) x[r] = y;
  __syncwarp();
}

// the backward half: x = L'^-1 y in place (y = L^-1 b, from factor_fwd), column by column
template <class T, int NV, int Tag = 0> __device__ __noinline__ void solve_bwd(const T* L, const T* rinv, T* x, int lane) {
  const int r = lane;
  const bool own = r < NV;
  T y = own ? x[r] : T(0);
  const T myinv = own ? rinv[r] : T(0);
  __syncwarp();
#pragma unroll 4
  for (int k = NV - 1; k >= 0; --k) {
    const T xk = __shfl_sync(kFull, y * myinv, k);
    const T lk = r < k ? L[tri(k, r)] : T(0);
    y = r == k ? xk : fma(-lk, xk, y);
  }
  __syncwarp();
  if (own) x[r] = y;
  __syncwarp();
}
