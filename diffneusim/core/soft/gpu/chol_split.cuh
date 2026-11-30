#pragma once
// The split factor (2026-11-06; tools/d16_bodies/PHASE_B.md section 4, step B3a), included by chol_rn.cuh inside namespace chol under D16_NV_GT64, after the dense
// routines, with a body's generated split header (core/soft/gpu/generated/split_<tag>.cuh, tools/d16_bodies/gen_split.py) included before. For one world per 32-thread block.
//
// The matrix (M, the Newton matrix H or L_Q) of order NV = NC + NCH CL in the split storage of WORDS values:
//   [0, NTRI_C)                          the core's packed lower triangle, core-local indices (gSplitCore order)
//   NTRI_C + c CW + tri(k, j)            chain c's own lower triangle, chain-local, elimination order (the leaf first)
//   NTRI_C + c CW + CEE + a CL + k       chain c's rows against its core ancestors: ancestor a (gSplitAnc[c][a]), chain dof k
// Vectors in split order: [core NC][chain 0's CL] ... [chain NCH - 1's CL] (split_gather / split_scatter from the global dof order).
// rinv: [core NC][the chains' NCH CL], the reciprocal pivots.
//
// The factor eliminates the chains first, then factors the core's Schur complement with chol_rn's dense factor at NC (the 14x's NV 37 kernel, unchanged). This is the Cholesky
// factor of the matrix in the order [chains; core], exact because no chain is coupled to another or off its core ancestors (gen_split.py asserts it). chol_rn's rule on every
// pivot, in both phases: under mindiag it becomes mindiag and is counted, and its column below is zeroed. That is NOT MuJoCo's rule (mju_cholFactor keeps the column, scaled
// by 1 / sqrt(mindiag): chol_rn.cuh's header); the split follows chol_rn so that the 416 takes whatever is decided for both, and returns the count. Deterministic: fixed
// lanes, each shared word one writer, the Schur updates in the generated order. Every __syncwarp is reached by all 32 lanes.
#if !defined(D16_SPLIT_DEVICE)
#error "D16_NV_GT64 needs the body's generated split header (core/soft/gpu/generated/split_<tag>.cuh) included before chol_rn.cuh"
#endif
namespace SPL = ::d16::split;

__device__ __forceinline__ int split_ld(const int* p) {
#if defined(__CUDA_ARCH__)
  return __ldg(p);   // lane-varying table reads through the read-only path, not __constant__ (constant-tables-with-lane-divergent-index-serialize)
#else
  return *p;
#endif
}
template <class T> __device__ __forceinline__ T* split_chain(T* S, int c) { return S + SPL::NTRI_C + c * SPL::CW; }

// xs[i] = xg[core[i]], xs[NC + c CL + k] = xg[chain[c][k]]; and back
template <class T> __device__ __forceinline__ void split_gather(const T* xg, T* xs, int lane) {
  for (int i = lane; i < SPL::NC; i += 32) xs[i] = xg[split_ld(&SPL::gSplitCore[i])];
  for (int i = lane; i < SPL::NCH * SPL::CL; i += 32) xs[SPL::NC + i] = xg[split_ld(&SPL::gSplitChain[i])];
  __syncwarp();
}
template <class T> __device__ __forceinline__ void split_scatter(const T* xs, T* xg, int lane) {
  for (int i = lane; i < SPL::NC; i += 32) xg[split_ld(&SPL::gSplitCore[i])] = xs[i];
  for (int i = lane; i < SPL::NCH * SPL::CL; i += 32) xg[split_ld(&SPL::gSplitChain[i])] = xs[SPL::NC + i];
  __syncwarp();
}

// the core's right-hand side after the chains' forward: b_c -= L_cE y_E (lanes over core dofs, each chain's updates in the generated order)
template <class T> __device__ __forceinline__ void split_core_rhs(const T* S, T* xs, int lane) {
  for (int i = lane; i < SPL::NC; i += 32) {
    T s = xs[i];
    const int r0 = split_ld(&SPL::gSplitRuOff[i]), r1 = split_ld(&SPL::gSplitRuOff[i + 1]);
    for (int r = r0; r < r1; ++r) {
      const int u = split_ld(&SPL::gSplitRu[r]), c = u >> 8, a = u & 255;
      const T* Lce = split_chain(S, c) + SPL::CEE + a * SPL::CL;
      const T* y = xs + SPL::NC + c * SPL::CL;
#pragma unroll
      for (int k = 0; k < SPL::CL; ++k) s = s - Lce[k] * y[k];
    }
    xs[i] = s;
  }
  __syncwarp();
}

// the chains' forward substitution on a stored factor (lane c owns chain c): y_E = L_EE^-1 b_E in place, then the core's right-hand side
template <class T> __device__ __forceinline__ void split_fwd_chains(const T* S, const T* rinv, T* xs, int lane) {
  if (lane < SPL::NCH) {
    const T* C = split_chain(S, lane);
    T* y = xs + SPL::NC + lane * SPL::CL;
    const T* ri = rinv + SPL::NC + lane * SPL::CL;
#pragma unroll
    for (int k = 0; k < SPL::CL; ++k) {
      T s = y[k];
#pragma unroll
      for (int j = 0; j < k; ++j) s = s - C[tri(k, j)] * y[j];
      y[k] = s * ri[k];
    }
  }
  __syncwarp();
  split_core_rhs<T>(S, xs, lane);
}

// The factor, in place, with the forward solve fused in: on return xs = L^-1 xs (split order); split_solve_bwd finishes. Returns the clamped pivots (uniform).
// col0 / col1: chol_rn's column buffers (32 entries, 16-byte aligned); col0[0 .. NCH) carries each chain's clamped-pivot mask from phase 1a to 1b first.
template <class T>
__device__ __noinline__ int split_factor_fwd(T* S, T* rinv, T* col0, T* col1, T mindiag, int lane, T* xs) {
  static_assert(SPL::NCH <= 32 && SPL::CL <= 8 && SPL::NC > 32 && SPL::NC <= 37, "the split's shape: a chain per lane, the core in chol_rn's dense range");
  int nlow = 0;
  // 1a: each chain's own factor (lane c), left looking, and its part of the forward solve
  if (lane < SPL::NCH) {
    T* C = split_chain(S, lane);
    T* ri = rinv + SPL::NC + lane * SPL::CL;
    T* y = xs + SPL::NC + lane * SPL::CL;
    int mask = 0;
#pragma unroll
    for (int k = 0; k < SPL::CL; ++k) {
      T piv = C[tri(k, k)];
#pragma unroll
      for (int j = 0; j < k; ++j) piv = piv - C[tri(k, j)] * C[tri(k, j)];
      const bool low = piv < mindiag;
      if (low) { piv = mindiag; ++nlow; mask |= 1 << k; }
      T d, inv;
      pivot_inv(piv, d, inv);
      C[tri(k, k)] = d;
      ri[k] = inv;
#pragma unroll
      for (int i = k + 1; i < SPL::CL; ++i) {
        T s = C[tri(i, k)];
#pragma unroll
        for (int j = 0; j < k; ++j) s = s - C[tri(i, j)] * C[tri(k, j)];
        C[tri(i, k)] = low ? T(0) : s * inv;
      }
      T s = y[k];
#pragma unroll
      for (int j = 0; j < k; ++j) s = s - C[tri(k, j)] * y[j];
      y[k] = s * inv;
    }
    col0[lane] = T(mask);
  }
  __syncwarp();
  // 1b: each chain's rows against its core ancestors, L_cE = H_cE L_EE^-T (lanes over (chain, ancestor))
  for (int p = lane; p < SPL::NCH * SPL::NA; p += 32) {
    const int c = p / SPL::NA, a = p - c * SPL::NA;
    T* C = split_chain(S, c);
    T* r = C + SPL::CEE + a * SPL::CL;
    const T* ri = rinv + SPL::NC + c * SPL::CL;
    const int mask = static_cast<int>(col0[c]);
#pragma unroll
    for (int k = 0; k < SPL::CL; ++k) {
      T s = r[k];
#pragma unroll
      for (int j = 0; j < k; ++j) s = s - r[j] * C[tri(k, j)];
      r[k] = ((mask >> k) & 1) ? T(0) : s * ri[k];
    }
  }
  __syncwarp();
  // 1c: the core's Schur complement, S_cc -= L_cE L_cE' per chain, each entry's updates in the generated order (lanes over the core's packed entries)
  for (int e = lane; e < SPL::NTRI_C; e += 32) {
    const int u0 = split_ld(&SPL::gSplitUpdOff[e]), u1 = split_ld(&SPL::gSplitUpdOff[e + 1]);
    if (u0 == u1) continue;
    T s = S[e];
    for (int q = u0; q < u1; ++q) {
      const int u = split_ld(&SPL::gSplitUpd[q]), c = u >> 16, ai = (u >> 8) & 255, aj = u & 255;
      const T* Lc = split_chain(S, c) + SPL::CEE;
#pragma unroll
      for (int k = 0; k < SPL::CL; ++k) s = s - Lc[ai * SPL::CL + k] * Lc[aj * SPL::CL + k];
    }
    S[e] = s;
  }
  // 1d (no barrier: 1c writes only the core's triangle, 1d only the core's right-hand side; both read 1a's and 1b's results)
  split_core_rhs<T>(S, xs, lane);
  // the chains' clamped count, uniform across the warp
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) nlow += __shfl_xor_sync(kFull, nlow, o);
  // 2: the core, chol_rn's dense factor with its forward solve (col0 / col1 are its buffers again)
  return nlow + factor_fwd<T, SPL::NC>(S, rinv, col0, col1, mindiag, lane, xs);
}

// x = L^-T xs in place (split order), after split_factor_fwd or split_solve_fwd: the core first, then each chain (lane c), back to front
template <class T, int Tag = 0> __device__ __noinline__ void split_solve_bwd(const T* S, const T* rinv, T* xs, int lane) {
  solve_bwd<T, SPL::NC, Tag>(S, rinv, xs, lane);
  if (lane < SPL::NCH) {
    const T* C = split_chain(S, lane);
    const T* ri = rinv + SPL::NC + lane * SPL::CL;
    T* x = xs + SPL::NC + lane * SPL::CL;
    T t[SPL::CL];
#pragma unroll
    for (int k = 0; k < SPL::CL; ++k) {
      T s = x[k];
#pragma unroll
      for (int a = 0; a < SPL::NA; ++a) s = s - C[SPL::CEE + a * SPL::CL + k] * xs[split_ld(&SPL::gSplitAnc[lane * SPL::NA + a])];
      t[k] = s;
    }
#pragma unroll
    for (int k = SPL::CL - 1; k >= 0; --k) {
      T s = t[k];
#pragma unroll
      for (int i = k + 1; i < SPL::CL; ++i) s = s - C[tri(i, k)] * x[i];
      x[k] = s * ri[k];
    }
  }
  __syncwarp();
}

// xs = L^-1 xs on a stored factor (split order)
template <class T, int Tag = 0> __device__ __noinline__ void split_solve_fwd(const T* S, const T* rinv, T* xs, int lane) {
  split_fwd_chains<T>(S, rinv, xs, lane);
  solve_fwd<T, SPL::NC, Tag>(S, rinv, xs, lane);
}

// the reciprocal pivots of a factor stored elsewhere (the adjoint's L_H)
template <class T> __device__ __forceinline__ void split_set_rinv(const T* S, T* rinv, int lane) {
  for (int i = lane; i < SPL::NCH * SPL::CL; i += 32) {
    const int c = i / SPL::CL, k = i - c * SPL::CL;
    rinv[SPL::NC + i] = T(1) / S[SPL::NTRI_C + c * SPL::CW + tri(k, k)];
  }
  set_rinv<T, SPL::NC>(S, rinv, lane);
}
