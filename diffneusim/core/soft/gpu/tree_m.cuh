#pragma once
// D16 (2026-11-02): the tree-sparse factor and solve of a matrix with M's sparsity (tools/d16/TREE_M_PREDICTION.md).
// A shared header: kernel P's qacc_smooth; k_post's lazy chol(M) and L_Q = M + h kd (diagonal kd: the same sparsity); d5's
// adjoint shell; the sparse L_Q tape item. (the chol_rn.cuh solves the DENSE H = M + J' D J.)
//
// Storage: packed sparse rows. Row i holds its ancestor-or-self dofs ascending (the generated header's kAnc / kNAnc), the
// diagonal last, at kRowOff[i] (NNZ words in all). A dof's ancestors form one chain, so the ancestor at position p has depth p
// and entry (x, y), y an ancestor-or-self of x, sits at kRowOff[x] + depth(y).
// The factor (in place): M = L' D L, MuJoCo's mj_factorM, leaves first, so there is no fill-in. Afterwards the diagonal holds
// D and an off-diagonal entry holds L[k][i] (L unit lower; i an ancestor of k); invD holds 1 / D. The eliminations of one
// height level (kHLev / kHOff: <= 4 dofs, independent branches) run together:
//   A  the updates M[x][y] -= sum_k M[k][x] M[k][y] / D_k over the level's eliminated k (x, y proper ancestors of k), from
//      the generated items (kItems / kItemOff / kItemRows: u32 = slot (k, x) | slot (k, y) << 9 | k's index in the level
//      << 18 | flush << 20 | valid << 21 | target slot << 22). Each target is owned by one lane, which sums its contributors
//      in increasing k: a fixed order, no atomics.
//   B  the level's multipliers M[k][i] *= 1 / D_k; and the next level's reciprocal pivots
// The solve x = M^-1 b (in place in x): L' z = b leaves first (the same ordered sums into the ancestors), z / D, then
// L x = w root first (by depth).
//
// Step 5b (TREE_M_PREDICTION.md): specialized at compile time. Every level loop is unrolled through templates and every
// table entry on the chain is a constexpr (an immediate), so no index table is read at run time on the chain; only the
// per-lane update items (one u32 per item row) and the lane's own row offset / ancestor mask are loaded, off the chain.
// The rounded operations, their operands and their order are step 5's (16010b84), so the results are bit-identical.
//   factor  pivots: every lane computes the level's <= 4 reciprocals itself; A reads all its sources before its first write
//           (sources: rows of the level's dofs; targets: rows of their strict ancestors); one __syncwarp per level
//   solve   forward by height and back by depth with the values moved by __shfl_sync (no shared memory on the chain)
// Lane-parallel inside one warp (one world); every write has one owner. The model header must be included first and its
// namespace named by D16_MODEL_NS; fk_rn.cuh provides the rn_* helpers.
#include <cstdint>
#include <type_traits>

#include "fk_rn.cuh"

#ifndef D16_MODEL_NS
#error "include the generated model header and define D16_MODEL_NS before tree_m.cuh"
#endif

// 0 (variant A): every update item loaded at the factor's entry (64 registers for the G1); 1 (variant B): each level's items
// one level ahead (fewer registers)
#ifndef D16_TREE_ITEMS_AHEAD
#define D16_TREE_ITEMS_AHEAD 0
#endif

namespace d16 {
namespace tree {
namespace TM = D16_MODEL_NS;

// ---- compile-time views of the generated tables ----
// nvcc: an element of a namespace-scope constexpr array may be used in device code inside a constexpr __host__ __device__
// function whose call is a constant expression. Every call below initializes a constexpr variable (or a static_assert).
namespace ct {
__host__ __device__ constexpr int hoff(int h) { return TM::kHOff[h]; }
__host__ __device__ constexpr int hlev(int i) { return TM::kHLev[i]; }
__host__ __device__ constexpr int nk(int h) { return TM::kHOff[h + 1] - TM::kHOff[h]; }
__host__ __device__ constexpr int nanc(int k) { return TM::kNAnc[k]; }
__host__ __device__ constexpr int rowoff(int k) { return TM::kRowOff[k]; }
__host__ __device__ constexpr int diag(int k) { return TM::kRowOff[k] + TM::kNAnc[k] - 1; }
__host__ __device__ constexpr unsigned long long panc(int k) { return TM::kAncMask[k] & ~(1ull << k); }   // proper ancestors
__host__ __device__ constexpr int itemrows(int h) { return TM::kItemRows[h]; }
__host__ __device__ constexpr int rowsum(int h) {   // item rows before level h
  int s = 0;
  for (int i = 0; i < h; ++i) s += TM::kItemRows[i];
  return s;
}
// the tree facts the unrolled code relies on
__host__ __device__ constexpr bool rows_are_chains() {
  for (int k = 0; k < TM::NV; ++k) {
    if (TM::kDofDepth[k] != TM::kNAnc[k] - 1 || TM::kAnc[TM::MAXA * k + TM::kNAnc[k] - 1] != k) return false;
    for (int p = 0; p < TM::kNAnc[k]; ++p) {
      const int a = TM::kAnc[TM::MAXA * k + p];
      if (a < 0 || TM::kDofDepth[a] != p || !((TM::kAncMask[k] >> a) & 1ull)) return false;
      if (p > 0 && a <= TM::kAnc[TM::MAXA * k + p - 1]) return false;
    }
  }
  return true;
}
__host__ __device__ constexpr bool levels_fit() {
  for (int h = 0; h < TM::NH; ++h) {
    if (nk(h) < 1 || nk(h) > 4 || TM::kItemOff[h] != 32 * rowsum(h)) return false;
    for (int i = TM::kHOff[h]; i < TM::kHOff[h + 1]; ++i)   // a level's dofs: no one an ancestor of another
      for (int i2 = TM::kHOff[h]; i2 < TM::kHOff[h + 1]; ++i2)
        if (i != i2 && ((TM::kAncMask[TM::kHLev[i]] >> TM::kHLev[i2]) & 1ull)) return false;
  }
  return TM::kHOff[TM::NH] == TM::NV;
}
}  // namespace ct
static_assert(32 < TM::NV && TM::NV <= 64, "tree_m: every lane owns dof lane, lanes < NV - 32 also dof lane + 32");
static_assert(ct::rows_are_chains(), "tree_m: a row must list its ancestor chain ascending, position p at depth p");
static_assert(ct::levels_fit(), "tree_m: <= 4 independent dofs per height level, items contiguous by level");
static_assert(TM::NNZ < 512, "tree_m: 9-bit slots");

constexpr int NIR = ct::rowsum(TM::NH);   // item rows in all (64 for the G1)

// a compile-time loop: f(std::integral_constant<int, I>) for I = B .. E - 1
template <int I, int E, class F> __device__ __forceinline__ void sfor(F&& f) {
  if constexpr (I < E) {
    f(std::integral_constant<int, I>{});
    sfor<I + 1, E>(f);
  }
}

// level H's items into wi (rows rowsum(H) .. + itemrows(H) - 1)
template <int H> __device__ __forceinline__ void load_items(uint32_t (&wi)[NIR > 0 ? NIR : 1], int lane) {
  constexpr int r0 = ct::rowsum(H), nr = ct::itemrows(H);
#pragma unroll
  for (int m = 0; m < nr; ++m) wi[r0 + m] = __ldg(&TM::dItems[32 * (r0 + m) + lane]);
}

// 1 / D_k for level H's dofs, in every lane (il[kk], kk the dof's index in the level); lane kk also stores it in invD
template <class T, int H> __device__ __forceinline__ void pivots(const T* Msp, T* invD, int lane, T (&il)[4]) {
  constexpr int h0 = ct::hoff(H), n = ct::nk(H);
  sfor<0, 4>([&](auto kc) {
    constexpr int kk = decltype(kc)::value;
    if constexpr (kk < n) {
      constexpr int k = ct::hlev(h0 + kk), dg = ct::diag(k);
      il[kk] = rn_div(T(1), Msp[dg]);
      if (lane == kk) invD[k] = il[kk];
    } else {
      il[kk] = T(0);
    }
  });
}

// the factor, in place on Msp [NNZ]; invD [NV]: the reciprocal pivots (for the solve). invL: the scratch step 5 used, no
// longer touched (kept so the signature is stable). The caller has synced Msp; the factor ends with a __syncwarp.
template <class T> __device__ __forceinline__ void factor(T* Msp, T* invD, T* invL, int lane) {
  (void)invL;
  uint32_t wi[NIR > 0 ? NIR : 1];
#if D16_TREE_ITEMS_AHEAD
  load_items<0>(wi, lane);
#else
  sfor<0, TM::NH>([&](auto hc) { load_items<decltype(hc)::value>(wi, lane); });
#endif
  T il[4];
  pivots<T, 0>(Msp, invD, lane, il);
  sfor<0, TM::NH>([&](auto hc) {
    constexpr int H = decltype(hc)::value, h0 = ct::hoff(H), n = ct::nk(H), r0 = ct::rowsum(H), nr = ct::itemrows(H);
#if D16_TREE_ITEMS_AHEAD
    if constexpr (H + 1 < TM::NH) load_items<H + 1>(wi, lane);
#endif
    // A: the level's updates. All reads first: the sources are rows of level H's dofs and each target is read only by its
    // owner lane before its one flush, so nothing read here is written in this level.
    if constexpr (nr > 0) {
      T p[nr], pt[nr];
#pragma unroll
      for (int m = 0; m < nr; ++m) {
        const uint32_t w = wi[r0 + m];
        p[m] = RMUL(Msp[w & 511u], Msp[(w >> 9) & 511u]);
        pt[m] = Msp[w >> 22];   // the target (every item carries its slot; an empty item reads slot 0, unused)
      }
      T acc = T(0);
#pragma unroll
      for (int m = 0; m < nr; ++m) {
        const uint32_t w = wi[r0 + m];
        if (w & (1u << 21)) {
          const uint32_t kk = (w >> 18) & 3u;
          const T ik = kk == 0u ? il[0] : kk == 1u ? il[1] : kk == 2u ? il[2] : il[3];
          acc = RFMA(p[m], ik, acc);
          if (w & (1u << 20)) {
            Msp[w >> 22] = RSUB(pt[m], acc);
            acc = T(0);
          }
        }
      }
    }
    __syncwarp();
    // B: the level's multipliers (rows of level H: no reader until the solve), and the next level's pivots (their diagonals
    // are final after A and the sync; level H + 1's A writes neither)
    sfor<0, n>([&](auto kc) {
      constexpr int kk = decltype(kc)::value, k = ct::hlev(h0 + kk), na = ct::nanc(k) - 1, ro = ct::rowoff(k);
      if (lane < na) Msp[ro + lane] = RMUL(Msp[ro + lane], il[kk]);
    });
    if constexpr (H + 1 < TM::NH) pivots<T, H + 1>(Msp, invD, lane, il);
  });
  __syncwarp();
}

// x = M^-1 x for the factored Lsp (factor() above); lane l owns x[l] and x[l + 32]
template <class T> __device__ __forceinline__ void solve(const T* Lsp, const T* invD, T* x, int lane) {
  constexpr unsigned FULL = 0xffffffffu;
  const int j0 = lane, j1 = lane + 32;
  const bool has1 = j1 < TM::NV;
  const int j1c = has1 ? j1 : j0;
  // the lane's own rows, for the back sweep: issued now, first used after the forward sweep
  const unsigned long long am0 = __ldg(&TM::dAncMask[j0]) & ~(1ull << j0);
  const unsigned long long am1 = has1 ? __ldg(&TM::dAncMask[j1c]) & ~(1ull << j1c) : 0ull;
  const int ro0 = __ldg(&TM::dRowOff[j0]), ro1 = __ldg(&TM::dRowOff[j1c]);
  T x0 = x[j0], x1 = has1 ? x[j1] : T(0);
  // L' z = b, leaves first: z_j -= sum over the level's k (j a proper ancestor of k) of L[k][j] z_k, k increasing. z_k is
  // final at its level (all its descendants are lower) and comes from its owner lane by shuffle.
  sfor<0, TM::NH>([&](auto hc) {
    constexpr int H = decltype(hc)::value, h0 = ct::hoff(H), n = ct::nk(H);
    T a0 = T(0), a1 = T(0);
    bool any0 = false, any1 = false;
    sfor<0, n>([&](auto kc) {
      constexpr int k = ct::hlev(h0 + decltype(kc)::value), ro = ct::rowoff(k);
      constexpr unsigned long long pm = ct::panc(k);
      const T zk = __shfl_sync(FULL, k < 32 ? x0 : x1, k & 31);
      if ((pm >> j0) & 1ull) {
        a0 = RFMA(Lsp[ro + __popcll(pm & ((1ull << j0) - 1ull))], zk, a0);
        any0 = true;
      }
      if (has1 && ((pm >> j1) & 1ull)) {
        a1 = RFMA(Lsp[ro + __popcll(pm & ((1ull << j1) - 1ull))], zk, a1);
        any1 = true;
      }
    });
    if (any0) x0 = RSUB(x0, a0);
    if (any1) x1 = RSUB(x1, a1);
  });
  // w = z / D
  x0 = RMUL(x0, invD[j0]);
  if (has1) x1 = RMUL(x1, invD[j1]);
  // L x = w, root first: x_k -= sum over k's proper ancestors a (increasing = by depth) of L[k][a] x_a. At depth d the dofs
  // of depth d finish, then every deeper lane adds its depth-d ancestor's term (that ancestor's x by shuffle; L[k][a] at
  // the row's position d).
  const int d0 = __popcll(am0), d1 = has1 ? __popcll(am1) : -1;
  unsigned long long m0 = am0, m1 = am1;
  T b0 = T(0), b1 = T(0);
  sfor<0, TM::MAXDEP + 1>([&](auto dc) {
    constexpr int d = decltype(dc)::value;
    if constexpr (d > 0) {
      if (d0 == d) x0 = RSUB(x0, b0);
      if (d1 == d) x1 = RSUB(x1, b1);
    }
    if constexpr (d < TM::MAXDEP) {
      const int a0 = __ffsll(static_cast<long long>(m0)) - 1, a1 = __ffsll(static_cast<long long>(m1)) - 1;
      const int s0 = (d0 > d ? a0 : 0) & 31, s1 = (d1 > d ? a1 : 0) & 31;
      const T v00 = __shfl_sync(FULL, x0, s0), v01 = __shfl_sync(FULL, x1, s0);
      const T v10 = __shfl_sync(FULL, x0, s1), v11 = __shfl_sync(FULL, x1, s1);
      if (d0 > d) {
        b0 = RFMA(Lsp[ro0 + d], a0 < 32 ? v00 : v01, b0);
        m0 &= m0 - 1ull;
      }
      if (d1 > d) {
        b1 = RFMA(Lsp[ro1 + d], a1 < 32 ? v10 : v11, b1);
        m1 &= m1 - 1ull;
      }
    }
  });
  x[j0] = x0;
  if (has1) x[j1] = x1;
  __syncwarp();
}

}  // namespace tree
}  // namespace d16
