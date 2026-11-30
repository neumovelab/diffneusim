#pragma once
// D16 adjoint megakernel, the CUDA shell's per-world body (d5, 2026-11-02; tools/d16_adj_shell/PREREG.md): the VJP of one control
// step from its packed tape records (core/soft/tape.h), B's Chain.vjp (tools/d16_adj/vjp_chain.py) steps 1-4 per substep in
// reverse, with B's row / PD reverse as the Rows functor (stub until it lands) and adj_tree for the RNE / pose terms; the output
// pull-back (out_adj.h) once per control step. Host-emulable phases (ADJ_LANES), deterministic, no allocation, every buffer the
// caller's (CUDA-graph capturable); failures OR-ed into *flag.
#include <cstdint>

#include "../tape.h"
#if defined(__CUDACC__)
#include "../gpu/chol_rn.cuh"
#endif
#include "out_adj.h"
#include "tree_adj.h"

namespace js::soft::adj {

constexpr uint32_t kShellBadRecord = 1u << 0;   // a record carries kTapeOverflow (its content is not valid)
constexpr int kNV = 35;                        // the G1's nv (the solves' and vectors' size)

// shell scratch words (S): the adj_tree / output scratch, the poses buffer, then the vectors
constexpr int kShVec = 14;   // qb vb ub aadvb y asb lam work z acc2 rinv | staged: v q a* (36 words each)
// + the pose cotangents (2 x 3 kNB). The record's POSE block is read in place: adj_tree reads it only in its two parallel phases
// (the pre-pass and the off-chain inertia), never on the level chain, so staging it would cost residency for nothing (the
// 8.3 KB staged build ran at 10 blocks / SM and was 5% slower, 143150ef).
constexpr int kShellWords = kSlotT * kNB + kShVec * 36 + 2 * 3 * kNB;
static_assert(kSlotT * kNB >= kNV * (kNV + 1) / 2, "a staged factor must fit in adj_tree's scratch");

// The rows functor's interface: ADDS its q_bar, v_bar, u_bar and the pose cotangents (xpos_bar, xrot_bar nb x 3) of substep s.
// The kernel binds it per world: rows.bind(w, the world's records, the shell scratch, the world's flag word) returns the functor
// adj_control_step calls (B's RowsBFactory binds the records, foot friction, scratch and flag). Scratch lifetime: B's RowsB
// uses the first kRowsScratch (1,088) words of the shell scratch, adj_tree's slot area. In a substep that area holds the
// staged L_Q, then L_H (steps 3-4, dead once each solve returns), RowsB's data (step 5, dead when it returns), then adj_tree's
// slots; the staged q / v / a*, y, lambda, a* - a_adv and the pose cotangents live in the vector region after it.
struct RowsStub {
  template <class S> DN_HOST_DEVICE void operator()(int, const S*, const S*, const S*, const S*, S*, S*, S*, S*, S*) const {}
  template <class S> DN_HOST_DEVICE RowsStub bind(int, const S*, S*, uint32_t*) const { return *this; }
};

// G-S2's functor: B's rows reverse outputs injected per substep (data: nsub x kInjWords, [q_bar 35 | v_bar 35 | u_bar 29 |
// xpos_bar 96 | xrot_bar 96]), ADDED as B's device function will add them. A test functor; never in a production build.
constexpr int kInjWords = 35 + 35 + 29 + 96 + 96;
template <class S> struct RowsInj {
  const S* data;
  DN_HOST_DEVICE RowsInj bind(int, const S*, S*, uint32_t*) const { return *this; }
  DN_HOST_DEVICE void operator()(int s, const S*, const S*, const S*, const S*, S* qb, S* vb, S* ub, S* xpb, S* xrb) const {
    const S* d = data + static_cast<size_t>(s) * kInjWords;
    ADJ_LANES(lane) {
      for (int i = lane; i < 35; i += 32) { qb[i] = qb[i] + d[i]; vb[i] = vb[i] + d[35 + i]; }
      for (int i = lane; i < 29; i += 32) ub[i] = ub[i] + d[70 + i];
      for (int i = lane; i < 96; i += 32) { xpb[i] = xpb[i] + d[99 + i]; xrb[i] = xrb[i] + d[195 + i]; }
    }
  }
};

// x = (L L')^-1 b on the packed lower TRI(i, j) = L[i (i + 1) / 2 + j], one phase per column (each lane derives the pivot
// quotient itself, so no phase reads a word written in the same phase). A placeholder for the latency-optimized solve.
template <class S, class T>
DN_HOST_DEVICE inline void tri_solve(const T* L, const S* b, S* work, S* z, S* x) {
  ADJ_LANES(lane) {
    for (int i = lane; i < kNV; i += 32) work[i] = b[i];
  }
  for (int j = 0; j < kNV; ++j) {   // forward: L z = b
    ADJ_LANES(lane) {
      const S zj = work[j] / S(L[j * (j + 1) / 2 + j]);
      for (int i = lane; i < kNV; i += 32) {
        if (i > j) work[i] = work[i] - S(L[i * (i + 1) / 2 + j]) * zj;
        else if (i == j) z[j] = zj;
      }
    }
  }
  for (int j = kNV - 1; j >= 0; --j) {   // backward: L' x = z
    ADJ_LANES(lane) {
      const S xj = z[j] / S(L[j * (j + 1) / 2 + j]);
      for (int i = lane; i < kNV; i += 32) {
        if (i < j) z[i] = z[i] - S(L[j * (j + 1) / 2 + i]) * xj;
        else if (i == j) x[j] = xj;
      }
    }
  }
}

// x = (L L')^-1 b with the factor staged in shared memory: on the device the solve (chol_rn.cuh, d6ee775c: reciprocal
// pivots, both halves column by column; the review's choice for the adjoint's L_H and, until the tree-sparse header lands, L_Q);
// on the host the placeholder column solve (the host gate's arithmetic). rinv: kNV words of scratch.
template <class S>
DN_HOST_DEVICE inline void staged_solve(const S* Ls, const S* b, S* work, S* z, S* x, S* rinv) {
#if defined(__CUDA_ARCH__)
  (void)work; (void)z;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  for (int i = lane; i < kNV; i += 32) x[i] = b[i];
  js::soft::gpu::chol::set_rinv<S, kNV>(Ls, rinv, lane);
  // both halves column by column (engine C, 2026-11-02, tools/d16_adj/COLSOLVE.md): one shuffle and one row load per column,
  // in place of the 8-row blocks with their diagonal block on every lane (the v3j in k_post: -5.0%)
  // Tag 1: the adjoint's own instantiation, so k_post's solves are compiled for k_post alone (binding v10b)
  js::soft::gpu::chol::solve_fwd<S, kNV, 1>(Ls, rinv, x, lane);
  js::soft::gpu::chol::solve_bwd<S, kNV, 1>(Ls, rinv, x, lane);
#else
  (void)rinv;
  tri_solve(Ls, b, work, z, x);
#endif
}

// copies a packed factor (ntri words) into shared memory, lane strided
template <class S> DN_HOST_DEVICE inline void stage_tri(const S* src, int ntri, S* dst) {
  ADJ_LANES(lane) {
    for (int k = lane; k < ntri; k += 32) dst[k] = src[k];
  }
}

// One control step's VJP for one world.
//   rec: the nsub records of the control step, record s at rec + s * L.words (T = the record's word, the same as S here)
//   kd_dof: kd on each actuated dof (0 elsewhere); h: the timestep
//   q_out, v_out: (q_{t+1}, v_{t+1}); wq (tangent 35), wv: their cotangents; out_*: the output frames' cotangents (nb x 3 each,
//   nullptr for none); q_bar, v_bar, u_bar: written (not added); dbg: nsub x 3 x kNV (y, a*_bar, lambda) or nullptr
// ADJ_SECT (engine B's L5 section timers, a profiling build only; compiled out by default): lane 0 stamps clock64 into
// g_adj_sect[(world x nsub_max + substep) x kSectStamps + k] at the substep's section boundaries (k 0-5 here, 6-11 inside RowsB).
constexpr int kSectStamps = 16, kSectNsubMax = 4;
#if defined(ADJ_SECT) && defined(__CUDACC__)
__device__ long long* g_adj_sect;   // declared in both nvcc passes (the host sets it with cudaMemcpyToSymbol)
#endif
#if defined(ADJ_SECT) && defined(__CUDA_ARCH__)
#define ADJ_STAMP(s, k) do { if ((threadIdx.x & 31u) == 0 && g_adj_sect) \
    g_adj_sect[(static_cast<size_t>(blockIdx.x) * kSectNsubMax + (s)) * kSectStamps + (k)] = clock64(); } while (0)
#else
#define ADJ_STAMP(s, k) do {} while (0)
#endif

template <class S, class Tab, class Rows>
DN_HOST_DEVICE void adj_control_step(const Tab& B, const S* rec, const TapeLayout& L, int nsub, S h, const S* kd_dof,
                                           const S* q_out, const S* v_out, const S* wq, const S* wv, const S* out_xpos_bar,
                                           const S* out_xrot_bar, const S* out_vb_bar, const S* out_wb_bar, const Rows& rows,
                                           S* q_bar, S* v_bar, S* u_bar, uint32_t* flag, S* scratch, S* dbg = nullptr) {
  S* tree_scr = scratch;
  S* vec = scratch + kSlotT * kNB;
  S *qb = vec, *vb = vec + 36, *ub = vec + 72, *aadvb = vec + 108, *y = vec + 144, *asb = vec + 180, *lam = vec + 216,
    *work = vec + 252, *z = vec + 288, *acc2 = vec + 324, *sp0 = vec + 360, *sv = vec + 396, *sq = vec + 432, *sast = vec + 468;
  S* xpb = vec + kShVec * 36;
  S* xrb = xpb + 3 * kNB;
  // the review's rule (12:0x): no dependent global load on the chain. Every per-world vector the level sweeps read is staged in
  // shared memory once, coalesced: the record's q, v, a* and POSE block per substep, (q_{t+1}, v_{t+1}) for the output pull-back
  ADJ_LANES(lane) {
    for (int i = lane; i < kNV; i += 32) { qb[i] = wq[i]; vb[i] = wv[i]; }
    for (int i = lane; i < 36; i += 32) ub[i] = S(0);
  }
  // 0. the output frames' pull-back at (q_{t+1}, v_{t+1})
  if (out_xpos_bar || out_xrot_bar || out_vb_bar || out_wb_bar) {
    ADJ_LANES(lane) {
      for (int i = lane; i < 36; i += 32) sq[i] = q_out[i];
      for (int i = lane; i < kNV; i += 32) sv[i] = v_out[i];
    }
    adj_out_pullback<S, 0>(B, sq, sv, out_xpos_bar, out_xrot_bar, out_vb_bar, out_wb_bar, qb, vb, tree_scr);
  }
  for (int s = nsub - 1; s >= 0; --s) {
    const S* r = rec + static_cast<size_t>(s) * L.words;
    const uint32_t fl = tape_get_u(r, L.flags);
    // a record with kTapeOverflow is not valid (l3.cuh tape_overflow writes only hdr and flags) and the forward HELD the state over
    // that substep (l3.cuh solve: q1 = q, v1 = v), so its VJP is the identity: q_bar and v_bar pass through, u_bar gets nothing. fl is
    // the same word on every lane, so the skip is warp-uniform (outside any ADJ_LANES block: every lane continues together)
    if (fl & kTapeOverflow) {
      ADJ_LANES(lane) {
        if (lane == 0) *flag = *flag | kShellBadRecord;
      }
      continue;
    }
    const S* aadv = r + L.qadv;
    const bool posed = L.npose == kNB;
    ADJ_LANES(lane) {
      for (int i = lane; i < 36; i += 32) sq[i] = r[L.qpos + i];
      for (int i = lane; i < kNV; i += 32) { sv[i] = r[L.qvel + i]; sast[i] = r[L.qacc + i]; }
    }
    const S *q = sq, *v = sv, *astar = sast;
    ADJ_STAMP(s, 0);
    // 1. positions (the free root: dofs 0-2 translation, 3-5 rotation; a hinge dof d at qpos d + 1) and 2. velocities
    ADJ_LANES(lane) {
      if (lane == 3) {   // the root rotation: q' = q (x) Exp(phi), phi = h w', w' = v + h a_adv (body frame)
        S phi[3], t2 = S(0);
        for (int k = 0; k < 3; ++k) { phi[k] = h * (v[3 + k] + h * aadv[3 + k]); t2 = t2 + phi[k] * phi[k]; }
        using so3::js_sqrt; using so3::js_sin; using so3::js_cos;
        const S th = js_sqrt(t2);
        S c1, c2, d1, d2;   // Exp = I + c1 K + c2 K^2 ; Jr = I - d1 K + d2 K^2 (K = [phi]x)
        if (th < S(1e-8)) { c1 = S(1); c2 = S(0.5); d1 = S(0.5); d2 = S(1) / S(6); }
        else {
          const S sn = js_sin(th), cs = js_cos(th);
          c1 = sn / th; c2 = (S(1) - cs) / t2; d1 = (S(1) - cs) / t2; d2 = (th - sn) / (t2 * th);
        }
        const S g[3] = {qb[3], qb[4], qb[5]};
        S Kg[3], KKg[3];
        cross3(phi, g, Kg); cross3(phi, Kg, KKg);
        // Exp(phi) g -> q_bar rotation; h Jr(phi)' g = h (I + d1 K + d2 K^2) g (K' = -K) -> v_bar rotation
        for (int k = 0; k < 3; ++k) {
          qb[3 + k] = g[k] + c1 * Kg[k] + c2 * KKg[k];
          vb[3 + k] = vb[3 + k] + h * (g[k] + d1 * Kg[k] + d2 * KKg[k]);
        }
      }
      for (int i = lane; i < kNV; i += 32) {
        if (i < 3 || i >= 6) vb[i] = vb[i] + h * qb[i];   // translation and hinges: q' = q + h v'
      }
    }
    ADJ_LANES(lane) {
      for (int i = lane; i < kNV; i += 32) aadvb[i] = h * vb[i];   // v' = v + h a_adv (v_bar passes through)
    }
    // 3. y = Q^-1 a_adv_bar (L_Q); a*_bar = M y = a_adv_bar - h kd (.) y on the unclamped actuated dofs. Each factor is staged in
    // shared memory once (coalesced) in adj_tree's scratch, free until step 5: the solve's phases then read shared, not the record
    ADJ_STAMP(s, 1);
    stage_tri(r + L.LQ, L.ntri, tree_scr);
    staged_solve(tree_scr, aadvb, work, z, y, sp0);
    ADJ_LANES(lane) {
      for (int i = lane; i < kNV; i += 32) {
        const bool clamped = (tape_get_u(r, L.clamp + (i >> 5)) >> (i & 31)) & 1u;
        asb[i] = clamped ? aadvb[i] : aadvb[i] - h * kd_dof[i] * y[i];
        acc2[i] = astar[i] - aadv[i];
      }
    }
    // 4. lambda = H^-1 a*_bar (L_H)
    ADJ_STAMP(s, 2);
    stage_tri(r + L.LH, L.ntri, tree_scr);
    staged_solve(tree_scr, asb, work, z, lam, sp0);
    if (dbg) {
      ADJ_LANES(lane) {
        for (int i = lane; i < kNV; i += 32) {
          dbg[(s * 3 + 0) * kNV + i] = y[i]; dbg[(s * 3 + 1) * kNV + i] = asb[i]; dbg[(s * 3 + 2) * kNV + i] = lam[i];
        }
      }
    }
    // 5. theta: B's rows / PD reverse (adds, with the pose cotangents), then the RNE / pose sweep
    ADJ_LANES(lane) {
      for (int i = lane; i < 3 * kNB; i += 32) { xpb[i] = S(0); xrb[i] = S(0); }
    }
    ADJ_STAMP(s, 3);
    rows(s, q, v, lam, astar, qb, vb, ub, xpb, xrb);
    ADJ_STAMP(s, 4);
    const S* pose = posed ? r + L.pose : nullptr;
    adj_tree<S>(B, q, v, astar, acc2, lam, S(-1), y, S(1), xpb, xrb, qb, vb, tree_scr, nullptr, pose);
    ADJ_STAMP(s, 5);
  }
  ADJ_LANES(lane) {
    for (int i = lane; i < kNV; i += 32) { q_bar[i] = qb[i]; v_bar[i] = vb[i]; }
    for (int i = lane; i < 29; i += 32) u_bar[i] = ub[i];
  }
}

}  // namespace js::soft::adj
