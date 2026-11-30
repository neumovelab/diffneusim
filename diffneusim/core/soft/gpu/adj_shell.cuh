#pragma once
// D16 adjoint megakernel: the CUDA shell (d5, 2026-11-02; tools/d16_adj_shell/PREREG.md). One launch per control step, one warp per
// world, <<<nw, 32, adj_shell_smem<S>()>>>: every buffer is the caller's, nothing is allocated or read back, the record's counts and
// bits are read on the device, and a world's failures go to flags[w] (CUDA-graph capturable). The per-world body is
// core/soft/adj/shell_adj.h; B's rows / PD reverse enters as the Rows functor (RowsStub until it lands).
#include "../adj/shell_adj.h"
#include "adj_tab.cuh"

namespace js::soft::adj {

template <class S> constexpr size_t adj_shell_smem() { return sizeof(S) * kShellWords; }

// recs: [nw][nsub][L.words]; q_out [nw][36], v_out / wq / wv [nw][35]; out_*: [nw][kNB][3] or nullptr; q_bar / v_bar [nw][35],
// u_bar [nw][29], flags [nw] (written); dbg: [nw][nsub][3][kNV] or nullptr; kd_dof [35] (device); vals: the generated model values
template <class S, class Rows>
__global__ void __launch_bounds__(32, 12) k_adjoint_step(const S* vals, const S* kd_dof, const S* recs, TapeLayout L, int nsub, S h,
                                                         int nw, const S* q_out, const S* v_out, const S* wq, const S* wv,
                                                         const S* out_xpos_bar, const S* out_xrot_bar, const S* out_vb_bar,
                                                         const S* out_wb_bar, Rows rows, S* q_bar, S* v_bar, S* u_bar, uint32_t* flags,
#ifdef D16_G1_COMDR
                                                         S* dbg, long long* cyc, const S* ipo, int ipo_body) {   // COMDR: kpre_kernel's
#else
                                                         S* dbg, long long* cyc) {
#endif
  extern __shared__ __align__(16) unsigned char smem_raw[];
  S* scratch = reinterpret_cast<S*>(smem_raw);
  const int w = blockIdx.x;
  if (w >= nw) return;
  const size_t o3 = static_cast<size_t>(w) * 3 * kNB;
  uint32_t* fl = flags + w;
  if (threadIdx.x == 0) *fl = 0u;
  __syncwarp();
  const S* recs_w = recs + static_cast<size_t>(w) * nsub * L.words;
  const auto rw = rows.bind(w, recs_w, scratch, fl);   // the world's own functor (B's RowsB: records, foot friction, scratch, flag)
  const long long t0 = clock64();
#ifdef D16_G1_COMDR
  GenTab<S> tab{vals};
  tab.set_anchor(ipo_body, ipo + static_cast<size_t>(w) * 3);   // the forward's ipos for this world (adj_tree's replay)
  adj_control_step<S>(tab, recs_w, L, nsub, h, kd_dof, q_out + w * 36, v_out + w * kNV,
#else
  adj_control_step<S>(GenTab<S>{vals}, recs_w, L, nsub, h, kd_dof, q_out + w * 36, v_out + w * kNV,
#endif
                      wq + w * kNV, wv + w * kNV, out_xpos_bar ? out_xpos_bar + o3 : nullptr, out_xrot_bar ? out_xrot_bar + o3 : nullptr,
                      out_vb_bar ? out_vb_bar + o3 : nullptr, out_wb_bar ? out_wb_bar + o3 : nullptr, rw, q_bar + w * kNV,
                      v_bar + w * kNV, u_bar + w * 29, fl, scratch, dbg ? dbg + static_cast<size_t>(w) * nsub * 3 * kNV : nullptr);
  __syncwarp();
  if (cyc && threadIdx.x == 0) cyc[w] = clock64() - t0;
}

}  // namespace js::soft::adj
