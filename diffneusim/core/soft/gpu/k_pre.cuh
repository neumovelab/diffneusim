#pragma once
// D16 k_pre (2026-11-02): the first kernel of a substep in NablaEngine's split (k_pre -> hand -> k_post).
// One world per 32-thread block:
//   1. p_world (core/soft/gpu/kernel_p.cuh): the smooth dynamics. It writes the hand's smooth block (M unfactored,
//      qfrc_smooth, qacc_smooth, the clamp mask) and leaves the poses, dof axes and qvel in shared memory (SharedP's live
//      block);
//   2. L2 v2 (core/soft/gpu/l2v2.cuh): collision and rows from that live block into the hand's counts, contact and row
//      blocks, and the world's nefc into a dense array (k_post's row-count dispatch);
//   3. (when given) the tape's POSE block: the bodies' frames at the substep's input q, from the live block (tape.h).
// Shared memory: L2's geometry (L2Geo) and its contact table (L2Keep) lie over p_world's scratch, which is dead when p_world
// returns; the live block stays below them.
// The model header (tools/d16/l1_gen.py) and D16_MODEL_NS must come before this file, as for kernel_p.cuh.
#include <cstddef>

#include "kernel_p.cuh"
#include "l2v2.cuh"

namespace js::soft::gpu {

template <class T, int NG, int NP, int NC> struct KPreShared {
  // the live block's end, rounded to 16 bytes: everything above it in SharedP is p_world's scratch
  static constexpr size_t kLive = (offsetof(d16::kp::SharedP<T>, qpos) + 15) / 16 * 16;
  struct Over {
    unsigned char live[kLive];
    L2Geo<T, NG, NP, NC> g;
    L2Keep<NC> k;
  };
  union {
    d16::kp::SharedP<T> p;
    Over o;
  };
};

// One world's k_pre. V: the model's values (p_world's table); m2: L2's model tables; h: the hand's layout (h.nc == NC,
// h.nr == NR); rec: this world's hand record; pose: this world's tape POSE block (xpos [NB][3] then xquat [NB][4]) or null.
// E: the external-force policy (kernel_p.cuh's NoTauExt, the default and the G1's, or TauExt<T> with this world's tau_ext).
template <class T, int NG, int NP, int NC, int NR, class E = d16::kp::NoTauExt>
__device__ void k_pre_world(KPreShared<T, NG, NP, NC>& sh, const T* __restrict__ V, const L2Tab<T>& m2, const HandLayout& h,
                            const T* __restrict__ qpos, const T* __restrict__ qvel, const T* __restrict__ ctrl, T fric, T* rec,
                            int* nefc_out, T* pose, int lane, long long* tmr_p, long long* tmr_l2, const E& ext = E{}) {
  using namespace d16::kp;
  p_world<T, E>(sh.p, V, qpos, qvel, ctrl, lane, rec, tmr_p, ext);
  __syncwarp();
  if (pose) {   // the frames L2 is about to use, for the tape (coalesced: the live block's poses are contiguous)
    for (int k = lane; k < 3 * NB; k += 32) pose[k] = (&sh.p.xpos[0][0])[k];
    for (int k = lane; k < 4 * NB; k += 32) pose[3 * NB + k] = (&sh.p.xquat[0][0])[k];
  }
  const L2In<T> in{&sh.p.xpos[0][0], &sh.p.xquat[0][0], &sh.p.dofax[0][0], qpos, sh.p.qvel};
  l2v2_world<T, NG, NP, NC, NR>(m2, sh.o.g, sh.o.k, in, fric, h, rec, nefc_out, lane, tmr_l2);
}

}  // namespace js::soft::gpu
