#pragma once
// D16 adjoint (engine B, 2026-11-02): B's row / PD reverse as the shell's Rows functor (d5's shell_adj.h, step 5:
//   rows(s, q, v, lambda, a*, q_bar, v_bar, u_bar, xpos_bar, xrot_bar), all ADDED).
// It reads substep s's record of the control step (rec + s L.words, the core/soft/tape.h layout): the zone and clamp bits, the
// contact table (u16 pair | slot << 9, hdr's ncon), and the POSE block when the layout has one (npose = kNB; the A/B's READ arm).
// Without it (npose 0, the RECOMPUTE arm) it runs a level-parallel FK pre-pass (d5's body_kin, the replay's rounding) into scratch.
// scratch: the shell's adj_tree staging area, idle during step 5 (1,152 words): twists 576 + one contact batch 288 + pose 224.
#include "rows_lanes.h"
#include "../tape.h"

namespace js::soft::adj {

constexpr int kRowsScratch = kNB * kTw + kConBatch * kConRec + kPoseWords;

template <class S, class Tab, class CTab>
struct RowsB {
  Tab B;
  CTab C;
  const S* rec;          // the control step's first record
  TapeLayout L;
  double foot_friction;  // the world's (DR); < 0: the pairs' own
  S* scratch;            // kRowsScratch words, free during step 5
  uint32_t* flag;        // the shell's flag word: kRowsNoContact if a recorded contact did not reproduce

  DN_HOST_DEVICE void operator()(int s, const S* q, const S* v, const S* lambda, const S* a_star, S* q_bar, S* v_bar,
                                       S* u_bar, S* xpos_bar, S* xrot_bar) const {
    const S* r = rec + static_cast<size_t>(s) * L.words;
    const int ncon = static_cast<int>(tape_get_u(r, L.hdr) & 255u);
    S* work = scratch;
    const S* pose = nullptr;
    if (L.npose == kNB) {
      pose = r + L.pose;
    } else {   // RECOMPUTE: the body frames from q, level by level (body_kin: kernel P's per-body FK and rounding)
      S* P = scratch + kNB * kTw + kConBatch * kConRec;
      ADJ_LANES(lane) {
        if (lane == 0) {
          for (int k = 0; k < 3; ++k) pose_xpos(P, 0)[k] = S(0);
          pose_xquat(P, 0)[0] = S(1); pose_xquat(P, 0)[1] = pose_xquat(P, 0)[2] = pose_xquat(P, 0)[3] = S(0);
        }
      }
      for (int d = 1; d <= B.maxdepth(); ++d) {
        ADJ_LANES(lane) {
          if (lane < B.nb() && B.depth(lane) == d) {
            const int p = B.parent(lane);
            S R[9], rr[3], a[3];
            body_kin(B, lane, q, pose_xquat(P, p), pose_xpos(P, p), pose_xquat(P, lane), pose_xpos(P, lane), R, rr, a);
          }
        }
      }
      pose = P;
    }
    struct Zone {
      const S* r; int w;
      DN_HOST_DEVICE bool operator()(int i) const { return (tape_get_u(r, w + (i >> 5)) >> (i & 31)) & 1u; }
    };
    struct Con {
      const S* r; int w;
      DN_HOST_DEVICE void operator()(int i, int& pair, int& slot) const {
        const uint32_t u = tape_get_u(r, w + (i >> 1));
        const uint32_t e = (i & 1) ? (u >> 16) : (u & 0xFFFFu);   // low half first
        pair = static_cast<int>(e & 511u);
        slot = static_cast<int>(e >> 9);
      }
    };
    rows_act_reverse_lanes<S>(B, C, pose, q, v, lambda, a_star, Zone{r, L.zone}, Zone{r, L.clamp}, Con{r, L.con}, ncon, foot_friction,
                              q_bar, v_bar, u_bar, xpos_bar, xrot_bar, work, flag,
#if defined(ADJ_SECT)
                              s
#else
                              -1
#endif
    );
  }
};

// The kernel's per-world binding (d5's k_adjoint_step: rows.bind(w, recs_w, scratch, flag) before adj_control_step): the model tables
// and the layout are shared, the world's records, foot friction, scratch and flag word are bound per world.
template <class S, class Tab, class CTab>
struct RowsBFactory {
  Tab B;
  CTab C;
  TapeLayout L;
  const double* foot;   // [nw] the worlds' foot friction (DR), or nullptr: the pairs' own
  DN_HOST_DEVICE RowsB<S, Tab, CTab> bind(int w, const S* recs_w, S* scratch, uint32_t* flag) const {
    return RowsB<S, Tab, CTab>{B, C, recs_w, L, foot ? foot[w] : -1.0, scratch, flag};
  }
};

}  // namespace js::soft::adj
