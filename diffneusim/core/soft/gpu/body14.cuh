#pragma once
// The body a D16 binding compiles. A binding first includes either its
// generated x14 header, as it always has, or, in a build with -DD16_BODY_HEADER="soft/gpu/generated/body_<tag>.cuh", that body's header,
// which includes its x14 header, defines D16_X14_NS and defines every value below. This file then gives
// the 14x's values, the literals these names replace, so a 14x build preprocesses to the same tokens as before.
// They are macros, not constexpr variables, for that reason: a new declaration is a new token.
//   NQ, NV, NM        the state's sizes
//   NS, MKD, NSLOT    k_mus' template sizes: site capacity, the staging stride (the case's g_ent holds lane * MKD + k), pose slots
//   NPOSE             the tape's POSE block: kernel P's bodies
//   NBALL, BQ*, BD*   the balls' count and (without D16_BODY_BALLS) the two balls' qpos and dof addresses (X14Opts);
//                     under D16_BODY_BALLS the x14 header supplies NBALL, BallQ, BallD and RomBody tables instead of BQ*/BD*
//   NPR               the law's contact pairs (the tape's pair field)
//   NTRI, NTRI4       L_H's entries, and rounded up to 4 for rinv's place behind them in tree14's accumulators (adj14.cuh K14)
//   TAPE_*, CTL_WORDS the tape record's values the bindings assert; a body header's come from the same layout rule (core/soft/tape.h)
#if !defined(D16_BODY_HEADER)
#include "x14_rowcf.h"   // D16_X14_ROWCF (deck-only): the row's closed form on the 14x
#define D16_BODY_NQ 40
#define D16_BODY_NV 37
#define D16_BODY_NM 356
#define D16_BODY_NS 10
#define D16_BODY_MKD 6
#define D16_BODY_NSLOT 152
#define D16_BODY_NPOSE 66
#define D16_BODY_NBALL 2
#define D16_BODY_BQ0 24
#define D16_BODY_BQ1 32
#define D16_BODY_BD0 23
#define D16_BODY_BD1 30
#define D16_BODY_NPR 155
#define D16_BODY_NTRI 703
#define D16_BODY_NTRI4 704
#define D16_BODY_TAPE_WORDS 1792
#define D16_BODY_TAPE_LH 224
#define D16_BODY_TAPE_POSE 928
#define D16_BODY_TAPE_MUS 1408
#define D16_BODY_CTL_WORDS 736
#else
#if defined(D16_X14_ROWCF)   // a body header sets D16_BODY_ROW_CF itself
#error "D16_X14_ROWCF is the 14x's lever; a body build takes its header's D16_BODY_ROW_CF"
#endif
#if defined(D16_BODY_BALLS)
#if !defined(D16_BODY_NQ) || !defined(D16_BODY_NV) || !defined(D16_BODY_NM) || !defined(D16_BODY_NS) || !defined(D16_BODY_MKD) ||            \
    !defined(D16_BODY_NSLOT) || !defined(D16_BODY_NPOSE) || !defined(D16_BODY_NBALL) || !defined(D16_BODY_NPR) || !defined(D16_BODY_NTRI) ||  \
    !defined(D16_BODY_NTRI4) || !defined(D16_BODY_TAPE_WORDS) || !defined(D16_BODY_TAPE_LH) || !defined(D16_BODY_TAPE_POSE) ||                \
    !defined(D16_BODY_TAPE_MUS) || !defined(D16_BODY_CTL_WORDS) || !defined(D16_X14_NS)
#error "a D16_BODY_BALLS body header must define every D16_BODY_ value (except BQ*/BD*) and D16_X14_NS (the generated body_<tag>.cuh)"
#endif
#else
#if !defined(D16_BODY_NQ) || !defined(D16_BODY_NV) || !defined(D16_BODY_NM) || !defined(D16_BODY_NS) || !defined(D16_BODY_MKD) ||            \
    !defined(D16_BODY_NSLOT) || !defined(D16_BODY_NPOSE) || !defined(D16_BODY_NBALL) || !defined(D16_BODY_BQ0) || !defined(D16_BODY_BQ1) ||  \
    !defined(D16_BODY_BD0) || !defined(D16_BODY_BD1) || !defined(D16_BODY_NPR) || !defined(D16_BODY_NTRI) || !defined(D16_BODY_NTRI4) ||                              \
    !defined(D16_BODY_TAPE_WORDS) || !defined(D16_BODY_TAPE_LH) || !defined(D16_BODY_TAPE_POSE) || !defined(D16_BODY_TAPE_MUS) ||            \
    !defined(D16_BODY_CTL_WORDS) || !defined(D16_X14_NS)
#error "a body header must define every D16_BODY_ value and D16_X14_NS (the generated body_<tag>.cuh)"
#endif
#endif
#endif
// The control step's substep: the law's (D16_X14_NS::TIMESTEP, ::NSUB), or the model's substep option's (its option block's timestep and
// nsub; engine14.py, Model.load): -DD16_X14_TIMESTEP=<seconds> -DD16_X14_NSUB=<substeps>. Every reader of the substep (the rigid step's h,
// the ROM knee's, the muscle stage's dt check, the adjoint's NSUB and h) takes it through these; without the flags they expand to the
// law's names, so the preprocessed source is today's, token for token. The reset's dt check keeps the law's timestep.
#if defined(D16_X14_TIMESTEP)
#if !defined(D16_X14_NSUB)
#error "D16_X14_TIMESTEP: with D16_X14_NSUB"
#endif
static_assert(D16_X14_TIMESTEP > 0.0 && D16_X14_NSUB >= 1, "D16_X14_TIMESTEP: a positive substep, D16_X14_NSUB: at least 1");
#define D16_X14_H(ns) (D16_X14_TIMESTEP)
#define D16_X14_N(ns) (D16_X14_NSUB)
#else
#if defined(D16_X14_NSUB)
#error "D16_X14_NSUB: with D16_X14_TIMESTEP"
#endif
#define D16_X14_H(ns) ns::TIMESTEP
#define D16_X14_N(ns) ns::NSUB
#endif
#if defined(D16_X14_TIMESTEP)
// The substep option's limit and contact terms. The x14 header's values hold each limit's and pair's (K, B) with refsafe at the law's
// timestep (gen14.py solkb: a time constant under 2 x timestep is raised to it). A build with another substep recomputes them here, from
// the law's solref and solimp (the header's kLimSol and kPairSol), with refsafe at its own substep: solkb's double operations in solkb's
// order, into the value array V (kValues' layout, O_LIM's 12 per limit and O_PAIR's 10 per pair) its loader fills (the binding and the
// CPU engine). Where every time constant is at least twice both timesteps, the values are the header's.
namespace d16 {
template <class T> inline void x14_substep_sol(T* V) {
  const double h = D16_X14_TIMESTEP, kMinVal = 1e-15, kMinImp = 0.0001, kMaxImp = 0.9999;
  auto kb = [&](const double* s, T* o) {   // s: solref 2, solimp 5 -> o[0] = K, o[1] = B
    double r0 = s[0];
    const double r1 = s[1], i1 = s[3] > kMinImp ? (s[3] < kMaxImp ? s[3] : kMaxImp) : kMinImp;
    if (r0 > 0) r0 = 2 * h > r0 ? 2 * h : r0;
    const double kd = r0 > 0 ? i1 * i1 * r0 * r0 * r1 * r1 : i1 * i1, bd = r1 > 0 ? i1 * r0 : i1;
    const double K = r0 > 0 ? 1 / (kd > kMinVal ? kd : kMinVal) : -r0 / (kd > kMinVal ? kd : kMinVal);
    const double B = r1 > 0 ? 2 / (bd > kMinVal ? bd : kMinVal) : -r1 / (bd > kMinVal ? bd : kMinVal);
    o[0] = static_cast<T>(K);
    o[1] = static_cast<T>(B);
  };
  for (int l = 0; l < D16_X14_NS::NLIM; ++l) kb(D16_X14_NS::kLimSol + 7 * l, V + D16_X14_NS::O_LIM + 12 * l + 5);
  for (int p = 0; p < D16_X14_NS::NPR; ++p) kb(D16_X14_NS::kPairSol + 7 * p, V + D16_X14_NS::O_PAIR + 10 * p + 3);
}
}  // namespace d16
#endif
