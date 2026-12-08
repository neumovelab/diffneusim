#pragma once
// The body a D16 binding compiles. A binding first includes either its
// generated x14 header, as it always has, or, in a build with -DD16_BODY_HEADER="soft/gpu/generated/body_<tag>.cuh", that body's header,
// which includes its x14 header, defines D16_X14_NS and defines every value below. This file then gives
// the 14x's values, the literals these names replace, so a 14x build preprocesses to the same tokens as before.
// They are macros, not constexpr variables, for that reason: a new declaration is a new token.
//   NQ, NV, NM        the state's sizes
//   NS, MKD, NSLOT    k_mus' template sizes: site capacity, the staging stride (the case's g_ent holds lane * MKD + k), pose slots
//   NPOSE             the tape's POSE block: kernel P's bodies
//   NBALL, BQ*, BD*   the balls' qpos and dof addresses (X14Opts)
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
#if !defined(D16_BODY_NQ) || !defined(D16_BODY_NV) || !defined(D16_BODY_NM) || !defined(D16_BODY_NS) || !defined(D16_BODY_MKD) ||            \
    !defined(D16_BODY_NSLOT) || !defined(D16_BODY_NPOSE) || !defined(D16_BODY_NBALL) || !defined(D16_BODY_BQ0) || !defined(D16_BODY_BQ1) ||  \
    !defined(D16_BODY_BD0) || !defined(D16_BODY_BD1) || !defined(D16_BODY_NPR) || !defined(D16_BODY_NTRI) || !defined(D16_BODY_NTRI4) ||                              \
    !defined(D16_BODY_TAPE_WORDS) || !defined(D16_BODY_TAPE_LH) || !defined(D16_BODY_TAPE_POSE) || !defined(D16_BODY_TAPE_MUS) ||            \
    !defined(D16_BODY_CTL_WORDS) || !defined(D16_X14_NS)
#error "a body header must define every D16_BODY_ value and D16_X14_NS (the generated body_<tag>.cuh)"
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
#define D16_X14_H(ns) (D16_X14_TIMESTEP)
#define D16_X14_N(ns) (D16_X14_NSUB)
#else
#if defined(D16_X14_NSUB)
#error "D16_X14_NSUB: with D16_X14_TIMESTEP"
#endif
#define D16_X14_H(ns) ns::TIMESTEP
#define D16_X14_N(ns) ns::NSUB
#endif
