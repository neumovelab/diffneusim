#pragma once
// D16_X14_ROWCF (2026-11-08; tools/d16_bodies/rowcf/PREREG_X14ROWCF.md, the review): the moment-arm row's closed form on the 14x, deck-only. The 416's
// header sets D16_BODY_ROW_CF itself (gen_body.py --row-cf); the 14x has no body header, so a 14x build with -DD16_X14_ROWCF maps it here. Every 14x
// binding includes this file before k_mus.cuh: body14.cuh's 14x branch, and muscle_gpu_test.cu (kmus_gate's library) directly. Preprocessor lines only,
// so a default build's tokens are unchanged.
#if defined(D16_X14_ROWCF)
#if defined(D16_BODY_HEADER)
#error "D16_X14_ROWCF is the 14x's lever; a body header sets D16_BODY_ROW_CF itself (gen_body.py --row-cf)"
#endif
#if defined(D16_KMUS_INCLUDED)
#error "x14_rowcf.h after k_mus.cuh: the muscle code was compiled before D16_BODY_ROW_CF was set (include it first)"
#endif
#define D16_BODY_ROW_CF 1
#endif
