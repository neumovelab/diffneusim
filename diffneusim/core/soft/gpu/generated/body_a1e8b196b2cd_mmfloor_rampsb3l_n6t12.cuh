#pragma once
// Generated from x14_soft_a1e8b196b2cd_mmfloor_rampsb3l_n6t12.cuh and the case with case.bin md5 32380ea1. Do not edit.
// model: fullbody_contact_spinecoupled_ball_lspine_girdle_millard_stickspin_wrapvia_mtp60k25_trunkfix_toepair_n1_src.dnmodel
#include "soft/gpu/generated/x14_soft_a1e8b196b2cd_mmfloor_rampsb3l_n6t12.cuh"
#define D16_X14_NS d16::x14_soft_a1e8b196b2cd_mmfloor_rampsb3l_n6t12
#define D16_BODY_NQ 80
#define D16_BODY_NV 77
#define D16_BODY_NM 416
#define D16_BODY_NS 12
#define D16_BODY_MKD 8
#define D16_BODY_NSLOT 264
#define D16_BODY_NPOSE 106
#define D16_BODY_NBALL 2
#define D16_BODY_BQ0 64
#define D16_BODY_BQ1 72
#define D16_BODY_BD0 63
#define D16_BODY_BD1 70
#define D16_BODY_NPR 155
#define D16_BODY_NTRI 3003
#define D16_BODY_NTRI4 3004
#define D16_BODY_TAPE_WORDS 3040
#define D16_BODY_TAPE_LH 384
#define D16_BODY_TAPE_POSE 1856
#define D16_BODY_TAPE_MUS 2624
#define D16_BODY_CTL_WORDS 832
#if defined(D16_KMUS_INCLUDED)
#error "this body header comes before k_mus.cuh (its body macros select k_mus.cuh's code)"
#endif
#define D16_BODY_ROW_CF 1
#if !defined(D16_NV_GT64)
#error "a muscle-split body is a phase B body: build it with -DD16_NV_GT64"
#endif
#define D16_BODY_MUS_SPLIT 1
#define D16_BODY_MC_FILL 1
#define D16_BODY_MUS_W2 1
#define D16_BODY_MC0_NM 384
#define D16_BODY_MC0_NS 10
#define D16_BODY_MC0_KD 6
#define D16_BODY_MC0_NSLOT 204
#define D16_BODY_MC1_NM 32
#define D16_BODY_MC1_NS 12
#define D16_BODY_MC1_KD 8
#define D16_BODY_MC1_NSLOT 88
#if !defined(D16_NV_GT64)
#error "the fused level sweep is a phase B body's UP: build it with -DD16_NV_GT64"
#endif
#define D16_BODY_UP_SWEEP 1
namespace d16::x14_soft_a1e8b196b2cd_mmfloor_rampsb3l_n6t12 {
// body b's children in body order, 4 signed bytes to a word, -1 bytes past the last (scan14.h's t14_dj reads them)
constexpr int kKidB14[106][2] = {{-1, -1}, {-10133502, -1}, {-253, -1}, {-252, -1}, {-63483, -1}, {-250, -1}, {-249, -1}, {-1, -1}, {-247, -1}, {-246, -1}, {-245, -1}, {-244, -1}, {-243, -1}, {-242, -1}, {-241, -1}, {-240, -1}, {-239, -1}, {-238, -1}, {-237, -1}, {-50668, -1}, {-235, -1}, {-234, -1}, {-233, -1}, {-232, -1}, {-231, -1}, {-230, -1}, {-229, -1}, {-228, -1}, {-227, -1}, {-226, -1}, {-225, -1}, {-224, -1}, {-223, -1}, {-222, -1}, {-221, -1}, {-220, -1}, {-219, -1}, {841886246, -202}, {-217, -1}, {-216, -1}, {-215, -1}, {-1, -1}, {-213, -1}, {-212, -1}, {-211, -1}, {-1, -1}, {-209, -1}, {-208, -1}, {-207, -1}, {-1, -1}, {-205, -1}, {-204, -1}, {-203, -1}, {-1, -1}, {-201, -1}, {-200, -1}, {-199, -1}, {-1, -1}, {-197, -1}, {-196, -1}, {-195, -1}, {-194, -1}, {-193, -1}, {-192, -1}, {-191, -1}, {-190, -1}, {-189, -1}, {-188, -1}, {-187, -1}, {-186, -1}, {-185, -1}, {-184, -1}, {-183, -1}, {-182, -1}, {-181, -1}, {1481920588, -164}, {-179, -1}, {-178, -1}, {-177, -1}, {-1, -1}, {-175, -1}, {-174, -1}, {-173, -1}, {-1, -1}, {-171, -1}, {-170, -1}, {-169, -1}, {-1, -1}, {-167, -1}, {-166, -1}, {-165, -1}, {-1, -1}, {-163, -1}, {-162, -1}, {-161, -1}, {-1, -1}, {-159, -1}, {-158, -1}, {-157, -1}, {-156, -1}, {-1, -1}, {-154, -1}, {-153, -1}, {-152, -1}, {-151, -1}, {-1, -1}};
__device__ const int gKidB14[106][2] = {{-1, -1}, {-10133502, -1}, {-253, -1}, {-252, -1}, {-63483, -1}, {-250, -1}, {-249, -1}, {-1, -1}, {-247, -1}, {-246, -1}, {-245, -1}, {-244, -1}, {-243, -1}, {-242, -1}, {-241, -1}, {-240, -1}, {-239, -1}, {-238, -1}, {-237, -1}, {-50668, -1}, {-235, -1}, {-234, -1}, {-233, -1}, {-232, -1}, {-231, -1}, {-230, -1}, {-229, -1}, {-228, -1}, {-227, -1}, {-226, -1}, {-225, -1}, {-224, -1}, {-223, -1}, {-222, -1}, {-221, -1}, {-220, -1}, {-219, -1}, {841886246, -202}, {-217, -1}, {-216, -1}, {-215, -1}, {-1, -1}, {-213, -1}, {-212, -1}, {-211, -1}, {-1, -1}, {-209, -1}, {-208, -1}, {-207, -1}, {-1, -1}, {-205, -1}, {-204, -1}, {-203, -1}, {-1, -1}, {-201, -1}, {-200, -1}, {-199, -1}, {-1, -1}, {-197, -1}, {-196, -1}, {-195, -1}, {-194, -1}, {-193, -1}, {-192, -1}, {-191, -1}, {-190, -1}, {-189, -1}, {-188, -1}, {-187, -1}, {-186, -1}, {-185, -1}, {-184, -1}, {-183, -1}, {-182, -1}, {-181, -1}, {1481920588, -164}, {-179, -1}, {-178, -1}, {-177, -1}, {-1, -1}, {-175, -1}, {-174, -1}, {-173, -1}, {-1, -1}, {-171, -1}, {-170, -1}, {-169, -1}, {-1, -1}, {-167, -1}, {-166, -1}, {-165, -1}, {-1, -1}, {-163, -1}, {-162, -1}, {-161, -1}, {-1, -1}, {-159, -1}, {-158, -1}, {-157, -1}, {-156, -1}, {-1, -1}, {-154, -1}, {-153, -1}, {-152, -1}, {-151, -1}, {-1, -1}};
}
