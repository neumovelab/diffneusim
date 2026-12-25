#pragma once
// D16 hand: what kernel k_pre (P + L2) hands to k_post (N: Newton,
// implicitfast, the tape) per world and substep, in global memory. NablaEngine's split (step.py struct Hand) in its compact
// contact-frame form. One record per world, words of T (float in production, double for the f64 build); integer fields are
// stored bitwise (a u32 in a float word, the same u32 zero-extended in a double word: tape.h's tape_put_u / tape_get_u).
// Blocks start on 32-word boundaries.
//
//   M        ntri        qM with armature, packed TRI(i, j) = i (i + 1) / 2 + j (chol(M) is not handed: k_post factors M
//                        only where it needs it, the nefc = 0 worlds' tape L_H and the zero-iteration gap test)
//   SMALL    2 nv + 7    qfrc_smooth [nv], qacc_smooth [nv], clamp [2] (u32: bit d = dof d's actuator force at or past its
//                        range, inclusive), counts [4] (u32: ncon, nefc, nlim, overflow), min_nu [1] (T, at counts + 4, in the
//                        block's padding so no offset moved: the smallest core distance dist + both radii over the contacts of
//                        two non-plane geoms, +inf without one; the tape's min_nu word and its kTapeSingular flag come from it,
//                        both written by k_post)
//   CONJ     nc 3 kdof   con_J[c][k][s]: row k of the contact frame (0 normal, 1 tangent 1, 2 tangent 2) dotted with J2 - J1
//                        at support slot s, the sign in the value (J2 - J1 = +lin on b2's chain, -lin on b1's; the shared
//                        ancestors' terms are equal and are left out); slots past nd are 0
//   CONDOF   nc kdof / 4 u8 dof of each support slot, 4 per u32 word (0xFF past nd)
//   CONMETA  nc          u32 per contact: pair (bits 0-8) | slot (9-11) | condim (12-13) | row0 (16-23) | nd (24-28); a
//                        D16_X14_CAP_EXT build (rows past 255): row0's bits 8-9 in bits 29-30 (0 for a row0 under 256)
//   CONMU    nc          the contact's friction (the foot override applied)
//   AREF     nr          efc_aref
//   EFCD     nr          efc_D = 1 / R
//   ROWMETA  nr          u32 per row: type (bits 0-1: 1 limit, 2 frictionless, 3 pyramidal) | index (2-9: the dof of a limit,
//                        the contact of a contact row) | k (10-11: pyramid row) | sign (12: a limit's J is -e_dof when set)
// Rows are the CPU law's order: the limits by joint (lower, upper), then the contacts in contact order, 1 row (condim 1) or 4
// (condim 3: J = Jn + s_k mu Jt(k), s = (+, -, +, -), t = (1, 1, 2, 2)).
// The per-world nefc is also written to a dense array beside the records (k_post's row-count dispatch reads 4 B per world).
#include <cstdint>

#include "diffneusim/macros.h"
#include "tape.h"

namespace js::soft {

constexpr int kHandKdof = 16;   // the G1's largest support set (root 6 + waist 3 + arm 7; between limbs also 16)

struct HandLayout {
  int nv, ntri, nc, nr, kdof;
  int M, qfrc, qacc, clamp, counts, min_nu, conJ, condof, conmeta, conmu, aref, efcD, rowmeta, words;
#if defined(D16_NV_GT64)
  int n_clamp;   // the clamp block's words: 2, one per 32 dofs past 64
#endif
};

DN_HOST_DEVICE constexpr int hand_align(int o) { return tape_ceil(o, kTapeAlign) * kTapeAlign; }

#if defined(D16_NV_GT64)
// a phase B body: M's block is the split storage of mwords words (::d16::split::WORDS), required: left at -1 the layout is
// invalid and hand_layout_ok false, so a reader that forgets it fails where the layout is checked; the clamp block takes one word per 32 dofs
DN_HOST_DEVICE constexpr HandLayout hand_layout(int nv, int nc, int nr, int kdof = kHandKdof, int mwords = -1) {
  HandLayout h{};
  h.nv = nv; h.ntri = mwords; h.nc = nc; h.nr = nr; h.kdof = kdof; h.n_clamp = nv <= 64 ? 2 : tape_ceil(nv, 32);
  int o = 0;
  h.M = o; o = hand_align(o + (mwords > 0 ? mwords : 0));
  h.qfrc = o; h.qacc = o + nv; h.clamp = o + 2 * nv; h.counts = h.clamp + h.n_clamp; h.min_nu = h.counts + 4; o = hand_align(h.min_nu + 1);
#else
DN_HOST_DEVICE constexpr HandLayout hand_layout(int nv, int nc, int nr, int kdof = kHandKdof) {
  HandLayout h{};
  h.nv = nv; h.ntri = nv * (nv + 1) / 2; h.nc = nc; h.nr = nr; h.kdof = kdof;
  int o = 0;
  h.M = o; o = hand_align(o + h.ntri);
  h.qfrc = o; h.qacc = o + nv; h.clamp = o + 2 * nv; h.counts = h.clamp + 2; h.min_nu = h.counts + 4; o = hand_align(h.min_nu + 1);
#endif
  h.conJ = o; o = hand_align(o + nc * 3 * kdof);
  h.condof = o; o = hand_align(o + tape_ceil(nc * kdof, 4));
  h.conmeta = o; o = hand_align(o + nc);
  h.conmu = o; o = hand_align(o + nc);
  h.aref = o; o = hand_align(o + nr);
  h.efcD = o; o = hand_align(o + nr);
  h.rowmeta = o; o = hand_align(o + nr);
  h.words = o;
  return h;
}

constexpr uint32_t kHandRowLimit = 1, kHandRowFrictionless = 2, kHandRowPyramidal = 3;

#if defined(D16_X14_CAP_EXT)   // the larger capacity's build: row0 up to 1023 (bits 16-23 and 29-30)
DN_HOST_DEVICE constexpr uint32_t hand_conmeta(int pair, int slot, int condim, int row0, int nd) {
  return static_cast<uint32_t>(pair) | static_cast<uint32_t>(slot) << 9 | static_cast<uint32_t>(condim) << 12 |
         (static_cast<uint32_t>(row0) & 255u) << 16 | static_cast<uint32_t>(nd) << 24 | (static_cast<uint32_t>(row0) >> 8) << 29;
}
#else
DN_HOST_DEVICE constexpr uint32_t hand_conmeta(int pair, int slot, int condim, int row0, int nd) {
  return static_cast<uint32_t>(pair) | static_cast<uint32_t>(slot) << 9 | static_cast<uint32_t>(condim) << 12 |
         static_cast<uint32_t>(row0) << 16 | static_cast<uint32_t>(nd) << 24;
}
#endif
DN_HOST_DEVICE constexpr int hand_con_pair(uint32_t m) { return static_cast<int>(m & 511u); }
DN_HOST_DEVICE constexpr int hand_con_slot(uint32_t m) { return static_cast<int>((m >> 9) & 7u); }
DN_HOST_DEVICE constexpr int hand_con_condim(uint32_t m) { return static_cast<int>((m >> 12) & 3u); }
#if defined(D16_X14_CAP_EXT)
DN_HOST_DEVICE constexpr int hand_con_row0(uint32_t m) { return static_cast<int>(((m >> 16) & 255u) | ((m >> 29) & 3u) << 8); }
#else
DN_HOST_DEVICE constexpr int hand_con_row0(uint32_t m) { return static_cast<int>((m >> 16) & 255u); }
#endif
DN_HOST_DEVICE constexpr int hand_con_nd(uint32_t m) { return static_cast<int>((m >> 24) & 31u); }

DN_HOST_DEVICE constexpr uint32_t hand_rowmeta(uint32_t type, int index, int k, bool neg) {
  return type | static_cast<uint32_t>(index) << 2 | static_cast<uint32_t>(k) << 10 | (neg ? 1u << 12 : 0u);
}
DN_HOST_DEVICE constexpr uint32_t hand_row_type(uint32_t m) { return m & 3u; }
DN_HOST_DEVICE constexpr int hand_row_index(uint32_t m) { return static_cast<int>((m >> 2) & 255u); }
DN_HOST_DEVICE constexpr int hand_row_k(uint32_t m) { return static_cast<int>((m >> 10) & 3u); }
DN_HOST_DEVICE constexpr bool hand_row_neg(uint32_t m) { return ((m >> 12) & 1u) != 0; }

#if defined(D16_NV_GT64)
// two readers' layouts of one hand, field by field (k_post's at l3.cuh's sites against L2's l2x14::HL, which writes the record)
DN_HOST_DEVICE constexpr bool hand_layout_same(const HandLayout& a, const HandLayout& b) {
  return a.nv == b.nv && a.ntri == b.ntri && a.nc == b.nc && a.nr == b.nr && a.kdof == b.kdof && a.M == b.M && a.qfrc == b.qfrc &&
         a.qacc == b.qacc && a.clamp == b.clamp && a.counts == b.counts && a.min_nu == b.min_nu && a.conJ == b.conJ &&
         a.condof == b.condof && a.conmeta == b.conmeta && a.conmu == b.conmu && a.aref == b.aref && a.efcD == b.efcD &&
         a.rowmeta == b.rowmeta && a.words == b.words && a.n_clamp == b.n_clamp;
}
#endif

// the field widths the packing assumes
DN_HOST_DEVICE constexpr bool hand_layout_ok(const HandLayout& h, int npair) {
#if defined(D16_NV_GT64)   // the dof fields are u8 (condof, rowmeta's index); M's split block given
  return npair <= 512 && h.nc <= 255 && h.nr <= 256 && h.kdof <= 31 && h.nv <= 255 && h.ntri > 0;
#elif defined(D16_X14_CAP_EXT)   // row0 has 10 bits (hand_conmeta); rowmeta's index (8 bits) holds a contact under 256
  return npair <= 512 && h.nc <= 255 && h.nr <= 1024 && h.kdof <= 31 && h.nv <= 64;
#else
  return npair <= 512 && h.nc <= 255 && h.nr <= 256 && h.kdof <= 31 && h.nv <= 64;
#endif
}

// a support slot's dof (u8, 4 per word) in a record; the writer packs 4 slots per word (hand_put_dof4)
template <class T> DN_HOST_DEVICE inline int hand_con_dof(const T* rec, const HandLayout& h, int c, int s) {
  const int e = c * h.kdof + s;
  return static_cast<int>((tape_get_u(rec, h.condof + e / 4) >> (8 * (e % 4))) & 255u);
}

// pyramid row k's coefficients on the contact frame rows: J_row = Jn + s mu Jt(t)
DN_HOST_DEVICE constexpr int hand_pyr_t(int k) { return k < 2 ? 1 : 2; }
DN_HOST_DEVICE constexpr int hand_pyr_s(int k) { return (k % 2 == 0) ? 1 : -1; }

}  // namespace js::soft
