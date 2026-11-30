#pragma once
// The device accessor of adj_rnea / adj_fk_pullback (core/soft/adj/rnea_adj.h) over the generated model header:
// integer structure from its __device__ tables (read with __ldg), values from the uploaded flat array (kValues for float,
// kValuesD for double, the same offsets). One accessor, so the adjoint reads exactly kernel P's model.
#include "generated/g1_soft_5db44fd45286.cuh"
#include "../adj/tree_adj.h"

namespace js::soft::adj {

namespace G = d16::g1_soft_5db44fd45286;
// the generated child table holds 3 children per body, which adj_tree's registers (kMaxKids) must cover
static_assert(sizeof(G::kChild) / sizeof(G::kChild[0]) == 3 * G::NB, "child table stride is not 3");

static_assert(3 <= kMaxKids, "adj_tree keeps fewer children per body than the generated table allows");

template <class S> struct GenTab {
  const S* v;   // device copy of G::kValues (float) or G::kValuesD (double), G::NVALS entries
  __device__ int nb() const { return G::NB; }
  __device__ int maxdepth() const { return G::MAXD; }
  __device__ int parent(int b) const { return __ldg(G::dParent + b); }
  __device__ int jnt(int b) const { return __ldg(G::dJtype + b); }
  __device__ int qadr(int b) const { return __ldg(G::dQadr + b); }
  __device__ int dadr(int b) const { return __ldg(G::dDadr + b); }
  __device__ int depth(int b) const { return __ldg(G::dDepth + b); }
  __device__ int nchild(int b) const { return __ldg(G::dNChild + b); }
  __device__ int child(int b, int i) const { return __ldg(G::dChild + 3 * b + i); }
  __device__ const S* pos(int b) const { return v + G::OFF_POS + 3 * b; }
  __device__ const S* quat(int b) const { return v + G::OFF_QUAT + 4 * b; }
  __device__ const S* axis(int b) const { return v + G::OFF_AXIS + 3 * b; }
#ifdef D16_G1_COMDR
  // COMDR (deck-only): one body's ipos for THIS world (set_anchor: the table's value + the world's offset), so the adjoint's replay
  // (adj_tree) reads the ipos the forward's kernel P used; every other body, and the default anc_body -1, read the table
  int anc_body = -1;
  S anc_ipos[3] = {S(0), S(0), S(0)};
  __device__ void set_anchor(int b, const S* off) {
    for (int k = 0; k < 3; ++k) anc_ipos[k] = v[G::OFF_IPOS + 3 * b + k] + off[k];
    anc_body = b;
  }
  __device__ const S* ipos(int b) const { return b == anc_body ? anc_ipos : v + G::OFF_IPOS + 3 * b; }
#else
  __device__ const S* ipos(int b) const { return v + G::OFF_IPOS + 3 * b; }
#endif
  __device__ const S* iquat(int b) const { return v + G::OFF_IQUAT + 4 * b; }
  __device__ const S* inertia(int b) const { return v + G::OFF_INERT + 3 * b; }
  __device__ S mass(int b) const { return v[G::OFF_MASS + b]; }
  __device__ S gravity(int k) const { return v[G::OFF_GRAV + k]; }
};

}  // namespace js::soft::adj
