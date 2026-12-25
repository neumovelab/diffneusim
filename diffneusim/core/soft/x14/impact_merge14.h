#pragma once
// Dropping dependent contacts from an impact round (law14.h impact_phase, impact_vjp14.h's reverse, gpu/objx14.cuh obj_impact): host and
// device, any floating scalar, the same arithmetic.
//
// Several contacts of one body that touch the ball at the same instant (geoms of one bone) give frame rows that are linearly dependent
// or nearly so: three contacts are nine rows on the six-dimensional relative motion of the two bodies. The impulse system J M^-1 J' p = ...
// is then singular, the impulses are not unique, and the projected Gauss-Seidel sweeps converge very slowly (thousands of sweeps) to one
// of them while the velocity change dv = M^-1 J' p, the only thing the physics takes, is already fixed. A round whose sweeps reach the
// cap holds its world.
//
// The rule: take the round's contacts in an order (the contact whose touch sets the round's event first, so that the record keeps its
// leader; then the deepest, ties by the staged order). A contact is kept if it is the first, or if its rows are not spanned by the kept
// ones: the Schur complement of its 3 x 3 block of A = J M^-1 J' given the kept rows has a trace of at least kImpactMergeTol times the
// trace of its own block. A dropped contact is not fired: it leaves the round's rows, impulses and fired record. It still leaves the soft
// solve with its kept twin once it separates, as a fired contact does (law14.h impact_phase's fired_ever). The elimination is
// right-looking on a copy of A (kept rows one by one by their exact pivots; a row whose remaining diagonal is within a relative ridge of
// zero is skipped), so the order is the pivot order. Float32 resolves fractions down to about 1e-6 (an exact duplicate leaves rounding of
// that size).
//
// kImpactMergeTol is the build's value (-DD16_X14_IMPACT_MERGE_TOL=f; 0 when unset: no contact is dropped and the impact phase is the
// one without this rule, bit for bit). The CPU reference also takes it at run time (Model14::impact_merge_tol).
#include "diffneusim/macros.h"
#include "touch14.h"   // kImpactFire

namespace js::soft::x14 {

#if defined(D16_X14_IMPACT_MERGE_TOL)
constexpr double kImpactMergeTol = static_cast<double>(D16_X14_IMPACT_MERGE_TOL);
static_assert(kImpactMergeTol > 0.0 && kImpactMergeTol < 1.0, "D16_X14_IMPACT_MERGE_TOL must be in (0, 1)");
#else
constexpr double kImpactMergeTol = 0.0;
#endif

constexpr int kMergeMax = 20;   // the most contacts of a round
static_assert(kImpactFire <= kMergeMax, "a round holds at most kImpactFire contacts: the merge's stack arrays hold kMergeMax");

// the pivot's relative ridge: a row whose remaining diagonal is not above this fraction of its own original diagonal is taken as spanned
// by the kept rows (skipped); every other row is eliminated by its exact pivot
template <class T> DN_HOST_DEVICE constexpr T merge_ridge() { return sizeof(T) >= 8 ? T(1e-9) : T(1e-5); }

// W [3 nf][3 nf], row-major, the round's A (symmetric positive semi-definite); destroyed. depth [nf]: each contact's depth (0 where it
// has none). lead: the slot whose touch sets the round's event, or -1. Returns the kept contacts: bit g for slot g (nf <= kMergeMax).
// tol <= 0 or nf < 2: every contact.
template <class T>
DN_HOST_DEVICE inline unsigned impact_merge_keep(T* W, int nf, const T* depth, int lead, T tol) {
  unsigned all = 0u;
  for (int g = 0; g < nf; ++g) all |= 1u << g;
  if (!(tol > T(0)) || nf < 2) return all;
  const int n3 = 3 * nf;
  int order[kMergeMax];
  T tr0[kMergeMax], dg0[3 * kMergeMax];
  bool alive[3 * kMergeMax];
  for (int g = 0; g < nf; ++g) {
    order[g] = g;
    tr0[g] = W[(3 * g) * n3 + 3 * g] + W[(3 * g + 1) * n3 + 3 * g + 1] + W[(3 * g + 2) * n3 + 3 * g + 2];
    for (int d = 0; d < 3; ++d) dg0[3 * g + d] = W[(3 * g + d) * n3 + 3 * g + d];
  }
  for (int r = 0; r < n3; ++r) alive[r] = true;
  // insertion sort: the leader first, then the deepest, ties by slot
  for (int i = 1; i < nf; ++i) {
    const int c = order[i];
    int j = i - 1;
    while (j >= 0) {
      const int o = order[j];
      const bool before = c == lead || (o != lead && depth[c] > depth[o]);
      if (!before) break;
      order[j + 1] = o;
      --j;
    }
    order[j + 1] = c;
  }
  unsigned kept = 0u;
  for (int oi = 0; oi < nf; ++oi) {
    const int c = order[oi], s = 3 * c;
    const T tr = W[s * n3 + s] + W[(s + 1) * n3 + s + 1] + W[(s + 2) * n3 + s + 2];   // the Schur complement's trace given the kept rows
    if (kept != 0u && !(tr >= tol * tr0[c])) {
      for (int d = 0; d < 3; ++d) alive[s + d] = false;   // dependent: dropped
      continue;
    }
    kept |= 1u << c;
    for (int d = 0; d < 3; ++d) {   // eliminate its three rows
      const int r = s + d;
      const T ridge = merge_ridge<T>() * dg0[r];
      const T piv = W[r * n3 + r];
      if (!(piv > ridge)) {   // a row the kept ones already span (its own diagonal gone, or zero): nothing to eliminate
        alive[r] = false;
        continue;
      }
      for (int i = 0; i < n3; ++i) {
        if (!alive[i] || i == r) continue;
        const T f = W[i * n3 + r] / piv;
        for (int j = 0; j < n3; ++j)
          if (alive[j] && j != r) W[i * n3 + j] -= f * W[r * n3 + j];
      }
      alive[r] = false;
    }
  }
  return kept;
}

}  // namespace js::soft::x14
