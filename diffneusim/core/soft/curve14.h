#pragma once
// The position of a joint that follows another joint's coordinate q along a curve: a piecewise polynomial f(q) of degree 4 at most
// (MuJoCo's joint equality is one piece, a cubic spline with straight ends has a piece per interval and one at each end). The law's
// rows [x0, c0, c1, c2, c3, c4] hold sum_k c_k (q - x0)^k; row i >= 1 holds from its own x0 on, row 0 below row 1's (its x0 is only the
// point it is written about). Such a joint is a hinge or a slide of the tree at the position f(q): its rate is f'(q) v, its
// acceleration f'(q) a + f''(q) v^2, so its motion axis over q's velocity is f'(q) times the joint's own.
#include "diffneusim/macros.h"

namespace js::soft {

constexpr int kCurveWords = 6;   // of one row

// f and its first three derivatives at q (S: the coordinate's type, a Dual too; C: the table's)
template <class S> struct Curve14 { S f, d1, d2, d3; };

template <class S, class C> DN_HOST_DEVICE Curve14<S> curve14(const C* rows, int n, S q) {
  const C* r = rows;
  for (int i = 1; i < n; ++i)
    if (q >= rows[kCurveWords * i]) r = rows + kCurveWords * i;
  const S x = q - r[0];
  Curve14<S> y;
  y.f = r[1] + x * (r[2] + x * (r[3] + x * (r[4] + x * r[5])));
  y.d1 = r[2] + x * (C(2) * r[3] + x * (C(3) * r[4] + x * (C(4) * r[5])));
  y.d2 = C(2) * r[3] + x * (C(6) * r[4] + x * (C(12) * r[5]));
  y.d3 = C(6) * r[4] + x * (C(24) * r[5]);
  return y;
}

}  // namespace js::soft
