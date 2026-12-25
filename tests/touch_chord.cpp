// a later round's touch on a chord: the ball's path forward from the last event (20 m/s over 2 ms, beside a head-sized ellipsoid)
// passes 0.5 mm into it in the middle while both ends are outside, so the endpoints alone see no touch; touch_find's samples bracket
// the entry and find it. Prints the distances at the ends and the middle and the touch; exits 1 unless the touch is found there.
#include <cmath>
#include <cstdio>
#include "soft/x14/touch14.h"

using namespace js::soft;
using namespace js::soft::x14;

int main() {
  GeomPose<double> g;
  g.p = V3<double>{0.0, 0.0, 0.0};
  for (int k = 0; k < 9; ++k) g.R[k] = (k % 4 == 0) ? 1.0 : 0.0;
  const double gs[3] = {0.1, 0.1, 0.075}, r1 = 0.11, far = -0.002;
  const double c[3] = {-0.02, 0.1 + r1 - 0.0005, 0.0}, vc[3] = {20.0, 0.0, 0.0};   // at s = far the centre is 4 cm further along x
  const double x[3] = {0.0, 0.0, 0.0}, vx[3] = {0.0, 0.0, 0.0}, w[3] = {0.0, 0.0, 0.0};
  auto dist_at = [&](double s) {
    double ct[3];
    touch_centre(c, vc, x, vx, w, s, ct);
    PreContact<double> pc;
    if (!touch_collide(ct, r1, kGeomEllipsoid, g, gs, &pc)) return -1.0;
    return pc.dist;
  };
  const double d0 = dist_at(0.0), dm = dist_at(0.5 * far), df = dist_at(far);
  PreContact<double> pc;
  double s = 0.0;
  const int r = touch_find<double, double>(c, vc, r1, kGeomEllipsoid, g, gs, x, vx, w, far, &pc, &s);
  std::printf("chord: dist at the last event %.6e m, mid-segment %.6e m, at the substep's start %.6e m; touch_find %d at s %.6e s, "
              "dist there %.3e m\n", d0, dm, df, r, s, r == kTouchFound ? pc.dist : 0.0);
  const bool ok = d0 > 0.0 && df > 0.0 && dm < 0.0 && r == kTouchFound && s < 0.0 && s > 0.5 * far && std::fabs(pc.dist) < 1e-9;
  return ok ? 0 : 1;
}
