"""One phase sweep of tests/test_impact_touch.py at another substep (X14_TIMESTEP / X14_NSUB, which a process sets once): the crease set's
shot at deg and speed into the held body, still, moving rigidly into the ball ("moving") or moving fast into it ("fast"), or the floor
drop of tests/test_impact_timeline.py at speed ("drop", deg unused); prints one JSON line with the spreads (outgoing velocity, impulse,
and the state at the fixed time; the drop's velocity, apex and position at the fixed time) and each phase's rounds.
    python tests/impact_touch_h.py TIMESTEP NSUB DEG SPEED MOTION      (CPU only: CUDA_VISIBLE_DEVICES empty)
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
h, nsub, deg, vin, motion = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
import diffneusim.options as dno  # noqa: E402

dno.set(X14_TIMESTEP=h, X14_NSUB=nsub)
import mujoco  # noqa: E402
import test_impact_touch as T  # noqa: E402

s, L, _, m, _ = T.TB.build()
assert s.L["opt"]["timestep"] == float(h), s.L["opt"]["timestep"]
L2, oo = T.lay(s, [T.BALL], [dict(object="sphere0", with_="floor", **T.IMPACT), dict(object="sphere0", with_="body", **T.IMPACT)])
s.set_objects(L2, oo)
q0 = T.TB.standing(L)
d = mujoco.MjData(m)
d.qpos[:] = T.TB.to_full(L, m, np.r_[q0, [0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0]])
mujoco.mj_kinematics(m, d)
if motion == "drop":
    import test_impact_timeline as TL  # noqa: E402
    pos, vel, apex, bounce = TL.drop_sweep(s, q0, vin)
    print(json.dumps(dict(h=float(h), velocity=vel, apex=apex, fixed_position=pos, bounce=bounce)), flush=True)
    sys.exit(0)
c, size = T.geom(L, m, d, "mm3", T.LIFT)
th = np.radians(deg)
u = np.array([-np.cos(th), 0.0, np.sin(th)])
aim = c + np.array([size[0] + T.R, 0.0, 0.0])
drift = {"still": None, "moving": T.CREASE_DRIFT, "fast": T.TWO_ROUND_DRIFT}[motion]
out = T.sweep(s, u, lambda gap: aim - gap * u, q0, lift=T.LIFT, drift=drift, speeds=(vin,), gap0=0.06 if motion == "fast" else 0.05,
              tau=T.held(s, q0))
sp, sf = T.spread(out, (vin,))[vin], T.spread_fixed(out, s, (vin,))[vin]
print(json.dumps(dict(h=float(h), velocity=sp[0], impulse=sp[1], fixed_position=sf[0], fixed_velocity=sf[1],
                      rounds=[int(o[3]) for o in out], capped=int(sum(o[4] for o in out)))), flush=True)
