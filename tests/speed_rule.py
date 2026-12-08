"""The acceptance rule for an engine speed change that is not bit for bit (a reordered sum, a fused kernel, a hand-written backward,
another precision inside a kernel), for the engine's own tests and checks: docs/training-at-full-speed.md, step 7.

Per quantity, per-world errors against a float64 reference on identical inputs: of the changed code (e_new), of today's code (e_today)
and of today's code with a planted fault of the size the check must see (e_plant: a dropped term, a zeroed cotangent). The change
passes when it is bit for bit today's, or when
  - its median world error is at most MEDIAN_X x today's (it may move the rounding, not add error);
  - no world's error is over WORLD_X x max(today's error in that world, FLOOR) (FLOOR: float32's level, 1e-5 relative; a world where
    today's error is near zero cannot fail on its ratio alone);
  - and the plant fails the same rule (a check that passes its own planted fault cannot see a fault of that size).
The reference is float64, not today's float32 output: a change more accurate than today's code differs from it by today's own error.

    from speed_rule import judge, world_error
    ok, st = judge(world_error(new, ref64), world_error(today, ref64), world_error(planted, ref64))
"""
import torch

MEDIAN_X, WORLD_X, FLOOR = 2.0, 10.0, 1e-5


def world_error(x, ref):
    """per world (the batch first): ||x - ref|| / ||ref|| over the world's entries, in float64; ref is the float64 reference"""
    n = x.shape[0]
    a, b = x.reshape(n, -1).double(), ref.reshape(n, -1).double()
    return (a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-300)


def _rule(e, e_today):
    med, med_today = float(e.median()), float(e_today.median())
    over = int((e > WORLD_X * e_today.clamp_min(FLOOR)).sum())
    return med <= MEDIAN_X * med_today and over == 0, dict(median=med, median_today=med_today, worst=float(e.max()),
                                                          worst_today=float(e_today.max()), worlds_over=over)


def judge(e_new, e_today, e_plant=None, bitwise=False):
    """(passes, stats) for one quantity's per-world errors ([n] each); bitwise: the changed code's outputs are today's bit for bit
    (then e_plant may be None)"""
    e_new, e_today = e_new.detach().double().flatten().cpu(), e_today.detach().double().flatten().cpu()
    assert e_new.shape == e_today.shape and e_new.numel() > 0, (tuple(e_new.shape), tuple(e_today.shape))
    assert bitwise or e_plant is not None, "a change that is not bit for bit needs its planted fault (e_plant)"
    ok, st = _rule(e_new, e_today)
    st["bitwise"] = bool(bitwise)
    if e_plant is not None:
        e_plant = e_plant.detach().double().flatten().cpu()
        assert e_plant.shape == e_today.shape, (tuple(e_plant.shape), tuple(e_today.shape))
        plant_ok, st["plant"] = _rule(e_plant, e_today)
        st["plant_refused"] = not plant_ok
        ok = ok and not plant_ok
    return bool(bitwise) or ok, st
