"""The muscle case's table layout: the arrays the engine uploads (TABLE, in the bindings' order, then a Millard case's law arrays) and which of
them are floating point, the muscle law a case carries, and the dims list the bindings read. The case reader is diffneusim.model.read_case
(load_case here); the shipped cases are models/cases/<body>."""
from diffneusim.model.case import read_case as load_case  # noqa: F401  the one case reader

VALS = ["fmax", "lopt", "lslack", "vmax", "W", "C", "N", "K", "eref", "pe_rest", "pe_eps", "beta", "tau_act", "tau_deact", "tausmooth"]

TABLE = VALS + ["rigid", "site_off", "row_off", "row_dof", "jent_off", "jent_body", "jent_mask", "jent_slot", "site_body", "site_off3",
                "site_moving", "site_cdof_q", "site_slot", "site_coef", "body_jtype", "body_jaxis", "body_cpl_qadr", "body_cpl_coef",
                "lev_off", "slot_parent", "slot_kjt", "slot_qadr", "slot_vadr", "slot_pos", "slot_quat", "g_off", "g_ent", "seed_joints"]

FLOATS = set(VALS) | {"site_off3", "site_coef", "body_jaxis", "body_cpl_coef", "slot_pos", "slot_quat"}

# a Millard 2013 case's law and tables: appended after the 52 arrays the bindings read,
# in this order (k_mus_host.cuh mus_upload_tables a[52 ..], soft14_engine_ext.cu build tabs[44 ..]); a Geyer case has none
MILLARD = ["law", "mset", "pen_h", "lce_min", "pfl_a", "pfl_b", "mc_i", "mc_f", "mc_knot", "mc_sinmax", "pfl_curve"]

FLOATS |= {"pen_h", "lce_min", "pfl_a", "pfl_b", "mc_f", "mc_knot", "mc_sinmax"}

# a case with polynomial paths (a muscle's length a polynomial of its joint coordinates; core/soft/muscle.h section 2p): appended after
# the law's arrays, in this order; a case without one has none. Per muscle [nm + 1] offsets into the terms and the variables; per
# variable its kind (-1 a hinge's coordinate, 0..2 an angle of its ball's Z-X'-Y'' chart), its coordinate's q index (a ball's
# quaternion), its row slot (a ball's first) and its fit box [lo, hi]; per term PATH_POLY_NV exponents (0 past the muscle's own
# variables) and its coefficient (m)
POLY = ["pp_off", "pp_var", "pv_kind", "pv_q", "pv_slot", "pv_box", "pp_exp", "pp_coef"]
FLOATS |= {"pv_box", "pp_coef"}
PATH_POLY_NV, PATH_POLY_DEG, PATH_POLY_TERMS = 8, 8, 2048   # a muscle's polynomial: at most 8 variables, total degree 8, 2048 terms

# a Millard case whose activation has the law's two numbers (core/soft/muscle.h act_min, act_vrest), after those; a case without
# them has none. Per muscle [nm]: the smallest activation in [0, 1), and the share in (0, 1] of the top contraction speed that a muscle
# keeps at no activation
ACT = ["act_min", "act_vrest"]
FLOATS |= set(ACT)

# a case with paths in pieces: a point that is on its muscle's path over part of a coordinate only, a moving point on several polynomials,
# or a path of points across a joint on a curve of several pieces (core/soft/muscle.h section 2v). The last arrays; a case without them has
# none. Per muscle [nm + 1] offsets into its switches; per switch its coordinate's q index, the value from which it is passed and what
# passing it adds to the number of the path in force; per muscle the place of its path number 1 in site_off and jent_off, which then hold
# the muscles' paths number 0 and the others behind them; per slot [nslot + 1] offsets into the rows of its joint's curve, and the rows
# [x0, c0 .. c4] (core/soft/curve14.h)
PIECES = ["sw_off", "sw_q", "sw_at", "sw_add", "sw_path", "crv_off", "crv"]
FLOATS |= {"sw_at", "crv"}


def is_millard(C):
    """the case's muscle law: a Millard case carries "law" = (1, K sets); every Millard array must be there"""
    if "law" not in C:
        assert not any(k in C for k in MILLARD), "a partial Millard case"
        return False
    assert int(C["law"][0]) == 1 and all(k in C for k in MILLARD), "a Millard case needs all of " + ", ".join(MILLARD)
    return True


def path_poly(C):
    """whether the case has a muscle whose length is a polynomial (every POLY array must be there)"""
    if "pp_off" not in C:
        assert not any(k in C for k in POLY), "a partial polynomial-path case"
        return False
    assert all(k in C for k in POLY), "a polynomial-path case needs all of " + ", ".join(POLY)
    assert len(C["pp_off"]) and C["pp_off"][-1] > 0, "a polynomial-path case has a term (a case without one carries none of POLY)"
    return True


def path_poly_dims(C):
    """(the most variables, the highest total degree) of the case's polynomials: the body header's PATH_POLY_NV and _DEG"""
    import numpy as np
    nv = int(np.diff(C["pp_var"]).max())
    deg = int(np.asarray(C["pp_exp"]).sum(axis=1).max())
    return nv, deg


def check_path_poly(C, built, what):
    """a case with polynomial paths runs only on a build whose body header defines D16_BODY_PATH_POLY (gen_body writes it for such a
    case, and only then), so a polynomial is never silently replaced by the site path; built: the build's (nv, deg) or None"""
    has = path_poly(C)
    assert has == (built is not None), (f"{what}: the case {'has' if has else 'has no'} polynomial path and the build "
                                        f"{'does not define' if built is None else 'defines'} D16_BODY_PATH_POLY: regenerate the body "
                                        f"header from this case")
    if has:
        import numpy as np
        nm = int(C["dims"][2])
        assert np.shape(C["pp_off"]) == (nm + 1,) and np.shape(C["pp_var"]) == (nm + 1,), f"{what}: pp_off and pp_var are [nm + 1]"
        nvar, nterm = int(C["pp_var"][-1]), int(C["pp_off"][-1])
        for k, shape in (("pv_kind", (nvar,)), ("pv_q", (nvar,)), ("pv_slot", (nvar,)), ("pv_box", (nvar, 2)),
                         ("pp_exp", (nterm, PATH_POLY_NV)), ("pp_coef", (nterm,))):   # the host check indexes by these sizes
            assert np.shape(C[k]) == shape, f"{what}: {k} is {np.shape(C[k])}, not {shape}"
        for k in POLY:   # the host check reads the arrays as int32 or in the build's float type: a wrong dtype is refused here, not repacked
            kind = np.asarray(C[k]).dtype.kind
            assert kind in ("f" if k in FLOATS else "iu"), f"{what}: {k} is {np.asarray(C[k]).dtype}, {'a floating' if k in FLOATS else 'an integer'} array"
        nv, deg = path_poly_dims(C)
        assert tuple(built) == (nv, deg), (f"{what}: the build's polynomial path widths {tuple(built)}, the case's (variables, degree) "
                                           f"{(nv, deg)}: regenerate the body header from this case")


def act_law(C):
    """whether the case has the activation's two arrays (both, in a Millard case)"""
    has = [k in C for k in ACT]
    assert all(has) or not any(has), "a partial ACT case"
    assert not has[0] or is_millard(C), "act_min and act_vrest are a Millard case's"
    return has[0]


def check_act_law(C, built, what):
    """a case with the activation's two arrays runs only on a build whose body header defines D16_BODY_ACT_LAW (gen_body writes it for
    such a case, and only then), so they are never silently ignored; built: whether the build has it"""
    has = act_law(C)
    assert has == bool(built), (f"{what}: the case {'has' if has else 'has no'} smallest activation or resting contraction speed and the build "
                                f"{'defines' if built else 'does not define'} D16_BODY_ACT_LAW: regenerate the body header from this case")
    if has:
        import numpy as np
        nm = int(C["dims"][2])
        lo, r = (np.asarray(C[k]) for k in ACT)
        assert lo.shape == (nm,) and r.shape == (nm,), f"{what}: act_min and act_vrest are [nm]"
        assert ((lo >= 0) & (lo < 1)).all() and ((r > 0) & (r <= 1)).all(), f"{what}: act_min in [0, 1) and act_vrest in (0, 1]"


def path_pieces(C):
    """whether the case has PIECES' arrays (all of them, or none)"""
    has = [k in C for k in PIECES]
    assert all(has) or not any(has), "a partial PIECES case"
    return has[0]


def npath(C):
    """the case's paths: the muscles, and with PIECES what their switches add"""
    return int(C["dims"][2]) + (int(sum(C["sw_add"])) if path_pieces(C) else 0)


def check_path_pieces(C, built, what):
    """a case with PIECES' arrays runs only on a build whose body header defines D16_BODY_PATH_PIECES (gen_body writes it for such a case,
    and only then), so a switch or a curve is never silently ignored; built: whether the build has it. The kernels trust what is checked here"""
    has = path_pieces(C)
    assert has == bool(built), (f"{what}: the case {'has' if has else 'has no'} muscle paths in pieces and the build "
                                f"{'defines' if built else 'does not define'} D16_BODY_PATH_PIECES: regenerate the body header from this case")
    if not has:
        return
    import numpy as np
    for k in PIECES:   # a wrong dtype is refused here, not repacked
        kind = np.asarray(C[k]).dtype.kind
        assert kind in ("f" if k in FLOATS else "iu"), f"{what}: {k} is {np.asarray(C[k]).dtype}, {'a floating' if k in FLOATS else 'an integer'} array"
    nq, nm, nslot = int(C["dims"][0]), int(C["dims"][2]), int(C["dims"][4])
    off, q, at, add, first, coff, rows = (np.asarray(C[k]) for k in PIECES)
    n = len(q)
    assert off.shape == (nm + 1,) and off[0] == 0 and (np.diff(off) >= 0).all() and off[-1] == n == len(at) == len(add), f"{what}: sw_off, sw_q, sw_at, sw_add"
    assert ((q >= 0) & (q < nq)).all() and np.isfinite(at).all() and (add > 0).all(), f"{what}: a switch has a coordinate, a finite value and a step above 0"
    more = np.array([add[a:b].sum() for a, b in zip(off, off[1:])])
    assert first.shape == (nm,) and (first == nm + np.concatenate([[0], np.cumsum(more)[:-1]])).all(), f"{what}: sw_path does not follow sw_add"
    for k in ("site_off", "jent_off"):
        assert np.shape(C[k]) == (nm + more.sum() + 1,), f"{what}: {k} has {np.shape(C[k])[0]} entries for {nm + more.sum()} paths"
    assert coff.shape == (nslot + 1,) and coff[0] == 0 and (np.diff(coff) >= 0).all() and rows.shape == (coff[-1], 6) and np.isfinite(rows).all(), (
        f"{what}: crv_off is [nslot + 1] into crv's rows [6]")


def law_names(C):
    """the arrays a case adds after the bindings' fixed list: the law's, the polynomial paths', the activation's, then the pieces'"""
    return (MILLARD if is_millard(C) else []) + (POLY if path_poly(C) else []) + (ACT if act_law(C) else []) + (PIECES if path_pieces(C) else [])


def msite_range(C):
    """whether the case has a moving site with its fitted interval (site_moving 2, its interval in site_off3; core/soft/muscle.h msite_hold)"""
    import numpy as np
    sm = np.asarray(C["site_moving"])
    assert set(np.unique(sm).tolist()) <= {0, 1, 2}, f"site_moving holds 0, 1 or 2: {np.unique(sm).tolist()}"
    return bool((sm == 2).any())


def check_msite_range(C, built, what):
    """a case with a moving site's interval runs only on a build whose body header defines D16_BODY_MSITE_RANGE (gen_body writes it for
    such a case, and only then), so an interval is never silently ignored; built: whether the build has it"""
    has = msite_range(C)
    assert has == bool(built), (f"{what}: the case {'has' if has else 'has no'} moving site with an interval and the build "
                                f"{'defines' if built else 'does not define'} D16_BODY_MSITE_RANGE: regenerate the body header from this case")


def law_flags(C):
    """the compile flags a case's law needs (a Geyer case: none, so its build is today's)"""
    return ["-DD16_X14_MILLARD"] if is_millard(C) else []


def bind_dims(C, n=0):
    """The list every binding reads (core/soft/gpu/k_mus_host.cuh MusDim): the case's dims without its KD and NS, the two table lengths, n (the
    test bindings' world count; 0 for the engine, which takes n from its tensors), then the case's KD, which the binding checks against its
    build (mus_case_fits). One builder: a list one entry short reads past its end in C."""
    d = [int(x) for x in C["dims"]]
    assert len(d) == 11, f"a case's dims have 11 entries, got {len(d)}"
    return [d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[9], d[10], int(C["seed_joints"].shape[0]), int(C["g_ent"].shape[0]), int(n), d[7]]
