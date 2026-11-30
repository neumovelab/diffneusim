"""The muscle case's table layout: the arrays the engine uploads (TABLE, in the bindings' order, then a Millard case's law arrays) and which of
them are floating point, the muscle law a case carries, and the dims list the bindings read. The case reader is diffneusim.model.read_case
(load_case here); the shipped cases are models/cases/<body>."""
from diffneusim.model.case import read_case as load_case  # noqa: F401  the one case reader

VALS = ["fmax", "lopt", "lslack", "vmax", "W", "C", "N", "K", "eref", "pe_rest", "pe_eps", "beta", "tau_act", "tau_deact", "tausmooth"]

TABLE = VALS + ["rigid", "site_off", "row_off", "row_dof", "jent_off", "jent_body", "jent_mask", "jent_slot", "site_body", "site_off3",
                "site_moving", "site_cdof_q", "site_slot", "site_coef", "body_jtype", "body_jaxis", "body_cpl_qadr", "body_cpl_coef",
                "lev_off", "slot_parent", "slot_kjt", "slot_qadr", "slot_vadr", "slot_pos", "slot_quat", "g_off", "g_ent", "seed_joints"]

FLOATS = set(VALS) | {"site_off3", "site_coef", "body_jaxis", "body_cpl_coef", "slot_pos", "slot_quat"}

# a Millard 2013 case's law and tables (2026-11-05; tools/d16_x14adj/MILLARD14.md): appended after the 52 arrays the bindings read,
# in this order (k_mus_host.cuh mus_upload_tables a[52 ..], soft14_engine_ext.cu build tabs[44 ..]); a Geyer case has none
MILLARD = ["law", "mset", "pen_h", "lce_min", "pfl_a", "pfl_b", "mc_i", "mc_f", "mc_knot", "mc_sinmax", "pfl_curve"]

FLOATS |= {"pen_h", "lce_min", "pfl_a", "pfl_b", "mc_f", "mc_knot", "mc_sinmax"}


def is_millard(C):
    """the case's muscle law: a Millard case carries "law" = (1, K sets); every Millard array must be there"""
    if "law" not in C:
        assert not any(k in C for k in MILLARD), "a partial Millard case"
        return False
    assert int(C["law"][0]) == 1 and all(k in C for k in MILLARD), "a Millard case needs all of " + ", ".join(MILLARD)
    return True


def law_names(C):
    """the arrays a case adds after the bindings' fixed list"""
    return MILLARD if is_millard(C) else []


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
