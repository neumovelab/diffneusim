"""The GCOT warm-start chain's parent check (2026-11-22; a design direction: train the speed sweep as warm-start chains outward
from cold roots, each speed from the FINAL checkpoint of the nearest finished speed). train_tw14.py calls it when D16_TW_CHAIN=GCOT; without
that switch its old rule stands (no warm start in a parent's ancestry).

A chain link may start from a parent checkpoint only if the parent's run (its run_config.json env_vars):
  - had no kickstart and no imitation;
  - was a COLD root (no SUITE_INIT_CKPT) or itself a GCOT chain link (D16_TW_CHAIN=GCOT), whose own parent this same check accepted when it
    trained, so the whole chain reaches a cold root by induction (the pattern of the S290 exception in train_tw14.py);
  - trained with the same seed and world count (run_config 'seed', config n_env) as the child's --seed / --n-env, and
  - trained with the SAME change set as the child, except the speed schedule (TASKWALK_V_*, TASKWALK_LOG_VTGT_EVERY), the warm-start and
    checkpoint bookkeeping (SUITE_*, TW14_EMA_RESTART / DRY_EPOCHS / PARSE_ONLY, D16_TW_CHAIN) and host paths (trees, case, extension caches).
Missing and empty values are the same (an unset knob is recorded as absent)."""

PREFIXES = ("TASKWALK_", "DN_", "SAPO_", "LEARN_", "FULLBODY_", "E0_ENV14_", "E0_ENGINE14", "X14_", "D16_BODY", "D16_TW_RESET",
            "DN_FK_COMPILE", "TW14_")
# SUITE_* are bookkeeping only (the init checkpoint, the save cadence, the dnrec skip, the wall-clock checkpoint); of train_tw14's own TW14_*
# knobs, FREEZE_ALPHA / FREEZE_OBS_RMS / LR_SCHED change training and stay compared, DRY_EPOCHS / PARSE_ONLY / EMA_RESTART are exempt
EXEMPT_PREFIXES = ("TASKWALK_V_", "SUITE_")
EXEMPT_KEYS = {"TASKWALK_LOG_VTGT_EVERY", "D16_TW_CHAIN", "D16_TREE", "D16_CASE", "E0_TREE14", "E0_MUSCLE_CASE", "TORCH_EXTENSIONS_DIR",
               "TW14_EMA_RESTART", "TW14_DRY_EPOCHS", "TW14_PARSE_ONLY"}


def compared(k):
    return k.startswith(PREFIXES) and not k.startswith(EXEMPT_PREFIXES) and k not in EXEMPT_KEYS


def argv_value(argv, flag):
    """the value after FLAG in an argv list (the suite's --seed / --n-env), None when absent"""
    return argv[argv.index(flag) + 1] if flag in argv else None


def parent_ok(parent_rc, env, argv):
    """(ok, reason) for a parent's whole run_config.json (dict) against the child's environment and argv: the env rules above, plus the
    same seed (run_config 'seed' against the child's --seed) and the same world count (config n_env against --n-env), which the suite
    takes from its argv, not from the environment."""
    parent_env = parent_rc["env_vars"]
    for flag, have in (("--seed", parent_rc.get("seed")), ("--n-env", parent_rc.get("config", {}).get("n_env"))):
        want = argv_value(argv, flag)
        if want is None or have is None or int(want) != int(have):
            return False, f"{flag}: parent run {have!r}, child {want!r} (a chain keeps one seed and one world count)"
    if parent_env.get("SAPO_KICKSTART_CKPT"):
        return False, f"the parent's run had SAPO_KICKSTART_CKPT={parent_env['SAPO_KICKSTART_CKPT']!r}"
    if parent_env.get("DN_IMITATION", "0") not in ("", "0"):
        return False, f"the parent's run had DN_IMITATION={parent_env['DN_IMITATION']!r}"
    if parent_env.get("SUITE_INIT_CKPT") and parent_env.get("D16_TW_CHAIN") != "GCOT":
        return False, "the parent was warm-started outside the GCOT chain (SUITE_INIT_CKPT set without D16_TW_CHAIN=GCOT)"
    diff = sorted(k for k in set(parent_env) | set(env) if compared(k) and (parent_env.get(k) or "") != (env.get(k) or ""))
    if diff:
        return False, "the parent's change set differs from the child's beyond the speed schedule: " + ", ".join(
            f"{k}: parent {parent_env.get(k)!r} child {env.get(k)!r}" for k in diff[:8])
    return True, ("cold root" if not parent_env.get("SUITE_INIT_CKPT") else f"chain link (its parent {parent_env['SUITE_INIT_CKPT']})")
