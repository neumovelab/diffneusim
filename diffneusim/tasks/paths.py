"""The two training paths, chosen by one setting, DN_PATH.

  fused  (the default) the speed settings below: a task's unset speed settings take them.
  paper  the task's own settings and nothing else; the paper's task files set DN_PATH = "paper", so they replay the paper's runs bit for
         bit (on the same GPU model, OMP_NUM_THREADS and compile-cache state; see diffneusim.run_env).

A setting the task sets itself always wins. Every run prints its path at start ("[path] ...") and records DN_PATH and every added setting in
the run's task.toml. The fused sets are the paper's own speed settings for each trainer: the imitation runs used all of them; the walking
runs used all but --tw1-m1c and DN_FK_POINTWISE, which fused adds (1.11x on walking x016.1 in the release's throughput check). Where fused
adds a setting the paper's run did not use, it is not bitwise with DN_PATH=paper and its runs diverge from the paper path's, as reruns do:
each addition computes the same function to float32 rounding (the release check: the kinematics within 3.2 eps32 of eager, as the paper's
own compiled kinematics, with no contact decision changed; the compiled critic within 5.2 eps32). The fused
reward node (E0_ENV14_REW14) turns itself off for a configuration it does not support (env14.rew14_default), so it is not listed here.
"""

PATHS = ("fused", "paper")

FUSED = {
    "imitation": {
        "E0_ENGINE14": "1", "E0_ENV14_GLUE": "1", "E0_ENV14_EQUIL14": "1", "E0_REW14_SKIP_ENV_ACT": "1",
        "DN_FK_COMPILE": "1", "DN_TWIST_COMPILE": "1", "DN_FK_POINTWISE": "1",
        "E0_P3": "1", "E0_P4": "1", "E0_P4B": "1", "E0_P4_P3MODE": "graph", "E0_P4_CHECK": "", "E0_P4_STATS": "0", "P4_OUT": "{out}/p4",
        "E0SPEED_LEVERS": "m1c",
    },
    # walking: the D16 engine switches the walking trainer requires (its only engine path; REW14 off: the fused reward node does not
    # support task walking) and the speed settings
    "walking": {"E0_ENGINE14": "1", "E0_ENV14_GLUE": "1", "E0_ENV14_ACT14": "1", "E0_ENV14_KINLATCH": "1", "E0_ENV14_GROUND14": "1",
                "E0_ENV14_NO_OLD": "1", "E0_ENV14_EQUIL14": "1", "E0_ENV14_REW14": "0", "DN_FK_COMPILE": "1", "DN_FK_POINTWISE": "1"},
}
FUSED_ARGS = {"walking": ["--tw1-m1c"]}


def path_of(settings):
    p = settings.get("DN_PATH", "fused")
    assert p in PATHS, f"DN_PATH={p!r}: one of {PATHS}"
    return p


def fused_settings(trainer, settings):
    """the settings DN_PATH=fused adds for this trainer: the trainer's fused set minus what the task sets itself, and minus a key that
    conflicts with the task's own choices (named in the run's [path] line)"""
    add = {k: v for k, v in FUSED.get(trainer, {}).items() if k not in settings}
    if trainer == "imitation":
        if settings.get("DN_IM_MIMIC", "0") == "1" and "DN_MIMIC_COMPILE" not in settings:
            add["DN_MIMIC_COMPILE"] = "1"
        if settings.get("E0_ENV14_ACT14", "0") == "1":   # one owner of the activation: env14's own (ACT14) or the reward node's skip
            add.pop("E0_REW14_SKIP_ENV_ACT", None)
    return add


def fused_args(trainer, args):
    return [a for a in FUSED_ARGS.get(trainer, []) if a not in args]


def resolve(trainer, settings, args):
    """(settings, args, added settings, added args) for the task's DN_PATH; DN_PATH itself is always recorded"""
    p = path_of(settings)
    add, add_args = (fused_settings(trainer, settings), fused_args(trainer, args)) if p == "fused" else ({}, [])
    return {**add, **settings, "DN_PATH": p}, add_args + list(args), add, add_args


def describe(path, add, add_args):
    if path == "paper":
        return ("[path] paper-exact: the task's own settings only (bit for bit with the paper's runs on the same GPU model, "
                "OMP_NUM_THREADS and compile cache); DN_PATH=fused for the fast path")
    extra = ", ".join([f"{k}={v}" for k, v in sorted(add.items())] + add_args)
    return (f"[path] fused: added {extra or 'nothing (the task sets every speed setting)'}"
            + ("; not bitwise with DN_PATH=paper, which replays the paper's settings exactly" if extra else ""))


def announce(entry):
    """the start line of an entry point started directly (not through python -m diffneusim.run): its path, or that no path was resolved"""
    import os
    p = os.environ.get("DN_PATH")
    print(f"[path] {entry}: " + (f"DN_PATH={p}" if p else "no DN_PATH (started directly, the code defaults apply; run a task through "
                                 "python -m diffneusim.run for the fused path)"), flush=True)
    if not p:                            # a task run printed and recorded its run_env already (Task.run)
        from diffneusim.run_env import describe as env_line, run_env
        print(env_line(run_env()), flush=True)
