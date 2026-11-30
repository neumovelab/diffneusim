"""feat/d16-taskwalk's training driver: tools/rl_algorithm_suite.py train, run from the tree's root with a cell's env file sourced, plus,
installed right after make_algo with no trainer source edit (as tools/e0speed/learn/train14.py on the E0 branches):
  - the D16 engine: env14.install_from_env (E0_ENGINE14=1, E0_TREE14 = this tree, E0_MUSCLE_CASE the body's case), with the line's switches
    required ON and proved at every control step by env14's own asserts: E0_ENV14_ACT14 (the reward's activation is the engine's op, old_act 0),
    E0_ENV14_KINLATCH (the mirror latch on the D16 contact set, old_contact 0), E0_ENV14_GROUND14 (the reset grounded on the D16 foot geoms),
    E0_ENV14_NO_OLD (old_sim 0), E0_ENV14_EQUIL14 (the reset's fibres at the D16 equilibrium); E0_ENV14_REW14=0 (the fused node refuses
    taskwalk);
  - one reset of every world right after the install: the env's constructor reset them on the old path (the old grounding and the old
    engine's fibre equilibrium) and SapoVec.train does not reset at its start (memory: construction-reset-runs-before-env14-install), so
    without it every world's first episode would start from the old path's state. Asserted: one GROUND14 call for all n worlds.
The imitation ban (PLAN.md 1.2b) is asserted too: no kickstart (SAPO_KICKSTART_*), the clip reset only as ks14t's own (D16_TW_RESET=ks14t_clip,
the design's 11-10 direction: a reset pose is a state value), no other imitation channel, no imitation
(DN_IMITATION), and a warm start (SUITE_INIT_CKPT) only from a checkpoint of this line: its run_config.json must carry this line's
switches and no kickstart and no further warm start (the R cells start from their W parent). A clip RESET in the parent's run is allowed
(the design's 11-10 rule via the review: the reference motion is never tracked; a reset pose is a state value).
The brake is off (the review's decision (A)): TASKWALK_W_BRAKE and _END must be 0.
Every argument after the script's name goes to rl_algorithm_suite.py unchanged."""
import atexit
import json
import os
import pathlib
import sys
import time


def RAW():
    """CLOCK_MONOTONIC_RAW (s): neu's CLOCK_MONOTONIC (perf_counter) is slewed 1-10% and its REALTIME (time.time, the suite's log) stepped
    ~1 s every ~33 s (memory: neu-perf-counter-slow-since-1106); RAW is clean"""
    return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


T_IMPORT = RAW()
from diffneusim._paths import ROOT as ROOT  # (3a) the repo root
# (3a) was: sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "diagnostics")]
import torch  # noqa: E402
from diffneusim.train import rl_algorithm_suite as S  # noqa: E402

KS14T_CLIP = "data/reference/cmu/07_01_loop_fullbody_lspine_ref.npz"   # ks14t's TASKWALK_INIT_REF (its env file), md5 9e7f5d93
# PREREG_S290 Amendment 14 (the review, 11-12): the sprint's RUNNING-state reset, CMU 09_01 (subject 9, a straight run, 3.83 m/s) retargeted
# onto the lspine body with the tool's RUN grounding (one height shift, the flight kept) and looped without the walk-only re-grounding;
# a state sampler only (the reward never reads it), drawn by the same RSI-with-noise path as the walking clip. The md5 is asserted.
RUN_CLIP = ("data/reference/cmu/09_01_loop_fullbody_lspine_ref.npz", "cb4efee048b013de335c63cbb3cf142d")
# RESET-MA / RESET-S11 (11-12, the review; the design's 19:37 "solve the crouch gait"): STRAIGHT-KNEED walking resets, the two lab-derived
# loops the 10-17 survey found human-like at mid-stance (docs-dev/analysis/20261017_0310_reset_pose_0701_vs_s11). On N1-290 (the env's own
# imitation-task mapping): MyoAssist 1.28 m/s, knee landing 5.3 / 40 % 2.2, stance knee > 15 deg in 22 % of frames; subject 11 1.25 m/s,
# 4.5 / 4.5, 42 % (07_01: 1.41 m/s, 27.2 / 17.2, 96 %). State samplers only, drawn by the same RSI-with-noise path; the md5 is asserted.
MYOASSIST_CLIP = ("data/reference/cmu/myoassist_loop_fullbody_lspine_ref.npz", "c1f5d9937e4ac86b9fdf1cf74b1dfc55")
S11_CLIP = ("data/reference/cmu/rajagopal_s11_loop_fullbody_lspine_ref.npz", "2c53864a04845f3a550efddd4fe549bf")
# The pinned running-state reset clips, by D16_TW_RESET value; each drawn exactly as run_clip (the same RSI-with-noise path, TASKWALK_INIT_REF
# set to its path, its md5 asserted). run_clip_1646 (11-14, the design's faster running): CMU 16_46 (subject 16, a run at
# 4.36 m/s, 176 steps/min, step 1.49 m) by 09_01's retarget path, tools/reference/make_run_clip_lspine.sh 16_46 0.55 (b6be53b3a).
RUN_CLIPS = {"run_clip": RUN_CLIP,
             "run_clip_1646": ("data/reference/cmu/16_46_loop_fullbody_lspine_ref.npz", "0c2115d44dfe3fc096d2dac2051956ba"),
             "myoassist_clip": MYOASSIST_CLIP, "s11_clip": S11_CLIP}
# The pinned start-state SETS, by D16_TW_RESET value (11-17; the design's word via the review: predictive walking without human-motion
# initialization, three hard-coded starts "like SCONE"). pose3_scone: tools/d16_taskwalk/pose3/make_pose3.py's three states (SCONE's gait
# start mapped onto this body, its left-right mirror, the standing keyframe at rest), each a 1-frame LOOP clip in the model's own chart. The
# list goes in TASKWALK_INIT_REF; imitation.rsi draws a clip per world with equal probability (DN_CLIP_DRAW=clip) and, on T = 1, returns
# that frame itself (no blend), then the same RSI noise, limit clamp, ground14 and EQUIL14 as every clip reset. The list and every listed
# clip are md5-pinned; no other source of starts is allowed with it.
POSE_SETS = {"pose3_scone": ("data/reference/pose3/pose3_scone.txt", "d7e267ddb8254f464f4dad118f7bc6a1",
                             {"data/reference/pose3/pose3_scone_gait.npz": "3ecf41dbabf85150418f46e3d0545e0f",
                              "data/reference/pose3/pose3_scone_mirror.npz": "eeeeb30d1837db46b0b47cae0038d57d",
                              "data/reference/pose3/pose3_scone_stand.npz": "be0d7f466203245783bb7435840d2175"})}
# The pinned start-state LISTS, by D16_TW_RESET value (11-23; PREREG_S290 Amendment 16's start (b), the review 15:25): a list of many
# 1-frame clips in the pose3 format, drawn exactly as a POSE_SETS list (DN_CLIP_DRAW=clip: a clip per world with equal probability, then
# the same RSI noise, limit clamp, ground14 and EQUIL14). The list's md5 and its MD5SUMS file's md5 are pinned here, and every listed clip's
# md5 must be the one in that MD5SUMS. x016run_states: 256 single-support frames of the x016.1 s5 RUNNING chain's sampled evals (links 1-4,
# 2.90-3.65 m/s; the 2 STALL records skipped: 240 clips), tools/d16_taskwalk/x016run_states.py.
STATE_LISTS = {"x016run_states": ("data/reference/x016run/x016run_states.txt", "cbd4d081fa32d55224d9256bb90fbc8f", "5428303d502f6d5eb5e62ae1e8c791cd")}
from diffneusim.tasks.paths import announce as _announce
_announce("walking trainer")
ON = ("E0_ENGINE14", "E0_ENV14_ACT14", "E0_ENV14_KINLATCH", "E0_ENV14_GROUND14", "E0_ENV14_NO_OLD", "E0_ENV14_EQUIL14", "DN_TASKWALK",
      "DN_MIRROR_SYM")


def check_env():
    """the line's switches, the imitation ban, the brake, the tree, a warm start's ancestry: every assert before any construction"""
    for k in ON:
        assert os.environ.get(k) == "1", f"{k} must be 1 in this line's env file (set explicitly, recorded in run_config)"
    assert os.environ.get("E0_ENV14_REW14") == "0", "E0_ENV14_REW14 must be 0: the fused node refuses taskwalk"
    for k in ("SAPO_KICKSTART_CKPT", "SAPO_KICKSTART_W", "SAPO_KICKSTART_EPOCHS"):
        assert not os.environ.get(k), f"{k} is banned in this line (PLAN.md 1.2b: no reference motion in training)"
    rs = os.environ.get("D16_TW_RESET", "keyframe")
    assert rs in ("keyframe", "ks14t_clip", "diag_states", *RUN_CLIPS, *POSE_SETS, *STATE_LISTS), \
        f"D16_TW_RESET={rs!r}: keyframe, ks14t_clip, diag_states (eval only) or one of {list(RUN_CLIPS) + list(POSE_SETS) + list(STATE_LISTS)}"
    if rs == "diag_states":
        # (11-23; the review / 00:1x, the start-transient analysis) EVAL ONLY: the start states are a list of 1-frame clips cut from a record
        # (GCOT 6.5 ep8450's own steady running, speedc/eval/steady_clips.py), drawn exactly as a POSE_SETS list (DN_CLIP_DRAW=clip, the same
        # RSI noise, clamp, ground14 and EQUIL14). Refused in training (only eval_tw14 / eval_tw14_batched run it), without D16_TW_DIAG=steady_start,
        # unless the list's md5 is D16_TW_DIAG_LIST_MD5 and every listed clip's md5 is the one in the MD5SUMS beside the list.
        import hashlib
        assert False, "D16_TW_RESET=diag_states needs D16_TW_DIAG=steady_start (an eval-only diagnostic)"
        assert pathlib.Path(sys.argv[0]).name in ("eval_tw14.py", "eval_tw14_batched.py"), f"D16_TW_RESET=diag_states is EVAL ONLY, not {sys.argv[0]}"
        lst = pathlib.Path(os.environ["TASKWALK_INIT_REF"])
        got = hashlib.md5(lst.read_bytes()).hexdigest()
        assert got == None, f"{lst}: md5 {got}, D16_TW_DIAG_LIST_MD5 {None!r}"
        sums = dict(reversed(ln.split()) for ln in (lst.parent / "MD5SUMS").read_text().splitlines() if ln.strip())
        for c in (ln.strip() for ln in lst.read_text().splitlines() if ln.strip()):
            got = hashlib.md5(pathlib.Path(c).read_bytes()).hexdigest()
            assert sums.get(pathlib.Path(c).name) == got, f"{c}: md5 {got}, MD5SUMS {sums.get(pathlib.Path(c).name)}"
        for k in ("TASKWALK_INIT_REF_START", "TASKWALK_RSI_MIX_STEPS"):
            assert not os.environ.get(k), f"diag_states: the listed states only ({k})"
    elif rs == "keyframe":
        assert not os.environ.get("TASKWALK_INIT_REF"), "TASKWALK_INIT_REF without D16_TW_RESET=ks14t_clip / a run clip"
    elif rs == "ks14t_clip":
        assert os.environ.get("TASKWALK_INIT_REF") == KS14T_CLIP, (os.environ.get("TASKWALK_INIT_REF"), KS14T_CLIP)
    elif rs in STATE_LISTS:
        import hashlib
        lst, pin, sums_pin = STATE_LISTS[rs]
        assert os.environ.get("TASKWALK_INIT_REF") == lst, (rs, os.environ.get("TASKWALK_INIT_REF"), lst)
        got = hashlib.md5(pathlib.Path(lst).read_bytes()).hexdigest()
        assert got == pin, f"{lst}: md5 {got}, pinned {pin}"
        sp = pathlib.Path(lst).parent / "MD5SUMS"
        got = hashlib.md5(sp.read_bytes()).hexdigest()
        assert got == sums_pin, f"{sp}: md5 {got}, pinned {sums_pin}"
        sums = dict(reversed(ln.split()) for ln in sp.read_text().splitlines() if ln.strip())
        listed = [ln.strip() for ln in pathlib.Path(lst).read_text().splitlines() if ln.strip()]
        assert listed and len(listed) == len(set(listed)), f"{lst}: empty or a clip listed twice"
        for c in listed:
            got = hashlib.md5(pathlib.Path(c).read_bytes()).hexdigest()
            assert sums.get(pathlib.Path(c).name) == got, f"{c}: md5 {got}, MD5SUMS {sums.get(pathlib.Path(c).name)}"
        for k in ("TASKWALK_INIT_REF_START", "TASKWALK_RSI_MIX_STEPS"):
            assert not os.environ.get(k), f"{rs}: the pinned list only, no RSI pool curriculum ({k})"
    elif rs in POSE_SETS:
        import hashlib
        lst, pin, clips = POSE_SETS[rs]
        assert os.environ.get("TASKWALK_INIT_REF") == lst, (rs, os.environ.get("TASKWALK_INIT_REF"), lst)
        got = hashlib.md5(pathlib.Path(lst).read_bytes()).hexdigest()
        assert got == pin, f"{lst}: md5 {got}, pinned {pin}"
        listed = [ln.strip() for ln in pathlib.Path(lst).read_text().splitlines() if ln.strip()]
        assert listed == list(clips), f"{lst} lists {listed}, pinned {list(clips)}"
        for c, m in clips.items():
            got = hashlib.md5(pathlib.Path(c).read_bytes()).hexdigest()
            assert got == m, f"{c}: md5 {got}, pinned {m}"
        for k in ("TASKWALK_INIT_REF_START", "TASKWALK_RSI_MIX_STEPS"):
            assert not os.environ.get(k), f"{rs}: the pinned set only, no RSI pool curriculum ({k})"
    else:
        import hashlib
        clip, pin = RUN_CLIPS[rs]
        assert os.environ.get("TASKWALK_INIT_REF") == clip, (rs, os.environ.get("TASKWALK_INIT_REF"), clip)
        got = hashlib.md5(pathlib.Path(clip).read_bytes()).hexdigest()
        assert got == pin, f"{clip}: md5 {got}, pinned {pin}"
    for k in ("TASKWALK_STATE_PRIOR_FILE", "TASKWALK_PHASE_PRIOR_FILE", "DN_OUT_BIAS_FILE", "DN_SVD_BASIS", "TASKWALK_TRACK",
              "TASKWALK_W_TRACK", "DN_IM_MIMIC"):
        assert not os.environ.get(k) or os.environ.get(k) == "0", f"{k} is banned in this line (an imitation channel; the review's Low item)"
    assert os.environ.get("DN_IMITATION", "0") == "0", "DN_IMITATION is banned in this line"
    for k in ("TASKWALK_W_BRAKE", "TASKWALK_W_BRAKE_END"):
        assert float(os.environ.get(k, "0")) == 0.0, f"{k}: the brake is off (hub 13's decision (A), a stated difference from ks14t)"
    assert pathlib.Path(os.environ["E0_TREE14"]).resolve() == ROOT.resolve(), "E0_TREE14 must be this tree (one engine source)"
    if os.environ.get("SUITE_INIT_CKPT"):   # the R cells: the W parent's checkpoint, whose own run had no reference motion in its training
        import json
        _ck = pathlib.Path(os.environ["SUITE_INIT_CKPT"]).resolve()
        assert _ck.parent.name == "ckpt", f"{_ck}: a suite checkpoint lives in <run>/ckpt/ (SUITE_SAVE_CKPTS)"
        from diffneusim.tasks.legacy_names import translate as _legacy
        _prc = json.loads((_ck.parent.parent / "run_config.json").read_text())
        _prc["env_vars"] = _legacy(_prc["env_vars"])   # a paper run's record carries the development names (MYOLEG_* / JINSIMUL_*); read them as this package's
        _rc = _prc["env_vars"]
        for k in ON:
            assert _rc.get(k) == "1", f"SUITE_INIT_CKPT's run had {k}={_rc.get(k)!r}: not a checkpoint of this line"
        if os.environ.get("D16_TW_CHAIN") == "S290":
            # PREREG_S290 (11-11): ONE further warm start allowed, R290 ep2000's Polyak shadow. The start is R290's checkpoint with only
            # "actor" replaced by its own "actor_ema" (every other entry equal, asserted against the original, which D16_TW_CHAIN_SRC names
            # and whose md5 is pinned); R290's run had no kickstart and no imitation, and its own warm start is W290b ep2000, whose
            # ancestry R290's check_env passed when it trained.
            import hashlib
            import torch
            src = pathlib.Path(os.environ["D16_TW_CHAIN_SRC"]).resolve()
            md5 = hashlib.md5(src.read_bytes()).hexdigest()
            assert md5 == "3e3b6eab1193b90881eedfacba5375a7", f"D16_TW_CHAIN S290 refuses {src} (md5 {md5})"
            A, B = torch.load(src, map_location="cpu", weights_only=False), torch.load(_ck, map_location="cpu", weights_only=False)
            assert set(A) == set(B) and "actor_ema" in A, (sorted(A), sorted(B))
            def eq(x, y):
                if torch.is_tensor(x):
                    return torch.is_tensor(y) and x.shape == y.shape and torch.equal(x, y)
                if isinstance(x, dict):
                    return isinstance(y, dict) and set(x) == set(y) and all(eq(x[t], y[t]) for t in x)
                if isinstance(x, (list, tuple)):
                    return isinstance(y, (list, tuple)) and len(x) == len(y) and all(eq(u, v) for u, v in zip(x, y))
                return x == y
            assert eq(B["actor"], A["actor_ema"]) and not eq(A["actor"], A["actor_ema"]), "the start's actor is not R290's shadow"
            assert all(eq(A[k], B[k]) for k in A if k != "actor"), "the start differs from R290 ep2000 beyond the actor"
            assert not _rc.get("SAPO_KICKSTART_CKPT") and str(_rc.get("SUITE_INIT_CKPT", "")).endswith("W290b_run/ckpt/fullbody_sapo_ep2000.pt"), _rc.get("SUITE_INIT_CKPT")
        elif os.environ.get("D16_TW_CHAIN") == "GCOT":
            # the GCOT warm-start chain (11-22; a design direction): the parent may itself be a chain link; gcot_chain.parent_ok
            # asserts its run had no kickstart / imitation, was a cold root or a GCOT link, and the same change set except the speed schedule
            # (3a) was: sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # this file's folder also under e5_launch's runpy
            from diffneusim.train import gcot_chain
            _ok, _why = gcot_chain.parent_ok(_prc, dict(os.environ), sys.argv)
            assert _ok, f"D16_TW_CHAIN=GCOT refuses {_ck}: {_why}"
            print(f"[tw14] GCOT chain: parent {_ck} accepted ({_why})", flush=True)
        else:
            for k in ("SAPO_KICKSTART_CKPT", "SUITE_INIT_CKPT"):
                assert not _rc.get(k), f"SUITE_INIT_CKPT's run had {k}: imitation (or a further warm start) in its ancestry"


orig_make_algo = S.make_algo


def install(env, steps_num):
    """env14 on the env with the line's switches, then every world reset on the D16 path; returns env14's object"""
    # (3a) was: sys.path.insert(0, str(ROOT / "tools" / "d16" / "e0train14"))
    from diffneusim.env import env14
    e14 = env14.install_from_env(env, steps_num)
    assert e14 is not None and e14.equil_on and not e14.rew14_on, (e14, getattr(e14, "equil_on", None), getattr(e14, "rew14_on", None))
    assert env14.ACT14 and env14.KINLATCH and env14.GROUND14 and env14.NO_OLD
    with torch.no_grad():
        env._reset_envs(None)                     # every world from the D16 path's reset (see the docstring)
    assert e14.count["ground14"] == 1 and e14.count["old_sim"] == 0, dict(e14.count)
    print(f"[tw14] env14 installed on {env.num_envs} worlds, every world reset on the D16 path; counts {dict(e14.count)}; D16_BODY "
          f"{os.environ.get('D16_BODY', '(14x)')}; case {os.environ['E0_MUSCLE_CASE']}", flush=True)
    return e14


EMA = os.environ.get("LEARN_EMA", "0") == "1"


def install_ema(algo):
    """LEARN_EMA=1: the Polyak-averaged actor, a SHADOW for evaluation only, ported verbatim from the driver (tools/e0speed/learn/train14.py
    on main): decay min(0.999, (1 + n) / (10 + n)) per actor update, built at the FIRST actor step (after the suite's warm start has loaded
    the actor) from SUITE_INIT_CKPT's actor_ema when it has one, with the counter continued from the absolute epoch, else from the loaded
    actor. Training never reads it; the checkpoint carries it beside the raw actor (ckpt_payload below). Scored from an EMA copy of the
    checkpoint (actor := actor_ema, as the r1_eval.sh) through eval_tw14.py unchanged."""
    ema, st0, m = {}, algo.actor_opt.step, {"n": None}

    def ema_init():
        off = int(getattr(algo, "epoch_offset", 0))
        ck = os.environ.get("SUITE_INIT_CKPT")
        src = torch.load(ck, map_location="cpu", weights_only=False).get("actor_ema") if ck else None
        if src is not None:
            ema.update({k: v.to(algo.device).clone() for k, v in src.items()})
        else:
            ema.update({k: v.detach().clone() for k, v in algo.actor.state_dict().items() if v.is_floating_point()})
        # TW14_EMA_RESTART=1 (11-22, the GCOT warm chain): a warm cell restarts the shadow's counter at 0, so the shadow it is scored from
        # averages like a cold cell of the same length instead of over the parent's climb (time constant about n / 9 epochs at an absolute n)
        m["n"] = 0 if (ck and os.environ.get("TW14_EMA_RESTART") == "1") else off
        print(f"[tw14] ema shadow from {'the checkpoint actor_ema' if src is not None else 'the actor'}, counter {m['n']}"
              f"{' (TW14_EMA_RESTART: restarted, absolute epoch ' + str(off) + ')' if m['n'] != off else ''}", flush=True)

    def step(*x, **kw):
        if m["n"] is None:
            ema_init()
        out = st0(*x, **kw)
        d = min(0.999, (1 + m["n"]) / (10 + m["n"]))
        with torch.no_grad():
            for k, v in algo.actor.state_dict().items():
                if k in ema:
                    ema[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
        m["n"] += 1
        return out
    algo.actor_opt.step = step
    algo._learn_ema = ema


# THE DEFAULT PATH (the review for the design brief, 11-11: a speed-up lands once in the shared training path and is every run's default): the
# captured window (--tw1-capture) with the reset pool (--tw1-pool), both gated bitwise to the eager loop (TW1 S2a / S2b's gates; the
# Python-side schedules under replay: PREREG_CAPSCHED). On the CUDA backend; the CPU backend (the Mac's dry runs) has no CUDA graphs, so
# there the default is the eager loop. --tw1-eager: the eager loop on CUDA, for debugging only. --tw1-capture / --tw1-pool stay accepted.
_CUDA = os.environ.get("E0_ENV14_BACKEND", "cuda") == "cuda"
TW1 = {"log_cmd": False, "log_w": False, "on": _CUDA, "W": None, "m1c": False, "tf32": False, "critic_iters": None, "k2": False, "no_final_eval": False, "stamps": None,
       "pool": _CUDA}
# --tw1-capture, and S2c's --tw1-m1c / --tw1-tf32 / --tw1-critic-iters N (PREREG_TW1_S2c.md): explicit arguments, stripped before the
# suite's argv; run_config's tw1_capture record carries them (4e / 4d' are SapoVec's own SAPO_ switches, recorded by prefix).
# The clock's two (the review, 11-10: training + evaluation <= 10 min, measured from the launch command to the verdict file), neither changes
# the training:
#   --tw1-stamps PATH   CLOCK_MONOTONIC_RAW stamps to PATH at exit: the import, the algo built, train() entered / left, and every epoch's
#                       callback entered / left with its step count (the loop's cost per epoch = entry - the previous exit; the callback's
#                       own = its logging and checkpoint saves)
#   --tw1-no-final-eval the suite's end-of-run eval (a second env built with env14 installed, then one deterministic episode of the LIVE
#                       actor) is skipped: it is not the registered reading (the shadow, sampled, 8 starts: eval_verdict.py); the metrics
#                       it would write are NaN / 0 with final_eval_skipped True
DRY = 0      # TW14_DRY_EPOCHS (wrap_dry), read in __main__ only: the tools that import this module (the gate's window, the census) never cut
ST = {"import": T_IMPORT, "env_built": None, "algo_core": None, "e14_installed": None, "tw1_installed": None, "algo_built": None, "train_entry": None, "train_exit": None, "cb_entry": [], "cb_exit": [], "steps": [],
      "final_eval_s": None, "exit": None}


def write_stamps():
    ST["exit"] = RAW()
    pathlib.Path(TW1["stamps"]).write_text(json.dumps(ST))


def wrap_train(algo):
    """--tw1-stamps: the epoch callback's entry and exit stamped (RAW); the suite's callback runs unchanged in between"""
    tr = algo.train

    def train(*x, callback=None, **kw):
        ST["train_entry"] = RAW()

        def cb(epoch, step_count, *r, **k):
            ST["cb_entry"].append(RAW())
            ST["steps"].append(int(step_count))
            out = callback(epoch, step_count, *r, **k) if callback is not None else None
            ST["cb_exit"].append(RAW())
            return out
        out = tr(*x, callback=cb, **kw)
        ST["train_exit"] = RAW()
        return out
    algo.train = train


def wrap_dry(algo, epochs, n):
    """TW14_DRY_EPOCHS=N (the review 11-12, the cell runner's dry start inside the claim, for a cell whose key has no certificate): the
    cell's own command at its PRODUCTION epoch count, stopped after the suite's callback for epoch N returns. cfg.epochs and SapoVec's
    max_epochs stay the run's, so every schedule and assert keyed on them is the run's (A13c died at epoch 1's callback on
    SUITE_SAVE_CKPTS_EVERY % (epochs // 50); a smoke at a smaller epoch count passes that assert). Start-up, the first N updates and the
    suite's per-epoch callback run; then the CUDA device is synchronised (an asynchronous kernel fault raises here, rc != 0) and the
    process leaves with os._exit(0): no atexit (the stamps), no final eval, no checkpoint past what the callback itself saved (so the
    caller gives it an --out-dir of its own).
    Under the captured window (mode "graph") the dry start must reach the FIRST REPLAY (the review, 11-12): tonight's taskwalk windows
    read {eager 3, graph 5}, so the first replay is epoch index 3 (N = 4), where the g999 died (an illegal memory access right after
    the record) and where A11c / A14's gate differences enter. A replayed epoch is tw1_gate_gpu's own test (W.graphs is not None at the
    epoch's callback); with none by epoch N the dry start fails (rc != 0) instead of passing a path it never ran."""
    assert 1 <= n < epochs, f"TW14_DRY_EPOCHS={n} must be in [1, the run's {epochs} epochs)"
    tr, need_replay, rep = algo.train, TW1["on"] and TW1.get("window_mode", "graph") == "graph", []

    def train(*x, callback=None, **kw):
        def cb(epoch, step_count, *r, **k):
            out = callback(epoch, step_count, *r, **k) if callback is not None else None
            W = TW1["W"]
            if W is not None and W.graphs is not None:
                rep.append(epoch + 1)
            if epoch + 1 == n:
                torch.cuda.synchronize()
                assert rep or not need_replay, (f"TW14_DRY_EPOCHS={n}: no replayed window by epoch {n} under the captured window; the dry "
                                                f"start must reach the first replay (raise N)")
                win = dict(W.windows) if W is not None else None                       # the review: the window counts and the
                pool = W.pool.n_builds if W is not None and W.pool is not None else None  # pool's builds, so a pass shows the pool replayed
                print(f"[tw14] dry epochs: {n} of {epochs} done (steps {int(step_count)}, replayed epochs {rep or 'none'}, windows {win}, "
                      f"reset pool builds {pool}, {RAW() - T_IMPORT:.1f} s after the import); exit 0", flush=True)
                sys.stderr.flush()
                os._exit(0)
            return out
        return tr(*x, callback=cb, **kw)
    algo.train = train


def wrap_log_cmd(algo, env, epochs):
    """--tw1-log-cmd (11-11, after RUN290's frozen ramp): at every logged epoch (the suite's rule: the first, every epochs // 50, the
    last) the command the env actually holds and the speed price the reward actually uses, read off the live objects: env._train_steps,
    the floor / ceiling TW_V_LO / TW_V_HI, the worlds' v_tgt (mean, min, max) and taskwalk.w_speed_max. One host read per logged epoch, so
    the eager loop only (refused under --tw1-capture, whose Python-side schedules are frozen: tools/d16_taskwalk/PREREG_RUN350.md Amendment 1)."""
    tr, tw, every = algo.train, env.taskwalk, max(1, epochs // 50)

    def train(*x, callback=None, **kw):
        def cb(epoch, step_count, *r, **k):
            out = callback(epoch, step_count, *r, **k) if callback is not None else None
            if epoch == 0 or (epoch + 1) % every == 0 or epoch + 1 == epochs:
                v = tw.v_tgt.detach().float()
                print(f"[tw14] cmd ep={epoch + 1} train_steps={env._train_steps} floor={env.TW_V_LO:.5f} ceiling={env.TW_V_HI:.5f} "
                      f"v_tgt mean={float(v.mean()):.5f} min={float(v.min()):.5f} max={float(v.max()):.5f} w_speed_max={float(tw.w_speed_max):.5f}",
                      flush=True)
            return out
        return tr(*x, callback=cb, **kw)
    algo.train = train


def wrap_log_weights(algo, env, epochs):
    """--tw1-log-weights (11-11, PREREG_S290 Amendment 2, S290 from a cold start): at every logged epoch (the suite's rule, as
    --tw1-log-cmd) the schedules the env holds (the TASKWALK_W_* list and its second segments, the command's floor / ceiling ends) and
    the weights the reward multiplies by: the four that R290's recipe ramps (joint limit, passive limit torque, hip rotation, head
    acceleration) and the speed price, each read off the live reward (a weight with a tensor route through that tensor, which is what
    the captured graph reads). Allowed under --tw1-capture: it reads values, it writes nothing, and with no schedule nothing writes them."""
    tr, tw, every = algo.train, env.taskwalk, max(1, epochs // 50)
    names = ("w_joint_limit", "w_limit_torque", "w_hip_rotation", "w_head_accel", "w_speed_max")

    def val(n):
        wt = getattr(tw, "_wt", None)
        return float(wt[n]) if wt is not None and n in wt else float(getattr(tw, n))

    def train(*x, callback=None, **kw):
        def cb(epoch, step_count, *r, **k):
            out = callback(epoch, step_count, *r, **k) if callback is not None else None
            if epoch == 0 or (epoch + 1) % every == 0 or epoch + 1 == epochs:
                print(f"[tw14] weights ep={epoch + 1} w_sched {len(env._tw_w_sched)} w_sched2 {len(getattr(env, '_tw_w_sched2', []))} "
                      f"v_lo_end {env._tw_v_lo_end} v_hi_end {env._tw_v_hi_end} floor={env.TW_V_LO:.5f} ceiling={env.TW_V_HI:.5f} "
                      + " ".join(f"{n}={val(n):.6g}" for n in names), flush=True)
            return out
        return tr(*x, callback=cb, **kw)
    algo.train = train


def install_tw1(algo, env, e14):
    """--tw1-capture: SAPO's actor window as P3's per-slot CUDA graphs on the taskwalk env (TW1 S2a, tools/d16_taskwalk/TW1_S2_DESIGN.md;
    its GPU gate tw1_gate_gpu.py): the window-varying weights through their tensor route, the speed P update at the window boundary,
    extra_state = sapo_capture.TASKWALK_STATE. Bitwise to the eager loop by that gate."""
    from diffneusim.rl import sapo_capture as SC
    tw = env.taskwalk
    names = sorted({n for n, *_ in env._tw_w_sched} | {n for n, *_ in getattr(env, "_tw_w_sched2", [])} | {"w_speed_max"}
                   | ({env._asat_gate["target"]} if getattr(env, "_asat_gate", None) is not None else set()))   # the performance-gated weight moves between windows
    tw.enable_tensor_weights(names, env.device)
    if tw._speed_p is not None:
        tw.defer_speed_p()
    TW1["W"] = SC.install(algo, env, e14, TW1.get("window_mode", "graph"), extra_state=SC.TASKWALK_STATE, pool=TW1["pool"])   # --tw1-pool: S2b, the reset pool; --tw1-window-eager: mode "eager"
    if TW1["W"].pool is not None:                 # the pool's device counters, printed at exit (L290p, 11-10, ran without this print)
        P = TW1["W"].pool
        atexit.register(lambda: print(f"[tw14] reset pool: {P.n_builds} builds, {int(P.resets)} resets, {int(P.reused)} of them a second reset of a world in its window (the row reused)", flush=True))
    print(f"[tw14] TW1 S2a capture installed: SapoWindow {TW1['W'].mode}, extra_state {len(TW1['W'].extra)} paths, tensor weights {names}", flush=True)


def install_freeze(algo, obs_rms, alpha):
    """TW14_FREEZE_OBS_RMS=1 / TW14_FREEZE_ALPHA=1 (opt-in; 11-12 for the review's sprint diagnostic, PREREG_TENDON Amendment 11; unset =
    today's path: this is never called). obs_rms: the observation normaliser is not updated during training. alpha: the temperature takes no
    optimiser step. Both are no-ops set on the INSTANCE (algo.obs_rms.update, algo.alpha_opt.step) BEFORE the capture is installed, so the eager
    loop, the captured window (sapo_capture's obs_rms.update calls run as no-ops while it records) and E5's text-copied _e5_update_alpha (which
    calls self.alpha_opt.step()) all skip them, and the flag is constant for the whole run. A warm start's loaded mean / var / count and
    log_alpha stay as loaded: train() records them at entry and asserts them BITWISE at exit (fail-fast)."""
    assert obs_rms or alpha
    if obs_rms:
        algo.obs_rms.update = lambda arr: None
    if alpha:
        assert hasattr(algo, "alpha_opt") and hasattr(algo, "log_alpha"), "TW14_FREEZE_ALPHA needs SAPO's temperature"
        algo.alpha_opt.step = lambda *a, **k: None
    tr = algo.train

    def train(*x, **kw):
        r = algo.obs_rms
        m0, v0, c0 = r.mean.clone(), r.var.clone(), r.count
        la0 = algo.log_alpha.detach().clone() if alpha else None
        print(f"[tw14] FROZEN for this run: obs_rms {obs_rms} (count {c0:.6g}), alpha {alpha}"
              + (f" (alpha {float(la0.exp()):.4g})" if alpha else ""), flush=True)
        out = tr(*x, **kw)
        if obs_rms:
            assert torch.equal(r.mean, m0) and torch.equal(r.var, v0) and r.count == c0, "the frozen obs_rms moved"
        if alpha:
            assert torch.equal(algo.log_alpha.detach(), la0), "the frozen log_alpha moved"
        print(f"[tw14] FROZEN check at train exit: obs_rms {'bitwise unchanged' if obs_rms else 'not frozen'}, "
              f"alpha {'bitwise unchanged' if alpha else 'not frozen'}", flush=True)
        return out
    algo.train = train


def install_lr_sched(algo, spec):
    """TW14_LR_SCHED (opt-in; 11-12 for the review's step-size diagnostic; unset = the suite's linear anneal, bit-identical): the actor and
    critic learning rates set per epoch here instead of SapoVec.train's "linear" rewrite (lr_schedule switched off). The optimizer step runs in
    Python after the captured window's backward, so a per-epoch change takes effect under capture as the linear anneal does.
      const              both held at their configured values (DN_ACTOR_LR / DN_CRITIC_LR, or SAPO's defaults) for every epoch
      floor:FRAC:EPOCH   linear from the configured peak to FRAC x peak at absolute epoch EPOCH, then held at FRAC x peak
    The epoch is ABSOLUTE (a warm start's epoch_offset added), so a continuation keeps its place in the schedule."""
    parts = spec.split(":")
    assert parts[0] in ("const", "floor") and (len(parts) == 1 if parts[0] == "const" else len(parts) == 3), f"TW14_LR_SCHED={spec!r}"
    frac, e_floor = (float(parts[1]), int(parts[2])) if parts[0] == "floor" else (1.0, 1)
    assert 0.0 < frac <= 1.0 and e_floor >= 1, spec
    assert algo.lr_schedule == "linear", algo.lr_schedule
    algo.lr_schedule = "tw14"
    peak_a, peak_c, sc = float(algo.actor_lr), float(algo.critic_lr), float(getattr(algo, "_actor_lr_scale", 1.0))

    def factor(e):
        return 1.0 + (frac - 1.0) * min(1.0, e / e_floor)

    def set_lr(e):
        f = factor(e)
        for g in algo.actor_opt.param_groups:
            g["lr"] = peak_a * f * sc
        for g in algo.critic_opt.param_groups:
            g["lr"] = peak_c * f
        return f

    tr = algo.train

    def train(*x, callback=None, **kw):
        off = int(getattr(algo, "epoch_offset", 0))
        f0 = set_lr(off)
        print(f"[tw14] lr schedule {spec}: peaks actor {peak_a:.3g} critic {peak_c:.3g}; epoch {off} factor {f0:.4f} "
              f"(actor {peak_a * f0 * sc:.3g}, critic {peak_c * f0:.3g})", flush=True)

        def cb(epoch, step_count, *r, **k):
            out = callback(epoch, step_count, *r, **k) if callback is not None else None
            f = set_lr(off + epoch + 1)               # the next epoch's rate, set before its window
            if (epoch + 1) % 200 == 0:
                print(f"[tw14] lr at epoch {off + epoch + 1}: factor {f:.4f} actor {peak_a * f * sc:.3g} critic {peak_c * f:.3g}", flush=True)
            return out
        return tr(*x, callback=cb, **kw)
    algo.train = train


def wrap_first_update(algo):
    """the launch campaign's measure (23 for the review, 11-11): ONE line per process at the end of its first training epoch (the first after
    a resume too), outside any clock, a print only: FIRST_UPDATE <local time with offset> it=<the epoch's number>"""
    tr, done = algo.train, {"v": False}

    def train(*x, callback=None, **kw):
        def cb(epoch, step_count, *r, **k):
            out = callback(epoch, step_count, *r, **k) if callback is not None else None
            if not done["v"]:
                done["v"] = True
                print(f"FIRST_UPDATE {time.strftime('%Y-%m-%dT%H:%M:%S%z')} it={epoch + 1}", flush=True)
            return out
        return tr(*x, callback=cb, **kw)
    algo.train = train


def make_algo(name, env, cfg, seed):
    algo = orig_make_algo(name, env, cfg, seed)
    ST["algo_core"] = RAW()                       # the start-up split (the review 11-12: the cell's 2-3 min before epoch 1)
    # the engine's tape window is the ALGORITHM's (DN_STEPS_NUM overrides SAPO's steps_num, not cfg's; PREREG_S290 Amendment 3's
    # CHECK probe at H64 hit train14's 'the window's 32 control steps are used' with cfg.steps_num); equal to cfg.steps_num when unset
    # both windows printed, and equal unless DN_STEPS_NUM is set (the review: the fix is a no-op at H32 by construction; the log shows it)
    print(f"[tw14] engine window: algo.steps_num {int(algo.steps_num)} cfg.steps_num {int(cfg.steps_num)} DN_STEPS_NUM "
          f"{os.environ.get('DN_STEPS_NUM', 'unset')}", flush=True)
    if "DN_STEPS_NUM" not in os.environ:
        assert int(algo.steps_num) == int(cfg.steps_num), (algo.steps_num, cfg.steps_num)
    e14 = install(env, int(algo.steps_num))
    ST["e14_installed"] = RAW()
    if EMA:
        install_ema(algo)
    _fz = (False, False)
    if any(_fz):
        install_freeze(algo, *_fz)                # before the capture (install_tw1) and every train() wrapper below
    if TW1["critic_iters"] is not None:
        algo.critic_iterations = int(TW1["critic_iters"])
    if TW1["tf32"]:
        torch.backends.cuda.matmul.allow_tf32 = True
    if TW1["m1c"]:
        algo.critic.compile(dynamic=False)        # the m1c: in place, so the bootstrap runs compiled too
    if TW1.get("e5"):
        algo.enable_critic_overlap()               # after the critic's final form (eager or m1c in place)
    if TW1["k2"]:
        assert e14.foot is not None and env.mirror is not None, "--tw1-k2: the mirror latch on the D16 contact (E0_ENV14_KINLATCH)"
        assert set(e14.foot.bodies) <= set(env._monitor._fk_moving) | set(env._tw_bodies), "the foot bodies must be in the reward's FK"
        env._tw_latch_from_reward = True
    assert not TW1["pool"] or TW1["on"], "--tw1-pool needs --tw1-capture (the pool lives in the SapoWindow)"
    if TW1["on"]:
        install_tw1(algo, env, e14)
        ST["tw1_installed"] = RAW()
    if TW1["log_cmd"]:
        assert not TW1["on"], "--tw1-log-cmd reads the live Python schedules, which --tw1-capture freezes: the eager loop only"
        wrap_log_cmd(algo, env, cfg.epochs)
    if TW1["log_w"]:
        wrap_log_weights(algo, env, cfg.epochs)
    if os.environ.get("TW14_LR_SCHED"):
        install_lr_sched(algo, os.environ["TW14_LR_SCHED"])   # before the stamps wrapper, inside the suite's callback
    wrap_first_update(algo)
    if TW1["stamps"]:
        wrap_train(algo)                          # around whatever train() the installs left
    if DRY:
        wrap_dry(algo, int(cfg.epochs), DRY)      # last: its exit follows the stamps' callback for epoch N
    print(f"[tw14] TW1 switches: k2 {TW1['k2']} capture {TW1['on']} m1c {TW1['m1c']} tf32 {bool(torch.backends.cuda.matmul.allow_tf32)} critic_iterations "
          f"{algo.critic_iterations} freeze_critic_bptt {algo.freeze_critic_bptt} one_bootstrap {algo.one_bootstrap}; no_final_eval "
          f"{TW1['no_final_eval']} stamps {TW1['stamps']} pool {TW1['pool']}", flush=True)
    ST["algo_built"] = RAW()
    return algo


orig_make_env = S.make_env
MADE = {"n": 0}


def make_env(name, cfg, seed, stochastic_init):
    """the suite's make_env (two call sites, rl_algorithm_suite.py train_one) with env14 installed on every env after the first. The first
    is the training env, which make_algo installs. The second is the suite's end-of-run eval env (after algo.train). It ran the D16-trained
    policy on the old engine (the reviewer's H2), and now runs on the D16 engine too, so old_sim 0 holds for the whole process."""
    if MADE["n"] >= 1 and TW1["no_final_eval"]:
        assert ST["train_exit"] is not None or not TW1["stamps"], "--tw1-no-final-eval: a second env before train() returned"
        MADE["n"] += 1
        return None                               # the suite's eval env: not built (eval_and_record below takes None)
    env = orig_make_env(name, cfg, seed, stochastic_init)
    MADE["n"] += 1
    if MADE["n"] == 1:
        ST["env_built"] = RAW()
    if MADE["n"] > 1:
        env._tw_e14 = install(env, cfg.steps_num)
    return env


orig_eval_and_record = S.eval_and_record


def eval_and_record(env_name, env, algo, out_npz, *x, **kw):
    """the suite's end-of-run eval, timed (RAW); skipped under --tw1-no-final-eval (its env was not built)"""
    t = RAW()
    if TW1["no_final_eval"]:
        assert env is None and MADE["n"] == 2, (env, MADE)
        out = dict(eval_return=float("nan"), eval_steps=0, eval_fwd=float("nan"), eval_height_mean=float("nan"), rollout_dnrec="",
                   final_eval_skipped=True)
    else:
        out = orig_eval_and_record(env_name, env, algo, out_npz, *x, **kw)
    ST["final_eval_s"] = RAW() - t
    print(f"[tw14] the suite's final eval: {'skipped (--tw1-no-final-eval)' if TW1['no_final_eval'] else 'ran'}, {ST['final_eval_s']:.1f} s "
          f"(RAW)", flush=True)
    return out


orig_write_run_config = S.write_run_config


def write_run_config(out_dir, env, algo, *x, **kw):
    """the suite's run_config, plus TW1's capture record (the argument is stripped from the argv the suite sees)"""
    orig_write_run_config(out_dir, env, algo, *x, **kw)
    p = pathlib.Path(out_dir) / "run_config.json"
    r = json.loads(p.read_text())
    W = TW1["W"]
    r["tw1_capture"] = dict(on=TW1["on"], mode=W.mode if W is not None else None, extra_state=list(W.extra) if W is not None else None,
                            m1c=TW1["m1c"], k2=TW1["k2"], tf32=bool(torch.backends.cuda.matmul.allow_tf32), critic_iterations=int(algo.critic_iterations),
                            freeze_critic_bptt=bool(algo.freeze_critic_bptt), one_bootstrap=algo.one_bootstrap,
                            no_final_eval=TW1["no_final_eval"], stamps=TW1["stamps"], pool=TW1["pool"], e5=TW1.get("e5", False))
    p.write_text(json.dumps(r, indent=2))


orig_payload = S.ckpt_payload


def ckpt_payload(algo, step_count, epoch):
    p = orig_payload(algo, step_count, epoch)
    if getattr(algo, "_learn_ema", None):      # the shadow beside the raw weights (once built); the normalizer stays the raw policy's
        p["actor_ema"] = {k: v.clone() for k, v in algo._learn_ema.items()}
    # D16_TW_CHAIN=GCOT (11-22): the checkpoint's "epoch" is the ABSOLUTE epoch (the warm start's epoch_offset + this run's local epoch). The
    # suite stores the local epoch, which a chain link reads as its epoch_offset and its env step counter (SUITE_INIT_RESUME_ENV_STEPS), so a
    # second link would restart the lr anneal and the command schedule at its parent's local count; eval_tw14 also holds the scheduled weights
    # at this epoch. The local epoch is kept as "epoch_local"; the file name stays local (the suite's).
    if os.environ.get("D16_TW_CHAIN") == "GCOT":
        p["epoch_local"] = int(epoch)
        p["epoch"] = int(epoch) + int(getattr(algo, "epoch_offset", 0))
    return p


if __name__ == "__main__":
    _av, _out = sys.argv[1:], []
    while _av:
        x = _av.pop(0)
        if x == "--tw1-capture":
            TW1["on"] = True
        elif x == "--tw1-eager":                          # debugging only: the eager loop on CUDA
            TW1["on"], TW1["pool"] = False, False
        elif x == "--tw1-m1c":
            TW1["m1c"] = True
        elif x == "--tw1-tf32":
            TW1["tf32"] = True
        elif x == "--tw1-k2":
            TW1["k2"] = True
        elif x == "--tw1-e5":                            # the critic on a side stream during the actor's backward (was e5_launch.py --e5 1)
            TW1["e5"] = True
        elif x == "--tw1-critic-iters":
            TW1["critic_iters"] = int(_av.pop(0))
        elif x == "--tw1-pool":
            TW1["pool"] = True
        elif x == "--tw1-window-eager":                   # 23 for the review 11-12 (A14's waiver): the SapoWindow in mode "eager" with its pool,
            TW1["window_mode"] = "eager"                  # i.e. tw1_gate_gpu's eagerx arm as the training path (the reference the gate compares to)
        elif x == "--tw1-no-pool":                        # the captured window WITHOUT the reset pool (S2a alone: L290s, S290's cells)
            TW1["pool"] = False
        elif x == "--tw1-no-final-eval":
            TW1["no_final_eval"] = True
        elif x == "--tw1-log-cmd":
            TW1["log_cmd"] = True
        elif x == "--tw1-log-weights":
            TW1["log_w"] = True
        elif x == "--tw1-stamps":
            TW1["stamps"] = _av.pop(0)
        else:
            _out.append(x)
    sys.argv = sys.argv[:1] + _out
    assert not (TW1["pool"] and not TW1["on"]), "the reset pool needs the captured window (--tw1-pool without --tw1-capture, or --tw1-eager with --tw1-pool)"
    # the resolved loop, printed before anything else (run_config.json["tw1_capture"] records the same switches at the run's end); since
    # the default flip (ebc2c712a) a command without loop flags runs capture + pool on CUDA, so a record states which loop produced it
    LOOP = dict(backend=os.environ.get("E0_ENV14_BACKEND", "cuda"), capture=TW1["on"], window=TW1.get("window_mode", "graph"), pool=TW1["pool"], k2=TW1["k2"], tf32=TW1["tf32"],
                m1c=TW1["m1c"], critic_iters=TW1["critic_iters"], e5=TW1.get("e5", False))
    print("[tw14] loop: " + " ".join(f"{k} {v}" for k, v in LOOP.items()), flush=True)
    if os.environ.get("TW14_PARSE_ONLY") == "1":          # the caller census (PREREG_CAPSCHED's pin check): the parse alone, nothing built
        print("[tw14] parse-only " + json.dumps(LOOP), flush=True)
        sys.exit(0)
    DRY = int(os.environ.get("TW14_DRY_EPOCHS", "0"))     # wrap_dry: 0 (unset) = the full run
    assert DRY >= 0, DRY
    if DRY:
        print(f"[tw14] dry epochs {DRY}: the run's own command and epoch count, stopped after epoch {DRY}'s callback", flush=True)
    check_env()
    if TW1["stamps"]:
        atexit.register(write_stamps)
    S.make_algo = make_algo
    S.make_env = make_env
    S.eval_and_record = eval_and_record
    S.ckpt_payload = ckpt_payload
    S.write_run_config = write_run_config
    sys.argv = ["diffneusim.train.rl_algorithm_suite"] + sys.argv[1:]
    S.main()

