"""The learning test's driver (LEARNING_TEST_PREREG.md): w3c's own entry point, tools/rl_algorithm_suite.py train, run from the
4fd262cd tree's root with w3c's ENV, plus, installed right after make_algo with no trainer source edit:
  - the new engine: env14.install_from_env (E0_ENGINE14=1, E0_TREE14, E0_MUSCLE_CASE; E0_ENV14_GLUE=1 is M4b);
  - the adopted levers: levers.install_from_env (E0SPEED_LEVERS=m1c, M1 compiled in place so state_dict keys are unchanged);
  - the arm's critic change (LEARN_ARM: a0 | a1 | a2 | tf32);
  - the dead-man switch: at every epoch start, if the heartbeat file (LEARN_HEARTBEAT) is older than LEARN_HB_MAX_S, or the
    STOP file exists, save a checkpoint at this epoch and exit with code 3;
  - absolute epochs in every checkpoint (ckpt_payload's epoch + the resume offset), so a resumed segment resumes again.
Every argument after the script's name goes to rl_algorithm_suite.py unchanged.
"""
import os
import pathlib
import sys
import time

# (3a) was: sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "diagnostics"), str(pathlib.Path(__file__).resolve().parents[1])]
import torch  # noqa: E402
from diffneusim.train import rl_algorithm_suite as S  # noqa: E402

from diffneusim.tasks.paths import announce as _announce
_announce("imitation trainer")
ARM = os.environ["LEARN_ARM"]
STOP_AT = int(os.environ.get("LEARN_STOP_AT", "0"))   # the curriculum: save and exit 0 once this absolute epoch is done
assert ARM in ("a0", "a1", "a2", "tf32", "nc", "a1tf32"), ARM   # a1tf32: A1's 4 critic iterations + TF32 (the T4 benchmark's row (ii))
EMA = os.environ.get("LEARN_EMA", "0") == "1"
HB = pathlib.Path(os.environ["LEARN_HEARTBEAT"])
STOP = HB.with_name("STOP")
HB_MAX = float(os.environ.get("LEARN_HB_MAX_S", "300"))
# --e5: the critic on a side stream during the actor's backward (SapoVec.enable_critic_overlap; was e5_launch.py --e5 1). An
# argument, never a setting; consumed here, before the suite parses the rest.
E5 = "--e5" in sys.argv
if E5:
    sys.argv.remove("--e5")
OUT = pathlib.Path(sys.argv[sys.argv.index("--out-dir") + 1])


def apply_arm(algo):
    """the critic changes of board item 5 exactly as T0 priced them (t0_critic.py arm_setup), on the trainer's own objects; plus
    target_critic, which SAPO aliases to the critic (no target network)"""
    if ARM in ("tf32", "a1tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if ARM in ("a0", "tf32"):
        return
    if ARM == "nc":      # "nabla-critic" (NablaMimic's critic, the review): hidden 256-128, one head, ELU, no LayerNorm, Adam (no weight
        torch.backends.cuda.matmul.allow_tf32 = True     # decay), the critic's gradient-norm clip 1.0 (the actor's stays), 5 epochs x 4
        from diffneusim.rl.nets_shac import EnsembleCritic   # minibatches, TF32 (global, as the tf32 arm)
        from diffneusim.rl import sapo_vec
        assert algo.target_critic is algo.critic and algo.num_batch == 4, algo.num_batch
        g0 = algo.critic_opt.param_groups[0]
        c = EnsembleCritic(algo.num_obs, units=(256, 128), activation="elu", device="cuda", n_critics=1)
        c.critics[0] = torch.nn.Sequential(*[m for m in c.critics[0] if not isinstance(m, torch.nn.LayerNorm)])
        assert not any(isinstance(m, torch.nn.LayerNorm) for m in c.modules())
        algo.critic = algo.target_critic = c
        algo.critic_opt = torch.optim.Adam(c.parameters(), betas=g0["betas"], lr=g0["lr"])
        algo.critic_iterations = 5
        cids = {id(q) for q in c.parameters()}
        clip0 = sapo_vec.clip_grad_norm_

        def clip(params, max_norm, *x, **kw):
            params = list(params)
            return clip0(params, 1.0 if params and id(params[0]) in cids else max_norm, *x, **kw)
        sapo_vec.clip_grad_norm_ = clip
        return
    assert algo.target_critic is algo.critic
    algo.critic_iterations = 4                                   # a1 and a2: 16 -> 4 epochs ("it4")
    if ARM == "a2":                                              # "all": + width 256, one head (w256h1), BF16 autocast
        from diffneusim.rl.nets_shac import EnsembleCritic
        g0 = algo.critic_opt.param_groups[0]
        c = EnsembleCritic(algo.num_obs, units=(256, 256), activation="silu", device="cuda", n_critics=1)
        algo.critic = algo.target_critic = c
        algo.critic_opt = torch.optim.AdamW(c.parameters(), betas=g0["betas"], lr=g0["lr"])
        f = c.forward

        def fwd(*x, _f=f, **kw):                                 # T0's autocast, outputs back to f32 for the trainer's buffers
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = _f(*x, **kw)
            return out.float() if torch.is_tensor(out) else type(out)(o.float() for o in out)
        c.forward = fwd


orig_make_algo = S.make_algo


def adj_diag(win, env):
    """(the review, 11-04 06:5x) Window14.check's fail-fast names only the flagged worlds. Wrapped, LOG-ONLY: it reads tensors only when
    check() is about to fail, so a passing run is unchanged. For each flagged world: its flag bits (1 a contact slot not reproduced,
    2 a limit-row count, 4 a bad record), the clip it tracks now and its phase / frame, and over the window's tape records its largest
    ncon / nefc / nlim (the record header: ncon | nefc << 8 | nlim << 16, u8 each) and the control-step slots whose records carry
    kTapeOverflow (bit 0 of the flags word). The world may have reset inside the window, so the clip is the one it tracks at the check."""
    orig = win.check
    L = win.plan["layout"]

    def check():
        bad = torch.nonzero(win.flags).flatten()
        if len(bad):
            task = env.imitation_task
            t = max(win.t, 1)
            for w in bad[:8].tolist():
                hdr = win.rec[:t, :, w, L["hdr"]].contiguous().view(torch.int32)
                fl = win.rec[:t, :, w, L["flags"]].contiguous().view(torch.int32)
                ovs = torch.nonzero(((fl & 1) != 0).any(dim=1)).flatten().tolist()
                c = int(task.clip_id[w]) if task.clip_id.numel() > 1 else 0
                ph, T = float(env.phase[w]), int(task.clip_T[c])
                print(f"[adj_diag] world {w}: flags {int(win.flags[w])}; clip {c} {pathlib.Path(task.clip_paths[c]).name} phase {ph:.4f} "
                      f"~frame {round(ph * (T - 1))} of {T}; over the window's {t} control steps: max ncon {int((hdr & 0xFF).max())} "
                      f"nefc {int(((hdr >> 8) & 0xFF).max())} nlim {int(((hdr >> 16) & 0xFF).max())}; kTapeOverflow at slots {ovs[:10]}",
                      flush=True)
        orig()
    win.check = check


def term_log(env, H):
    """(the review, 11-04 10:4x; the rew14_hook finding) Counts, on the GPU at every control step of the TRAINING path, the envs whose
    episode the height gate ended (term_bad_height), the upright gate ended (term_toppled), and the envs alive below 0.6 m of pelvis
    height (env-steps). It reads them (one host sync) only after the first window (epoch 1), after 10 windows and every 100 windows
    after that. Under E0_TERM=mm a nonzero height / upright count fails the run: the switch is not reaching the path that trains.
    Otherwise log-only (an extra .sum() per step on tensors the env already returns)."""
    acc = torch.zeros(3, dtype=torch.long, device=env.device)
    n = {"s": 0}
    orig = env.step
    mode = getattr(env, "E0_TERM", "")

    def step(actions):
        out = orig(actions)
        d, extra = out[2], out[3]
        acc[0] += extra["term_bad_height"].sum()
        acc[1] += extra["term_toppled"].sum()
        acc[2] += ((env.q[2] < 0.6) & ~d).sum()
        n["s"] += 1
        w = n["s"] // H
        if n["s"] % H == 0 and (w in (1, 10) or w % 100 == 0):
            bh, tp, lo = (int(x) for x in acc)
            print(f"[term] after {w} windows ({n['s']} control steps): ended by height {bh}, by upright {tp}; alive below 0.6 m {lo} "
                  f"env-steps; E0_TERM {mode or 'unset'}", flush=True)
            if mode == "mm":
                assert bh == 0 and tp == 0, f"E0_TERM=mm, but the height / upright gates ended {bh} / {tp} episodes on the training path"
        return out
    env.step = step


def make_algo(name, env, cfg, seed):
    algo = orig_make_algo(name, env, cfg, seed)
    # (3a) was: sys.path.insert(0, os.environ["E0_ENV14_DIR"])
    from diffneusim.env import env14
    e14 = env14.install_from_env(env, cfg.steps_num)
    assert e14 is not None, "E0_ENGINE14=1 is the learning test's engine"
    adj_diag(e14.win, env)
    term_log(env, cfg.steps_num)
    apply_arm(algo)
    from diffneusim.train import levers
    levers.install_from_env(algo)
    if os.environ.get("E0_P3", "0") != "0":   # the P3 (sapo_capture, main f7c12104+): after env14, the arm and the levers; imported only
        from diffneusim.rl import sapo_capture   # when asked, since older E0 trees (w3c 4fd262cd) have no such module
        sapo_capture.install_from_env(algo, env, e14)
    if E5:
        algo.enable_critic_overlap()               # after the critic's final form (m1c in place)
    zg = algo.actor_opt.zero_grad
    n = {"k": 0}

    def zero_grad(*x, **kw):                                     # one call per epoch (SapoVec.train's iteration boundary)
        age = time.time() - HB.stat().st_mtime if HB.exists() else float("inf")
        if age > HB_MAX or STOP.exists():
            ep = getattr(algo, "epoch_offset", 0) + n["k"]
            path = OUT / "ckpt" / f"deadman_ep{ep:04d}.pt"
            path.parent.mkdir(exist_ok=True)
            torch.save(S.ckpt_payload(algo, getattr(algo, "step_count", 0), n["k"]), path)
            print(f"[learn] DEADMAN exit at epoch {ep}: heartbeat age {age:.0f} s, STOP {STOP.exists()}; saved {path}",
                  flush=True)
            sys.exit(3)
        if STOP_AT and getattr(algo, "epoch_offset", 0) + n["k"] >= STOP_AT:   # LEARN_STOP_AT epochs done: save, exit 0
            ep = getattr(algo, "epoch_offset", 0) + n["k"]
            assert ep == STOP_AT, (ep, STOP_AT)
            path = OUT / "ckpt" / f"fullbody_sapo_ep{ep:04d}.pt"
            path.parent.mkdir(exist_ok=True)
            torch.save(S.ckpt_payload(algo, getattr(algo, "step_count", 0), n["k"]), path)
            print(f"[learn] STOP_AT {STOP_AT}: saved {path}; lr actor {algo.actor_opt.param_groups[0]['lr']:.6g}", flush=True)
            sys.exit(0)
        n["k"] += 1
        if getattr(e14, "rew14_on", False) and n["k"] <= 4:   # REW14 took effect: the fused node's forward calls so far
            print(f"[learn] rew14 node calls {e14.rew14.calls} at epoch boundary {n['k']} (H {cfg.steps_num})", flush=True)
        return zg(*x, **kw)
    algo.actor_opt.zero_grad = zero_grad
    if EMA:   # the Polyak-averaged actor, a SHADOW for evaluation only (NablaMimic): decay min(0.999, (1 + n) / (10 + n)) per update
        # Built at the FIRST actor step, after the suite's warm start (SUITE_INIT_CKPT) has loaded the actor: from the checkpoint's
        # actor_ema when it has one, with the counter continued from the absolute epoch (one actor update per epoch), else from the
        # loaded actor. (Until 11-03 17:0x it was built here at install, before the warm start: a resumed run's shadow would have
        # started from the untrained actor. No learning run so far resumed.)
        ema, st0, m = {}, algo.actor_opt.step, {"n": None}
        algo._learn_ema_n = m

        def ema_init():
            off = int(getattr(algo, "epoch_offset", 0))
            ck = os.environ.get("SUITE_INIT_CKPT")
            src = torch.load(ck, map_location="cpu", weights_only=False).get("actor_ema") if ck else None
            if src is not None:
                ema.update({k: v.to(algo.device).clone() for k, v in src.items()})
            else:
                ema.update({k: v.detach().clone() for k, v in algo.actor.state_dict().items() if v.is_floating_point()})
            m["n"] = off
            print(f"[learn] ema shadow from {'the checkpoint actor_ema' if src is not None else 'the actor'}, counter {off}", flush=True)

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
    print(f"[learn] arm {ARM}, ema {EMA}, levers {getattr(algo, '_lv_installed', [])}, env14 glue {e14.glue}, "
          f"critic_iterations {algo.critic_iterations}, rew14 {getattr(e14, 'rew14_on', 'n/a (env14 without REW14)')}", flush=True)
    return algo


orig_payload = S.ckpt_payload


def ckpt_payload(algo, step_count, epoch):                       # the absolute epoch, so a resumed segment resumes again
    p = orig_payload(algo, step_count, epoch)
    p["epoch"] = int(epoch) + int(getattr(algo, "epoch_offset", 0))
    p["learn_arm"] = ARM
    if getattr(algo, "_learn_ema", None):      # the shadow beside the raw weights (once built); the normalizer stays the raw policy's
        p["actor_ema"] = {k: v.clone() for k, v in algo._learn_ema.items()}
    return p


S.make_algo = make_algo
S.ckpt_payload = ckpt_payload
if os.environ.get("E0_P4B") == "1":   # the paper imitation's masked reset, graphed inside the actor window (was p4b_launch.py)
    assert os.environ.get("E0_P4") == "1" and not os.environ.get("E0_P4_CHECK") and os.environ.get("E0_P4_STATS", "0") == "0" \
        and os.environ.get("E0_P4_P3MODE", "graph") == "graph", "the masked reset: E0_P4=1, graph mode, no gate check or stats"
    from diffneusim.train import masked_reset
    masked_reset.install(os.environ["P4_OUT"])
sys.argv = ["diffneusim.train.rl_algorithm_suite"] + sys.argv[1:]
S.main()
