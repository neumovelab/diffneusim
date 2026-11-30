"""InstantMimic's G1 BeyondMimic evaluate protocol on our engine's port of the side-kick task (arm A2).

Source: InstantMimic 947430ee, `src/instantmimic/envs/unitree_g1/tasks/beyondmimic_tracking/evaluate.py`
(`evaluate_checkpoint`). The loop below is theirs with our env's interface (docs/training/campaigns/g1/a2-env-interface.md):
  - reset every world (the caller seeds right before, as their `env.reset(seed=seed)` does: see `set_seed`);
  - per step: `snapshot_benchmark_reference()` BEFORE `env.step`, the mean action, `env.step`, the reward summed over the
    worlds still active before the step, `get_benchmark_robot_state()` AFTER the step, then `accumulator.update` and
    `accumulator.mark_dones`;
  - until every world's episode is done (its first terminated or truncated); a RuntimeError if any is unfinished at
    `max_steps` (theirs: `env.max_episode_length`, 500 at 10 s / 0.02 s).
The accumulator, the metrics, the success definition (time-out without termination) and the aggregation (per-episode temporal
mean, then the mean over episodes) are their vendored `metrics.py`, unchanged; the thresholds are their vendored
`benchmark_protocol.py` (third_party/instantmimic_947430ee).

As in theirs, `get_benchmark_robot_state()` is read after `step`, so on a world's done step (and on a motion-end rewrite step)
it scores the state the env holds after its internal reset or rewrite, against the reference snapshotted before the step. Their
env runs forward kinematics inside `_reset_idx` (beyondmimic_tracking_env.py:863-885), so the env must return that same
post-reset state.

`act_mean(actor_obs_raw) -> [n, 29]` is the agent's mean action on the env's raw actor observation (the agent normalises
inside). The batch CLI is tools/g1_seconds/a2_eval_batch.py; `score_run` below is its body."""
from __future__ import annotations

import hashlib
import json
import pathlib
import random
import re
import sys
import time

import numpy as np
import torch

_V = pathlib.Path(__file__).resolve().parents[1] / "third_party" / "instantmimic_947430ee"
sys.path.insert(0, str(_V))
from instantmimic.envs.unitree_g1.tasks.beyondmimic_tracking import benchmark_protocol as _P  # noqa: E402
from instantmimic.envs.unitree_g1.tasks.beyondmimic_tracking import metrics as _M  # noqa: E402

sys.path.remove(str(_V))
assert pathlib.Path(_M.__file__).resolve().is_relative_to(_V.resolve()), _M.__file__
assert pathlib.Path(_P.__file__).resolve().is_relative_to(_V.resolve()), _P.__file__

BeyondMimicBenchmarkAccumulator = _M.BeyondMimicBenchmarkAccumulator
BenchmarkReference = _M.BenchmarkReference
EVALUATION_EPISODES = _P.EVALUATION_EPISODES
meets_quality_threshold = _P.meets_quality_threshold

TRACKED_BODIES = 14
ROBOT_KEYS = ("body_position_world", "body_quaternion_world", "joint_velocity")
CHECKPOINT_RE = re.compile(r"^checkpoint_iter_(\d+)\.pt$")


def set_seed(seed: int) -> None:
    """Their `rl.runtime.set_seed` (random, numpy, torch, every CUDA device); their `env.reset(seed=)` seeds numpy and torch
    the same way (direct_rl_env.py:3264-3284). Our env must draw its reset perturbation and observation noise from these
    global streams for a re-seed to take effect; `score_run` checks that it did."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _check_reference(ref: dict, n: int, act_dim: int) -> BenchmarkReference:
    shapes = dict(body_position_world=(n, TRACKED_BODIES, 3), body_position_relative_world=(n, TRACKED_BODIES, 3),
                  body_quaternion_relative_world=(n, TRACKED_BODIES, 4), joint_velocity=(n, act_dim))
    assert set(ref) == set(shapes), sorted(ref)
    for k, s in shapes.items():
        assert tuple(ref[k].shape) == s, (k, tuple(ref[k].shape), s)
    # Their snapshot clones (beyondmimic_tracking_env.py:904-915); cloning here keeps it pre-step whatever the env returns.
    return BenchmarkReference(**{k: v.clone() for k, v in ref.items()})


def _check_robot(robot: dict, n: int, act_dim: int) -> dict:
    shapes = dict(body_position_world=(n, TRACKED_BODIES, 3), body_quaternion_world=(n, TRACKED_BODIES, 4),
                  joint_velocity=(n, act_dim))
    assert set(robot) == set(shapes), sorted(robot)
    for k, s in shapes.items():
        assert tuple(robot[k].shape) == s, (k, tuple(robot[k].shape), s)
    return robot


@torch.no_grad()
def evaluate(env, act_mean, *, max_steps: int = 500) -> dict:
    """Their evaluate loop on an evaluate-mode env (1,024 worlds, sampling "start", pushes off, observation and reset noise on,
    the run's DR). Returns their finalize() metrics (success_rate, mpkpe, r_mpkpe, joint_vel_error, ee_pos_error,
    ee_ori_error) plus their episode_reward_mean, steps, meets_quality_threshold and protocol name, and the sha256 of the
    reset actor observation (to check a re-seed across checkpoints)."""
    for name in ("snapshot_benchmark_reference", "get_benchmark_robot_state", "benchmark_end_effector_indices"):
        assert hasattr(env, name), f"env does not implement the benchmark API: {name}"
    assert isinstance(max_steps, int) and max_steps > 0, max_steps
    n, act_dim = int(env.n), int(env.act_dim)
    obs = env.reset_all()
    actor = obs["actor"]
    assert tuple(actor.shape) == (n, env.actor_obs_dim), tuple(actor.shape)
    reset_sha = hashlib.sha256(actor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    dev = actor.device
    accumulator = BeyondMimicBenchmarkAccumulator(num_envs=n, end_effector_indices=env.benchmark_end_effector_indices,
                                                  device=dev)
    episode_returns = torch.zeros(n, device=dev)          # theirs: the default dtype (float32)
    steps = 0
    while not bool(torch.all(accumulator.done).item()):
        if steps >= max_steps:
            unfinished = int(torch.count_nonzero(~accumulator.done).item())
            raise RuntimeError(f"{unfinished} episodes did not finish within {max_steps} steps")
        reference = _check_reference(env.snapshot_benchmark_reference(), n, act_dim)
        actions = act_mean(actor)
        assert tuple(actions.shape) == (n, act_dim) and actions.dtype == actor.dtype, (tuple(actions.shape), actions.dtype)
        active = ~accumulator.done
        out = env.step(actions)
        assert out["terminated"].dtype == torch.bool and out["truncated"].dtype == torch.bool
        assert tuple(out["reward"].shape) == (n,), tuple(out["reward"].shape)
        episode_returns.add_(out["reward"].reshape(-1) * active)
        robot = _check_robot(env.get_benchmark_robot_state(), n, act_dim)
        accumulator.update(reference=reference, robot_body_position_world=robot["body_position_world"],
                           robot_body_quaternion_world=robot["body_quaternion_world"],
                           robot_joint_velocity=robot["joint_velocity"])
        accumulator.mark_dones(terminated=out["terminated"], truncated=out["truncated"])
        actor = out["actor"]
        steps += 1
    metrics = accumulator.finalize()
    return dict(**metrics,
                episode_reward_mean=float(episode_returns.mean().item()),
                meets_quality_threshold=meets_quality_threshold(metrics),
                steps=steps,
                protocol=("mjlab-nightly-side-kick" if n == EVALUATION_EPISODES else "side-kick-custom-episode-count"),
                evaluation_episodes=n,
                reset_actor_obs_sha256=reset_sha)


def checkpoints(run_dir) -> list[tuple[int, pathlib.Path]]:
    """Every `checkpoint_iter_<N>.pt` directly in `run_dir`, sorted by N."""
    found = []
    for p in pathlib.Path(run_dir).iterdir():
        m = CHECKPOINT_RE.match(p.name)
        if m:
            found.append((int(m.group(1)), p))
    assert found, f"no checkpoint_iter_<N>.pt in {run_dir}"
    return sorted(found)


def score_run(env, run_dir, load_act_mean, *, seed: int, out_path, max_steps: int = 500) -> list[dict]:
    """Score every checkpoint of a run with one env built once: per checkpoint, load it (`load_act_mean(path, env)` ->
    `act_mean`), seed, then `evaluate`. Their batch builds a fresh env per checkpoint with the same seed (gym.make, then
    `env.reset(seed=seed)` after the agent is built), so every checkpoint starts from the same reset draw; the reset actor
    observation's sha256 must therefore be the same for every checkpoint, which is asserted (it fails if the env draws its
    reset noise from a private generator that `set_seed` does not reach). Writes one JSON line per checkpoint."""
    rows, first_sha = [], None
    out_path = pathlib.Path(out_path)
    with out_path.open("w") as f:
        for it, path in checkpoints(run_dir):
            act_mean = load_act_mean(path, env)
            set_seed(seed)
            t0 = time.monotonic()
            r = evaluate(env, act_mean, max_steps=max_steps)
            if first_sha is None:
                first_sha = r["reset_actor_obs_sha256"]
            assert r["reset_actor_obs_sha256"] == first_sha, (
                f"checkpoint {path.name}: the reset observation differs from the first checkpoint's after set_seed({seed}); "
                "the env's reset or observation noise does not follow the global seed, so checkpoints are not scored on the "
                "same draw as their evaluate does")
            row = dict(iteration=it, checkpoint=path.name, seed=seed, eval_wall_s=round(time.monotonic() - t0, 2), **r)
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
            print(f"iter {it}: mpkpe {r['mpkpe']:.4f} success {r['success_rate']:.4f} ({row['eval_wall_s']} s)", flush=True)
    return rows
