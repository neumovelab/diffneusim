"""DeepLoco's per-step reference (Peng et al. 2017, anim/MocapStepController.cpp) over a library of single steps, for the
footstep task's tracking arm (TASKWALK_TRACK_PHASE=steps, TASKWALK_STEP_LIBRARY = a tools/steer/build_step_library.py
library.json).

At every new plan step the env asks for the library entry nearest to the body's state (SelectNewMotion ->
BuildPoseMotionFeatures -> FindNearestMotion):
  - the state, in the root's heading frame (NormalizePoseHeading: the root at the origin facing +x), MIRRORED when the plan's
    stance is the left foot (ShouldMirrorPose -> MirrorPoseStance; the plan's p0 and heading direction get their lateral part
    negated, as BuildPoseMotionFeatures does): the stance foot, the swing foot, the swing target p0, and the plan heading
    relative to the root's;
  - against each entry's (right foot start, left foot start, left foot end, end heading) with the library's weights
    (CalcMotionFeatureDist: the squared weighted difference);
  - the nearest entry k is played as clip k for a right stance and as its mirrored copy, clip k + n, for a left stance (DeepLoco
    mirrors the pose it plays, CalcMotionPose; the library ships both copies).
The joints below the root are tracked by task_walk_reward.track_pose_error. DeepLoco's END-EFFECTOR term (CalcRewardStep: each end
effector's position relative to the root in the root's heading frame, against the clip's, x 2 / n_end_effs, inside exp(-5 err)
with the footstep error) is ee_ref() + the env's TASKWALK_STEP_EE: the feet (calcanei; the model is armless, DeepLoco's
IsEndEffector set is every leaf joint), horizontal by default. DeepLoco's vertical is each foot's height above the ground; the
turning retargets skip the loop pipeline's re-grounding, so their floor heights are not comparable, and TASKWALK_STEP_EE_H=1
compares each foot's height above the LOWER foot instead (ee_h_ref(), the definition llc_reward.root_height_above_feet uses).
Without it the swing foot's lift is priced by the knee and ankle angles alone, and llccold marched (a 103-mm lift against the
human clips' 58 at the same speed, docs-dev/deeploco/20261024_0930_llc_cold/marching). Because both sides are root-relative,
DeepLoco's re-anchoring of the clip's root to the character's (UpdateNewStep's
origin transform) is not needed. The joints alone cannot tell a pivoting step from one over a planted foot (2026-10-23, fslibw50:
the pose followed, the stance foot did not pivot); the root-relative feet can. The clip is played over
the plan's nominal step time L / v (the human's at the command), DeepLoco's fixed 0.5-s clock time warp in our speed-commanded
task, and held on its last frame until the step ends. The clips are OPEN (ImitationTask cyclic=False): before 2026-10-24 they were
indexed as closed loops, so the last 1/T of the step and the whole hold blended the last frame 90-96% into the step's FIRST frame.
"""
import json
import math
import pathlib

import torch

from diffneusim.rl.imitation import ImitationTask


def _yaw(q):
    w, x, y, z = q[3], q[4], q[5], q[6]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class StepLibrary:
    def __init__(self, F, w, task=None, meta=None):
        """F (n, 7) the entries' features, w (7,) the weights; task = the ImitationTask holding the 2n clips (load())."""
        self.F, self.w, self.n = F, w, int(F.shape[0])
        assert F.ndim == 2 and F.shape[1] == 7 and w.shape == (7,), (F.shape, w.shape)
        if task is not None:
            assert task.n_clips == 2 * self.n, (task.n_clips, self.n)
        self.task, self.meta = task, meta

    def build_ee(self, monitor, feet):
        """The clips' feet relative to the root, (x ahead, y left) in each frame's root heading frame: (sum_T, 2 feet, 2); and each
        foot's height above the lower of the two, ee_h (sum_T, 2 feet)."""
        q = self.task.ref_q.t().contiguous()                              # (nq, sum_T), the training model's layout
        with torch.no_grad():
            pos, _, _ = monitor.body_poses_subset(q, list(feet), False)
        yaw = _yaw(q)
        c, s = torch.cos(yaw), torch.sin(yaw)
        out = []
        for b in feet:
            d = pos[b][0:2] - q[0:2]
            out.append(torch.stack([c * d[0] + s * d[1], -s * d[0] + c * d[1]], -1))     # (sum_T, 2)
        self.ee = torch.stack(out, 1)                                     # (sum_T, 2, 2)
        z = torch.stack([pos[b][2] for b in feet], 1)                     # (sum_T, 2)
        self.ee_h = z - z.min(1, keepdim=True).values

    def ee_ref(self, phase):
        """(2 feet, 2, n) the reference feet relative to the root at each env's clip and phase."""
        i0, i1, wf = self.task.frame_idx(phase)
        e = self.ee[i0] * (1.0 - wf)[:, None, None] + self.ee[i1] * wf[:, None, None]  # (n, 2, 2)
        return e.permute(1, 2, 0)

    def ee_h_ref(self, phase):
        """(2 feet, n) the reference feet's heights above the lower foot at each env's clip and phase."""
        i0, i1, wf = self.task.frame_idx(phase)
        return (self.ee_h[i0] * (1.0 - wf)[:, None] + self.ee_h[i1] * wf[:, None]).t()

    @classmethod
    def load(cls, path, morph, monitor, device, model_jm):
        path = pathlib.Path(path)
        meta = json.load(open(path))
        assert int(meta["n"]) >= 1 and len(meta["entries"]) == int(meta["n"]), (path, meta["n"])
        F = torch.tensor([e["feat"] for e in meta["entries"]], dtype=torch.float32, device=device)
        w = torch.tensor(meta["weights"], dtype=torch.float32, device=device)
        task = ImitationTask(morph, str(path.parent / "clips.txt"), monitor, device, model_jm=model_jm, cyclic=False)  # single steps
        return cls(F, w, task, meta)

    def features(self, stance_left, stance_xy, swing_xy, p0, plan_heading, root_xy, root_yaw):
        """(m, 7) BuildPoseMotionFeatures for m envs; every argument (2, m) or (m,) world, detached."""
        c, s = torch.cos(root_yaw), torch.sin(root_yaw)
        def loc(p):                                                  # world -> the root's heading frame
            d = p - root_xy
            return c * d[0] + s * d[1], -s * d[0] + c * d[1]
        st, sw, tg = loc(stance_xy), loc(swing_xy), loc(p0)
        h = torch.remainder(plan_heading - root_yaw + math.pi, 2.0 * math.pi) - math.pi
        sg = torch.where(stance_left, -1.0, 1.0).to(h.dtype)         # a left stance is read in the mirrored frame
        return torch.stack([st[0], sg * st[1], sw[0], sg * sw[1], tg[0], sg * tg[1], sg * h], 1)

    def select(self, feat, stance_left):
        """FindNearestMotion: the clip id (k for a right stance, k + n for the mirrored copy) of the nearest entry, (m,)."""
        d = (((feat[:, None, :] - self.F[None]) * self.w) ** 2).sum(-1)    # (m, n)
        k = d.argmin(1)
        return k + torch.where(stance_left, self.n, 0)
