"""The latent skill model's downstream task (P3): heading and speed commands for a high-level policy that drives the
FROZEN latent decoder. docs/training/campaigns/fullbody/latent-skill-model.md, "P3 implementation".

The task is MuscleVAE's (Feng et al. 2023, arXiv:2312.07340, App. B.3, eq. 45), taken over from ControlVAE (Yao et
al. 2022, arXiv:2210.06063, Sec. 4.3, eq. 25), "the heading control task":

    L_g = w_theta |theta* - theta| + w_v |v* - v| / max(v*, 1),        w_theta = 2.0, w_v = 1.0

theta* in [-pi, pi], v* in [0, 3] m/s. ControlVAE: "We compute theta_h according to the orientation of the character's
root and v as the component of the root's velocity along this direction", the target direction (its released
PlayGround/joystick_playground.py get_loss projects onto the target direction as well). Here theta is the root's yaw
(the ZYX heading DnModelMonitor.yaw_quat divides out, the steering line's `_tw_root_yaw` on feat/steer), the heading
difference is wrapped to [-pi, pi], and v is the root's horizontal world velocity dotted with (cos theta*, sin theta*).

THE COMMAND. Drawn per env at every reset and again every CMD_PERIOD seconds: ControlVAE Sec. 4.2, "the corresponding
goal parameters g changing randomly every 72 steps" at its 20 Hz control rate, i.e. 3.6 s (its released config switches
every 96 frames, 4.8 s; MuscleVAE states no period). The heading is uniform in [-pi, pi) in the world, the speed
uniform in [V_LO, V_HI] (the papers' text ranges; both released playgrounds draw the speed from the set {0, 0, 1, 2, 3}).
The steering line's DeepLoco plan generator (a N(0, 0.25^2) heading step every 0.5 s, 10 % sharp turns) is a different
task and lives only on feat/steer.

THE OBSERVATION (the command relative to the current heading), the released code's target2n_target:
[v*, cos(theta* - theta), sin(theta* - theta)]. It reads the root yaw IN THE GRAPH, as every other observation is: the
steering line measured that a detached heading observation cuts the path by which turning the body changes the error
(feat/steer 3894f120, TASKWALK_HEADING_OBS_COUPLED).

THE FALL PRICE. The papers roll out a learned world model for a fixed horizon with no termination and price a fall by
L_fall = max(h* - h_root, 0), h* = 0.5 m (ControlVAE eq. 23). This env TERMINATES a fall (the body has contact spheres on
the feet only) and SAPO values the state after a fall at 0. With a reward of -L_g <= 0 a fall would then END a stream of
costs, i.e. pay, so the reward carries a per-step survival constant: r = ALIVE - L_g. It is a required knob with no
default (DN_LATENT_TASK_ALIVE): no source gives its value. `alive_bound` is the smallest constant that keeps every
step's reward >= 0 while the body moves no faster than V_HI, so that no state is worth falling from.

EVAL (DN_LATENT_TASK_SCHEDULE="t0:deg0:v0,t1:deg1:v1,..."): from t_i seconds after the reset the command is deg_i
degrees left of the heading the episode started with, at v_i m/s (t0 = 0; piecewise constant), as the steering line's
schedule mode. No random redraw then.

Pure tensor ops, no host sync in reset / advance / obs / reward."""
import math

import torch

from diffneusim.model.monitor import _quat_rotate


def root_yaw(q):
    """(n,) world yaw of the root quaternion q[3:7] (w, x, y, z): the ZYX heading DnModelMonitor.yaw_quat divides out."""
    w, x, y, z = q[3], q[4], q[5], q[6]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_angle(a):
    """a wrapped to [-pi, pi]; differentiable (d/da = 1) away from the cut at +-pi."""
    return torch.atan2(torch.sin(a), torch.cos(a))


def heading_speed_loss(q, qd, heading, speed, w_heading, w_speed):
    """MuscleVAE eq. 45 per env, and its parts: (L_g, |theta* - theta| wrapped, |v* - v|, v). q (nq, n), qd (nv, n);
    the root's linear velocity qd[3:6] is in the root frame, so R(q_root) maps it to the world."""
    err = wrap_angle(heading - root_yaw(q)).abs()
    v_world = _quat_rotate(q[3:7], qd[3:6])
    v = v_world[0] * torch.cos(heading) + v_world[1] * torch.sin(heading)
    dv = (speed - v).abs()
    return w_heading * err + w_speed * dv / speed.clamp_min(1.0), err, dv, v


def alive_bound(w_heading, w_speed, v_hi):
    """The largest L_g over targets v* in [0, v_hi] and root speeds |v| <= v_hi. The heading term is at most w_heading pi;
    the speed term at most (v* + v_hi) / max(v*, 1), which rises on v* <= 1 and falls beyond, so its largest value is
    1 + v_hi at v* = 1 when v_hi >= 1, and 2 v_hi at v* = v_hi otherwise."""
    s = 1.0 + v_hi if v_hi >= 1.0 else 2.0 * v_hi
    return w_heading * math.pi + w_speed * s


def parse_schedule(raw, device):
    """'t0:deg0:v0,t1:deg1:v1,...' -> (t (k,), heading offset in rad (k,), speed (k,)) tensors; t0 = 0, t increasing."""
    pts = [tuple(float(v) for v in p.split(":")) for p in raw.split(",") if p.strip()]
    assert pts and all(len(p) == 3 for p in pts), f"schedule {raw!r}: comma-separated t:deg:v triples"
    assert pts[0][0] == 0.0, f"schedule {raw!r}: the first time must be 0"
    assert all(b[0] > a[0] for a, b in zip(pts, pts[1:])), f"schedule {raw!r}: times must increase"
    assert all(p[2] >= 0.0 for p in pts), f"schedule {raw!r}: speeds must be >= 0"
    return (torch.tensor([p[0] for p in pts], device=device),
            torch.tensor([math.radians(p[1]) for p in pts], device=device),
            torch.tensor([p[2] for p in pts], device=device))


class HeadingSpeedTask:
    """The command state of `num_envs` envs and the task's reward and observation (module doc). The env owns one, calls
    reset(env_ids, q) after a reset pose is in place, reward(q, qd) after the physics, then advance(), then obs(q)."""

    def __init__(self, num_envs, device, rng, control_dt, alive, w_heading=2.0, w_speed=1.0, v_lo=0.0, v_hi=3.0,
                 period=3.6, schedule=None):
        assert control_dt > 0.0 and period > 0.0, (control_dt, period)
        assert 0.0 <= v_lo <= v_hi, (v_lo, v_hi)
        assert w_heading >= 0.0 and w_speed >= 0.0, (w_heading, w_speed)
        self.n, self.device, self.rng, self.dt = int(num_envs), torch.device(device), rng, float(control_dt)
        self.alive, self.w_heading, self.w_speed = float(alive), float(w_heading), float(w_speed)
        self.v_lo, self.v_hi, self.period = float(v_lo), float(v_hi), float(period)
        n = self.n
        self.heading = torch.zeros(n, device=self.device)      # the commanded world yaw (rad)
        self.speed = torch.zeros(n, device=self.device)        # the commanded speed along it (m/s)
        self.t = torch.zeros(n, device=self.device)            # seconds since the reset
        self.t_draw = torch.zeros(n, device=self.device)       # seconds since the last random draw
        self.yaw0 = torch.zeros(n, device=self.device)         # the root yaw at the reset (schedule mode)
        self.schedule = None
        if schedule:
            self.set_schedule(schedule)
        # window statistics (sum |dtheta|, sum |dv|, sum L_g, count), accumulated on the device; pop_stats reads them
        self._acc = torch.zeros(4, device=self.device)

    def set_schedule(self, raw):
        """Eval: replace the random redraw by the schedule `raw` (module doc); None restores the random commands."""
        self.schedule = None if raw is None else parse_schedule(raw, self.device)

    def _draw(self, m):
        h = (2.0 * torch.rand(m, generator=self.rng, device=self.device) - 1.0) * math.pi
        v = self.v_lo + (self.v_hi - self.v_lo) * torch.rand(m, generator=self.rng, device=self.device)
        return h, v

    def _scheduled(self, t, yaw0):
        ts, dh, vs = self.schedule
        i = (torch.searchsorted(ts, t.contiguous(), right=True) - 1).clamp_min(0)
        return wrap_angle(yaw0 + dh[i]), vs[i]

    @torch.no_grad()
    def reset(self, env_ids, q):
        """New commands for the restarting envs `env_ids`; q (nq, n) already holds their reset pose."""
        m = len(env_ids)
        y0 = root_yaw(q[:, env_ids].detach())
        self.yaw0 = self.yaw0.clone(); self.yaw0[env_ids] = y0
        self.t = self.t.clone(); self.t[env_ids] = 0.0
        self.t_draw = self.t_draw.clone(); self.t_draw[env_ids] = 0.0
        if self.schedule is None:
            h, v = self._draw(m)
        else:
            h, v = self._scheduled(torch.zeros(m, device=self.device), y0)
        self.heading = self.heading.clone(); self.heading[env_ids] = h
        self.speed = self.speed.clone(); self.speed[env_ids] = v

    @torch.no_grad()
    def advance(self):
        """One control step of the command clock: the command for the NEXT step (the reward of this step read the old
        one, the one its action was chosen under). Random mode redraws every env whose CMD_PERIOD has run out."""
        self.t = self.t + self.dt
        self.t_draw = self.t_draw + self.dt
        if self.schedule is None:
            due = self.t_draw >= self.period - 1e-6
            h, v = self._draw(self.n)
            self.heading = torch.where(due, h, self.heading)
            self.speed = torch.where(due, v, self.speed)
            self.t_draw = torch.where(due, torch.zeros_like(self.t_draw), self.t_draw)
        else:
            self.heading, self.speed = self._scheduled(self.t, self.yaw0)

    def obs(self, q):
        """(n, 3) [v*, cos(theta* - theta), sin(theta* - theta)], theta = the root yaw of q, in the graph."""
        d = self.heading - root_yaw(q)
        return torch.stack([self.speed, torch.cos(d), torch.sin(d)], 1).to(q.dtype)

    def reward(self, q, qd):
        """(n,) ALIVE - L_g at the post-step state, in the graph; accumulates the window statistics (no sync)."""
        L, err, dv, _ = heading_speed_loss(q, qd, self.heading, self.speed, self.w_heading, self.w_speed)
        with torch.no_grad():
            fin = torch.isfinite(L)
            z = torch.zeros_like(L)
            self._acc = self._acc + torch.stack([torch.where(fin, err, z).sum(), torch.where(fin, dv, z).sum(),
                                                 torch.where(fin, L, z).sum(), fin.sum().to(L.dtype)])
        return self.alive - L

    def pop_stats(self):
        """Window means since the last call {heading_err_deg, speed_err, L_g} (one host read), and reset them."""
        s = self._acc.tolist()
        self._acc = torch.zeros_like(self._acc)
        c = max(s[3], 1.0)
        return {"heading_err_deg": math.degrees(s[0] / c), "speed_err": s[1] / c, "L_g": s[2] / c}
