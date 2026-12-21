"""Custom Gymnasium environment: 2D car on a closed-loop track."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


def make_track(n=240, half_width=3.0):
    """Closed loop centerline (wavy ellipse) + inner/outer boundaries."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 1 + 0.18 * np.sin(3 * t) + 0.08 * np.cos(2 * t)
    c = np.stack([45 * r * np.cos(t), 30 * r * np.sin(t)], 1)
    tang = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    normal = np.stack([-tang[:, 1], tang[:, 0]], 1)
    return c, c + normal * half_width, c - normal * half_width, tang


def ray_segment_distances(pos, angles, segs_a, segs_b, max_range):
    """Vectorised ray vs segment intersection. Returns distance per ray."""
    d = np.stack([np.cos(angles), np.sin(angles)], 1)           # (R,2)
    e = segs_b - segs_a                                          # (S,2)
    w = segs_a - pos                                             # (S,2)
    denom = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]  # (R,S)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[None, :, 0] * e[None, :, 1] - w[None, :, 1] * e[None, :, 0]) / denom
        u = (w[None, :, 0] * d[:, None, 1] - w[None, :, 1] * d[:, None, 0]) / denom
    ok = (np.abs(denom) > 1e-9) & (t >= 0) & (u >= 0) & (u <= 1)
    t = np.where(ok, t, np.inf)
    return np.minimum(t.min(1), max_range)


class CarTrackEnv(gym.Env):
    metadata = {"render_modes": []}
    RAY_ANGLES = np.deg2rad([-60, -30, 0, 30, 60])

    def __init__(self, max_steps=500, half_width=3.0, max_range=25.0, max_speed=12.0):
        self.max_steps, self.max_range, self.max_speed = max_steps, max_range, max_speed
        self.half_width = half_width
        self.wheelbase, self.max_steer, self.dt = 2.0, np.deg2rad(30), 0.1
        self.center, inner, outer, self.tang = make_track(half_width=half_width)
        self.n = len(self.center)
        self.seg_a = np.concatenate([inner, outer])
        self.seg_b = np.concatenate([np.roll(inner, -1, 0), np.roll(outer, -1, 0)])
        self.seg_len = np.linalg.norm(np.roll(self.center, -1, 0) - self.center, axis=1).mean()
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)       # steer, throttle
        self.observation_space = spaces.Box(-1.0, 1.0, (7,), np.float32)  # 5 rays, speed, prev steer

    # ---- helpers
    def _nearest(self):
        d = np.linalg.norm(self.center - self.pos, axis=1)
        i = int(d.argmin())
        return i, d[i]

    def _obs(self):
        rays = ray_segment_distances(self.pos, self.heading + self.RAY_ANGLES,
                                     self.seg_a, self.seg_b, self.max_range) / self.max_range
        return np.concatenate([rays, [self.speed / self.max_speed, self.prev_steer]]).astype(np.float32)

    # ---- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)  # seeds self.np_random: same seed -> same start
        offset = self.np_random.uniform(-0.8, 0.8)
        dtheta = self.np_random.uniform(-0.15, 0.15)
        normal = np.array([-self.tang[0, 1], self.tang[0, 0]])
        self.pos = self.center[0] + normal * offset
        self.heading = float(np.arctan2(self.tang[0, 1], self.tang[0, 0]) + dtheta)
        self.speed, self.prev_steer, self.steps = 0.0, 0.0, 0
        self.idx, _ = self._nearest()
        self.total_progress = 0  # in track segments (signed, unwrapped)
        return self._obs(), {}

    def step(self, action):
        steer, throttle = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        delta = steer * self.max_steer
        self.speed = float(np.clip(self.speed + (4.0 * throttle - 0.3 * self.speed) * self.dt, 0, self.max_speed))
        self.pos = self.pos + self.speed * self.dt * np.array([np.cos(self.heading), np.sin(self.heading)])
        self.heading += self.speed / self.wheelbase * np.tan(delta) * self.dt
        self.prev_steer = float(steer)
        self.steps += 1

        i, dist = self._nearest()
        di = (i - self.idx + self.n // 2) % self.n - self.n // 2   # wrapped index delta
        self.idx = i
        self.total_progress += di
        reward = di * self.seg_len * 0.5 - 0.01        # progress reward, small time cost
        off_road = dist > self.half_width
        terminated = bool(off_road)
        if off_road:
            reward -= 10.0                              # collision / left road penalty
        truncated = self.steps >= self.max_steps or self.total_progress >= self.n  # lap done
        return self._obs(), float(reward), terminated, bool(truncated and not terminated), {
            "off_road": bool(off_road), "progress": self.total_progress / self.n}