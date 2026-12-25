"""Toy queue model with the same interface as the real SUMO env. For testing code only."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import spec

class DummyTrafficEnv(gym.Env):
    def __init__(self):
        self.observation_space = spaces.Box(0.0, 1.0, (spec.OBS_SIZE,), np.float32)
        self.action_space = spaces.Discrete(4)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.q = np.zeros(8)
        self.w = np.zeros(8)          # total waiting seconds per lane
        self.phase, self.since, self.t = 0, 0, 0
        self.rates = self.np_random.uniform(0.02, 0.12, 8)  # vehicles/s/lane
        return self._obs(), {}

    def step(self, action):
        action = int(action)
        w_prev = self.w.sum()
        lost = 0
        if action != self.phase and self.since >= spec.MIN_GREEN_S:
            self.phase, self.since = action, 0
            lost = spec.YELLOW_S + spec.ALL_RED_S
        self.q += self.np_random.poisson(self.rates * spec.DECISION_S)
        for lane in (2 * self.phase, 2 * self.phase + 1):
            gone = min(self.q[lane], 0.5 * (spec.DECISION_S - lost))
            if self.q[lane] > 0:
                self.w[lane] *= 1 - gone / self.q[lane]
            self.q[lane] -= gone
        self.w += self.q * spec.DECISION_S
        self.since += spec.DECISION_S
        self.t += spec.DECISION_S
        r = spec.reward(w_prev, self.w.sum(), 0.0)  # no ambulance in the dummy
        return self._obs(), float(r), False, self.t >= spec.EPISODE_S, {"total_queue": self.q.sum()}

    def _obs(self):
        avg_wait = self.w / np.maximum(self.q, 1)
        obs = np.concatenate([
            self.q / spec.MAX_QUEUE,
            avg_wait / spec.MAX_WAIT,
            np.eye(4)[self.phase],
            [self.since / spec.MAX_SINCE],
            np.zeros(7),              # ambulance fields
        ])
        return np.clip(obs, 0, 1).astype(np.float32)
