"""SUMO version of DummyTrafficEnv: same spaces, taken from spec.py."""
import os
import gymnasium as gym
import numpy as np
import sumolib
import traci
from gymnasium import spaces

import spec
from .build_network import NET_DIR, build
from .demand import write_routes

class SumoTrafficEnv(gym.Env):
    def __init__(self, scenario="train", duration=spec.EPISODE_S, gui=False):
        self.scenario, self.duration, self.gui = scenario, duration, gui
        self.observation_space = spaces.Box(0.0, 1.0, (spec.OBS_SIZE,), np.float32)
        self.action_space = spaces.Discrete(4)
        self.conn = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        net = os.path.join(NET_DIR, "intersection.net.xml")
        if not os.path.exists(net):
            build()
        label = f"sim{os.getpid()}_{id(self)}"
        routes = write_routes(self.scenario, self.duration,
                              os.path.join(NET_DIR, f"run_{label}.rou.xml"))
        cmd = [sumolib.checkBinary("sumo-gui" if self.gui else "sumo"), "-n", net, "-r", routes,
               "--lateral-resolution", "0.8", "--seed", str(int(self.np_random.integers(1_000_000))),
               "--time-to-teleport", "-1", "--no-step-log", "true", "--no-warnings", "true"]
        if self.gui:
            cmd += ["--start", "--delay", "100"]
        traci.start(cmd, label=label)
        self.conn = traci.getConnection(label)
        self.links = self.conn.trafficlight.getControlledLinks("C")
        self.phase, self.since, self.w_prev = 0, 0, 0.0
        self._set_green(0)
        return self._obs(), {}

    def _set_green(self, action):
        """Green for every movement from one approach, red for the rest."""
        approach = spec.APPROACHES[action].lower()
        state = "".join("G" if link[0][0].startswith(approach) else "r" for link in self.links)
        self.conn.trafficlight.setRedYellowGreenState("C", state)

    def _lane_stats(self):
        q = np.array([self.conn.lane.getLastStepHaltingNumber(l) for l in spec.LANES], float)
        w = np.array([self.conn.lane.getWaitingTime(l) for l in spec.LANES], float)
        return q, w

    def _obs(self):
        q, w = self._lane_stats()
        obs = np.concatenate([
            q / spec.MAX_QUEUE,
            w / np.maximum(q, 1) / spec.MAX_WAIT,
            np.eye(4)[self.phase],
            [self.since / spec.MAX_SINCE],
            np.zeros(7),  # ambulance fields (Saturday)
        ])
        return np.clip(obs, 0, 1).astype(np.float32)

    def step(self, action):
        action = int(action)
        if action != self.phase:
            # TODO (Saturday): MIN_GREEN_S, YELLOW_S, ALL_RED_S
            self.phase, self.since = action, 0
            self._set_green(action)
        for _ in range(spec.DECISION_S):
            self.conn.simulationStep()
        self.since += spec.DECISION_S
        q, w = self._lane_stats()
        r = spec.reward(self.w_prev, w.sum(), 0.0)
        self.w_prev = w.sum()
        done = self.conn.simulation.getTime() >= self.duration
        return self._obs(), float(r), False, done, {"total_queue": q.sum()}

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None
