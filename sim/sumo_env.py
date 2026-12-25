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
    def __init__(self, scenario="train", duration=spec.EPISODE_S, gui=False, ambulance_prob=0.0):
        self.ambulance_prob = ambulance_prob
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
        # Task 9: decide whether, when and from where an ambulance arrives
        self.amb_time = None
        if self.np_random.random() < self.ambulance_prob:
            self.amb_time = int(self.np_random.integers(30, max(31, self.duration // 2)))
        self.amb_from = int(self.np_random.integers(4))
        self.amb = None          # (approach, distance, waiting) while detected
        self.detected_at = None
        self.cleared_at = None
        self.forced = False
        self.amb_stopped = 0     # seconds stopped during the current decision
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
            self._amb_obs(),
        ])
        return np.clip(obs, 0, 1).astype(np.float32)

    def _amb_obs(self):
        """present, approach one-hot (4), distance, waiting time."""
        obs = np.zeros(7)
        if self.amb:
            approach, distance, waiting = self.amb
            obs[0] = 1
            obs[1 + approach] = 1
            obs[5] = distance / spec.DETECT_M
            obs[6] = waiting / spec.MAX_WAIT
        return obs

    def _inject_ambulance(self):
        start = spec.APPROACHES[self.amb_from].lower()
        end = spec.APPROACHES[(self.amb_from + 2) % 4].lower()  # goes straight
        self.conn.route.add("amb_route", [f"{start}2C", f"C2{end}"])
        self.conn.vehicle.add("amb0", "amb_route", typeID="ambulance",
                              departLane="best", departSpeed="max")
        self.conn.vehicle.setColor("amb0", (255, 0, 0, 255))
        self.conn.vehicle.setShapeClass("amb0", "emergency")

    def _detect_ambulance(self):
        now = self.conn.simulation.getTime()
        for lane in spec.LANES:
            if "amb0" not in self.conn.lane.getLastStepVehicleIDs(lane):
                continue
            distance = self.conn.lane.getLength(lane) - self.conn.vehicle.getLanePosition("amb0")
            if distance <= spec.DETECT_M:
                if self.detected_at is None:
                    self.detected_at = now
                approach = spec.APPROACHES.index(lane[0].upper())
                self.amb = (approach, distance, self.conn.vehicle.getWaitingTime("amb0"))
                if self.conn.vehicle.getSpeed("amb0") < 0.1:
                    self.amb_stopped += 1
            return
        if self.amb:  # it was there and has now left the approach
            self.amb = None
            self.cleared_at = now

    def _tick(self, seconds):
        """Advance the simulation one second at a time."""
        for _ in range(seconds):
            if self.conn.simulation.getTime() == self.amb_time:
                self._inject_ambulance()
            self.conn.simulationStep()
            self._detect_ambulance()

    def _safety_override(self, action):
        """Task 10: force the ambulance's green, hold it, then hand back."""
        now = self.conn.simulation.getTime()
        if self.amb and now - self.detected_at >= spec.FORCE_AFTER_S:
            self.forced = True
            return self.amb[0]
        if self.forced and not self.amb:
            if now - self.cleared_at < spec.BUFFER_S:
                return self.phase
            self.forced = False
        return action

    def _switch(self, action):
        """Task 8: yellow, then all-red, then the new green."""
        old = spec.APPROACHES[self.phase].lower()
        yellow = "".join("y" if link[0][0].startswith(old) else "r" for link in self.links)
        self.conn.trafficlight.setRedYellowGreenState("C", yellow)
        self._tick(spec.YELLOW_S)
        self.conn.trafficlight.setRedYellowGreenState("C", "r" * len(self.links))
        self._tick(spec.ALL_RED_S)
        self.phase, self.since = action, 0
        self._set_green(action)

    def step(self, action):
        self.amb_stopped = 0
        action = self._safety_override(int(action))
        if action != self.phase and self.since >= spec.MIN_GREEN_S:
            self._switch(action)
        else:
            self._tick(spec.DECISION_S)
            self.since += spec.DECISION_S
        q, w = self._lane_stats()
        r = spec.reward(self.w_prev, w.sum(), self.amb_stopped)
        self.w_prev = w.sum()
        done = self.conn.simulation.getTime() >= self.duration
        return self._obs(), float(r), False, done, {"total_queue": q.sum()}

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None
