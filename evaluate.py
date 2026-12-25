"""Run a frozen model on every scenario, with and without an ambulance.
Uses the same MetricLogger and seeds as baselines.py."""
import argparse, csv
from pathlib import Path
import spec
from metrics import MetricLogger
from sim.demand import SCENARIOS
from sim.sumo_env import SumoTrafficEnv

SEEDS = [0, 1, 2]  # same as baselines.py

class AmbulanceMetrics(MetricLogger):
    """Adds amb_delay and recovery_time. baselines.py can use this class too."""
    def __init__(self, env):
        super().__init__(env)
        self.amb_stopped, self.amb_seen, self.amb_gone = 0, False, False
        self.queue_before, self.since_clear, self.recovery = 0, 0, ""

    def _collect(self):
        super()._collect()
        ids = [v for l in spec.LANES for v in self.conn.lane.getLastStepVehicleIDs(l)]
        queue = sum(self.conn.lane.getLastStepHaltingNumber(l) for l in spec.LANES)
        if "amb0" in ids:
            self.amb_seen = True
            self.amb_stopped += self.conn.vehicle.getSpeed("amb0") < 0.1
        elif not self.amb_seen:
            self.queue_before = queue
        else:  # ambulance has cleared: time until the queue is back to normal
            self.amb_gone = True
            if self.recovery == "":
                if queue <= self.queue_before:
                    self.recovery = self.since_clear
                self.since_clear += 1

    def summary(self):
        return {**super().summary(),
                "amb_delay": self.amb_stopped if self.amb_seen else "",
                "recovery_time": self.recovery}  # blank = no ambulance or never recovered

def run_episode(model, scenario, ambulance, seed, duration=spec.EPISODE_S):
    env = SumoTrafficEnv(scenario=scenario, duration=duration,
                         ambulance_prob=float(ambulance))
    try:
        obs, _ = env.reset(seed=seed)
        metrics, done = AmbulanceMetrics(env), False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, done, _ = env.step(int(action))
        return metrics.summary()
    finally:
        env.close()

if __name__ == "__main__":
    from stable_baselines3 import DQN, PPO
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["dqn", "ppo"], required=True)
    p.add_argument("--model", required=True, help="e.g. models/dqn_seed0")
    a = p.parse_args()

    model = {"dqn": DQN, "ppo": PPO}[a.algo].load(a.model, device="cpu")
    out = Path("results") / f"{a.algo}.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=spec.CSV_COLUMNS)
        writer.writeheader()
        for scenario in SCENARIOS:
            for ambulance in (0, 1):
                for seed in SEEDS:
                    row = run_episode(model, scenario, ambulance, seed)
                    writer.writerow({"model": a.algo, "scenario": scenario,
                                     "ambulance": ambulance, "seed": seed, **row})
    print(f"Wrote {out}")