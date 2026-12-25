"""Task 13: checks every scenario, with and without an ambulance. Run: python test_scenarios.py"""
import csv
import os
from sim.demand import SCENARIOS
from sim.sumo_env import SumoTrafficEnv

SEEDS = [0, 1, 2]  # same as baselines.py and evaluate.py

def run(scenario, ambulance, seed):
    env = SumoTrafficEnv(scenario=scenario, ambulance_prob=float(ambulance))
    env.reset(seed=seed)
    conn, real_step = env.conn, env.conn.simulationStep
    stats = {"arrived": 0, "max_blocked": 0, "amb_seen": 0, "amb_done": 0}

    def spy(*args):
        real_step(*args)
        stats["arrived"] += conn.simulation.getArrivedNumber()
        # vehicles due to enter but stuck outside because the road is full
        stats["max_blocked"] = max(stats["max_blocked"], len(conn.simulation.getPendingVehicles()))
        stats["amb_seen"] |= "amb0" in conn.vehicle.getIDList()
        stats["amb_done"] |= "amb0" in conn.simulation.getArrivedIDList()

    conn.simulationStep = spy
    done, step = False, 0
    while not done:  # fixed cycle: 30 s per approach
        done = env.step((step // 6) % 4)[3]
        step += 1
    env.close()
    return stats

os.makedirs("results", exist_ok=True)
failed = []
with open("results/scenario_check.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["scenario", "ambulance", "seed", "arrived", "max_blocked", "amb_seen", "amb_done"])
    for scenario in SCENARIOS:
        for ambulance in (0, 1):
            for seed in SEEDS:
                s = run(scenario, ambulance, seed)
                row = [scenario, ambulance, seed, s["arrived"], s["max_blocked"], int(s["amb_seen"]), int(s["amb_done"])]
                writer.writerow(row)
                print(*row, flush=True)
                if s["arrived"] == 0 or int(s["amb_seen"]) != ambulance or int(s["amb_done"]) != ambulance:
                    failed.append(row[:3])
print("FAILED:" if failed else "PASS", failed or "")
