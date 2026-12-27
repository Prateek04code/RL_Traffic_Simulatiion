"""Live dashboard next to the SUMO window. Run from the repo root:
python dashboard.py            (--algo ppo, --scenario peak, --no-gui)"""
import argparse
import csv
import matplotlib.pyplot as plt
from stable_baselines3 import DQN, PPO

import spec
from metrics import MetricLogger
from sim.demand import SCENARIOS
from sim.sumo_env import SumoTrafficEnv

p = argparse.ArgumentParser()
p.add_argument("--algo", choices=["dqn", "ppo"], default="dqn")
p.add_argument("--scenario", choices=list(SCENARIOS), default="train")
p.add_argument("--duration", type=int, default=600)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--no-gui", action="store_true")
a = p.parse_args()

model = {"dqn": DQN, "ppo": PPO}[a.algo].load(f"models/{a.algo}_seed0", device="cpu")
env = SumoTrafficEnv(scenario=a.scenario, duration=a.duration,
                     gui=not a.no_gui, ambulance_prob=1.0)
obs, _ = env.reset(seed=a.seed)
metrics = MetricLogger(env)

def queues():
    q, w = env._lane_stats()
    per_arm = [sum(n for lane, n in zip(spec.LANES, q) if lane[0].upper() == d.upper())
               for d in spec.APPROACHES]
    return per_arm, float(w.sum())

fig, ax = plt.subplots(2, 2, figsize=(11, 7))
fig.canvas.manager.set_window_title("Signal decisions")
rows, done = [], False

while not done:
    before, wait_before = queues()
    wanted = int(model.predict(obs, deterministic=True)[0])
    old = env.phase
    obs, reward, _, done, _ = env.step(wanted)
    after, wait_after = queues()

    green = env.phase
    if env.forced:
        why = "ambulance override"
    elif wanted != green:
        why = "held (min green)"
    else:
        why = "switched" if green != old else "kept"

    rows.append(dict(
        time=int(env.conn.simulation.getTime()),
        model_wanted=spec.APPROACHES[wanted],
        green=spec.APPROACHES[green],
        reason=why,
        queue_on_green_before=int(before[green]),
        longest_queue_before=int(max(before)),
        queue_change=int(sum(after) - sum(before)),
        wait_change=wait_after - wait_before,
        total_queue=int(sum(after)),
        reward=reward,
    ))
    t = [r["time"] for r in rows]
    m = metrics.summary()

    for x in ax.flat:
        x.clear()
    ax[0, 0].bar([str(d) for d in spec.APPROACHES], after,
                 color=["green" if i == green else "grey" for i in range(4)])
    ax[0, 0].set_title("Queue per approach (green bar = green light)")
    ax[0, 1].plot(t, [r["total_queue"] for r in rows])
    ax[0, 1].set_title("Total queued vehicles")
    ax[1, 0].bar(t, [r["reward"] for r in rows], width=4,
                 color=["green" if r["reward"] >= 0 else "red" for r in rows])
    ax[1, 0].set_title("Reward per decision")
    ax[1, 1].axis("off")
    recent = "\n".join(
        f"t={r['time']:>4}s {r['green']}: {r['reason']}, queue {r['queue_change']:+d}"
        for r in rows[-8:])
    ax[1, 1].text(0, 1, (
        f"Avg wait {m['avg_wait']:.1f}s   Max wait {m['max_wait']:.0f}s\n"
        f"Avg queue {m['avg_queue']:.1f}   Throughput {m['throughput']}\n"
        f"Reduced total queue: {sum(r['queue_change'] < 0 for r in rows)}/{len(rows)} decisions\n\n"
        f"{recent}"), va="top", family="monospace", fontsize=9)
    fig.tight_layout()
    plt.pause(0.01)

env.close()
with open("decisions.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print("Saved decisions.csv")
plt.show()
