"""Live demo: SUMO window plus a log of every signal change.
Run: python demo.py            (--algo ppo, --scenario peak, --no-gui)"""
import argparse
import time
from stable_baselines3 import DQN, PPO
import spec
from sim.demand import SCENARIOS
from sim.sumo_env import SumoTrafficEnv

COLOURS = {"G": "GREEN", "y": "YELLOW", "r": "red"}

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
conn, real_step = env.conn, env.conn.simulationStep
print(f"Ambulance (red) enters at t={env.amb_time}s from {spec.APPROACHES[env.amb_from]}")
last = {"lights": None, "amb": False}

def logged_step(*args):
    real_step(*args)
    t = int(conn.simulation.getTime())
    state = conn.trafficlight.getRedYellowGreenState("C")
    lights = "  ".join(
        f"{d}:{COLOURS[next(s for s, l in zip(state, env.links) if l[0][0].startswith(d.lower()))]:<6}"
        for d in spec.APPROACHES)
    if lights != last["lights"]:
        print(f"t={t:4d}s  {lights}")
        last["lights"] = lights
    here = any("amb0" in conn.lane.getLastStepVehicleIDs(l) for l in spec.LANES)
    if here != last["amb"]:
        side = spec.APPROACHES[env.amb_from]
        print(f"t={t:4d}s  *** AMBULANCE {'approaching from' if here else 'has left'} {side} ***")
        last["amb"] = here
    if here and not a.no_gui:
        time.sleep(1)  # slow motion while the ambulance is on the approach

conn.simulationStep = logged_step
done = False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, _, _, done, _ = env.step(int(action))
env.close()