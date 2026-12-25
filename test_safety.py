"""Run: python test_safety.py   Checks tasks 8-10. Write the env logic until all pass."""
import numpy as np
import spec
from sim.sumo_env import SumoTrafficEnv

def record(env, actions_fn, steps):
    """Returns (signal state, ambulance within range?) for every simulated second."""
    log, real_step = [], env.conn.simulationStep
    def spy(*args):
        real_step(*args)
        near = any(v.startswith("amb")
                   and env.conn.lane.getLength(l) - env.conn.vehicle.getLanePosition(v) <= spec.DETECT_M
                   for l in spec.LANES for v in env.conn.lane.getLastStepVehicleIDs(l))
        log.append((env.conn.trafficlight.getRedYellowGreenState("C"), near))
    env.conn.simulationStep = spy
    for i in range(steps):
        env.step(actions_fn(i))
    return log

def check_signals(log):
    runs = []  # [state, seconds]
    for state, _ in log:
        if runs and runs[-1][0] == state:
            runs[-1][1] += 1
        else:
            runs.append([state, 1])
    greens = [i for i, (s, _) in enumerate(runs) if "G" in s]
    for a, b in zip(greens, greens[1:]):
        assert runs[a][1] >= spec.MIN_GREEN_S, f"green lasted only {runs[a][1]} s"
        between = runs[a + 1:b]
        assert len(between) == 2, "need yellow then all-red between greens"
        (y, ys), (r, rs) = between
        assert "y" in y and ys == spec.YELLOW_S, f"yellow wrong: {y} for {ys} s"
        assert set(r) == {"r"} and rs == spec.ALL_RED_S, f"all-red wrong: {r} for {rs} s"

env = SumoTrafficEnv(duration=600)
env.reset(seed=1)
rng = np.random.default_rng(0)
check_signals(record(env, lambda i: int(rng.integers(4)), 100))
env.close()
print("PASS task 8: minimum green, yellow, all-red")

# tasks 9-10: an agent that only ever asks for North
env = SumoTrafficEnv(duration=600, ambulance_prob=1.0)
for seed in range(5):
    env.reset(seed=seed)
    log = record(env, lambda i: 0, 120)
    check_signals(log)
    seconds = sum(near for _, near in log)
    assert seconds > 0, f"seed {seed}: no ambulance appeared"
    assert seconds <= 60, f"seed {seed}: ambulance stuck for {seconds} s"
env.close()
print("PASS tasks 9-10: ambulance served")
