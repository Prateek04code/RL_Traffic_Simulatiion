import argparse
import csv
import os

import spec
from evaluate import AmbulanceMetrics
from sim.demand import SCENARIOS
from sim.sumo_env import SumoTrafficEnv


def _incoming_lanes(approach):
    return [f"{approach.lower()}2C_{lane}" for lane in (0, 1)]


def _approach_from_incoming(lane):
    return lane.split("2C_", 1)[0].upper()


class FixedController:
    def __init__(self, env):
        pass

    def pick_action(self, env):
        if env.since >= 30:
            return (env.phase + 1) % len(spec.APPROACHES)
        return env.phase


class ActuatedController:
    def __init__(self, env):
        self.conn = env.conn

    def _has_vehicle_within_30m(self, approach):
        for lane in _incoming_lanes(approach):
            lane_length = self.conn.lane.getLength(lane)
            for vehicle in self.conn.lane.getLastStepVehicleIDs(lane):
                if lane_length - self.conn.vehicle.getLanePosition(vehicle) <= 30:
                    return True
        return False

    def _has_vehicle(self, approach):
        return any(
            self.conn.lane.getLastStepVehicleIDs(lane)
            for lane in _incoming_lanes(approach)
        )

    def pick_action(self, env):
        if env.since < spec.MIN_GREEN_S:
            return env.phase

        current = spec.APPROACHES[env.phase]
        if env.since < 40 and self._has_vehicle_within_30m(current):
            return env.phase

        for offset in range(1, len(spec.APPROACHES) + 1):
            next_phase = (env.phase + offset) % len(spec.APPROACHES)
            if self._has_vehicle(spec.APPROACHES[next_phase]):
                return next_phase
        return env.phase


class MaxPressureController:
    def __init__(self, env):
        self.conn = env.conn
        self.incoming = {approach: set() for approach in spec.APPROACHES}
        self.outgoing = {approach: set() for approach in spec.APPROACHES}

        for link in env.links:
            incoming_lane = link[0][0]
            outgoing_lane = link[0][1]
            self.incoming[_approach_from_incoming(incoming_lane)].add(incoming_lane)
            self.outgoing[_approach_from_incoming(incoming_lane)].add(outgoing_lane)

    def _pressure(self, approach):
        incoming = sum(
            self.conn.lane.getLastStepHaltingNumber(lane)
            for lane in self.incoming[approach]
        )
        outgoing = sum(
            self.conn.lane.getLastStepHaltingNumber(lane)
            for lane in self.outgoing[approach]
        )
        return incoming - outgoing

    def pick_action(self, env):
        if env.since < spec.MIN_GREEN_S:
            return env.phase

        pressures = {
            approach: self._pressure(approach) for approach in spec.APPROACHES
        }
        best = max(spec.APPROACHES, key=pressures.get)
        if pressures[spec.APPROACHES[env.phase]] == pressures[best]:
            return env.phase
        return spec.APPROACHES.index(best)


CONTROLLERS = {
    "fixed": FixedController,
    "actuated": ActuatedController,
    "maxpressure": MaxPressureController,
}


def run(controller_name, scenario, seed, duration, gui=False, ambulance=0):
    env = SumoTrafficEnv(
        scenario=scenario,
        duration=duration,
        gui=gui,
        ambulance_prob=float(ambulance),
    )
    try:
        env.reset(seed=seed)
        metrics = AmbulanceMetrics(env)
        controller = CONTROLLERS[controller_name](env)
        done = False
        while not done:
            action = controller.pick_action(env)
            _, _, _, done, _ = env.step(action)
        result = metrics.summary()
    finally:
        env.close()

    return {
        "model": controller_name,
        "scenario": scenario,
        "ambulance": ambulance,
        "seed": seed,
        **result,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--duration", type=int, default=spec.EPISODE_S)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument(
        "--controller",
        choices=["all", *CONTROLLERS],
        default="all",
        help="controller to run (default: all)",
    )
    parser.add_argument(
        "--ambulance",
        nargs="+",
        type=int,
        choices=[0, 1],
        default=[0, 1],
        help="ambulance modes: 0 and/or 1 (default: both)",
    )
    args = parser.parse_args()

    invalid_scenarios = set(args.scenarios) - set(SCENARIOS)
    if invalid_scenarios:
        parser.error(f"unknown scenarios: {', '.join(sorted(invalid_scenarios))}")

    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", "baselines.csv")
    controller_names = (
        list(CONTROLLERS)
        if args.controller == "all"
        else [args.controller]
    )
    ambulance_values = list(dict.fromkeys(args.ambulance))
    with open(path, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=spec.CSV_COLUMNS)
        writer.writeheader()
        for scenario in args.scenarios:
            for seed in args.seeds:
                for controller_name in controller_names:
                    for ambulance in ambulance_values:
                        writer.writerow(
                            run(
                                controller_name,
                                scenario,
                                seed,
                                args.duration,
                                args.gui,
                                ambulance,
                            )
                        )


if __name__ == "__main__":
    main()
