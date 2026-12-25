import csv
import math
import sys

import numpy as np
import pytest

import baselines
import evaluate
import spec
from evaluate import AmbulanceMetrics
from metrics import MetricLogger
from sim.sumo_env import SumoTrafficEnv


class FakeLaneApi:
    def __init__(self, vehicles=None, halting=None, lengths=None, positions=None):
        self.vehicles = vehicles or {}
        self.halting = halting or {}
        self.lengths = lengths or {}
        self.positions = positions or {}

    def getLastStepVehicleIDs(self, lane):
        return list(self.vehicles.get(lane, []))

    def getLastStepHaltingNumber(self, lane):
        return self.halting.get(lane, 0)

    def getLength(self, lane):
        return self.lengths.get(lane, 100)

    def getLanePosition(self, vehicle):
        return self.positions.get(vehicle, 0)


class FakeVehicleApi:
    def __init__(self, speeds=None, positions=None):
        self.speeds = speeds or {}
        self.positions = positions or {}

    def getSpeed(self, vehicle):
        return self.speeds.get(vehicle, 0)

    def getLanePosition(self, vehicle):
        return self.positions.get(vehicle, 0)


class FakeSimulationApi:
    def __init__(self, arrivals=None):
        self.arrivals = arrivals or []

    def getArrivedIDList(self):
        return list(self.arrivals)


class FakeConnection:
    def __init__(self, lane, vehicle, simulation):
        self.lane = lane
        self.vehicle = vehicle
        self.simulation = simulation

    def simulationStep(self):
        return "original"


class FakeEnv:
    def __init__(self, conn):
        self.conn = conn


def _metric_from_steps(steps):
    lane = FakeLaneApi(lengths={"n2C_0": 100})
    vehicle = FakeVehicleApi()
    conn = FakeConnection(lane, vehicle, FakeSimulationApi())
    metrics = AmbulanceMetrics(FakeEnv(conn))

    for vehicles, speed, queue in steps:
        lane.vehicles = {"n2C_0": vehicles}
        lane.halting = {"n2C_0": queue}
        vehicle.speeds = {"amb0": speed}
        conn.simulationStep()
    return metrics.summary()


def test_ambulance_never_stops_has_zero_delay_and_zero_recovery():
    result = _metric_from_steps([
        ([], 1.0, 5),
        (["amb0"], 1.0, 5),
        ([], 1.0, 5),
    ])
    assert result["amb_delay"] == 0
    assert result["recovery_time"] == 0


def test_ambulance_stops_twice_and_recovers_one_second_after_leaving():
    result = _metric_from_steps([
        ([], 1.0, 5),
        (["amb0"], 0.0, 5),
        (["amb0"], 0.0, 5),
        (["amb0"], 1.0, 5),
        ([], 1.0, 6),
        ([], 1.0, 5),
    ])
    assert result["amb_delay"] == 2
    assert result["recovery_time"] == 1


def test_ambulance_never_recovers_leaves_recovery_empty():
    result = _metric_from_steps([
        ([], 1.0, 5),
        (["amb0"], 0.0, 5),
        ([], 1.0, 6),
        ([], 1.0, 7),
    ])
    assert result["amb_delay"] == 1
    assert result["recovery_time"] == ""


def test_no_ambulance_leaves_both_ambulance_metrics_empty():
    result = _metric_from_steps([
        ([], 1.0, 5),
        ([], 1.0, 5),
    ])
    assert result["amb_delay"] == ""
    assert result["recovery_time"] == ""


@pytest.mark.xfail(
    strict=True,
    reason="evaluate.py does not check spec.DETECT_M; documented teammate discrepancy",
)
def test_ambulance_outside_detection_or_on_outgoing_lane_is_not_detected():
    lane = FakeLaneApi(
        vehicles={"n2C_0": ["amb0"]},
        lengths={"n2C_0": spec.DETECT_M + 1},
    )
    vehicle = FakeVehicleApi(speeds={"amb0": 0.0})
    conn = FakeConnection(lane, vehicle, FakeSimulationApi())
    metrics = AmbulanceMetrics(FakeEnv(conn))
    conn.simulationStep()
    assert metrics.summary()["amb_delay"] == ""

    lane.vehicles = {"C2N_0": ["amb0"]}
    conn.simulationStep()
    assert metrics.summary()["amb_delay"] == ""


def test_sumo_ambulance_zero_has_no_ambulance_and_empty_fields():
    env = SumoTrafficEnv(duration=600, ambulance_prob=0.0)
    try:
        env.reset(seed=0)
        metrics = AmbulanceMetrics(env)
        done = False
        while not done:
            _, _, _, done, _ = env.step(0)
        result = metrics.summary()
        assert env.amb_time is None
        assert result["amb_delay"] == ""
        assert result["recovery_time"] == ""
    finally:
        env.close()


def test_existing_four_metrics_are_unchanged():
    lane = FakeLaneApi(
        vehicles={
            "n2C_0": ["v1", "v2"],
            "n2C_1": ["v3"],
        },
        halting={"n2C_0": 2, "n2C_1": 1},
    )
    vehicle = FakeVehicleApi(
        speeds={"v1": 0.0, "v2": 0.0, "v3": 0.5}
    )
    simulation = FakeSimulationApi(arrivals=["a"])
    conn = FakeConnection(lane, vehicle, simulation)
    metrics = MetricLogger(FakeEnv(conn))

    conn.simulationStep()
    lane.vehicles = {"n2C_0": ["v1"], "n2C_1": ["v3"]}
    lane.halting = {"n2C_0": 1, "n2C_1": 1}
    vehicle.speeds = {"v1": 0.0, "v3": 0.0}
    simulation.arrivals = ["b"]
    conn.simulationStep()
    lane.vehicles = {"n2C_0": ["v1"]}
    lane.halting = {"n2C_0": 1}
    simulation.arrivals = []
    conn.simulationStep()

    result = metrics.summary()
    assert result["avg_wait"] == pytest.approx(5 / 3)
    assert result["max_wait"] == 3
    assert result["avg_queue"] == pytest.approx(2)
    assert result["throughput"] == 2


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ([], [0, 1]),
        (["--ambulance", "1"], [1]),
        (["--ambulance", "0", "1"], [0, 1]),
    ],
)
def test_ambulance_cli_values(tmp_path, monkeypatch, arguments, expected):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "baselines.py",
            "--controller",
            "fixed",
            "--scenarios",
            "train",
            "--seeds",
            "0",
            "--duration",
            "600",
            *arguments,
        ],
    )

    def fake_run(controller, scenario, seed, duration, gui, ambulance):
        return {
            "model": controller,
            "scenario": scenario,
            "ambulance": ambulance,
            "seed": seed,
            "avg_wait": 0,
            "max_wait": 0,
            "avg_queue": 0,
            "throughput": 0,
            "amb_delay": "",
            "recovery_time": "",
        }

    monkeypatch.setattr(baselines, "run", fake_run)
    baselines.main()

    with (tmp_path / "results" / "baselines.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    assert [int(row["ambulance"]) for row in rows] == expected


def test_all_ambulance_directions_across_several_sumo_seeds():
    env = SumoTrafficEnv(duration=600, ambulance_prob=1.0)
    directions = set()
    try:
        for seed in range(20):
            env.reset(seed=seed)
            directions.add(env.amb_from)
            env._inject_ambulance()
            route_id = env.conn.vehicle.getRouteID("amb0")
            edges = env.conn.route.getEdges(route_id)
            start = spec.APPROACHES[env.amb_from].lower()
            end = spec.APPROACHES[(env.amb_from + 2) % 4].lower()
            assert edges == (f"{start}2C", f"C2{end}")
    finally:
        env.close()
    assert directions == set(range(4))


def test_same_seed_gives_all_controllers_same_traffic_and_ambulance():
    values = []
    for controller_name in baselines.CONTROLLERS:
        env = SumoTrafficEnv(duration=600, ambulance_prob=1.0)
        try:
            env.reset(seed=0)
            values.append(
                (
                    env.conn.simulation.getOption("seed"),
                    env.amb_time,
                    env.amb_from,
                )
            )
        finally:
            env.close()
    assert len(set(values)) == 1


def test_same_seed_repeat_is_identical_and_different_seed_differs():
    first = baselines.run("fixed", "train", 0, 600, ambulance=1)
    repeat = baselines.run("fixed", "train", 0, 600, ambulance=1)
    different = baselines.run("fixed", "train", 1, 600, ambulance=1)
    assert first == repeat
    assert first != different


class FixedModel:
    def predict(self, obs, deterministic=True):
        phase = int(np.argmax(obs[16:20]))
        since = float(obs[20]) * spec.MAX_SINCE
        action = (phase + 1) % 4 if since >= 30 else phase
        return action, None


def test_baselines_and_evaluate_have_same_metrics_for_same_actions_and_seed():
    baseline = baselines.run("fixed", "train", 0, 600, ambulance=1)
    evaluated = evaluate.run_episode(
        FixedModel(),
        "train",
        1,
        0,
        duration=600,
    )

    metric_columns = [
        "avg_wait",
        "max_wait",
        "avg_queue",
        "throughput",
        "amb_delay",
        "recovery_time",
    ]
    assert {column: baseline[column] for column in metric_columns} == evaluated


def _record_signal_states(env, actions, steps):
    states = []
    real_step = env.conn.simulationStep

    def spy(*args):
        real_step(*args)
        states.append(env.conn.trafficlight.getRedYellowGreenState("C"))

    env.conn.simulationStep = spy
    for i in range(steps):
        env.step(actions(i))
    return states


def _check_signal_safety(env, states):
    runs = []
    for state in states:
        green = {
            link[0][0][0].upper()
            for i, link in enumerate(env.links)
            if state[i] == "G"
        }
        yellow = {
            link[0][0][0].upper()
            for i, link in enumerate(env.links)
            if state[i] == "y"
        }
        assert len(green) <= 1
        assert len(yellow) <= 1
        assert not green.intersection(yellow)
        if runs and runs[-1][0] == state:
            runs[-1][1] += 1
        else:
            runs.append([state, 1])

    greens = [i for i, (state, _) in enumerate(runs) if "G" in state]
    for before, after in zip(greens, greens[1:]):
        assert runs[before][1] >= spec.MIN_GREEN_S
        between = runs[before + 1 : after]
        assert len(between) == 2
        yellow, all_red = between
        assert "y" in yellow[0] and yellow[1] == spec.YELLOW_S
        assert set(all_red[0]) == {"r"} and all_red[1] == spec.ALL_RED_S


def test_minimum_green_yellow_all_red_and_single_green_approach():
    env = SumoTrafficEnv(duration=600)
    try:
        env.reset(seed=1)
        rng = np.random.default_rng(0)
        states = _record_signal_states(
            env,
            lambda i: int(rng.integers(4)),
            100,
        )
        _check_signal_safety(env, states)
    finally:
        env.close()


def test_forced_green_hold_buffer_and_control_return():
    env = SumoTrafficEnv(duration=600, ambulance_prob=1.0)
    try:
        env.reset(seed=0)
        now = env.conn.simulation.getTime()
        env.amb = (0, 100, 0)
        env.detected_at = now - spec.FORCE_AFTER_S
        env.phase = 1
        env.forced = False

        assert env._safety_override(1) == 0
        assert env.forced

        env.amb = None
        env.cleared_at = now
        assert env._safety_override(1) == env.phase

        env.cleared_at = now - spec.BUFFER_S
        assert env._safety_override(1) == 1
        assert not env.forced
    finally:
        env.close()


def test_ambulance_arriving_during_switch_is_preempted():
    env = SumoTrafficEnv(duration=600, ambulance_prob=1.0)
    try:
        env.reset(seed=0)
        env.amb_time = env.conn.simulation.getTime() + 1
        env.amb_from = 0
        env.phase = 0
        env.since = spec.MIN_GREEN_S
        env.step(1)
        assert "amb0" in env.conn.vehicle.getIDList()

        forced_seen = False
        for _ in range(80):
            env.step(0)
            forced_seen = forced_seen or env.forced
            if env.phase == 0:
                break
        assert forced_seen
        assert env.phase == 0
    finally:
        env.close()


def test_ambulance_on_already_green_approach_stays_green():
    env = SumoTrafficEnv(duration=600, ambulance_prob=1.0)
    try:
        env.reset(seed=0)
        env.amb_time = env.conn.simulation.getTime() + 1
        env.amb_from = 0
        env.phase = 0
        env.since = spec.MIN_GREEN_S

        for _ in range(30):
            env.step(0)
            if env.forced:
                break
        assert env.forced
        assert env.phase == 0
    finally:
        env.close()


def test_independent_sumo_metrics_match_all_values():
    env = SumoTrafficEnv(duration=600, ambulance_prob=1.0)
    try:
        env.reset(seed=0)
        metrics = AmbulanceMetrics(env)
        original_step = env.conn.simulationStep
        independent = {
            "seen": set(),
            "wait": {},
            "queue": 0,
            "samples": 0,
            "arrived": set(),
            "detected": False,
            "delay": 0,
            "baseline": None,
            "on_incoming": False,
            "left": False,
            "elapsed": 0,
            "recovery": None,
        }

        def independent_step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            vehicles = set()
            queue = 0
            for lane in spec.LANES:
                lane_vehicles = set(
                    env.conn.lane.getLastStepVehicleIDs(lane)
                )
                vehicles.update(lane_vehicles)
                queue += env.conn.lane.getLastStepHaltingNumber(lane)
            independent["seen"].update(vehicles)
            independent["queue"] += queue
            independent["samples"] += 1
            independent["arrived"].update(
                env.conn.simulation.getArrivedIDList()
            )
            for vehicle in vehicles:
                if env.conn.vehicle.getSpeed(vehicle) < 0.1:
                    independent["wait"][vehicle] = (
                        independent["wait"].get(vehicle, 0) + 1
                    )

            amb_lanes = [
                lane
                for lane in spec.LANES
                if "amb0" in env.conn.lane.getLastStepVehicleIDs(lane)
            ]
            if not amb_lanes:
                if independent["detected"] and independent["on_incoming"]:
                    independent["on_incoming"] = False
                    independent["left"] = True
                    if queue <= independent["baseline"]:
                        independent["recovery"] = 0
                    else:
                        independent["elapsed"] = 1
                elif independent["left"] and independent["recovery"] is None:
                    if queue <= independent["baseline"]:
                        independent["recovery"] = independent["elapsed"]
                    else:
                        independent["elapsed"] += 1
            elif not independent["detected"]:
                for lane in amb_lanes:
                    distance = (
                        env.conn.lane.getLength(lane)
                        - env.conn.vehicle.getLanePosition("amb0")
                    )
                    if distance <= spec.DETECT_M:
                        independent["detected"] = True
                        independent["baseline"] = queue
                        independent["on_incoming"] = True
                        if env.conn.vehicle.getSpeed("amb0") < 0.1:
                            independent["delay"] += 1
                        break
            else:
                independent["on_incoming"] = True
                for lane in amb_lanes:
                    distance = (
                        env.conn.lane.getLength(lane)
                        - env.conn.vehicle.getLanePosition("amb0")
                    )
                    if (
                        distance <= spec.DETECT_M
                        and env.conn.vehicle.getSpeed("amb0") < 0.1
                    ):
                        independent["delay"] += 1
                    break
            return result

        env.conn.simulationStep = independent_step
        done = False
        while not done:
            _, _, _, done, _ = env.step(0)

        result = metrics.summary()
        expected_wait = sum(independent["wait"].values())
        expected = {
            "avg_wait": expected_wait / len(independent["seen"]),
            "max_wait": max(independent["wait"].values()),
            "avg_queue": independent["queue"] / independent["samples"],
            "throughput": len(independent["arrived"]),
            "amb_delay": (
                independent["delay"] if independent["detected"] else ""
            ),
            "recovery_time": (
                independent["recovery"]
                if independent["recovery"] is not None
                else ""
            ),
        }
        assert result["avg_wait"] == pytest.approx(expected["avg_wait"])
        assert result["max_wait"] == expected["max_wait"]
        assert result["avg_queue"] == pytest.approx(expected["avg_queue"])
        assert result["throughput"] == expected["throughput"]
        assert result["amb_delay"] == expected["amb_delay"]
        assert result["recovery_time"] == expected["recovery_time"]
    finally:
        env.close()


def test_full_csv_shape_has_72_unique_rows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["baselines.py"])

    def fake_run(controller, scenario, seed, duration, gui, ambulance):
        return {
            "model": controller,
            "scenario": scenario,
            "ambulance": ambulance,
            "seed": seed,
            "avg_wait": 0,
            "max_wait": 0,
            "avg_queue": 0,
            "throughput": 0,
            "amb_delay": "",
            "recovery_time": "",
        }

    monkeypatch.setattr(baselines, "run", fake_run)
    baselines.main()

    with (tmp_path / "results" / "baselines.csv").open(newline="") as source:
        reader = csv.DictReader(source)
        assert reader.fieldnames == spec.CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == 72
    assert len({tuple(row.values()) for row in rows}) == 72
    assert all(
        float(row[column]) >= 0
        for row in rows
        for column in [
            "ambulance",
            "seed",
            "avg_wait",
            "max_wait",
            "avg_queue",
            "throughput",
        ]
    )
