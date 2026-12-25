import csv
import math
import os
import sys

import pytest

import baselines
import spec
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
        self.calls = 0

    def simulationStep(self):
        self.calls += 1
        return "original"


class FakeEnv:
    def __init__(self, conn=None, phase=0, since=0, links=None):
        self.conn = conn
        self.phase = phase
        self.since = since
        self.links = links or []


def test_metric_values_match_hand_calculated_example():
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
    env = FakeEnv(conn)
    metrics = MetricLogger(env)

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

    assert metrics.summary() == {
        "avg_wait": pytest.approx(5 / 3),
        "max_wait": 3,
        "avg_queue": pytest.approx(2),
        "throughput": 2,
    }


@pytest.mark.parametrize(
    "controller",
    [baselines.FixedController, baselines.ActuatedController, baselines.MaxPressureController],
)
def test_no_switch_before_minimum_green(controller):
    conn = FakeConnection(FakeLaneApi(), FakeVehicleApi(), FakeSimulationApi())
    env = FakeEnv(conn, phase=0, since=spec.MIN_GREEN_S - 1)
    instance = controller(env)
    assert instance.pick_action(env) == 0


def test_fixed_controller_cycles_n_e_s_w_every_30_seconds():
    controller = baselines.FixedController(FakeEnv())
    env = FakeEnv(phase=0, since=30)
    assert controller.pick_action(env) == 1
    env.phase, env.since = 1, 30
    assert controller.pick_action(env) == 2
    env.phase, env.since = 2, 30
    assert controller.pick_action(env) == 3
    env.phase, env.since = 3, 30
    assert controller.pick_action(env) == 0


def test_actuated_extends_to_40_seconds_and_skips_empty_approaches():
    lane = FakeLaneApi(
        vehicles={
            "n2C_0": ["near"],
            "n2C_1": [],
            "e2C_0": [],
            "e2C_1": [],
            "s2C_0": ["south"],
            "s2C_1": [],
        },
        positions={"near": 70, "south": 80},
    )
    conn = FakeConnection(
        lane,
        FakeVehicleApi(positions={"near": 70, "south": 80}),
        FakeSimulationApi(),
    )
    env = FakeEnv(conn, phase=0, since=39)
    controller = baselines.ActuatedController(env)

    assert controller.pick_action(env) == 0
    env.since = 40
    assert controller.pick_action(env) == 2


def test_maxpressure_uses_highest_pressure_and_counts_lanes_once():
    lane = FakeLaneApi(
        halting={
            "n2C_0": 1,
            "n2C_1": 1,
            "e2C_0": 3,
            "e2C_1": 1,
            "C2N_0": 0,
            "C2E_0": 1,
        }
    )
    conn = FakeConnection(lane, FakeVehicleApi(), FakeSimulationApi())
    links = [
        [("n2C_0", "C2N_0", 0)],
        [("n2C_0", "C2N_0", 0)],
        [("n2C_1", "C2N_1", 0)],
        [("e2C_0", "C2E_0", 0)],
        [("e2C_1", "C2E_1", 0)],
    ]
    env = FakeEnv(conn, phase=0, since=spec.MIN_GREEN_S, links=links)
    controller = baselines.MaxPressureController(env)

    assert controller._pressure("N") == 2
    assert controller.pick_action(env) == 1


def test_maxpressure_tie_keeps_current_approach():
    lane = FakeLaneApi(
        halting={
            "n2C_0": 1,
            "n2C_1": 1,
            "e2C_0": 1,
            "e2C_1": 1,
        }
    )
    conn = FakeConnection(lane, FakeVehicleApi(), FakeSimulationApi())
    links = [
        [("n2C_0", "C2N_0", 0)],
        [("n2C_1", "C2N_1", 0)],
        [("e2C_0", "C2E_0", 0)],
        [("e2C_1", "C2E_1", 0)],
    ]
    env = FakeEnv(conn, phase=0, since=spec.MIN_GREEN_S, links=links)
    controller = baselines.MaxPressureController(env)
    assert controller.pick_action(env) == 0


@pytest.mark.parametrize("action", range(4))
def test_sumo_one_approach_green_matches_action(action):
    env = SumoTrafficEnv(duration=600)
    try:
        env.reset(seed=0)
        env.step(action)
        state = env.conn.trafficlight.getRedYellowGreenState("C")
        active = {
            link[0][0][0].upper()
            for i, link in enumerate(env.links)
            if state[i] == "G"
        }
        assert active == {spec.APPROACHES[0]}
        if action != 0:
            for _ in range(spec.MIN_GREEN_S // spec.DECISION_S - 1):
                env.step(action)
                state = env.conn.trafficlight.getRedYellowGreenState("C")
                active = {
                    link[0][0][0].upper()
                    for i, link in enumerate(env.links)
                    if state[i] == "G"
                }
                assert active == {spec.APPROACHES[0]}
            env.step(action)
            state = env.conn.trafficlight.getRedYellowGreenState("C")
            active = {
                link[0][0][0].upper()
                for i, link in enumerate(env.links)
                if state[i] == "G"
            }
            assert active == {spec.APPROACHES[action]}
    finally:
        env.close()


def test_same_seed_traffic_for_all_controllers_and_deterministic_results():
    seeds = {}
    for controller_name in baselines.CONTROLLERS:
        env = SumoTrafficEnv(duration=600)
        try:
            env.reset(seed=0)
            seeds[controller_name] = env.conn.simulation.getOption("seed")
        finally:
            env.close()
    assert len(set(seeds.values())) == 1

    first = baselines.run("fixed", "train", 0, 600)
    second = baselines.run("fixed", "train", 0, 600)
    different = baselines.run("fixed", "train", 1, 600)
    assert first == second
    assert first != different


def test_waiting_and_throughput_match_independent_sumo_calculation():
    env = SumoTrafficEnv(duration=600)
    try:
        env.reset(seed=0)
        original_step = env.conn.simulationStep
        independent_seen = set()
        independent_wait = {}
        independent_arrived = set()

        def independent_step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            vehicles = set()
            for lane in spec.LANES:
                vehicles.update(env.conn.lane.getLastStepVehicleIDs(lane))
            independent_seen.update(vehicles)
            for vehicle in vehicles:
                if env.conn.vehicle.getSpeed(vehicle) < 0.1:
                    independent_wait[vehicle] = independent_wait.get(vehicle, 0) + 1
            independent_arrived.update(env.conn.simulation.getArrivedIDList())
            return result

        env.conn.simulationStep = independent_step
        metrics = MetricLogger(env)
        done = False
        while not done:
            _, _, _, done, _ = env.step(0)

        expected = {
            "avg_wait": sum(independent_wait.values()) / len(independent_seen),
            "max_wait": max(independent_wait.values()),
            "throughput": len(independent_arrived),
        }
        actual = metrics.summary()
        assert actual["avg_wait"] == pytest.approx(expected["avg_wait"])
        assert actual["max_wait"] == expected["max_wait"]
        assert actual["throughput"] == expected["throughput"]
    finally:
        env.close()


def test_csv_columns_rows_duplicates_nan_and_negative_values(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["baselines.py", "--scenarios", "train", "--seeds", "0",
         "--duration", "600"],
    )
    baselines.main()

    path = tmp_path / "results" / "baselines.csv"
    with path.open(newline="") as source:
        reader = csv.DictReader(source)
        assert reader.fieldnames == spec.CSV_COLUMNS
        rows = list(reader)

    assert len(rows) == 2 * len(baselines.CONTROLLERS)
    assert {row["model"] for row in rows} == set(baselines.CONTROLLERS)
    assert len({tuple(row.values()) for row in rows}) == len(rows)
    for row in rows:
        for column in spec.CSV_COLUMNS:
            if column not in {"amb_delay", "recovery_time"}:
                assert row[column] != ""
            if column not in {"model", "scenario", "amb_delay", "recovery_time"}:
                value = float(row[column])
                assert not math.isnan(value)
                assert value >= 0


def test_controller_choice_is_available_in_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["baselines.py", "--scenarios", "train", "--seeds", "0",
         "--duration", "600", "--controller", "fixed"],
    )
    baselines.main()
    with (tmp_path / "results" / "baselines.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    assert [row["model"] for row in rows] == ["fixed", "fixed"]
    assert [row["ambulance"] for row in rows] == ["0", "1"]


def test_short_run_does_not_overwrite_repository_csv():
    path = os.path.join("results", "baselines.csv")
    with open(path, "rb") as source:
        before = source.read()
    baselines.run("fixed", "train", 0, 600)
    with open(path, "rb") as source:
        after = source.read()
    assert after == before
