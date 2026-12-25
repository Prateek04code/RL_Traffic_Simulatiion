import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import analyze
import spec


def _raw_rows(path):
    with Path(path).open(newline="") as source:
        return list(csv.DictReader(source))


def test_raw_result_shapes_keys_duplicates_and_negatives():
    paths = {
        "baselines": ("results/baselines.csv", 72),
        "dqn": ("results/dqn.csv", 24),
        "ppo": ("results/ppo.csv", 24),
    }
    keys = {}
    for name, (path, expected) in paths.items():
        rows = _raw_rows(path)
        assert len(rows) == expected
        assert len({tuple(row.values()) for row in rows}) == expected
        for row in rows:
            for column in spec.CSV_COLUMNS:
                if column not in {"model", "scenario", "amb_delay", "recovery_time"}:
                    value = float(row[column])
                    assert not math.isnan(value)
                    assert value >= 0
        keys[name] = {
            (row["scenario"], row["ambulance"], row["seed"])
            for row in rows
        }
    assert keys["baselines"] == keys["dqn"] == keys["ppo"]


def test_summary_three_means_and_empty_values_excluded():
    frame = pd.DataFrame(
        [
            {
                "scenario": "train",
                "ambulance": 0,
                "model": "fixed",
                "seed": 0,
                "avg_wait": 2.0,
                "max_wait": 10.0,
                "avg_queue": 4.0,
                "throughput": 20.0,
                "amb_delay": np.nan,
                "recovery_time": np.nan,
            },
            {
                "scenario": "train",
                "ambulance": 0,
                "model": "fixed",
                "seed": 1,
                "avg_wait": 4.0,
                "max_wait": 14.0,
                "avg_queue": 8.0,
                "throughput": 24.0,
                "amb_delay": np.nan,
                "recovery_time": np.nan,
            },
            {
                "scenario": "train",
                "ambulance": 0,
                "model": "fixed",
                "seed": 2,
                "avg_wait": 6.0,
                "max_wait": 18.0,
                "avg_queue": 12.0,
                "throughput": 28.0,
                "amb_delay": np.nan,
                "recovery_time": np.nan,
            },
        ]
    )
    summary = analyze._summary(frame)
    row = summary[
        (summary["scenario"] == "train")
        & (summary["ambulance"] == 0)
        & (summary["model"] == "fixed")
    ].iloc[0]
    assert row["avg_wait_mean"] == pytest.approx(4.0)
    assert row["avg_wait_std"] == pytest.approx(2.0)
    assert row["avg_wait_count"] == 3
    assert row["max_wait_mean"] == pytest.approx(14.0)
    assert row["avg_queue_mean"] == pytest.approx(8.0)
    assert row["throughput_mean"] == pytest.approx(24.0)
    assert row["amb_delay_count"] == 0
    assert row["recovery_time_count"] == 0


def test_percentage_change_direction_and_empty_handling():
    combined = pd.DataFrame(
        [
            {
                "scenario": "train",
                "ambulance": 1,
                "model": "dqn",
                "seed": 0,
                "avg_wait": 80.0,
                "max_wait": 100.0,
                "avg_queue": 8.0,
                "throughput": 120.0,
                "amb_delay": np.nan,
                "recovery_time": np.nan,
            },
            *[
                {
                    "scenario": "train",
                    "ambulance": 1,
                    "model": model,
                    "seed": 0,
                    "avg_wait": 100.0,
                    "max_wait": 200.0,
                    "avg_queue": 10.0,
                    "throughput": 100.0,
                    "amb_delay": 5.0,
                    "recovery_time": 20.0,
                }
                for model in analyze.BASELINES
            ],
        ]
    )
    percentage = analyze._percentage_changes(combined)
    fixed = percentage[percentage["baseline_model"] == "fixed"]
    by_metric = fixed.set_index("metric")
    assert by_metric.loc["avg_wait", "percentage_change"] == pytest.approx(-20.0)
    assert by_metric.loc["max_wait", "percentage_change"] == pytest.approx(-50.0)
    assert by_metric.loc["avg_queue", "percentage_change"] == pytest.approx(-20.0)
    assert by_metric.loc["throughput", "percentage_change"] == pytest.approx(20.0)
    assert by_metric.loc["amb_delay", "available_count"] == 0
    assert pd.isna(by_metric.loc["amb_delay", "percentage_change"])
    assert by_metric.loc["avg_wait", "better"] == "lower"
    assert by_metric.loc["throughput", "better"] == "higher"
