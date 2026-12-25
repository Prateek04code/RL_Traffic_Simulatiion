from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import spec


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ANALYSIS = RESULTS / "analysis"
METRICS = [
    "avg_wait",
    "max_wait",
    "avg_queue",
    "throughput",
    "amb_delay",
    "recovery_time",
]
BASELINES = ["fixed", "actuated", "maxpressure"]
RL_MODELS = ["dqn", "ppo"]
MODELS = BASELINES + RL_MODELS
SCENARIOS = ["train", "peak", "heavy_ns", "two_wheeler"]
AMBULANCE_MODES = [0, 1]
MODEL_COLORS = {
    "fixed": "#4C78A8",
    "actuated": "#F2CF5B",
    "maxpressure": "#E45756",
    "dqn": "#72B7B2",
    "ppo": "#B279A2",
}
METRIC_INFO = {
    "avg_wait": ("Average wait", "seconds", "lower"),
    "max_wait": ("Maximum wait", "seconds", "lower"),
    "avg_queue": ("Average queue", "vehicles", "lower"),
    "throughput": ("Throughput", "vehicles", "higher"),
    "amb_delay": ("Ambulance delay", "seconds", "lower"),
    "recovery_time": ("Recovery time", "seconds", "lower"),
}


def _read_csv(path, expected_rows):
    frame = pd.read_csv(path)
    if list(frame.columns) != spec.CSV_COLUMNS:
        raise ValueError(f"{path} columns do not match spec.CSV_COLUMNS")
    if len(frame) != expected_rows:
        raise ValueError(f"{path} has {len(frame)} rows; expected {expected_rows}")
    if frame.duplicated(
        ["model", "scenario", "ambulance", "seed"]
    ).any():
        raise ValueError(f"{path} has duplicate model/scenario/ambulance/seed rows")

    for metric in METRICS:
        raw = frame[metric]
        numeric = pd.to_numeric(raw, errors="coerce")
        invalid = raw.notna() & numeric.isna()
        if invalid.any():
            raise ValueError(f"{path} has invalid values in {metric}")
        frame[metric] = numeric
    frame["ambulance"] = frame["ambulance"].astype(int)
    frame["seed"] = frame["seed"].astype(int)
    return frame


def _validate_and_combine():
    baselines = _read_csv(RESULTS / "baselines.csv", 72)
    dqn = _read_csv(RESULTS / "dqn.csv", 24)
    ppo = _read_csv(RESULTS / "ppo.csv", 24)

    key_columns = ["scenario", "ambulance", "seed"]
    baseline_keys = set(
        baselines[key_columns].itertuples(index=False, name=None)
    )
    dqn_keys = set(dqn[key_columns].itertuples(index=False, name=None))
    ppo_keys = set(ppo[key_columns].itertuples(index=False, name=None))
    if dqn_keys != baseline_keys or ppo_keys != baseline_keys:
        raise ValueError("CSV scenario/ambulance/seed keys do not match")
    if dqn_keys != ppo_keys:
        raise ValueError("DQN and PPO keys do not match")
    if set(baselines["model"]) != set(BASELINES):
        raise ValueError("Unexpected baseline models")
    if set(dqn["model"]) != {"dqn"} or set(ppo["model"]) != {"ppo"}:
        raise ValueError("Unexpected RL model names")

    combined = pd.concat([baselines, dqn, ppo], ignore_index=True)
    combined["model"] = pd.Categorical(
        combined["model"], categories=MODELS, ordered=True
    )
    combined["scenario"] = pd.Categorical(
        combined["scenario"], categories=SCENARIOS, ordered=True
    )
    combined = combined.sort_values(
        ["scenario", "ambulance", "model", "seed"]
    ).reset_index(drop=True)
    return combined


def _summary(combined):
    rows = []
    for scenario in SCENARIOS:
        for ambulance in AMBULANCE_MODES:
            for model in MODELS:
                subset = combined[
                    (combined["scenario"] == scenario)
                    & (combined["ambulance"] == ambulance)
                    & (combined["model"] == model)
                ]
                row = {
                    "scenario": scenario,
                    "ambulance": ambulance,
                    "model": model,
                }
                for metric in METRICS:
                    values = subset[metric].dropna()
                    row[f"{metric}_mean"] = values.mean()
                    row[f"{metric}_std"] = values.std(ddof=1)
                    row[f"{metric}_count"] = int(values.count())
                rows.append(row)
    return pd.DataFrame(rows)


def _percentage_changes(combined):
    key_columns = ["scenario", "ambulance", "seed"]
    rows = []
    for scenario in SCENARIOS:
        for ambulance in AMBULANCE_MODES:
            for rl_model in RL_MODELS:
                rl_rows = combined[
                    (combined["scenario"] == scenario)
                    & (combined["ambulance"] == ambulance)
                    & (combined["model"] == rl_model)
                ]
                for baseline in BASELINES:
                    baseline_rows = combined[
                        (combined["scenario"] == scenario)
                        & (combined["ambulance"] == ambulance)
                        & (combined["model"] == baseline)
                    ]
                    baseline_by_seed = baseline_rows.set_index("seed")
                    for _, rl_row in rl_rows.iterrows():
                        seed = int(rl_row["seed"])
                        baseline_row = baseline_by_seed.loc[seed]
                        for metric in METRICS:
                            rl_value = rl_row[metric]
                            baseline_value = baseline_row[metric]
                            available = int(
                                pd.notna(rl_value)
                                and pd.notna(baseline_value)
                            )
                            pct = np.nan
                            if available and baseline_value != 0:
                                pct = (
                                    (rl_value - baseline_value)
                                    / baseline_value
                                    * 100.0
                                )
                            rows.append(
                                {
                                    "scenario": scenario,
                                    "ambulance": ambulance,
                                    "rl_model": rl_model,
                                    "baseline_model": baseline,
                                    "seed": seed,
                                    "metric": metric,
                                    "percentage_change": pct,
                                    "available_count": available,
                                    "better": METRIC_INFO[metric][2],
                                }
                            )
    return pd.DataFrame(rows)


def _percentage_summary(percentage):
    rows = []
    group_columns = [
        "scenario",
        "ambulance",
        "rl_model",
        "baseline_model",
        "metric",
    ]
    for keys, subset in percentage.groupby(group_columns, sort=False):
        values = subset["percentage_change"].dropna()
        row = dict(zip(group_columns, keys))
        row["mean"] = values.mean()
        row["std"] = values.std(ddof=1)
        row["count"] = int(values.count())
        row["better"] = subset["better"].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def _markdown(frame):
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if pd.isna(value):
                values.append("")
            elif isinstance(value, (int, np.integer)):
                values.append(str(int(value)))
            elif isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.6f}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def _write_tables(combined, summary, percentage, percentage_summary):
    combined.to_csv(ANALYSIS / "combined.csv", index=False, float_format="%.6f")
    (ANALYSIS / "combined.md").write_text(
        _markdown(combined), encoding="utf-8"
    )
    summary.to_csv(ANALYSIS / "summary.csv", index=False, float_format="%.6f")
    (ANALYSIS / "summary.md").write_text(
        _markdown(summary), encoding="utf-8"
    )
    percentage.to_csv(
        ANALYSIS / "percentage_change.csv",
        index=False,
        float_format="%.6f",
    )
    (ANALYSIS / "percentage_change.md").write_text(
        _markdown(percentage), encoding="utf-8"
    )
    percentage_summary.to_csv(
        ANALYSIS / "percentage_change_summary.csv",
        index=False,
        float_format="%.6f",
    )
    (ANALYSIS / "percentage_change_summary.md").write_text(
        _markdown(percentage_summary), encoding="utf-8"
    )


def _plot(summary):
    for ambulance in AMBULANCE_MODES:
        for metric in METRICS:
            label, unit, _ = METRIC_INFO[metric]
            fig, ax = plt.subplots(figsize=(11, 6.5))
            x = np.arange(len(SCENARIOS))
            width = 0.15
            for index, model in enumerate(MODELS):
                rows = summary[
                    (summary["ambulance"] == ambulance)
                    & (summary["model"] == model)
                ].set_index("scenario")
                means = [
                    rows.loc[scenario, f"{metric}_mean"]
                    for scenario in SCENARIOS
                ]
                errors = [
                    rows.loc[scenario, f"{metric}_std"]
                    for scenario in SCENARIOS
                ]
                offsets = (index - 2) * width
                ax.bar(
                    x + offsets,
                    means,
                    width,
                    yerr=errors,
                    capsize=3,
                    label=model,
                    color=MODEL_COLORS[model],
                    edgecolor="black",
                    linewidth=0.4,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(SCENARIOS)
            ax.set_xlabel("Scenario")
            ax.set_ylabel(f"{label} ({unit})")
            ax.set_title(
                f"{label} by scenario and model "
                f"(ambulance={ambulance})"
            )
            ax.grid(axis="y", alpha=0.25)
            ax.legend(title="Model", ncol=5, loc="upper right")
            fig.tight_layout()
            fig.savefig(
                ANALYSIS / f"{metric}_ambulance_{ambulance}.png",
                dpi=180,
            )
            plt.close(fig)


def _best_finding(summary, scenario, ambulance, metric):
    rows = summary[
        (summary["scenario"] == scenario)
        & (summary["ambulance"] == ambulance)
    ]
    candidates = []
    for model in MODELS:
        row = rows[rows["model"] == model]
        if row.empty:
            continue
        mean = row.iloc[0][f"{metric}_mean"]
        std = row.iloc[0][f"{metric}_std"]
        count = int(row.iloc[0][f"{metric}_count"])
        if count and pd.notna(mean):
            candidates.append((model, mean, std, count))
    if not candidates:
        return "No values were available."

    better = METRIC_INFO[metric][2]
    candidates.sort(
        key=lambda item: item[1],
        reverse=(better == "higher"),
    )
    best = candidates[0]
    if len(candidates) == 1:
        return f"{best[0]} is the only model with data."
    second = candidates[1]
    difference = abs(best[1] - second[1])
    spread = max(
        0.0 if pd.isna(best[2]) else float(best[2]),
        0.0 if pd.isna(second[2]) else float(second[2]),
    )
    if best[3] < 2 or second[3] < 2 or difference <= spread:
        return (
            "No clear win: "
            f"{best[0]} has the best mean, but the difference "
            f"({difference:.3f}) is not larger than the seed spread "
            f"({spread:.3f})."
        )
    if best[0] in RL_MODELS:
        return (
            f"Clear RL win: {best[0]} has the best mean "
            f"({best[1]:.3f}) versus {second[0]} "
            f"({second[1]:.3f})."
        )
    return (
        f"RL loses: {best[0]} has the clear best mean "
        f"({best[1]:.3f}) versus {second[0]} "
        f"({second[1]:.3f})."
    )


def _analysis(summary, percentage_summary):
    model_files = sorted((ROOT / "models").glob("*_seed*.zip"))
    training_seeds = {
        int(match.group(1))
        for path in model_files
        for match in [re.search(r"_seed(\d+)\.zip$", path.name)]
        if match
    }
    lines = [
        "# Task 16 Analysis",
        "",
        "## Method",
        "",
        "The analysis combines `results/baselines.csv`, "
        "`results/dqn.csv`, and `results/ppo.csv`. It keeps ambulance "
        "modes 0 and 1 separate.",
        "",
        "For every scenario, ambulance mode, and model, the table reports "
        "the mean, sample standard deviation, and count over the three "
        "evaluation seeds. Empty values are excluded and are never treated "
        "as zero.",
        "",
        "Percentage change is calculated for each DQN/PPO seed against "
        "each baseline seed with the same scenario, ambulance mode, and "
        "seed. Lower is better for wait, queue, ambulance delay, and "
        "recovery time. Higher is better for throughput.",
        "",
        "A clear win requires the best mean to differ from the second-best "
        "mean by more than the larger seed standard deviation. Otherwise "
        "the report says there is no clear win.",
        "",
        "## Main findings",
        "",
    ]
    for scenario in SCENARIOS:
        lines.append(f"### {scenario}")
        lines.append("")
        for ambulance in AMBULANCE_MODES:
            lines.append(f"Ambulance mode {ambulance}:")
            lines.append("")
            for metric in METRICS:
                label, unit, better = METRIC_INFO[metric]
                finding = _best_finding(
                    summary, scenario, ambulance, metric
                )
                lines.append(
                    f"- **{label} ({unit}, {better} is better):** "
                    f"{finding}"
                )
            lines.append("")

    lines.extend(
        [
            "## Hypotheses",
            "",
            "These are hypotheses, not proven causes:",
            "",
            "- DQN or PPO may perform better where the learned policy reacts "
            "to queue and ambulance observations more effectively than a "
            "fixed rule.",
            "- Baselines may be more stable in heavy traffic because their "
            "rules are simple and do not depend on a learned policy.",
            "- Differences in ambulance delay or recovery may reflect timing "
            "of ambulance arrival and the preemption sequence.",
            "",
            "## Limitations",
            "",
            "- The evaluation uses three seeds: 0, 1, and 2.",
            f"- `train.py` accepts a configurable seed, but the current "
            f"`models/` directory contains only training seed(s) "
            f"{sorted(training_seeds)}.",
            "- `evaluate.py` measures ambulance delay over the whole incoming "
            "lane, not only within 150 m.",
            "- Some recovery-time values are empty when recovery is not "
            "measured before the episode ends.",
            "- The report does not treat a small mean difference as a win "
            "when it is no larger than the seed spread.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    combined = _validate_and_combine()
    summary = _summary(combined)
    percentage = _percentage_changes(combined)
    percentage_summary = _percentage_summary(percentage)
    _write_tables(combined, summary, percentage, percentage_summary)
    _plot(summary)
    (ANALYSIS / "ANALYSIS.md").write_text(
        _analysis(summary, percentage_summary),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
