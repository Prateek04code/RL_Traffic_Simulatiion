# Baseline Controllers and Metrics

## Controllers

### Fixed-time

The fixed controller gives each approach 30 seconds in N, E, S, W order.
It changes only after the environment's minimum-green rule allows a switch.

### Actuated

The actuated controller keeps the current approach while a vehicle is within
30 m of the stop line. It may hold a green for up to 40 seconds, then switches
to the next approach that has a vehicle.

### Max-Pressure

The Max-Pressure controller compares halted incoming vehicles minus halted
outgoing vehicles for each approach. It chooses the highest pressure and keeps
the current approach on a tie.

## Metrics

- `avg_wait`: total halted seconds for vehicles seen on incoming lanes,
  divided by the number of vehicles seen.
- `max_wait`: largest halted-second total for one vehicle.
- `avg_queue`: mean halted-vehicle count over time across `spec.LANES`.
- `throughput`: unique arrived vehicles.
- `amb_delay`: ambulance stopped seconds from the shared ambulance metric.
- `recovery_time`: seconds from ambulance clearance until the halted-vehicle
  sum returns to the detection baseline.

Empty ambulance values are not zero. They mean no ambulance was present or
the value could not be measured.

## Setup

```text
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:SUMO_HOME = python -c "import sumo; print(sumo.SUMO_HOME)"
```

## Run baselines

```text
python baselines.py
python baselines.py --scenarios train --seeds 0 --duration 600
python baselines.py --controller fixed --scenarios train --seeds 0 --duration 600
python baselines.py --gui --controller fixed --scenarios train --seeds 0 --duration 600
```

The default run writes `results/baselines.csv` with all scenarios, seeds 0/1/2,
all controllers, and ambulance modes 0/1.

## Run analysis

```text
python analyze.py
```

The analysis reads `results/baselines.csv`, `results/dqn.csv`, and
`results/ppo.csv`, then writes CSV, Markdown, plots, and `ANALYSIS.md` under
`results/analysis/`.

## Known limitations

- The evaluation uses three seeds.
- `evaluate.py` measures ambulance delay over the whole incoming lane rather
  than only within 150 m.
- Some recovery-time values remain empty when recovery is not measured before
  the episode ends.
- The analysis does not call a mean difference a win when it is no larger than
  the seed standard deviation.
