# Adaptive Traffic Signal Control with Reinforcement Learning

Mini Project (24AM5PWMPW), Department of Machine Learning, B.M.S. College of Engineering.

DQN and PPO agents control a simulated four-way intersection with mixed traffic and ambulance priority. They are compared with fixed-time, actuated and Max-Pressure controllers.

## How it works

SUMO simulates the traffic → TraCI reads it into Python → the agent picks which approach gets green → a safety layer checks the choice → the signal changes.

- **State (28 values):** queue and waiting time per lane, current phase, time since the last switch, ambulance information
- **Action:** give green to N, E, S or W
- **Reward:** reduction in total waiting time, minus a penalty while the ambulance is stopped
- **Safety layer:** 10 s minimum green, 3 s yellow, 2 s all-red, and ambulance priority
- **Vehicles:** car, two-wheeler, auto, bus and ambulance

## Setup (Windows, Anaconda)

```powershell
conda create -n traffic python=3.12 -y
conda activate traffic
python -m pip install -r requirements.txt
python run_check.py
```

## Run

```powershell
python demo.py                  # live demo (--algo ppo, --scenario peak)
python test_safety.py           # check signal safety and ambulance priority
python train.py --algo dqn --steps 200000
python train.py --algo ppo --steps 200000
python evaluate.py --algo dqn --model models/dqn_seed0
python evaluate.py --algo ppo --model models/ppo_seed0
python baselines.py
python analyze.py
```

Training, evaluation and baseline runs overwrite existing models or results.

## Results

Average waiting time in seconds (lower is better), over 3 seeds, with and without an ambulance:

| Scenario | Fixed-time | Actuated | Max-Pressure | DQN | PPO |
|---|---|---|---|---|---|
| Normal (`train`) | 49.6 | 29.6 | 40.4 | 43.1 | 44.7 |
| Peak | 158.4 | 148.9 | 199.1 | 187.2 | 197.6 |
| North–south heavy | 107.9 | 28.1 | 38.2 | 39.1 | 58.4 |
| More two-wheelers | 44.2 | 23.9 | 25.0 | 30.0 | 28.4 |

Actuated control had the lowest average wait in all four scenarios. DQN and PPO improved on fixed-time control in three of the four, but not at peak demand.

Full analysis: [results/analysis/ANALYSIS.md](results/analysis/ANALYSIS.md). Baseline and metric definitions: [BASELINES.md](BASELINES.md).

## Limitations

- One training run per algorithm and three evaluation seeds.
- Training used only the normal demand pattern.
- Vehicles waiting to enter a full road are not counted in waiting time or queue length.
- Ambulance delay is measured over the whole approach road, not only the 150 m detection range.
- Single intersection, simulation only.

## Project files

| File | Purpose |
|---|---|
| `sim/` | Intersection, traffic demand and RL environment |
| `spec.py` | Shared constants and reward |
| `train.py`, `evaluate.py` | Train and test the agents |
| `baselines.py`, `metrics.py` | Baseline controllers and metrics |
| `analyze.py` | Tables and charts |
| `demo.py` | Live demonstration |