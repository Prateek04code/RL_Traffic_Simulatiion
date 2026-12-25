# Task 16 Analysis

## Method

The analysis combines `results/baselines.csv`, `results/dqn.csv`, and `results/ppo.csv`. It keeps ambulance modes 0 and 1 separate.

For every scenario, ambulance mode, and model, the table reports the mean, sample standard deviation, and count over the three evaluation seeds. Empty values are excluded and are never treated as zero.

Percentage change is calculated for each DQN/PPO seed against each baseline seed with the same scenario, ambulance mode, and seed. Lower is better for wait, queue, ambulance delay, and recovery time. Higher is better for throughput.

A clear win requires the best mean to differ from the second-best mean by more than the larger seed standard deviation. Otherwise the report says there is no clear win.

## Main findings

### train

Ambulance mode 0:

- **Average wait (seconds, lower is better):** RL loses: actuated has the clear best mean (29.379) versus maxpressure (41.176).
- **Maximum wait (seconds, lower is better):** RL loses: actuated has the clear best mean (110.333) versus dqn (166.333).
- **Average queue (vehicles, lower is better):** RL loses: actuated has the clear best mean (13.190) versus maxpressure (18.491).
- **Throughput (vehicles, higher is better):** No clear win: actuated has the best mean, but the difference (11.000) is not larger than the seed spread (29.535).
- **Ambulance delay (seconds, lower is better):** No values were available.
- **Recovery time (seconds, lower is better):** No values were available.

Ambulance mode 1:

- **Average wait (seconds, lower is better):** RL loses: actuated has the clear best mean (29.788) versus maxpressure (39.625).
- **Maximum wait (seconds, lower is better):** RL loses: actuated has the clear best mean (128.000) versus maxpressure (167.333).
- **Average queue (vehicles, lower is better):** RL loses: actuated has the clear best mean (13.380) versus maxpressure (17.812).
- **Throughput (vehicles, higher is better):** No clear win: actuated has the best mean, but the difference (13.667) is not larger than the seed spread (31.432).
- **Ambulance delay (seconds, lower is better):** No clear win: fixed has the best mean, but the difference (1.667) is not larger than the seed spread (5.774).
- **Recovery time (seconds, lower is better):** RL loses: maxpressure has the clear best mean (5.667) versus ppo (34.667).

### peak

Ambulance mode 0:

- **Average wait (seconds, lower is better):** No clear win: actuated has the best mean, but the difference (7.978) is not larger than the seed spread (12.209).
- **Maximum wait (seconds, lower is better):** RL loses: actuated has the clear best mean (404.333) versus fixed (419.667).
- **Average queue (vehicles, lower is better):** No clear win: actuated has the best mean, but the difference (3.259) is not larger than the seed spread (7.880).
- **Throughput (vehicles, higher is better):** RL loses: actuated has the clear best mean (2306.667) versus fixed (2268.333).
- **Ambulance delay (seconds, lower is better):** No values were available.
- **Recovery time (seconds, lower is better):** No values were available.

Ambulance mode 1:

- **Average wait (seconds, lower is better):** No clear win: actuated has the best mean, but the difference (11.008) is not larger than the seed spread (13.592).
- **Maximum wait (seconds, lower is better):** No clear win: fixed has the best mean, but the difference (15.333) is not larger than the seed spread (35.233).
- **Average queue (vehicles, lower is better):** No clear win: actuated has the best mean, but the difference (5.667) is not larger than the seed spread (9.621).
- **Throughput (vehicles, higher is better):** RL loses: actuated has the clear best mean (2298.667) versus fixed (2260.333).
- **Ambulance delay (seconds, lower is better):** No clear win: actuated has the best mean, but the difference (12.667) is not larger than the seed spread (15.177).
- **Recovery time (seconds, lower is better):** Clear RL win: dqn has the best mean (40.000) versus fixed (78.000).

### heavy_ns

Ambulance mode 0:

- **Average wait (seconds, lower is better):** RL loses: actuated has the clear best mean (28.169) versus maxpressure (38.034).
- **Maximum wait (seconds, lower is better):** RL loses: actuated has the clear best mean (100.000) versus ppo (170.000).
- **Average queue (vehicles, lower is better):** RL loses: actuated has the clear best mean (12.600) versus maxpressure (17.022).
- **Throughput (vehicles, higher is better):** No clear win: actuated has the best mean, but the difference (7.333) is not larger than the seed spread (33.287).
- **Ambulance delay (seconds, lower is better):** No values were available.
- **Recovery time (seconds, lower is better):** No values were available.

Ambulance mode 1:

- **Average wait (seconds, lower is better):** RL loses: actuated has the clear best mean (28.046) versus dqn (37.754).
- **Maximum wait (seconds, lower is better):** RL loses: actuated has the clear best mean (109.333) versus dqn (166.333).
- **Average queue (vehicles, lower is better):** RL loses: actuated has the clear best mean (12.551) versus dqn (16.896).
- **Throughput (vehicles, higher is better):** No clear win: actuated has the best mean, but the difference (4.333) is not larger than the seed spread (30.022).
- **Ambulance delay (seconds, lower is better):** No clear win: dqn has the best mean, but the difference (2.333) is not larger than the seed spread (4.933).
- **Recovery time (seconds, lower is better):** No clear win: dqn has the best mean, but the difference (32.000) is not larger than the seed spread (36.171).

### two_wheeler

Ambulance mode 0:

- **Average wait (seconds, lower is better):** No clear win: actuated has the best mean, but the difference (0.931) is not larger than the seed spread (2.328).
- **Maximum wait (seconds, lower is better):** RL loses: actuated has the clear best mean (89.667) versus dqn (117.667).
- **Average queue (vehicles, lower is better):** No clear win: actuated has the best mean, but the difference (0.416) is not larger than the seed spread (1.039).
- **Throughput (vehicles, higher is better):** No clear win: actuated has the best mean, but the difference (4.667) is not larger than the seed spread (17.926).
- **Ambulance delay (seconds, lower is better):** No values were available.
- **Recovery time (seconds, lower is better):** No values were available.

Ambulance mode 1:

- **Average wait (seconds, lower is better):** No clear win: actuated has the best mean, but the difference (1.188) is not larger than the seed spread (2.019).
- **Maximum wait (seconds, lower is better):** RL loses: actuated has the clear best mean (84.333) versus dqn (112.667).
- **Average queue (vehicles, lower is better):** No clear win: actuated has the best mean, but the difference (0.531) is not larger than the seed spread (0.925).
- **Throughput (vehicles, higher is better):** No clear win: actuated has the best mean, but the difference (1.333) is not larger than the seed spread (17.214).
- **Ambulance delay (seconds, lower is better):** No clear win: actuated has the best mean, but the difference (2.667) is not larger than the seed spread (7.506).
- **Recovery time (seconds, lower is better):** No clear win: fixed has the best mean, but the difference (8.000) is not larger than the seed spread (33.486).

## Hypotheses

These are hypotheses, not proven causes:

- DQN or PPO may perform better where the learned policy reacts to queue and ambulance observations more effectively than a fixed rule.
- Baselines may be more stable in heavy traffic because their rules are simple and do not depend on a learned policy.
- Differences in ambulance delay or recovery may reflect timing of ambulance arrival and the preemption sequence.

## Limitations

- The evaluation uses three seeds: 0, 1, and 2.
- `train.py` accepts a configurable seed, but the current `models/` directory contains only training seed(s) [0].
- `evaluate.py` measures ambulance delay over the whole incoming lane, not only within 150 m.
- Some recovery-time values are empty when recovery is not measured before the episode ends.
- The report does not treat a small mean difference as a win when it is no larger than the seed spread.
