"""Shared interface (task 1). A, B and C all import this; change only by agreement."""
APPROACHES = ["N", "E", "S", "W"]                     # action i = green for APPROACHES[i]
LANES = [f"{a}2C_{i}" for a in "nesw" for i in (0, 1)]  # incoming SUMO lane IDs
DECISION_S, MIN_GREEN_S, YELLOW_S, ALL_RED_S = 5, 10, 3, 2
EPISODE_S = 3600
FORCE_AFTER_S, BUFFER_S = 5, 5  # ambulance: force green after / hold after it clears
BETA = 5.0            # penalty per second of ambulance waiting
REWARD_SCALE = 100.0  # keeps rewards small for stable training
MAX_QUEUE, MAX_WAIT, MAX_SINCE, DETECT_M = 40, 300.0, 60.0, 150.0
# Observation, all scaled to 0..1:
# 8 queues, 8 waits, 4 phase one-hot, 1 time since switch,
# amb present, 4 amb approach one-hot, amb distance, amb wait
OBS_SIZE = 8 + 8 + 4 + 1 + 1 + 4 + 1 + 1
CSV_COLUMNS = ["model", "scenario", "ambulance", "seed", "avg_wait", "max_wait",
               "avg_queue", "throughput", "amb_delay", "recovery_time"]

def reward(w_prev, w_now, amb_wait):
    return (-(w_now - w_prev) - BETA * amb_wait) / REWARD_SCALE
