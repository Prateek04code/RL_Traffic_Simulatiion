import argparse
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from sim.sumo_env import SumoTrafficEnv as TrafficEnv

AMB_PROB = 0.5  # share of episodes that get an ambulance

p = argparse.ArgumentParser()
p.add_argument("--algo", choices=["dqn", "ppo"], required=True)
p.add_argument("--steps", type=int, default=50_000)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

test_env = TrafficEnv(ambulance_prob=AMB_PROB)
check_env(test_env)
test_env.close()

env = Monitor(TrafficEnv(ambulance_prob=AMB_PROB))
common = dict(policy="MlpPolicy", env=env, gamma=0.99, seed=a.seed, verbose=1,
              tensorboard_log="logs", device="cpu",
              policy_kwargs=dict(net_arch=[64, 64]))
if a.algo == "dqn":
    model = DQN(learning_rate=5e-4, buffer_size=50_000, learning_starts=1_000,
                batch_size=64, target_update_interval=500,
                exploration_fraction=0.2, exploration_final_eps=0.05, **common)
else:
    model = PPO(learning_rate=3e-4, n_steps=720, batch_size=72, **common)

model.learn(a.steps, tb_log_name=a.algo)
model.save(f"models/{a.algo}_seed{a.seed}")
eval_env = Monitor(TrafficEnv(ambulance_prob=AMB_PROB))
mean, std = evaluate_policy(model, eval_env, n_eval_episodes=5)
print(f"{a.algo}: mean episode reward {mean:.1f} +/- {std:.1f}")
eval_env.close()
env.close()