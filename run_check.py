"""Run: python run_check.py   (add --gui to watch)"""
import sys
from stable_baselines3.common.env_checker import check_env
from sim.sumo_env import SumoTrafficEnv

gui = "--gui" in sys.argv
if not gui:
    test_env = SumoTrafficEnv(duration=300)
    check_env(test_env)
    test_env.close()
env = SumoTrafficEnv(duration=600, gui=gui)
env.reset(seed=1)
done, step = False, 0
while not done:
    _, reward, _, done, info = env.step((step // 6) % 4)  # 30 s per approach
    step += 1
    if step % 20 == 0:
        print(f"t={step * 5}s queue={info['total_queue']:.0f} reward={reward:.2f}")
env.close()
print("OK")
