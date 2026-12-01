"""
view_approach_ppo.py — watch the PPO approach policy.

    python ppo/approach/view_approach_ppo.py [--tag latest] [--episodes 3] [--headless]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import paths  # noqa: E402,F401
import argparse
import time

from base_config import SACConfig
from base_env import PyBulletSpongeEnv
from ppo_approach_policy import PPOApproachPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="best", choices=["best", "latest"])
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()
    model = PPOApproachPolicy(args.tag)
    env = PyBulletSpongeEnv(SACConfig(), render_mode=None if args.headless else "human")
    wins = 0
    for ep in range(1, args.episodes + 1):
        obs, _ = env.reset()
        total = 0.0
        for step in range(env.cfg.max_episode_steps):
            obs, reward, term, trunc, info = env.step(model.predict(obs))
            total += reward
            if not args.headless:
                time.sleep(1.0 / 240)
            if term or trunc:
                break
        wins += bool(info.get("success"))
        print(f"Episode {ep}: {info.get('fail_reason') or ('success' if info.get('success') else 'timeout')} "
              f"after {step + 1} steps | return {total:.1f}")
    print(f"{wins}/{args.episodes} succeeded")


if __name__ == "__main__":
    main()
