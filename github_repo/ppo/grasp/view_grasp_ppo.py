"""
view_grasp_ppo.py — watch the PPO grasp policy.

    python ppo/grasp/view_grasp_ppo.py [--tag latest] [--episodes 5] [--headless] [--slow 3]
                                       [--new-elbow] [--own-poses]   (as used in training)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import paths  # noqa: E402,F401
import argparse
import time

from grasp_env import make_env
from ppo_agent import PPOAgent
from ppo_config import active_mask, grasp_setup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="best", choices=["best", "latest"])
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--slow", type=float, default=1.0)
    ap.add_argument("--new-elbow", action="store_true")
    ap.add_argument("--own-poses", action="store_true")
    args = ap.parse_args()

    cfg, ppo = grasp_setup(args.new_elbow, args.own_poses)
    agent = PPOAgent(cfg, ppo, active_mask(cfg))
    if not agent.load_checkpoint(args.tag):
        raise SystemExit("Run ppo/grasp/train_grasp_ppo.py first.")
    env = make_env(cfg, None if args.headless else "human")
    wins = 0
    for ep in range(1, args.episodes + 1):
        obs, _ = env.reset()
        if not args.headless:
            env.p.resetDebugVisualizerCamera(0.55, 40, -25, [0.06, 0.62, -0.28])
        total, tips, high = 0.0, 0, 0.0
        for step in range(cfg.max_episode_steps):
            obs, reward, term, trunc, info = env.step(agent.select_action(obs, deterministic=True))
            total += reward
            tips = max(tips, info["n_contact"])
            high = max(high, info["clearance"])
            if not args.headless:
                time.sleep(args.slow * cfg.sim_steps_per_action * cfg.sim_timestep)
            if term or trunc:
                break
        result = info["fail_reason"] or ("success" if info["success"] else "timeout")
        wins += result == "success"
        print(f"Episode {ep}: {result} after {step + 1} steps | return {total:.1f} | max tips {tips} | "
              f"off table {high * 100:.1f} cm")
    print(f"{wins}/{args.episodes} succeeded")


if __name__ == "__main__":
    main()
