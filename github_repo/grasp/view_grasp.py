"""
view_grasp.py — watch the current best (or latest) grasp policy in the PyBullet window.

Usage:
    python view_grasp.py                    # 'best' checkpoint, 5 episodes, deterministic
    python view_grasp.py --tag latest       # the most recent periodic checkpoint
    python view_grasp.py --episodes 10 --stochastic
    python view_grasp.py --dir path\\to\\checkpoint_folder
    python view_grasp.py --headless         # no window, just print the results
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import paths  # noqa: E402  (makes common/, approach/ and grasp/ importable)
import argparse
import sys
import time

import numpy as np

from grasp_config import GraspConfig
from grasp_env import make_env
from segmented_config import SegmentedGraspConfig
from sac_agent import SACAgent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="best", choices=["best", "latest", "demo"])
    ap.add_argument("--dir", default=None, help="checkpoint folder (default: checkpoints/grasp)")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--stochastic", action="store_true", help="sample actions instead of using the mean")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--segmented", action="store_true", help="the segmented-sponge version")
    ap.add_argument("--slow", type=float, default=1.0, help="playback speed factor (<1 = slower)")
    args = ap.parse_args()

    cfg = SegmentedGraspConfig() if args.segmented else GraspConfig()
    if args.dir:
        cfg.checkpoint_dir = args.dir
    agent = SACAgent(cfg)
    if not agent.load_checkpoint(args.tag, load_buffer=False):
        sys.exit(f"No '{args.tag}' checkpoint in {cfg.checkpoint_dir}. Run train_grasp.py first.")
    print(f"Loaded '{args.tag}': episode {agent.episode_count}, step {agent.total_steps:,}, "
          f"best return {agent.best_return:.1f}")

    env = make_env(cfg, None if args.headless else 'human')

    n_success = 0
    for ep in range(1, args.episodes + 1):
        obs, _ = env.reset()
        if not args.headless:
            # The scene is (re)built by reset(), so set the camera after it.
            # Close-up on the sponge (Y-up world; sponge at x~0.06, z~-0.28 on the table)
            env.p.resetDebugVisualizerCamera(cameraDistance=0.55, cameraYaw=40, cameraPitch=-25,
                                             cameraTargetPosition=[0.06, 0.62, -0.28])
        total, max_tips, max_grip, max_lift = 0.0, 0, 0, 0.0
        for step in range(cfg.max_episode_steps):
            action = agent.select_action(obs, deterministic=not args.stochastic)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            max_tips = max(max_tips, info['n_contact'])
            max_grip = max(max_grip, info['grip_steps'])
            max_lift = max(max_lift, info['lift'])
            if not args.headless:
                time.sleep(args.slow * cfg.sim_steps_per_action * cfg.sim_timestep)   # real-time playback
            if step % 25 == 0:
                lo, hi = env._sponge_aabb()
                c = (lo + hi) / 2
                links = sorted({cp[3] for cp in env._contact_points()})
                names = [env.p.getJointInfo(env._robot, l)[12].decode() for l in links]
                print(f"  ep {ep} step {step:3d} | tips on ends {info['n_contact']} (elsewhere {info['n_wrong']}) | "
                      f"grip {info['grip_steps']:3d} | tip dist {info['dist_tips']:.3f} m | "
                      f"assist {'ON ' if info['assisted'] else 'off'} | curl {100*info['wrap']:.0f}% | stall {info['stall']:.1f} | squeeze {info['squeeze']*100:.1f}% | lift {info['lift']*100:.1f} cm | sponge {np.round(c, 3)} | "
                      f"palm {np.round(env._palm_center(), 3)} | touching {names}")
            if terminated or truncated:
                break
        result = info['fail_reason'] or ('success' if info['success'] else 'timeout')
        n_success += result == 'success'
        print(f"Episode {ep}: {result} after {step + 1} steps | return {total:.1f} | "
              f"max tips {max_tips} | longest grip {max_grip} | max lift {max_lift*100:.1f} cm\n")
    print(f"{n_success}/{args.episodes} episodes succeeded")


if __name__ == '__main__':
    main()
