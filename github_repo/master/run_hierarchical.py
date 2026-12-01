"""
run_hierarchical.py — the whole task, with a rule-based top level choosing between three skills.

    APPROACH (policy)  ->  ORIENT (scripted)  ->  GRASP (policy)  ->  LIFT (scripted)  ->  hold

The SAC chain (this file) and the PPO chain (ppo/master) use these same rules.

Switching rules
    approach -> orient: the approach policy reports success (then the small extra elbow bend)
    orient   -> grasp : the arm has reached the grasp start pose (the same one for SAC and PPO)
    grasp    -> lift  : at least --tips fingertips hold the sponge for --hold steps in a row
    lift     -> hold  : the sponge's lowest point is LIFT_HEIGHT off the table
The result is "lifted" if the sponge is still off the table after HOLD_STEPS of holding.

The approach policy is run first, in its own simulation (PyBulletSpongeEnv); its arm motion is
then played back in the grasp world, followed by the ORIENT move (also played back).

Usage (from the project folder):
    python master/run_hierarchical.py                  # window, 5 episodes
    python master/run_hierarchical.py --headless --episodes 10
    python master/run_hierarchical.py --slow 3         # slower playback
The grasp model is models/grasp_segmented/ (a kept copy of the best segmented-sponge checkpoint).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import paths  # noqa: E402  (makes common/, approach/ and grasp/ importable)
import argparse
import os
import time

import numpy as np

from base_config import SACConfig
from base_env import PyBulletSpongeEnv
from export_approach import DeterministicGrasper
from grasp_env import make_env
from sac_agent import SACAgent
from segmented_config import SegmentedGraspConfig

GRASP_MODEL_DIR = os.path.join(paths.MODELS, "grasp_segmented")
LIFT_HEIGHT = 0.05     # m, lowest point this high = stop raising
LIFT_STEPS = 60        # give up raising after this many steps
HOLD_STEPS = 30        # then keep still this long
HANDOVER_RAISE = 0.2   # rad the elbow is raised while moving to a new start pose
HANDOVER_FRAMES = 60


def handover_path(start: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Joint-space move from where an approach ended to the grasp's start pose: raise the elbow,
    move across, lower - so that the hand does not sweep sideways through the sponge."""
    up_from, up_to = start.copy(), target.copy()
    up_from[1] += HANDOVER_RAISE
    up_to[1] += HANDOVER_RAISE
    legs = ((start, up_from, 15), (up_from, up_to, HANDOVER_FRAMES - 30), (up_to, target, 15))
    return np.array([a + (b - a) * f for a, b, n in legs for f in np.linspace(0, 1, n + 1)[1:]])


def run_approach(episodes: int, load_approach=None):
    """Per episode: the joint angles the approach policy goes through, ending at the handover pose."""
    model = load_approach() if load_approach else DeterministicGrasper(paths.APPROACH_MODEL)
    env = PyBulletSpongeEnv(SACConfig())
    rng = np.random.default_rng(0)
    runs, elbow = [], None
    for ep in range(episodes):
        noise = 0.0 if ep == 0 else 0.05          # a little variety, as for the recorded start poses
        obs, _ = env.reset()
        path = [env._get_joint_states()[0].astype(np.float64)]
        for _ in range(env.cfg.max_episode_steps):
            action = model.predict(obs)
            if noise:
                action = np.clip(action + noise * rng.standard_normal(action.shape), -1.0, 1.0)
            obs, _, term, trunc, info = env.step(action)
            path.append(env._get_joint_states()[0].astype(np.float64))
            if term or trunc:
                break
        if not info.get('success'):
            runs.append(None)
            continue
        end = path[-1].copy()
        if elbow is None:
            elbow = end[1] + env.cfg.handoff_elbow     # same elbow height every time
        end[1] = elbow
        path += [path[-1] + (end - path[-1]) * f for f in np.linspace(0.05, 1.0, 20)]
        runs.append(np.array(path))
    env.p.disconnect()                                 # only one simulation at a time
    return runs


def load_sac_grasp(cfg):
    cfg.checkpoint_dir = GRASP_MODEL_DIR
    agent = SACAgent(cfg)
    if not agent.load_checkpoint('best', load_buffer=False):
        raise SystemExit(f"No grasp model in {GRASP_MODEL_DIR}")
    return agent


def main(load_grasp=load_sac_grasp, load_approach=None, handover_poses=paths.APPROACH_POSES):
    """The loaders let ppo/master reuse the same rules with PPO policies.  handover_poses: the grasp
    start poses; in ORIENT the top level moves the arm to pose number (episode - 1), so that the SAC
    and PPO chains begin each episode's grasp from the identical pose.  None = no ORIENT stage."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--slow", type=float, default=1.0, help="playback time per step (bigger = slower)")
    ap.add_argument("--tips", type=int, default=3, help="fingertips needed before lifting")
    ap.add_argument("--hold", type=int, default=3, help="... for this many steps in a row")
    args = ap.parse_args()

    cfg = SegmentedGraspConfig()
    cfg.seg_elbow_lead = 10.0            # the elbow behaviour this grasp policy was trained with
    cfg.success_lift_steps = 10 ** 6     # this script decides when the lift is done
    cfg.start_jitter = 0.0               # start exactly at the pose the arm was brought to
    agent = load_grasp(cfg)

    print("[APPROACH] running the approach policy ...", flush=True)
    runs = run_approach(args.episodes, load_approach)
    if handover_poses:
        targets = np.load(handover_poses)['q']
        runs = [None if path is None else
                np.concatenate([path, handover_path(path[-1], targets[i % len(targets)])])
                for i, path in enumerate(runs)]

    env = make_env(cfg, None if args.headless else 'human')
    pause = 0.0 if args.headless else args.slow * cfg.sim_steps_per_action * cfg.sim_timestep
    gripped = lifted = 0
    for ep, path in enumerate(runs, start=1):
        if path is None:
            print(f"Episode {ep}: approach failed")
            continue
        env._start_poses = path[-1:]
        obs, _ = env.reset(seed=ep)
        if handover_poses:
            moved = np.abs(path[-1] - path[-HANDOVER_FRAMES - 1])[:3]
            print(f"Episode {ep}: orient to start pose {(ep - 1) % len(targets)} - "
                  f"shoulder/elbow/wrist moved by {np.round(moved, 3)} rad", flush=True)
        if not args.headless:
            env.p.resetDebugVisualizerCamera(0.55, 40, -25, [0.06, 0.62, -0.28])
            for q in path:                              # show the approach
                for j, v in zip(env._joint_indices, q):
                    env.p.resetJointState(env._robot, j, float(v))
                time.sleep(args.slow / 60.0)
            obs, _ = env.reset(seed=ep)     # clean start state (playback disturbs the simulation)
            env.p.resetDebugVisualizerCamera(0.55, 40, -25, [0.06, 0.62, -0.28])

        stage, count, steps, best, result = 'grasp', 0, 0, 0.0, None
        for t in range(cfg.max_episode_steps + LIFT_STEPS + HOLD_STEPS):
            if stage == 'grasp':
                action = agent.select_action(obs, deterministic=True)
            else:                                       # fingers and wrist keep their targets
                action = np.zeros(cfg.action_dim, np.float32)
                action[1] = 1.0 if stage == 'lift' else 0.0
            obs, _, term, _, info = env.step(action)
            time.sleep(pause)
            steps += 1
            best = max(best, info['clearance'])

            if stage == 'grasp':
                count = count + 1 if len(env._anchors) >= args.tips else 0
                if count >= args.hold:
                    real = env.p.getJointState(env._robot, env._joint_indices[1])[0]
                    env._current_q[1] = real            # lift from where the elbow really is
                    stage, steps = 'lift', 0
                    gripped += 1
                    print(f"Episode {ep}: grip at step {t} ({len(env._anchors)} fingertips) -> lifting", flush=True)
                elif steps >= cfg.max_episode_steps:
                    result = "no grip"
            elif stage == 'lift':
                if info['clearance'] >= LIFT_HEIGHT or steps >= LIFT_STEPS:
                    stage, steps = 'hold', 0
            elif steps >= HOLD_STEPS:
                result = "lifted" if info['clearance'] > cfg.grasp_lift_required else "not lifted"
            if term and result is None:
                result = info['fail_reason'] or "ended"
            if result:
                break
        lifted += result == "lifted"
        print(f"Episode {ep}: {result} | lowest point reached {best * 100:.1f} cm, "
              f"now {info['clearance'] * 100:.1f} cm | fingertips holding {len(env._anchors)}", flush=True)
    print(f"\nGrip formed in {gripped}/{args.episodes}, lifted and held in {lifted}/{args.episodes}")


if __name__ == '__main__':
    main()
