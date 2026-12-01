"""
make_demos.py — record demonstration episodes of the wrapped grasp, to teach the policy quickly.

1. Solves for hand poses with the thumb on the side and the four fingers curled behind the sponge.
2. Drives from the normal start pose to ONE such pose (curl all fingers together - they already
   reach past the sponge - then lift with the elbow) and records every step.  Every action depends
   only on what the policy can observe (joint angles), never on the time step: a policy has no
   clock, and demonstrations that "wait, then move" are imitated as barely moving at all.  A little noise is added to the executed actions so the data also
   shows how to recover; the stored action is the intended (noise-free) one.

Usage (from the project folder):   python grasp/make_demos.py [episodes] [--segmented]
Writes models/grasp_demos.npz (or grasp_demos_segmented.npz), which the trainer picks up.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import paths  # noqa: E402  (makes common/, approach/ and grasp/ importable)
import multiprocessing as mp
import sys

import numpy as np

from grasp_config import GraspConfig
from segmented_config import SegmentedGraspConfig

N_POSES = 4


def solve_pose(seed: int, cfg=None) -> np.ndarray:
    """Cross-entropy search for joint angles with every tip on its place and the fingers curled."""
    from grasp_env import make_env
    cfg = cfg or GraspConfig()
    env = make_env(cfg)
    env.reset(seed=0)
    p, r, ji = env.p, env._robot, env._joint_indices
    lo, hi = env._sponge_aabb()
    centre, half = (np.array(lo) + hi) / 2.0, (np.array(hi) - lo) / 2.0
    box = p.createCollisionShape(p.GEOM_BOX, halfExtents=list(half))
    q0 = np.load(cfg.approach_poses_file)['q'][0]
    low, up = np.array(cfg.joint_limits_lower, float), np.array(cfg.joint_limits_upper, float)
    for k, band in ((1, cfg.elbow_band), (2, cfg.wrist_band)):
        low[k], up[k] = max(low[k], q0[k] - band), min(up[k], q0[k] + band)
    free = np.ones(20, bool)
    free[0] = False
    tips = set(env._tip_indices)
    rng = np.random.default_rng(seed)

    def cost(q):
        for j, v in zip(ji, q):
            p.resetJointState(r, j, float(v))
        d = env._side_distances(lo, hi)
        inside = sum(max(0.0, -x[8] - 0.004) for x in p.getClosestPoints(
            bodyA=r, bodyB=-1, distance=0.0, collisionShapeB=box, collisionShapePositionB=list(centre)))
        table = sum(max(0.0, -x[8] - (cfg.tip_table_depth if x[3] in tips else 0.004))
                    for x in p.getClosestPoints(r, env._table, 0.0))
        curl = np.mean([np.clip((q[3 * k + 1] + q[3 * k + 2]) / cfg.wrap_curl, 0, 1) for k in range(1, 5)])
        return d[0] + d[1:].mean() + 3 * inside + 3 * table + 0.01 * (1 - curl)

    mu, sd = np.clip(q0, low, up), (up - low) / 2 * free
    best_cost, best_q = np.inf, mu
    for _ in range(60):
        cand = np.clip(mu + sd * rng.standard_normal((160, 20)), low, up)
        cand[:, ~free] = q0[~free]
        costs = np.array([cost(q) for q in cand])
        order = np.argsort(costs)
        mu, sd = cand[order[:20]].mean(0), cand[order[:20]].std(0) + 0.01 * free
        if costs[order[0]] < best_cost:
            best_cost, best_q = costs[order[0]], cand[order[0]]
    env.p.disconnect()
    return float(best_cost), best_q


def record(args):
    """One demonstration episode."""
    ep, pose, cfg = args
    from grasp_env import make_env
    env = make_env(cfg)
    obs, _ = env.reset(seed=500 + ep)
    rng = np.random.default_rng(ep)
    step = np.full(20, cfg.finger_step)
    step[:3] = cfg.arm_step
    data, best_back, success = [], 0, False
    noise = 0.0 if ep == 0 else 0.10
    hand = slice(3, 20)                    # fingers + thumb
    for t in range(cfg.max_episode_steps):
        q = env._current_q
        goal = pose.copy()
        # once the hand has closed, lift with the elbow (a condition the policy can see)
        closed = np.abs(q[3:15] - pose[3:15]).mean() < 0.12
        if closed:
            goal[1] = pose[1] + 0.17
        action = np.clip((goal - q) / step, -1.0, 1.0)
        action[hand] = np.clip(action[hand], -0.35, 0.35)     # curl smoothly (~0.07 rad per step)
        action[1] = np.clip(action[1], -0.12 if not closed else -0.1, 0.12 if not closed else 0.1)
        action[0] = 0.0
        action = action.astype(np.float32)
        executed = np.clip(action + noise * rng.standard_normal(20), -1.0, 1.0).astype(np.float32)
        next_obs, reward, terminated, truncated, info = env.step(executed)
        # the buffer must hold the action that was really executed; imitation uses the intended one
        data.append((obs, executed, action, reward, next_obs,
                     bool(terminated and not info['success'])))
        obs = next_obs
        best_back = max(best_back, info['fingers_back'])
        success |= bool(info['success'])
        if terminated or truncated or t > 170:
            break
    return data, best_back, success, info['fail_reason']


def main():
    numbers = [a for a in sys.argv[1:] if a.isdigit()]
    n_eps = int(numbers[0]) if numbers else 60
    cfg = SegmentedGraspConfig() if "--segmented" in sys.argv else GraspConfig()
    with mp.Pool(min(6, cfg.num_envs)) as pool:
        print(f"Solving for the best wrapped hand pose ({N_POSES} tries) ...", flush=True)
        # one target for all demonstrations: different targets from the same state would average out
        pose = min(pool.starmap(solve_pose, [(s, cfg) for s in range(1, N_POSES + 1)]), key=lambda r: r[0])[1]
        print(f"Recording {n_eps} demonstration episodes ...", flush=True)
        kept, succ, backs = [], 0, []
        jobs = [(i, pose, cfg) for i in range(n_eps)]
        for k, (data, back, success, fail) in enumerate(pool.imap_unordered(record, jobs), start=1):
            backs.append(back)
            if fail not in ('sim_unstable', 'sponge_fell', 'dropped') and back >= 3:
                kept.append(data)
                succ += success
            print(f"  episode {k:3d}/{n_eps}: fingers behind {back} | {'success' if success else fail or 'no success'}",
                  flush=True)
    if not kept:
        sys.exit("No usable demonstrations - nothing saved.")
    flat = [step for episode in kept for step in episode]
    np.savez_compressed(
        cfg.demo_file,
        obs=np.array([s[0] for s in flat], np.float32), executed=np.array([s[1] for s in flat], np.float32),
        intended=np.array([s[2] for s in flat], np.float32), reward=np.array([s[3] for s in flat], np.float32),
        next_obs=np.array([s[4] for s in flat], np.float32), done=np.array([s[5] for s in flat], np.float32))
    print(f"\nKept {len(kept)}/{n_eps} episodes ({len(flat)} steps), {succ} of them successful. "
          f"Fingers behind (mean of all): {np.mean(backs):.1f}\nSaved {cfg.demo_file}")


if __name__ == '__main__':
    main()
