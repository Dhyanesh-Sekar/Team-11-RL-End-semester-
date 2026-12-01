"""
record_end_poses.py — record where the APPROACH policy ends up, to start the GRASP stage there.

Runs the approach (hover) policy in the normal rigid-sponge environment with the approach
stage's own settings, and saves the joint configuration at the end of every successful episode.
The grasp environment resets to one of these poses (plus a tiny jitter), so the arm, table and
sponge are exactly as the approach model leaves them.

Usage:
    python record_end_poses.py [model.pt] [n_episodes]
        default model : models/approach_policy.pt     default episodes : 30
Writes models/approach_end_poses.npz  (q: n x 20 joint angles, palm: n x 3, sponge: n x 3).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import paths  # noqa: E402  (makes common/, approach/ and grasp/ importable)
import sys

import numpy as np

from base_config import SACConfig
from base_env import PyBulletSpongeEnv
from export_approach import DeterministicGrasper

OUT = paths.APPROACH_POSES


def main(model=None, out=OUT, n_eps=None):
    """model: anything with predict(obs); by default the SAC approach policy from the command line."""
    if model is None:
        model = DeterministicGrasper(sys.argv[1] if len(sys.argv) > 1 else paths.APPROACH_MODEL)
        n_eps = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    env = PyBulletSpongeEnv(SACConfig(), render_mode=None)
    rng = np.random.default_rng(0)

    qs, palms, sponges = [], [], []
    elbow = None
    for ep in range(n_eps):
        # episode 0 is the pure deterministic policy; the rest add action noise for variety
        noise = 0.0 if ep == 0 else 0.05     # small: starts stay over the sponge
        obs, _ = env.reset()
        for _ in range(env.cfg.max_episode_steps):
            a = model.predict(obs)
            if noise:
                a = np.clip(a + noise * rng.standard_normal(a.shape), -1.0, 1.0)
            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
        ok = bool(info.get('success'))
        print(f"episode {ep:2d}: {'success' if ok else 'FAILED '} {info.get('fail_reason', '')}")
        if ok:
            q, _, _ = env._get_joint_states()
            q = q.astype(np.float64)
            # same elbow height in every start pose (that of the noise-free hover) plus the extra bend:
            # only ~4 mm separates the palm from the sponge, so it must not vary
            if elbow is None:
                elbow = q[1] + env.cfg.handoff_elbow
            q[1] = elbow
            qs.append(q)
            palms.append(env._palm_center())
            sponges.append(np.array(env._sponge_initial_pos, dtype=np.float64))
    if not qs:
        sys.exit("No successful approach episodes - nothing saved.")
    np.savez(out, q=np.array(qs), palm=np.array(palms), sponge=np.array(sponges))
    q = np.array(qs)
    print(f"\nSaved {len(qs)}/{n_eps} end poses to {out}")
    print("arm joints (shoulder, elbow, wrist) mean:", np.round(q[:, :3].mean(0), 3),
          "std:", np.round(q[:, :3].std(0), 3))
    print("palm centre mean:", np.round(np.array(palms).mean(0), 3))


if __name__ == '__main__':
    main()
