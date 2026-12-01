"""
run_hierarchical_ppo.py — the same approach -> grasp -> lift chain as master/run_hierarchical.py,
with PPO policies.  Same switching rules, seeds and options, so the final counts are comparable.

    python ppo/master/run_hierarchical_ppo.py [--headless] [--episodes 10]
Grasp model: models/ppo/grasp_segmented/ if present, else checkpoints/ppo/grasp_segmented/.
Approach: the PPO approach policy; --sac-approach uses the SAC one instead (to compare grasps alone).
As in the SAC chain, the top level then moves the arm to the grasp start pose of that episode (the
same pose the SAC chain uses).  --no-handover skips that (for a grasp trained --own-poses).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import paths  # noqa: E402

import run_hierarchical
from ppo_agent import PPOAgent
from ppo_approach_policy import PPOApproachPolicy
from ppo_config import active_mask, grasp_setup


def load_grasp(cfg):
    kept = _os.path.join(paths.PPO_MODELS, "grasp_segmented")
    run_cfg, ppo = grasp_setup()
    cfg.checkpoint_dir = kept if _os.path.exists(_os.path.join(kept, "ppo_best.pt")) else run_cfg.checkpoint_dir
    agent = PPOAgent(cfg, ppo, active_mask(cfg))
    if not agent.load_checkpoint("best"):
        raise SystemExit("No PPO grasp model: run ppo/grasp/train_grasp_ppo.py first.")
    return agent


if __name__ == "__main__":
    sac_approach = "--sac-approach" in _sys.argv
    if sac_approach:
        _sys.argv.remove("--sac-approach")
    handover = "--no-handover" not in _sys.argv
    if "--no-handover" in _sys.argv:
        _sys.argv.remove("--no-handover")
    run_hierarchical.main(load_grasp=load_grasp,
                          load_approach=None if sac_approach else (lambda: PPOApproachPolicy("best")),
                          handover_poses=paths.APPROACH_POSES if handover else None)
