"""
paths.py — where everything lives.  Importing it also makes the code folders importable.

Every runnable script starts by adding this folder to sys.path and importing this module.
"""
import os
import sys

ROOT        = os.path.dirname(os.path.abspath(__file__))
ASSETS      = os.path.join(ROOT, "assets")
MODELS      = os.path.join(ROOT, "models")
CHECKPOINTS = os.path.join(ROOT, "checkpoints")

APPROACH_MODEL = os.path.join(MODELS, "approach_policy.pt")
APPROACH_POSES = os.path.join(MODELS, "approach_end_poses.npz")

# PPO counterpart (comparative study), see ppo/README.md
PPO_MODELS        = os.path.join(MODELS, "ppo")
PPO_CHECKPOINTS   = os.path.join(CHECKPOINTS, "ppo")
PPO_APPROACH_POSES = os.path.join(PPO_MODELS, "approach_end_poses.npz")

for _folder in ("common", "approach", "grasp", "master",
                os.path.join("ppo", "common"), os.path.join("ppo", "approach"),
                os.path.join("ppo", "grasp"), os.path.join("ppo", "master")):
    _p = os.path.join(ROOT, _folder)
    if _p not in sys.path:
        sys.path.insert(0, _p)
