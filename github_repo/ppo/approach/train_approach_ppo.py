"""
train_approach_ppo.py — PPO training of the APPROACH stage (same environment as train_approach.py).

    python ppo/approach/train_approach_ppo.py            (--resume, --steps N, --envs N, --dir D)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import paths  # noqa: E402,F401

from ppo_config import approach_setup
from ppo_trainer import arguments, train

if __name__ == "__main__":
    args = arguments("PPO approach training", grasp=False)
    cfg, ppo = approach_setup()
    train("approach", cfg, ppo, args)
