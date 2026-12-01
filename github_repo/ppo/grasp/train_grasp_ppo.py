"""
train_grasp_ppo.py — PPO training of the GRASP stage (segmented sponge).

    python ppo/grasp/train_grasp_ppo.py
    options: --resume --steps N --envs N --dir D --new-elbow --own-poses

By default it uses the same rules and start poses as the kept SAC grasp model.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import paths  # noqa: E402,F401

from ppo_config import grasp_setup
from ppo_trainer import arguments, train

if __name__ == "__main__":
    args = arguments("PPO grasp training", grasp=True)
    cfg, ppo = grasp_setup(args.new_elbow, args.own_poses)
    train("grasp", cfg, ppo, args)
