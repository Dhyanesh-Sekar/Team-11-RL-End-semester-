"""
train_grasp_segmented.py — SAC training of the grasp stage with the SEGMENTED sponge.

Same trainer as train_grasp.py; results go to checkpoints/grasp_segmented.

Usage:
    python grasp/make_demos.py 40 --segmented      # once: demonstrations for this sponge
    python grasp/train_grasp_segmented.py          # same options as train_grasp.py
    python grasp/view_grasp.py --segmented         # watch the result
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import paths  # noqa: E402  (makes common/, approach/ and grasp/ importable)

import train_grasp
from segmented_config import SegmentedGraspConfig

if __name__ == '__main__':
    train_grasp.main(SegmentedGraspConfig())
