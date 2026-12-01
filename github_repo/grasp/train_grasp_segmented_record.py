"""
train_grasp_segmented_record.py — a fresh SAC grasp run, to record its training history.

Uses the rules the locked SAC model (and the PPO runs) were trained under: no elbow anti-wind-up
and no elbow-raise reward.  train_grasp_segmented.py uses the newer elbow rules instead.
Results and episodes.csv go to checkpoints/grasp_segmented; SAC_locked/ is not touched.

    python grasp/train_grasp_segmented_record.py            # new run
    python grasp/train_grasp_segmented_record.py --resume   # continue it
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import paths  # noqa: E402  (makes common/, approach/ and grasp/ importable)

import train_grasp
from segmented_config import SegmentedGraspConfig

if __name__ == '__main__':
    cfg = SegmentedGraspConfig()
    cfg.seg_elbow_lead, cfg.w_elbow_raise = 10.0, 0.0
    train_grasp.main(cfg)
