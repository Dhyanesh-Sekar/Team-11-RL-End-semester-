"""
segmented_config.py — GraspConfig for the SEGMENTED sponge (see segmented_env.py).

Rewards, joint limits and training settings are inherited from grasp_config.py; only the sponge,
the physics timestep and where results are saved differ.
"""
import os
from dataclasses import dataclass

import paths
from grasp_config import GraspConfig


@dataclass
class SegmentedGraspConfig(GraspConfig):
    sponge_model:   str = "segmented"
    checkpoint_dir: str = os.path.join(paths.CHECKPOINTS, "grasp_segmented")
    demo_file:      str = os.path.join(paths.MODELS, "grasp_demos_segmented.npz")

    # stiff springs need a small timestep (same simulated time per action as the soft version)
    sim_timestep:         float = 1.0 / 480.0
    sim_steps_per_action: int   = 20

    # fingers: max joint torque.  The soft version's 10 Nm throws a solid sponge across the room;
    # this still presses with a few newtons, enough to dent a pad by several mm.
    finger_force: float = 0.4          # Nm
    seg_press:    float = 0.003        # m, fingertip target depth inside the face

    # elbow: the part that lifts
    seg_elbow_lead: float = 0.03       # rad the elbow target may be ahead of the real joint
    w_elbow_raise:  float = 600.0      # per rad of new elbow height while gripping (+0.1 rad = +60)

    # ── the sponge ──
    seg_count:         int   = 12      # slices along the 162 mm length (13.5 mm each)
    seg_mass:          float = 0.1     # kg, whole sponge
    # local dents (pads on the back face and both ends)
    seg_pad_depth:     float = 0.015   # m, back pad thickness
    seg_end_pad_depth: float = 0.010   # m, end pad thickness
    seg_pad_mass:      float = 0.004   # kg each
    seg_pad_k:         float = 600.0   # N/m per pad: 1 N dents about 1.7 mm
    seg_pad_c:         float = 1.0     # N s/m
    seg_pad_travel:    float = 0.008   # m, hard stop: the foam is fully compressed here
    seg_pad_spread:    float = 0.35    # share of a neighbour's dent a pad follows
    # bending along the length
    seg_bend_k:        float = 1.5     # Nm/rad per joint
    seg_bend_c:        float = 0.002   # Nm s/rad
    seg_bend_limit:    float = 0.12    # rad per joint
    # grip assist: strongest pull one fingertip pin can pass on (the sponge weighs about 1 N)
    seg_anchor_force:  float = 6.0     # N
