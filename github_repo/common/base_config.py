"""
base_config.py — All hyperparameters for the SAC sponge-manipulation system.

Change values here; every other module imports from this file.
"""

import os
from dataclasses import dataclass, field
from typing import List


import numpy as np

import paths
from robot_spec import N_JOINTS, OBS_DIM, ACTIVE_JOINTS, limit_arrays


@dataclass
class SACConfig:
    # ------------------------------------------------------------------
    # Environment / robot dimensions
    # ------------------------------------------------------------------
    # Joint count / order is defined ONCE in robot_spec.py (CV_Armv3: 20 joints,
    # thumb base is a 3-joint X/Y/Z ball).  Dims below are derived from it.
    action_dim: int   = N_JOINTS
    obs_dim:    int   = OBS_DIM  # 3*N_JOINTS + 65; see base_env.py
    n_fingers:  int   = 5
    arm_urdf_path: str = ""      # "" -> assets/robot_arm/robot_arm.urdf
    # Joints the policy actually drives (others hold their reset target).
    # Default (hover-only stage): arm only; thumb and fingers hold 0. Add names to drive them.
    active_joints: List[str] = field(default_factory=lambda: list(ACTIVE_JOINTS))

    # Action is a normalised delta in [-1, 1]; scaled inside env.step()
    action_scale: float = 0.15   # Balanced speed for escaping the start and maintaining stability
    sim_steps_per_action:int = 10         # Standard frequency to allow physics to move

    # ------------------------------------------------------------------
    # SAC core
    # ------------------------------------------------------------------
    gamma:          float = 0.99     # discount factor
    tau:            float = 0.005    # polyak averaging coefficient
    alpha_init:     float = 0.2      # initial entropy temperature
    # target_entropy heuristic: −dim(A), can tune ±50 %
    target_entropy: float = -float(N_JOINTS)
    auto_tune_alpha: bool = True

    # ------------------------------------------------------------------
    # Neural network architecture
    # ------------------------------------------------------------------
    hidden_dims: List[int] = field(default_factory=lambda: [256, 256, 256])

    # ------------------------------------------------------------------
    # Optimisation
    # ------------------------------------------------------------------
    lr_actor:   float = 3e-4
    lr_critic:  float = 3e-4
    lr_alpha:   float = 3e-4
    batch_size: int   = 256
    updates_per_step: int = 1   # gradient steps per env step

    # ------------------------------------------------------------------
    # Replay buffer  (persists across ALL episodes — core off-policy)
    # ------------------------------------------------------------------
    buffer_size:    int  = 1_000_000
    learning_starts: int = 10_000   # random-action warm-up steps

    # ------------------------------------------------------------------
    # Episode / training budget
    # ------------------------------------------------------------------
    max_episode_steps:   int = 1000  # Doubled to compensate for halved action_scale
    max_training_steps:  int = 10_000_000

    # ------------------------------------------------------------------
    # Curriculum phases  (step boundaries)
    # ------------------------------------------------------------------
    phase1_end: int = 500_000    # phase 1: reach only
    phase2_end: int = 1_000_000  # phase 2: reach + grasp
    phase3_end: int = 2_000_000  # phase 3: reach + grasp + lift
    #                              phase 4: full task + deformation penalty

    # ------------------------------------------------------------------
    # Reward weights
    # ------------------------------------------------------------------
    w_approach:   float = 200.0   # Doubled for stronger attraction
    w_proximity:  float = 100.0   # Doubled
    w_grasp:      float = 2.0
    w_lift:       float = 3.0
    w_lift_vel:   float = 0.5
    w_deform:     float = 5.0   # only active in phase 4
    w_smooth:     float = 0.1
    w_energy:     float = 0.05
    w_self_collision: float = 5.0
    # Sponge-disturbance penalties (hover stage: the hand should not touch or shove the sponge).
    # Scale reference: near the sponge the magnet term pays ~+80..+150 per step.
    w_sponge_contact: float = 3.0     # per step while any hand/arm link touches the sponge
    w_sponge_push:    float = 100.0   # per metre the sponge has slid sideways beyond push_tol
    sponge_push_tol:  float = 0.01    # m, free sideways slide before the push penalty starts
    sponge_push_cap:  float = 10.0    # max push penalty per step
    r_sponge_fell:    float = -300.0  # terminal: sponge pushed off the table (was -50)

    # ── Scene layout (world metres), shared by BOTH stages so their setups are identical ──
    # The sponge is 3 cm toward the fingers from directly below robot_spec.PALM_POINT_LOCAL (in the
    # approach policy's hover), so the wrist does not crowd it.
    sponge_x:         float = 0.0737
    sponge_z:         float = -0.2540
    sponge_y:         float = 0.6145    # resting height of the centre on the table
    table_x:          float = -0.07     # table shifted so the sponge sits well inside its edge
    # The approach policy was trained aiming at a sponge at (0.100, -0.274).  To keep its arm
    # motion unchanged, the approach stage senses an "aim point" = sponge position + this offset.
    # Set to (0, 0) if the approach policy is ever retrained with the sponge where it is now.
    approach_aim_x:   float = 0.0263
    approach_aim_z:   float = -0.0200

    # After the approach policy reaches its hover, the elbow bends this much further (rad, negative
    # = down toward the table).  The palm surface touches the sponge at about -0.019.
    handoff_elbow:    float = -0.012

    # Joint limits (rad), per joint in robot_spec.JOINT_NAMES order.
    # Edit them in robot_spec.JOINT_LIMITS (keyed by joint name).
    joint_limits_lower: np.ndarray = field(default_factory=lambda: limit_arrays()[0])
    joint_limits_upper: np.ndarray = field(default_factory=lambda: limit_arrays()[1])

    # ------------------------------------------------------------------
    # Hover damping: viscous brake on the arm when the palm centre is above
    # the sponge centre.  w ramps 0→1 as horizontal (X/Z) offset falls from
    # hover_outer_r to hover_inner_r, and only while palm is above sponge.
    # ------------------------------------------------------------------
    arm_lock:           bool  = True    # False: never freeze the arm (grasp stage needs it free)
    hover_damping:      bool  = True
    hover_outer_r:      float = 0.25    # m, damping starts
    hover_inner_r:      float = 0.03    # m, full damping
    hover_max_height:   float = 0.30    # m, palm must be within this above sponge centre
    # Measured (CV_Armv3, kp=1 base): lowering positionGain brakes cleanly; raising
    # velocityGain above 1.0 leaves the arm ringing after a push, so it defaults to 0.
    hover_kp_drop:      float = 0.5     # arm positionGain = 1 - drop*w  (soft/braking arm near sponge)
    hover_vel_gain_max: float = 0.0     # extra velocityGain at w=1 (added to PyBullet default 1.0)
    hover_action_atten: float = 0.3     # arm deltas scaled by (1 - atten*w)
    # Settle ramp: once the palm is at a "good spot" the brake ramps up to a full hold.
    hover_settle_xz:    float = 0.05    # m, palm-centre horizontal offset counted as "good spot"
    hover_settle_dist:  float = 0.10    # m, palm → sponge-top distance counted as "good spot"
    hover_settle_steps: int   = 20      # env steps at the good spot to reach full hold (s=1)
    r_success:    float = 10.0  # sparse terminal bonus
    r_fail:       float = -5.0  # sparse terminal penalty

    # Deformation thresholds (fraction of original volume)
    deform_soft: float = 0.10   # penalty starts here (10 %)
    deform_hard: float = 0.15   # episode terminates here (15 %)

    # Lift success criterion
    lift_goal_m: float = 0.10   # sponge must rise 10 cm

    # ------------------------------------------------------------------
    # Observation normalisation (online running mean / std)
    # ------------------------------------------------------------------
    normalize_obs: bool  = True
    norm_clip:     float = 10.0   # clip normalised obs to ±norm_clip

    # ------------------------------------------------------------------
    # Checkpointing & logging
    # ------------------------------------------------------------------
    # Anchored to the project root (not the cwd): checkpoints/approach.
    checkpoint_dir:      str = os.path.join(paths.CHECKPOINTS, "approach")
    save_freq_episodes:  int = 100    # save 'latest' every N episodes
    buffer_save_freq:    int = 500    # save buffer every N episodes
    eval_freq_episodes:  int = 50     # run evaluation every N episodes
    log_freq_steps:      int = 1_000  # TensorBoard log every N steps
    n_eval_episodes:     int = 10     # episodes per evaluation run
    save_buffer:         bool = True  # include replay buffer in checkpoint