"""
grasp_config.py — settings for the soft-sponge GRASP stage (second level of the hierarchy).

Hierarchy:  master policy (trained later)  ->  APPROACH policy  |  GRASP policy
  * approach : 3 arm joints, brings the palm over the sponge (models/approach_policy.pt)
  * grasp    : starts where the approach ended; shoulder frozen; elbow + wrist may move a
               bit (a band around the approach pose); fingers + thumb are fully free.
The grasp policy keeps the same 125-d observation / 20-d action layout as every other stage
(the shoulder action is simply ignored), so the master can feed all stages the same way.
"""
import os
from dataclasses import dataclass, field
from typing import List

import numpy as np

import paths
import robot_spec
from base_config import SACConfig

_WRIST, _ELBOW = "Fore_arm_Revolute-41", "bicep_Revolute-45"


def _grasp_limits():
    """Global joint limits for the grasp stage: wrist and elbow a bit wider than in approach."""
    lim = dict(robot_spec.JOINT_LIMITS)
    lim[_WRIST] = (-1.5, 1.5)
    lim[_ELBOW] = (-2.6, 0.3)
    lo = np.array([lim[n][0] for n in robot_spec.JOINT_NAMES], dtype=np.float64)
    hi = np.array([lim[n][1] for n in robot_spec.JOINT_NAMES], dtype=np.float64)
    return lo, hi


@dataclass
class GraspConfig(SACConfig):
    # Everything except the shoulder (base_link_Revolute-44), which stays at the approach pose.
    active_joints: List[str] = field(
        default_factory=lambda: [n for n in robot_spec.JOINT_NAMES if n != "base_link_Revolute-44"])
    arm_lock: bool = False          # the arm must stay free to move / lift
    hover_damping: bool = False     # no hover brake; the grasp reward drives the motion

    joint_limits_lower: np.ndarray = field(default_factory=lambda: _grasp_limits()[0])
    joint_limits_upper: np.ndarray = field(default_factory=lambda: _grasp_limits()[1])

    # Per-episode motion band: elbow / wrist may only move this far (rad) from the start pose.
    elbow_band: float = 0.35
    wrist_band: float = 0.60

    checkpoint_dir: str = os.path.join(paths.CHECKPOINTS, "grasp")
    max_episode_steps: int = 200

    # ── Joint speed ──
    # The actor outputs [-1, 1] (action_scale = 1); the env converts that to radians per step.
    # (With the base 0.15 the value was applied twice -> max 0.0225 rad/step, and SAC's
    # entropy target was unreachable.)
    action_scale: float = 1.0
    arm_step:     float = 0.0225    # rad per step at full action: elbow / wrist (unchanged speed)
    finger_step:  float = 0.20      # rad per step at full action: fingers + thumb (closes in ~7 steps)
    finger_kp:    float = 0.5       # finger motor position gain: tracks the faster target

    # ── Training speed ──
    # 1/240 s substeps: at 1/120 the 0.05 kg sponge blew up in 6 of 36 random episodes (0 at 1/240).
    sim_timestep:         float = 1.0 / 240.0
    sim_steps_per_action: int   = 10
    num_envs:       int   = 6       # parallel simulator processes
    utd_ratio:      float = 0.5     # gradient steps per collected env step (CPU learner is ~50 ms each)
    hidden_dims: List[int] = field(default_factory=lambda: [256, 256])   # smaller = faster updates
    # ── Demonstrations (grasp/make_demos.py): imitate first, then improve with SAC ──
    demo_file:        str   = os.path.join(paths.MODELS, "grasp_demos.npz")
    use_demos:        bool  = True    # used automatically when the file exists
    demo_fraction:    float = 0.25    # share of every training batch taken from them
    bc_pretrain_steps:     int = 6000
    critic_pretrain_steps: int = 2000
    bc_weight:        float = 4.0     # imitation pull on the actor at the start ...
    bc_weight_end:    float = 0.5     # ... and after bc_fade_steps env steps
    bc_fade_steps:    int   = 100_000
    demo_action_std:  float = 0.15    # exploration noise of the policy after imitation
    demo_alpha_init:  float = 0.02    # less entropy pressure, so the noise does not drown the skill
    demo_target_entropy: float = -35.0

    # ── Share the best: when one simulator beats the best episode, the others drop what they are
    #    doing and restart from that episode's hand position; the learner replays it more often.
    share_best:        bool  = True
    best_margin:       float = 25.0   # a new best must beat the old return by this (or 5%, if larger)
    best_setup_prob:   float = 0.8    # chance an episode starts from the best position (rest: approach pose)
    best_backoff_steps: int  = 10     # take the position this many steps before the best moment
    setup_jitter:      float = 0.03   # rad of exploration noise on that position
    setup_clearance:   float = 0.006  # m, the restart pose must be at least this far from the sponge
    best_patience:     int   = 60     # episodes without a new best before the bar is lowered a notch
    elite_fraction:    float = 0.25   # share of every training batch drawn from best episodes
    elite_capacity:    int   = 20_000
    best_window:       int   = 10     # 'best' checkpoint = best average of this many approach-start episodes
    reward_scale:   float = 0.1     # rewards are multiplied by this for the learner only
    buffer_size:    int   = 200_000
    norm_eps:       float = 1e-2    # floor so near-constant observations do not explode
    target_entropy: float = -19.0   # one per driven joint
    save_freq_episodes: int = 25

    # Start state = where the approach policy ended (record_end_poses.py).
    approach_model_path: str = paths.APPROACH_MODEL
    approach_poses_file: str = paths.APPROACH_POSES
    start_jitter: float = 0.004      # rad of noise on the arm joints at reset (variety)

    learning_starts: int = 1000     # random-ish exploration before the first update
    critic_warmup_steps: int = 0    # fresh actor: no warm-up needed

    sponge_model: str = "soft"      # "segmented" in segmented_config.py

    # Soft sponge (PyBullet deformable / Neo-Hookean).  Mesh: assets/sponge_soft (make_soft_sponge.py)
    soft_sponge_dir: str = os.path.join(paths.ASSETS, "sponge_soft")
    soft_mass:     float = 0.1      # kg
    soft_mu:       float = 400.0    # 800 blew up often once the fingers reached the sponge; 100 hung like cloth
    soft_lambda:   float = 1200.0
    soft_damping:  float = 0.01
    soft_margin:   float = 0.003    # 0.006 made the solver explode in tests
    soft_friction: float = 0.8

    # ── Grip assist: pin the sponge's end nodes to fingertips that hold opposite ends ──
    # (a simulation shortcut, see grasp_env._update_assist; set False for pure friction)
    grip_assist:          bool  = True
    assist_min_tips:      int   = 2      # fingertips on their faces needed (any; thumb not required)
    assist_hold_steps:    int   = 3      # consecutive opposed-contact steps before attaching
    assist_nodes_per_tip: int   = 4
    assist_end_depth:     float = 0.005  # m, nodes this close to an end face may be pinned
    assist_radius:        float = 0.05   # m, max node distance from the fingertip link centre
    assist_release_open:  float = 0.015  # m, a finger moving this much further from the thumb lets go

    # ── Grasp reward (per-step scale: a few points; the terminal bonus dominates) ──
    # 1. close in: potential-style progress of the fingertips toward the sponge surface
    w_reach:        float = 100.0   # per metre of mean fingertip-to-END-FACE distance closed
    # stalling: at the sponge but not lifting it higher
    stall_grace:      int   = 50     # steps allowed before the penalty starts (an episode is 200)
    stall_ramp:       int   = 40     # further steps until it reaches full strength
    stall_share:      float = 0.8    # at full strength, take back this share of the lingering rewards
    stall_flat:       float = 0.5    # ... plus this much per step
    stall_near:       float = 0.03   # m, a fingertip this close to its place counts as hovering
    stall_lift_step:  float = 0.002  # m, a new highest lift by this much restarts the clock
    # fingertips (end segments only) may sink this far into the table, to get below the sponge's edge
    tip_table_depth: float = 0.01       # m; 0 = the table is solid for them too
    # guide: the route that takes each finger over the sponge to its back face
    w_guide:           float = 300.0   # per metre of route covered, per finger
    r_over_edge:       float = 5.0     # once per finger: first time beyond the back face
    r_reach_back:      float = 20.0    # once per finger: first time its tip arrives at its place
    guide_over_height: float = 0.020   # m, waypoint height above the sponge top ...
    guide_over_beyond: float = 0.015   # m, ... and distance beyond the back face
    # wrap: fingers curled around the sponge with their tips on its back face
    w_wrap:       float = 1.5     # per finger per step: fully curled and tip at its place
    w_wrap_touch: float = 1.0     # per finger per step: curled and the tip touching the back face
    wrap_curl:    float = 1.8     # rad, the two outer joints together counting as fully curled
    wrap_range:   float = 0.03    # m, how quickly the curl reward fades away from the place
    # lifting: success = off the table for success_lift_steps in a row; lifting and then letting it
    # back down ends the episode with a penalty
    success_lift_steps: int   = 10
    drop_clearance:     float = 0.001   # m, lowest point this close to the table again = dropped
    r_drop:             float = -250.0
    # magnet: per-step attraction of each fingertip to its place, rising as it gets closer.
    # per tip = w_magnet * (far_share*exp(-d/far_range) + (1-far_share)*exp(-d/near_range))
    w_magnet:            float = 2.0     # per tip when exactly in place
    magnet_far_range:    float = 0.08    # m, reach of the weak long-range field
    magnet_near_range:   float = 0.015   # m, reach of the strong close-in field
    magnet_far_share:    float = 0.4
    magnet_thumb_factor: float = 1.0     # the thumb is wanted but not required
    # grasp layout: four fingers on the BACK of the sponge (+z face), thumb steadying the -x end
    finger_points_x: tuple = (-0.25, 0.10, 0.45, 0.75)   # index..little: place along the back face (x half-widths)
    thumb_point_z:   float = 0.0     # thumb's place on the -x end (z half-widths from its middle)
    side_edge_tol:   float = 0.006  # m, a contact this close to the end counts as on the end ...
    side_normal_min: float = 0.5    # ... if it also pushes along the sponge's length (not down on top)
    w_wrong_touch:   float = 0.5    # penalty per fingertip touching only somewhere else (top etc.)
    # 2. touch
    w_tip_contact:  float = 1.0     # per fingertip touching the sponge
    w_force:        float = 0.5     # per fingertip, scaled by min(force / force_ref, 1)
    force_ref:      float = 0.3     # N (contact normal force that counts as a full-strength touch)
    # 3. grip: thumb + >= 1 other fingertip touching, held
    w_oppose:       float = 4.0     # per step with thumb and another fingertip on the sponge
    w_grip_hold:    float = 0.1     # extra per consecutive gripping step (capped at 50)
    # 3b. coverage: more fingers touching is worth disproportionately more
    w_cover:        float = 10.0    # x (tips touching / 5)^2 per step
    w_lag:          float = 10.0    # per metre: mean distance of the tips not yet on their end face
    grip_min_tips:  int   = 2       # tips (incl. thumb) for the hold counter / success; more still pays more (w_cover)
    # 4. firm grip: thumb force against finger force (the weaker side counts)
    w_pinch:        float = 6.0     # per step at force_ref on both sides
    # 5. squeeze: shorten the sponge along the pinch axis while gripping
    w_squeeze:      float = 0.0     # per step at squeeze_target
    squeeze_target: float = 0.08    # fraction shorter; reward saturates here
    squeeze_min:    float = 0.0    # needed (with a held grip) for the grip milestone
    squeeze_max:    float = 0.30    # beyond this the sponge is being crushed
    w_crush:        float = 50.0    # penalty per unit squeeze beyond squeeze_max
    r_grip_milestone: float = 100.0 # one-off per episode: held grip with some squeeze
    # 6. lift (only while gripping)
    w_lift:         float = 1500.0  # per metre of mean rise, every step (+1 cm = +15 per step)
    w_lift_progress: float = 4000.0 # per metre of NEW highest rise, once (+1 cm = +40)
    w_clearance:    float = 2000.0  # per metre the lowest point is off the table, every step ...
    clearance_target: float = 0.01  # m, ... saturating here
    r_airborne:     float = 25.0    # per step while the whole sponge is off the table
    r_first_lift:   float = 100.0   # once per episode: the first time it leaves the table
    lift_target:    float = 0.03    # m, reward saturates here
    lift_deadband:  float = 0.002   # m, ignore the bulge a squeeze alone produces
    # 7. palm resting on top of the sponge is allowed and mildly rewarded
    w_palm_rest:    float = 1.0
    # 7. success
    grip_hold_steps:     int   = 15     # consecutive gripping steps
    grasp_lift_required: float = 0.003  # m the sponge's lowest point must be off the table (0 = no lift)
    r_grasp_success:     float = 300.0
    # 8. arm / table
    w_table_touch:  float = 0.5     # per step the arm/hand touches the table
