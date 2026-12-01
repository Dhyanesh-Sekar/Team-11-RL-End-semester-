"""
robot_spec.py — Single source of truth for the CV_Arm joint ordering.

Everything (obs/action dims, limits, env joint lookup) is derived from
JOINT_NAMES.  PyBullet joint indices are resolved BY NAME at load time
via p.getJointInfo, never hard-coded.

Per-joint ordering used in obs, action, limits and reward code:
    arm(3) | index(3) | middle(3) | ring(3) | little(3) | thumb(5)
    thumb = ball X, ball Y, ball Z (Revolute-38), thumb2, thumb3
"""

# Palm centre as given from the Fusion 360 model: (44.375, 1367.319, -904.866) mm with the arm
# upright (all joints 0).  Fusion X/Y/Z map 1:1 to the simulation world.  Expressed here in the
# Wrist_and_palm link frame so it follows the hand.  Used to place the sponge.
PALM_POINT_LOCAL = (-0.00563, -0.00487, -0.14232)

URDF_REL_PATH = ("assets", "robot_arm", "robot_arm.urdf")      # relative to the project root

# name -> (lower, upper) in rad.  Order of this dict IS the joint order.
# Thumb-ball limits are PROPOSED values: edit freely (keep Y well inside +/-pi/2
# because the X->Y->Z chain gimbal-locks at Y = +/-90 deg).
JOINT_LIMITS = {
    # arm (shoulder, elbow, wrist) — unchanged from previous config
    "base_link_Revolute-44":         (0.0,    2.8),
    "bicep_Revolute-45":             (-2.2,   0.0),
    "Fore_arm_Revolute-41":          (-0.785, 0.785),   # wrist: approach-stage range (the grasp stage widens it in GraspConfig)
    # index
    "Wrist_and_palm_Revolute-35":    (-0.1, 1.57),
    "index1-1_Revolute-36":          (-0.1, 1.57),
    "index2-1_Revolute-37":          (-0.1, 1.57),
    # middle
    "Wrist_and_palm_Revolute-32":    (-0.1, 1.57),
    "middle1-1_Revolute-33":         (-0.1, 1.57),
    "middle2-1_Revolute-34":         (-0.1, 1.57),
    # ring
    "Wrist_and_palm_Revolute-29":    (-0.1, 1.57),
    "ring1_Revolute-30":             (-0.1, 1.57),
    "ring2_Revolute-31":             (-0.1, 1.57),
    # little
    "Wrist_and_palm_Revolute-26":    (-0.1, 1.57),
    "little1-1_Revolute-27":         (-0.1, 1.57),
    "little2-1_Revolute-28":         (-0.1, 1.57),
    # thumb  -- limited so it cannot reach BEHIND the palm (back of the hand): each joint keeps
    # only 0.1 rad of travel in the backward direction (same allowance as the fingers).
    "Wrist_and_palm_Revolute-38_x":  (-0.8, 0.1),    # + tilts toward the back; was (-0.8, 0.8)
    "Wrist_and_palm_Revolute-38_y":  (-0.1, 0.7),    # - tilts toward the back; was (-0.7, 0.7)
    "Wrist_and_palm_Revolute-38":    (-0.5, 1.0),    # base swing (stays in the palm plane)
    "thumb1-1_Revolute-39":          (-0.1, 1.0),    # - bends backwards; was (-0.5, 1.0)
    "thumb2_Revolute-40":            (-0.1, 1.0),    # - bends backwards; was (-0.5, 1.0)
}

JOINT_NAMES = list(JOINT_LIMITS.keys())
N_JOINTS    = len(JOINT_NAMES)
N_ARM       = 3                       # first N_ARM joints are the RL-controlled arm
N_THUMB     = 5
# Joints the policy drives (others hold their reset target).
# Hover-only stage: arm only. For the pinch/lift stage use JOINT_NAMES[:N_ARM] + JOINT_NAMES[-N_THUMB:] (+ fingers).
ACTIVE_JOINTS = JOINT_NAMES[:N_ARM]
INIT_Q      ={n: 0.0 for n in JOINT_NAMES}   # reset pose (all inside limits)

# Links, by name. Order: thumb, index, middle, ring, little
TIP_LINKS = ["thumb3-1", "index3", "middle3", "ring3", "little3"]
PALM_LINK = "Wrist_and_palm"
# "Palm centre" for hover logic = midpoint between the wrist (PALM_LINK frame) and the
# mean of the four finger-base link frames. The PALM_LINK COM sits at the wrist end (~9 cm short).
PALM_CENTER_LINKS = ["index1-1", "middle1-1", "ring1", "little1-1"]

# obs = 3 per-joint blocks (q, dq, tau) + fixed-size remainder (see base_env.py)
OBS_EXTRA = 65
OBS_DIM   = 3 * N_JOINTS + OBS_EXTRA


def limit_arrays():
    import numpy as np
    lo = np.array([JOINT_LIMITS[n][0] for n in JOINT_NAMES], dtype=np.float64)
    hi = np.array([JOINT_LIMITS[n][1] for n in JOINT_NAMES], dtype=np.float64)
    return lo, hi


def resolve_palm_center(p, robot):
    """Link indices (by name) whose frames define the palm centre."""
    link_idx = {p.getJointInfo(robot, i)[12].decode(): i for i in range(p.getNumJoints(robot))}
    missing = [n for n in PALM_CENTER_LINKS if n not in link_idx]
    if missing:
        raise RuntimeError(f"URDF is missing palm-centre links: {missing}")
    return [link_idx[n] for n in PALM_CENTER_LINKS]


def resolve(p, robot):
    """Look up joint / link indices by name. Raises with a clear message on mismatch."""
    joint_idx, link_idx, movable = {}, {}, 0
    for i in range(p.getNumJoints(robot)):
        info = p.getJointInfo(robot, i)
        joint_idx[info[1].decode()] = i
        link_idx[info[12].decode()] = i
        movable += info[2] != p.JOINT_FIXED
    missing = [n for n in JOINT_NAMES if n not in joint_idx]
    if missing:
        raise RuntimeError(f"URDF is missing expected joints: {missing}")
    if movable != N_JOINTS:
        raise RuntimeError(
            f"URDF has {movable} movable joints but robot_spec.JOINT_NAMES lists "
            f"{N_JOINTS}. Update robot_spec.py (and retrain: dims change).")
    for n in TIP_LINKS + [PALM_LINK]:
        if n not in link_idx:
            raise RuntimeError(f"URDF is missing expected link '{n}'")
    return ([joint_idx[n] for n in JOINT_NAMES],
            [link_idx[n] for n in TIP_LINKS],
            link_idx[PALM_LINK])
