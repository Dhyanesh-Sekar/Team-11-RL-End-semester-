"""
base_env.py — Gymnasium environment for soft sponge manipulation.

Structure
---------
SpongeManipulationEnv   — Abstract base class.
    Fill in the 9 simulation-interface methods (marked with TODO) with
    calls to your physics backend (PyBullet, MuJoCo, Isaac Gym, …).
    Everything else — observation assembly, reward computation,
    curriculum weighting, termination — is already implemented.

DummySpongeEnv          — Concrete subclass with randomised dummy dynamics.
    Use this to verify the SAC training loop runs correctly BEFORE
    hooking up a real simulator.

Observation vector (3*N + 65 dimensions; N = robot_spec.N_JOINTS = 20 → 125)
-----------------------------------------------------------------------------
 [0   :N  ]  joint angles           (rad)
 [N   :2N ]  joint velocities       (rad/s)
 [2N  :3N ]  joint torques          (N·m)
 then, with o = 3N:
 [o   :o+7 ] palm pose              (xyz + quaternion xyzw)
 [o+7 :o+22] fingertip positions    (5 × xyz)
 [o+22:o+29] sponge pose            (xyz + quaternion xyzw)
 [o+29:o+35] sponge velocity        (linear xyz + angular xyz)
 [o+35]      deformation ratio ε    (dimensionless, 0 = rest)
 [o+36:o+51] fingertip→sponge vecs  (5 × xyz)
 [o+51:o+56] contact flags          (5 binary floats)
 [o+56:o+61] contact force magnitudes (5 floats, N)
 [o+61]      collision flag         (binary float)
 [o+62:o+65] sponge initial pos     (xyz)

Action vector (N dimensions)
-------------------------------
 Normalised joint-position deltas in [−1, +1].
 Multiplied by config.action_scale (rad) before being applied via PD.

 Joint order = robot_spec.JOINT_NAMES (joints are looked up BY NAME):
   arm(3) | index(3) | middle(3) | ring(3) | little(3) |
   thumb(5): ball X, ball Y, ball Z (Revolute-38), thumb2, thumb3
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from base_config import SACConfig
import paths
import robot_spec
from robot_spec import OBS_DIM, N_JOINTS


# ──────────────────────────────────────────────────────────────────────────────
# Abstract base
# ──────────────────────────────────────────────────────────────────────────────

class SpongeManipulationEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array']}

    OBS_DIM    = OBS_DIM        # from robot_spec (derived from joint list)
    ACTION_DIM = N_JOINTS
    N_FINGERS  = 5

    def __init__(self, config: SACConfig,
                 render_mode=None,
                 curriculum_phase: int = 1):
        super().__init__()
        self.cfg              = config
        self.render_mode      = render_mode
        self.curriculum_phase = curriculum_phase

        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.ACTION_DIM,), dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.OBS_DIM,), dtype=np.float32,
        )

        self._sim_ready           = False
        self._step_count          = 0
        self._prev_action         = np.zeros(self.ACTION_DIM, np.float32)
        self._sponge_initial_y    = None   # resting height (Y-up)
        self._sponge_initial_vol  = None   # rest volume proxy
        self._sponge_initial_pos  = np.zeros(3, dtype=np.float32)

    # ═══════════════════════════════════════════════════════════════════════
    # TODO: implement these 9 methods for your simulator
    # ═══════════════════════════════════════════════════════════════════════

    def _init_simulation(self) -> None:
        """
        Connect to the physics backend and load robot + sponge.

        PyBullet example:
            import pybullet as p, pybullet_data
            self._client = p.connect(p.GUI if self.render_mode=='human'
                                     else p.DIRECT)
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
            p.loadURDF('plane.urdf')
            self._robot = p.loadURDF('robot.urdf', basePosition=[0,0,0])
            self._sponge = p.loadURDF('sponge.urdf',
                                       basePosition=[0.5, 0.05, 0.0])

        MuJoCo example:
            import mujoco
            self._model = mujoco.MjModel.from_xml_path('scene.xml')
            self._data  = mujoco.MjData(self._model)
        """
        raise NotImplementedError("Implement _init_simulation()")

    def _reset_simulation(self) -> None:
        """
        Reset robot to home pose, re-place sponge at a (optionally
        randomised) start position, step the simulator a few times to
        let things settle.
        """
        raise NotImplementedError("Implement _reset_simulation()")

    def _apply_action(self, joint_deltas: np.ndarray) -> None:
        """
        Send joint_deltas (18,) in radians to the PD controllers and
        advance the simulation by one time-step.

        PyBullet example:
            target_q = self._current_q + joint_deltas
            for i, jnt in enumerate(self._joint_indices):
                p.setJointMotorControl2(
                    self._robot, jnt,
                    p.POSITION_CONTROL,
                    targetPosition=target_q[i],
                    force=self._max_torque[i] * 0.5, # Reduced torque
                )
            p.stepSimulation()
        """
        raise NotImplementedError("Implement _apply_action()")

    def _get_joint_states(self):
        """
        Returns
        -------
        angles     : np.ndarray (18,)   joint angles      [rad]
        velocities : np.ndarray (18,)   joint velocities  [rad/s]
        torques    : np.ndarray (18,)   applied torques   [N·m]
        """
        raise NotImplementedError("Implement _get_joint_states()")

    def _get_palm_pose(self) -> np.ndarray:
        """
        Returns palm pose in world frame.
        Shape: (7,) = [x, y, z, qx, qy, qz, qw]
        Note: Y axis is 'up' (Fusion 360 convention).
        """
        raise NotImplementedError("Implement _get_palm_pose()")

    def _get_fingertip_positions(self) -> np.ndarray:
        """
        Returns world-frame XYZ for each fingertip.
        Shape: (5, 3)  — order: [thumb, index, middle, ring, little]
        """
        raise NotImplementedError("Implement _get_fingertip_positions()")

    def _get_sponge_state(self):
        """
        Returns
        -------
        pose   : np.ndarray (7,)   [x, y, z, qx, qy, qz, qw]
        vel    : np.ndarray (6,)   [vx, vy, vz, wx, wy, wz]
        volume : float             current volume (or bounding-box proxy)
        """
        raise NotImplementedError("Implement _get_sponge_state()")

    def _get_contact_info(self):
        """
        Returns
        -------
        flags  : np.ndarray (5,)   1.0 if fingertip i is in contact
        forces : np.ndarray (5,)   contact force magnitude at fingertip i [N]
        """
        raise NotImplementedError("Implement _get_contact_info()")

    def _check_collision(self) -> bool:
        """True if the arm or hand is in an illegal collision."""
        raise NotImplementedError("Implement _check_collision()")

    # ═══════════════════════════════════════════════════════════════════════
    # Gymnasium interface  (no changes needed below)
    # ═══════════════════════════════════════════════════════════════════════

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if not self._sim_ready:
            self._init_simulation()
            self._sim_ready = True

        self._reset_simulation()
        self._step_count  = 0
        self._prev_action = np.zeros(self.ACTION_DIM, np.float32)

        _, _, vol = self._get_sponge_state()
        pose, *_  = self._get_sponge_state()   # re-call to get consistent state
        sponge_pose, _, vol = self._get_sponge_state()
        self._sponge_initial_y   = sponge_pose[1]   # Y is up
        self._sponge_initial_vol = max(vol, 1e-6)
        self._sponge_initial_pos = sponge_pose[:3].copy()
        
        # Track distances for potential-based rewards
        palm_pos = self._get_palm_pose()[:3]
        tips_pos = self._get_fingertip_positions()
        self._prev_dist_palm = np.linalg.norm(palm_pos - self._sponge_initial_pos)
        self._prev_dist_tips = np.linalg.norm(tips_pos - self._sponge_initial_pos, axis=1).mean()
        
        # Dwell counter: tracks consecutive steps spent inside the success zone
        self._dwell_count = 0
        
        obs = self._build_obs()
        return obs.astype(np.float32), {}

    def step(self, action: np.ndarray):
        # Scale normalised action to physical radians
        self._apply_action(action * self.cfg.action_scale)
        self._step_count += 1

        obs                  = self._build_obs()
        reward, info         = self._compute_reward(action)
        terminated           = self._is_terminated(info)
        truncated            = self._step_count >= self.cfg.max_episode_steps
        self._prev_action[:] = action
        return obs.astype(np.float32), reward, terminated, truncated, info

    # ─────────────────────────────────────────────────────────────────
    # Observation assembly
    # ─────────────────────────────────────────────────────────────────

    def _build_obs(self) -> np.ndarray:
        angles, vels, torques           = self._get_joint_states()
        palm                            = self._get_palm_pose()
        tips                            = self._get_fingertip_positions()   # (5,3)
        sponge_pose, sponge_vel, vol    = self._get_sponge_state()
        c_flags, c_forces               = self._get_contact_info()

        eps = max(0.0, (self._sponge_initial_vol - vol) /
                  self._sponge_initial_vol)
        tip_to_sponge = (tips - sponge_pose[:3]).flatten()   # (15,)
        collision     = float(self._check_collision())

        return np.concatenate([
            angles,              # 18
            vels,                # 18
            torques,             # 18
            palm,                # 7
            tips.flatten(),      # 15
            sponge_pose,         # 7
            sponge_vel,          # 6
            [eps],               # 1
            tip_to_sponge,       # 15
            c_flags,             # 5
            c_forces,            # 5
            [collision],         # 1
            self._sponge_initial_pos, # 3  → total 119
        ])

    # ─────────────────────────────────────────────────────────────────
    # Reward computation (curriculum-aware)
    # ─────────────────────────────────────────────────────────────────

    def _compute_reward(self, action: np.ndarray):
        cfg   = self.cfg
        phase = self.curriculum_phase

        angles, vels, torques           = self._get_joint_states()
        palm                            = self._get_palm_pose()
        tips                            = self._get_fingertip_positions()
        sponge_pose, sponge_vel, vol    = self._get_sponge_state()
        c_flags, c_forces               = self._get_contact_info()
        # ── Get Accurate Sponge TOP State using AABB ────────────────
        aabb_min, aabb_max = self._sponge_aabb()
        # Target point is the CENTER of the TOP surface
        sponge_pos = np.array([(aabb_min[0] + aabb_max[0]) / 2,
                               aabb_max[1],
                               (aabb_min[2] + aabb_max[2]) / 2], dtype=np.float32)
        n_contact   = c_flags.sum()

        # --- CLEAN REWARD SYSTEM (Minimalist for Clear Gradients) ---
        
        # 1. Distance Shaping (The main driver)
        dist_palm = np.linalg.norm(palm[:3] - sponge_pos)
        # Prevent massive blowout if sponge falls off table by clipping delta
        dist_delta = np.clip(self._prev_dist_palm - dist_palm, -0.05, 0.05)
        r_approach = 300.0 * dist_delta
        
        # Continuous penalty for being far away (Destroys the "stand still" local minimum)
        r_dist_penalty = -2.0 * dist_palm
        
        # 2. The High-Gravity Magnet (The Goal)
        # Wider funnel to encourage getting closer from far away
        r_magnet = 200.0 * np.exp(-10.0 * dist_palm) + 200.0 * np.exp(-40.0 * dist_palm)
        
        # 3. Precision Dwell (The Stability Goldmine)
        # MUST be within 10cm AND stable. Ramp-up shortened to 30 steps for faster learning.
        arm_vel_norm = np.linalg.norm(vels[:3])
        is_stable_hover = (dist_palm < 0.10 and arm_vel_norm < 0.10)
        if is_stable_hover:
            self._dwell_count += 1
            # Reaches max (+450) in only 30 steps
            r_dwell = min(self._dwell_count, 30) * 15.0 
        else:
            self._dwell_count = 0
            r_dwell = 0.0
            
        # 4. Height Constraint (Keep above sponge surface)
        required_height = sponge_pos[1]
        height_deficit = required_height - palm[1]
        # Softer height penalty so it isn't terrified of dipping slightly
        r_height = -5.0 * (height_deficit / 0.10) if height_deficit > 0 else 0.0
        
        # 5. Penalties (Light touch to allow exploration)
        r_time = -0.1
        arm_dist_to_init = np.linalg.norm(angles[:3])
        r_home_penalty = -5.0 if arm_dist_to_init < 0.10 else 0.0
        
        # Smoothness dampening (With Jitter Amnesty near target)
        is_near_target = (dist_palm < 0.12)
        jitter_multiplier = 0.1 if is_near_target else 1.0
        r_smooth = -0.05 * np.linalg.norm(self._prev_action - action) * jitter_multiplier
        
        # Sticky Gate Penalty removed so agent isn't terrified of exploring the zone
        if not hasattr(self, '_has_entered_zone'): self._has_entered_zone = False
        if dist_palm < 0.10: self._has_entered_zone = True
        r_exit = 0.0
        
        self_collision = len(self.p.getContactPoints(self._robot, self._robot)) > 0
        r_self = -5.0 if self_collision else 0.0
        
        # 5b. Sponge disturbance: small per-step cost for touching it, a graded cost for
        # pushing it sideways, and (below) a large terminal cost for knocking it off the table.
        touching = len(self.p.getContactPoints(self._robot, self._sponge)) > 0
        r_contact = -cfg.w_sponge_contact if touching else 0.0
        slide = float(np.hypot(sponge_pose[0] - self._sponge_initial_pos[0],
                               sponge_pose[2] - self._sponge_initial_pos[2]))
        r_push = -min(cfg.sponge_push_cap,
                      cfg.w_sponge_push * max(0.0, slide - cfg.sponge_push_tol))

        # Final Sum
        r = r_contact + r_push + r_approach + r_magnet + r_dist_penalty + r_dwell + r_height + r_time + r_home_penalty + r_smooth + r_self + r_exit
        
        # Periodic Diagnostics removed.
        pass
        
        # 9. Terminal Success Bonus
        steps_remaining = self.cfg.max_episode_steps - self._step_count
        if steps_remaining <= 1 and dist_palm < 0.10:
            r += 500.0  
        elif steps_remaining <= 1 and dist_palm < 0.30:
            r += 100.0
        
        # 6. External Collision & Falling Off (Terminal Failures)
        external_collision = self._check_collision()
        # Relative check: If it drops more than 20cm below the table surface, it's on the ground.
        sponge_fell = sponge_pos[1] < (self._sponge_initial_y - 0.20)
        
        fail = False
        fail_reason = ""
        if external_collision:
            # The robot is allowed to touch the table now.
            # We add a tiny penalty to prevent it from intentionally resting its full weight on it all the time, but NO reset.
            fail = False
            fail_reason = "table_touch"
            r += -0.1 
        elif sponge_fell:
            # Clear, strict penalty for dropping the sponge
            fail = True
            r += cfg.r_sponge_fell
            fail_reason = "sponge_fell"
        
        # Update trackers for next step
        self._prev_dist_palm = dist_palm


        info = {
            'phase': phase,
            'dist_palm': dist_palm,
            'n_contact': n_contact,
            'is_hovering': is_stable_hover,
            'success': is_stable_hover,
            'fail': fail,
            'fail_reason': fail_reason
        }
        return float(r), info

    def _is_terminated(self, info: dict) -> bool:
        return info['success'] or info['fail']

    def render(self):
        pass   # implement GUI rendering here if needed


# ──────────────────────────────────────────────────────────────────────────────
# Dummy environment  — tests the training loop without a real simulator
# ──────────────────────────────────────────────────────────────────────────────

class DummySpongeEnv(SpongeManipulationEnv):
    """
    A fully-functional environment that uses trivial randomised dynamics.
    Plug this in to confirm the SAC loop, checkpointing, logging, and
    curriculum logic all work correctly before connecting a real sim.
    """

    def _init_simulation(self) -> None:
        n = self.ACTION_DIM
        self._q         = np.zeros(n, np.float32)
        self._dq        = np.zeros(n, np.float32)
        self._tau       = np.zeros(n, np.float32)
        self._palm      = np.array([0.3, 0.25, 0.0,  0., 0., 0., 1.], np.float32)
        self._sponge_pos  = np.array([0.50, 0.05, 0.0], np.float32)
        self._sponge_quat = np.array([0., 0., 0., 1.], np.float32)
        self._sponge_vel  = np.zeros(6, np.float32)
        self._vol         = 1.0
        self._flags       = np.zeros(5, np.float32)
        self._forces      = np.zeros(5, np.float32)

    def _reset_simulation(self) -> None:
        self._q           = np.random.uniform(-0.1, 0.1, self.ACTION_DIM).astype(np.float32)
        self._dq[:]       = 0.0
        self._tau[:]      = 0.0
        offset            = np.random.uniform(-0.03, 0.03, 3).astype(np.float32)
        self._sponge_pos  = np.array([0.50, 0.05, 0.0], np.float32) + offset
        self._sponge_vel  = np.zeros(6, np.float32)
        self._vol         = 1.0
        self._flags[:]    = 0.0
        self._forces[:]   = 0.0
        # Reset palm above sponge
        self._palm[:3]    = self._sponge_pos + np.array([0., 0.20, 0.])

    def _apply_action(self, deltas: np.ndarray) -> None:
        self._q   = np.clip(self._q + deltas, -np.pi, np.pi).astype(np.float32)
        self._dq  = (deltas / max(self.cfg.action_scale, 1e-6)).astype(np.float32)
        self._tau = (deltas * 8.0).astype(np.float32)

        # Move palm slightly toward sponge (simulates arm motion)
        direction = self._sponge_pos - self._palm[:3]
        dist      = np.linalg.norm(direction)
        if dist > 0.01:
            self._palm[:3] += 0.01 * direction / dist

        # Proximity → contact → slight volume loss + sponge lift
        tips = self._get_fingertip_positions()
        d    = np.linalg.norm(tips - self._sponge_pos, axis=1)
        self._flags  = (d < 0.08).astype(np.float32)
        self._forces = self._flags * np.maximum(0.0, 0.1 - d) * 50.0

        n = self._flags.sum()
        if n > 0:
            self._vol       = max(0.70, self._vol - 0.002 * n)
            self._sponge_pos[1] += 0.002 * n   # slight lift
            self._sponge_vel[1]  = 0.002 * n / self.cfg.action_scale

    def _get_joint_states(self):
        return self._q.copy(), self._dq.copy(), self._tau.copy()

    def _get_palm_pose(self) -> np.ndarray:
        return self._palm.copy()

    def _get_fingertip_positions(self) -> np.ndarray:
        base    = self._palm[:3]
        offsets = np.array([
            [ 0.00, -0.08,  0.06],   # thumb
            [ 0.04, -0.10,  0.03],   # index
            [ 0.01, -0.10,  0.00],   # middle
            [-0.02, -0.10, -0.03],   # ring
            [-0.05, -0.10, -0.06],   # little
        ], dtype=np.float32)
        return base + offsets

    def _get_sponge_state(self):
        pose = np.concatenate([self._sponge_pos, self._sponge_quat]).astype(np.float32)
        return pose, self._sponge_vel.copy(), float(self._vol)

    def _get_contact_info(self):
        return self._flags.copy(), self._forces.copy()

    def _check_collision(self) -> bool:
        # Collide if palm goes below table surface (y < 0)
        return bool(self._palm[1] < 0.0)


# ──────────────────────────────────────────────────────────────────────────────
# PyBullet Environment
# ──────────────────────────────────────────────────────────────────────────────

class PyBulletSpongeEnv(SpongeManipulationEnv):
    """
    Concrete environment using PyBullet for physics.
    Loads the custom robotic arm, sponge table, and sponge rigid model.
    """

    def _init_simulation(self) -> None:
        import pybullet as p
        import pybullet_data
        
        self.p = p
        if getattr(self, '_client', None) is None:      # a rebuild reuses the open connection
            self._client = p.connect(p.GUI if self.render_mode == 'human' else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self._configure_world()      # hook: subclasses may switch the world type (e.g. deformable)

        # Configure the visualizer
        if self.render_mode == 'human':
            p.configureDebugVisualizer(p.COV_ENABLE_Y_AXIS_UP, 1)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)        # Show the side bars/controls
            p.configureDebugVisualizer(p.COV_ENABLE_MOUSE_PICKING, 1) # Allow clicking objects
            
            # Set a better initial camera view (zoomed in on the sponge/table area)
            p.resetDebugVisualizerCamera(
                cameraDistance=0.8,
                cameraYaw=45,
                cameraPitch=-30,
                cameraTargetPosition=[0, 0, 0.3]
            )
        
        # Y axis is up (Fusion 360 convention)
        p.setGravity(0, -9.81, 0)
        
        # Load ground plane and rotate to make Y up
        plane_quat = p.getQuaternionFromEuler([-np.pi/2, 0, 0])
        self._plane = p.loadURDF("plane.urdf", basePosition=[0, 0, 0], baseOrientation=plane_quat)
        
        import os
        arm_path = self.cfg.arm_urdf_path or os.path.join(paths.ROOT, *robot_spec.URDF_REL_PATH)
        table_path = os.path.join(paths.ASSETS, "table", "table.urdf")
        sponge_path = os.path.join(paths.ASSETS, "sponge_rigid", "sponge_rigid.urdf")
        
        self._robot = p.loadURDF(
            arm_path, 
            basePosition=[0, 0, 0], 
            useFixedBase=True
        )
        # Spawn table so its closest edge is 150mm from the base_link's max Z extent
        # Table + sponge shifted -0.09 m in Z (was 0.356 / -0.234): puts the sponge within the
        # palm centre's reach (scan: best horizontal approach 7.2 cm before, ~0 cm after).
        z_shift = self._z_shift = -0.09
        self._table = p.loadURDF(table_path, basePosition=[self.cfg.table_x, 0, 0.356 + z_shift], useFixedBase=True)
        
        aabb_min, aabb_max = p.getAABB(self._table)
        table_top_y = aabb_max[1]

        # Spawn sponge so its edge aligns with the table's edge and it is in the elbow's arc
        self._spawn_sponge(sponge_path, table_top_y)

        # Resolve joint / link indices BY NAME (robot_spec.JOINT_NAMES order).
        # Raises if the URDF's movable-joint count differs from robot_spec.
        self._joint_indices, self._tip_indices, self._palm_index = \
            robot_spec.resolve(p, self._robot)
        self._palm_center_links = robot_spec.resolve_palm_center(p, self._robot)
        unknown = [n for n in self.cfg.active_joints if n not in robot_spec.JOINT_NAMES]
        if unknown:
            raise ValueError(f"cfg.active_joints has unknown joints: {unknown}")
        self._active_mask = np.array([n in self.cfg.active_joints for n in robot_spec.JOINT_NAMES])

        # Use manual safety limits from config
        self._lower_limits = self.cfg.joint_limits_lower
        self._upper_limits = self.cfg.joint_limits_upper
        
        # Disable default velocity motors so we can use Position Control
        p.setJointMotorControlArray(
            self._robot, 
            self._joint_indices,
            p.VELOCITY_CONTROL, 
            forces=[0] * len(self._joint_indices)
        )
        
        self._current_q = np.zeros(len(self._joint_indices))

    # ── Hooks (overridden by the soft-sponge environment) ──────────────
    def _configure_world(self) -> None:
        pass

    def _spawn_sponge(self, sponge_path: str, table_top_y: float) -> None:
        self._sponge = self.p.loadURDF(
            sponge_path, basePosition=[self.cfg.sponge_x, self.cfg.sponge_y, self.cfg.sponge_z],
            useFixedBase=False)

    def _place_sponge(self, table_top_y: float) -> None:
        self.p.resetBasePositionAndOrientation(
            self._sponge, [self.cfg.sponge_x, self.cfg.sponge_y, self.cfg.sponge_z], [0, 0, 0, 1])
        self.p.resetBaseVelocity(self._sponge, [0, 0, 0], [0, 0, 0])   # no carried-over motion

    def _substep(self) -> None:
        self.p.stepSimulation()

    def _aim_offset(self) -> np.ndarray:
        """What the approach stage senses is the sponge shifted by this (see base_config)."""
        return np.array([self.cfg.approach_aim_x, 0.0, self.cfg.approach_aim_z])

    def _sponge_aabb(self):
        lo, hi = self.p.getAABB(self._sponge)
        return tuple(np.array(lo) + self._aim_offset()), tuple(np.array(hi) + self._aim_offset())

    def _initial_q(self) -> np.ndarray:
        """Joint configuration at episode start (hook: the grasp stage starts where approach ended)."""
        return np.array([robot_spec.INIT_Q[n] for n in robot_spec.JOINT_NAMES])

    def _reset_simulation(self) -> None:
        init_q = self._initial_q()
        self._current_q = np.clip(init_q, self._lower_limits, self._upper_limits)
        self._dwell_count = 0
        self._has_entered_zone = False
        self._has_left_home = False # Tracker for the departure bonus
        self._is_pid_locked = False # Reset PID lock for the new episode
        self._hover_w = 0.0
        self._settle = 0.0
        for j_idx, q0 in zip(self._joint_indices, self._current_q):
            self.p.resetJointState(self._robot, j_idx, targetValue=float(q0))
        # The motors must also be re-targeted to the reset pose.  Otherwise they still hold the
        # previous episode's target and whip the arm back through the sponge while it settles
        # (this knocked the sponge off the table at the start of every episode after a success).
        n_j = len(self._joint_indices)
        self.p.setJointMotorControlArray(
            self._robot, self._joint_indices, self.p.POSITION_CONTROL,
            targetPositions=self._current_q, targetVelocities=[0.0] * n_j,
            forces=[5000.0, 2000.0, 1000.0] + [10.0] * (n_j - 3),
            positionGains=[1.0] * 3 + [0.1] * (n_j - 3), velocityGains=[1.0] * n_j)
            
        aabb_min, aabb_max = self.p.getAABB(self._table)
        table_top_y = aabb_max[1]
        
        # Sponge position is perfectly fixed for consistent training
        self._place_sponge(table_top_y)
        
        # Let simulation settle
        for _ in range(50):
            self._substep()

    def _apply_action(self, joint_deltas: np.ndarray) -> None:
        # ── Check for PID Mode Handoff ────────────────
        aabb_min, aabb_max = self._sponge_aabb()
        sponge_pos = np.array([(aabb_min[0] + aabb_max[0]) / 2,
                               aabb_max[1],
                               (aabb_min[2] + aabb_max[2]) / 2], dtype=np.float32)
        palm_pos = self._palm_center()
        dist_palm = np.linalg.norm(palm_pos - sponge_pos)
        
        # ── Hover damping weight w ∈ [0,1] ─────────────────────────────
        # Palm centre (link COM) vs sponge centre (AABB centre), horizontal = X/Z (Y up).
        cfg = self.cfg
        w = 0.0
        at_good_spot = False
        if cfg.hover_damping:
            sponge_c = (np.array(aabb_min) + np.array(aabb_max)) / 2.0
            d_xz  = np.hypot(palm_pos[0] - sponge_c[0], palm_pos[2] - sponge_c[2])
            above = palm_pos[1] - sponge_c[1]
            if 0.0 < above <= cfg.hover_max_height:
                t = np.clip((cfg.hover_outer_r - d_xz) /
                            (cfg.hover_outer_r - cfg.hover_inner_r), 0.0, 1.0)
                w = float(t * t * (3.0 - 2.0 * t))        # smoothstep
                at_good_spot = (d_xz < cfg.hover_settle_xz and
                                dist_palm < cfg.hover_settle_dist)
            # Settle level s ∈ [0,1]: climbs while the palm is at a good spot, decays
            # (twice as fast) when it leaves.  s=1 → policy deltas fully suppressed and
            # arm stiffness restored, so the target stops moving and the arm holds still.
            step_s = 1.0 / max(cfg.hover_settle_steps, 1)
            self._settle = float(np.clip(
                self._settle + (step_s if at_good_spot else -2.0 * step_s), 0.0, 1.0))
        s = self._settle
        self._hover_w = w
        n_arm = robot_spec.N_ARM

        # Hard lock: with damping on, only once fully settled (no abrupt mid-motion freeze).
        close = (s >= 1.0) if cfg.hover_damping else (dist_palm < 0.05)
        if cfg.arm_lock and (close or getattr(self, '_is_pid_locked', False)):
            # PID MODE: Lock the arm position!
            if not getattr(self, '_is_pid_locked', False):
                print("  [PID ACTIVATED] Target reached! Switching to PID controller to remove vibration.")
                self._is_pid_locked = True

            # We add ZERO deltas to the current position.
            # PyBullet's POSITION_CONTROL acts as the PID controller to hold it perfectly still.
            pass
        else:
            # RL MODE: Apply the noisy action deltas from the neural network
            # (only cfg.active_joints are RL-driven; the rest hold their targets).
            # Hover attenuation applies to the arm only.
            active_deltas = np.zeros_like(joint_deltas)
            active_deltas[self._active_mask] = joint_deltas[self._active_mask]
            active_deltas[:n_arm] *= (1.0 - cfg.hover_action_atten * w) * (1.0 - s)
            self._current_q += active_deltas
            self._current_q = np.clip(self._current_q, self._lower_limits, self._upper_limits)

        # Moderate torque for arm, delicate for fingers
        n = len(self._joint_indices)
        forces = [5000.0, 2000.0, 1000.0] + [getattr(cfg, 'finger_force', 10.0)] * (n - 3)
        # Near the sponge: optionally soften the arm's position gain (kp) and/or boost the
        # velocity gain (kd; PyBullet default 1.0).  See config.hover_* for measured notes.
        # Soft while approaching (w), stiff again once settling (s) so it holds its pose.
        kp_arm = max(0.05, 1.0 - cfg.hover_kp_drop * w * (1.0 - s))
        vel_gains = [1.0 + cfg.hover_vel_gain_max * w] * n_arm + [1.0] * (n - n_arm)

        self.p.setJointMotorControlArray(
            self._robot, self._joint_indices, self.p.POSITION_CONTROL,
            targetPositions=self._current_q,
            targetVelocities=[0.0] * n,
            forces=forces,
            positionGains=[kp_arm] * n_arm + [getattr(cfg, 'finger_kp', 0.1)] * (n - n_arm),
            velocityGains=vel_gains
        )
        
        for _ in range(self.cfg.sim_steps_per_action):
            self._substep()

    def _get_joint_states(self):
        states = self.p.getJointStates(self._robot, self._joint_indices)
        angles = np.array([s[0] for s in states], dtype=np.float32)
        vels = np.array([s[1] for s in states], dtype=np.float32)
        torques = np.array([s[3] for s in states], dtype=np.float32)
        return angles, vels, torques

    def _palm_center(self) -> np.ndarray:
        """World position of the palm centre: midpoint of wrist frame and the finger-base frames."""
        wrist = np.array(self.p.getLinkState(self._robot, self._palm_index)[4])
        bases = np.array([s[4] for s in self.p.getLinkStates(self._robot, self._palm_center_links)])
        return 0.5 * (wrist + bases.mean(axis=0))

    def _get_palm_pose(self) -> np.ndarray:
        state = self.p.getLinkState(self._robot, self._palm_index)
        return np.concatenate([self._palm_center(), state[1]]).astype(np.float32)

    def _get_fingertip_positions(self) -> np.ndarray:
        states = self.p.getLinkStates(self._robot, self._tip_indices)
        return np.array([s[0] for s in states], dtype=np.float32)

    def _get_sponge_state(self):
        pos, quat = self.p.getBasePositionAndOrientation(self._sponge)
        lin_vel, ang_vel = self.p.getBaseVelocity(self._sponge)
        pose = np.concatenate([np.array(pos) + self._aim_offset(), quat]).astype(np.float32)
        vel = np.concatenate([lin_vel, ang_vel]).astype(np.float32)
        return pose, vel, 1.0

    def _get_contact_info(self):
        flags = np.zeros(self.N_FINGERS, dtype=np.float32)
        forces = np.zeros(self.N_FINGERS, dtype=np.float32)
        
        for i, tip_idx in enumerate(self._tip_indices):
            pts = self.p.getContactPoints(self._robot, self._sponge, tip_idx, -1)
            if len(pts) > 0:
                flags[i] = 1.0
                forces[i] = sum(pt[9] for pt in pts)
                
        return flags, forces

    def _check_collision(self) -> bool:
        # We only care if the MAIN ARM links (0, 1, 2) hit the table or plane.
        # Finger contacts with the table are allowed for grasping.
        arm_links = [0, 1, 2]
        for link_idx in arm_links:
            pts_table = self.p.getContactPoints(self._robot, self._table, link_idx, -1)
            pts_plane = self.p.getContactPoints(self._robot, self._plane, link_idx, -1)
            if len(pts_table) > 0 or len(pts_plane) > 0:
                return True
        return False