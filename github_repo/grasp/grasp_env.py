"""
grasp_env.py — grasping environment with a SOFT (deformable) sponge.

Same robot, table, observation layout (125) and action layout (20 joint deltas) as
PyBulletSpongeEnv, so a policy trained on the hover task can be warm-started here.
What differs:
  * The world is PyBullet's deformable world (RESET_USE_DEFORMABLE_WORLD) and the sponge is a
    FEM soft body (Neo-Hookean) built from assets/sponge_soft/sponge_soft.{vtk,obj}
    (generate them with make_soft_sponge.py).
  * An invisible box sits flush with the table top.  The deformable solver does not collide
    reliably with the table's triangle mesh (the sponge sank through it); the real table is
    still loaded and is what the arm collides with.
  * The reward is a grasp reward (fingertip contact, thumb + finger grip held, optional lift).
"""
import os
import numpy as np

from base_env import PyBulletSpongeEnv
import robot_spec


def make_env(cfg, render_mode=None):
    """The grasp environment for the sponge model the config asks for."""
    if cfg.sponge_model == "segmented":
        from segmented_env import SegmentedGraspEnv
        return SegmentedGraspEnv(cfg, render_mode=render_mode)
    return PyBulletGraspEnv(cfg, render_mode=render_mode)


class PyBulletGraspEnv(PyBulletSpongeEnv):

    # ── world / sponge construction ────────────────────────────────────
    def _configure_world(self) -> None:
        p = self.p
        p.resetSimulation(p.RESET_USE_DEFORMABLE_WORLD)   # must precede loading anything
        p.setTimeStep(self.cfg.sim_timestep)
        self._sponge = None
        self._face_shape = None
        self._tip_floor = None
        self._anchors = {}                # tip slot -> list of soft-body anchor ids
        self._cache_clear()

    def _spawn_sponge(self, sponge_path: str, table_top_y: float) -> None:
        p = self.p
        a, b = p.getAABB(self._table)
        half = [(b[0] - a[0]) / 2, 0.01, (b[2] - a[2]) / 2]
        # the soft sponge rests on this box: centre = box top + collision margin + half thickness
        box_top = self.cfg.sponge_y - self.cfg.soft_margin - 0.0125
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        # fully transparent visual: without one the window draws the box (a green rim on the table)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0, 0, 0, 0])
        self._table_box = p.createMultiBody(
            0, col, vis, basePosition=[(a[0] + b[0]) / 2, box_top - 0.01, (a[2] + b[2]) / 2])
        self._place_sponge(table_top_y)

    def _place_sponge(self, table_top_y: float) -> None:
        """Soft bodies cannot be teleported cleanly: remove and re-create (~50 ms)."""
        p, cfg = self.p, self.cfg
        # In the GUI, removing + re-creating a soft body scrambles PyBullet's drawing (the sponge
        # was drawn with the palm's transform and the palm vanished).  There, reset() rebuilds the
        # whole scene instead, so an existing sponge is already fresh.
        if self.render_mode == 'human' and self._sponge is not None:
            return
        if self._sponge is not None:
            self._release_anchors()
            p.removeBody(self._sponge)
        obj = os.path.join(cfg.soft_sponge_dir, "sponge_soft.obj")
        vtk = os.path.join(cfg.soft_sponge_dir, "sponge_soft.vtk")
        for f in (obj, vtk):
            if not os.path.exists(f):
                raise FileNotFoundError(f"{f} missing - run make_soft_sponge.py first")
        self._sponge = p.loadSoftBody(
            obj, simFileName=vtk,
            basePosition=[cfg.sponge_x, cfg.sponge_y, cfg.sponge_z],
            mass=cfg.soft_mass, useNeoHookean=1,
            NeoHookeanMu=cfg.soft_mu, NeoHookeanLambda=cfg.soft_lambda,
            NeoHookeanDamping=cfg.soft_damping, collisionMargin=cfg.soft_margin,
            useSelfCollision=0, frictionCoeff=cfg.soft_friction, useFaceContact=1)
        if self.render_mode == 'human':
            p.changeVisualShape(self._sponge, -1, rgbaColor=[1.0, 0.8, 0.2, 1.0])   # easy to spot
        self._cache_clear()
        self._prev_centre = None

    # ── cached sensing (each is queried several times per step) ─────────
    def _cache_clear(self) -> None:
        self._verts = None
        self._cps = None

    def _sponge_verts(self) -> np.ndarray:
        if self._verts is None:
            self._verts = np.array(self.p.getMeshData(self._sponge, flags=self.p.MESH_DATA_SIMULATION_MESH)[1],
                                   dtype=np.float64)
        return self._verts

    def _sponge_aabb(self):
        v = self._sponge_verts()
        return v.min(axis=0), v.max(axis=0)

    def _get_sponge_state(self):
        lo, hi = self._sponge_aabb()
        c = (lo + hi) / 2.0
        dt = self.cfg.sim_steps_per_action * self.cfg.sim_timestep
        vel = np.zeros(6)
        if getattr(self, '_prev_centre', None) is not None:
            vel[:3] = (c - self._prev_centre) / dt
        self._prev_centre = c.copy()
        pose = np.concatenate([c, [0.0, 0.0, 0.0, 1.0]]).astype(np.float32)
        vol = float(np.prod(np.maximum(hi - lo, 1e-6)))   # bounding-box volume as the squash proxy
        return pose, vel.astype(np.float32), vol

    def _contact_points(self):
        if self._cps is None:
            self._cps = self.p.getContactPoints(self._robot, self._sponge)
        return self._cps

    def _get_contact_info(self):
        flags = np.zeros(self.N_FINGERS, dtype=np.float32)
        forces = np.zeros(self.N_FINGERS, dtype=np.float32)
        tip_slot = {idx: k for k, idx in enumerate(self._tip_indices)}
        for cp in self._contact_points():
            k = tip_slot.get(cp[3])
            if k is not None:
                flags[k] = 1.0
                forces[k] += cp[9]
        for k in self._anchors:           # the policy must be able to sense the assist
            flags[k] = 1.0
        return flags, forces

    def _palm_contact(self) -> bool:
        """The Wrist_and_palm link (the palm shape) is touching the sponge."""
        return any(cp[3] == self._palm_index for cp in self._contact_points())

    def reset(self, seed=None, options=None):
        if self.render_mode == 'human' and self._sim_ready:
            self._sim_ready = False       # GUI: rebuild the scene (see _place_sponge)
        out = super().reset(seed=seed, options=options)
        v = self._sponge_verts()          # rest shape, for squeeze and lift measurements
        self._w0 = float(np.ptp(v[:, 0]))             # length along the pinch axis
        self._y0 = float(v[:, 1].mean())              # mean height
        self._bottom0 = float(v[:, 1].min())          # lowest point (resting on the table)
        self._grip_rewarded = False
        self._prev_route = None           # guide-to-the-back bookkeeping
        self._passed = self._reached = None
        self._stall_steps = 0             # steps at the sponge without lifting it further
        self._best_lift = 0.0
        self._peak_lift = 0.0             # highest mean rise so far (progress is paid once)
        self._lift_milestone = False
        return out

    def _apply_action(self, joint_deltas):
        # joint_deltas is the action in [-1, 1]; convert to rad per step, fingers faster than arm.
        step = np.full(len(joint_deltas), self.cfg.finger_step)
        step[:robot_spec.N_ARM] = self.cfg.arm_step
        super()._apply_action(joint_deltas * step)
        self._cache_clear()                                # physics moved on


    # ── start state: where the approach policy ended ────────────────────
    def _load_start_poses(self) -> np.ndarray:
        path = self.cfg.approach_poses_file
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} missing - run `python record_end_poses.py` first (records the "
                f"approach policy's final poses; the grasp stage starts there).")
        return np.load(path)['q']

    # Set by the trainer to the best episode: (poses leading to its best moment, lower, upper limits)
    setup = None
    from_setup = False

    def _initial_q(self) -> np.ndarray:
        cfg = self.cfg
        if getattr(self, '_start_poses', None) is None:
            self._start_poses = self._load_start_poses()
        q = self._start_poses[self.np_random.integers(len(self._start_poses))].copy()
        q[:robot_spec.N_ARM] += cfg.start_jitter * self.np_random.standard_normal(robot_spec.N_ARM)

        # Elbow / wrist may only move a band around this start pose (shoulder is frozen by the mask).
        lo = np.array(cfg.joint_limits_lower, dtype=np.float64)
        hi = np.array(cfg.joint_limits_upper, dtype=np.float64)
        for name, band in (("bicep_Revolute-45", cfg.elbow_band), ("Fore_arm_Revolute-41", cfg.wrist_band)):
            k = robot_spec.JOINT_NAMES.index(name)
            lo[k], hi[k] = max(lo[k], q[k] - band), min(hi[k], q[k] + band)
        self.from_setup = False
        if self.setup is not None and self.np_random.random() < cfg.best_setup_prob:
            # start from where the best episode so far had got to, with a little noise to explore
            path, s_lo, s_hi = self.setup
            # latest pose first, stepping back until the hand is clear of the sponge and table
            for k in range(len(path) - 1, -1, -3):
                cand = path[k] + cfg.setup_jitter * self.np_random.standard_normal(len(path[k]))
                cand[0] = path[k][0]                          # shoulder stays frozen
                cand = np.clip(cand, s_lo, s_hi)
                if self._pose_is_clear(cand):
                    q, lo, hi = cand, s_lo, s_hi
                    self.from_setup = True
                    break
        self._lower_limits, self._upper_limits = lo, hi
        return q

    def _pose_is_clear(self, q: np.ndarray) -> bool:
        """True if the robot at pose q does not intersect the table or a freshly placed sponge.

        Starting a soft body inside a finger blows up the solver or throws the sponge off."""
        p, cfg = self.p, self.cfg
        for j, v in zip(self._joint_indices, q):
            p.resetJointState(self._robot, j, float(v))
        box = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.081, 0.0125, 0.056])     # sponge at rest
        near_sponge = p.getClosestPoints(
            bodyA=self._robot, bodyB=-1, distance=cfg.setup_clearance, collisionShapeB=box,
            collisionShapePositionB=[cfg.sponge_x, cfg.sponge_y, cfg.sponge_z])
        if near_sponge:
            return False
        tips = set(self._tip_indices)
        return not any(pt[8] < -(cfg.tip_table_depth if pt[3] in tips else 0.002)
                       for pt in p.getClosestPoints(self._robot, self._table, 0.0))

    def _let_tips_into_table(self) -> None:
        """The end segments of the fingers and thumb may sink cfg.tip_table_depth into the table.

        They stop colliding with the table (and with the box holding the sponge) and instead rest
        on a hidden floor that far below the surface, which only they can touch.  Everything else
        (palm, arm, other finger segments, sponge) is unaffected."""
        p, cfg = self.p, self.cfg
        a, b = p.getAABB(self._table)
        surface = b[1] - 0.003                                  # AABB includes the collision margin
        half = [(b[0] - a[0]) / 2, 0.01, (b[2] - a[2]) / 2]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0, 0, 0, 0])
        self._tip_floor = p.createMultiBody(
            0, col, vis, basePosition=[(a[0] + b[0]) / 2, surface - cfg.tip_table_depth - 0.01,
                                       (a[2] + b[2]) / 2])
        tips = set(self._tip_indices)
        for link in range(-1, p.getNumJoints(self._robot)):
            if link in tips:
                for solid in (self._table, self._table_box):
                    for part in range(-1, p.getNumJoints(solid)):
                        p.setCollisionFilterPair(self._robot, solid, link, part, 0)
            else:
                p.setCollisionFilterPair(self._robot, self._tip_floor, link, -1, 0)
        self._table_surface = surface

    def _reset_simulation(self) -> None:
        if self._tip_floor is None and self.cfg.tip_table_depth > 0:
            self._let_tips_into_table()            # once per world, after joint indices are known
        super()._reset_simulation()
        self._cache_clear()
        self._prev_centre = None
        self._grip_steps = 0
        self._lift_steps = 0
        self._was_lifted = False
        self._prev_surf = None
        self._assist_count = 0
        self._used_nodes = set()
        self._gap0 = {}

    # ── grasp reward ────────────────────────────────────────────────────
    # ── grip assist (soft-body anchors) ─────────────────────────────────
    # A SIMULATION SHORTCUT: PyBullet's soft-body contact only passes ~0.1 N, too little to hold
    # the sponge by friction.  Once thumb and finger(s) really are on opposite ends, the nearest
    # end-face nodes are pinned to those fingertips.  Opening the hand lets go.
    def _release_anchors(self, slots=None) -> None:
        anchors = getattr(self, '_anchors', {})
        for k in list(anchors if slots is None else slots):
            for cid in anchors.pop(k, []):
                self.p.removeConstraint(cid)

    def _gap_to_palm(self, k: int) -> float:
        p, r = self.p, self._robot
        a = np.array(p.getLinkState(r, self._tip_indices[k])[4])
        b = np.array(p.getLinkState(r, self._palm_index)[4])
        return float(np.linalg.norm(a - b))

    def _attach_tip(self, k: int, verts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> None:
        cfg = self.cfg
        tip = self._tip_indices[k]
        axis, sign = self._tip_faces()[k]
        face = hi[axis] if sign > 0 else lo[axis]
        pos = np.array(self.p.getLinkState(self._robot, tip)[0])
        used = getattr(self, '_used_nodes', set())
        on_end = [i for i in np.where(np.abs(verts[:, axis] - face) < cfg.assist_end_depth)[0] if i not in used]
        dist = np.linalg.norm(verts[on_end] - pos, axis=1) if on_end else np.array([])
        ids = []
        for j in np.argsort(dist)[:cfg.assist_nodes_per_tip]:
            if dist[j] < cfg.assist_radius:
                ids.append(self.p.createSoftBodyAnchor(self._sponge, int(on_end[j]), self._robot, tip))
                used.add(on_end[j])
        self._used_nodes = used
        if ids:
            self._anchors[k] = ids
            self._gap0[k] = self._gap_to_palm(k)

    def _update_assist(self, side: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> bool:
        """Attach / release anchors; returns True while the sponge is held by the assist."""
        cfg = self.cfg
        if not cfg.grip_assist:
            return False
        if self._anchors:
            # let go of any finger that has opened away from the palm
            opened = [k for k in self._anchors
                      if self._gap_to_palm(k) - self._gap0[k] > cfg.assist_release_open]
            self._release_anchors(opened)
            if len(self._anchors) < cfg.assist_min_tips:      # too few left: everything lets go
                self._release_anchors()
                self._used_nodes = set()
                self._assist_count = 0
        enough = int(side.sum()) >= cfg.assist_min_tips       # any fingers; thumb not required
        self._assist_count = self._assist_count + 1 if enough else 0
        if self._anchors or self._assist_count >= cfg.assist_hold_steps:
            # attach (or add) every fingertip that is on its face and not yet anchored
            verts = self._sponge_verts()
            for k in np.where(side > 0)[0]:
                if int(k) not in self._anchors:
                    self._attach_tip(int(k), verts, lo, hi)
            if len(self._anchors) < cfg.assist_min_tips:
                self._release_anchors()
                self._used_nodes = set()
        return bool(self._anchors)

    # ── fingertip places ────────────────────────────────────────────────
    # The four fingers go to the BACK of the sponge (its long face farthest from the arm, +z), each
    # to its own point along it; the thumb is the stabiliser on the -x end.  Tip slot 0 = thumb.
    def _tip_faces(self):
        """Per tip slot: (axis, sign) of the face it belongs on."""
        return [(0, -1.0)] + [(2, 1.0)] * (self.N_FINGERS - 1)

    def _tip_points(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Per tip slot: the world point on the sponge it is pulled to.

        Aimed at the lower part of the face, which draws the tips down past the top edge."""
        cfg = self.cfg
        c, half = (lo + hi) / 2.0, (hi - lo) / 2.0
        y = lo[1] + 0.25 * (hi[1] - lo[1])
        pts = np.zeros((self.N_FINGERS, 3))
        pts[0] = [lo[0] - 0.002, y, c[2] + cfg.thumb_point_z * half[2]]
        for k, frac in enumerate(cfg.finger_points_x, start=1):       # index, middle, ring, little
            pts[k] = [c[0] + frac * half[0], y, hi[2] + 0.002]
        return pts

    def _side_distances(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Distance (m) from each fingertip LINK SURFACE to a small patch at its point."""
        p = self.p
        if self._face_shape is None:                    # query-only shapes: never added to the world
            h = 0.25 * (hi[1] - lo[1])
            self._face_shape = {0: p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.002, h, 0.012]),
                                2: p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.009, h, 0.002])}
        out = np.full(self.N_FINGERS, 0.5)
        points = self._tip_points(lo, hi)
        for k, (tip, (axis, _)) in enumerate(zip(self._tip_indices, self._tip_faces())):
            pts = p.getClosestPoints(bodyA=self._robot, bodyB=-1, distance=0.5, linkIndexA=tip,
                                     collisionShapeB=self._face_shape[axis],
                                     collisionShapePositionB=points[k].tolist())
            if pts:
                out[k] = max(0.0, min(pt[8] for pt in pts))
        return out

    def _side_and_top_contacts(self, lo: np.ndarray, hi: np.ndarray):
        """Per fingertip: is it touching its own face / is it only touching somewhere else."""
        cfg = self.cfg
        centre, half = (lo + hi) / 2.0, (hi - lo) / 2.0
        faces = self._tip_faces()
        slot = {idx: k for k, idx in enumerate(self._tip_indices)}
        side = np.zeros(self.N_FINGERS, dtype=np.float32)
        other = np.zeros(self.N_FINGERS, dtype=np.float32)
        for cp in self._contact_points():
            k = slot.get(cp[3])
            if k is None:
                continue
            axis, sign = faces[k]
            # cp[5] = contact point on the robot, cp[7] = normal pointing from sponge to robot
            on_face = sign * (cp[5][axis] - centre[axis]) >= half[axis] - cfg.side_edge_tol
            facing = sign * cp[7][axis] >= cfg.side_normal_min
            if on_face and facing:
                side[k] = 1.0
            else:
                other[k] = 1.0
        other[side > 0] = 0.0
        return side, other

    def _compute_reward(self, action: np.ndarray):
        cfg = self.cfg
        sponge_pose, _, vol = self._get_sponge_state()
        centre = sponge_pose[:3].astype(np.float64)
        lo, hi = self._sponge_aabb()
        _, forces = self._get_contact_info()
        flags, wrong = self._side_and_top_contacts(lo, hi)
        assisted = self._update_assist(flags, lo, hi)
        for k in self._anchors:                  # an anchored fingertip is holding its end
            flags[k], wrong[k] = 1.0, 0.0
        palm = self._palm_center()

        # 1. GO TO THE SIDES: potential-based progress of every fingertip toward its end face
        #    (only a net decrease in distance pays), plus a "near" bonus.
        surf = self._side_distances(lo, hi)
        d_surf = float(surf.mean())
        if self._prev_surf is None:
            self._prev_surf = d_surf
        r_reach = cfg.w_reach * float(np.clip(self._prev_surf - d_surf, -0.05, 0.05))
        self._prev_surf = d_surf

        # (the magnetic pull to each tip's place is added below, once anchored tips are known)

        # 2. TOUCH: only contact on the assigned END counts; touching elsewhere (e.g. pressing
        #    on the top) costs a little.  From here on `flags` means side contacts.
        n_tip = int(flags.sum())
        n_wrong = int(wrong.sum())
        r_tipc = cfg.w_tip_contact * n_tip - cfg.w_wrong_touch * n_wrong
        r_force = cfg.w_force * float((np.minimum(forces / cfg.force_ref, 1.0) * flags).sum())

        # MAGNET: every fingertip is attracted to its own place on the sponge, and the pull gets
        # stronger the closer it is: a wide weak field plus a narrow strong one.  A tip that is
        # anchored (grip assist) counts as exactly in place.
        # ROUTE TO THE BACK: a straight pull toward a point behind the sponge drags a finger into
        # its top.  Each finger instead follows two legs: to a waypoint above and just beyond the
        # back edge, then down onto its place.
        tip_pos = np.array([s[0] for s in self.p.getLinkStates(self._robot, self._tip_indices)])
        places = self._tip_points(lo, hi)
        waypoints = places.copy()
        waypoints[:, 1] = hi[1] + cfg.guide_over_height
        waypoints[:, 2] = hi[2] + cfg.guide_over_beyond
        past = tip_pos[:, 2] > hi[2]                               # already beyond the back face
        route = np.where(past, np.linalg.norm(tip_pos - places, axis=1),
                         np.linalg.norm(tip_pos - waypoints, axis=1)
                         + np.linalg.norm(waypoints - places, axis=1))
        if self._prev_route is None:
            self._prev_route = route.copy()
            self._passed, self._reached = past.copy(), (surf < 0.003) & past    # no pay for the start
        # paid for every centimetre of route covered (and taken back for moving away)
        r_guide = cfg.w_guide * float(np.clip(self._prev_route[1:] - route[1:], -0.03, 0.03).sum())
        self._prev_route = route.copy()
        # one-off bonuses per finger per episode, so progress cannot be farmed
        newly_past = past & ~self._passed
        newly_there = past & (surf < 0.003) & ~self._reached
        r_guide += cfg.r_over_edge * float(newly_past[1:].sum()) + cfg.r_reach_back * float(newly_there[1:].sum())
        self._passed |= newly_past
        self._reached |= newly_there

        d_mag = surf.copy()
        # while a finger is still in front of the back face, the magnet pulls along the route too
        d_mag[1:] = np.where(past[1:], surf[1:], np.maximum(surf[1:], route[1:]))
        for k in self._anchors:
            d_mag[k] = 0.0
        field = (cfg.magnet_far_share * np.exp(-d_mag / cfg.magnet_far_range)
                 + (1.0 - cfg.magnet_far_share) * np.exp(-d_mag / cfg.magnet_near_range))
        field[0] *= cfg.magnet_thumb_factor          # one thumb has to oppose four fingers
        r_magnet = cfg.w_magnet * float(field.sum())

        # WRAP: the four fingers should curl around the sponge, not reach for it straight.  A finger
        # earns more the further its two outer joints are bent - but only while its tip is near its
        # place on the back face (curling in mid-air earns almost nothing).  A fingertip actually
        # touching the back while curled earns a bonus.
        q = self._current_q
        curl = np.array([np.clip((q[3 * k + 1] + q[3 * k + 2]) / cfg.wrap_curl, 0.0, 1.0)
                         for k in range(1, self.N_FINGERS)])       # index..little: joints 3k+1, 3k+2
        near = np.exp(-d_mag[1:] / cfg.wrap_range)
        r_wrap = float((cfg.w_wrap * curl * near + cfg.w_wrap_touch * curl * flags[1:]).sum())

        # 3. GRIP: thumb (flag 0) opposed by at least one other fingertip, then held
        gripping = n_tip >= cfg.grip_min_tips                 # any fingertips; thumb not required
        self._grip_steps = self._grip_steps + 1 if gripping else 0
        r_grip = (cfg.w_oppose + cfg.w_grip_hold * min(self._grip_steps, 50)) if gripping else 0.0

        # 3b. COVERAGE: reward grows faster than linearly with the number of fingertips touching
        #     (1 tip: 4%, 3 tips: 36%, all 5: 100% of w_cover), and every tip that is NOT yet
        #     touching is pulled toward the sponge so the whole hand closes around it.
        r_cover = cfg.w_cover * (n_tip / float(len(flags))) ** 2
        r_lag = -cfg.w_lag * float(surf[flags == 0].mean()) if n_tip < len(flags) else 0.0

        # 4. FIRM GRIP: the thumb and the fingers pressing AGAINST each other.  The weaker side
        #    sets the reward, so one-sided pushing earns nothing.
        pinch = float(min(forces[0] * flags[0], (forces[1:] * flags[1:]).sum()))
        r_pinch = cfg.w_pinch * min(pinch / cfg.force_ref, 1.0) if gripping else 0.0

        # 5. SQUEEZE: the sponge gets shorter along the pinch axis (only counts while gripping)
        v = self._sponge_verts()
        squeeze = float((self._w0 - np.ptp(v[:, 0])) / self._w0)
        r_squeeze = (cfg.w_squeeze * float(np.clip(squeeze / cfg.squeeze_target, 0.0, 1.0))
                     if gripping else 0.0)
        r_crush = -cfg.w_crush * max(0.0, squeeze - cfg.squeeze_max)

        # 6. LIFT (only while gripping, so flicking or shoving earns nothing).  `lift` is the mean
        #    rise beyond a small dead band (squeezing alone makes the sponge bulge upward a bit);
        #    `clearance` is how far its LOWEST point is off the table.
        lift = float(max(0.0, v[:, 1].mean() - self._y0 - cfg.lift_deadband))
        clearance = float(max(0.0, v[:, 1].min() - self._bottom0))
        carrying = bool(self._anchors or self._contact_points())     # the hand is what holds it up
        clearance_now = float(max(0.0, v[:, 1].min() - self._bottom0))
        r_lift = 0.0
        if carrying:
            # (a) height: paid every step the sponge is up;
            r_lift = cfg.w_lift * min(lift, cfg.lift_target)
            # (b) progress: a large one-way payment for every new highest point, so the very first
            #     millimetres of elbow raise are already worth a lot;
            gain = max(0.0, min(lift, cfg.lift_target) - self._peak_lift)
            r_lift += cfg.w_lift_progress * gain
            self._peak_lift += gain
            # (c) off the table: what success actually requires (the lowest point clear of it);
            r_lift += cfg.w_clearance * min(clearance_now, cfg.clearance_target)
            if clearance_now >= cfg.grasp_lift_required:
                r_lift += cfg.r_airborne
                if not self._lift_milestone:      # (d) once: the first time it leaves the table
                    r_lift += cfg.r_first_lift
                    self._lift_milestone = True

        # milestone, once per episode: a held grip with some squeeze
        r_milestone = 0.0
        if not self._grip_rewarded and self._grip_steps >= cfg.grip_hold_steps:
            r_milestone, self._grip_rewarded = cfg.r_grip_milestone, True

        # 7. PALM: resting on top of the sponge is fine and mildly rewarded
        palm_on_top = bool(self._palm_contact() and palm[1] > centre[1])
        r_palm = cfg.w_palm_rest if palm_on_top else 0.0

        # 8. DISTURBANCE: sliding the sponge sideways (knocking it off is terminal, below)
        slide = float(np.hypot(centre[0] - self._sponge_initial_pos[0],
                               centre[2] - self._sponge_initial_pos[2]))
        r_push = 0.0 if assisted else -min(cfg.sponge_push_cap,
                                           cfg.w_sponge_push * max(0.0, slide - cfg.sponge_push_tol))

        # 9. HOUSEKEEPING: time, jerk, self-collision, arm/hand on the table
        r_time = -0.1
        r_smooth = -0.02 * float(np.linalg.norm(self._prev_action - action))
        r_self = -5.0 if len(self.p.getContactPoints(self._robot, self._robot)) > 0 else 0.0
        table = self._check_collision()
        r_table = -cfg.w_table_touch if table else 0.0

        # 10. STALLING: staying at the sponge (hovering, touching or gripping it) without lifting
        #     it any higher.  Only a NEW highest lift restarts the clock, so tapping on and off or
        #     bobbing cannot reset it.  After a grace period the penalty grows, taking away most of
        #     what lingering earns - but never all of it, so backing away is not rewarded either.
        engaged = bool(self._contact_points() or self._anchors or surf.min() < cfg.stall_near)
        if carrying and lift >= self._best_lift + cfg.stall_lift_step:
            self._best_lift, self._stall_steps = lift, 0
        elif engaged:
            self._stall_steps += 1
        ramp = float(np.clip((self._stall_steps - cfg.stall_grace) / cfg.stall_ramp, 0.0, 1.0))
        lingering = r_magnet + r_wrap + r_tipc + r_force + r_grip + r_cover + r_pinch + r_squeeze + r_palm
        r_stall = -ramp * (cfg.stall_share * max(lingering, 0.0) + cfg.stall_flat) if engaged else 0.0

        r = (r_reach + r_guide + r_magnet + r_wrap + r_tipc + r_force + r_grip + r_cover + r_lag + r_pinch + r_squeeze
             + r_crush + r_lift + r_milestone
             + r_palm + r_push + r_time + r_smooth + r_self + r_table + r_stall)

        # terminal conditions
        # success = a held grip with the sponge off the table and not crushed
        lifted = carrying and clearance >= cfg.grasp_lift_required
        self._lift_steps = self._lift_steps + 1 if lifted else 0
        success = self._lift_steps >= cfg.success_lift_steps and squeeze <= cfg.squeeze_max
        # DROPPED: it was off the table and now it is back down (or the hand has lost it)
        dropped = self._was_lifted and clearance < cfg.drop_clearance
        self._was_lifted = self._was_lifted or lifted
        if success:
            r += cfg.r_grasp_success
        fail, fail_reason = False, ""
        if table:
            fail_reason = "table_touch"                    # penalised, not terminal
        if centre[1] < (self._sponge_initial_y - 0.20):
            fail, fail_reason = True, "sponge_fell"
            r += cfg.r_sponge_fell
        elif dropped:
            fail, fail_reason, success = True, "dropped", False
            r += cfg.r_drop
        if not np.isfinite(vol) or not np.isfinite(centre).all() or np.abs(centre).max() > 5.0:
            fail, fail_reason = True, "sim_unstable"       # deformable solver blew up
            r += cfg.r_sponge_fell

        info = {
            'phase': 1,
            'dist_palm': float(np.linalg.norm(palm - centre)),
            'dist_tips': d_surf,
            'n_contact': n_tip,
            'n_wrong': n_wrong,
            'magnet': r_magnet,
            'guide': r_guide,
            'fingers_back': int((past[1:] & (surf[1:] < 0.01)).sum()),
            'wrap': float(curl.mean()),
            'stall': r_stall,
            'palm_on_top': palm_on_top,
            'grip_steps': self._grip_steps,
            'squeeze': squeeze,
            'pinch_force': pinch,
            'clearance': clearance,
            'lift_steps': self._lift_steps,
            'gripped': self._grip_rewarded,
            'assisted': assisted,
            'lift': lift,
            'is_hovering': False,
            'success': success,
            'fail': fail,
            'fail_reason': fail_reason,
        }
        return float(r), info

