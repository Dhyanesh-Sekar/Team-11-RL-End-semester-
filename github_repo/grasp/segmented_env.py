"""
segmented_env.py — grasp environment with a SEGMENTED sponge (rigid pieces joined by springs).

The sponge (162 x 25 x 112 mm, long axis x) is one jointed body:
  * cfg.seg_count slices along its length, each joined to the next by a stiff BENDING spring,
  * a PAD on the back face (+z, where the fingers go) of every slice and on both ends (-x is the
    thumb's), sliding inward against a spring: this is the local dent under a fingertip.
    Neighbouring back pads are dragged along a little, so a dent has soft shoulders.
Everything else (observation, reward, termination) is PyBulletGraspEnv.

Spring strengths are physical (N/m and Nm/rad), updated before every physics substep.
"""
import os

import numpy as np

import paths
from grasp_env import PyBulletGraspEnv

LENGTH, HEIGHT, DEPTH = 0.162, 0.025, 0.112          # m: x, y, z
URDF_PATH = os.path.join(paths.ASSETS, "sponge_segmented", "sponge_segmented.urdf")


def sponge_layout(cfg):
    """The pieces: [(link name, parent name, joint, geometry centre in link frame, size, mass,
    inertia floor)].  joint = None for the base, else (type, origin in parent frame, axis, lo, hi)."""
    n, pad, end = cfg.seg_count, cfg.seg_pad_depth, cfg.seg_end_pad_depth
    w = LENGTH / n
    core_d = DEPTH - pad                              # slice core: everything in front of the back pads
    core_z = -pad / 2.0
    core_mass = (cfg.seg_mass - (n + 2) * cfg.seg_pad_mass) / n
    assert core_mass > 0.001, "seg_pad_mass too large for seg_mass"
    mid = n // 2
    parts, origin_x = [], {}                          # origin_x: link-frame x relative to the slice centre

    for i in [mid] + list(range(mid + 1, n)) + list(range(mid - 1, -1, -1)):
        if i == mid:
            parent, joint, ox = None, None, 0.0
        else:
            side = 1 if i > mid else -1               # frame sits on the edge shared with the parent
            parent = f"slice{i - side}"
            edge_in_parent = side * w / 2.0 - origin_x[i - side]
            joint = ("revolute", (edge_in_parent, 0.0, 0.0), (0, 0, 1), -cfg.seg_bend_limit, cfg.seg_bend_limit)
            ox = -side * w / 2.0
        origin_x[i] = ox
        gx, gw = -ox, w
        if i == 0:                                    # end slices give up room for the end pads
            gx, gw = gx + end / 2.0, w - end
        if i == n - 1:
            gx, gw = gx - end / 2.0, w - end
        parts.append((f"slice{i}", parent, joint, (gx, 0.0, core_z), (gw, HEIGHT, core_d), core_mass, 1e-5))

    for i in range(n):                                # back pads (push direction -z)
        joint = ("prismatic", (-origin_x[i], 0.0, DEPTH / 2.0 - pad / 2.0), (0, 0, -1), 0.0, cfg.seg_pad_travel)
        parts.append((f"back{i}", f"slice{i}", joint, (0.0, 0.0, 0.0), (w, HEIGHT, pad), cfg.seg_pad_mass, 1e-6))
    for name, i, side in (("end_left", 0, -1), ("end_right", n - 1, 1)):
        x = -origin_x[i] + side * (w / 2.0 - end / 2.0)
        joint = ("prismatic", (x, 0.0, core_z), (-side, 0, 0), 0.0, cfg.seg_pad_travel)
        parts.append((name, f"slice{i}", joint, (0.0, 0.0, 0.0), (end, HEIGHT, core_d), cfg.seg_pad_mass, 1e-6))
    return parts


def write_urdf(cfg, path: str = URDF_PATH) -> str:
    """(Re)generate the sponge model from the settings.  Safe to call from several processes."""
    out = ['<?xml version="1.0"?>', '<robot name="segmented_sponge">']
    for name, parent, joint, c, s, mass, floor in sponge_layout(cfg):
        ix = max(mass * (s[1] ** 2 + s[2] ** 2) / 12.0, floor)
        iy = max(mass * (s[0] ** 2 + s[2] ** 2) / 12.0, floor)
        iz = max(mass * (s[0] ** 2 + s[1] ** 2) / 12.0, floor)
        xyz = f"{c[0]:.6f} {c[1]:.6f} {c[2]:.6f}"
        inertial = "0 0 0" if parent is None else xyz  # base: frame = centre of mass
        colour = "0.95 0.72 0.15 1" if name.startswith(("back", "end")) else "1.0 0.82 0.22 1"
        box = f'<geometry><box size="{s[0]:.6f} {s[1]:.6f} {s[2]:.6f}"/></geometry>'
        out.append(
            f'<link name="{name}"><inertial><origin xyz="{inertial}"/><mass value="{mass:.6f}"/>'
            f'<inertia ixx="{ix:.3e}" iyy="{iy:.3e}" izz="{iz:.3e}" ixy="0" ixz="0" iyz="0"/></inertial>'
            f'<visual><origin xyz="{xyz}"/>{box}<material name="m_{name}"><color rgba="{colour}"/></material></visual>'
            f'<collision><origin xyz="{xyz}"/>{box}</collision></link>')
        if parent is not None:
            kind, o, axis, lo, hi = joint
            out.append(
                f'<joint name="j_{name}" type="{kind}"><parent link="{parent}"/><child link="{name}"/>'
                f'<origin xyz="{o[0]:.6f} {o[1]:.6f} {o[2]:.6f}"/><axis xyz="{axis[0]} {axis[1]} {axis[2]}"/>'
                f'<limit lower="{lo}" upper="{hi}" effort="100" velocity="10"/></joint>')
    out.append('</robot>\n')
    text = "\n".join(out)
    try:
        with open(path, encoding="utf-8") as fh:
            if fh.read() == text:
                return path
    except FileNotFoundError:
        pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)
    return path


class SegmentedGraspEnv(PyBulletGraspEnv):

    # ── world / sponge construction ────────────────────────────────────
    def _configure_world(self) -> None:
        p = self.p
        p.resetSimulation()                           # ordinary rigid-body world
        p.setTimeStep(self.cfg.sim_timestep)
        p.setPhysicsEngineParameter(numSolverIterations=80)
        self._sponge = None
        self._face_shape = None
        self._tip_floor = None
        self._anchors = {}                            # tip slot -> list of constraint ids
        self._cache_clear()

    def _spawn_sponge(self, sponge_path: str, table_top_y: float) -> None:
        p, cfg = self.p, self.cfg
        a, b = p.getAABB(self._table)
        half = [(b[0] - a[0]) / 2, 0.01, (b[2] - a[2]) / 2]
        box_top = cfg.sponge_y - HEIGHT / 2.0
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0, 0, 0, 0])
        self._table_box = p.createMultiBody(
            0, col, vis, basePosition=[(a[0] + b[0]) / 2, box_top - 0.01, (a[2] + b[2]) / 2])

        layout = sponge_layout(cfg)
        mid = cfg.seg_count // 2
        self._base_offset = np.array([-LENGTH / 2.0 + (mid + 0.5) * LENGTH / cfg.seg_count, 0.0, 0.0])
        self._sponge = p.loadURDF(
            write_urdf(cfg), basePosition=list(np.array([cfg.sponge_x, cfg.sponge_y, cfg.sponge_z]) + self._base_offset),
            flags=p.URDF_USE_INERTIA_FROM_FILE)

        index = {p.getJointInfo(self._sponge, j)[12].decode(): j for j in range(p.getNumJoints(self._sponge))}
        index[layout[0][0]] = -1                      # the base slice
        self._slice_links = [index[f"slice{i}"] for i in range(cfg.seg_count)]
        # box corners of every piece, in its own link frame: used as the sponge's "surface points"
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        self._parts = [(index[name], np.array(c) + signs * np.array(s) / 2.0)
                       for name, _, _, c, s, _, _ in layout]
        self._part_links = [link for link, _ in self._parts if link >= 0]
        self._slice_box = {index[name]: (np.array(c), np.array(s) / 2.0)
                           for name, _, _, c, s, _, _ in layout if name.startswith("slice")}

        # springs: joint indices with their stiffness / damping
        joints, k, c = [], [], []
        for name in [f"slice{i}" for i in range(cfg.seg_count) if i != mid]:
            joints.append(index[name]); k.append(cfg.seg_bend_k); c.append(cfg.seg_bend_c)
        self._back_slots = np.arange(len(joints), len(joints) + cfg.seg_count)
        for name in [f"back{i}" for i in range(cfg.seg_count)] + ["end_left", "end_right"]:
            joints.append(index[name]); k.append(cfg.seg_pad_k); c.append(cfg.seg_pad_c)
        self._spring_joints = joints
        self._spring_k, self._spring_c = np.array(k), np.array(c)
        p.setJointMotorControlArray(self._sponge, joints, p.VELOCITY_CONTROL, forces=[0.0] * len(joints))

        for link in range(-1, p.getNumJoints(self._sponge)):
            p.changeDynamics(self._sponge, link, lateralFriction=cfg.soft_friction,
                             linearDamping=0.05, angularDamping=0.05)
            # the sponge rests on the support box only (the table's triangle mesh is for the arm)
            for part in range(-1, p.getNumJoints(self._table)):
                p.setCollisionFilterPair(self._sponge, self._table, link, part, 0)
        self._prev_centre = None
        self._cache_clear()

    def _place_sponge(self, table_top_y: float) -> None:
        p, cfg = self.p, self.cfg
        self._release_anchors()
        pos = np.array([cfg.sponge_x, cfg.sponge_y, cfg.sponge_z]) + self._base_offset
        p.resetBasePositionAndOrientation(self._sponge, list(pos), [0, 0, 0, 1])
        p.resetBaseVelocity(self._sponge, [0, 0, 0], [0, 0, 0])
        for j in self._spring_joints:
            p.resetJointState(self._sponge, j, 0.0, 0.0)
        self._cache_clear()
        self._prev_centre = None

    # ── elbow ───────────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        out = super().reset(seed=seed, options=options)
        self._elbow_peak = None                       # highest elbow angle reached while gripping
        return out

    def _apply_action(self, joint_deltas):
        # The elbow's target may not run far ahead of the real joint.  With the hand resting on the
        # table the target used to wind down to its limit, and "raise" then did nothing for ~15 steps.
        real = self.p.getJointState(self._robot, self._joint_indices[1])[0]
        lead = self.cfg.seg_elbow_lead
        self._current_q[1] = np.clip(self._current_q[1], real - lead, real + lead)
        super()._apply_action(joint_deltas)

    def _compute_reward(self, action: np.ndarray):
        r, info = super()._compute_reward(action)
        # pay once for every new height of the elbow while at least two fingertips hold the sponge
        if len(self._anchors) >= self.cfg.assist_min_tips:
            real = self.p.getJointState(self._robot, self._joint_indices[1])[0]
            if self._elbow_peak is None:
                self._elbow_peak = real
            gain = max(0.0, real - self._elbow_peak)
            r += self.cfg.w_elbow_raise * gain
            self._elbow_peak += gain
        return float(r), info

    # ── springs ─────────────────────────────────────────────────────────
    def _substep(self) -> None:
        p, cfg = self.p, self.cfg
        states = p.getJointStates(self._sponge, self._spring_joints)
        x = np.array([s[0] for s in states])
        v = np.array([s[1] for s in states])
        rest = np.zeros(len(x))
        pads = x[self._back_slots]                    # a dent drags its neighbours along a little
        near = np.concatenate([pads[1:], pads[-1:]]) + np.concatenate([pads[:1], pads[:-1]])
        rest[self._back_slots] = cfg.seg_pad_spread * near / 2.0
        # A joint motor pulling back to rest, allowed no more than the spring's own force: a spring
        # that cannot overshoot.  (Applying -kx - cv directly diverged for pieces this light.)
        force = self._spring_k * np.abs(x - rest) + self._spring_c * np.abs(v)
        n = len(x)
        p.setJointMotorControlArray(self._sponge, self._spring_joints, p.POSITION_CONTROL,
                                    targetPositions=rest.tolist(), targetVelocities=[0.0] * n,
                                    forces=force.tolist(), positionGains=[0.2] * n, velocityGains=[1.0] * n)
        p.stepSimulation()

    def dents(self) -> np.ndarray:
        """Inward travel (m) of the back pads (one per slice) followed by the two end pads."""
        states = self.p.getJointStates(self._sponge, self._spring_joints)
        return np.array([s[0] for s in states])[self._back_slots[0]:]

    # ── sensing ─────────────────────────────────────────────────────────
    def _sponge_verts(self) -> np.ndarray:
        if self._verts is None:
            p = self.p
            frames = {-1: p.getBasePositionAndOrientation(self._sponge)}
            for link, s in zip(self._part_links,
                               p.getLinkStates(self._sponge, self._part_links, computeForwardKinematics=1)):
                frames[link] = (s[4], s[5])
            pts = []
            for link, local in self._parts:
                pos, quat = frames[link]
                rot = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
                pts.append(local @ rot.T + np.array(pos))
            self._verts = np.concatenate(pts)
        return self._verts

    # ── fingertip places ────────────────────────────────────────────────
    def _tip_points(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """As for the soft sponge, but slightly INSIDE the faces: a fingertip has to press into a
        pad to touch it (the soft sponge's collision margin used to make up that gap)."""
        pts = super()._tip_points(lo, hi)
        pts[0, 0] += 0.002 + self.cfg.seg_press
        pts[1:, 2] -= 0.002 + self.cfg.seg_press
        return pts

    # ── grip assist: pin the slice under a fingertip to that fingertip ───
    def _attach_tip(self, k: int, verts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> None:
        p, cfg = self.p, self.cfg
        tip = self._tip_indices[k]
        tip_pos, tip_quat = p.getLinkState(self._robot, tip, computeForwardKinematics=1)[:2]
        best = None
        for link in ([self._slice_links[0]] if k == 0 else self._slice_links):    # thumb: the -x end
            if link < 0:
                frame = com = p.getBasePositionAndOrientation(self._sponge)
            else:
                s = p.getLinkState(self._sponge, link, computeForwardKinematics=1)
                frame, com = (s[4], s[5]), (s[0], s[1])
            centre, half = self._slice_box[link]
            low, high = centre - half, centre + half
            high[2] = low[2] + DEPTH                  # up to the outer face of the back pad
            inv = p.invertTransform(*frame)
            local = np.array(p.multiplyTransforms(inv[0], inv[1], tip_pos, [0, 0, 0, 1])[0])
            point = p.multiplyTransforms(frame[0], frame[1], list(np.clip(local, low, high)), [0, 0, 0, 1])[0]
            dist = float(np.linalg.norm(np.array(point) - tip_pos))
            if best is None or dist < best[0]:
                best = (dist, link, point, com)
        dist, link, point, com = best
        if dist >= cfg.assist_radius:
            return
        inv_tip = p.invertTransform(tip_pos, tip_quat)
        inv_com = p.invertTransform(*com)
        in_tip = p.multiplyTransforms(inv_tip[0], inv_tip[1], point, [0, 0, 0, 1])[0]
        in_slice = p.multiplyTransforms(inv_com[0], inv_com[1], point, [0, 0, 0, 1])[0]
        cid = p.createConstraint(self._robot, tip, self._sponge, link, p.JOINT_POINT2POINT,
                                 [0, 0, 0], in_tip, in_slice)
        p.changeConstraint(cid, maxForce=cfg.seg_anchor_force)
        self._anchors[k] = [cid]
        self._gap0[k] = self._gap_to_palm(k)
