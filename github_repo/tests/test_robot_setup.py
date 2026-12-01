"""
test_robot_setup.py — smoke test for the 20-DoF CV_Armv3 setup.

Usage:  python test_robot_setup.py [path/to/robot_arm.urdf] [path/to/old_checkpoint_dir]
If no URDF path is given, the default (assets/robot_arm/robot_arm.urdf) is used.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import paths  # noqa: E402  (makes common/, approach/ and grasp/ importable)
import os
import sys
import numpy as np
import pybullet as p

import robot_spec
from base_config import SACConfig
from base_env import PyBulletSpongeEnv
from sac_agent import SACAgent

HERE = os.path.dirname(os.path.abspath(__file__))
URDF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(paths.ROOT, *robot_spec.URDF_REL_PATH)
OLD_CKPT_DIR = sys.argv[2] if len(sys.argv) > 2 else None
TYPES = {p.JOINT_REVOLUTE: 'REVOLUTE', p.JOINT_PRISMATIC: 'PRISMATIC', p.JOINT_FIXED: 'FIXED'}


def test_urdf():
    cid = p.connect(p.DIRECT)
    r = p.loadURDF(URDF, useFixedBase=True, physicsClientId=cid)
    movable = {}
    print(f"{'idx':>3} {'joint':34} {'type':9} {'lower':>8} {'upper':>8}  child link")
    for i in range(p.getNumJoints(r, physicsClientId=cid)):
        j = p.getJointInfo(r, i, physicsClientId=cid)
        name = j[1].decode()
        lo, hi = j[8], j[9]
        lim = "none" if lo > hi else f"{lo:8.3f} {hi:8.3f}"
        print(f"{i:>3} {name:34} {TYPES.get(j[2], j[2]):9} {lim:>17}  {j[12].decode()}")
        if j[2] != p.JOINT_FIXED:
            movable[name] = i
    assert len(movable) == robot_spec.N_JOINTS == 20, len(movable)
    for n in ("Wrist_and_palm_Revolute-38_x", "Wrist_and_palm_Revolute-38_y", "Wrist_and_palm_Revolute-38"):
        assert n in movable, n
    p.disconnect(cid)
    print(f"OK urdf: {len(movable)} movable joints, thumb-base joints present")


def test_env_and_nets():
    cfg = SACConfig(arm_urdf_path=URDF)
    assert cfg.action_dim == 20 and cfg.obs_dim == 125 and cfg.target_entropy == -20.0
    env = PyBulletSpongeEnv(cfg, render_mode=None)
    obs, _ = env.reset()
    assert obs.shape == (cfg.obs_dim,) and env.action_space.shape == (cfg.action_dim,)
    assert np.isfinite(obs).all()
    # per-joint ordering: obs[:N] angles must follow robot_spec.JOINT_NAMES via name lookup
    for k, name in enumerate(robot_spec.JOINT_NAMES):
        jid = p.getJointInfo(env._robot, env._joint_indices[k])[1].decode()
        assert jid == name
    max_speed = 0.0
    for t in range(300):
        obs, rew, term, trunc, info = env.step(env.action_space.sample())
        assert np.isfinite(obs).all() and np.isfinite(rew), f"non-finite at step {t}"
        max_speed = max(max_speed, float(np.abs(obs[cfg.action_dim:2 * cfg.action_dim]).max()))
        if term or trunc:
            obs, _ = env.reset()
    assert max_speed < 200, max_speed          # nothing exploding
    print(f"OK env: obs={obs.shape} action={env.action_space.shape} max |joint vel|={max_speed:.2f} rad/s")

    # Active joints (arm + thumb) must respond to actions; locked fingers must not.
    env.reset()
    names = robot_spec.JOINT_NAMES
    act = np.ones(cfg.action_dim, np.float32)
    for _ in range(8):
        obs, *_ = env.step(act)
    q = obs[:cfg.action_dim]
    # (measured angles of locked joints can be jostled by arm motion, so check the commanded target)
    locked = ~env._active_mask
    assert env._active_mask.sum() == len(cfg.active_joints)
    assert np.allclose(env._current_q[locked], 0.0), "command leaked to a locked joint"
    assert np.abs(env._current_q[env._active_mask]).max() > 0.05, "active joints did not move"
    for nm in ("Wrist_and_palm_Revolute-38_x", "Wrist_and_palm_Revolute-38_y", "Wrist_and_palm_Revolute-38"):
        assert nm not in cfg.active_joints
    print(f"OK {int(env._active_mask.sum())} active joints move; thumb ball X/Y/Z + fingers receive no commands")

    agent = SACAgent(cfg, device='cpu')
    a = agent.select_action(obs)
    assert a.shape == (cfg.action_dim,)
    for _ in range(cfg.batch_size + 10):
        agent.buffer.add(obs, a, 0.0, obs, False)
    m = agent.update()
    assert np.isfinite(m['loss/critic'])
    print("OK nets: actor/critic accept", cfg.obs_dim, "->", cfg.action_dim, "| update ran")
    return cfg


def test_old_checkpoint_rejected(cfg):
    if not OLD_CKPT_DIR:
        print("SKIP old-checkpoint test (no dir given)")
        return
    cfg.checkpoint_dir = OLD_CKPT_DIR
    agent = SACAgent(cfg, device='cpu')
    try:
        agent.load_checkpoint('best', load_buffer=False)
    except ValueError as e:
        print("OK old checkpoint rejected:", str(e)[:140], "...")
    else:
        raise AssertionError("old 18-DoF checkpoint loaded without error!")


if __name__ == '__main__':
    test_urdf()
    c = test_env_and_nets()
    test_old_checkpoint_rejected(c)
    print("ALL PASSED")
