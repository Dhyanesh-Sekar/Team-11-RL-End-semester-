"""
train_grasp.py — SAC training of the sponge GRASP stage (soft, deformable sponge).

Second level of the hierarchy.  Every episode starts where the APPROACH policy ended
(approach_end_poses.npz, made by record_end_poses.py), with the same table, sponge and arm.
The shoulder is frozen; the elbow + wrist may move a band around the start pose; fingers and
thumb are free.  Fresh actor and critics.

The soft-body simulation is the bottleneck, so cfg.num_envs simulators run in parallel
processes while this process does the gradient steps.  They all act from the SAME policy.  With
cfg.share_best, a new best episode makes the other simulators restart from its hand position and
puts it in an extra buffer that is replayed more often.

Usage:
    python record_end_poses.py         # once: records the approach policy's end poses
    python train_grasp.py                 # headless, fresh run
    python train_grasp.py --envs 8        # number of parallel simulators
    python train_grasp.py --gui           # watch one simulator in the PyBullet window (slow)
    python train_grasp.py --resume        # continue from checkpoints/grasp 'latest'
    python train_grasp.py --steps 200000  # stop after N env steps
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import paths  # noqa: E402  (makes common/, approach/ and grasp/ importable)
import argparse
import multiprocessing as mp
import multiprocessing.connection
import os
import time
from collections import deque

import numpy as np

from grasp_config import GraspConfig


def _worker(conn, seed: int, gui: bool, cfg) -> None:
    """One simulator process.  Commands: ('step', action), ('setup', s), ('reset', s)."""
    from grasp_env import make_env
    env = make_env(cfg, 'human' if gui else None)

    def fresh(seed=None):
        obs = env.reset(seed=seed)[0]
        return obs, (env.from_setup, env._current_q.copy(), env._lower_limits.copy(), env._upper_limits.copy())

    try:
        conn.send(('reset',) + fresh(seed))
        while True:
            msg = conn.recv()
            if msg is None:
                break
            cmd, payload = msg
            if cmd == 'step':
                next_obs, reward, terminated, truncated, info = env.step(payload)
                q = env._current_q.copy()
                again = fresh() if (terminated or truncated) else None
                conn.send(('step', next_obs, reward, terminated, truncated, info, q, again))
            else:                       # 'setup': used from the next reset; 'reset': abandon and restart now
                env.setup = payload
                if cmd == 'reset':
                    conn.send(('reset',) + fresh())
    except (KeyboardInterrupt, EOFError, BrokenPipeError):
        pass


def main(cfg=None):
    import torch
    from sac_agent import SACAgent
    from replay_buffer import ReplayBuffer
    from demos import load_demos, pretrain

    ap = argparse.ArgumentParser()
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--envs", type=int, default=None)
    args = ap.parse_args()

    cfg = cfg or GraspConfig()
    n = 1 if args.gui else (args.envs or cfg.num_envs)
    max_steps = args.steps or cfg.max_training_steps
    torch.set_num_threads(4)                    # leave cores for the simulators
    from episode_log import EpisodeLog
    log = EpisodeLog(cfg.checkpoint_dir)
    demos_on = cfg.use_demos and os.path.exists(cfg.demo_file)
    if demos_on:
        cfg.alpha_init, cfg.target_entropy = cfg.demo_alpha_init, cfg.demo_target_entropy
    agent = SACAgent(cfg)
    if args.resume and agent.load_checkpoint('latest', load_buffer=True):
        print(f"[GRASP] Resumed at episode {agent.episode_count}, step {agent.total_steps:,}")
    else:
        print("[GRASP] Fresh actor + critics (the approach policy only provides the start poses)")
    if demos_on:
        resumed = agent.total_steps > 0
        saved = None if not resumed or agent.normalizer is None else (agent.normalizer.mean.copy(), agent.normalizer.var.copy())
        count = load_demos(agent, cfg)
        if saved is not None:
            agent.normalizer.mean, agent.normalizer.var = saved
        print(f"[GRASP] Loaded {count} demonstration steps")
        if not resumed:
            pretrain(agent, cfg, cfg.bc_pretrain_steps, cfg.critic_pretrain_steps)
            agent.save_checkpoint(tag='demo', save_buffer=False)      # imitation-only policy
    else:
        print("[GRASP] No demonstrations (run grasp/make_demos.py to learn much faster)")

    conns, procs = [], []
    for i in range(n):
        here, there = mp.Pipe()
        proc = mp.Process(target=_worker, args=(there, 1000 + i + agent.total_steps, args.gui, cfg),
                          daemon=True)
        proc.start()
        there.close()
        conns.append(here)
        procs.append(proc)
    first = [c.recv() for c in conns]
    obs = np.stack([m[1] for m in first])
    meta = [m[2] for m in first]                      # (from_setup, start_q, lower, upper) per simulator
    print(f"[GRASP] {n} simulator process(es) ready")

    ep_ret, ep_len = np.zeros(n), np.zeros(n, dtype=int)
    ep_grip, ep_tips = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    ep_squeeze, ep_lift = np.zeros(n), np.zeros(n)
    ep_back = np.zeros(n, dtype=int)
    # stats and the 'best' checkpoint use only episodes that started from the approach pose
    recent_ret, recent_succ = deque(maxlen=cfg.best_window), deque(maxlen=50)
    traj = [[] for _ in range(n)]                     # current episode of each simulator
    restart = [False] * n                             # told to abandon at its next reply
    setup, champ, since_champ = None, None, 0         # champ = (succeeded, return)
    if cfg.share_best:
        agent.elite = ReplayBuffer(cfg.obs_dim, cfg.action_dim, cfg.elite_capacity)
    best_avg = agent.best_return
    steps_done, owed, t0 = 0, 0.0, time.time()

    # Asynchronous collection: a step's cost varies ~10x with contacts, so never wait for the
    # slowest simulator - serve whichever is ready, and do gradient steps in between.
    actions = np.zeros((n, cfg.action_dim), dtype=np.float32)
    for i, c in enumerate(conns):
        actions[i] = agent.select_action(obs[i])
        c.send(('step', actions[i]))
    index = {c: i for i, c in enumerate(conns)}

    try:
        while steps_done < max_steps:
            if owed >= 1.0:
                agent.update()
                owed -= 1.0

            for c in mp.connection.wait(conns, timeout=0 if owed >= 1.0 else None):
                i = index[c]
                msg = c.recv()
                if msg[0] == 'reset':                       # restarted from the new best position
                    obs[i], meta[i] = msg[1], msg[2]
                    actions[i] = agent.select_action(obs[i])
                    c.send(('step', actions[i]))
                    continue
                _, next_obs, reward, terminated, truncated, info, q, again = msg
                # Success ends the episode but is NOT stored as terminal: otherwise finishing
                # would forfeit the future per-step reward and the policy would avoid it.
                done = terminated and not info.get('success')
                if agent.normalizer is not None and not demos_on:
                    agent.normalizer.update(next_obs)
                transition = (obs[i].copy(), actions[i].copy(), reward * cfg.reward_scale, next_obs, done)
                agent.buffer.add(*transition)
                traj[i].append((transition, reward, q))
                obs[i] = next_obs
                agent.total_steps += 1
                steps_done += 1
                ep_ret[i] += reward
                ep_len[i] += 1
                ep_grip[i] = max(ep_grip[i], info.get('grip_steps', 0))
                ep_tips[i] = max(ep_tips[i], info.get('n_contact', 0))
                ep_back[i] = max(ep_back[i], info.get('fingers_back', 0))
                if info.get('grip_steps', 0) > 0:
                    ep_squeeze[i] = max(ep_squeeze[i], info.get('squeeze', 0.0))
                    ep_lift[i] = max(ep_lift[i], info.get('lift', 0.0))
                if agent.total_steps >= cfg.learning_starts:
                    owed = min(owed + cfg.utd_ratio, 20.0)     # cap the backlog

                if restart[i]:                              # abandon this attempt (steps are kept)
                    restart[i] = False
                    traj[i] = []
                    ep_ret[i], ep_len[i], ep_grip[i], ep_tips[i] = 0.0, 0, 0, 0
                    ep_squeeze[i], ep_lift[i], ep_back[i] = 0.0, 0.0, 0
                    c.send(('reset', setup))
                    continue
                if again is None:                           # episode goes on
                    actions[i] = agent.select_action(obs[i])
                    c.send(('step', actions[i]))
                    continue

                # ── episode finished ──
                agent.episode_count += 1
                since_champ += 1
                from_setup = meta[i][0]
                succeeded = bool(info.get('success'))
                result = info.get('fail_reason') or ('success' if succeeded else 'timeout')
                if not from_setup:
                    recent_ret.append(ep_ret[i])
                    recent_succ.append(succeeded)
                log.write(episode=agent.episode_count, env_steps=agent.total_steps, length=int(ep_len[i]),
                          **{'return': round(float(ep_ret[i]), 2)}, success=int(succeeded), result=result,
                          from_best=int(from_setup), max_tips=int(ep_tips[i]),
                          lift_cm=round(100 * float(ep_lift[i]), 2))
                sps = steps_done / max(time.time() - t0, 1e-6)
                rate = f"{100 * np.mean(recent_succ):3.0f}%" if recent_succ else "  -"
                print(f"[-] Ep {agent.episode_count:4d} | step {agent.total_steps:7,d} | "
                      f"start {'best    ' if from_setup else 'approach'} | "
                      f"len {ep_len[i]:3d} | return {ep_ret[i]:8.1f} | {result:12s} | "
                      f"fingers behind {ep_back[i]} | max tips {ep_tips[i]} | max grip {ep_grip[i]:3d} | "
                      f"squeeze {100 * ep_squeeze[i]:4.1f}% | lift {100 * ep_lift[i]:.1f}cm | "
                      f"success(approach) {rate} | {sps:.1f} steps/s", flush=True)

                # ── share the best ──
                if champ is not None and since_champ >= cfg.best_patience:
                    champ = (False, champ[1] - max(cfg.best_margin, 0.05 * abs(champ[1])))
                    since_champ = 0
                # worth copying: it got a fingertip onto an end of the sponge (or a positive return)
                usable = (cfg.share_best and result not in ('sim_unstable', 'sponge_fell', 'dropped')
                          and agent.total_steps >= cfg.learning_starts
                          and (ep_tips[i] > 0 or ep_ret[i] > 0))
                if usable and (champ is None or (succeeded and not champ[0])
                               or (succeeded == champ[0]
                                   and ep_ret[i] > champ[1] + max(cfg.best_margin, 0.05 * abs(champ[1])))):
                    champ, since_champ = (succeeded, float(ep_ret[i])), 0
                    qs = [meta[i][1]] + [step[2] for step in traj[i]]       # qs[k] = pose before step k
                    peak = int(np.argmax([step[1] for step in traj[i]]))
                    path = np.array(qs[:max(0, peak - cfg.best_backoff_steps) + 1])
                    setup = (path, meta[i][2], meta[i][3])
                    for step in traj[i]:
                        agent.elite.add(*step[0])
                    for j in range(n):
                        restart[j] = (j != i)
                    print(f"  [>] New best episode ({'success, ' if succeeded else ''}return {champ[1]:.1f}) - "
                          f"the other {n - 1} simulators restart from its position", flush=True)

                # the finished simulator has already reset; it picks up the setup from now on
                obs[i], meta[i] = again
                traj[i] = []
                if setup is not None:
                    c.send(('setup', setup))
                actions[i] = agent.select_action(obs[i])
                c.send(('step', actions[i]))
                ep_ret[i], ep_len[i], ep_grip[i], ep_tips[i] = 0.0, 0, 0, 0
                ep_squeeze[i], ep_lift[i], ep_back[i] = 0.0, 0.0, 0

                # 'best' checkpoint = best average of recent approach-start episodes (a single one can be luck)
                if not from_setup and len(recent_ret) == recent_ret.maxlen and np.mean(recent_ret) > best_avg:
                    best_avg = float(np.mean(recent_ret))
                    agent.best_return = best_avg
                    agent.save_checkpoint(tag='best', save_buffer=False)
                    print(f"  [*] New best {cfg.best_window}-episode average {best_avg:.1f} saved as 'best'")
                if agent.episode_count % cfg.save_freq_episodes == 0:
                    agent.save_checkpoint(tag='latest', save_buffer=True)
    except KeyboardInterrupt:
        print("\n[GRASP] Interrupted - saving.")
    finally:
        agent.save_checkpoint(tag='latest', save_buffer=True)
        for c in conns:
            try:
                c.send(None)
            except (BrokenPipeError, OSError):
                pass
        for proc in procs:
            proc.join(timeout=5)


if __name__ == '__main__':
    main()
