"""
ppo_trainer.py — collect with parallel simulators, update with PPO.  Used by both stages.

For the grasp stage it keeps the SAC trainer's "share the best" rule: when one simulator beats the
best episode, the others restart from that episode's hand position.  (SAC's extra replay of the
best episodes has no PPO equivalent and is not used.)
"""
import argparse
import multiprocessing as mp
import time
from collections import deque

import numpy as np

from episode_log import EpisodeLog


def _worker(conn, stage: str, cfg, seed: int) -> None:
    """One simulator.  Commands: ('step', action), ('setup', s), ('reset', s)."""
    if stage == "grasp":
        from grasp_env import make_env
        env = make_env(cfg)
    else:
        from base_env import PyBulletSpongeEnv
        env = PyBulletSpongeEnv(cfg)

    def fresh(seed=None):
        obs = env.reset(seed=seed)[0]
        meta = None
        if stage == "grasp":
            meta = (env.from_setup, env._current_q.copy(), env._lower_limits.copy(), env._upper_limits.copy())
        return obs, meta

    try:
        conn.send(fresh(seed))
        while True:
            msg = conn.recv()
            if msg is None:
                break
            cmd, payload = msg
            if cmd == "step":
                obs, reward, terminated, truncated, info = env.step(payload)
                q = env._current_q.copy()
                again = fresh() if (terminated or truncated) else None
                conn.send((obs, reward, terminated, truncated, info, q, again))
            else:
                env.setup = payload
                if cmd == "reset":
                    conn.send(fresh())
    except (KeyboardInterrupt, EOFError, BrokenPipeError):
        pass


def arguments(description: str, grasp: bool):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--steps", type=int, default=None, help="stop at this many env steps in total")
    ap.add_argument("--envs", type=int, default=None)
    ap.add_argument("--dir", default=None, help="checkpoint folder (default under checkpoints/ppo)")
    if grasp:
        ap.add_argument("--new-elbow", action="store_true", help="elbow anti-wind-up and raise reward")
        ap.add_argument("--own-poses", action="store_true", help="start from the PPO approach's end poses")
    return ap.parse_args()


def train(stage: str, cfg, ppo, args) -> None:
    import torch
    from ppo_agent import PPOAgent
    from ppo_config import active_mask

    torch.set_num_threads(4)
    if args.dir:
        cfg.checkpoint_dir = args.dir
    n = args.envs or ppo.num_envs
    max_steps = args.steps or ppo.max_steps
    agent = PPOAgent(cfg, ppo, active_mask(cfg))
    if args.resume:
        agent.load_checkpoint("latest")
    log = EpisodeLog(cfg.checkpoint_dir)
    share = stage == "grasp" and cfg.share_best

    conns, procs = [], []
    for i in range(n):
        here, there = mp.Pipe()
        proc = mp.Process(target=_worker, args=(there, stage, cfg, 1000 + i + agent.total_steps), daemon=True)
        proc.start()
        there.close()
        conns.append(here)
        procs.append(proc)
    first = [c.recv() for c in conns]
    obs = np.stack([m[0] for m in first]).astype(np.float32)
    meta = [m[1] for m in first]
    print(f"[PPO:{stage}] {n} simulator(s) ready; {ppo.n_steps} steps each per update", flush=True)

    T = ppo.n_steps
    buf_obs = np.zeros((T, n, cfg.obs_dim), np.float32)
    buf_act = np.zeros((T, n, cfg.action_dim), np.float32)
    buf_logp, buf_val, buf_rew, buf_done = (np.zeros((T, n), np.float32) for _ in range(4))

    ep_ret, ep_len = np.zeros(n), np.zeros(n, dtype=int)
    ep_tips, ep_lift = np.zeros(n, dtype=int), np.zeros(n)
    traj = [[] for _ in range(n)]                       # (reward, q) of the current episode
    restart = [False] * n
    setup, champ, since_champ = None, None, 0
    recent_ret, recent_succ = deque(maxlen=10), deque(maxlen=50)
    best_avg, updates, start_steps, t0 = agent.best_return, 0, agent.total_steps, time.time()

    def clear(i):
        ep_ret[i], ep_len[i], ep_tips[i], ep_lift[i] = 0.0, 0, 0, 0.0
        traj[i] = []

    try:
        while agent.total_steps < max_steps:
            for t in range(T):
                actions, logp, values = agent.act_batch(obs)
                buf_obs[t], buf_act[t], buf_logp[t], buf_val[t] = obs, actions, logp, values
                for i, c in enumerate(conns):
                    c.send(("step", np.clip(actions[i], -1.0, 1.0).astype(np.float32) * cfg.action_scale))
                replies = [c.recv() for c in conns]
                for i, (next_obs, reward, terminated, truncated, info, q, again) in enumerate(replies):
                    agent.total_steps += 1
                    ep_ret[i] += reward
                    ep_len[i] += 1
                    ep_tips[i] = max(ep_tips[i], int(info.get("n_contact", 0)))
                    ep_lift[i] = max(ep_lift[i], info.get("clearance", 0.0))
                    traj[i].append((reward, q))
                    buf_rew[t, i] = reward * ppo.reward_scale
                    ended = terminated or truncated
                    abandon = restart[i] and not ended
                    buf_done[t, i] = float(ended or abandon)
                    # Cut off (time limit, restart) rather than truly over: keep the value of what
                    # would have followed.  The grasp's success is treated this way too, as in SAC.
                    cut = abandon or (truncated and not terminated) or \
                        (terminated and stage == "grasp" and info.get("success"))
                    if cut:
                        buf_rew[t, i] += cfg.gamma * agent.value(next_obs)[0]
                    obs[i] = next_obs

                    if abandon:
                        restart[i] = False
                        conns[i].send(("reset", setup))
                        obs[i], meta[i] = conns[i].recv()
                        clear(i)
                        continue
                    if not ended:
                        continue

                    # ── episode finished ──
                    restart[i] = False
                    agent.episode_count += 1
                    since_champ += 1
                    from_setup = bool(meta[i][0]) if meta[i] else False
                    succeeded = bool(info.get("success"))
                    result = info.get("fail_reason") or ("success" if succeeded else "timeout")
                    if not from_setup:
                        recent_ret.append(ep_ret[i])
                        recent_succ.append(succeeded)
                    log.write(episode=agent.episode_count, env_steps=agent.total_steps, length=int(ep_len[i]),
                              **{"return": round(float(ep_ret[i]), 2)}, success=int(succeeded), result=result,
                              from_best=int(from_setup), max_tips=int(ep_tips[i]),
                              lift_cm=round(100 * float(ep_lift[i]), 2))
                    rate = f"{100 * np.mean(recent_succ):3.0f}%" if recent_succ else "  -"
                    sps = (agent.total_steps - start_steps) / max(time.time() - t0, 1e-6)
                    print(f"[-] Ep {agent.episode_count:4d} | step {agent.total_steps:7,d} | "
                          f"len {ep_len[i]:4d} | return {ep_ret[i]:9.1f} | {result:12s} | "
                          f"max tips {ep_tips[i]} | off table {100 * ep_lift[i]:.1f}cm | "
                          f"success {rate} | {sps:.1f} steps/s", flush=True)

                    if share:
                        if champ is not None and since_champ >= cfg.best_patience:
                            champ = (False, champ[1] - max(cfg.best_margin, 0.05 * abs(champ[1])))
                            since_champ = 0
                        usable = (result not in ("sim_unstable", "sponge_fell", "dropped")
                                  and (ep_tips[i] > 0 or ep_ret[i] > 0))
                        if usable and (champ is None or (succeeded and not champ[0])
                                       or (succeeded == champ[0] and ep_ret[i] > champ[1]
                                           + max(cfg.best_margin, 0.05 * abs(champ[1])))):
                            champ, since_champ = (succeeded, float(ep_ret[i])), 0
                            qs = [meta[i][1]] + [step[1] for step in traj[i]]
                            peak = int(np.argmax([step[0] for step in traj[i]]))
                            path = np.array(qs[:max(0, peak - cfg.best_backoff_steps) + 1])
                            setup = (path, meta[i][2], meta[i][3])
                            restart = [j != i for j in range(n)]
                            print(f"  [>] New best episode (return {champ[1]:.1f}) - the others restart there",
                                  flush=True)

                    if not from_setup and len(recent_ret) == recent_ret.maxlen and np.mean(recent_ret) > best_avg:
                        best_avg = float(np.mean(recent_ret))
                        agent.best_return = best_avg
                        agent.save_checkpoint("best")
                    obs[i], meta[i] = again
                    clear(i)
                    if setup is not None:
                        conns[i].send(("setup", setup))

            stats = agent.update(buf_obs, buf_act, buf_logp, buf_val, buf_rew, buf_done, agent.value(obs))
            updates += 1
            print(f"[PPO] update {updates}: kl {stats['kl']:.4f} | value loss {stats['value_loss']:.3f} | "
                  f"std {stats['std']:.2f}", flush=True)
            agent.save_checkpoint("latest")
    except KeyboardInterrupt:
        print(f"\n[PPO:{stage}] Interrupted - saving.")
    finally:
        agent.save_checkpoint("latest")
        for c in conns:
            try:
                c.send(None)
            except (BrokenPipeError, OSError):
                pass
        for proc in procs:
            proc.join(timeout=5)
