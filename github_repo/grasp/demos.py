"""
demos.py — use recorded demonstrations to give the SAC agent a head start (used by train_grasp.py).

  load_demos : demonstrations go into their own buffer (always part of every training batch),
               and the observation normaliser is fitted to them and then frozen.
  pretrain   : the actor learns to imitate them, and the critics learn their value, before any
               new simulation.  During training an imitation term keeps the actor close to the
               demonstrations at first and fades out (see sac_agent.update).
"""
import numpy as np
import torch

from replay_buffer import ReplayBuffer


def load_demos(agent, cfg) -> int:
    data = np.load(cfg.demo_file)
    n = len(data['obs'])
    demos = ReplayBuffer(cfg.obs_dim, cfg.action_dim, n)
    for i in range(n):
        demos.add(data['obs'][i], data['executed'][i], data['reward'][i] * cfg.reward_scale,
                  data['next_obs'][i], data['done'][i])
    agent.demos = demos
    agent.demo_obs = data['obs']
    agent.demo_actions = data['intended']
    if agent.normalizer is not None:
        agent.normalizer.update(data['obs'])
        agent.normalizer.var = np.maximum(agent.normalizer.var, 1e-2)
    return n


def pretrain(agent, cfg, bc_steps: int, critic_steps: int) -> None:
    obs = torch.FloatTensor(agent.normalizer.normalise(agent.demo_obs)).to(agent.device)
    act = torch.FloatTensor(agent.demo_actions).to(agent.device)
    opt = torch.optim.Adam(agent.actor.parameters(), lr=1e-3)
    target_log_std = float(np.log(cfg.demo_action_std))
    for i in range(bc_steps):
        idx = torch.randint(0, len(obs), (cfg.batch_size,))
        mean, log_std = agent.actor(obs[idx])
        # mean action -> demonstrated action; spread -> a small exploration noise
        loss = ((torch.tanh(mean) - act[idx])[:, 1:] ** 2).mean() + 0.05 * ((log_std - target_log_std) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 1000 == 0 or i == bc_steps - 1:
            print(f"[DEMO] imitation step {i:5d}/{bc_steps}: loss {loss.item():.4f}", flush=True)

    # critics: learn the value of the demonstrated behaviour (actor untouched)
    real_buffer = agent.buffer
    agent.buffer = agent.demos
    for i in range(critic_steps):
        agent.update(update_actor=False)
    agent.buffer = real_buffer
    print(f"[DEMO] critics pre-trained for {critic_steps} steps", flush=True)
