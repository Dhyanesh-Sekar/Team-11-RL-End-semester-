"""
ppo_agent.py — Proximal Policy Optimisation (clipped objective, GAE).

Interface mirrors the SAC agent where the rest of the project needs it:
    select_action(obs, deterministic) -> action in [-1, 1]
    save_checkpoint(tag) / load_checkpoint(tag)
Observations are normalised with the same RunningNormalizer the SAC code uses.
"""
import os

import numpy as np
import torch
import torch.nn as nn

from networks import build_mlp
from replay_buffer import RunningNormalizer


class PPOAgent:
    def __init__(self, cfg, ppo, active_mask):
        """cfg: the stage config (SACConfig family); ppo: PPOSettings; active_mask: driven joints."""
        self.cfg, self.ppo = cfg, ppo
        self.actor = build_mlp(cfg.obs_dim, cfg.hidden_dims, cfg.action_dim)
        self.critic = build_mlp(cfg.obs_dim, cfg.hidden_dims, 1)
        for net, last_gain in ((self.actor, 0.01), (self.critic, 1.0)):
            layers = [m for m in net if isinstance(m, nn.Linear)]
            for m in layers:
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2) if m is not layers[-1] else last_gain)
                nn.init.zeros_(m.bias)
        self.log_std = nn.Parameter(torch.full((cfg.action_dim,), float(ppo.log_std_init)))
        self.mask = torch.tensor(np.asarray(active_mask, np.float32))
        self.params = list(self.actor.parameters()) + list(self.critic.parameters()) + [self.log_std]
        self.opt = torch.optim.Adam(self.params, lr=ppo.lr, eps=1e-5)
        self.normalizer = RunningNormalizer(cfg.obs_dim, clip=cfg.norm_clip, eps=1e-2)
        self.total_steps, self.episode_count, self.best_return = 0, 0, -np.inf

    # ── acting ──────────────────────────────────────────────────────────
    def _norm(self, obs):
        return torch.as_tensor(self.normalizer.normalise(obs), dtype=torch.float32)

    def _dist(self, x):
        return torch.distributions.Normal(torch.tanh(self.actor(x)), self.log_std.clamp(-3.0, 0.5).exp())

    @torch.no_grad()
    def act_batch(self, obs: np.ndarray):
        """For collection: (raw sampled actions, their log-probabilities, values)."""
        x = self._norm(obs)
        dist = self._dist(x)
        action = dist.sample()
        logp = (dist.log_prob(action) * self.mask).sum(-1)
        return action.numpy(), logp.numpy(), self.critic(x).squeeze(-1).numpy()

    @torch.no_grad()
    def value(self, obs: np.ndarray) -> np.ndarray:
        return self.critic(self._norm(np.atleast_2d(obs))).squeeze(-1).numpy()

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        dist = self._dist(self._norm(obs))
        action = dist.mean if deterministic else dist.sample()
        return np.clip(action.numpy(), -1.0, 1.0).astype(np.float32)

    # ── learning ────────────────────────────────────────────────────────
    def update(self, obs, actions, logp, values, rewards, dones, last_values) -> dict:
        """One PPO update from a rollout shaped (steps, envs, ...).  rewards must already include
        the bootstrapped value where an episode was cut off rather than truly ended."""
        ppo, gamma = self.ppo, self.cfg.gamma
        steps, envs = rewards.shape
        adv = np.zeros((steps, envs), np.float32)
        running = np.zeros(envs, np.float32)
        for t in range(steps - 1, -1, -1):
            nonterminal = 1.0 - dones[t]
            next_value = last_values if t == steps - 1 else values[t + 1]
            delta = rewards[t] + gamma * next_value * nonterminal - values[t]
            running = delta + gamma * ppo.gae_lambda * nonterminal * running
            adv[t] = running
        returns = adv + values

        x = self._norm(obs.reshape(steps * envs, -1))
        a = torch.as_tensor(actions.reshape(steps * envs, -1))
        old_logp = torch.as_tensor(logp.reshape(-1))
        adv_t = torch.as_tensor(adv.reshape(-1))
        ret_t = torch.as_tensor(returns.reshape(-1))
        n, kl, v_loss = len(ret_t), 0.0, 0.0
        for _ in range(ppo.epochs):
            for idx in torch.randperm(n).split(ppo.minibatch):
                dist = self._dist(x[idx])
                new_logp = (dist.log_prob(a[idx]) * self.mask).sum(-1)
                ratio = torch.exp(new_logp - old_logp[idx])
                g = adv_t[idx]
                g = (g - g.mean()) / (g.std() + 1e-8)
                pi_loss = -torch.min(ratio * g, ratio.clamp(1 - ppo.clip, 1 + ppo.clip) * g).mean()
                value_loss = ((self.critic(x[idx]).squeeze(-1) - ret_t[idx]) ** 2).mean()
                entropy = (dist.entropy() * self.mask).sum(-1).mean()
                loss = pi_loss + ppo.value_coef * value_loss - ppo.entropy_coef * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, ppo.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl = float(((ratio - 1) - (new_logp - old_logp[idx])).mean())
                    v_loss = float(value_loss)
            if kl > ppo.target_kl:                      # the policy has moved far enough
                break
        self.normalizer.update(obs.reshape(steps * envs, -1))   # for the NEXT rollout
        return {"kl": kl, "value_loss": v_loss, "std": float(self.log_std.detach().exp().mean())}

    # ── save / load ─────────────────────────────────────────────────────
    def save_checkpoint(self, tag: str = "latest") -> None:
        os.makedirs(self.cfg.checkpoint_dir, exist_ok=True)
        path = os.path.join(self.cfg.checkpoint_dir, f"ppo_{tag}.pt")
        torch.save({
            "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
            "log_std": self.log_std.detach(), "opt": self.opt.state_dict(),
            "norm_mean": self.normalizer.mean, "norm_var": self.normalizer.var,
            "norm_count": self.normalizer.count, "total_steps": self.total_steps,
            "episode_count": self.episode_count, "best_return": self.best_return,
        }, path)
        print(f"[PPO] Checkpoint -> {path}")

    def load_checkpoint(self, tag: str = "latest") -> bool:
        path = os.path.join(self.cfg.checkpoint_dir, f"ppo_{tag}.pt")
        if not os.path.exists(path):
            print(f"[PPO] No checkpoint at '{path}'.")
            return False
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.actor.load_state_dict(ck["actor"])
        self.critic.load_state_dict(ck["critic"])
        with torch.no_grad():
            self.log_std.copy_(ck["log_std"])
        self.opt.load_state_dict(ck["opt"])
        self.normalizer.mean, self.normalizer.var = ck["norm_mean"], ck["norm_var"]
        self.normalizer.count = ck["norm_count"]
        self.total_steps, self.episode_count = ck["total_steps"], ck["episode_count"]
        self.best_return = ck["best_return"]
        print(f"[PPO] Loaded '{tag}' (ep={self.episode_count}, steps={self.total_steps:,})")
        return True
