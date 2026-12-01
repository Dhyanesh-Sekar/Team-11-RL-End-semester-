"""
sac_agent.py — Soft Actor-Critic agent.

Implements:
  • Auto-tuned entropy temperature α
  • Twin-Q critics with delayed soft target updates
  • Off-policy updates drawing from a shared replay buffer
    (the buffer persists across ALL episodes — new episodes
     automatically benefit from every past transition)
  • Complete save / load for every component so training can
    be paused, resumed, or branched at any checkpoint
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from base_config import SACConfig
from networks import GaussianActor, TwinCritic, check_checkpoint_dims
from replay_buffer import ReplayBuffer, RunningNormalizer


class SACAgent:

    def __init__(self, config: SACConfig, device: str = 'auto'):
        self.cfg = config

        # ── Device ──────────────────────────────────────────────────────
        if device == 'auto':
            self.device = torch.device(
                'cuda' if torch.cuda.is_available() else 'cpu'
            )
        else:
            self.device = torch.device(device)
        print(f"[SAC] Device: {self.device}")

        # ── Networks ────────────────────────────────────────────────────
        self.actor = GaussianActor(
            config.obs_dim, config.action_dim,
            config.hidden_dims, config.action_scale,
        ).to(self.device)

        self.critic = TwinCritic(
            config.obs_dim, config.action_dim, config.hidden_dims,
        ).to(self.device)

        # Target critic: identical architecture, no gradient, soft-updated
        self.critic_target = TwinCritic(
            config.obs_dim, config.action_dim, config.hidden_dims,
        ).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        # ── Entropy temperature α (auto-tuned) ──────────────────────────
        # Stored as log_α so it stays positive after unconstrained SGD.
        self.log_alpha = torch.tensor(
            np.log(config.alpha_init), dtype=torch.float32,
            device=self.device, requires_grad=True,
        )
        self.alpha          = self.log_alpha.exp().item()
        self.target_entropy = config.target_entropy   # ≈ −dim(A)

        # ── Optimisers ──────────────────────────────────────────────────
        self.actor_opt  = optim.Adam(self.actor.parameters(),  lr=config.lr_actor)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=config.lr_critic)
        self.alpha_opt  = optim.Adam([self.log_alpha],          lr=config.lr_alpha)

        # ── Replay buffer — shared across all episodes ───────────────────
        # Transitions added in episode N are still sampled in episode N+k.
        self.buffer = ReplayBuffer(
            config.obs_dim, config.action_dim, config.buffer_size,
        )

        # ── Observation normaliser ───────────────────────────────────────
        self.normalizer = RunningNormalizer(
            config.obs_dim, clip=config.norm_clip,
            eps=getattr(config, 'norm_eps', 1e-8),
        ) if config.normalize_obs else None

        # ── Training bookkeeping ─────────────────────────────────────────
        self.total_steps   = 0
        self.episode_count = 0
        self.best_return   = -np.inf
        self.curriculum_phase = 1

    # ═══════════════════════════════════════════════════════════════════
    # Action selection
    # ═══════════════════════════════════════════════════════════════════

    @torch.no_grad()
    def select_action(self, obs: np.ndarray,
                      deterministic: bool = False) -> np.ndarray:
        """
        Choose an action for a single environment step.
        obs is expected to be raw (un-normalised); normalisation is
        applied internally if enabled.
        """
        if self.normalizer is not None:
            obs = self.normalizer.normalise(obs)

        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        action = self.actor.act(obs_t, deterministic=deterministic)
        return action.cpu().numpy().squeeze(0)

    # ═══════════════════════════════════════════════════════════════════
    # SAC update  (one mini-batch gradient step)
    # ═══════════════════════════════════════════════════════════════════

    def update(self, update_actor: bool = True) -> dict:
        """
        Sample one mini-batch from the replay buffer and perform:
          1. Critic loss minimisation (Bellman backup)
          2. Actor loss minimisation (entropy-regularised policy gradient)
          3. α update (to maintain target entropy)
          4. Soft target-critic update (Polyak averaging)

        Returns a dict of scalar metrics for logging.
        """
        if not self.buffer.is_ready(self.cfg.batch_size):
            return {}

        # Optionally draw part of the batch from an 'elite' buffer of the best episodes.
        elite = getattr(self, 'elite', None)
        k = int(getattr(self.cfg, 'elite_fraction', 0.0) * self.cfg.batch_size)
        if elite is None or k == 0 or not elite.is_ready(k):
            k = 0
        # ... and part from recorded demonstrations, if any
        demos = getattr(self, 'demos', None)
        m = int(getattr(self.cfg, 'demo_fraction', 0.0) * self.cfg.batch_size)
        if demos is None or demos is self.buffer or not demos.is_ready(m):
            m = 0
        batch = self.buffer.sample(self.cfg.batch_size - k - m)
        for source, count in ((elite, k), (demos, m)):
            if count:
                extra = source.sample(count)
                batch = {key: np.concatenate([batch[key], extra[key]]) for key in batch}

        # Move to device
        obs      = self._to_tensor(batch['obs'])
        actions  = self._to_tensor(batch['actions'])
        rewards  = self._to_tensor(batch['rewards'])
        next_obs = self._to_tensor(batch['next_obs'])
        dones    = self._to_tensor(batch['dones'])

        # Normalise if enabled
        if self.normalizer is not None:
            obs      = self._normalise_batch(batch['obs'])
            next_obs = self._normalise_batch(batch['next_obs'])

        # ── 1. Critic update ──────────────────────────────────────────
        with torch.no_grad():
            next_a, next_log_pi, _ = self.actor.sample(next_obs)
            q1_tgt, q2_tgt         = self.critic_target(next_obs, next_a)
            q_next                 = torch.min(q1_tgt, q2_tgt)
            target_q = (
                rewards + (1.0 - dones) * self.cfg.gamma *
                (q_next - self.alpha * next_log_pi)
            )

        q1, q2      = self.critic(obs, actions)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        if not update_actor:
            # Critic-only warm-up (actor and alpha untouched; targets still track the critic).
            self._polyak_update()
            return {'loss/critic': critic_loss.item()}

        # ── 2. Actor update ───────────────────────────────────────────
        new_a, log_pi, _ = self.actor.sample(obs)
        q_min            = self.critic.q_min(obs, new_a)
        actor_loss       = (self.alpha * log_pi - q_min).mean()
        if getattr(self, 'demos', None) is not None:
            # stay close to the demonstrations at first; the pull fades as training goes on.
            # The SAC term is scaled by |Q| so the imitation term keeps a meaningful size.
            actor_loss = actor_loss / (q_min.abs().mean().detach() + 1.0)
            idx = np.random.randint(0, len(self.demo_obs), self.cfg.batch_size // 2)
            d_obs = self._normalise_batch(self.demo_obs[idx])
            d_act = self._to_tensor(self.demo_actions[idx])
            mean, _ = self.actor(d_obs)
            fade = max(0.0, 1.0 - self.total_steps / self.cfg.bc_fade_steps)
            weight = self.cfg.bc_weight_end + (self.cfg.bc_weight - self.cfg.bc_weight_end) * fade
            actor_loss = actor_loss + weight * ((torch.tanh(mean) - d_act)[:, 1:] ** 2).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # ── 3. α (temperature) update ─────────────────────────────────
        alpha_loss = -(
            self.log_alpha.exp() *
            (log_pi.detach() + self.target_entropy)
        ).mean()

        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        self.alpha = self.log_alpha.exp().item()

        # ── 4. Soft-update target critic ─────────────────────────────
        self._polyak_update()

        return {
            'loss/critic':      critic_loss.item(),
            'loss/actor':       actor_loss.item(),
            'loss/alpha':       alpha_loss.item(),
            'train/alpha':      self.alpha,
            'train/q_mean':     q_min.mean().item(),
            'train/entropy':    -log_pi.mean().item(),
        }

    # ═══════════════════════════════════════════════════════════════════
    # Save / Load  (complete state — nothing is left behind)
    # ═══════════════════════════════════════════════════════════════════

    def save_checkpoint(self, tag: str = 'latest',
                        save_buffer: bool = True) -> None:
        """
        Persist the full training state under checkpoints/<tag>.

        Files written
        -------------
        checkpoint_<tag>.pt   — networks, optimisers, α, counters
        buffer_<tag>.pkl      — replay buffer   (if save_buffer=True)
        normaliser_<tag>.npz  — obs normaliser  (if normalize_obs=True)

        Loading ANY of these three together resumes training as if it
        had never stopped, with full access to all past transitions.
        """
        os.makedirs(self.cfg.checkpoint_dir, exist_ok=True)
        pt_path = os.path.join(
            self.cfg.checkpoint_dir, f'checkpoint_{tag}.pt'
        )

        torch.save({
            # Network weights
            'actor':          self.actor.state_dict(),
            'critic':         self.critic.state_dict(),
            'critic_target':  self.critic_target.state_dict(),
            # Optimiser states (includes momentum / Adam moments)
            'opt_actor':      self.actor_opt.state_dict(),
            'opt_critic':     self.critic_opt.state_dict(),
            'opt_alpha':      self.alpha_opt.state_dict(),
            # Temperature
            'log_alpha':      self.log_alpha.detach().cpu(),
            'alpha':          self.alpha,
            # Training counters & progress
            'total_steps':    self.total_steps,
            'episode_count':  self.episode_count,
            'best_return':    self.best_return,
            'curriculum_phase': self.curriculum_phase,
        }, pt_path)
        print(f"[SAC] Checkpoint → {pt_path}")

        # Replay buffer
        if save_buffer and self.cfg.save_buffer:
            buf_path = os.path.join(
                self.cfg.checkpoint_dir, f'buffer_{tag}.pkl'
            )
            self.buffer.save(buf_path)

        # Observation normaliser
        if self.normalizer is not None:
            norm_path = os.path.join(
                self.cfg.checkpoint_dir, f'normaliser_{tag}'
            )
            self.normalizer.save(norm_path)

    def load_checkpoint(self, tag: str = 'latest',
                        load_buffer: bool = True) -> bool:
        """
        Restore the full training state.

        Returns True on success, False if no checkpoint is found
        (in which case training starts from scratch).

        The replay buffer is loaded by default so that the first
        update of the resumed run draws on all previously collected
        transitions — no warm-up period needed.
        """
        pt_path = os.path.join(
            self.cfg.checkpoint_dir, f'checkpoint_{tag}.pt'
        )
        if not os.path.exists(pt_path):
            print(f"[SAC] No checkpoint at '{pt_path}'. Starting fresh.")
            return False

        ckpt = torch.load(pt_path, map_location=self.device)
        check_checkpoint_dims(ckpt['actor'], self.cfg.obs_dim,
                              self.cfg.action_dim, source=f"checkpoint '{pt_path}'")

        self.actor.load_state_dict(ckpt['actor'])
        self.critic.load_state_dict(ckpt['critic'])
        self.critic_target.load_state_dict(ckpt['critic_target'])
        self.actor_opt.load_state_dict(ckpt['opt_actor'])
        self.critic_opt.load_state_dict(ckpt['opt_critic'])
        self.alpha_opt.load_state_dict(ckpt['opt_alpha'])

        self.log_alpha = ckpt['log_alpha'].to(self.device).requires_grad_(True)
        # Re-register the loaded log_alpha with the optimiser
        self.alpha_opt = optim.Adam([self.log_alpha], lr=self.cfg.lr_alpha)
        self.alpha_opt.load_state_dict(ckpt['opt_alpha'])

        self.alpha         = ckpt['alpha']
        self.total_steps   = ckpt['total_steps']
        self.episode_count = ckpt['episode_count']
        self.best_return   = ckpt['best_return']
        self.curriculum_phase = ckpt.get('curriculum_phase', 1)

        print(
            f"[SAC] Loaded '{tag}' checkpoint  "
            f"(ep={self.episode_count}, steps={self.total_steps:,}, phase={self.curriculum_phase})"
        )

        # Replay buffer
        if load_buffer:
            buf_path = os.path.join(
                self.cfg.checkpoint_dir, f'buffer_{tag}.pkl'
            )
            if os.path.exists(buf_path):
                self.buffer.load(buf_path)
            else:
                print(f"[SAC] No buffer file found at '{buf_path}'. "
                      "Buffer starts empty.")

        # Observation normaliser
        if self.normalizer is not None:
            norm_path = os.path.join(
                self.cfg.checkpoint_dir, f'normaliser_{tag}.npz'
            )
            if os.path.exists(norm_path):
                self.normalizer.load(norm_path)

        return True

    def mark_best(self) -> None:
        """
        Call this whenever you decide the current policy is worth
        preserving.  Saves a snapshot tagged 'best' (no buffer
        included to keep the file small).

        You can also call this from outside the training loop, e.g.:
            agent.mark_best()
        or trigger it from the keyboard inside train_approach.py (press 'b').
        """
        self.save_checkpoint(tag='best', save_buffer=False)
        print(f"[SAC] ★ Best-model snapshot saved  "
              f"(ep={self.episode_count}, steps={self.total_steps:,})")

    # ═══════════════════════════════════════════════════════════════════
    # Internal helpers
    # ═══════════════════════════════════════════════════════════════════

    def _to_tensor(self, x: np.ndarray) -> torch.Tensor:
        return torch.FloatTensor(x).to(self.device)

    def _normalise_batch(self, x: np.ndarray) -> torch.Tensor:
        return self._to_tensor(self.normalizer.normalise(x))

    def _polyak_update(self) -> None:
        tau = self.cfg.tau
        with torch.no_grad():
            for p, p_tgt in zip(
                self.critic.parameters(),
                self.critic_target.parameters(),
            ):
                p_tgt.data.mul_(1.0 - tau).add_(tau * p.data)