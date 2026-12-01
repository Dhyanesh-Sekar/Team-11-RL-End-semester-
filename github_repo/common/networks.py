"""
networks.py — Actor and Twin-Critic neural networks for SAC.

Actor  : Squashed-Gaussian stochastic policy (reparameterisation trick).
Critic : Two independent Q-networks; training uses the minimum to reduce
         overestimation bias (TD3 trick, standard in SAC).
"""

import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np

LOG_STD_MIN = -5.0
LOG_STD_MAX =  2.0


def check_checkpoint_dims(actor_state: dict, obs_dim: int, action_dim: int,
                          source: str = "checkpoint") -> None:
    """Raise a clear error if saved actor weights don't match the current dims."""
    ck_obs = actor_state['trunk.0.weight'].shape[1]
    ck_act = actor_state['mean_head.weight'].shape[0]
    if (ck_obs, ck_act) != (obs_dim, action_dim):
        raise ValueError(
            f"Incompatible {source}: saved model is obs_dim={ck_obs}, action_dim={ck_act} "
            f"but the current config is obs_dim={obs_dim}, action_dim={action_dim} "
            f"(the robot's joint set changed, e.g. CV_Armv1 18-DoF -> CV_Armv3 20-DoF). "
            f"Start a fresh run (use a new checkpoint_dir), or warm-start explicitly.")


# ──────────────────────────────────────────────────────────────────────────────
# Shared MLP backbone
# ──────────────────────────────────────────────────────────────────────────────

def build_mlp(in_dim: int, hidden_dims: list, out_dim: int) -> nn.Sequential:
    """Build a ReLU MLP with the given hidden layer sizes."""
    layers = []
    prev = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


# ──────────────────────────────────────────────────────────────────────────────
# Stochastic Actor  (Gaussian policy, squashed through tanh)
# ──────────────────────────────────────────────────────────────────────────────

class GaussianActor(nn.Module):
    """
    Outputs a squashed-Gaussian action distribution.

    Forward pass  → (mean, log_std)
    sample()      → (action, log_prob, deterministic_action)
        action is in [-action_scale, +action_scale] (physical units).
        log_prob includes the tanh-squashing Jacobian correction.
    """

    def __init__(self, obs_dim: int, action_dim: int,
                 hidden_dims: list, action_scale: float):
        super().__init__()
        self.action_scale = action_scale

        # Shared trunk
        prev = obs_dim
        trunk_layers = []
        for h in hidden_dims:
            trunk_layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.trunk = nn.Sequential(*trunk_layers)

        # Separate heads for mean and log-std
        self.mean_head    = nn.Linear(prev, action_dim)
        self.log_std_head = nn.Linear(prev, action_dim)

        # Orthogonal init — helps early-training stability
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        # Smaller gain on output heads for conservative initial actions
        nn.init.orthogonal_(self.mean_head.weight,    gain=0.01)
        nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)

    def forward(self, obs: torch.Tensor):
        x       = self.trunk(obs)
        mean    = self.mean_head(x)
        log_std = self.log_std_head(x).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, obs: torch.Tensor):
        """
        Returns
        -------
        action : (B, action_dim)  ∈ [-action_scale, +action_scale]
        log_pi : (B, 1)           log-probability of the sampled action
        mean_a : (B, action_dim)  deterministic action (for evaluation)
        """
        mean, log_std = self.forward(obs)
        std  = log_std.exp()
        dist = Normal(mean, std)
        x_t  = dist.rsample()                     # reparameterisation
        y_t  = torch.tanh(x_t)                    # squash to (-1, 1)
        action = y_t * self.action_scale

        # Log-prob with change-of-variables for tanh squashing
        # log π(a|s) = log π(x|s) − Σ log(1 − tanh²(x)) − log(scale)
        log_pi = dist.log_prob(x_t)
        log_pi -= torch.log(self.action_scale * (1.0 - y_t.pow(2)) + 1e-6)
        log_pi  = log_pi.sum(dim=-1, keepdim=True)   # (B, 1)

        mean_a = torch.tanh(mean) * self.action_scale
        return action, log_pi, mean_a

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        """Single-step action selection (no grad, no batch dim needed)."""
        if deterministic:
            mean, _ = self.forward(obs)
            return torch.tanh(mean) * self.action_scale
        action, _, _ = self.sample(obs)
        return action


# ──────────────────────────────────────────────────────────────────────────────
# Twin Critic  (two independent Q-networks)
# ──────────────────────────────────────────────────────────────────────────────

class TwinCritic(nn.Module):
    """
    Q1(s,a) and Q2(s,a) share the same architecture but have completely
    independent weights.  During updates we use min(Q1, Q2) as the
    Bellman target to counteract overestimation.
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: list):
        super().__init__()
        in_dim  = obs_dim + action_dim
        out_dim = 1

        self.q1 = build_mlp(in_dim, hidden_dims, out_dim)
        self.q2 = build_mlp(in_dim, hidden_dims, out_dim)

        # Init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(self, obs: torch.Tensor,
                action: torch.Tensor):
        """Returns Q1(s,a), Q2(s,a).  Shape: (B, 1) each."""
        x = torch.cat([obs, action], dim=-1)
        return self.q1(x), self.q2(x)

    def q_min(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(obs, action)
        return torch.min(q1, q2)