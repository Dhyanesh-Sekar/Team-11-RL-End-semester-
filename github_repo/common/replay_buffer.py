"""
replay_buffer.py — Circular replay buffer + online observation normaliser.

Key design point
----------------
The buffer is **shared across all episodes**.  Transitions collected in
episode 1 remain available when training in episode 100 (up to the
buffer capacity).  This is the core off-policy property of SAC that
makes each new episode learn from the entire history of experience.

Save / Load
-----------
Call buffer.save(path) / buffer.load(path) to persist all transitions to
disk so that training can resume exactly where it left off — the new run
will immediately have access to thousands of previously collected
transitions and will not need to re-explore from scratch.
"""

import os
import pickle
import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Replay Buffer
# ──────────────────────────────────────────────────────────────────────────────

class ReplayBuffer:
    """
    Circular (ring) buffer storing (obs, action, reward, next_obs, done)
    tuples.  When capacity is exceeded the oldest transitions are
    overwritten — the buffer always holds the most recent `max_size`
    experiences.
    """

    def __init__(self, obs_dim: int, action_dim: int,
                 max_size: int = 1_000_000):
        self.obs_dim    = obs_dim
        self.action_dim = action_dim
        self.max_size   = max_size

        self._obs      = np.zeros((max_size, obs_dim),    dtype=np.float32)
        self._next_obs = np.zeros((max_size, obs_dim),    dtype=np.float32)
        self._actions  = np.zeros((max_size, action_dim), dtype=np.float32)
        self._rewards  = np.zeros((max_size, 1),          dtype=np.float32)
        self._dones    = np.zeros((max_size, 1),          dtype=np.float32)

        self._ptr  = 0   # next write position
        self._size = 0   # number of valid entries

    # ------------------------------------------------------------------ #
    #  Write
    # ------------------------------------------------------------------ #

    def add(self, obs: np.ndarray, action: np.ndarray,
            reward: float, next_obs: np.ndarray, done: bool) -> None:
        self._obs[self._ptr]      = obs
        self._actions[self._ptr]  = action
        self._rewards[self._ptr]  = reward
        self._next_obs[self._ptr] = next_obs
        self._dones[self._ptr]    = float(done)

        self._ptr  = (self._ptr + 1) % self.max_size
        self._size = min(self._size + 1, self.max_size)

    # ------------------------------------------------------------------ #
    #  Read
    # ------------------------------------------------------------------ #

    def sample(self, batch_size: int) -> dict:
        """Uniformly sample a mini-batch from ALL stored transitions."""
        if self._size < batch_size:
            raise RuntimeError(
                f"Buffer has {self._size} transitions, "
                f"but batch_size={batch_size} was requested."
            )
        idx = np.random.randint(0, self._size, size=batch_size)
        return {
            'obs':      self._obs[idx],
            'actions':  self._actions[idx],
            'rewards':  self._rewards[idx],
            'next_obs': self._next_obs[idx],
            'dones':    self._dones[idx],
        }

    # ------------------------------------------------------------------ #
    #  Persistence  — save / load
    # ------------------------------------------------------------------ #

    def save(self, path: str) -> None:
        """
        Serialise the buffer to disk.

        Only the 'live' slice (first self._size rows) is stored, so the
        file size grows with the number of transitions, not max_size.
        """
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        payload = {
            'obs':      self._obs[:self._size],
            'next_obs': self._next_obs[:self._size],
            'actions':  self._actions[:self._size],
            'rewards':  self._rewards[:self._size],
            'dones':    self._dones[:self._size],
            'ptr':      self._ptr,
            'size':     self._size,
            'obs_dim':  self.obs_dim,
            'act_dim':  self.action_dim,
        }
        with open(path, 'wb') as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        mb = os.path.getsize(path) / 1024 ** 2
        print(f"[Buffer] Saved  {self._size:>8,} transitions → {path}  "
              f"({mb:.1f} MB)")

    def load(self, path: str) -> None:
        """
        Deserialise and restore the buffer from disk.

        All previously collected transitions are immediately available for
        mini-batch sampling in the new training run.
        """
        with open(path, 'rb') as f:
            d = pickle.load(f)

        if (d['obs_dim'], d['act_dim']) != (self.obs_dim, self.action_dim):
            raise ValueError(
                f"Incompatible replay buffer '{path}': saved obs_dim={d['obs_dim']}, "
                f"action_dim={d['act_dim']} vs current obs_dim={self.obs_dim}, "
                f"action_dim={self.action_dim}. Start with an empty buffer.")

        n = d['size']
        if n > self.max_size:
            print(f"[Buffer] Saved buffer ({n}) > max_size ({self.max_size})."
                  " Loading most recent max_size transitions.")
            n = self.max_size

        self._obs[:n]      = d['obs'][-n:]
        self._next_obs[:n] = d['next_obs'][-n:]
        self._actions[:n]  = d['actions'][-n:]
        self._rewards[:n]  = d['rewards'][-n:]
        self._dones[:n]    = d['dones'][-n:]
        self._ptr          = d['ptr'] % self.max_size
        self._size         = n
        print(f"[Buffer] Loaded {self._size:>8,} transitions <- {path}")

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        return self._size

    def is_ready(self, batch_size: int) -> bool:
        return self._size >= batch_size


# ──────────────────────────────────────────────────────────────────────────────
# Online Running Normaliser  (Welford's algorithm)
# ──────────────────────────────────────────────────────────────────────────────

class RunningNormalizer:
    """
    Maintains a running mean and variance of observations using
    Welford's online algorithm — no need to store all past observations.

    Normalised observations: z = clip( (x − μ) / (σ + ε), ±clip_val )

    This is important for 116-dimensional observations because different
    components (joint torques vs. boolean flags) live on very different
    scales; normalisation ensures the critic loss is not dominated by
    large-magnitude inputs.
    """

    def __init__(self, dim: int, clip: float = 10.0, eps: float = 1e-8):
        self.dim   = dim
        self.clip  = clip
        self.eps   = eps

        self.mean  = np.zeros(dim, dtype=np.float64)
        self.var   = np.ones(dim,  dtype=np.float64)
        self.count = 0

    def update(self, x: np.ndarray) -> None:
        """Update running statistics with a new observation (or batch)."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[np.newaxis, :]
        batch_n    = x.shape[0]
        batch_mean = x.mean(axis=0)
        batch_var  = x.var(axis=0)

        new_count  = self.count + batch_n
        delta      = batch_mean - self.mean
        new_mean   = self.mean + delta * batch_n / new_count
        m_a        = self.var   * self.count
        m_b        = batch_var  * batch_n
        new_var    = (m_a + m_b + delta ** 2 *
                      self.count * batch_n / new_count) / new_count

        self.mean  = new_mean
        self.var   = new_var
        self.count = new_count

    def normalise(self, x: np.ndarray) -> np.ndarray:
        """Return a clipped, normalised copy of x."""
        z = (x - self.mean) / (np.sqrt(self.var) + self.eps)
        return np.clip(z, -self.clip, self.clip).astype(np.float32)

    def save(self, path: str) -> None:
        np.savez(path, mean=self.mean, var=self.var, count=[self.count])

    def load(self, path: str) -> None:
        d = np.load(path)
        if d['mean'].shape != (self.dim,):
            raise ValueError(
                f"Incompatible normaliser '{path}': saved dim={d['mean'].shape[0]} "
                f"vs current obs_dim={self.dim}. Start with fresh statistics.")
        self.mean  = d['mean']
        self.var   = d['var']
        self.count = int(d['count'][0])
        print(f"[Normaliser] Loaded statistics (n={self.count:,}) <- {path}")