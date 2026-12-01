# PPO setup (for comparison with SAC)

Same environments, rewards, observations, action scaling, joint limits and network sizes as the
SAC code; only the learning algorithm differs.  The environment code is shared, not copied.

## Layout

| PPO | SAC counterpart |
|---|---|
| `ppo/common/` (agent, settings, trainer) | `common/sac_agent.py` |
| `ppo/approach/` | `approach/` |
| `ppo/grasp/` | `grasp/` (segmented sponge) |
| `ppo/master/` | `master/` |
| `checkpoints/ppo/`, `models/ppo/` | `checkpoints/`, `models/` |

## Commands (from the project folder)

```
python ppo/approach/train_approach_ppo.py
python ppo/approach/view_approach_ppo.py
python ppo/grasp/train_grasp_ppo.py                 # does not need the PPO approach
python ppo/grasp/view_grasp_ppo.py
python ppo/master/run_hierarchical_ppo.py --headless --episodes 10
python master/run_hierarchical.py --headless --episodes 10      # the SAC counterpart
```

Full PPO pipeline (grasp starting where the PPO approach ends):
train approach, then `python ppo/approach/record_end_poses_ppo.py`, then train, view and run with
`--own-poses` on the grasp scripts.

Keep a PPO grasp model by copying `ppo_best.pt` into `models/ppo/grasp_segmented/`.

## The chain (identical for SAC and PPO)

| Stage | Who does it |
|---|---|
| Approach | that algorithm's approach policy |
| Orient | top-level rules: move the arm to the episode's grasp start pose |
| Grasp | that algorithm's grasp policy |
| Lift | top-level rules: raise the elbow once three fingertips hold |

Episode N uses the same start pose in both chains (from `models/approach_end_poses.npz`), and both
grasp policies are trained from those poses, so do not use `--own-poses` for this comparison.
The top level is rule-based (not learned), and the same rules serve both.

## What to report as differences

| | SAC | PPO |
|---|---|---|
| Replay | replay buffer, plus extra replay of best episodes (grasp) | on-policy, none |
| Restart from best episode (grasp) | yes | yes |
| Observation normalisation | approach: none; grasp: running | running, both stages |
| Joints in the policy loss | all 20 | only the driven ones |
| Parallel simulators | approach: 1; grasp: 6, asynchronous | 6, synchronous |
| 'best' checkpoint | approach: best single episode; grasp: best 10-episode average | best 10-episode average |
| Learner's reward scaling | approach: x1; grasp: x0.1 | approach: x0.01; grasp: x0.1 |
| Approach, time limit reached | treated as a true end | value of the next state is added |
| Approach, episodes under 100 steps | left out of the replay buffer | used |

* The kept SAC grasp model was trained **before** the elbow anti-wind-up and elbow-raise reward.
  PPO uses the same old rules by default.  Use `--new-elbow` only if SAC is retrained with them too.
* The kept SAC grasp model is from 74,273 environment steps.  Compare at equal step counts, and
  report wall-clock time separately.
* One training run per algorithm is not enough to rank them; use several seeds if time allows.

## Training logs

Every run writes `episodes.csv` in its checkpoint folder (same columns for both algorithms).
SAC runs made before this logging was added have no CSV.
