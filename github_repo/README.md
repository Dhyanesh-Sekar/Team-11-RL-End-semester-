# Grasping a soft sponge with a robot arm and hand: SAC vs PPO

A PyBullet reinforcement learning project. A robot arm with a five-finger hand (20 movable joints)
approaches a sponge on a table, grasps it and lifts it. SAC and PPO are compared on the same task.

## How it works

| Stage | Done by |
|---|---|
| Approach: move the palm over the sponge | learned policy (SAC or PPO) |
| Orient: move the arm to the grasp start pose | scripted rules |
| Grasp: close the fingers on the sponge | learned policy (SAC or PPO) |
| Lift: raise the elbow once three fingertips hold | scripted rules |

The sponge is modelled as small segments joined by stiff springs. The simulation also uses
practical aids: a grip-assist constraint and a braking rule as the hand hovers over the sponge.

## Setup

Developed on Windows 11 with Python 3.14.5, CPU only.

```
pip install -r requirements.txt
```

Run all commands from this folder.

## Watch the trained models

```
python master/run_hierarchical.py --episodes 10 --slow 2          # SAC: full chain
python ppo/master/run_hierarchical_ppo.py --episodes 10 --slow 2  # PPO: full chain

python approach/view_approach.py                                  # SAC approach only
python grasp/view_grasp.py --segmented --dir models/grasp_segmented   # SAC grasp only
python ppo/approach/view_approach_ppo.py                          # PPO approach only
python ppo/grasp/view_grasp_ppo.py                                # PPO grasp only
```

Add `--headless` to the chain or grasp viewers to print results without a window.

The SAC grasp-only viewer applies a newer elbow limit than the one the model was trained with,
so use the full chain to see the trained behaviour.

## Results

30 evaluation episodes each.

| Test | SAC | PPO |
|---|---|---|
| Approach success | 30/30 | 8/30 |
| Grasp (three or more fingertips) | 16/30 | 0/30 |
| Grasp and lift | 13/30 | 0/30 |
| Full chain success | 13/30 | 0/30 |

Read these with care:

- No hyperparameter tuning was performed.
- Rewards and environment were developed while working with SAC; PPO received them unchanged.
- The training budgets and step counts differ between the algorithms.
- Training runs vary: a second SAC grasp run with the same settings scored 0/30. The table uses
  the first SAC model, kept in `models/`.
- The approach reward pays for hovering, so a higher return does not mean a better approach policy.

## Train

Training takes a long time and overwrites files in `checkpoints/`.

```
python approach/train_approach.py          # SAC approach (opens a window; stop with Ctrl+C)
python approach/export_approach.py         # overwrites models/approach_policy.pt
python approach/record_end_poses.py        # overwrites the grasp start poses
python grasp/train_grasp_segmented.py      # SAC grasp, current elbow rules
python grasp/train_grasp_segmented_record.py   # SAC grasp, the rules used by the kept model

python ppo/approach/train_approach_ppo.py  # PPO approach
python ppo/grasp/train_grasp_ppo.py        # PPO grasp
```

PPO training writes to `checkpoints/ppo/`, replacing the trained PPO policies included here.
Copy them elsewhere first if you want to keep them. See [ppo/README.md](ppo/README.md).

## Layout

| Folder | Contents |
|---|---|
| `common/` | robot joint spec, base environment and config, SAC agent, networks, replay buffer |
| `approach/`, `grasp/` | the two learned stages |
| `master/` | the full chain with its scripted top level |
| `ppo/` | PPO agent, trainer and scripts, sharing the same environments |
| `assets/` | robot, table and sponge models |
| `models/` | trained SAC models and grasp start poses |
| `checkpoints/ppo/` | trained PPO models |
| `tests/` | setup check: `python tests/test_robot_setup.py` |
