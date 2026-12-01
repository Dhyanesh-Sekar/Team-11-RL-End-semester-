"""
episode_log.py — one CSV row per finished episode, the same columns for SAC and PPO, so that
training runs can be compared afterwards.  Resumed runs append to the same file.
"""
import csv
import os
import time

FIELDS = ("episode", "env_steps", "wall_time_s", "length", "return", "success", "result",
          "from_best", "max_tips", "lift_cm")


class EpisodeLog:
    def __init__(self, folder: str, name: str = "episodes.csv"):
        os.makedirs(folder, exist_ok=True)
        self.path = os.path.join(folder, name)
        self.t0 = time.time()
        if not os.path.exists(self.path):
            with open(self.path, "w", newline="") as fh:
                csv.writer(fh).writerow(FIELDS)

    def write(self, **row) -> None:
        row.setdefault("wall_time_s", round(time.time() - self.t0, 1))
        with open(self.path, "a", newline="") as fh:
            csv.writer(fh).writerow([row.get(f, "") for f in FIELDS])
