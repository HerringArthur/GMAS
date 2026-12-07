"""Success metrics over complete sampling groups, before dynamic filtering."""

import numpy as np


class UnfilteredSamplingMetrics:
    """Accumulate every sampling round without retaining trajectories.

    Collector inputs are interleaved: each consecutive k trajectories belong
    to one question. Count generated groups even if none of their trajectories
    are retained for training.
    Success flags come from the environment evaluator, not shaped rewards.
    """

    def __init__(self, k: int):
        if k < 1:
            raise ValueError("Unfiltered sampling metrics require k >= 1")
        self.k = k
        self.groups = 0
        self.successes = 0
        self.passed_groups = 0
        self.sampling_rounds = 0

    def update(self, success_flags):
        flags = np.asarray(success_flags)
        if flags.ndim != 1 or flags.size % self.k:
            raise ValueError("Expected one success flag per trajectory in complete k-sample groups")
        if not np.isin(flags, [0, 1]).all():
            raise ValueError("Success flags must be binary")
        grouped = flags.reshape(-1, self.k)
        self.groups += len(grouped)
        self.successes += int(flags.sum())
        self.passed_groups += int(grouped.any(axis=1).sum())
        self.sampling_rounds += 1

    def compute(self):
        prefix = "episode/unfiltered"
        metrics = {
            f"{prefix}/groups": self.groups,
            f"{prefix}/trajectories": self.groups * self.k,
            f"{prefix}/sampling_rounds": self.sampling_rounds,
        }
        metrics[f"{prefix}/all_wrong_groups"] = self.groups - self.passed_groups
        if self.groups:
            metrics[f"{prefix}/all_wrong_fraction"] = (self.groups - self.passed_groups) / self.groups
            metrics[f"{prefix}/avg@{self.k}"] = self.successes / (self.groups * self.k)
            metrics[f"{prefix}/pass@{self.k}"] = self.passed_groups / self.groups
        return metrics
