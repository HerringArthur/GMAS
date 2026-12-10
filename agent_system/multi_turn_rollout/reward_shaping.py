# Copyright 2025 Nanyang Technological University (NTU), Singapore
# Copyright 2025 verl-agent (GiGPO) Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Router episode costs and configuration for offline candidate attribution.

Router outcomes include wrong-answer, decision-count and final termination
costs. Workers start from the raw terminal outcome and receive their own local
candidate penalties in the collector. Format penalties are applied once by the
trainer. Missing settings leave shaping disabled for other orchestras.
"""

from typing import Any, Optional, Sequence
import math

import numpy as np

ROUTER_AGENT = "Router Agent"
FINISH_REASON = "finish"


def router_decision_counts(
    total_batch_list: Sequence[Sequence[dict]],
    router_agent_id: str = ROUTER_AGENT,
) -> np.ndarray:
    """Count active Router decisions in each collected trajectory.

    ``total_batch_list[i]`` holds only the rows that were active for sample
    ``i``, so the count is the number of decisions that sample actually paid
    for.
    """
    counts = np.zeros(len(total_batch_list), dtype=np.float32)
    for index, rows in enumerate(total_batch_list):
        counts[index] = sum(
            1
            for row in rows
            if bool(row.get("active_masks", True))
            and str(row.get("agent_id", "")) == router_agent_id
        )
    return counts


def truncation_flags(
    total_batch_list: Sequence[Sequence[dict]],
) -> np.ndarray:
    """Mark trajectories that ended without an explicit ``finish``.

    The collector labels only a sample's last call with a return reason, and
    ``finish`` there means the Router submitted its candidate.  ``loop_limit``
    means the collaboration budget ran out and the candidate was submitted on
    the sample's behalf.  A trajectory that carries no reason at all belongs to
    another scene, so it is left unflagged rather than penalised.
    """
    flags = np.zeros(len(total_batch_list), dtype=np.float32)
    for index, rows in enumerate(total_batch_list):
        reason: Optional[str] = None
        for row in reversed(rows):
            candidate = str(row.get("return_reason", "") or "")
            if candidate:
                reason = candidate
                break
        if reason is not None and reason != FINISH_REASON:
            flags[index] = 1.0
    return flags


def shape_episode_rewards(
    episode_rewards: Sequence[float],
    decision_counts: Sequence[float],
    truncation_flags: Sequence[float],
    decision_cost: float = 0.0,
    truncation_penalty: float = 0.0,
    wrong_answer_penalty: float = 0.0,
) -> np.ndarray:
    """Subtract the shaping terms from each trajectory's total reward.

    ``wrong_answer_penalty`` charges a trajectory whose final answer did not
    score 1, including trajectories that never submitted an answer.
    ``decision_cost`` prices every Router decision, which makes a redundant
    ``verify`` loop cost something and makes an early submission cheaper than
    one that burns the round budget.  ``truncation_penalty`` applies once to a
    trajectory that never finishes.  With all three at zero the rewards are
    returned unchanged.
    """
    rewards = np.asarray(episode_rewards, dtype=np.float32).copy()
    if not decision_cost and not truncation_penalty and not wrong_answer_penalty:
        return rewards
    decisions = np.asarray(decision_counts, dtype=np.float32)
    truncated = np.asarray(truncation_flags, dtype=np.float32)
    if decisions.shape != rewards.shape or truncated.shape != rewards.shape:
        raise ValueError(
            "reward shaping expects matching lengths, got "
            f"{rewards.shape}, {decisions.shape} and {truncated.shape}."
        )
    if wrong_answer_penalty:
        wrong = (rewards != 1.0).astype(np.float32)
    else:
        wrong = np.zeros_like(rewards)
    return (
        rewards
        - float(wrong_answer_penalty) * wrong
        - float(decision_cost) * decisions
        - float(truncation_penalty) * truncated
    )


def shaped_reward_for_row(agent_id: Any, shaped_reward: float, raw_reward: float) -> float:
    """Return the reward a response row should carry.

    The termination shaping is a Router-only signal: Router rows receive the
    shaped value; Worker rows start from the raw reward before their own local
    penalties are subtracted by the caller.
    """
    return float(shaped_reward) if str(agent_id) == ROUTER_AGENT else float(raw_reward)


def _read(node: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a mapping node or an attribute node, whichever it is."""
    if node is None:
        return default
    try:
        if key in node:
            return node.get(key, default)
    except TypeError:
        pass
    return getattr(node, key, default)


def read_shaping_settings(config: Any) -> tuple:
    """Return ``(decision_cost, truncation_penalty, wrong_answer_penalty)``.

    All three terms are read from ``env.reward_shaping``. Missing keys default to
    zero so an unconfigured run is unchanged.
    """
    shaping = _read(_read(config, "env"), "reward_shaping")
    if shaping is None:
        return 0.0, 0.0, 0.0
    return (
        float(_read(shaping, "decision_cost", 0.0) or 0.0),
        float(_read(shaping, "truncation_penalty", 0.0) or 0.0),
        float(_read(shaping, "wrong_answer_penalty", 0.0) or 0.0),
    )


def read_candidate_credit_settings(config: Any) -> tuple:
    """Read the explicit opt-in for offline candidate scoring and Worker penalties."""
    shaping = _read(_read(config, "env"), "reward_shaping")
    settings = _read(shaping, "candidate_credit")
    enabled = bool(_read(settings, "enabled", False))
    broken = float(_read(settings, "break_penalty", 0.3))
    wrong = float(_read(settings, "wrong_candidate_penalty", 0.0))
    if any(not math.isfinite(value) or value < 0 for value in (broken, wrong)):
        raise ValueError("Candidate penalties must be finite and nonnegative.")
    if enabled:
        if _read(_read(config, "agent"), "orchestra_type") != "router":
            raise ValueError("Candidate credit requires the Router orchestra.")
        if _read(_read(config, "env"), "env_name") not in ("search", "math"):
            raise ValueError("Candidate credit supports Search and Math only.")
    return enabled, broken, wrong
