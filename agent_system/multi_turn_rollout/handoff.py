"""Bounded, training-only hindsight handoffs for static Math/Search tasks.

Selection and attribution need no judge model. The only model calls are batched
terminal-role generations, using the existing prompt/projection/grader paths.
"""

import math
import random
import re
import time
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from html import escape

import numpy as np


ROW_DEFAULTS = {
    "handoff_advantage": 0.0,
    "handoff_is_answer": False,
    "handoff_parent_uid": "",
    "handoff_subset_mask": -1,
    "handoff_sources": (),
    "handoff_shapley": 0.0,
    "handoff_text": "",
    "handoff_has_observation": False,
    "candidate_penalty": 0.0,
    "candidate_updated": False,
    "candidate_broken": False,
    "candidate_wrong_update": False,
    "candidate_repaired": False,
    "candidate_score_before": None,
    "candidate_score_after": None,
}


@dataclass
class Block:
    trajectory: int
    turn: int
    role: str
    text: str
    row: dict
    observation: bool = False

    @property
    def source(self):
        return (str(self.row["traj_uid"]), self.turn, self.role)


def candidates(trajectories, indices):
    """Use only turn-local additions, never cumulative context snapshots."""
    result, seen = [], set()
    for index in indices:
        for turn, row in enumerate(trajectories[index]):
            text = str(row.get("handoff_text") or "").strip()
            role = str(row.get("agent_id", ""))
            if (not text or role == "Router Agent" or not row.get("active_masks", False)
                    or not row.get("is_action_valid", False)):
                continue
            # Projected Search answers contain no supporting work.
            if re.fullmatch(r"<answer>.*?</answer>", text, re.DOTALL):
                continue
            key = text.replace("\r\n", "\n").replace("\r", "\n").strip()
            if key in seen:
                continue
            seen.add(key)
            result.append(Block(index, turn, role, text, row,
                                bool(row.get("handoff_has_observation", False))))
    return result


def render(blocks, mask):
    """Stable block IDs/order across subsets; raw text is escaped, not rewritten."""
    entries = []
    for i, block in enumerate(blocks):
        if mask & (1 << i):
            entries.append(
                f'<handoff id="H{i + 1}" role="{escape(block.role, quote=True)}">\n'
                f'{escape(block.text, quote=False)}\n</handoff>'
            )
    return (
        "The following blocks come from independent attempts at the same question. "
        "They may be incomplete or wrong. Check them against the original question. "
        "Answer directly in your usual format; do not request tools.\n"
        "<team_context>\n" + "\n".join(entries) + "\n</team_context>"
    )


def select_blocks(pool, rng, fits, max_blocks=3):
    """Sample trajectories before turns; prefer unseen roles and new observations."""
    selected = []
    while len(selected) < max_blocks:
        used_trajectories = {block.trajectory for block in selected}
        used_roles = {block.role for block in selected}
        available = [block for block in pool
                     if block.trajectory not in used_trajectories and fits(selected + [block])]
        if not available:
            break
        unseen = [block for block in available if block.role not in used_roles]
        available = unseen or available
        observations = [block for block in available if block.observation]
        available = observations or available
        by_trajectory = defaultdict(list)
        for block in available:
            by_trajectory[block.trajectory].append(block)
        trajectory = rng.choice(sorted(by_trajectory))
        selected.append(rng.choice(by_trajectory[trajectory]))
    return selected


def shapley(values, n):
    """Exact Shapley values of the observed binary subset table (n <= 3)."""
    if not 1 <= n <= 3 or len(values) != 1 << n:
        raise ValueError("Expected the complete subset table for 1..3 blocks")
    if any(value not in (0, 1) for value in values):
        raise ValueError("Handoff attribution requires binary rewards")
    result = []
    for i in range(n):
        numerator = 0
        for mask in range(1 << n):
            if mask & (1 << i):
                continue
            size = bin(mask).count("1")
            weight = math.factorial(size) * math.factorial(n - size - 1)
            numerator += weight * (values[mask | (1 << i)] - values[mask])
        # Integer weights avoid tiny spurious positive credits after cancellation.
        result.append(numerator / math.factorial(n))
    return result


def credit_sources(blocks, values, coefficient):
    """One write per distinct source turn; an empty-context success gates credit."""
    contributions = shapley(values, len(blocks))
    if len({block.source for block in blocks}) != len(blocks):
        raise ValueError("A source turn must appear in at most one handoff block")
    for block, contribution in zip(blocks, contributions):
        if block.row.get("handoff_advantage", 0.0):
            raise ValueError("Attempted to credit a source turn twice")
        block.row["handoff_shapley"] = contribution
        block.row["handoff_sources"] = (block.source,)
        block.row["handoff_advantage"] = (
            coefficient * max(0.0, contribution) if not values[0] else 0.0
        )
    return contributions


class HandoffMetrics:
    """Aggregate raw counts across dynamic-sampling retries before taking ratios."""

    def __init__(self):
        self.counts = Counter()

    def observe(self, blocks, values, answer_count):
        c = self.counts
        c["evaluated_groups"] += 1
        rescued = any(values[1:])
        gated = rescued and not values[0]
        c["rescued_groups"] += int(rescued)
        c["empty_success_groups"] += values[0]
        c["baseline_fail_rescued_groups"] += int(gated)
        c["multiblock_only_groups"] += int(
            gated and not any(values[1 << i] for i in range(len(blocks)))
        )
        c["full_fail_subset_rescued_groups"] += int(gated and not values[-1])
        if gated:
            size = min(bin(mask).count("1") for mask, value in enumerate(values) if value)
            c[f"minimum_success_size/{size}"] += 1
        credited = [block for block in blocks if block.row["handoff_advantage"] > 0]
        c["credited_groups"] += bool(credited)
        c["credited_turns"] += len(credited)
        c["positive_advantage_sum"] += sum(block.row["handoff_advantage"] for block in credited)
        c["answer_samples"] += answer_count
        for block in blocks:
            c[f"role_selected/{block.role}"] += 1
            if block.row["handoff_advantage"] > 0:
                c[f"role_credited/{block.role}"] += 1

    def compute(self):
        c = self.counts
        ratios = {
            "coverage": ("evaluated_groups", "zero_groups"),
            "zero_group_rate": ("zero_groups", "original_groups"),
            "rescue_rate": ("rescued_groups", "evaluated_groups"),
            "empty_success_rate": ("empty_success_groups", "evaluated_groups"),
            "baseline_fail_rescue_rate": ("baseline_fail_rescued_groups", "evaluated_groups"),
            "multiblock_only_rate": ("multiblock_only_groups", "baseline_fail_rescued_groups"),
            "full_fail_subset_rescue_rate": ("full_fail_subset_rescued_groups", "baseline_fail_rescued_groups"),
            "credited_group_rate": ("credited_groups", "evaluated_groups"),
            "credited_turns_per_group": ("credited_turns", "evaluated_groups"),
            "positive_advantage_mean": ("positive_advantage_sum", "credited_turns"),
            "answer_samples_per_group": ("answer_samples", "evaluated_groups"),
        }
        if c["control_groups"]:
            ratios["control_rescue_rate"] = ("control_rescued_groups", "control_groups")
        # Keep zero numerators/denominators in logs, not just the derived rates.
        for numerator, denominator in ratios.values():
            c.setdefault(numerator, 0)
            c.setdefault(denominator, 0)
        metrics = {f"handoff/{key}": value for key, value in c.items()}
        for name, (num, den) in ratios.items():
            metrics[f"handoff/{name}"] = c[num] / c[den] if c[den] else 0.0
        if c["rescued_groups"]:
            metrics["handoff/extra_tokens_per_rescue"] = (
                c["input_tokens"] + c["output_tokens"]
            ) / c["rescued_groups"]
        for key in list(c):
            if key.startswith("role_selected/"):
                role = key.split("/", 1)[1]
                metrics[f"handoff/role_credit_rate/{role}"] = c[f"role_credited/{role}"] / c[key]
        return metrics


class HandoffRunner:
    """One training collection, including all retries; answers stay outside GRPO groups."""

    def __init__(self, config, orchestra, seed_offset=0):
        settings = config.algorithm.handoff
        if config.agent.orchestra_type != "router":
            raise ValueError("Handoff requires the Router orchestra's turn-local context records")
        if config.env.env_name not in ("math", "search") or config.algorithm.adv_estimator != "grpo":
            raise ValueError("Handoff currently supports Math/Search with GRPO")
        if config.env.rollout.n != 8:
            raise ValueError("Handoff is defined for G=8 all-wrong groups")
        self.max_blocks = int(settings.get("max_blocks", 3))
        self.fraction = float(settings.get("prompt_fraction", 0.6))
        self.coefficient = float(settings.get("coop_coefficient", 1.0))
        if not 1 <= self.max_blocks <= 3 or not 0 < self.fraction <= 0.6:
            raise ValueError("Handoff requires max_blocks in [1,3], prompt_fraction in (0,0.6]")
        if not math.isfinite(self.coefficient) or self.coefficient < 0:
            raise ValueError("coop_coefficient must be finite and nonnegative")
        default_role = "ANSWER" if config.env.env_name == "search" else "SOLVE"
        self.role = settings.get("answer_role") or default_role
        allowed = ("ANSWER",) if config.env.env_name == "search" else ("SOLVE", "REVISE")
        if self.role not in allowed or self.role not in orchestra.agents:
            raise ValueError(f"Unavailable terminal handoff role: {self.role!r}")
        self.agent = orchestra.agents[self.role]
        self.config = config
        self.orchestra = orchestra
        self.seed = int(settings.get("seed", 0)) + seed_offset
        self.rng = random.Random(self.seed)
        self.compare_resampling = bool(settings.get("compare_resampling", False))
        self.metrics = HandoffMetrics()
        self.answer_rows = []

    def prompt_length(self, gen_batch, index, initial_obs, context):
        obs = self.agent.build_prompt(
            {"text": [initial_obs["text"][index]]}, [context], 1, candidate_answers=[""],
        )
        system = "You are a helpful and harmless assistant."
        for message in gen_batch.non_tensor_batch["raw_prompt"][index]:
            if message["role"] == "system":
                system = message["content"]
        chat = [{"role": "system", "content": system}, {"role": "user", "content": obs["text"][0]}]
        rendered = self.agent.tokenizer.apply_chat_template(
            chat, add_generation_prompt=True, tokenize=False,
            **self.config.data.get("apply_chat_template_kwargs", {}),
        )
        return len(self.agent.tokenizer.encode(rendered, add_special_tokens=False))

    def run(self, gen_batch, initial_obs, trajectories, rewards, actor_rollout_wgs):
        from agent_system.multi_turn_rollout.candidate_credit import candidate_scorer
        from agent_system.multi_turn_rollout.utils import to_list_of_dict

        c = self.metrics.counts
        started = time.perf_counter()
        if len(trajectories) % 8 or len(rewards) != len(trajectories):
            raise ValueError("Handoff requires complete interleaved groups of eight")
        if any(float(reward) not in (0.0, 1.0) for reward in rewards):
            raise ValueError("Handoff requires raw binary terminal rewards")
        for trajectory in trajectories:
            for row in trajectory:
                for key, default in ROW_DEFAULTS.items():
                    row.setdefault(key, default)
        plans, requests = [], []
        for start in range(0, len(trajectories), 8):
            c["original_groups"] += 1
            if any(rewards[start:start + 8]):
                continue
            c["zero_groups"] += 1
            if not all(trajectories[index] for index in range(start, start + 8)):
                c["skipped_missing_turns"] += 1
                continue
            if len({trajectories[index][0]["uid"] for index in range(start, start + 8)}) != 1:
                raise ValueError("Interleaved handoff trajectories must share a question UID")
            pool = candidates(trajectories, range(start, start + 8))
            if not pool:
                c["skipped_no_candidates"] += 1
                continue
            max_prompt = self.config.data.max_prompt_length

            def fits(blocks):
                context = render(blocks, (1 << len(blocks)) - 1)
                return (
                    len(self.agent.tokenizer.encode(context, add_special_tokens=False))
                    <= int(max_prompt * self.fraction)
                    and self.prompt_length(gen_batch, start, initial_obs, context) <= max_prompt
                )

            blocks = select_blocks(pool, self.rng, fits, self.max_blocks)
            if not blocks:
                c["skipped_prompt_budget"] += 1
                continue
            contexts = [render(blocks, mask) for mask in range(1 << len(blocks))]
            lengths = [self.prompt_length(gen_batch, start, initial_obs, context) for context in contexts]
            # Never let preprocess_batch silently truncate any tested subset.
            if max(lengths) > max_prompt:
                c["skipped_prompt_budget"] += 1
                continue
            plan = {"start": start, "blocks": blocks, "values": [], "rows": [], "control": []}
            plans.append(plan)
            for mask, (context, length) in enumerate(zip(contexts, lengths)):
                requests.append((plan, mask, context, length, False))
            if self.compare_resampling:
                for _ in range(len(contexts) - 1):
                    requests.append((plan, 0, contexts[0], lengths[0], True))
        if not requests:
            c["seconds"] += time.perf_counter() - started
            return

        indices = np.array([plan["start"] for plan, *_ in requests], dtype=np.int64)
        request_batch = gen_batch.select_idxs(indices)
        request_batch.meta_info = deepcopy(gen_batch.meta_info)
        request_batch.meta_info["validate"] = False
        request_batch.meta_info["n"] = 1
        env_obs = {
            "text": [initial_obs["text"][i] for i in indices],
            "image": None,
            "anchor": [initial_obs["anchor"][i] for i in indices]
                      if initial_obs.get("anchor") is not None else None,
        }
        # One batched call for all questions/subsets. No environment tools or Router calls.
        output, answers = self.agent.call(
            gen_batch=request_batch, env_obs=env_obs,
            team_context=[request[2] for request in requests],
            actor_rollout_wg=actor_rollout_wgs[self.orchestra.agents_to_wg_mapping[self.role]],
            agent_active_mask=np.ones(len(requests), dtype=bool), step=1,
            candidate_answers=[""] * len(requests),
        )
        rows = to_list_of_dict(output)
        if len(rows) != len(requests) or len(answers) != len(requests):
            raise ValueError("Terminal agent must return exactly one answer per subset")
        score = candidate_scorer(self.config.env.env_name)
        for row, answer, (plan, mask, context, length, control) in zip(rows, answers, requests):
            truth = gen_batch.non_tensor_batch["env_kwargs"][plan["start"]]["ground_truth"]
            value = float(score(answer, truth)) if row["is_action_valid"] else 0.0
            if value not in (0.0, 1.0):
                raise ValueError("Handoff grader must return binary correctness")
            c["input_tokens"] += length
            response_length = row["responses"].shape[-1]
            c["output_tokens"] += int(row["attention_mask"][-response_length:].sum())
            c["generation_requests"] += 1
            if control:
                plan["control"].append(int(value))
                continue
            plan["values"].append(int(value))
            plan["rows"].append(row)

        for plan in plans:
            blocks, values = plan["blocks"], plan["values"]
            credit_sources(blocks, values, self.coefficient)
            source_uid = str(trajectories[plan["start"]][0]["uid"])
            sources = tuple(block.source for block in blocks)
            answer_count = 0
            for mask, (value, row) in enumerate(zip(values, plan["rows"])):
                if not mask or not value:
                    continue
                # Never copy prompt/response tensors from a source trajectory.
                # Old log-probs are recomputed by the trainer before any policy update.
                for key, default in ROW_DEFAULTS.items():
                    row.setdefault(key, default)
                uid = f"{source_uid}:handoff:{mask}"
                row.update(
                    uid=uid, traj_uid=uid, agent_id=self.role, active_masks=True,
                    episode_rewards=1.0, episode_rewards_raw=1.0, router_episode_rewards=1.0,
                    episode_lengths=1.0, tool_callings=0.0, rewards=1.0,
                    handoff_advantage=1.0, handoff_is_answer=True,
                    handoff_parent_uid=source_uid, handoff_subset_mask=mask,
                    handoff_sources=tuple(source for i, source in enumerate(sources) if mask & (1 << i)),
                    parent_prefix_key=(), has_candidate=False, last_role_id="INIT",
                    return_reason="handoff", search_executable=False,
                    candidate_answer_before="", candidate_answer_after="",
                    candidate_penalty=0.0, candidate_updated=False, candidate_broken=False,
                    candidate_wrong_update=False, candidate_repaired=False,
                    candidate_score_before=None, candidate_score_after=None,
                )
                row["pass"] = 1.0
                self.answer_rows.append(row)
                answer_count += 1
            self.metrics.observe(blocks, values, answer_count)
            if self.compare_resampling:
                c["control_groups"] += 1
                c["control_rescued_groups"] += bool(values[0] or any(plan["control"]))
        c["seconds"] += time.perf_counter() - started

    def append_answers(self, rows):
        """Complete metadata columns before collating original and auxiliary rows."""
        rows.extend(self.answer_rows)
        keys = set().union(*(row.keys() for row in rows)) if rows else set()
        for row in rows:
            for key in keys:
                row.setdefault(key, ROW_DEFAULTS.get(key))
        return rows
