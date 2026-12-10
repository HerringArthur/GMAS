"""Offline, binary candidate-state attribution for completed Router rollouts.

Only the direct candidate writer receives a local penalty. Scores are never
fed back into routing, prompts, or shared context. Exact stored text defines
an update; repeated text is cached within each trajectory.
"""

import math


def candidate_scorer(scene):
    """Use the same deterministic grader and defaults as the scene's terminal reward."""
    if scene == "search":
        from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.search.utils import compute_score

        return lambda candidate, ground_truth: compute_score(candidate, ground_truth)
    if scene == "math":
        from agent_system.environments.env_package.math.math_reward import RewardConfig, RewardMathFn

        reward_fn = RewardMathFn(RewardConfig())
        return lambda candidate, ground_truth: reward_fn(
            {"ground_truth": ground_truth, "has_toolcall": False}, candidate,
        )[0]
    raise ValueError(f"Candidate credit supports binary Search and Math rewards, not {scene!r}.")


def score_candidate_trajectory(rows, ground_truth, score, break_penalty, wrong_candidate_penalty):
    """Annotate real calls in chronological order, without changing episode outcomes.

    The optional wrong-candidate penalty applies to None->0 and changed 0->0
    only, so it never stacks with the direct 1->0 break penalty. Restoring a
    correct answer does not refund a previous penalty or incur a repair penalty.
    """
    for penalty in (break_penalty, wrong_candidate_penalty):
        if not math.isfinite(penalty) or penalty < 0:
            raise ValueError("Candidate penalties must be finite and nonnegative.")
    previous_text = ""
    previous_score = None
    cache = {}
    for row in rows:
        before = row["candidate_answer_before"]
        after = row["candidate_answer_after"]
        if before != previous_text:
            raise ValueError("Candidate snapshots must form a continuous, chronological trajectory.")
        changed = before != after
        if changed and (
            str(row["agent_id"]) == "Router Agent"
            or not bool(row["is_action_valid"])
            or not after or not after.strip()
        ):
            raise ValueError("Only a valid Worker output may replace a candidate with nonempty text.")
        next_score = previous_score
        if changed:
            if after not in cache:
                value = float(score(after, ground_truth))
                if value not in (0.0, 1.0):
                    raise ValueError(f"Candidate credit requires a binary score, got {value!r}.")
                cache[after] = int(value)
            next_score = cache[after]
        broken = changed and previous_score == 1 and next_score == 0
        wrong = changed and next_score == 0 and not broken
        row.update(
            candidate_score_before=previous_score,
            candidate_score_after=next_score,
            candidate_updated=changed,
            candidate_broken=broken,
            candidate_wrong_update=wrong,
            candidate_repaired=changed and previous_score == 0 and next_score == 1,
            candidate_penalty=float(break_penalty * broken + wrong_candidate_penalty * wrong),
        )
        previous_text, previous_score = after, next_score


def annotate_candidate_credit(trajectories, env_kwargs, episode_rewards, scene,
                              break_penalty, wrong_candidate_penalty):
    """Score completed trajectories before batch padding, once per stored candidate."""
    if env_kwargs is None or not (len(trajectories) == len(env_kwargs) == len(episode_rewards)):
        raise ValueError("Candidate credit requires one env_kwargs/terminal outcome per trajectory.")
    score = candidate_scorer(scene)
    for rows, kwargs, reward in zip(trajectories, env_kwargs, episode_rewards):
        if float(reward) not in (0.0, 1.0):
            raise ValueError("Candidate credit requires binary terminal rewards.")
        ground_truth = kwargs["ground_truth"]
        if ground_truth is None:
            raise ValueError("Candidate credit requires a ground truth.")
        score_candidate_trajectory(rows, ground_truth, score, break_penalty, wrong_candidate_penalty)
