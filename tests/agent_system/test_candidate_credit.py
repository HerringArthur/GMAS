"""CPU regression tests for offline candidate scoring and outcome-gated attribution."""

import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    # Dataclasses in the real Math grader need their defining module registered.
    with patch.dict(sys.modules, {name: module}):
        spec.loader.exec_module(module)
    return module


credit = load("candidate_credit_under_test", "agent_system/multi_turn_rollout/candidate_credit.py")
search_name = "agent_system.environments.env_package.search.third_party.skyrl_gym.envs.search.utils"
search_score = load(search_name, "agent_system/environments/env_package/search/third_party/skyrl_gym/envs/search/utils.py")


def call(before, after, role="ANSWER", valid=True):
    return dict(candidate_answer_before=before, candidate_answer_after=after,
                agent_id=role, is_action_valid=valid, active_masks=True, traj_uid="T1")


def sequence(*answers):
    rows, before = [], ""
    for after in answers:
        rows.append(call(before, after))
        before = after
    return rows


class CandidateCreditTests(unittest.TestCase):
    def score(self, rows, wrong=0.0):
        scorer = Mock(side_effect=lambda text, truth: int(text.startswith("right")))
        credit.score_candidate_trajectory(rows, "truth", scorer, 0.3, wrong)
        return scorer

    def test_none_is_distinct_from_wrong_and_first_correct_is_not_repair(self):
        rows = [call("", "", role="Router Agent"), call("", "right")]
        self.score(rows)
        self.assertIsNone(rows[0]["candidate_score_after"])
        self.assertIsNone(rows[1]["candidate_score_before"])
        self.assertEqual(rows[1]["candidate_score_after"], 1)
        self.assertFalse(rows[1]["candidate_repaired"])
        self.assertEqual(rows[1]["candidate_penalty"], 0)

    def test_fault_and_break_are_mutually_exclusive_and_repairs_never_refund(self):
        rows = sequence("wrong-a", "right", "wrong-b", "wrong-c", "right")
        scorer = self.score(rows, wrong=0.4)
        self.assertEqual([r["candidate_score_before"] for r in rows], [None, 0, 1, 0, 0])
        self.assertEqual([r["candidate_score_after"] for r in rows], [0, 1, 0, 0, 1])
        np.testing.assert_allclose([r["candidate_penalty"] for r in rows], [0.4, 0, 0.3, 0.4, 0])
        self.assertEqual([r["candidate_broken"] for r in rows], [False, False, True, False, False])
        self.assertEqual([r["candidate_repaired"] for r in rows], [False, True, False, False, True])
        self.assertEqual(scorer.call_count, 4)  # Restoring identical text uses the cache.

    def test_verify_and_invalid_outputs_keep_state_and_receive_no_candidate_penalty(self):
        rows = [call("", "right"), call("right", "right", "VERIFY"),
                call("right", "right", "Router Agent", False), call("right", "right", valid=False)]
        scorer = self.score(rows)
        self.assertEqual(scorer.call_count, 1)
        self.assertEqual([r["candidate_penalty"] for r in rows], [0] * 4)
        self.assertEqual([r["candidate_score_after"] for r in rows], [1] * 4)

    def test_exact_stored_text_changes_count_even_if_correctness_does_not(self):
        rows = sequence("wrong-a", "wrong-a", "wrong-a ", "right-a", "right-b")
        self.score(rows, wrong=0.4)
        self.assertEqual([r["candidate_updated"] for r in rows], [True, False, True, True, True])
        np.testing.assert_allclose([r["candidate_penalty"] for r in rows], [0.4, 0, 0.4, 0, 0])

    def test_no_answer_trajectory_never_calls_grader(self):
        rows = [call("", "", "Router Agent", False), call("", "", "SEARCH")]
        self.assertEqual(self.score(rows).call_count, 0)
        self.assertTrue(all(r["candidate_score_after"] is None for r in rows))

    def test_state_and_score_cache_are_isolated_between_trajectories(self):
        first, second = sequence("<answer>Paris</answer>"), sequence("<answer>Paris</answer>")
        with patch.dict(sys.modules, {search_name: search_score}):
            credit.annotate_candidate_credit([first, second],
                [{"ground_truth": {"target": "Paris"}}, {"ground_truth": {"target": "Rome"}}],
                [1, 0], "search", 0.3, 0)
        self.assertEqual(first[0]["candidate_score_after"], 1)
        self.assertEqual(second[0]["candidate_score_after"], 0)
        self.assertIsNone(second[0]["candidate_score_before"])

    def test_invalid_transitions_and_nonbinary_graders_fail_explicitly(self):
        for row in (call("", "right", "Router Agent"), call("", "right", valid=False),
                    call("", " "), call("unrecorded", "right")):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.score([row])
        for value in (0.5, float("nan"), -1, 2):
            with self.subTest(score=value), self.assertRaisesRegex(ValueError, "binary"):
                credit.score_candidate_trajectory(sequence("answer"), "truth", lambda *_: value, 0.3, 0)

    def test_search_adapter_matches_terminal_grader(self):
        with patch.dict(sys.modules, {search_name: search_score}):
            scorer = credit.candidate_scorer("search")
            for text in ("<answer>The Paris</answer>", "<answer>Rome</answer>", "no answer"):
                self.assertEqual(scorer(text, {"target": ["Paris"]}),
                                 search_score.compute_score(text, {"target": ["Paris"]}))

    @unittest.skipUnless(importlib.util.find_spec("sympy") and importlib.util.find_spec("pylatexenc"),
                         "real Math grader requires sympy and pylatexenc")
    def test_math_adapter_matches_terminal_grader(self):
        utils_name = "agent_system.environments.env_package.math.utils"
        reward_name = "agent_system.environments.env_package.math.math_reward"
        utils = load(utils_name, "agent_system/environments/env_package/math/utils.py")
        with patch.dict(sys.modules, {utils_name: utils}):
            reward = load(reward_name, "agent_system/environments/env_package/math/math_reward.py")
            with patch.dict(sys.modules, {reward_name: reward}):
                scorer = credit.candidate_scorer("math")
                terminal = reward.RewardMathFn(reward.RewardConfig())
                for text in (r"\boxed{42}", r"\boxed{41}", "no answer"):
                    expected, _ = terminal({"ground_truth": "42", "has_toolcall": False}, text)
                    self.assertEqual(scorer(text, "42"), expected)

    def test_completed_rollout_scores_after_all_calls_without_exposing_oracle(self):
        from tests.agent_system import test_role_router_orchestra as support
        scenario = support.RoleRouterTests()
        orchestra = scenario.make_orchestra(loops=5, roles=("ANSWER", "VERIFY"), env_name="search")
        scenario.config.env.reward_shaping = {"candidate_credit": {"enabled": True}}
        right, wrong = "<answer>Paris</answer>", "<answer>Rome</answer>"
        for answer in (right, wrong, right):
            scenario.route(["ANSWER"])
            scenario.respond("ANSWER", [answer])
        scenario.route(["VERIFY"])
        scenario.respond("VERIFY", ["Supported by evidence. <verify>yes</verify>"])
        scenario.route(["FINISH"])
        gen_batch = support.FakeBatch(1)
        gen_batch.batch = np.zeros((1, 1))
        gen_batch.non_tensor_batch["env_kwargs"] = np.array([{"ground_truth": {"target": "Paris"}}], dtype=object)
        environment = support.ScriptedEnvironment(["Question"], [(["done"], [1], [True])])
        collector = SimpleNamespace(config=scenario.config, multiagent_orchestra=orchestra)
        scoring_order = []
        def grader(candidate, truth):
            scoring_order.append(len(orchestra.agents["Router Agent"].calls))
            return search_score.compute_score(candidate, truth)
        with patch.object(credit, "candidate_scorer", return_value=grader):
            trajectories, outcomes, *_ = support.collect(collector, gen_batch, scenario.groups, environment, 1)
        rows = trajectories[0]
        self.assertEqual(scoring_order, [5, 5])  # Cached, and all routing finished before grading.
        self.assertEqual(outcomes.tolist(), [1])
        self.assertEqual(environment.actions, [[right]])
        writers = [r for r in rows if r["agent_id"] == "ANSWER"]
        np.testing.assert_allclose([r["candidate_penalty"] for r in writers], [0, 0.3, 0])
        self.assertTrue(all(r["candidate_penalty"] == 0 for r in rows if r["agent_id"] != "ANSWER"))
        for agent in orchestra.agents.values():
            for request in agent.calls:
                self.assertNotIn("candidate_score", str(request["team_context"]))

    def test_gather_preserves_outcome_gating_bases_and_worker_only_penalties(self):
        from tests.agent_system.test_reward_shaping import shaping
        tree = ast.parse((ROOT / "agent_system/multi_turn_rollout/rollout_loop.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TrajectoryCollector")
        gather = next(n for n in cls.body if getattr(n, "name", "") == "gather_rollout_data")
        scope = {"np": np, "DataProto": SimpleNamespace(from_single_dict=lambda data: data),
                 "collate_fn": lambda rows: rows}
        scope.update({name: getattr(shaping, name) for name in (
            "read_shaping_settings", "router_decision_counts", "shape_episode_rewards",
            "shaped_reward_for_row", "truncation_flags")})
        nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), gather]
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "<gather>", "exec"), scope)
        config = SimpleNamespace(env={"reward_shaping": {
            "decision_cost": 0.02, "truncation_penalty": 0.2, "wrong_answer_penalty": 0.2}})
        for outcome in (0, 1):
            rows = [call("", "", "Router Agent"), call("", "right"), call("right", "wrong"),
                    call("wrong", "wrong", "Router Agent")]
            rows[-1]["return_reason"] = "finish"
            self.score(rows)
            result = scope["gather_rollout_data"](SimpleNamespace(config=config), [rows], np.array([outcome]),
                np.array([1]), {"success_rate": [outcome]}, np.array(["T1"]), np.array([0]))
            router_base = outcome - 0.2 * (1 - outcome) - 0.04
            np.testing.assert_allclose([r["episode_rewards"] for r in result],
                                      [router_base, outcome, outcome - 0.3, router_base])
            self.assertTrue(all(r["episode_rewards_raw"] == outcome for r in result))
            np.testing.assert_allclose([r["router_episode_rewards"] for r in result], router_base)
            if not outcome:
                self.assertTrue(all(r["episode_rewards"] <= 0 for r in result))

    def test_metrics_separate_initial_correction_from_recovery_after_break(self):
        from tests.trainer.ppo.test_valid_action_training import load_driver
        rows = sequence("wrong-a", "right", "wrong-b", "right", "wrong-c")
        self.score(rows)
        nt = {key: np.array([r[key] for r in rows], dtype=object) for key in rows[0]}
        metrics = load_driver()["compute_candidate_credit_metrics"](SimpleNamespace(non_tensor_batch=nt))
        self.assertEqual(metrics["episode/candidate_breaks"], 2)
        self.assertEqual(metrics["episode/candidate_recovered_breaks"], 1)
        self.assertEqual(metrics["episode/candidate_recovery_rate"], 0.5)
        self.assertEqual(metrics["episode/worker_call_count/mean"], 5)
        self.assertAlmostEqual(metrics["episode/candidate_local_penalty/mean"], 0.6)


if __name__ == "__main__":
    unittest.main()
