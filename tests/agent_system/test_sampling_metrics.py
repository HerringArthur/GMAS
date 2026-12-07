"""CPU tests for unfiltered metrics and the production filtering flow.

Run: python3 -m unittest discover -s tests/agent_system -p 'test_sampling_metrics.py' -v
"""

import ast
import importlib.util
import random
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "sampling_metrics_under_test", ROOT / "agent_system/multi_turn_rollout/sampling_metrics.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
UnfilteredSamplingMetrics = module.UnfilteredSamplingMetrics

pool_spec = importlib.util.spec_from_file_location(
    "prompt_pool_under_test", ROOT / "agent_system/multi_turn_rollout/prompt_pool.py"
)
pool = importlib.util.module_from_spec(pool_spec)
pool_spec.loader.exec_module(pool)


def load_flow():
    """Load real CPU control flow without importing GPU/model dependencies."""
    scope = {"np": np, "UnfilteredSamplingMetrics": UnfilteredSamplingMetrics,
             "random": random, "prompt_rounds": pool.prompt_rounds}
    for relative_path, class_name, names in [
        ("agent_system/multi_turn_rollout/utils.py", None, {"filter_group_data"}),
        ("verl/trainer/ppo/ray_trainer.py", "RayPPOTrainer", {"_reserve_prompt_batches"}),
        ("agent_system/multi_turn_rollout/rollout_loop.py", "TrajectoryCollector",
         {"dynamic_multi_turn_loop", "_multi_turn_loop_impl"}),
    ]:
        path = ROOT / relative_path
        nodes = ast.parse(path.read_text()).body
        if class_name:
            nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == class_name).body
        selected = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name in names]
        tree = ast.Module(body=[ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0
        ), *selected], type_ignores=[])
        exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), scope)
    return scope


FLOW = load_flow()


class ScriptedCollector:
    dynamic_multi_turn_loop = FLOW["dynamic_multi_turn_loop"]
    collect = FLOW["_multi_turn_loop_impl"]

    def __init__(self, rounds, *, k=2, filter_enabled=True, max_rounds=2):
        self.rounds = iter(rounds)
        self.question_difficulty = pool.QuestionDifficulty()
        self.questions = []
        self.calls = 0
        self.config = SimpleNamespace(
            data=SimpleNamespace(train_batch_size=3),
            env=SimpleNamespace(rollout=SimpleNamespace(n=k, val_n=1)),
            algorithm=SimpleNamespace(filter_groups=SimpleNamespace(
                enable=filter_enabled, max_num_gen_batches=max_rounds
            )),
        )

    def vanilla_multi_turn_loop(self, *, gen_batch, effective_rollout_n, **kwargs):
        flags = np.array(next(self.rounds), dtype=float)
        assert len(flags) == len(gen_batch)
        self.questions.append(gen_batch.questions[::effective_rollout_n])
        self.calls += 1
        batch = [[{"uid": f"{self.calls}:{i // effective_rollout_n}"}] for i in range(len(flags))]
        success = {"success_rate": flags, f"source_{self.calls}_success_rate": flags}
        return batch, flags.copy(), np.ones(len(flags)), success, np.arange(len(flags)), np.zeros(len(flags))

    def gather_rollout_data(self, **kwargs):
        return SimpleNamespace(meta_info={}, retained=kwargs)


class FakeBatch:
    def __init__(self, questions=("A", "B", "C")):
        self.questions = list(questions)
        self.non_tensor_batch = {"env_kwargs": [{"question": q} for q in questions]}

    def __len__(self):
        return len(self.questions)

    def repeat(self, *, repeat_times, interleave):
        assert interleave
        return FakeBatch([q for q in self.questions for _ in range(repeat_times)])

    def select_idxs(self, indices):
        return FakeBatch([self.questions[i] for i in indices])

    @classmethod
    def concat(cls, parts):
        return cls([q for batch in parts for q in batch.questions])


class SamplingMetricsTests(unittest.TestCase):
    def test_all_correct_all_wrong_and_mixed_groups(self):
        metrics = UnfilteredSamplingMetrics(8)
        metrics.update([1] * 8 + [0] * 8 + [1, 0] * 4)
        result = metrics.compute()
        self.assertEqual(result["episode/unfiltered/avg@8"], .5)
        self.assertEqual(result["episode/unfiltered/pass@8"], 2 / 3)
        self.assertEqual(result["episode/unfiltered/groups"], 3)
        self.assertEqual(result["episode/unfiltered/trajectories"], 24)

    def test_rounds_are_weighted_by_groups_not_averaged_or_merged(self):
        metrics = UnfilteredSamplingMetrics(2)
        metrics.update([1, 1])
        metrics.update([0, 0, 1, 0, 0, 0])
        result = metrics.compute()
        self.assertEqual(result["episode/unfiltered/avg@2"], 3 / 8)
        self.assertEqual(result["episode/unfiltered/pass@2"], 2 / 4)
        self.assertEqual(result["episode/unfiltered/sampling_rounds"], 2)

    def test_filtering_counts_discarded_groups_and_last_round_once(self):
        collector = ScriptedCollector([[1, 1, 0, 0, 1, 0], [0] * 6])
        result = collector.collect(FakeBatch(), None, None, reserve_batches=[FakeBatch("CDE"), FakeBatch("F")])
        self.assertEqual(collector.questions, [list("ABC"), list("DEF")])
        metrics = result.meta_info["unfiltered_sampling_metrics"]
        self.assertEqual(collector.calls, 2)
        # First round retains only the mixed group; fill two slots on exhaustion.
        np.testing.assert_array_equal(result.retained["success"]["success_rate"], [1, 0] + [0] * 4)
        self.assertEqual(metrics["episode/unfiltered/avg@2"], 3 / 12)
        self.assertEqual(metrics["episode/unfiltered/pass@2"], 2 / 6)
        self.assertEqual(metrics["episode/unfiltered/groups"], 6)
        self.assertEqual(metrics["episode/unfiltered/all_wrong_groups"], 4)
        self.assertEqual(metrics["episode/unfiltered/all_wrong_fraction"], 4 / 6)
        self.assertEqual(metrics["episode/unfiltered/sampling_rounds"], 2)

    def test_fully_discarded_round_still_counts(self):
        collector = ScriptedCollector([[0] * 6, [1] * 6])
        result = collector.collect(FakeBatch(), None, None, reserve_batches=[FakeBatch("CDE"), FakeBatch("F")])
        self.assertEqual(collector.questions, [list("ABC"), list("DEF")])
        metrics = result.meta_info["unfiltered_sampling_metrics"]
        self.assertEqual(len(result.retained["total_batch_list"]), 6)
        self.assertEqual(metrics["episode/unfiltered/avg@2"], .5)
        self.assertEqual(metrics["episode/unfiltered/pass@2"], .5)

    def test_disabled_filter_and_repeated_calls_have_no_stale_counts(self):
        collector = ScriptedCollector([[1, 1, 0, 0, 1, 0], [0] * 6], filter_enabled=False)
        first = collector.collect(FakeBatch(), None, None)
        second = collector.collect(FakeBatch(), None, None)
        a = first.meta_info["unfiltered_sampling_metrics"]
        b = second.meta_info["unfiltered_sampling_metrics"]
        self.assertEqual(a["episode/unfiltered/pass@2"], 2 / 3)
        self.assertEqual(a["episode/unfiltered/avg@2"], .5)
        self.assertEqual(b["episode/unfiltered/pass@2"], 0)
        self.assertEqual(b["episode/unfiltered/groups"], 3)
        self.assertEqual(b["episode/unfiltered/sampling_rounds"], 1)

    def test_validation_uses_val_n_and_bypasses_filter(self):
        collector = ScriptedCollector([[1, 0, 1]])
        result = collector.collect(FakeBatch(), None, None, is_train=False)
        metrics = result.meta_info["unfiltered_sampling_metrics"]
        self.assertEqual(metrics["episode/unfiltered/pass@1"], 2 / 3)
        self.assertEqual(metrics["episode/unfiltered/avg@1"], 2 / 3)
        self.assertEqual(metrics["episode/unfiltered/sampling_rounds"], 1)

    def test_full_first_round_never_reads_reserves(self):
        def reserves():
            self.fail("read reserves after reaching target")
            yield
        collector = ScriptedCollector([[0, 1] * 3])
        collector.collect(FakeBatch(), None, None, reserve_batches=reserves())
        self.assertEqual(collector.questions, [list("ABC")])

    def test_reserves_follow_subset_sampler_and_preserve_primary_order(self):
        class DatasetBatch(FakeBatch):
            from_single_dict = classmethod(lambda cls, rows: cls(rows))

            def select(self, *, batch_keys, non_tensor_batch_keys):
                return self

            def __getitem__(self, key):
                return DatasetBatch(self.questions[key])

        collector = ScriptedCollector([[0] * 6, [0, 1] * 3])
        dataset = list("ABCDEFGHIJKLMNO")
        # A restricted sampler with a repeated draw and non-sequential order.
        sampled_indices = [[1, 8, 4], [8, 6, 14], [3, 1, 14], [0, 14, 4]]
        sampled = [[dataset[i] for i in indices] for indices in sampled_indices]
        epoch = pool.TrainingBatchLookahead(sampled, checkpointing=False)
        primary = iter(epoch)
        trainer = SimpleNamespace(config=collector.config, _train_batch_lookahead=epoch)
        FLOW["DataProto"] = DatasetBatch
        reserves = FLOW["_reserve_prompt_batches"](trainer, [], ["env_kwargs"])
        result = collector.collect(FakeBatch(next(primary)), None, None, reserve_batches=reserves)
        self.assertEqual(collector.questions, [list("BIE"), list("GOD")])
        self.assertEqual(list(primary), sampled[1:])
        metrics = result.meta_info["unfiltered_sampling_metrics"]
        self.assertEqual(metrics["episode/unfiltered/all_wrong_groups"], 3)
        self.assertEqual(metrics["episode/unfiltered/avg@2"], .25)

    def test_checkpoint_resumes_at_next_primary_after_peeking_to_epoch_end(self):
        class Loader:
            def __init__(self, cursor=0):
                self.cursor = cursor

            def __iter__(self):
                while self.cursor < 4:
                    self.cursor += 1
                    yield self.cursor

            def state_dict(self):
                return {"cursor": self.cursor}

        epoch = pool.TrainingBatchLookahead(Loader(), checkpointing=True)
        primary = iter(epoch)
        self.assertEqual(next(primary), 1)
        self.assertEqual(list(epoch.upcoming()), [2, 3, 4])
        self.assertEqual(next(primary), 2)
        resumed = pool.TrainingBatchLookahead(Loader(**epoch.state_dict()), checkpointing=True)
        self.assertEqual(list(resumed), [3, 4])
        self.assertEqual(list(primary), [3, 4])

    def test_single_remaining_deferred_question_can_be_revisited(self):
        collector = ScriptedCollector([[0, 0]])
        batch = FakeBatch("AAA")
        collector.question_difficulty.observe([pool.question_key(batch, 0)], [1, 1])
        collector.question_difficulty.observe([pool.question_key(batch, 0)], [1, 1])
        result = collector.collect(batch, None, None, reserve_batches=[batch])
        self.assertEqual(collector.questions, [["A"]])
        self.assertEqual(result.meta_info["unfiltered_sampling_metrics"]["episode/unfiltered/all_wrong_groups"], 1)

    def test_tiny_pool_prioritizes_mixed_groups_and_counts_every_attempt(self):
        collector = ScriptedCollector([[0, 1, 1, 0, 0, 0], [0, 0, 1, 0]])
        result = collector.collect(FakeBatch(), None, None, reserve_batches=[FakeBatch("ADE")])
        self.assertEqual(collector.questions, [list("ABC"), list("DE")])
        self.assertEqual(result.meta_info["unfiltered_sampling_metrics"]["episode/unfiltered/groups"], 5)
        np.testing.assert_array_equal(result.retained["episode_rewards"], [0, 1, 1, 0, 1, 0])
        self.assertEqual(result.retained["total_batch_list"][-1][0]["uid"], "2:1")

    def test_cooldown_hard_revisits_and_streak_reset(self):
        batch = FakeBatch("ABC")
        keys = [pool.question_key(batch, i) for i in range(3)]
        difficulty = pool.QuestionDifficulty()
        for flags in ([1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 1]):
            difficulty.observe(keys, flags)
        difficulty.observe([keys[1]], [0, 0])
        # Random(0) rejects the hard question, Random(1) admits it.
        def selected(seed):
            return next(pool.prompt_rounds(batch, (), difficulty, random.Random(seed), 3, 3))[0].questions
        self.assertEqual(selected(0), ["C"])
        self.assertEqual(selected(1), list("ABC"))
        difficulty.observe([keys[1]], [0, 1])
        self.assertEqual(selected(0), list("ABC"))

    def test_empty_data_does_not_report_nan_or_false_zero_rate(self):
        metrics = UnfilteredSamplingMetrics(8)
        metrics.update([])
        self.assertEqual(metrics.compute()["episode/unfiltered/groups"], 0)
        self.assertNotIn("episode/unfiltered/avg@8", metrics.compute())

    def test_rejects_partial_groups_and_nonbinary_success(self):
        for flags in ([1, 0, 1], [1, float("nan")], [1, .5], [[1, 0]]):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                UnfilteredSamplingMetrics(2).update(flags)


if __name__ == "__main__":
    unittest.main()
