"""CPU tests for unfiltered metrics and the production filtering flow.

Run: python3 -m unittest discover -s tests/agent_system -p 'test_sampling_metrics.py' -v
"""

import ast
import importlib.util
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


def load_flow():
    """Load real CPU control flow without importing GPU/model dependencies."""
    scope = {"np": np, "UnfilteredSamplingMetrics": UnfilteredSamplingMetrics}
    for relative_path, class_name, names in [
        ("agent_system/multi_turn_rollout/utils.py", None, {"filter_group_data"}),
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
        self.calls = 0
        self.config = SimpleNamespace(
            data=SimpleNamespace(train_batch_size=3),
            env=SimpleNamespace(rollout=SimpleNamespace(n=k, val_n=1)),
            algorithm=SimpleNamespace(filter_groups=SimpleNamespace(
                enable=filter_enabled, max_num_gen_batches=max_rounds
            )),
        )

    def vanilla_multi_turn_loop(self, *, effective_rollout_n, **kwargs):
        flags = np.array(next(self.rounds), dtype=float)
        self.calls += 1
        batch = [[{"uid": f"{self.calls}:{i // effective_rollout_n}"}] for i in range(len(flags))]
        return batch, flags.copy(), np.ones(len(flags)), {"success_rate": flags}, np.arange(len(flags)), np.zeros(len(flags))

    def gather_rollout_data(self, **kwargs):
        return SimpleNamespace(meta_info={}, retained=kwargs)


class FakeBatch:
    def repeat(self, *, repeat_times, interleave):
        return self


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
        result = collector.collect(FakeBatch(), None, None)
        metrics = result.meta_info["unfiltered_sampling_metrics"]
        self.assertEqual(collector.calls, 2)
        # First round retains only the mixed group; last round bypasses filtering.
        np.testing.assert_array_equal(result.retained["success"]["success_rate"], [1, 0] + [0] * 6)
        self.assertEqual(metrics["episode/unfiltered/avg@2"], 3 / 12)
        self.assertEqual(metrics["episode/unfiltered/pass@2"], 2 / 6)
        self.assertEqual(metrics["episode/unfiltered/groups"], 6)
        self.assertEqual(metrics["episode/unfiltered/sampling_rounds"], 2)

    def test_fully_discarded_round_still_counts(self):
        collector = ScriptedCollector([[0] * 6, [1] * 6])
        result = collector.collect(FakeBatch(), None, None)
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
