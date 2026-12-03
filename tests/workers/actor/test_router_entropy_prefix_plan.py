"""Dependency-free checks of exact causal action scoring plans.

Run directly with Python on machines without PyTorch/pytest.
"""

import importlib.util
import random
import unittest
from collections import Counter
from pathlib import Path


_source = Path(__file__).resolve().parents[3] / "verl/utils/router_entropy.py"
_spec = importlib.util.spec_from_file_location("router_entropy_plan", _source)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
plan_action_prefixes = _module.plan_action_prefixes


class PrefixPlanTests(unittest.TestCase):
    def assert_exact_plan(self, candidates):
        representatives, queries = plan_action_prefixes(candidates)
        # A query must read precisely the original token's causal context.
        # Matching this multiset also preserves every action's score and its
        # derivative w.r.t. each shared context's logits for arbitrary seeds.
        actual = Counter()
        for path, offset, token, action in queries:
            representative = candidates[representatives[path]]
            self.assertLess(offset, len(representative))
            actual[action, representative[:offset], token] += 1
        expected = Counter(
            (action, tokens[:offset], token)
            for action, tokens in enumerate(candidates)
            for offset, token in enumerate(tokens)
        )
        self.assertEqual(actual, expected)
        return representatives

    def test_current_qwen_actions_need_two_paths(self):
        candidates = ((43545,), (46223,), (11692, 39351), (16750, 16444))
        self.assertEqual(self.assert_exact_plan(candidates), (2, 3))

    def test_nested_prefixes_and_sibling_targets(self):
        candidates = ((1,), (2,), (1, 3), (1, 4), (1, 3, 5), (1, 3, 6), ())
        self.assertEqual(len(self.assert_exact_plan(candidates)), 1)

    def test_unavailable_and_duplicate_actions(self):
        self.assertEqual(self.assert_exact_plan(((), (), ())), ())
        self.assertEqual(len(self.assert_exact_plan(((1, 2), (), (1, 2)))), 1)

    def test_random_action_sets_preserve_every_causal_query(self):
        rng = random.Random(17)
        for _ in range(1000):
            candidates = tuple(
                tuple(rng.randrange(5) for _ in range(rng.randrange(7)))
                for _ in range(rng.randrange(1, 9))
            )
            with self.subTest(candidates=candidates):
                self.assert_exact_plan(candidates)


if __name__ == "__main__":
    unittest.main()
