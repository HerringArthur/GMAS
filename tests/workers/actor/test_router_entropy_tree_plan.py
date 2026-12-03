"""CPU checks of shared-prefix causality, scores, and numerical derivatives.

Run directly with Python + NumPy; no PyTorch/Transformers/CUDA is required.
"""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "router_entropy_plan", Path(__file__).resolve().parents[3] / "verl/utils/router_entropy.py"
)
_plan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_plan)


def causal_forward(tokens, positions, visible, table, weights):
    hidden = table[list(tokens)] + np.sin(np.asarray(positions)[:, None] * np.arange(1, 5)[None, :]) * 0.1
    for _ in range(2):
        q, k, v = (hidden @ matrix for matrix in weights)
        scores = q @ k.T / 2
        scores = np.where(visible, scores, -np.inf)
        probabilities = np.exp(scores - scores.max(-1, keepdims=True))
        probabilities /= probabilities.sum(-1, keepdims=True)
        hidden = np.tanh(hidden + probabilities @ v)
    return hidden @ table.T


def logp(logits, target):
    normalizer = np.log(np.exp(logits - logits.max()).sum()) + logits.max()
    return logits[target] - normalizer


class TreePlanTests(unittest.TestCase):
    def setUp(self):
        self.prompts = [(1, 2, 3), (4, 5)]
        self.actions = [((6,), (7,), (8, 9), (10, 11)), ((6, 7, 8), (6, 7, 9), (), (10,))]
        self.trees = [_plan.plan_action_tree(actions) for actions in self.actions]
        self.layout = _plan.build_tree_layout([len(p) for p in self.prompts], self.trees)
        rng = np.random.default_rng(41)
        self.table = rng.normal(scale=0.2, size=(16, 4))
        self.weights = rng.normal(scale=0.2, size=(3, 4, 4))
        self.seeds = rng.normal(size=(2, 4))

    def shared_scores(self, table, weights):
        layout = self.layout
        tokens = [token for prompt, tree in zip(self.prompts, self.trees) for token in (*prompt, *tree[0])]
        visible = np.zeros((len(tokens), len(tokens)), dtype=bool)
        for start, end in zip(layout['prefix_cu'], layout['prefix_cu'][1:]):
            prefix = layout['prefix_indices'][start:end]
            visible[np.ix_(prefix, prefix)] = np.tril(np.ones((len(prefix), len(prefix)), dtype=bool))
        for node, start, end in zip(layout['branch_indices'], layout['branch_cu'], layout['branch_cu'][1:]):
            visible[node, layout['branch_keys'][start:end]] = True
        logits = causal_forward(tokens, layout['positions'], visible, table, weights)
        scores = np.zeros((2, 4))
        for node, token, (row, action) in zip(layout['query_positions'], layout['query_tokens'], layout['query_actions']):
            scores[row, action] += logp(logits[node], token)
        return scores

    def exhaustive_scores(self, table, weights):
        scores = np.zeros((2, 4))
        for row, (prompt, actions) in enumerate(zip(self.prompts, self.actions)):
            for action, suffix in enumerate(actions):
                if not suffix:
                    continue
                tokens = prompt + suffix
                logits = causal_forward(tokens, range(len(tokens)), np.tril(np.ones((len(tokens), len(tokens)), dtype=bool)), table, weights)
                for offset, token in enumerate(suffix):
                    scores[row, action] += logp(logits[len(prompt) - 1 + offset], token)
        return scores

    def test_two_layer_scores_match_exhaustive(self):
        np.testing.assert_allclose(self.shared_scores(self.table, self.weights), self.exhaustive_scores(self.table, self.weights), atol=1e-12)

    def test_shared_prompt_and_projection_derivatives_match(self):
        # Probe all prompt embeddings and all projection weights. Branch seeds
        # are unequal, exposing a missing or averaged shared-prefix gradient.
        for array, indices in ((self.table, [(row, col) for row in range(1, 6) for col in range(4)]),
                               (self.weights, list(np.ndindex(self.weights.shape)))):
            for index in indices:
                derivatives = []
                for scorer in (self.shared_scores, self.exhaustive_scores):
                    original = array[index]
                    array[index] = original + 1e-5
                    plus = (scorer(self.table, self.weights) * self.seeds).sum()
                    array[index] = original - 1e-5
                    minus = (scorer(self.table, self.weights) * self.seeds).sum()
                    array[index] = original
                    derivatives.append((plus - minus) / 2e-5)
                self.assertAlmostEqual(*derivatives, places=8)

    def test_branch_never_sees_sibling_or_another_question(self):
        layout = self.layout
        # First question's two nodes represent (8,) and (10,), siblings.
        node0, node1 = layout['branch_indices'][:2]
        start, end = layout['branch_cu'][:2]
        self.assertIn(node0, layout['branch_keys'][start:end])
        self.assertNotIn(node1, layout['branch_keys'][start:end])
        self.assertEqual(layout['positions'][node0], layout['positions'][node1])
        self.assertEqual(layout['total_tokens'], sum(map(len, self.prompts)) + sum(len(t[0]) for t in self.trees))

    def test_length_batches_do_not_inherit_longest_row_budget(self):
        lengths = [100, 10, 10, 10, 10, 10, 10]
        batches = _plan.plan_token_batches(lengths, 8, 100)
        self.assertEqual([len(batch) for batch in batches], [1, 6])
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(7)))
        for batch in batches:
            self.assertLessEqual(len(batch) * max(lengths[i] for i in batch), 100)

    def test_empty_and_oversized_batches(self):
        self.assertEqual(_plan.plan_token_batches([], 8, 100), ())
        self.assertEqual(_plan.plan_token_batches([101, 1], 8, 100), ((0,), (1,)))
        with self.assertRaises(ValueError):
            _plan.plan_token_batches([1], 0, 100)


if __name__ == '__main__':
    unittest.main()
