"""Numerical checks for candidate scheduling, independent of Ray/FlashAttention.

Extract the production actor methods so these CPU tests only require PyTorch
and pytest. The toy causal scorer preserves prefix/label alignment and allows
comparison against exhaustive full-candidate scoring, including gradients.
"""

import ast
import importlib.util
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

_planner_path = Path(__file__).resolve().parents[3] / "verl/utils/router_entropy.py"
_planner_spec = importlib.util.spec_from_file_location("router_entropy_plan", _planner_path)
_planner = importlib.util.module_from_spec(_planner_spec)
_planner_spec.loader.exec_module(_planner)


def _actor_type():
    source = Path(__file__).resolve().parents[3] / "verl/workers/actor/dp_actor.py"
    tree = ast.parse(source.read_text())
    actor = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DataParallelPPOActor")
    names = {
        "_iter_router_candidate_chunks", "_forward_router_candidate_z",
        "_backward_router_candidate_grad", "_router_entropy_step",
        "_prepare_router_prefix_plan", "_router_query_log_probs", "_router_multi_target_log_probs",
        "_router_chunk_schedule", "_router_timestamp", "_iter_router_tree_chunks",
    }
    actor.bases = []
    actor.body = [n for n in actor.body if isinstance(n, ast.FunctionDef) and n.name in names]
    entropy = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_normalized_action_entropy")
    module = ast.Module(body=[entropy, actor], type_ignores=[])
    namespace = {
        "torch": torch,
        "time": time,
        "nullcontext": nullcontext,
        "router_tree_context": lambda tree: nullcontext(),
        "plan_action_tree": _planner.plan_action_tree,
        "plan_token_batches": _planner.plan_token_batches,
        "build_tree_layout": _planner.build_tree_layout,
        "is_cuda_available": False,
        "is_npu_available": False,
        "plan_action_prefixes": _planner.plan_action_prefixes,
        "logprobs_from_logits": lambda logits, tokens, inplace_backward=False: logits.log_softmax(-1).gather(-1, tokens[:, None]).squeeze(-1),
        "compute_position_id_with_mask": lambda mask: (mask.long().cumsum(-1) - 1).clamp_min(0),
    }
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return namespace["DataParallelPPOActor"], namespace["_normalized_action_entropy"]


Actor, normalized_entropy = _actor_type()


def _fixture(candidate_batch=8, share_prefixes=True):
    torch.manual_seed(17)
    actor = Actor()
    actor.config = {
        "router_entropy_micro_batch_size_per_gpu": candidate_batch,
        "router_entropy_max_token_len_per_gpu": 128,
        # This must not cap candidate batches at 1.
        "ppo_micro_batch_size_per_gpu": 1,
        "use_dynamic_bsz": False,
        "router_entropy_share_prefixes": share_prefixes,
    }
    actor.ulysses_sequence_parallel_size = 1
    actor.use_fused_kernels = False
    actor.use_ulysses_sp = False
    actor.actor_module = torch.nn.Module()
    actor.actor_module.config = SimpleNamespace(model_type="qwen2", attention_dropout=0.0)
    actor.table = torch.nn.Parameter(torch.randn(32, 32) * 0.2)
    actor.forward_calls = 0
    actor.forward_rows = 0

    def forward(batch, temperature, calculate_entropy=False):
        actor.forward_calls += 1
        actor.forward_rows += batch["input_ids"].shape[0]
        ids = batch["input_ids"]
        mask = batch["attention_mask"]
        # Each prediction depends on the entire unmasked causal prefix.
        logits = (actor.table[ids] * mask[..., None]).cumsum(1) / temperature
        length = batch["responses"].shape[1]
        logits = logits[:, -length - 1:-1]
        if "router_score_tokens" in batch:
            return None, actor._router_query_log_probs(logits, None, batch)
        logp = logits.log_softmax(-1)
        return None, logp.gather(-1, batch["responses"][..., None]).squeeze(-1)

    actor._forward_micro_batch = forward
    ids = torch.tensor([[0, 0, 3, 4, 5, 6, 7], [0, 2, 3, 4, 5, 6, 7],
                        [0, 0, 0, 4, 5, 6, 7], [0, 2, 3, 4, 5, 6, 7],
                        [0, 0, 3, 4, 5, 6, 7]])
    candidates = torch.tensor([[[8, 0], [9, 0], [10, 11], [12, 13]]]).repeat(5, 1, 1)
    masks = torch.tensor([[[1, 0], [1, 0], [1, 1], [1, 1]]], dtype=torch.bool).repeat(5, 1, 1)
    masks[2] = False
    masks[4, 0] = False
    data = SimpleNamespace(
        batch={
            "input_ids": ids, "attention_mask": (ids != 0).long(),
            "responses": ids[:, -2:], "entropy_cand_ids": candidates,
            "entropy_cand_mask": masks, "entropy_weight": torch.tensor([0.4, 0.6, 0.0, 0.0, 1.0]),
            "entropy_qid": torch.tensor([0, 0, 0, 0, 1]),
        },
        meta_info={"router_entropy_route_ids": [14, 15], "router_entropy_Q": 2,
                   "router_entropy_tau": 1.1, "router_entropy_beta": 0.3},
        non_tensor_batch={"wg_id": ["router"]},
    )
    return actor, data


def _exhaustive(actor, data, temperature=0.7):
    b = data.batch
    n, k, m = b["entropy_cand_ids"].shape
    prompt_len = b["input_ids"].shape[1] - b["responses"].shape[1]
    route = torch.tensor(data.meta_info["router_entropy_route_ids"])
    idx = torch.arange(n).repeat_interleave(k)
    cand = b["entropy_cand_ids"].reshape(n * k, m)
    cmask = b["entropy_cand_mask"].reshape(n * k, m)
    batch = {
        "input_ids": torch.cat([b["input_ids"][idx, :prompt_len], route.expand(n * k, -1), cand], dim=1),
        "attention_mask": torch.cat([b["attention_mask"][idx, :prompt_len], torch.ones(n * k, len(route)), cmask], dim=1),
        "responses": cand,
    }
    _, logp = actor._forward_micro_batch(batch, temperature)
    z = logp.masked_fill(~cmask, 0).sum(-1).view(n, k)
    h = normalized_entropy(z, b["entropy_cand_mask"].any(-1))
    sums = torch.zeros(2).scatter_add(0, b["entropy_qid"], b["entropy_weight"] * h)
    loss = data.meta_info["router_entropy_beta"] / 2 * (data.meta_info["router_entropy_tau"] - sums).clamp_min(0).sum()
    return loss


@pytest.mark.parametrize("candidate_batch", [1, 2, 8])
@pytest.mark.parametrize("tau", [0.0, 0.9, 1.1])
@pytest.mark.parametrize("share_prefixes", [False, True])
def test_compacted_loss_and_gradients_match_exhaustive(candidate_batch, tau, share_prefixes):
    actor, data = _fixture(candidate_batch, share_prefixes)
    data.meta_info["router_entropy_tau"] = tau
    reference = _exhaustive(actor, data)
    reference.backward()
    expected_grad = actor.table.grad.clone()
    actor.table.grad = None
    metrics = actor._router_entropy_step(data, temperature=0.7)
    assert metrics["actor/router/router_entropy_loss"] == pytest.approx(reference.item(), abs=2e-7)
    actual_grad = actor.table.grad if actor.table.grad is not None else torch.zeros_like(actor.table)
    torch.testing.assert_close(actual_grad, expected_grad, atol=2e-7, rtol=2e-5)


def test_candidate_limit_is_independent_of_ppo_microbatch():
    actor, data = _fixture(candidate_batch=8)
    chunks = list(actor._iter_router_candidate_chunks(data.batch, [14, 15]))
    assert chunks[0][0]["responses"].shape[0] == 8
    active_indices = torch.cat([idx for _, _, idx in chunks])
    expected = data.batch["entropy_cand_mask"].any(-1).flatten().nonzero(as_tuple=True)[0]
    assert torch.equal(active_indices.sort().values, expected)


def test_zero_weight_batch_needs_no_model_calls():
    actor, data = _fixture()
    data.batch["entropy_weight"].zero_()
    metrics = actor._router_entropy_step(data, 0.7)
    assert actor.forward_calls == 0
    assert actor.table.grad is None
    assert metrics["actor/router/router_entropy_loss"] == pytest.approx(0.33)


def test_empty_rank_executes_remote_schedule_with_zero_gradient(monkeypatch):
    actor, data = _fixture(candidate_batch=8)
    data.batch["entropy_cand_mask"].zero_()
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def remote_limits(value, op):
        # The remote rank needs two model calls; local dummy calls use one row.
        assert value.numel() == 1
        value.fill_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", remote_limits)
    chunks = list(actor._iter_router_candidate_chunks(data.batch, [14, 15]))
    assert [batch["responses"].shape[0] for batch, _, _ in chunks] == [1, 1]
    assert all(not mask.any() for _, mask, _ in chunks)
    actor._backward_router_candidate_grad(data.batch, [14, 15], 0.7, torch.ones(5, 4))
    torch.testing.assert_close(actor.table.grad, torch.zeros_like(actor.table))


def test_token_budget_limits_candidate_rows():
    actor, data = _fixture(candidate_batch=8)
    actor.config["router_entropy_max_token_len_per_gpu"] = 16
    chunks = list(actor._iter_router_candidate_chunks(data.batch, [14, 15]))
    for batch, _, _ in chunks:
        assert batch["input_ids"].numel() <= 16


def test_prefix_sharing_reduces_model_sequences():
    counts = []
    for share in (False, True):
        actor, data = _fixture(share_prefixes=share)
        metrics = actor._router_entropy_step(data, 0.7)
        counts.append(actor.forward_rows)
        assert metrics["actor/router/router_entropy_local_candidates"] == 11
    assert counts == [22, 12]  # Two passes: 11 independent actions vs 6 paths.


@pytest.mark.parametrize("unsupported", ["attention_dropout", "dropout_module", "fused", "sp", "unknown"])
def test_prefix_sharing_has_safe_fallbacks(unsupported):
    actor, data = _fixture()
    if unsupported == "attention_dropout":
        actor.actor_module.config.attention_dropout = 0.1
    elif unsupported == "dropout_module":
        actor.actor_module.add_module("dropout", torch.nn.Dropout(0.1))
    elif unsupported == "fused":
        actor.use_fused_kernels = True
    elif unsupported == "sp":
        actor.use_ulysses_sp = True
    else:
        actor.actor_module.config.model_type = "unknown"
    actor._prepare_router_prefix_plan(data.batch)
    assert "entropy_path_indices" not in data.batch


def test_shared_query_reads_the_same_logits_after_unpadding():
    actor, _ = _fixture()
    # Prediction positions are the last prefix token and the first action token.
    logits = torch.randn(2, 7, 32, requires_grad=True)
    queries = torch.tensor([[0, 0], [0, 0], [0, 1], [1, 1]])
    batch = {"input_ids": torch.zeros(2, 7, dtype=torch.long),
             "responses": torch.zeros(2, 2, dtype=torch.long),
             "router_score_positions": queries, "router_score_tokens": torch.tensor([8, 9, 11, 13])}
    expected = actor._router_query_log_probs(logits[:, 4:6], None, batch)
    # Mimic response_only_logits + remove_padding output indices, in pad order.
    indices = torch.tensor([4, 5, 11, 12])
    actual = actor._router_query_log_probs(logits.reshape(-1, 32)[indices], indices, batch)
    torch.testing.assert_close(actual, expected)
    expected_grad, = torch.autograd.grad(expected.sum(), logits, retain_graph=True)
    actual_grad, = torch.autograd.grad(actual.sum(), logits)
    torch.testing.assert_close(actual_grad, expected_grad)


def test_empty_shared_rank_still_runs_backward(monkeypatch):
    actor, data = _fixture()
    data.batch["entropy_cand_mask"].zero_()
    actor._prepare_router_prefix_plan(data.batch)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def remote_limits(value, op):
        value.fill_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", remote_limits)
    actor._backward_router_candidate_grad(data.batch, [14, 15], 0.7, torch.ones(5, 4))
    assert actor.forward_calls == 2
    torch.testing.assert_close(actor.table.grad, torch.zeros_like(actor.table))


def test_long_nested_actions_preserve_full_loss_and_gradient():
    actor, data = _fixture(candidate_batch=1)
    data.batch["entropy_cand_ids"] = torch.tensor(
        [[[8, 0, 0, 0], [8, 9, 0, 0], [8, 9, 10, 11], [8, 9, 10, 12]]]
    ).repeat(5, 1, 1)
    data.batch["entropy_cand_mask"] = data.batch["entropy_cand_ids"] != 0
    data.batch["entropy_cand_mask"][2] = False
    reference = _exhaustive(actor, data)
    reference.backward()
    expected = actor.table.grad.clone()
    actor.table.grad = None
    metrics = actor._router_entropy_step(data, 0.7)
    assert metrics["actor/router/router_entropy_local_paths"] == 3
    assert metrics["actor/router/router_entropy_loss"] == pytest.approx(reference.item(), abs=2e-7)
    torch.testing.assert_close(actor.table.grad, expected, atol=2e-7, rtol=2e-5)


def test_gapped_candidate_masks_use_ordinary_scoring():
    actor, data = _fixture()
    data.batch["entropy_cand_mask"][0, 0] = torch.tensor([False, True])
    actor._prepare_router_prefix_plan(data.batch)
    assert "entropy_path_indices" not in data.batch


def test_shared_scoring_with_partial_dummy_chunk_matches_local(monkeypatch):
    actor, data = _fixture(candidate_batch=8)
    actor._prepare_router_prefix_plan(data.batch)
    seeds = torch.randn(5, 4)
    expected = actor._forward_router_candidate_z(data.batch, [14, 15], 0.7).detach()
    actor._backward_router_candidate_grad(data.batch, [14, 15], 0.7, seeds)
    expected_grad = actor.table.grad.clone()
    actor.table.grad = None
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def remote_limits(value, op):
        value.fill_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", remote_limits)
    actual = actor._forward_router_candidate_z(data.batch, [14, 15], 0.7)
    actor._backward_router_candidate_grad(data.batch, [14, 15], 0.7, seeds)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actor.table.grad, expected_grad, atol=2e-7, rtol=2e-5)


def test_zero_seed_skips_all_second_pass_model_calls():
    actor, data = _fixture()
    actor._prepare_router_prefix_plan(data.batch)
    calls = actor._backward_router_candidate_grad(data.batch, [14, 15], 0.7, torch.zeros(5, 4))
    assert calls == 0
    assert actor.forward_calls == 0
    assert actor.table.grad is None


def test_zero_seed_pruning_preserves_remaining_action_gradients():
    actor, data = _fixture(candidate_batch=2)
    actor._prepare_router_prefix_plan(data.batch)
    seeds = torch.zeros(5, 4)
    seeds[1, 2] = 0.3
    seeds[4, 3] = -0.7
    actor.config['router_entropy_skip_zero_grad'] = False
    actor._backward_router_candidate_grad(data.batch, [14, 15], 0.7, seeds)
    expected = actor.table.grad.clone()
    old_calls = actor.forward_calls
    actor.table.grad = None
    actor.forward_calls = 0
    actor.config['router_entropy_skip_zero_grad'] = True
    actor._backward_router_candidate_grad(data.batch, [14, 15], 0.7, seeds)
    torch.testing.assert_close(actor.table.grad, expected, atol=2e-7, rtol=2e-5)
    assert actor.forward_calls < old_calls


def test_dropout_fallback_preserves_second_pass_schedule_even_for_zero_seeds():
    actor, data = _fixture()
    actor.actor_module.config.attention_dropout = 0.1
    actor._prepare_router_prefix_plan(data.batch)
    actor._backward_router_candidate_grad(data.batch, [14, 15], 0.7, torch.zeros(5, 4))
    assert actor.forward_calls > 0
    torch.testing.assert_close(actor.table.grad, torch.zeros_like(actor.table))


def test_multi_target_normalization_matches_repeated_full_softmax():
    actor, _ = _fixture()
    logits = torch.randn(3, 32, requires_grad=True)
    positions = torch.tensor([0, 0, 0, 2, 2])
    labels = torch.tensor([4, 5, 6, 7, 8])
    seeds = torch.tensor([0.1, -0.2, 0.3, 0.4, -0.5])
    expected = logits[positions].log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1)
    actual = actor._router_multi_target_log_probs(logits, positions, labels)
    torch.testing.assert_close(actual, expected)
    expected_grad, = torch.autograd.grad((expected * seeds).sum(), logits, retain_graph=True)
    actual_grad, = torch.autograd.grad((actual * seeds).sum(), logits)
    torch.testing.assert_close(actual_grad, expected_grad)


def test_tree_chunk_packing_matches_full_candidate_scores_and_gradients():
    actor, data = _fixture(candidate_batch=2)
    actor._prepare_router_prefix_plan(data.batch)
    # Compare against the existing cumulative causal scorer before enabling
    # the packed-tree batch interface. This covers actual production packing,
    # token positions, query indices, and scattering across multiple questions.
    seeds = torch.randn(5, 4)
    expected = actor._forward_router_candidate_z(data.batch, [14, 15], 0.7)
    expected_grad, = torch.autograd.grad((expected * seeds).sum(), actor.table)
    actor.config['router_entropy_skip_zero_grad'] = False
    data.batch['entropy_use_tree'] = True

    def tree_forward(batch, temperature, calculate_entropy=False):
        meta = batch['router_tree']
        embeddings = actor.table[batch['input_ids'].squeeze(0)]
        hidden = torch.zeros_like(embeddings)
        for start, end in zip(meta['prefix_cu'][:-1], meta['prefix_cu'][1:]):
            indices = meta['prefix_indices'][start:end]
            hidden = hidden.index_copy(0, indices, embeddings[indices].cumsum(0))
        for node, start, end in zip(meta['branch_indices'], meta['branch_cu'][:-1], meta['branch_cu'][1:]):
            hidden = hidden.index_copy(0, node.reshape(1), embeddings[meta['branch_keys'][start:end]].sum(0, keepdim=True))
        positions = batch['router_query_positions']
        logp = actor._router_multi_target_log_probs(hidden / temperature, positions, batch['router_score_tokens'])
        return None, logp

    actor._forward_micro_batch = tree_forward
    actual = actor._forward_router_candidate_z(data.batch, [14, 15], 0.7)
    actor._backward_router_candidate_grad(data.batch, [14, 15], 0.7, seeds)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actor.table.grad, expected_grad, atol=2e-7, rtol=2e-5)
