"""Optional end-to-end FA2/model/checkpoint regression, without downloads.

Run in the training environment with pytest. This uses a tiny random Qwen2;
no experiment, optimizer step, dataset, or pretrained checkpoint is launched.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA/FA2')


@pytest.mark.parametrize('checkpointing', [False, True])
def test_qwen_tree_loss_and_parameter_gradients_match_full_candidates(checkpointing):
    pytest.importorskip('flash_attn')
    transformers = pytest.importorskip('transformers')
    from verl.models.transformers.monkey_patch import apply_monkey_patch
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    torch.manual_seed(43)
    config = transformers.Qwen2Config(
        vocab_size=64, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        attention_dropout=0.0, use_sliding_window=False, max_position_embeddings=128,
    )
    config._attn_implementation = 'flash_attention_2'
    model = transformers.Qwen2ForCausalLM(config).to(device='cuda', dtype=torch.bfloat16).train()
    apply_monkey_patch(model, use_remove_padding=True, ulysses_sp_size=1)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    actor = DataParallelPPOActor.__new__(DataParallelPPOActor)
    actor.actor_module = model
    actor.config = {'router_entropy_micro_batch_size_per_gpu': 8,
                    'router_entropy_max_token_len_per_gpu': 1024,
                    'router_entropy_share_prefixes': False}
    actor.use_remove_padding = True
    actor.use_ulysses_sp = False
    actor.ulysses_sequence_parallel_size = 1
    actor.use_fused_kernels = False
    actor.response_only_logits = True
    actor.device_name = 'cuda'
    ids = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]], device='cuda')
    candidates = torch.tensor([[[7, 0], [8, 0], [9, 10], [11, 12]]], device='cuda').repeat(2, 1, 1)
    data = SimpleNamespace(
        batch={'input_ids': ids, 'attention_mask': ids.ne(0).long(), 'responses': ids[:, -2:],
               'entropy_cand_ids': candidates, 'entropy_cand_mask': candidates.ne(0),
               'entropy_weight': torch.tensor([0.5, 0.5], device='cuda'),
               'entropy_qid': torch.zeros(2, device='cuda', dtype=torch.long)},
        meta_info={'router_entropy_route_ids': [13, 14], 'router_entropy_Q': 1,
                   'router_entropy_tau': 1.1, 'router_entropy_beta': 0.3},
        non_tensor_batch={'wg_id': ['router']},
    )
    reference = actor._router_entropy_step(data, 0.7)
    gradients = {name: param.grad.clone() for name, param in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    actor.config['router_entropy_share_prefixes'] = True
    actor.config['router_entropy_share_prompt'] = True
    actual = actor._router_entropy_step(data, 0.7)
    assert actual['actor/router/router_entropy_prompt_sharing'] == 1
    assert actual['actor/router/router_entropy_loss'] == pytest.approx(reference['actor/router/router_entropy_loss'], abs=2e-3)
    for name, param in model.named_parameters():
        # BF16 reductions can differ when repeated prefixes become shared.
        torch.testing.assert_close(param.grad, gradients[name], atol=2e-3, rtol=0.03, msg=name)
