"""Autograd/checkpoint checks of the production tree attention dispatcher.

A differentiable CPU stand-in for the FA2 varlen kernel lets these tests run
without a GPU. The optional CUDA test also exercises the real FA2 kernel.
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
from torch.utils.checkpoint import checkpoint


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[3] / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plan = load_module('tree_plan', 'verl/utils/router_entropy.py')
backend = load_module('tree_backend', 'verl/utils/router_tree_attention.py')


def reference_varlen(q, k, v, cuq, cuk, maxq, maxk, causal, softmax_scale=None, **kwargs):
    outputs = []
    for qa, qb, ka, kb in zip(cuq[:-1], cuq[1:], cuk[:-1], cuk[1:]):
        query = q[qa:qb].transpose(0, 1)
        key = k[ka:kb].repeat_interleave(q.shape[1] // k.shape[1], dim=1).transpose(0, 1)
        value = v[ka:kb].repeat_interleave(q.shape[1] // v.shape[1], dim=1).transpose(0, 1)
        scores = query @ key.transpose(-1, -2) * (softmax_scale or q.shape[-1] ** -0.5)
        if causal:
            visible = torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool).tril()
            scores = scores.masked_fill(~visible, float('-inf'))
        outputs.append((scores.softmax(-1) @ value).transpose(0, 1))
    return torch.cat(outputs)


def tensor_layout(device):
    trees = [plan.plan_action_tree(((4,), (5, 6), (7, 8))), plan.plan_action_tree(((9, 10, 11), (9, 12)))]
    layout = plan.build_tree_layout([3, 2], trees)
    meta = {key: torch.tensor(layout[key], device=device, dtype=torch.long)
            for key in ('prefix_indices', 'branch_indices', 'branch_keys')}
    meta.update({key: torch.tensor(layout[key], device=device, dtype=torch.int32)
                 for key in ('prefix_cu', 'branch_cu')})
    meta.update(branch_q_cu=torch.arange(len(layout['branch_indices']) + 1, device=device, dtype=torch.int32),
                max_prefix=3, max_branch=max(b-a for a,b in zip(layout['branch_cu'], layout['branch_cu'][1:])),
                total_tokens=layout['total_tokens'], attention_calls=0)
    visible = torch.zeros(layout['total_tokens'], layout['total_tokens'], device=device, dtype=torch.bool)
    for a,b in zip(layout['prefix_cu'], layout['prefix_cu'][1:]):
        indices = layout['prefix_indices'][a:b]
        for i, index in enumerate(indices):
            visible[index, indices[:i+1]] = True
    for node,a,b in zip(layout['branch_indices'], layout['branch_cu'], layout['branch_cu'][1:]):
        visible[node, layout['branch_keys'][a:b]] = True
    return meta, visible


def compare_attention(device, dtype, use_checkpoint):
    torch.manual_seed(11)
    meta, visible = tensor_layout(device)
    n = meta['total_tokens']
    q = torch.randn(1, n, 4, 16, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(1, n, 2, 16, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(1, n, 2, 16, device=device, dtype=dtype, requires_grad=True)
    seed = torch.randn_like(q)
    qr = q.squeeze(0).transpose(0, 1)
    kr = k.squeeze(0).repeat_interleave(2, dim=1).transpose(0, 1)
    vr = v.squeeze(0).repeat_interleave(2, dim=1).transpose(0, 1)
    scores = (qr @ kr.transpose(-1, -2) / 4).masked_fill(~visible, float('-inf'))
    expected = (scores.softmax(-1) @ vr).transpose(0, 1).unsqueeze(0)
    expected_grad = torch.autograd.grad((expected * seed).sum(), (q,k,v))

    def forward(q, k, v):
        tree = backend.active_router_tree()
        assert tree is not None
        return backend.tree_flash_attention(q, k, v, tree)

    with backend.router_tree_context(meta):
        actual = checkpoint(forward, q,k,v, use_reentrant=False) if use_checkpoint else forward(q,k,v)
        actual_grad = torch.autograd.grad((actual * seed).sum(), (q,k,v))
    assert backend.active_router_tree() is None
    tolerance = 0.025 if dtype == torch.bfloat16 else 1e-10
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    for actual_g, expected_g in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual_g, expected_g, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize('use_checkpoint', [False, True])
def test_tree_attention_values_and_gradients_on_cpu(monkeypatch, use_checkpoint):
    monkeypatch.setitem(sys.modules, 'flash_attn', SimpleNamespace(flash_attn_varlen_func=reference_varlen))
    compare_attention('cpu', torch.float64, use_checkpoint)


def test_context_is_restored_on_exception():
    with pytest.raises(RuntimeError), backend.router_tree_context({}):
        raise RuntimeError('test')
    assert backend.active_router_tree() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA and FlashAttention')
def test_real_flash_attention_and_checkpoint_gradients():
    pytest.importorskip('flash_attn')
    compare_attention('cuda', torch.bfloat16, True)
