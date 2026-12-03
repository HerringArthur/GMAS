"""Differentiable shared-prefix FlashAttention for router action trees.

The context spans both forward and backward, including checkpoint recomputation.
No KV is detached or cached across optimizer steps. Prompt attention is evaluated
once; each short branch queries the shared KV plus its own ancestors. Indexed
KV gathers sum branch gradients into the shared prompt automatically.
"""

import os
from contextlib import contextmanager
from threading import RLock


_active_tree = None
_tree_lock = RLock()


@contextmanager
def router_tree_context(tree):
    # A process-wide context is deliberate: checkpoint recomputation can execute
    # on an autograd thread where Python ContextVars are not propagated. Actor
    # forward/backward calls must remain serialized within each worker process.
    global _active_tree
    with _tree_lock:
        previous = _active_tree
        _active_tree = tree
        try:
            yield
        finally:
            _active_tree = previous


def active_router_tree():
    return _active_tree


def tree_flash_attention(query, key, value, tree, *, dropout=0.0,
                         softmax_scale=None, softcap=None, deterministic=None,
                         target_dtype=None, sliding_window=None, is_causal=True, **kwargs):
    import torch
    from flash_attn import flash_attn_varlen_func

    if dropout or sliding_window or not is_causal:
        raise ValueError("Router tree attention requires zero dropout and full causal attention")
    if query.shape[0] != 1 or query.shape[1] != tree["total_tokens"]:
        raise ValueError("Router tree attention received an incompatible packed batch")
    if query.dtype == torch.float32:
        dtype = target_dtype or torch.get_autocast_dtype("cuda")
        query, key, value = (tensor.to(dtype) for tensor in (query, key, value))
    q, k, v = (tensor.squeeze(0) for tensor in (query, key, value))
    if deterministic is None:
        deterministic = os.environ.get("FLASH_ATTENTION_DETERMINISTIC", "0") == "1"
    options = dict(dropout_p=0.0, softmax_scale=softmax_scale, deterministic=deterministic)
    if softcap is not None:
        options["softcap"] = softcap
    prefix = tree["prefix_indices"]
    prefix_output = flash_attn_varlen_func(
        q[prefix], k[prefix], v[prefix],
        tree["prefix_cu"], tree["prefix_cu"], tree["max_prefix"], tree["max_prefix"],
        causal=True, **options,
    )
    output = torch.zeros_like(q).index_copy(0, prefix, prefix_output)
    branch = tree["branch_indices"]
    if branch.numel():
        keys = tree["branch_keys"]
        branch_output = flash_attn_varlen_func(
            q[branch], k[keys], v[keys], tree["branch_q_cu"], tree["branch_cu"],
            1, tree["max_branch"], causal=False, **options,
        )
        output = output.index_copy(0, branch, branch_output)
    tree["attention_calls"] += 1
    return output.unsqueeze(0)
