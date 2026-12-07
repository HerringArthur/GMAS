# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Single Process Actor
"""

import itertools
import inspect
import logging
import math
import os
import time
from contextlib import nullcontext
from typing import Tuple

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss, kl_penalty
from verl.utils.debug import GPUMemoryLogger
from verl.utils.device import get_device_name, get_torch_device, is_cuda_available, is_npu_available
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.model import compute_position_id_with_mask
from verl.utils.py_functional import append_to_dict
from verl.utils.router_entropy import plan_action_prefixes, plan_action_tree, plan_token_batches, build_tree_layout
from verl.utils.router_tree_attention import router_tree_context
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad_and_slice_inputs, ulysses_pad
from verl.workers.actor import BasePPOActor

if is_cuda_available:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import index_first_axis, pad_input, rearrange, unpad_input


__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _loss_normalizer(response_mask, loss_agg_mode):
    """Count the actual mini-batch denominator, accounting for FSDP averaging.

    Ulysses peers hold identical masks. Reducing over all FSDP ranks and
    dividing by their world size also cancels that replication.
    """
    if loss_agg_mode == "seq-mean-token-sum-norm":
        # agg_loss uses a fixed response-length divisor and is additive.
        return None
    if loss_agg_mode == "token-mean":
        count = response_mask.sum().to(dtype=torch.float32)
    elif loss_agg_mode in ("seq-mean-token-sum", "seq-mean-token-mean"):
        count = response_mask.new_tensor(response_mask.shape[0], dtype=torch.float32)
    else:
        raise ValueError(f"Invalid loss_agg_mode: {loss_agg_mode}")

    world_size = 1
    if torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size()
        torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.SUM)
    return count.clamp_min(1) / world_size


def _micro_batch_loss_scale(response_mask, loss_agg_mode, normalizer):
    if normalizer is None:
        return 1.0
    count = response_mask.sum() if loss_agg_mode == "token-mean" else response_mask.shape[0]
    return count / normalizer


def _normalized_action_entropy(z, cand_valid):
    """z (n, K) float，cand_valid (n, K) bool → 按可用动作数归一化的熵 h (n,) fp32。

    全空候选行（num_actions=0）在 softmax 之前处理：log_softmax(全 -inf) 会得到 NaN（0*NaN
    仍是 NaN），随后 scatter_add_ 会污染该行 qid 对应的题目熵、使 sum_u_h<tau 误判为 False。
    这里把空行的 -inf 换成有限值，softmax 后熵归零；再乘 (num_actions>0) 的浮点掩码（0*h
    仍是 MulBackward）既保证有限零值、又保留计算图，避免其 backward 退化为 no-op 破坏归约。
    """
    z32 = z.float().masked_fill(~cand_valid, float("-inf"))
    num_actions = cand_valid.sum(-1)
    empty = num_actions == 0
    z32 = z32.masked_fill(empty.unsqueeze(-1), 0.0)
    log_p = torch.log_softmax(z32, dim=-1)
    p = log_p.exp()
    h_unnorm = -(p * log_p.masked_fill(~cand_valid, 0.0)).sum(-1)
    denom = num_actions.float().log().clamp_min(1e-12)
    h = h_unnorm / denom
    return h * (num_actions > 0).float()


class DataParallelPPOActor(BasePPOActor):
    def __init__(self, config, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        print(f"Actor use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        print(f"Actor use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1
        self.response_only_logits = self.config.get("response_only_logits", False)
        if self.response_only_logits:
            # Keep the forward call inside FSDP so gathering/backward hooks run.
            model = getattr(actor_module, "_fsdp_wrapped_module", actor_module)
            if self.use_fused_kernels or self.use_ulysses_sp:
                raise ValueError("response_only_logits requires unfused logits and sequence parallel size 1")
            if "logits_to_keep" not in inspect.signature(model.forward).parameters:
                raise ValueError("response_only_logits requires a model with logits_to_keep support")

        self.use_torch_compile = self.config.get("use_torch_compile", True)  # use torch compile by default
        print(f"Actor use_torch_compile={self.use_torch_compile}")
        self.compute_entropy_from_logits = (
            torch.compile(verl_F.entropy_from_logits, dynamic=True)
            if self.use_torch_compile
            else verl_F.entropy_from_logits
        )
        if self.use_torch_compile:
            self._warmup_compiled_entropy(actor_module)
        self.device_name = get_device_name()

    def _warmup_compiled_entropy(self, actor_module):
        """Prime the compiled entropy graph at init instead of during the first update.

        The first call of a torch.compile'd function performs dynamo tracing,
        inductor/triton codegen, first-call autotuning (do_bench) and the first
        CUDA module loads. Doing that during the first training step, where the
        forward and backward graphs are first called concurrently from two
        threads while the rollout engines are active on the same GPU, can
        deadlock/livelock under lazy CUDA module loading (torch 2.6 defaults
        CUDA_MODULE_LOADING=LAZY) and hangs the whole update forever with no
        error and no NCCL timeout. Warming up at init moves all of that work
        into a quiet, serial phase, so later calls are pure cache hits.
        """
        try:
            config = getattr(actor_module, "config", None)
            vocab_size = getattr(config, "vocab_size", None) if config is not None else None
            device = next(actor_module.parameters()).device
            if not vocab_size or device.type != "cuda":
                return
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                dummy = torch.zeros(2, vocab_size, device=device, dtype=torch.bfloat16, requires_grad=True)
                self.compute_entropy_from_logits(dummy).sum().backward()
            print(f"Actor compiled entropy warm-up done (vocab={vocab_size})")
        except Exception as e:
            print(f"Actor compiled entropy warm-up skipped ({e}); first-step compilation will run during training")

    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
        """
        if "router_tree" in micro_batch:
            return self._forward_router_tree_batch(micro_batch, temperature)
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0)

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 3, seqlen) -> (3, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices).transpose(0, 1).unsqueeze(1)  # (3, bsz, seqlen) -> (3, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = "multi_modal_inputs" in micro_batch
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature

                output_indices = indices
                if self.response_only_logits:
                    # Predict each response token from its preceding position.
                    # Keep the exact positions of the original pad/slice, including
                    # masked slots, so both values and loss gradients are preserved.
                    columns = indices.remainder(seqlen)
                    keep = ((columns >= seqlen - response_length - 1) & (columns < seqlen - 1)).nonzero(as_tuple=True)[0]
                    extra_args["logits_to_keep"] = keep
                    output_indices = indices[keep]
                    input_ids_rmpad_rolled = input_ids_rmpad_rolled[keep]

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    if "router_score_tokens" in micro_batch:
                        return None, self._router_query_log_probs(logits_rmpad, output_indices, micro_batch)

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outpus_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outpus_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=output_indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=output_indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                if self.response_only_logits:
                    extra_args["logits_to_keep"] = torch.arange(
                        seqlen - response_length - 1, seqlen - 1, device=input_ids.device
                    )
                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    if not self.response_only_logits:
                        logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    if "router_score_tokens" in micro_batch:
                        return None, self._router_query_log_probs(logits, None, micro_batch)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)

            return entropy, log_probs

    def _router_query_log_probs(self, logits, packed_indices, micro_batch):
        """Read arbitrary next-token probabilities at shared causal prefixes.

        Repeated query positions can have different target tokens; normalize
        their vocabulary logits once and gather all requested targets.
        """
        tokens = micro_batch["router_score_tokens"]
        if tokens.numel() == 0:
            # An empty rank still participates in the model backward and FSDP
            # collectives. The empty view retains the connection to the model.
            return logits[..., 0].reshape(-1)[:0].float()
        rows, offsets = micro_batch["router_score_positions"].unbind(-1)
        if packed_indices is None:
            positions = rows * logits.shape[1] + offsets
            flat_logits = logits.reshape(-1, logits.shape[-1])
        else:
            seqlen = micro_batch["input_ids"].shape[1]
            response_len = micro_batch["responses"].shape[1]
            positions = rows * seqlen + seqlen - response_len - 1 + offsets
            positions = torch.searchsorted(packed_indices, positions)
            flat_logits = logits
        return self._router_multi_target_log_probs(flat_logits, positions, tokens)

    def _router_multi_target_log_probs(self, logits, positions, tokens):
        # Normalize each distinct causal context once in fp32. Repeated targets
        # only gather scalars, without duplicating a full vocabulary-sized row.
        unique, inverse = torch.unique(positions, sorted=True, return_inverse=True)
        log_probs = torch.log_softmax(logits[unique].float(), dim=-1)
        return log_probs[inverse, tokens]

    def _prepare_router_prefix_plan(self, sub_batch):
        """Share prefix logits only for supported deterministic causal models.

        Separate stochastic forwards can use different dropout masks. Sharing
        those logits would change the entropy objective, so keep the ordinary
        full-candidate path when model dropout or an unsupported backend is used.
        """
        for key in ("entropy_path_indices", "entropy_path_targets", "entropy_trees", "entropy_use_tree"):
            sub_batch.pop(key, None)
        if (not self.config.get("router_entropy_share_prefixes", True)
                or self.use_fused_kernels or self.use_ulysses_sp):
            return
        model = getattr(self.actor_module, "_fsdp_wrapped_module", self.actor_module)
        config = getattr(model, "config", None)
        if config is None or getattr(config, "model_type", None) not in {"qwen2", "qwen3", "llama"}:
            return
        for name in ("attention_dropout", "hidden_dropout", "hidden_dropout_prob", "attention_probs_dropout_prob"):
            if getattr(config, name, 0.0):
                return
        for module in model.modules():
            if isinstance(module, torch.nn.modules.dropout._DropoutNd) and module.p:
                return

        cand_ids = sub_batch["entropy_cand_ids"]
        masks = sub_batch["entropy_cand_mask"].to(torch.bool)
        _, K, M = cand_ids.shape
        # Copy only the tiny candidate metadata to CPU, once per entropy call.
        token_rows = cand_ids.detach().cpu().tolist()
        mask_rows = masks.detach().cpu().tolist()
        paths, targets, trees = [], [], []
        for row, (tokens, valid) in enumerate(zip(token_rows, mask_rows)):
            # The ordinary path also accepts unusual masks with internal gaps.
            if any(mask != [True] * sum(mask) + [False] * (M - sum(mask)) for mask in valid):
                return
            candidates = tuple(tuple(ids[:sum(mask)]) for ids, mask in zip(tokens, valid))
            trees.append(plan_action_tree(candidates))
            representatives, queries = plan_action_prefixes(candidates)
            row_targets = [[[-1] * K for _ in range(M)] for _ in representatives]
            for path, offset, token, action in queries:
                row_targets[path][offset][action] = token
            paths.extend(row * K + action for action in representatives)
            targets.extend(row_targets)
        sub_batch["entropy_path_indices"] = torch.tensor(paths, device=cand_ids.device, dtype=torch.long)
        sub_batch["entropy_path_targets"] = torch.tensor(targets, device=cand_ids.device, dtype=torch.long).reshape(-1, M, K)
        sub_batch["entropy_trees"] = trees
        # This backend uses the existing patched FA2 entry point and keeps all
        # model calls inside FSDP. Other model/backends use representative paths.
        sub_batch["entropy_use_tree"] = bool(
            self.config.get("router_entropy_share_prompt", True)
            and getattr(self, "use_remove_padding", False)
            and getattr(model, "_router_tree_attention_patched", False)
            and getattr(config, "_attn_implementation", None) == "flash_attention_2"
            and not getattr(config, "use_sliding_window", False)
            and (getattr(config, "sliding_window", None) is None
                 or getattr(config, "use_sliding_window", None) is False)
            and not getattr(config, "rope_scaling", None)
            and is_cuda_available
        )

    def _clip_gradients(self, max_norm):
        """Clip the actor's current gradients and return the pre-clip norm."""
        if isinstance(self.actor_module, FSDP):
            return self.actor_module.clip_grad_norm_(max_norm=max_norm)
        if FSDPModule is not None and isinstance(self.actor_module, FSDPModule):
            return fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=max_norm)
        return torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=max_norm)

    def _current_grad_norm(self):
        """Use the optimizer's sharding-aware norm with an unbounded clip."""
        norm = self._clip_gradients(float("inf"))
        if hasattr(norm, "full_tensor"):  # FSDP2 may return a DTensor scalar
            norm = norm.full_tensor()
        return float(norm)

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        grad_norm = self._clip_gradients(self.config.grad_clip)

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_micro_batches = data.batch.batch_size[0] // micro_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
        elif use_dynamic_bsz:
            # split using dynamic bsz
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(micro_batch, temperature=temperature, calculate_entropy=calculate_entropy)
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]
            if entropys is not None:
                entropys = entropys[revert_indices]

        return log_probs, entropys

    def _router_chunk_schedule(self, lengths, device):
        batches = list(plan_token_batches(
            lengths,
            int(self.config.get("router_entropy_micro_batch_size_per_gpu", 8)),
            int(self.config.get("router_entropy_max_token_len_per_gpu", 32768)) * self.ulysses_sequence_parallel_size,
            self.config.get("router_entropy_sort_by_length", True),
        ))
        count = torch.tensor([len(batches)], device=device, dtype=torch.long)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MAX)
        # FSDP needs matching forward/backward counts, not matching local batch
        # shapes. Empty local calls use one zero-loss sequence.
        return batches + [()] * (int(count.item()) - len(batches))

    def _iter_router_tree_chunks(self, sub_batch, route_ids):
        ids = sub_batch["input_ids"]
        device = ids.device
        K = sub_batch["entropy_cand_ids"].shape[1]
        prompt_len = ids.shape[1] - sub_batch["responses"].shape[1]
        masks = sub_batch["attention_mask"][:, :prompt_len].bool()
        prompt_lengths = (masks.sum(-1) + len(route_ids)).tolist()
        trees = sub_batch["entropy_trees"]
        active = [i for i, tree in enumerate(trees) if tree[3]]
        # Bound decoder tokens, as for ordinary candidate batches. Branch KV
        # gathers are temporary per-layer buffers, not duplicated activations.
        costs = [prompt_lengths[i] + len(trees[i][0]) for i in active]
        route = torch.tensor(route_ids, device=device, dtype=torch.long)
        for slots in self._router_chunk_schedule(costs, device):
            rows = [active[slot] for slot in slots]
            selected_trees = [trees[row] for row in rows]
            selected_lengths = [prompt_lengths[row] for row in rows]
            if rows:
                inputs = [torch.cat((ids[row, :prompt_len][masks[row]], route,
                                     torch.tensor(trees[row][0], device=device, dtype=torch.long))) for row in rows]
            else:
                # Dummy ranks must still reach every FSDP forward/backward hook.
                inputs = [route if route.numel() else ids.new_zeros(1)]
                selected_lengths = [inputs[0].numel()]
                selected_trees = [plan_action_tree(())]
            layout = build_tree_layout(selected_lengths, selected_trees)
            tree = {key: torch.tensor(layout[key], device=device, dtype=torch.long)
                    for key in ("prefix_indices", "branch_indices", "branch_keys")}
            tree.update({key: torch.tensor(layout[key], device=device, dtype=torch.int32)
                         for key in ("prefix_cu", "branch_cu")})
            tree.update(
                branch_q_cu=torch.arange(len(layout["branch_indices"]) + 1, device=device, dtype=torch.int32),
                max_prefix=max(selected_lengths),
                max_branch=max((b - a for a, b in zip(layout["branch_cu"], layout["branch_cu"][1:])), default=0),
                total_tokens=layout["total_tokens"], attention_calls=0,
            )
            query_indices = [rows[row] * K + action for row, action in layout["query_actions"]]
            batch = {
                "input_ids": torch.cat(inputs).unsqueeze(0),
                "position_ids": torch.tensor([layout["positions"]], device=device, dtype=torch.long),
                "router_query_positions": torch.tensor(layout["query_positions"], device=device, dtype=torch.long),
                "router_score_tokens": torch.tensor(layout["query_tokens"], device=device, dtype=torch.long),
                "router_score_indices": torch.tensor(query_indices, device=device, dtype=torch.long),
                "router_tree": tree,
            }
            yield batch, None, batch["router_score_indices"]

    def _forward_router_tree_batch(self, batch, temperature):
        queries = batch["router_query_positions"]
        keep, inverse = torch.unique(queries, sorted=True, return_inverse=True)
        # Even an empty rank produces one logit row connected to every layer.
        if not keep.numel():
            keep = queries.new_zeros(1)
        extra = {"logits_to_keep": keep} if self.response_only_logits else {}
        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            output = self.actor_module(
                input_ids=batch["input_ids"], position_ids=batch["position_ids"],
                attention_mask=None, use_cache=False, **extra,
            )
            if batch["router_tree"]["attention_calls"] == 0:
                raise RuntimeError("Router tree FlashAttention hook was not invoked")
            logits = output.logits.squeeze(0)
            if not self.response_only_logits:
                logits = logits[keep]
            logits = logits / temperature
            if not queries.numel():
                return None, logits[:, 0][:0].float()
            return None, self._router_multi_target_log_probs(logits, inverse, batch["router_score_tokens"])

    def _iter_router_candidate_chunks(self, sub_batch, route_ids):
        """Score valid candidates in a common schedule across FSDP/SP ranks.

        Candidate batches have their own row/token limits, independent of PPO.
        Empty candidate slots are removed before scheduling. Ranks with fewer
        candidates execute zero-loss dummy slots so collective ordering agrees.
        Returned indices map scores/gradient seeds back to the (row, action)
        grid; unavailable actions keep their original mask and zero score.
        """
        if sub_batch.get("entropy_use_tree", False):
            yield from self._iter_router_tree_chunks(sub_batch, route_ids)
            return
        input_ids = sub_batch["input_ids"]
        attention_mask = sub_batch["attention_mask"]
        cand_ids = sub_batch["entropy_cand_ids"]            # (n, K, M)
        cand_mask = sub_batch["entropy_cand_mask"].to(torch.bool)
        _, K, M = cand_ids.shape
        resp_len = sub_batch["responses"].size(1)
        prompt_len = input_ids.size(1) - resp_len           # 固定 prompt 区长度 Pmax（已左填充）
        route = torch.tensor(route_ids, device=input_ids.device, dtype=torch.long)  # (R,)
        R = route.size(0)
        shared = "entropy_path_indices" in sub_batch
        active = sub_batch["entropy_path_indices"] if shared else cand_mask.any(dim=-1).reshape(-1).nonzero(as_tuple=True)[0]
        # Count the retained span rather than mask.sum(), also covering masks
        # with internal holes. Only the small scheduling metadata goes to CPU.
        columns = torch.arange(prompt_len, device=input_ids.device)
        first = (torch.where(attention_mask[:, :prompt_len].bool(), columns, prompt_len).amin(-1)
                 if prompt_len else torch.zeros(input_ids.shape[0], device=input_ids.device, dtype=torch.long))
        lengths = (prompt_len - first[active // K] + R + M).tolist()
        batches = self._router_chunk_schedule(lengths, input_ids.device)
        for slots in batches:
            selected_slots = torch.tensor(slots, device=input_ids.device, dtype=torch.long)
            selected = active[selected_slots]
            real_count = selected.numel()
            batch_rows = max(1, real_count)
            idx = torch.zeros(batch_rows, device=input_ids.device, dtype=torch.long)
            idx[:real_count] = selected
            i = idx // K
            c = idx % K

            p_mask = attention_mask[i, :prompt_len].clone()
            p_mask[real_count:] = 0
            used_columns = p_mask.to(torch.bool).any(dim=0).nonzero(as_tuple=True)[0]
            first_column = int(used_columns[0].item()) if used_columns.numel() else prompt_len
            prompt = input_ids[i, first_column:prompt_len]
            p_mask = p_mask[:, first_column:]
            cid = cand_ids[i, c]                            # (chunk, M)
            cmask = cand_mask[i, c].clone()
            cmask[real_count:] = False
            cand_input = torch.cat([prompt, route.expand(batch_rows, R), cid], dim=-1)
            cand_attn = torch.cat([
                p_mask,
                torch.ones(batch_rows, R, dtype=p_mask.dtype, device=input_ids.device),
                cmask.to(p_mask.dtype),
            ], dim=-1)
            cand_pos = compute_position_id_with_mask(cand_attn)  # cumsum(mask)-1，兼容左填充
            cand_batch = {"input_ids": cand_input, "attention_mask": cand_attn,
                          "position_ids": cand_pos, "responses": cid}
            if shared:
                targets = torch.full((batch_rows, M, K), -1, device=input_ids.device, dtype=torch.long)
                targets[:real_count] = sub_batch["entropy_path_targets"][selected_slots]
                query_rows, offsets, actions = (targets >= 0).nonzero(as_tuple=True)
                cand_batch["router_score_tokens"] = targets[query_rows, offsets, actions]
                cand_batch["router_score_positions"] = torch.stack([query_rows, offsets], dim=-1)
                cand_batch["router_score_indices"] = i[query_rows] * K + actions
            yield cand_batch, cmask, idx

    def _forward_router_candidate_z(self, sub_batch, route_ids, temperature):
        """逐候选块前向，返回动作分数 z (n, K)。caller 在 no_grad 下调用时 z 即 detach。"""
        n, K, _ = sub_batch["entropy_cand_ids"].shape
        z = torch.zeros(n * K, device=sub_batch["input_ids"].device, dtype=torch.float32)
        for cand_batch, cmask, idx in self._iter_router_candidate_chunks(sub_batch, route_ids):
            with router_tree_context(cand_batch["router_tree"]) if "router_tree" in cand_batch else nullcontext():
                _, log_probs = self._forward_micro_batch(cand_batch, temperature=temperature,
                                                         calculate_entropy=False)
            if "router_score_indices" in cand_batch:
                idx = cand_batch["router_score_indices"]
                scores = log_probs
            else:
                scores = log_probs.float().masked_fill(~cmask, 0.0).sum(dim=-1)
            z = z.scatter_add(0, idx, scores)
        return z.view(n, K)

    def _backward_router_candidate_grad(self, sub_batch, route_ids, temperature, grad_z):
        """逐候选块重算前向，用 ∂L/∂z 做种子反传并立即释放该块计算图。

        grad_z (n, K) 是熵损失对 z 的梯度（已在 detach 的 z 上求得）。每块只保留 chunk_cand 条
        候选的图，反传后即释放，避免把全部 n*K 条候选图留到统一 backward（否则反传显存不受
        microbatch 限制）。
        """
        # Compact only deterministic models: changing a stochastic chunk's
        # shape/order would invalidate the probe pass's RNG replay.
        if ("entropy_path_indices" in sub_batch
                and self.config.get("router_entropy_skip_zero_grad", True)):
            sub_batch = dict(sub_batch)
            sub_batch["entropy_cand_mask"] = sub_batch["entropy_cand_mask"] & (grad_z != 0).unsqueeze(-1)
            self._prepare_router_prefix_plan(sub_batch)
        grad_z_flat = grad_z.reshape(-1)
        calls = 0
        for cand_batch, cmask, idx in self._iter_router_candidate_chunks(sub_batch, route_ids):
            # Keep the tree active through backward: gradient checkpointing
            # recomputes attention inside this context, including FSDP hooks.
            with router_tree_context(cand_batch["router_tree"]) if "router_tree" in cand_batch else nullcontext():
                _, log_probs = self._forward_micro_batch(cand_batch, temperature=temperature,
                                                         calculate_entropy=False)
                if "router_score_indices" in cand_batch:
                    idx = cand_batch["router_score_indices"]
                    z_chunk = log_probs
                else:
                    z_chunk = log_probs.float().masked_fill(~cmask, 0.0).sum(dim=-1)
                (z_chunk * grad_z_flat[idx]).sum().backward()
            calls += 1
        return calls

    def _router_timestamp(self):
        if is_cuda_available or is_npu_available:
            get_torch_device().synchronize()
        return time.perf_counter()

    def _router_entropy_step(self, data, temperature):
        started = self._router_timestamp()
        b = data.batch
        route_ids = data.meta_info["router_entropy_route_ids"]
        Q = int(data.meta_info["router_entropy_Q"])            # bug #1：Q 由 driver 下发，不再本地 max
        tau = float(data.meta_info["router_entropy_tau"])      # bug #5：tau/beta 与 driver 同一来源
        wg_id = data.non_tensor_batch["wg_id"][0]
        sp = self.ulysses_sequence_parallel_size
        # bug #4：preprocess_data 已在 SP 组内复制数据；D 取 DP 世界大小，聚合后再除 sp 抵消重复
        world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        D = world // sp

        weight = b["entropy_weight"].to(torch.float32)          # 非 decision 行 = 0（零梯度）
        qid = b["entropy_qid"].to(torch.long)
        keys = ("input_ids", "attention_mask", "responses", "entropy_cand_ids", "entropy_cand_mask")
        # Rows with zero entropy weight contribute no score or gradient. Keep
        # only representative valid decisions, then pad every rank to the
        # same row count so FSDP/NCCL still execute identical candidate-call
        # schedules. This removes duplicated padding rows and invalid router
        # outputs from the expensive candidate forwards without changing the
        # weighted objective.
        row_keep = (weight > 0) & b["entropy_cand_mask"].to(torch.bool).any(dim=-1).any(dim=-1)
        local_rows = torch.tensor([int(row_keep.sum().item())], device=weight.device, dtype=torch.long)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(local_rows, op=torch.distributed.ReduceOp.MAX)
        target_rows = int(local_rows.item())
        if target_rows == 0:
            # All ranks agree on this branch. Normally Q == 0 is handled by
            # the driver; retain the objective if a zero-weight batch arrives.
            return {
                f"actor/{wg_id}/router_entropy_loss": max(tau, 0.0),
                f"actor/{wg_id}/router_entropy_below_tau": Q if tau > 0 else 0,
            }
        row_idx = torch.nonzero(row_keep, as_tuple=False).flatten()

        def _pack_rows(value):
            selected = value.index_select(0, row_idx)
            pad_rows = target_rows - selected.shape[0]
            if pad_rows <= 0:
                return selected
            pad_shape = (pad_rows, *selected.shape[1:])
            return torch.cat([selected, torch.zeros(pad_shape, dtype=value.dtype, device=value.device)], dim=0)

        sub_batch = {k: _pack_rows(b[k]) for k in keys}
        weight = _pack_rows(weight.unsqueeze(-1)).squeeze(-1)
        qid = _pack_rows(qid.unsqueeze(-1)).squeeze(-1).to(torch.long)
        cand_valid = sub_batch["entropy_cand_mask"].to(torch.bool).any(dim=-1)   # (n_local, K)
        self._prepare_router_prefix_plan(sub_batch)

        # bug #3(补丁)：两遍前向须对应同一熵目标。train() 下 dropout 会抽样不同掩码，故记录 RNG 状态、
        # 反传前恢复，让阈值判断与梯度反传使用同一批 dropout 掩码。不能用 eval()——那会连带关掉 Qwen3
        # 的梯度检查点（检查点仅在 gradient_checkpointing and self.training 时启用），反传退化为保留
        # 完整激活，可能 OOM。
        cpu_rng = torch.random.get_rng_state()
        rng_device = get_torch_device() if is_cuda_available or is_npu_available else None
        device_rng = rng_device.get_rng_state() if rng_device is not None else None

        prepared = self._router_timestamp()
        # (1) no_grad 逐候选块前向得 detach 的 z，聚合题目级平均熵 h̄_q → 阈值开关 m_q
        with torch.no_grad():
            z_all = self._forward_router_candidate_z(sub_batch, route_ids, temperature)
            h_all = _normalized_action_entropy(z_all, cand_valid)
            sum_u_h = torch.zeros(Q, device=weight.device, dtype=torch.float32)
            sum_u_h.scatter_add_(0, qid, weight * h_all)
        scored = self._router_timestamp()
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(sum_u_h, op=torch.distributed.ReduceOp.SUM)
            sum_u_h = sum_u_h / sp
        m = (sum_u_h < tau)                                     # (Q,)

        # ∂L/∂z：在 detach 的 z 上做轻量 autograd（softmax/熵只涉及 n_local×K 个浮点），
        # 得到逐候选的梯度种子，供下面分块重算反传。
        z_node = z_all.clone().requires_grad_(True)
        h_node = _normalized_action_entropy(z_node, cand_valid)
        loss_node = -(D / Q) * (m[qid].float() * weight * h_node).sum()
        loss_node.backward()
        grad_z = z_node.grad                                   # (n_local, K)

        # (2) 恢复 RNG，逐候选块重算前向 + 种子反传；每块反传后即释放图，反传显存压到 microbatch
        torch.random.set_rng_state(cpu_rng)
        if device_rng is not None:
            rng_device.set_rng_state(device_rng)
        seeded = self._router_timestamp()
        backward_calls = self._backward_router_candidate_grad(sub_batch, route_ids, temperature, grad_z)
        finished = self._router_timestamp()

        # Unweighted entropy hinge. Beta sets the budget at gradient merge time.
        with torch.no_grad():
            real_loss = torch.clamp(tau - sum_u_h, min=0.0).mean()
        return {
            f"actor/{wg_id}/router_entropy_loss": real_loss.item(),
            f"actor/{wg_id}/router_entropy_below_tau": int(m.sum().item()),
            f"actor/{wg_id}/router_entropy_prefix_sharing": int("entropy_path_indices" in sub_batch),
            f"actor/{wg_id}/router_entropy_prompt_sharing": int(sub_batch.get("entropy_use_tree", False)),
            f"actor/{wg_id}/router_entropy_backward_calls": backward_calls,
            f"actor/{wg_id}/router_entropy_nonzero_grad_candidates": int((grad_z != 0).sum().item()),
            f"actor/{wg_id}/router_entropy_prepare_seconds": prepared - started,
            f"actor/{wg_id}/router_entropy_score_seconds": scored - prepared,
            f"actor/{wg_id}/router_entropy_seed_seconds": seeded - scored,
            f"actor/{wg_id}/router_entropy_backward_seconds": finished - seeded,
            f"actor/{wg_id}/router_entropy_total_seconds": finished - started,
            f"actor/{wg_id}/router_entropy_local_trees": (
                sum(bool(tree[3]) for tree in sub_batch["entropy_trees"])
                if sub_batch.get("entropy_use_tree", False) else 0
            ),
            f"actor/{wg_id}/router_entropy_local_candidates": int(cand_valid.sum().item()),
            f"actor/{wg_id}/router_entropy_local_paths": (
                sub_batch["entropy_path_indices"].numel() if "entropy_path_indices" in sub_batch
                else int(cand_valid.sum().item())
            ),
        }

    def _snapshot_param_grads(self):
        """Copy the gradient currently accumulated on the actor parameters.

        The router-entropy term re-forwards every router row x K candidates
        twice (probe pass + seeded backward). Differentiating it once and
        replaying the result on each optimizer step keeps the per-step
        coefficient intact without paying that cost again.
        """
        return [
            (param, param.grad.detach().clone())
            for param in self.actor_module.parameters()
            if param.requires_grad and param.grad is not None
        ]

    def _accumulate_param_grads(self, snapshot, scale=1.0):
        """Add a snapshot produced by ``_snapshot_param_grads`` to live grads."""
        for param, grad in snapshot:
            if param.grad is None:
                param.grad = grad.mul(scale)
            else:
                param.grad.add_(grad, alpha=scale)

    def _merge_router_entropy_grads(self, snapshot, entropy_norm, beta, metrics, wg_id):
        """Cap the entropy contribution using this mini-batch's completed PPO gradient."""
        ppo_norm = self._current_grad_norm()
        budget = beta * ppo_norm
        scale = min(1.0, budget / entropy_norm) if entropy_norm > 0 else 0.0
        if not math.isfinite(entropy_norm):
            # Preserve nonfinite gradients for the optimizer's skip check.
            scale = 1.0
        if scale:
            self._accumulate_param_grads(snapshot, scale)
        append_to_dict(metrics, {
            f"actor/{wg_id}/router_entropy_grad_norm": entropy_norm,
            f"actor/{wg_id}/router_entropy_grad_budget": budget,
            f"actor/{wg_id}/router_entropy_grad_scale": scale,
        })

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        wg_id = data.non_tensor_batch['wg_id'][0]

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        multi_turn = data.meta_info.get("multi_turn", False)

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
        metric_role_names = data.meta_info.get("metric_role_names", [])
        role_loss_totals = None
        if metric_role_names:
            select_keys.append("metric_role_index")
            role_loss_totals = torch.zeros(
                (len(metric_role_names), 2), dtype=torch.float64,
                device=get_torch_device().current_device(),
            )
        if multi_turn:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        # entropy_* 不加进 select_keys：它们只需待在 full_data.batch，由 _router_entropy_step(full_data) 直接读；
        # 加进去只会让 dataloader 把 (n,K,M) 的 entropy_cand_ids 也切进每个 minibatch，白耗拷贝。
        full_data = data
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if self.config.use_adaptive_ppo_mini_batch_size:
            self.config.ppo_mini_batch_size = data.meta_info.get(f"{wg_id}/ppo_mini_batch_size", self.config.ppo_mini_batch_size)

        if self.config.ppo_mini_batch_size <= 0:
            raise ValueError("ppo_mini_batch_size must be positive")
        if has_multi_modal_inputs or not self.config.use_dynamic_bsz:
            if not self.config.ppo_micro_batch_size_per_gpu or self.config.ppo_micro_batch_size_per_gpu <= 0:
                raise ValueError("ppo_micro_batch_size_per_gpu must be positive")

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        if has_multi_modal_inputs:
            non_tensor_select_keys = ["multi_modal_inputs"]
            selected = data.select(select_keys, non_tensor_select_keys)
            dataloader = [
                selected[start : start + self.config.ppo_mini_batch_size]
                for start in range(0, len(selected), self.config.ppo_mini_batch_size)
            ]
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        metrics = {}
        router_entropy_enabled = full_data.meta_info.get(f"{wg_id}/router_entropy_enabled", False)
        if router_entropy_enabled:
            beta = float(full_data.meta_info["router_entropy_beta"])
            if not math.isfinite(beta) or beta < 0:
                raise ValueError("router_entropy_beta must be a finite, nonnegative gradient budget ratio")
            router_entropy_enabled = beta > 0
        # Re-running the router-entropy term per inner minibatch costs ~10 full
        # sweeps over the router rows (probe + seeded backward) per
        # update_actor, which dominated training time. Compute it once per
        # epoch instead and replay the resulting gradient at every optimizer
        # step, so beta keeps its per-step meaning.
        router_entropy_once = self.config.get("router_entropy_once_per_update", True)
        for epoch in range(self.config.ppo_epochs):
            entropy_grads = None
            if router_entropy_enabled and router_entropy_once:
                self.actor_optimizer.zero_grad()
                append_to_dict(metrics, self._router_entropy_step(full_data, temperature))
                entropy_norm = self._current_grad_norm()
                entropy_grads = self._snapshot_param_grads()
                self.actor_optimizer.zero_grad()

            for data in dataloader:
                # split batch into micro_batches
                mini_batch = data
                mini_tensors = mini_batch.batch if isinstance(mini_batch, DataProto) else mini_batch
                response_length = mini_tensors["responses"].size(1)
                mask_key = "loss_mask" if multi_turn else "attention_mask"
                mini_response_mask = mini_tensors[mask_key][:, -response_length:]
                loss_agg_mode = self.config.loss_agg_mode
                normalizer = _loss_normalizer(mini_response_mask, loss_agg_mode)
                if has_multi_modal_inputs:
                    micro_batches = [
                        mini_batch[start : start + self.config.ppo_micro_batch_size_per_gpu]
                        for start in range(0, len(mini_batch), self.config.ppo_micro_batch_size_per_gpu)
                    ]
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    # split batch into micro_batches
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                # The regularizer normally runs once per epoch and its gradient
                # is replayed below. This branch only fires when
                # router_entropy_once_per_update is disabled.
                if router_entropy_enabled and not router_entropy_once:
                    entropy_metrics = self._router_entropy_step(full_data, temperature)
                    append_to_dict(metrics, entropy_metrics)
                    entropy_norm = self._current_grad_norm()
                    entropy_grads = self._snapshot_param_grads()
                    self.actor_optimizer.zero_grad()

                for data in micro_batches:
                    # Support all hardwares
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(get_torch_device().current_device()), **data.non_tensor_batch}
                    else:
                        data = data.to(get_torch_device().current_device())  # actor device is cpu when using offload
                    responses = data["responses"]
                    response_length = responses.size(1)
                    attention_mask = data["attention_mask"]
                    if multi_turn:
                        response_mask = data["loss_mask"][:, -response_length:]
                    else:
                        response_mask = attention_mask[:, -response_length:]

                    old_log_prob = data["old_log_probs"]
                    advantages = data["advantages"]

                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = self.config.entropy_coeff

                    # all return: (bsz, response_length)
                    calculate_entropy = False
                    if entropy_coeff != 0:
                        calculate_entropy = True
                    entropy, log_prob = self._forward_micro_batch(micro_batch=data, temperature=temperature, calculate_entropy=calculate_entropy)

                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = compute_policy_loss(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        cliprange=clip_ratio,
                        cliprange_low=clip_ratio_low,
                        cliprange_high=clip_ratio_high,
                        clip_ratio_c=clip_ratio_c,
                        loss_agg_mode=loss_agg_mode,
                    )

                    if role_loss_totals is not None:
                        # Diagnostics only: retain the original objective and gradient scaling.
                        # Accumulate sums/counts so uneven role frequencies across ranks
                        # and microbatches do not become equally weighted means.
                        with torch.no_grad():
                            for role_idx in range(len(metric_role_names)):
                                rows = data["metric_role_index"] == role_idx
                                role_mask = response_mask[rows]
                                token_count = role_mask.sum()
                                if token_count.item() == 0:
                                    continue
                                role_pg_loss, _, _, _ = compute_policy_loss(
                                    old_log_prob=old_log_prob[rows],
                                    log_prob=log_prob.detach()[rows],
                                    advantages=advantages[rows],
                                    response_mask=role_mask,
                                    cliprange=clip_ratio,
                                    cliprange_low=clip_ratio_low,
                                    cliprange_high=clip_ratio_high,
                                    clip_ratio_c=clip_ratio_c,
                                    loss_agg_mode="token-mean",
                                )
                                role_loss_totals[role_idx, 0] += role_pg_loss.double() * token_count
                                role_loss_totals[role_idx, 1] += token_count

                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        # compute policy loss
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = data["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics[f"actor/{wg_id}/kl_loss"] = kl_loss.detach().item()
                        metrics[f"actor/{wg_id}/kl_coef"] = self.config.kl_loss_coef

                    loss_scale = _micro_batch_loss_scale(response_mask, loss_agg_mode, normalizer)
                    loss = policy_loss * loss_scale
                    loss.backward()

                    data = {
                        f"actor/{wg_id}/pg_loss": pg_loss.detach().item(),
                        f"actor/{wg_id}/pg_clipfrac": pg_clipfrac.detach().item(),
                        f"actor/{wg_id}/ppo_kl": ppo_kl.detach().item(),
                        f"actor/{wg_id}/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                    }
                    append_to_dict(metrics, data)

                if entropy_grads is not None:
                    self._merge_router_entropy_grads(entropy_grads, entropy_norm, beta, metrics, wg_id)
                grad_norm = self._optimizer_step()
                data = {f"actor/{wg_id}/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, data)
        self.actor_optimizer.zero_grad()
        if role_loss_totals is not None:
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(role_loss_totals, op=torch.distributed.ReduceOp.SUM)
            for role_name, (loss_sum, token_count) in zip(metric_role_names, role_loss_totals):
                if token_count.item() > 0:
                    prefix = f"role/{str(role_name).replace(' ', '')}"
                    metrics[f"{prefix}/pg_loss_token_mean"] = [(loss_sum / token_count).item()]
        return metrics
