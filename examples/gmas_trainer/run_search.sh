#!/usr/bin/env bash
# Usage: bash examples/gmas_trainer/run_search.sh [train|eval|evaluation] [Hydra overrides...]
# Activate the Miniforge-based training environment in the sbatch job first.
# WORK_DIR, DATA_DIR and MODEL_DIR can override the local project paths.
# By default, the Router is independent and SEARCH/VERIFY/ANSWER share a model.

set -euo pipefail
set -x

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source examples/trainer_logging.sh

data_dir="${DATA_DIR:-${WORK_DIR:-$PWD}/data/drmas_search}"
search_url="${SEARCH_URL:-http://127.0.0.1:8001/retrieve}"

MODE=${1:-train}
if [ "$#" -gt 0 ]; then
    shift
fi
case "$MODE" in
    train|eval|evaluation) ;;
    *)
        echo "Usage: $0 [train|eval|evaluation] [Hydra overrides...]" >&2
        exit 2
        ;;
esac
if [ "$MODE" == "eval" ] || [ "$MODE" == "evaluation" ]; then
    echo "Running in evaluation mode"
    VAL_ONLY=True
    TRAIN_DATA="$data_dir/train.parquet"
    VAL_DATA="$data_dir/test.parquet" # Full test dataset
    train_data_size=128
    val_data_size=64
    val_group_size=16  # For pass@16 and avg@16 computation during evaluation
else
    echo "Running in training mode"
    VAL_ONLY=False
    TRAIN_DATA="$data_dir/train.parquet"
    VAL_DATA="$data_dir/test_sampled.parquet" # For fast validation during training (sample 30 entries per data source, total 210 samples)
    train_data_size=128
    val_data_size=256
    val_group_size=1
fi

###################### Algorithm Configurations #################
algorithm=grpo
group_size=8
group_by_agent_id=False # Custom credit groups roles by task/role and Router choices by task/macro-state.
credit_mode=router_subagent
# Role calls observed in only one rollout of a question fall back to the
# question-level GRPO baseline instead of receiving zero credit.
credit_singleton_fallback=True
norm_adv_by_std_in_grpo=False
# Match the DrMAS default; when enabled, KL is a separate token-level penalty.
use_kl_in_reward=False
# Keep equal-outcome groups: they still teach termination, cost and local-error avoidance.
filter_groups_enable=False
filter_groups_max_num_gen_batches=10

##################### Agent Configurations #####################
env_name=search
role_ids='["SEARCH","VERIFY","ANSWER"]'
agent_ids='["Router Agent","SEARCH","VERIFY","ANSWER"]'
model_path="${MODEL_DIR:-${WORK_DIR:-$PWD}/model/Qwen2.5-3B-Instruct}"
model_ids="[\"$model_path\",\"$model_path\",\"$model_path\",\"$model_path\"]"
model_sharing=True

orchestra_type=router
max_turn=4 # Environment interactions, including searches.
max_loop_num=4 # Router/role collaboration rounds per environment step.

# Termination shaping. Without it a submitted answer is worth the same as one
# recovered by the round budget, and a redundant verify() costs nothing.
# Set both to 0 to use only the Router outcome reward (+1 for correct, -0.2 otherwise).
reward_wrong_answer_penalty=0.2 # Once per trajectory whose submitted answer does not score 1.
reward_decision_cost=0.02 # Per Router decision over the episode (up to 4 steps x 4 rounds).
reward_truncation_penalty=0.2 # Once per trajectory that never calls finish().

# Per-agent overrides, ordered as Router, SEARCH, VERIFY, ANSWER.
actor_optim_lr='[2e-6,2e-6,2e-6,2e-6]'
actor_ppo_micro_batch_size_per_gpu='[4,4,4,4]'

model_name_tag=$(python -c 'import json, sys; print("_".join(model.rsplit("/", 1)[-1].lower().replace("-", "_") for model in json.loads(sys.argv[1])))' "$model_ids")

# Hydra resolves the sharing flag after applying trailing command-line overrides.
experiment_name='gmas_share${agent.model_sharing}_'"${model_name_tag}"

# Speed-first starting point: retain optimizer states on GPU. Compare CPU weight
# caching with a Hydra override if repeated FSDP gathers dominate rollout time.
# SGLang-specific aliases below are passed to Engine and logged at startup.
run_with_trainer_log gmas "$MODE" python3 -m verl.trainer.main_ppo --config-name router_trainer \
    algorithm.adv_estimator=$algorithm \
    data.train_files="$TRAIN_DATA" \
    data.val_files="$VAL_DATA" \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=4096 \
    data.max_response_length=800 \
    data.filter_overlong_prompts=False \
    data.truncation='left' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=null \
    actor_rollout_ref.actor.optim.lr=null \
    +agent.agent_specific_parameters.actor.optim.lr=$actor_optim_lr \
    actor_rollout_ref.model.use_remove_padding=True \
    ++actor_rollout_ref.actor.response_only_logits=True \
    actor_rollout_ref.actor.use_adaptive_ppo_mini_batch_size=True \
    actor_rollout_ref.actor.ppo_mini_update_num=3 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=null \
    +agent.agent_specific_parameters.actor.ppo_micro_batch_size_per_gpu=$actor_ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.router_entropy_tau=0.5 \
    actor_rollout_ref.actor.router_entropy_beta=0.3 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=nvlink_pairs \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    ++actor_rollout_ref.rollout.engine_kwargs.sglang.disable_cuda_graph=False \
    ++actor_rollout_ref.rollout.engine_kwargs.sglang.max_running_requests=1024 \
    ++actor_rollout_ref.rollout.engine_kwargs.sglang.chunked_prefill_size=-1 \
    actor_rollout_ref.rollout.free_cache_engine=False \
    ++actor_rollout_ref.rollout.weight_sync_bucket_mb=128 \
    ++actor_rollout_ref.rollout.cache_cpu_weights=False \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.group_by_agent_id=$group_by_agent_id \
    algorithm.credit_mode=$credit_mode \
    algorithm.credit_singleton_fallback=$credit_singleton_fallback \
    algorithm.norm_adv_by_std_in_grpo=$norm_adv_by_std_in_grpo \
    algorithm.use_kl_in_reward=$use_kl_in_reward \
    algorithm.filter_groups.enable=$filter_groups_enable \
    algorithm.filter_groups.max_num_gen_batches=$filter_groups_max_num_gen_batches \
    env.env_name="$env_name" \
    env.seed=0 \
    env.search.search_url="$search_url" \
    ++env.search.batch_size=64 \
    env.max_steps=$max_turn \
    env.reward_shaping.wrong_answer_penalty=$reward_wrong_answer_penalty \
    env.reward_shaping.decision_cost=$reward_decision_cost \
    env.reward_shaping.truncation_penalty=$reward_truncation_penalty \
    env.rollout.n=$group_size \
    env.rollout.val_n=$val_group_size \
    env.history_length=$max_turn \
    agent.agent_ids="$agent_ids" \
    agent.role_ids="$role_ids" \
    agent.model_ids="$model_ids" \
    agent.model_sharing=$model_sharing \
    agent.use_agent_memory=False \
    agent.orchestra_type=$orchestra_type \
    agent.orchestra.router.max_loop_num=$max_loop_num \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='GMAS_search' \
    trainer.experiment_name="$experiment_name" \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.test_freq=5 \
    trainer.total_epochs=1 \
    trainer.val_only=$VAL_ONLY \
    trainer.val_before_train=True \
    "$@"
