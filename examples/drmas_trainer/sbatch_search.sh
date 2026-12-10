#!/bin/bash -l
# DrMAS hierarchical Search on one Orion node (two H200 GPUs by default).
# Verifier routes directly to Search or Answer; all three roles share one model.
# Default: Qwen2.5-3B-Instruct, 128 questions, 8 trajectories/question, LR=2e-6.
# Match GMAS sampling, optimization and runtime settings,
# including dynamic group filtering, dynamic batches and 3 mini-updates.
# Keep DrMAS hierarchical routing and credit; no Router action entropy/shaping.
# Run 5 steps without validation; save the final checkpoint.
# This is a matched-configuration comparison, not a README timing reproduction.
# Record eight trajectories per step; exclude 2 warmup steps and measure 3 steps.
#
# Submit from the repository root:
#   mkdir -p outputs
#   sbatch examples/drmas_trainer/sbatch_search.sh
# Longer timing comparison (12 steps, without validation):
#   sbatch examples/drmas_trainer/sbatch_search.sh \
#     trainer.total_training_steps=12
# Three independent models instead of one shared model:
#   sbatch examples/drmas_trainer/sbatch_search.sh agent.model_sharing=False
# Short smoke run:
#   sbatch --partition=testqueue --time=02:00:00 \
#     examples/drmas_trainer/sbatch_search.sh \
#     data.train_batch_size=32 trainer.total_training_steps=2 \
#     trainer.benchmark.warmup_steps=0
#
# Outputs: outputs/drmas-search-2h200-<job-id>/{observations,logs,hydra,checkpoints}
# and retriever.log; Slurm output is outputs/<job-name>-<job-id>.out.
# Environment overrides: WORK_DIR, TRAIN_ENV, RETRIEVER_ENV, MODEL_ID, MODEL_DIR,
# DATA_DIR, RETRIEVER_MODEL_ID, RETRIEVER_MODEL_DIR, HF_HUB_CACHE, HF_DATASETS_CACHE,
# INDEX_PATH, CORPUS_PATH, RUN_DIR, EXPERIMENT_NAME, SEARCH_PORT, TRAINER_LOGGER.
# Request more GPUs with --gres=gpu:4 (or 6, 8, ...).
# Trailing Hydra overrides take precedence. No packages or models are downloaded.

#SBATCH --job-name=drmas-search-2h200
#SBATCH --account=prjsnnn0000269
#SBATCH --partition=h200p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=72:00:00
#SBATCH --output=outputs/%x-%j.out

set -eo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"

# The requested 72-hour wall-time exceeds testqueue's 18-hour limit.
# Reuse the existing Miniforge environments; no package installation in this job.
module load miniforge/24.11.3-2
module load cuda/12.6.2

unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export WORK_DIR="${WORK_DIR:-/scratch/prjsnnn0000269/Students/shuming/xzy/GMAS}"
cd "$WORK_DIR"
TRAIN_ENV="${TRAIN_ENV:-$WORK_DIR/envs/DrMAS}"
RETRIEVER_ENV="${RETRIEVER_ENV:-$WORK_DIR/envs/retriever}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$TRAIN_ENV"
set -u
TRAIN_PY="$CONDA_PREFIX/bin/python"

export HF_HUB_CACHE="${HF_HUB_CACHE:-/scratch/prjsnnn0000269/hf_cache/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/scratch/prjsnnn0000269/hf_cache/datasets}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-3B-Instruct}"
RETRIEVER_MODEL_ID="${RETRIEVER_MODEL_ID:-intfloat/e5-base-v2}"

# Resolve shared-cache snapshots locally; never download from a training job.
cached_model_dir() {
    "$TRAIN_PY" - "$1" <<'PY'
import os
import sys

from huggingface_hub import snapshot_download

print(snapshot_download(
    repo_id=sys.argv[1],
    cache_dir=os.environ["HF_HUB_CACHE"],
    local_files_only=True,
))
PY
}
MODEL_DIR="${MODEL_DIR:-$(cached_model_dir "$MODEL_ID")}"
export MODEL_DIR
export DATA_DIR="${DATA_DIR:-$WORK_DIR/data/drmas_search}"
RETRIEVER_MODEL_DIR="${RETRIEVER_MODEL_DIR:-$(cached_model_dir "$RETRIEVER_MODEL_ID")}"
export RETRIEVER_MODEL_DIR
export INDEX_PATH="${INDEX_PATH:-$WORK_DIR/data/searchR1/e5_Flat.index}"
export CORPUS_PATH="${CORPUS_PATH:-$WORK_DIR/data/searchR1/wiki-18.jsonl}"
export SHARED_GPUS="${CUDA_VISIBLE_DEVICES:?SLURM did not set CUDA_VISIBLE_DEVICES}"
IFS=',' read -r -a gpu_ids <<< "$SHARED_GPUS"
num_gpus=${#gpu_ids[@]}
# Round up to a whole data-parallel batch (e.g. 132 questions on six GPUs).
search_batch_size=$(( (128 + num_gpus - 1) / num_gpus * num_gpus ))
export RUN_DIR="${RUN_DIR:-$WORK_DIR/outputs/drmas-search-${num_gpus}h200-${SLURM_JOB_ID}}"
if [[ -e "$RUN_DIR/observations/metrics.jsonl" || -e "$RUN_DIR/checkpoints" ]]; then
    echo "Review output already exists; choose a fresh RUN_DIR: $RUN_DIR" >&2
    exit 2
fi
export TRAINER_LOG_DIR="$RUN_DIR/logs"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-drmas_${MODEL_ID##*/}_search_${num_gpus}h200_b${search_batch_size}_${SLURM_JOB_ID}}"
TRAINER_LOGGER="${TRAINER_LOGGER:-[\"console\"]}"

export XDG_CACHE_HOME="$WORK_DIR/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME/flashinfer"
# Short job-local paths avoid Ray's Unix socket path-length limit.
export DRMAS_JOB_TMP="$(mktemp -d /tmp/drmas2-${SLURM_JOB_ID}.XXXXXX)"
export TMPDIR="$DRMAS_JOB_TMP"
export RAY_TMPDIR="$DRMAS_JOB_TMP/ray"
export TRITON_CACHE_DIR="$DRMAS_JOB_TMP/triton"
export TORCHINDUCTOR_CACHE_DIR="$DRMAS_JOB_TMP/inductor"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
export TORCH_CUDA_ARCH_LIST=9.0
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export RAY_ADDRESS=local
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"

export SEARCH_PORT="${SEARCH_PORT:-$((20000 + SLURM_JOB_ID % 10000))}"
export SEARCH_URL="http://127.0.0.1:${SEARCH_PORT}/retrieve"
mkdir -p "$RUN_DIR" "$RAY_TMPDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
    "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME" \
    "$TORCH_EXTENSIONS_DIR" "$FLASHINFER_WORKSPACE_BASE"

echo "Visible GPUs: $SHARED_GPUS"
echo "Training environment: $TRAIN_ENV"
echo "Model directory: $MODEL_DIR"
echo "Data directory: $DATA_DIR"
echo "Run directory: $RUN_DIR"
echo "Rollout samples and RL metrics: $RUN_DIR/observations"
echo "Search URL: $SEARCH_URL"
nvidia-smi

# Fail before loading the large FAISS index if paths or SGLang are incompatible.
"$TRAIN_PY" - <<'PY'
import inspect
import os
from importlib.metadata import version
from pathlib import Path

from sglang.srt.server_args import ServerArgs

required = {
    "disable_cuda_graph", "cuda_graph_max_bs", "max_running_requests",
    "chunked_prefill_size", "max_prefill_tokens", "max_total_tokens",
    "context_length", "enable_memory_saver",
}
missing = required - set(inspect.signature(ServerArgs).parameters)
if missing:
    raise RuntimeError(f"Installed SGLang lacks required arguments: {sorted(missing)}")
print("SGLang version:", version("sglang"), "(repository pin: 0.4.6.post5)")

root = Path(os.environ["WORK_DIR"])
paths = [
    root / "examples/drmas_trainer/run_search.sh",
    root / "verl/trainer/config/ppo_trainer.yaml",
    root / "examples/search/retriever/retrieval_server.py",
    Path(os.environ["MODEL_DIR"]) / "config.json",
    Path(os.environ["RETRIEVER_MODEL_DIR"]) / "config.json",
    Path(os.environ["DATA_DIR"]) / "train.parquet",
    Path(os.environ["DATA_DIR"]) / "test_sampled.parquet",
    Path(os.environ["INDEX_PATH"]),
    Path(os.environ["CORPUS_PATH"]),
]
for path in paths:
    if not path.is_file():
        raise FileNotFoundError(path)
if not 1 <= int(os.environ["SEARCH_PORT"]) <= 65535:
    raise ValueError("SEARCH_PORT must be between 1 and 65535")
print("DrMAS search preflight passed")
PY

# FAISS shards its FP16 index across the same GPUs used by training.
# The retrieval server serializes requests with its FAISS lock.
(
    set +u
    conda activate "$RETRIEVER_ENV"
    export CUDA_VISIBLE_DEVICES="$SHARED_GPUS"
    exec python -u examples/search/retriever/retrieval_server.py \
        --index_path "$INDEX_PATH" \
        --corpus_path "$CORPUS_PATH" \
        --retriever_model "$RETRIEVER_MODEL_DIR" \
        --retriever_name e5 \
        --faiss_gpu \
        --faiss_gpu_batch_size 65536 \
        --topk 3 \
        --retrieval_batch_size 64 \
        --port "$SEARCH_PORT"
) > "$RUN_DIR/retriever.log" 2>&1 &
RETRIEVER_PID=$!
export RETRIEVER_PID

cleanup() {
    kill "$RETRIEVER_PID" 2>/dev/null || true
    wait "$RETRIEVER_PID" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

"$TRAIN_PY" - <<'PY'
import os
import time

import requests

pid = int(os.environ["RETRIEVER_PID"])
url = f"http://127.0.0.1:{os.environ['SEARCH_PORT']}"
log_path = os.path.join(os.environ["RUN_DIR"], "retriever.log")
session = requests.Session()
session.trust_env = False
start = time.monotonic()
while True:
    try:
        os.kill(pid, 0)
    except ProcessLookupError as exc:
        raise RuntimeError(f"Retriever exited; inspect {log_path}") from exc
    if time.monotonic() - start > 5400:
        raise TimeoutError(f"Retriever did not start within 90 minutes; inspect {log_path}")
    try:
        response = session.get(url + "/openapi.json", timeout=5)
        if response.status_code == 200:
            break
    except requests.RequestException:
        pass
    time.sleep(5)

# Check both the single-query API and the batch API used by current search envs.
query = "What is the capital of France?"
for endpoint, payload, expected_rows in (
    ("/retrieve", {"query": query, "topk": 3}, 1),
    ("/retrieve_batch", {"queries": [query, query], "topk": 3}, 2),
):
    response = session.post(url + endpoint, json=payload, timeout=180)
    response.raise_for_status()
    rows = response.json()["result"]
    if len(rows) != expected_rows or any(len(row) != 3 for row in rows):
        raise RuntimeError(f"Unexpected retrieval response from {endpoint}")
print("Retriever is ready (single and batch APIs)")
PY

# The child launcher must use this job's activated environment and resolved paths.
export DRMAS_SKIP_CONDA_ACTIVATE=1
export SEARCH_DATA_DIR="$DATA_DIR"
export BASE_MODEL_PATH="$MODEL_DIR"

# Preserve DrMAS routing/credit while matching the GMAS experiment settings.
# The 3-entry per-agent arrays follow Verifier, Search, Answer order.
set -x
bash examples/drmas_trainer/run_search.sh train \
    agent.model_sharing=True \
    algorithm.adv_estimator=grpo \
    algorithm.group_by_agent_id=True \
    algorithm.credit_mode=standard \
    algorithm.credit_singleton_fallback=False \
    algorithm.filter_groups.enable=True \
    algorithm.filter_groups.max_num_gen_batches=10 \
    agent.orchestra_type=search \
    env.rollout.n=8 \
    env.reward_shaping.wrong_answer_penalty=0.0 \
    env.reward_shaping.decision_cost=0.0 \
    env.reward_shaping.truncation_penalty=0.0 \
    env.search.search_url="$SEARCH_URL" \
    data.train_batch_size="$search_batch_size" \
    trainer.n_gpus_per_node="${#gpu_ids[@]}" \
    trainer.nnodes=1 \
    actor_rollout_ref.actor.use_adaptive_ppo_mini_batch_size=True \
    actor_rollout_ref.actor.ppo_mini_update_num=3 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.router_entropy_tau=null \
    '++agent.agent_specific_parameters.actor.optim.lr=[2e-6,2e-6,2e-6]' \
    '++agent.agent_specific_parameters.actor.ppo_micro_batch_size_per_gpu=[4,4,4]' \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    ++actor_rollout_ref.actor.response_only_logits=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=10 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.max_num_seqs=32 \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    ++actor_rollout_ref.rollout.engine_kwargs.sglang.disable_cuda_graph=False \
    ++actor_rollout_ref.rollout.engine_kwargs.sglang.cuda_graph_max_bs=32 \
    ++actor_rollout_ref.rollout.engine_kwargs.sglang.max_running_requests=32 \
    ++actor_rollout_ref.rollout.engine_kwargs.sglang.chunked_prefill_size=4096 \
    ++actor_rollout_ref.rollout.engine_kwargs.sglang.max_prefill_tokens=8192 \
    ++actor_rollout_ref.rollout.engine_kwargs.sglang.max_total_tokens=32768 \
    actor_rollout_ref.rollout.load_format=dummy_hf \
    ++actor_rollout_ref.rollout.weight_sync_bucket_mb=512 \
    ++actor_rollout_ref.rollout.cache_cpu_weights=False \
    ++env.search.batch_size=64 \
    trainer.total_epochs=1 \
    trainer.total_training_steps=5 \
    trainer.resume_mode=disable \
    trainer.benchmark.output_dir="$RUN_DIR/observations" \
    trainer.benchmark.samples_per_step=8 \
    trainer.benchmark.warmup_steps=2 \
    trainer.val_only=False \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.save_freq=500 \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.default_local_dir="$RUN_DIR/checkpoints" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.logger="$TRAINER_LOGGER" \
    hydra.run.dir="$RUN_DIR/hydra" \
    ray_init.num_cpus=56 \
    "$@"
