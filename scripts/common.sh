#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT:$ROOT/third_party${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-42}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export COSMOS_INTERNAL=0
export COSMOS_TRAINING=1
export COSMOS_DEVICE=cuda
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$ROOT"
launch() {
    if [[ "${NNODES:-1}" == 1 ]]; then
        torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" "$@"
    else
        : "${RDZV_ENDPOINT:?Set RDZV_ENDPOINT=host:port for multi-node runs}"
        : "${NODE_RANK:?Set NODE_RANK on each node}"
        torchrun --nnodes="$NNODES" --node_rank="$NODE_RANK" \
          --rdzv_backend=c10d --rdzv_endpoint="$RDZV_ENDPOINT" \
          --rdzv_id="${RDZV_ID:-physevent}" --nproc_per_node="${NPROC_PER_NODE:-8}" "$@"
    fi
}
