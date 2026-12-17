#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${MASTER_ADDR:?Set MASTER_ADDR to the address of host 0}"
: "${NODE_RANK:?Set NODE_RANK to 0, 1, 2 or 3}"
[[ "$NODE_RANK" =~ ^[0-3]$ ]] || exit 2
export EP32_PERF=1
export WARMUP=${WARMUP:-6} SAMPLES=${SAMPLES:-48} REPEAT=${REPEAT:-12}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
exec python3 -m torch.distributed.run --nnodes=4 --nproc-per-node=8 \
    --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="${MASTER_PORT:-29837}" \
    run.py deep moe
