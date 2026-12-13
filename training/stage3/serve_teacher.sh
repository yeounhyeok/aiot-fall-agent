#!/bin/bash
# Teacher: gpt-oss-20b on vLLM (r3: vLLM 0.11.0), loopback only, 30% of one 96 GB GPU. Model snapshot used for r3:
# openai/gpt-oss-20b @ 6cee5e81ee83917806bbde320786a8fb61efebee. Stop it before training if it shares the GPU.
set -eu
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${TEACHER_GPU:-0} HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
exec ${VLLM:-vllm} serve openai/gpt-oss-20b --revision 6cee5e81ee83917806bbde320786a8fb61efebee --served-model-name openai/gpt-oss-20b \
  --host 127.0.0.1 --port ${TEACHER_PORT:-18183} --gpu-memory-utilization 0.3 --max-model-len 4096 --max-num-seqs 16 \
  --max-num-batched-tokens 8192 --enforce-eager --no-enable-log-requests
