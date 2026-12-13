#!/bin/bash
# Stage 3 end to end: teacher utterances -> text-only rows -> fresh LoRA r8 -> merge -> GGUF Q4_K_M -> 39-sentence probe.
# What was run for r3 (vi005, one RTX PRO 6000 Blackwell Max-Q 96 GB): see README.md. Required environment:
#   QWEN_BASE     local snapshot dir of Qwen/Qwen3.5-2B @ 15852e8c16360a2fea060d615a32b45270f8a8fc (one *.safetensors)
#   UTTS          utts.jsonl (stage-2 teacher utterances, 4,355 rows)
#   LLAMA_CPP     llama.cpp checkout (convert_hf_to_gguf.py, gguf-py) built with build/bin/llama-quantize, llama-server (r3: 47a3966)
#   TEACHER_PY    python with requests to the teacher (any python3; teacher = vLLM gpt-oss-20b on 127.0.0.1:$TEACHER_PORT, see serve_teacher.sh)
#   TRAIN_PY      python with torch, transformers, peft, safetensors, wandb (WANDB_MODE=disabled to skip logging)
#   GPU           CUDA index for training (default 0); OUT work dir (default ./s3-out)
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$H/../.." && pwd)
OUT=${OUT:-$PWD/s3-out}; mkdir -p "$OUT/train"; cd "$OUT"
: "${QWEN_BASE:?}" "${UTTS:?}" "${LLAMA_CPP:?}"; TEACHER_PY=${TEACHER_PY:-python3}; TRAIN_PY=${TRAIN_PY:-python3}
say(){ echo "$(date +%T) $*" | tee -a status.txt; }
curl -fsS -m 2 http://127.0.0.1:${TEACHER_PORT:-18183}/v1/models >/dev/null || { say "teacher not up (bash $H/serve_teacher.sh)"; exit 1; }
# 1) teacher: 14 reps x 8 negation cues (r3: 1,207 utterances), then 40 reps of the short-negation cue (r3: 163), short set x4
$TEACHER_PY $H/gen_neg.py ${REPS:-14} neg1.jsonl > gen_neg.log 2>&1;      say "neg $(grep utterances gen_neg.log)"
$TEACHER_PY $H/gen_neg.py 40 short.jsonl short > gen_short.log 2>&1;      say "short $(grep utterances gen_short.log)"
cat neg1.jsonl short.jsonl short.jsonl short.jsonl short.jsonl > neg.jsonl
# 2) rows in the runtime input format (text only, labels from the generation intent), 1,600 replayed stage-2 utterances
UTTS=$UTTS $TEACHER_PY $H/build3.py neg.jsonl data.jsonl ${NU:-1600} > build3.log 2>&1; say "build $(grep '^rows' build3.log)"
# 3) fresh LoRA on the untouched instruct model (stop the teacher first if it shares the GPU)
(cd train && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
  QWEN_BASE=$QWEN_BASE $TRAIN_PY -u $H/train3.py ../data.jsonl > ../train.log 2>&1); say "train ok"
A=train/$($TRAIN_PY -c "import json;print(json.load(open('train/finished.json'))['adapter'])")
# 4) merge (bf16, base layout kept) -> GGUF bf16 -> Q4_K_M
CUDA_VISIBLE_DEVICES= $TRAIN_PY $H/merge3.py "$QWEN_BASE" "$A" merged > merge.json;                            say "merge ok"
PYTHONPATH=$LLAMA_CPP/gguf-py $TRAIN_PY $LLAMA_CPP/convert_hf_to_gguf.py merged --outfile s3-bf16.gguf --outtype bf16 > convert.log 2>&1; say "convert ok"
$LLAMA_CPP/build/bin/llama-quantize s3-bf16.gguf Fall-Agent-Qwen3.5-2B-stage3-Q4_K_M.gguf Q4_K_M 8 > quant.log 2>&1; rm -rf merged s3-bf16.gguf
sha256sum Fall-Agent-Qwen3.5-2B-stage3-Q4_K_M.gguf | tee SHA256SUMS
# 5) probe on CPU through the runtime prompt
$LLAMA_CPP/build/bin/llama-server -m Fall-Agent-Qwen3.5-2B-stage3-Q4_K_M.gguf --host 127.0.0.1 --port 8096 -ngl 0 -c 2048 -np 1 -t 8 > server.log 2>&1 & SV=$!
for i in $(seq 1 90); do curl -fsS -m 2 http://127.0.0.1:8096/health >/dev/null 2>&1 && break; sleep 2; done
(cd "$ROOT" && python3 $H/probe3.py 8096 Fall-Agent-Qwen3.5-2B-stage3-Q4_K_M.gguf) > probe.log; kill $SV
say "probe: $(head -n 1 probe.log)"
