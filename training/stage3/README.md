# Stage 3 (r3) 대화 모델 파인튜닝

런타임 대화 모델 `Fall-Agent-Qwen3.5-2B-stage3-Q4_K_M.gguf` ([HF r3](https://huggingface.co/yeopeter1031/aiot-fall-qwen3.5-2b-gguf-r3), SHA-256 `36d07be57e26293cdd92ce433f135890c2b9162eda7f0eaa1153438c6532b01a`)를 만든 코드 전체입니다. 아래 순서대로 실행하면 같은 절차를 그대로 재현할 수 있습니다. 실행은 `run_stage3.sh` 하나로 끝납니다. 단계별로 보려면 [`notebooks/stage3_text_lora.ipynb`](../../notebooks/stage3_text_lora.ipynb)를 쓰면 됩니다.

## 왜 stage 3인가

12/11 리허설에서 r2 모델이 사용자가 "안 괜찮아"라고 여러 번 말했는데도 상황을 해제(`close_event`)했습니다. 원인을 확인한 결과는 다음과 같습니다.
- r2 학습 데이터 3,239건 중 "안 괜찮"이 들어간 문장은 1건뿐이었습니다. 그래서 모델이 "괜찮 → 해제"라는 지름길을 학습했습니다.
- 파인튜닝하지 않은 원본 Qwen3.5-2B는 같은 문장 14개를 하나도 해제하지 않았습니다.

그래서 이번에는 r1/r2 어댑터를 이어 받지 않고, **원본 instruct 모델에서 새 LoRA를 작게 학습**했습니다.

## 실행 환경 (r3를 실제로 만든 환경)

| 항목 | 값 |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition 96 GB × 1 (학습), 드라이버 580.105.08 |
| 서버 | 한성대 SW중심대학 공용 GPU 서버(vi005) |
| 학습 Python | 3.13.13, torch 2.14.0+cu130, transformers 5.17.0, peft 0.22.0, safetensors 0.8.0, wandb |
| 교사 모델 | `openai/gpt-oss-20b` @ `6cee5e81ee83917806bbde320786a8fb61efebee`, vLLM 0.11.0, 같은 GPU 메모리의 30% |
| 베이스 모델 | `Qwen/Qwen3.5-2B` @ `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| GGUF 변환 | llama.cpp `47a3966` (`convert_hf_to_gguf.py`, `llama-quantize` Q4_K_M) |
| 평가 | CPU `llama-server`, greedy, `-c 2048` |
| 소요 시간 | 교사 생성 약 1분, 데이터 조립 수 초, 학습 약 6분(204 step), 병합·변환·양자화 약 1분 |

학습에 필요한 GPU 메모리는 20 GB 이상입니다(`train3.py`가 시작할 때 확인합니다). 교사를 같은 GPU에서 띄웠다면 학습 전에 꺼야 합니다.

## 단계

| 단계 | 파일 | 입력 → 출력 | r3 실측 |
|---|---|---|---|
| 0 교사 서버 | `serve_teacher.sh` | — | 127.0.0.1:18183 |
| 1 부정 답변 생성 | `gen_neg.py` (`gen_utts.py`의 `job()` 재사용, 상황 8개) | → `neg1.jsonl` | 14회 × 8상황 = 112 job → 1,207문장 |
| 1b 짧은 부정 | `gen_neg.py ... short` | → `short.jsonl` | 40 job → 163문장, 4배로 넣음 |
| 2 데이터 조립 | `build3.py` (`build_b.compose`, `common.snapshot_text`) | `neg.jsonl` + `utts.jsonl` 1,600개 → `data.jsonl` | **3,428행** |
| 3 학습 | `train3.py` | `data.jsonl` → `train/adapter-204` | 아래 설정 |
| 4 병합 | `merge3.py` | 베이스 + 어댑터 → bf16 safetensors | 행렬 186개 변경 |
| 5 변환·양자화 | llama.cpp | → `...-stage3-Q4_K_M.gguf` | 1,312,164,192 bytes |
| 6 평가 | `probe3.py` | GGUF → 39문장 결과 | 잘못 해제 2, 잘못 알림 0 |

- **텍스트만 씁니다(TTS/ASR 없음).** 라벨은 교사가 생성할 때 받은 의도(intent)를 그대로 씁니다. 도움 요청은 `raise_alert`, 안심은 `close_event`, 애매함은 다시 묻기입니다.
- 센서 문장은 Nano 33 실측 trial의 값 분포(`sensor_pool.json`)에서 뽑습니다. 런타임 `imu.py snapshot()`과 같은 형식입니다. 입력 프롬프트도 런타임의 `runtime/dialogue.py SYSTEM`을 그대로 씁니다.
- 평가 문장은 학습에서 뺐습니다(`eval_holdout_strings.txt`와 `build3.EVAL`을 정규화한 뒤 완전 일치하는 것을 제외). 다만 짧은 "안 괜찮아(요)" 4문장은 학습에도 들어 있습니다. 이 문장을 빼는 바람에 v1이 실패했기 때문입니다.
- "안"만 보고 알림을 내는 새 지름길이 생기지 않도록, "안 아파요", "안 다쳤어요", "안 넘어졌어요" 같은 부정형 안심 표현을 해제(`close_event`) 대조군으로 함께 넣었습니다.

### 학습 설정 (`data/stage3/manifest_r3.json`)

LoRA r=8, alpha 16, dropout 0.05. 대상은 언어모델 선형층(어텐션, linear-attention, MLP)이고, 학습 파라미터는 8,409,600개(0.38%)입니다. 1 epoch, 204 step, micro batch 8 × 누적 2 = 실효 16, AdamW LR 1e-4, cosine에 warmup 8, seed 42. validation은 마지막 transcript의 해시로 5%(179행)를 고정합니다. 손실은 정답 JSON과 EOS에만 줍니다. val loss는 1.041(step 0)에서 0.0085(step 204)로 내려갔습니다. W&B: [d6vgrqgc](https://wandb.ai/2091126-hansung-university/aiot-fall-detection/runs/d6vgrqgc)

## 실행

```bash
# 교사 (별도 터미널, GPU 0)
TEACHER_GPU=0 bash training/stage3/serve_teacher.sh
# 전체 파이프라인
export QWEN_BASE=/path/to/Qwen3.5-2B-snapshot   # huggingface-cli download Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc
export UTTS=/path/to/utts.jsonl                  # stage-2 교사 발화 4,355행 (아래 "데이터" 참고)
export LLAMA_CPP=/path/to/llama.cpp              # build/bin/llama-quantize, llama-server 빌드
export WANDB_MODE=disabled                       # W&B 기록이 필요 없을 때
GPU=0 OUT=$PWD/s3-out bash training/stage3/run_stage3.sh
```

## 재현성 확인 (실측)

- 2단계 데이터 조립은 결정적입니다(seed `20261211`). **이 폴더의 공개 코드로 r3 입력(`neg.jsonl`, `utts.jsonl`)을 다시 조립하면 `data.jsonl`의 SHA-256 `9bcbf6e1…d135f`가 원본과 바이트 단위로 같았습니다**(12/13, vi005 CPU에서 확인).
- 1단계 교사 생성은 seed를 고정해도 vLLM 배치 순서에 따라 문장이 달라질 수 있습니다. 바이트 단위까지 같게 재현하려면 r3가 실제로 쓴 `neg1.jsonl`과 `short.jsonl`이 필요합니다(해시는 `data/stage3/README.md`).
- 3단계 학습은 seed를 고정했지만 GPU 커널의 비결정성 때문에 GGUF 해시까지 같다고 보장하지 않습니다(미확인).

## 한계

- 평가 39문장은 저희가 직접 쓴 것이라 독립 테스트셋이 아닙니다. 실제 음성 평가도 이 단계에는 없습니다.
- 학습 데이터는 교사 모델이 만든 합성 문장이고, 도메인은 낙상 확인 대화 하나뿐입니다.
- 남은 오류는 3개입니다. "허리가 아파서 못 일어나요"(2턴), 1턴의 "넘어졌어요", "네?"가 모두 해제로 나옵니다. 런타임의 안전망 규칙(`runtime/controller.py safety_net`)이 이 해제를 알림이나 다시 묻기로 바꿉니다.
