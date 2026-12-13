# AIoT Fall Agent · 넘어지면 묻고, 대답이 없으면 부릅니다

<p>
<img alt="sensor" src="https://img.shields.io/badge/sensor-Nano%2033%20BLE%20IMU-00979D">
<img alt="edge" src="https://img.shields.io/badge/edge-Jetson%20Orin%20Nano-76B900">
<img alt="detector" src="https://img.shields.io/badge/detector-1D%20CNN%20%C3%975%20ensemble-blue">
<img alt="llm" src="https://img.shields.io/badge/dialogue-Qwen3.5--2B%20LoRA%20r3%20(GGUF)-8A2BE2">
<img alt="asr" src="https://img.shields.io/badge/ASR-Korean%20Zipformer%20(offline)-orange">
<img alt="alert" src="https://img.shields.io/badge/alert-Telegram-26A5E4">
</p>

골반에 찬 **무선 IMU(Nano 33 BLE)**가 100 Hz로 움직임을 보냅니다. **Jetson**의 1D CNN 앙상블이 낙상 후보를 찾고, 넘어진 자세인지 한 번 더 확인합니다. 그다음 **폰 스피커로 "괜찮으세요?"라고 묻습니다.** 대답은 한국어 음성 인식을 거쳐 **2B 대화 LLM**이 판단하고, 결과에 따라 상황 종료, 보호자 텔레그램 알림, 주변 경보 중 하나로 이어집니다. 모델은 모두 Jetson 안에서 오프라인으로 돌아갑니다.

> 2조 · 지능형 IoT 통신시스템 기말 프로젝트 (임가영 · 손한솔 · 여운혁 · 양정재)

## 시연 시나리오

| | 상황 | 시스템 동작 |
|---|---|---|
| **A** | 걷기 · 앉기 · 눕기 · 점프 | 충격이 있어도 자세 변화가 작으면 **묻지 않습니다** |
| **B** | 넘어짐 → "괜찮아요" | "알겠습니다. 상황을 종료할게요." → 감시 재개 |
| **C** | 넘어짐 → "안 괜찮아" | "도움을 요청했어요." → **보호자 텔레그램 알림** |
| **D** | 넘어짐 → 두 번 연속 무응답 | 위급 상황으로 판단 → 텔레그램 알림 + 폰에서 **"도와주세요!" 경보 3회** |

## 전체 구조

```mermaid
flowchart LR
  IMU["Nano 33 BLE<br/>골반 IMU 100 Hz"] -- "BLE" --> CNN
  subgraph JETSON["Jetson Orin Nano (오프라인 추론)"]
    CNN["1D CNN ×5 앙상블<br/>3초 창 · 낙상 점수"] --> GATE{"자세 변화<br/>50° 이상?"}
    GATE -- "예" --> DLG["대화 루프"]
    GATE -- "아니요" --> CNN
    DLG --> ASR["한국어 Zipformer<br/>+ 마이크 입력 게이트"]
    ASR --> LLM["Qwen3.5-2B LoRA r3<br/>GGUF · llama.cpp CUDA"]
    LLM --> NET["안전망 규칙"]
  end
  PHONE["폰 브라우저<br/>스피커 · 마이크"] <-- "HTTPS: Cloudflare Tunnel → NPM → tailnet" --> DLG
  NET -- "raise_alert 또는 무응답 2회" --> TG["보호자 텔레그램"]
  NET -- "close_event" --> CNN
```

## 최종 제출 구성

| 구성 요소 | 제출 버전 | 산출물 |
|---|---|---|
| 낙상 감지 | 2단계 학습 1D CNN, 시드 5개 앙상블, 임계값 0.5 | [`detector/weights/net_stage2_all_s0~4.pt`](detector/weights) · [출처·SHA](detector/PROVENANCE.md) |
| 오탐 후처리 | 충격 뒤 2~4초 골반 방향이 충격 전보다 50° 이상 바뀌어야 질문 | [`runtime/imu.py`](runtime/imu.py) `posture_change` |
| 음성 인식 | sherpa-onnx 한국어 Zipformer (2024-06-24), 입력 레벨 게이트 | [`runtime/dialogue.py`](runtime/dialogue.py) · [`runtime/micgate.py`](runtime/micgate.py) |
| 대화 판단 | **Qwen3.5-2B + LoRA r3** (원본 instruct에서 새로 학습), Q4_K_M | [HF r3](https://huggingface.co/yeopeter1031/aiot-fall-qwen3.5-2b-gguf-r3) · SHA-256 `36d07be5…01a` |
| 안전망 | 모델이 해제를 골라도 답에 위험 표현이 있으면 알림이나 재질문으로 바꿈 | [`runtime/controller.py`](runtime/controller.py) `safety_net` |
| 입출력 | 폰 브라우저(스피커·마이크), Jetson이 직접 호스팅 | [`runtime/phone_audio.py`](runtime/phone_audio.py) · [안내](docs/phone-audio.md) |
| 알림 | 텔레그램 DM(기본 설정), Discord 웹훅(선택) | [`notifications/`](notifications) |
| 기록 | 센서 원본, 창별 점수, 모든 판단 이벤트 | [`docs/run-logs.md`](docs/run-logs.md) |

---

## 1. 낙상 감지 — 합성으로 배우고, 실측으로 맞추고, 자세로 확인합니다

[![MuJoCo 시뮬레이션 리플레이: 왼쪽은 낙상, 오른쪽은 점프이며 아래 파형이 동작과 함께 움직입니다.](docs/assets/mujoco-replay.gif)](docs/assets/mujoco-replay.mp4)

넘어질 때와 점프 후 착지할 때 모두 골반 가속도는 약 **6.8 g**까지 올라갑니다. 충격 크기만으로는 둘을 구분할 수 없습니다. 차이는 충격 **뒤**에 나타납니다. 넘어지면 바닥에 눕고, 점프하면 선 자세로 돌아옵니다. 이 차이를 세 단계로 잡았습니다.

```text
① 사전학습 (합성)      MuJoCo 휴머노이드 골반에 가상 IMU → 낙상·일상 궤적 → synth_v1 → synth_v5_nolimp 5,400건
        ↓               실측 데이터는 gradient에 쓰지 않음
② 파인튜닝 (실측)      Nano 33 BLE 실측 42회(낙상 18 · 일상 24) + 합성 리플레이 2,000창/에폭, 전체 파라미터
        ↓               시드 0~4 → 창 확률 평균(앙상블)
③ 자세 확인 (규칙)     후보 시점 기준 (-4~-2.5 s) 평균 중력 방향 vs (+2~+4 s) → 50° 이상이면 질문
```

**모델.** 학습 파라미터 32,001개의 작은 1D CNN입니다. 입력은 방향과 무관한 3채널이라 센서를 어떻게 차든 같은 값이 들어갑니다. 1스레드 CPU에서 앙상블 추론은 창당 1.11 ms입니다.

```text
3 × 300  | 가속도 크기(g), 각속도 크기(°/s)/100, 시작 자세 대비 기울기(rad)   ← 100 Hz · 3초 창 · 0.25초 간격
     ↓   Conv1d(3→32, k=7)  → BN → ReLU → MaxPool(2)    [32 × 150]
     ↓   Conv1d(32→64, k=5) → BN → ReLU → MaxPool(2)    [64 ×  75]
     ↓   Conv1d(64→64, k=5) → BN → ReLU                 [64 ×  75]
     ↓   시간축 평균 64 + 최댓값 64 → Linear(128→1) → 낙상 logit
```

**단계별 결과** (Nano 33 실측 42회 기준, 임계값 0.5)

| 단계 | 실측 낙상 감지 | 일상 오경보 | 비고 |
|---|---|---|---|
| 합성 `synth_v1`만 | 0 / 18 | 0 / 24 | 실측에서는 점수가 너무 낮게 나옴 |
| ① 합성 `synth_v5_nolimp` (3시드 평균) | 13.0 / 18 | 0 / 24 | 합성기를 실측 파형에 맞춰 보정한 효과 |
| ② + 실측 파인튜닝 (6분할 홀드아웃, 5시드 모두) | **18 / 18** | **0 / 24** | 같은 사람·같은 24분 세션이라 일반 성능이 아님 |

- SisFall 공개 데이터(낙상 673, 일상 1,522)에서 ②는 재현율 97.8%, 오경보율 14.1%였습니다. 학습에 없던 조깅·계단·휘청임에서 오경보가 늘었습니다.
- 앙상블은 평균 성능을 올리지는 않았습니다. 대신 시드에 따른 편차를 줄였습니다(오경보율 범위 2.2%p → 0).
- **③ 자세 확인**: Nano 실측에서 낙상은 72~101°, 앉기는 31° 이하, 점프는 8° 이하, 걷기는 6° 이하였습니다. 12/11 리허설 로그에서는 실제 낙상이 82°·85°, 점프 등 오탐이 3~14°였습니다. 기준 50°로 오탐 후보를 모두 걸렀고, 그 대가로 질문이 약 4초 늦어집니다. 센서 값이 부족해 자세를 알 수 없을 때는 질문을 막지 않습니다.

[감지기 재현 안내](detector/README.md) · [MuJoCo 생성 코드](detector/scripts/synth_v1.py) · [CNN 구조와 손실](detector/scripts/train_eval.py) · [Nano 펌웨어](firmware/nano33_ble_imu) · [BLE 안내](docs/ble-imu.md)

## 2. 대화 LLM — 듣고, 판단하고, 함수를 호출합니다

모델은 문장을 지어내지 않습니다. 매 턴 `센서 요약 + 장치 질문 + 음성 전사` 이력을 읽고 **근거 인용 + 함수 호출 + 다음 질문**을 JSON으로 내놓습니다. 장치는 미리 녹음한 안내만 재생합니다.

```json
{"evidence":"안 괜찮아","call":{"name":"raise_alert","arguments":{"reason":"help_requested"}},"next_prompt":null}
```

함수는 `raise_alert`, `close_event`, `ask_checkin` 세 가지입니다. `ask_checkin`은 `clarify_status`, `offer_help`, `repeat_last` 중 다음 질문을 함께 고릅니다.

### 세 번의 학습: r1 → r2 → r3

| 판 | 데이터 | 학습 | 배운 것 |
|---|---|---|---|
| r1 | gpt-oss-20b 교사 10K 대화, TTS → Whisper 전사 | LoRA r16, 592 step | 함수 호출 형식, 교사 행동 일치 95.5% |
| r2 | 실제 런타임 입력 형식 3,239건, TTS → 한국어 ASR 전사 | r1 어댑터에서 이어 학습 | 런타임 형식 적응. **그러나 "안 괜찮아"를 해제** |
| **r3 (제출)** | 텍스트 3,428건: 기존 발화 1,600 + 부정·정정 답변 + 부정형 안심 대조군 | **원본 instruct에서 새 LoRA r8**, 1 epoch, 204 step | "안 괜찮아" 계열 9/9 알림, 안심 표현 11/11 해제 |

**r3를 만든 이유.** 12/11 리허설에서 사용자가 "안 괜찮아"를 세 번 말했는데 r2가 상황을 해제했습니다. 원인은 데이터 불균형으로 생긴 지름길 학습이었습니다. r2 학습 데이터 3,239건 중 "안 괜찮"이 들어간 문장은 1건뿐이었습니다. 파인튜닝하지 않은 원본 Qwen3.5-2B는 같은 고통 표현 14개를 하나도 해제하지 않았습니다. 의미는 원래 알고 있었는데 학습이 그것을 덮어쓴 것입니다. 그래서 r1/r2를 잇지 않고 원본에서 작은 LoRA를 새로 학습했습니다. 이때 "안"이라는 글자만 보고 알림을 내는 새 지름길이 생기지 않도록 "안 아파요", "안 다쳤어요" 같은 부정형 안심 표현을 대조군으로 넣었습니다.

| r3 평가 (직접 쓴 39문장, CPU greedy) | r2 | r3 |
|---|---|---|
| 고통 표현을 잘못 해제 (2턴) | 4 / 14 | 1 / 21 |
| 학습에 없는 부정 표현 → 알림 | — | 4 / 4 |
| 안심 표현 → 해제 | 6 / 6 | 11 / 11 |
| 안심 표현에 잘못 알림 | 0 | 0 |

남은 오류 3건("허리가 아파서 못 일어나요", 1턴의 "넘어졌어요", "네?")은 런타임 **안전망 규칙**이 해제를 알림이나 재질문으로 바꿉니다. 평가 문장은 저희가 직접 쓴 것이라 독립 테스트셋이 아닙니다.

[r3 학습 코드 · 실행 환경 · 단계별 실측](training/stage3/README.md) · [노트북](notebooks/stage3_text_lora.ipynb) · [데이터 샘플 · 해시](data/stage3/README.md) · [W&B](https://wandb.ai/2091126-hansung-university/aiot-fall-detection/runs/d6vgrqgc)

## 3. 런타임 — 장치가 고장 나도 감시는 멈추지 않습니다

```text
감시 ─ 후보(p ≥ 0.5) ─ 자세 ≥ 50° ─ "괜찮으세요?" ─ 녹음 ─ ASR ─ LLM ─ 안전망 ─┬─ close_event → "알겠습니다" → 감시
                                                                               ├─ raise_alert → "도움을 요청했어요" + 텔레그램
                                                                               ├─ ask_checkin → 다음 질문 (최대 4턴)
                                                                               └─ 무응답 2회 → 텔레그램 + "도와주세요!" ×3
```

- **안 죽는 설계**: 폰 재생·녹음 실패, 대화 도중 BLE 끊김, LLM 오류가 생겨도 프로그램을 종료하지 않습니다. 질문 자체를 못 하면 알림으로 넘깁니다. 알림 안내음 재생이 실패해도 알림은 그대로 나갑니다.
- **마이크 입력 게이트**: 20 ms 프레임 레벨이 기준(기본 800)을 넘는 소리가 합계 100 ms 이상일 때만 음성 인식에 넘깁니다. 조용한 소음에서 ASR이 "응", "음"을 지어내 대답으로 처리하는 것을 막습니다.
- **폰 오디오 복구**: 오디오가 멈추면 한 번 다시 만들고, 그래도 안 되면 기본 플레이어로 재생합니다. 단계마다 시간 제한이 있습니다.
- **센서 대기 모드**(`FALL_SENSOR_WAIT=1`): 보드가 꺼져도 폰 페이지는 유지하고 센서를 계속 다시 찾습니다.
- **기록**: 센서 원본(`raw.csv`), 창별 점수, 자세 판정, 대화 턴, 안전망 개입, 알림 결과를 `logs/<시각>/`에 남깁니다. 기록 중 오류가 나면 기록만 끄고 감지는 계속합니다.

```sh
# Jetson (저장소 루트). llama-server로 r3 GGUF를 먼저 띄우고, 폰에서 출력된 링크를 엽니다.
python3 -m runtime live --ble-address "$NANO_BLE_ADDRESS" \
  --asr-dir "$HOME/models/sherpa-onnx-zipformer-korean-2024-06-24" \
  --phone-bind auto --phone-url https://<시연 도메인> --alerts
```

`--alerts`를 줘야만 실제 알림이 나갑니다. 텔레그램을 쓰려면 `FALL_AGENT_ALERT_BACKEND=telegram`, `FALL_AGENT_TELEGRAM_BOT_TOKEN`, `FALL_AGENT_TELEGRAM_CHAT_ID`를 환경변수로만 설정하세요. 저장소에는 넣지 않습니다. USB 유선 센서(`--port`)나 Jetson 직결 마이크·스피커(`--mic/--speaker`)도 쓸 수 있습니다. [유선 IMU](docs/wired-imu.md) · [로컬 모델 준비](docs/local-dialogue.md) · [폰 음성](docs/phone-audio.md)

## 학습 · 실행 인프라

| 역할 | 장비 |
|---|---|
| LLM 학습 · 교사 생성 | 한성대 SW중심대학 GPU 서버 vi005, **NVIDIA RTX PRO 6000 Blackwell Max-Q 96 GB × 1**. gpt-oss-20b(vLLM)도 같은 GPU에서 실행. r3 학습 약 6분 |
| CNN 학습 · 평가 | 연구실 서버(GTX 1050)와 CPU. 3.2만 파라미터라 GPU가 거의 필요 없음 |
| 엣지 추론 | Jetson Orin Nano (JetPack R36.4.7). LLM은 llama.cpp CUDA(`-ngl 99`), CNN과 ASR은 CPU |
| 센서 | Arduino Nano 33 BLE 내장 IMU, 100 Hz BLE 스트리밍 |
| 공개 경로 | 폰 → Cloudflare Tunnel → Nginx Proxy Manager → Tailscale → Jetson:8790 (TLS는 프록시에서 종단) |
| 기록 · 배포 | W&B(학습), Hugging Face(모델), GitHub(코드) |

## 재현 자료

- **제출 모델**: [GGUF r3](https://huggingface.co/yeopeter1031/aiot-fall-qwen3.5-2b-gguf-r3/tree/e348c3949cd5184f81a7608b9eb03f4df1739431) — `Fall-Agent-Qwen3.5-2B-stage3-Q4_K_M.gguf`, SHA-256 `36d07be57e26293cdd92ce433f135890c2b9162eda7f0eaa1153438c6532b01a` · 이전 판 [r2](https://huggingface.co/yeopeter1031/aiot-fall-qwen3.5-2b-gguf-r2) · [r1](https://huggingface.co/yeopeter1031/aiot-fall-qwen3.5-2b-gguf-r1)
- **r3 학습**: [코드와 실행 환경](training/stage3/README.md) · [노트북](notebooks/stage3_text_lora.ipynb) · [데이터 샘플·해시](data/stage3/README.md). 공개 코드로 학습 데이터를 다시 조립하면 원본과 SHA-256이 바이트 단위로 같습니다(`9bcbf6e1…`).
- **r1 자료**: [LoRA + 체크포인트](https://huggingface.co/yeopeter1031/aiot-fall-qwen3.5-2b-lora-r1/tree/acd4d0a750731a600386d27c3969deb789dc6f1e) · [교사 10K 데이터](https://huggingface.co/datasets/yeopeter1031/aiot-fall-dialogue-teacher-10k-r1/tree/9082fca9a954148bba5deeee6cdb459b457414b2) · [합성 음성](https://huggingface.co/datasets/yeopeter1031/aiot-fall-dialogue-synthetic-audio-r1/tree/0b899dc20412071f3da36cea538b66e5b12ff144) · [Colab 노트북](https://colab.research.google.com/github/yeounhyeok/aiot-fall-agent/blob/main/notebooks/fall_dialogue_sft.ipynb)
- **시연 화면 미리보기**(보드·폰 없이): `python demo_view.py --trials <nano33 trial 폴더> --port 8791`. 기록된 trial을 실제 감지기에 흘려 보내고 대화는 대본으로 재생합니다.

## 한계 (정직하게)

- **센서**: 실측은 1명, 센서 1개, 왼쪽 골반, 24분짜리 한 세션입니다. 18/18은 일반 낙상 감지 성능이 아닙니다. 자세 기준 50°는 실제 낙상 라이브 표본 몇 건으로 정했고, 앉은 채 끝나는 낙상이나 바로 일어나는 경우는 검증하지 않았습니다.
- **LLM**: 학습 데이터는 교사 모델이 만든 합성 텍스트이고, 평가 39문장은 저희가 직접 썼습니다. 독립 테스트셋이 아닙니다.
- **음성**: 화자 1명, 조용한 실내 조건에서만 시험했습니다.
- **알림**: 텔레그램 메시지 알림이며 응급 신고 기능이 아닙니다. 보호자에게 전화를 거는 기능은 구현하지 않았습니다.

---

<details>
<summary><b>r1 상세: 10K 교사 데이터와 TTS→STT 증류 파이프라인</b></summary>

```text
① openai/gpt-oss-20b: 한국어 상황·장치 질문·사용자 응답 대본 작성
                |
② 사용자 응답 → MMS-TTS-kor → 16 kHz WAV → clean / noise / clip → Whisper-base
                |                                                 |
                |                           모의 센서 상태 + 질문 + STT 전사 (두 턴)
                |                                                 |
③               └─ 원 대본은 여기서 제외              +------------+------------+
                                                    |                         |
                                         20B 블라인드 검토          20B 교사 독립 응답
                                         행동·인용 기준 생성         다음 행동 JSON 생성
                                                    |                         |
                                                    +------ 일치·근거 검사 -----+
                                                                 |
④ 후보 14,680 → 최종 10,000 → 첫 관측 턴별 분할 → 학습 9,464 / 검증 536
                                                                 |
⑤ Qwen3.5-2B + LoRA  ←  전사를 입력으로, 교사의 최종 행동 JSON을 정답으로 SFT
```

**① 한국어 대본 작성.** `openai/gpt-oss-20b`가 장치 질문과 사용자 응답을 작성했습니다(온도 0.95). 사용자 응답은 다음 단계에서 음성으로 합성합니다.

**② 장치가 실제로 받게 될 입력을 만들었습니다.** `facebook/mms-tts-kor`로 사용자 응답을 16 kHz WAV로 합성했습니다. 턴마다 깨끗한 음성, 잡음 추가, 끝 잘림을 65:24:11 가중치로 뽑았습니다. `openai/whisper-base`로 한국어를 greedy 전사하고 틀린 단어도 고치지 않았습니다. 학생에게 남는 것은 각 턴의 `sensor`, `device`, `transcript`뿐입니다.

**③ 교사 라벨 생성.** 같은 GPT-OSS-20B에 두 가지 요청을 따로 보냈습니다. 검토 요청에서는 원 대본 없이 관측 이력을 읽고 행동 경로와 마지막 발화의 근거 구절을 골랐습니다. 답안 생성 요청에서는 검토 라벨을 보여주지 않고 `evidence`, `call`, `next_prompt`를 받았습니다. 함수·인자·후속 경로와 인용 근거를 대조하고, 검사를 통과하지 못하면 다른 시드로 한 번만 재시도했습니다.

**④ 검사를 통과한 것만 SFT 예제로 바꿨습니다.** 대화 초안 23,760개에서 교사 단계로 21,075개가 넘어갔습니다. 1차 또는 재시도를 통과한 후보 14,680개에서 질문 반복·근거가 부족한 종료/경보 등을 제외해 서로 다른 두 턴 이력 **10,000개**를 남겼습니다. 팀원은 공유된 교사 라벨과 TTS→STT 사례를 직접 확인했습니다(1만 건 전체가 아닌 사례 검토입니다). 같은 첫 관측 턴을 공유하는 이력들은 해시로 묶어 학습·검증 양쪽에 걸치지 않게 했습니다.

**학습 예시.** 장치가 “지금 어디가 불편하세요?”라고 물었을 때 Whisper는 “이 혹 실문화 피쳐봐서 물건이”라고 전사했습니다. 교사는 이 말만으로 상태를 단정하지 않고 다시 묻는 행동을 골랐습니다.

```json
{"evidence":"이 혹 실문화 피쳐봐서 물건이","call":{"name":"ask_checkin","arguments":{"reason":"unclear_reply"}},"next_prompt":"clarify_status"}
```

**⑤ 교사의 판단 결과를 2B 학생에게 증류했습니다.** 여기서 지식 증류는 교사의 확률분포나 숨은 사고 과정을 복사하는 것이 아닙니다. `Qwen/Qwen3.5-2B`에 동일한 관측 이력을 주고, **교사가 채택한 최종 JSON과 EOS 한 개**를 생성하게 하는 지도 미세조정(SFT)입니다. 질문·이력·패딩 토큰은 `-100`으로 마스킹해 손실에서 제외했습니다.

| 학생 학습 설정 | 실제 사용값 |
|---|---|
| 업데이트 범위 | 기본 가중치 고정. 언어층의 선형 어텐션·셀프 어텐션·MLP 투영에만 LoRA 적용, 비전부 제외 |
| LoRA | rank 16, alpha 32, dropout 0.05 · 학습 파라미터 16,819,200개(전체의 0.754%) |
| 최적화 | BF16, AdamW, LR 0.0001, warmup 10스텝 뒤 cosine · microbatch 4 × 누적 4 |
| 학습 길이 | 9,464건 × 1에폭, 592 업데이트 · 최종 step 592 어댑터를 평가 |
| 비교 조건 | 같은 536개 검증 입력, thinking off, greedy, 최대 160개 생성 토큰 · 함수 이름·인자·후속 질문 경로 모두 일치해야 행동 정답 |

#### r1 평가 결과: 교사와의 행동 일치도

| 검증 지표 | 미튜닝 | SFT |
|---|---:|---:|
| 행동 전체 일치 | 0/536 | 512/536 (95.5%) |
| 근거까지 포함한 JSON 전체 일치 | 0/536 | 422/536 (78.7%) |
| 교사 경보를 놓침 | 32/32 | 2/32 |
| 교사 비경보에 경보를 냄 | 0/504 | 0/504 |

항상 상태 재확인만 고르는 기준선도 444/536(82.8%)입니다. SFT는 이보다 68건을 더 맞혔지만, 직전 질문을 반복해야 하는 19건은 모두 상태 재확인으로 돌렸습니다. 미튜닝 0점은 이 직접 호출 조건에서 지정한 함수 형식을 맞히지 못했다는 뜻입니다. **이 점수는 합성 전사에서의 교사 일치도이지 실사용 낙상 감지 정확도가 아닙니다.** [집계 원본](https://huggingface.co/yeopeter1031/aiot-fall-qwen3.5-2b-lora-r1/resolve/acd4d0a750731a600386d27c3969deb789dc6f1e/evaluation.json)

</details>

<details>
<summary><b>Discord 알림 (선택)</b></summary>

[알림 함수](notifications/discord_alert.py)는 대화 모델의 결정 JSON을 받아 `raise_alert` + `help_requested`이고 `next_prompt`가 `null`일 때만 고정 문구를 보냅니다. 센서 후보·재확인·상황 종료는 전송하지 않습니다. 원음·전사·인용·사용자 정보도 보내지 않습니다. 외부 알림은 선택 사항이며 오프라인에서는 로컬 장치 동작을 우선하세요.

- 장치 실행 환경에 `FALL_AGENT_DISCORD_WEBHOOK_URL`을 비공개로 설정하세요. 실제 URL은 저장소에 넣지 않습니다.
- 연결 테스트: `python3 notifications/discord_alert.py --test` (실제 채널에 테스트 메시지 1건 전송).
- 장치 통합: 이벤트가 확정될 때 한 번 `notify_decision(decision)`을 호출하거나, `python3 notifications/discord_alert.py --decision-stdin < decision.json`으로 전달하세요. 반환값 `sent`에는 Discord 메시지 ID가 포함됩니다. `unconfirmed`는 전송 여부가 불명확하므로 자동 재시도하지 않습니다. 이는 채널 알림이며 응급 신고 기능이 아닙니다.

</details>

<details>
<summary><b>초기 파일럿 (현재 결과와 별개)</b></summary>

#### 바로 실행 (저장소 루트, Python 3 표준 라이브러리)
```sh
python3 harness.py examples/cases.jsonl
python3 harness.py examples/cases.jsonl examples/mock_predictions.jsonl
python3 -m unittest -v
```
예시는 AI가 만든 모의 대화 3건으로, 팀이 검수한 학습·테스트셋이 아닙니다. 모의 예측 하나는 도움 요청을 잘못 해제하도록 작성했습니다. 정상 출력은 3건 중 정확히 일치 2건, 도움 요청 오해제 1건입니다. **모델 성능이 아닙니다.**

#### 초기 파일럿의 사례 작성 규칙
1. `examples/cases.jsonl`을 참고해 `data/team_cases.jsonl`에 가명·모의 상황으로 원본을 한 줄씩 작성합니다. `id`는 사례별 고유값, `family`는 같은 원본과 변형이 공유하는 값입니다. 센서 상태가 모의인지 실측인지 표시합니다. 실제 이름, 연락처, 녹음은 커밋하지 않습니다.
2. 정답은 `raise_alert(help_requested)`, `ask_checkin(unclear_reply)`, `close_event(false_alarm)` 중 선택합니다. 이것은 첫 실험용 계약이며 의료 대응 기준이 아닙니다. 무응답 타이머는 LLM 채점 대상이 아닙니다.
3. 원본을 팀원이 교차 검토합니다. `source`에 작성 방식, 추가 필드 `reviewer`와 `review_note`에 검수자 별칭과 수정 이유를 남깁니다. 원본 단위로 `train`, `val`, `test`를 지정한 뒤 train에만 변형을 추가합니다. 모든 분할을 한 파일로 검사해야 가족 간 누출을 잡을 수 있습니다.
4. 모델에는 `sensor`, `question`, `reply`만 전달합니다. `gold`, ID, 출처는 프롬프트에 넣지 않습니다. 같은 테스트 사례로 모델별 `{"id":"…","call":{"name":"…","arguments":{"reason":"…"}}}` 예측 파일을 만들어 각각 채점합니다.

</details>
