# Local speech and dialogue

`runtime.dialogue.LocalDialogue` is an adapter for the event loop, not a fall detector or a standalone alert system. Put `runtime/` beside the existing `device_audio/` and `notifications/` directories and run with the repository root on the Python path. No files in the private voice pack, recordings or model weights belong in Git.

## Offline provisioning

- Supply the five mono 16-bit PCM prompt WAVs (`initial_check`, `clarify_status`, `offer_help`, `raise_alert`, `close_event`) in `device_audio/wav/`. `say()` waits for the existing WAV player to finish. `repeat_last` repeats only a successfully played question.
- Supply ALSA `aplay` and `arecord` and select usable speaker and microphone PCMs (`aplay -L`, `arecord -L`). `check()` opens both: it discards a short capture and plays silence. This checks that a PCM opens, not that a person can hear the speaker or that the correct microphone is selected.
- Install NumPy and the pinned Sherpa-ONNX release in the runtime environment. Sherpa-ONNX 2.0.4 includes the fix for dropped Korean word spaces. [Upstream spacing fix](https://github.com/k2-fsa/sherpa-onnx/pull/4132)
- Extract the offline Korean Zipformer model as shown below. The runtime verifies the encoder, decoder, joiner and token table against their SHA-256 digests and runs recognition on the CPU. `arecord` captures five seconds of 16 kHz mono S16_LE PCM into memory. Silence or near silence returns an empty string, and capture errors raise an exception.
- Pre-stage the separately built `Fall-Agent-Qwen3.5-2B-stage3-Q4_K_M.gguf` (Hub: `yeopeter1031/aiot-fall-qwen3.5-2b-gguf-r3`, SHA-256 `36d07be57e26293cdd92ce433f135890c2b9162eda7f0eaa1153438c6532b01a`; the earlier r1 `...-step592-...` and r2 `...-stage2-...` files are no longer accepted by the adapter because their filenames differ). Verify its SHA-256 against the build's trusted manifest before starting `llama-server -m /models/Fall-Agent-Qwen3.5-2B-stage3-Q4_K_M.gguf --host 127.0.0.1 --port 8080 -c 2048 -np 1`. Disable server prompt/request-body logging. The adapter checks `GET /health` and the `model_path` basename in `GET /props`; a filename is **not** a digest attestation. Router-mode servers and `/v1/chat/completions` proxies are not supported.

Run these commands from the repository root to prepare the offline model.

```sh
python3 -m pip install numpy -r runtime/requirements-asr.txt
model=sherpa-onnx-zipformer-korean-2024-06-24
archive="$HOME/models/$model.tar.bz2"
mkdir -p "$HOME/models" &&
  curl -fL -o "$archive" "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$model.tar.bz2" &&
  printf '%s  %s\n' 24bd409318f389cd2de0e295eb1acf91f4e8dfcc0d650490dd2a01f5b50d2c77 "$archive" | sha256sum --check &&
  tar -xjf "$archive" -C "$HOME/models"
```

```python
from pathlib import Path

from runtime.dialogue import LocalDialogue

asr_dir = Path.home() / 'models' / 'sherpa-onnx-zipformer-korean-2024-06-24'
io = LocalDialogue(pack='device_audio/wav', asr_dir=asr_dir,
                   endpoint='http://127.0.0.1:8080', mic=None, speaker=None)
io.check()  # checks local resources only; no Discord send
```

## Event-loop contract

After `say(clip_id)` succeeds, record the **actual spoken question text**, sensor observation and result of `listen()` as `{'sensor': ..., 'device': ..., 'transcript': ...}`. `decide(history)` serializes the last two observed rows (one if only one exists; never pads fictitious replies). Prompt provenance: `protocol.json` from `yeopeter1031/aiot-fall-qwen3.5-2b-lora-r1@acd4d0a750731a600386d27c3969deb789dc6f1e`; base tokenizer revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. The native `/completion` request uses the non-thinking prompt, greedy decoding, seed 42, 160-token limit and no tools. Malformed JSON, duplicate keys, invalid action/reason/route combinations, silence followed by a terminal decision, truncation and unavailable resources are unresolved failures, not alerts or all-clears. Handle failures with a bounded retry/check-in or human review; never close an event merely because an adapter failed. Schema checks do not establish the truth of a well-formed decision.

`decide()` does not send notifications. Only call `notify(decision)` once per independently confirmed event. It delegates to the existing Discord notifier: this separate, optional operation requires network access and a configured webhook. Offline operation cannot deliver a Discord message. Inspect its return status; do not blindly retry an ambiguous send. Do not enable transcript, raw PCM or prompt logging in the caller.

## Verification scope

Physical microphone/speaker playback, wired sensing and live GGUF inference together on the target Jetson have not been verified. The adapter does not automatically download models.

**Dialogue model (stage 2).** Compared with r1 on the same text harness, stage 2 gave no wrong alert and no wrong close on 20 + 35 author-labelled sentences × 10 prompt conditions, and matched 15 of 15 (r1: 12 of 15) real recordings of one speaker in a quiet room through the then-current Whisper ASR. Expected actions were assigned by the author; the 35 sentences share their design list with the training rows, and noise, other speakers and mixed-intent utterances were not tested. See the Hub model card for details.

## 무응답 정책 (no_response_alert)

낙상 후보 뒤 확인 질문(`--max-turns`, 기본 4회)에 **한 번도 말소리가 없으면**(모든 응답이 빈 문자열) `unresolved`로 끝내지 않고 `no_response_alert`로 처리합니다. 스피커로 도움 요청 안내를 재생하고, `--discord`가 켜져 있으면 "응답이 없습니다" 문구의 알림을 한 번 보냅니다(문구는 도움 요청 알림과 다릅니다). 낙상 후 의식이 없거나 말을 못 하는 경우를 놓치지 않기 위한 정책입니다.

- 한 번이라도 말소리가 있었다면(예: 웅얼거림) 기존대로 `unresolved`이고 알림은 가지 않습니다.
- 말은 없지만 괜찮은 사람(예: 폰을 보지 못함)에게도 알림이 갈 수 있습니다. 오경보 쪽으로 기울인 선택입니다. 센서의 회복 여부는 이 판단에 쓰지 않습니다.
- 끄려면 `--no-silence-alert`. 실행 기록의 `meta`에 `silence_alert` 값이 남습니다.
- 모델이 빈 발화에 대해 `raise_alert`를 내는 경우(환각)는 기존 `decide()` 검사가 그대로 막습니다(`terminal decision on silence`). 이 정책은 모델 판정이 아니라 컨트롤러가 직접 결정합니다.

### 이전 Whisper 모델 평가 (2026-12-10)

학습 데이터를 만들 때는 `openai/whisper-base`로 합성 음성을 전사했지만(README ②), 당시 런타임에는 `seastar105/whisper-small-komixv2`를 사용했습니다. 같은 15문장 실녹음(운혁 님 1명, 조용한 실내, CPU)에서 글자 오류율은 base 14.9%, small 8.2%, ko-base 7.5%, ko-small 4.5%였습니다(전사 중앙값 0.24~0.98 s, Jetson 미측정). 이 수치는 해당 녹음의 Whisper 평가 결과입니다. 학습 때 전사기와 런타임 전사기가 다르다는 점은 LLM 쪽 분포 차이로 남습니다.
