# Stage 3 (r3) 학습 데이터 — 샘플

전체 데이터는 이 저장소에 넣지 않았습니다. 여기에는 형식을 보여주는 샘플과, 전체 파일을 검증할 수 있는 해시만 있습니다. 만든 방법과 실행 순서는 [`training/stage3/README.md`](../../training/stage3/README.md)에 있습니다.

| 파일 | 내용 |
|---|---|
| `sample_data.jsonl` | 학습 행 20개(정답 경로별 4개). `history`(센서 문장, 기기 질문, 전사 텍스트) → `final`(근거, 툴콜, 다음 질문). 런타임 입력 형식과 같습니다 |
| `sample_neg.jsonl` | 교사가 새로 만든 부정·정정 답변 16개(상황별 2개). `q`(직전 질문), `intent`(help/safe), `cue`(상황), `text` |
| `sample_short.jsonl` | 짧은 부정 답변("안 괜찮아") 8개 |
| `sample_utts.jsonl` | stage-2 교사 발화 18개(질문 × 의도별 2개). r3에서 1,600개를 다시 씀 |
| `manifest_r3.json` | 학습 설정, 행 수, 라벨 분포, `data.jsonl` SHA-256 |
| `probe_r3.txt` | r3 GGUF 39문장 평가 결과 원문 |
| `SHA256SUMS` | 전체 파일 해시 |

## 전체 파일

| 파일 | 행 수 | SHA-256 |
|---|---|---|
| `utts.jsonl` | 4,355 | `fb8836e81207969851802ef6809357001157d687b9c45c777899e5dd78c991e4` |
| `neg1.jsonl` | 1,207 | `6ca3c1ff490d44adcb9b2cd35da5ddc967a12c31cdf07b92383ede52ecd5a99f` |
| `short.jsonl` | 163 | `e76a1cc155baa33adeeea0cb7b0f9fb19c797dd1e2778a9015c570edcd441243` |
| `neg.jsonl` | 1,859 | `acb320dc38174c54ed58e41a086bf1bd978f1761fd512994d71eb2a093099f41` |
| `data.jsonl` | 3,428 | `9bcbf6e1bc1bdce738bdd68f3b36b3eefdfd29659951d973bde60c007e1d135f` |

- `neg.jsonl` = `neg1.jsonl` + `short.jsonl` × 4 입니다.
- `data.jsonl`은 `neg.jsonl`과 `utts.jsonl`에서 평가 문장과 겹치는 것을 뺀 뒤 1,600개를 골라 조립했습니다. 평가와 겹쳐서 빠진 것은 utts 34개, neg 30개입니다. 학습 3,249행, 검증 179행입니다.
- 라벨 분포(학습): raise_alert 1,707, close_event 1,014, clarify_status 313, offer_help 163, repeat_last 52.
- 문장은 모두 교사 모델(gpt-oss-20b)이 만든 합성 텍스트이고, 실제 사람의 발화나 녹음은 들어 있지 않습니다.
