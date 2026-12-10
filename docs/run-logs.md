# 실행 기록 (run log)

`python -m runtime live ...`과 `python -m runtime.imu ...`은 **기본으로 모든 것을 기록**합니다. 모델을 고칠 때 "그때 센서가 뭘 봤고 모델이 뭐라고 했는지"를 되돌려 보기 위해서입니다. 끄려면 `--no-log`, 위치는 `--log-dir`(기본 `logs/`, git 제외).

실행마다 `logs/<YYYYmmdd-HHMMSS>/` 폴더가 생깁니다.

| 파일 | 내용 |
|---|---|
| `raw.csv` | 받은 IMU 샘플 전부(100 Hz). 열 `t,seq,us,ax,ay,az,gx,gy,gz`(g, °/s). 센서 카운트로 정확히 복원되는 정밀도, 약 6.4 KB/s(약 23 MB/시간) |
| `events.jsonl` | 한 줄에 사건 하나. `window`(0.25초마다: 앙상블 확률 `p`와 멤버 5개 `members`), `candidate`/`candidate_taken`/`armed`/`rearm`, `stream_reset`(사유 `discontinuity`·`rate_drift`·`parse_error`와 버려진 행 수), `parse_error`, `sensor_error`/`firmware_error`, `snapshot`, `controller`(제어기 로그 줄), `dialogue_turn`(질문·**전사문**·관측·판단·경로) |
| `meta.json` | 모델·가중치 SHA-256, git 커밋, 연결 대상, 임계값(0.5 / 재무장 0.35), 시작·종료 시각, 총 샘플·창 수 |

주의
- `dialogue_turn`에는 사용자가 말한 내용의 전사문이 들어갑니다. 로컬 파일이며 `logs/`는 git에서 제외됩니다. 공유하기 전에 확인하세요.
- 디스크 여유가 200 MB 아래로 내려가면 raw 기록만 멈추고(`raw_stopped` 사건), 기록 중 I/O 오류가 나면 기록만 꺼집니다. 감지는 계속 돕니다.
- `raw.csv`는 센서가 준 샘플입니다. 낙상/일상 라벨은 들어 있지 않으므로, 개선용 데이터로 쓰려면 `t`(또는 `wall`) 기준으로 그때 한 동작을 따로 적어 두세요.

## 도구 (torch 필요, 서버에서도 가능)

```bash
python -m runtime.runlog summarize logs/<폴더>          # 길이, 샘플·창 수, 최대 점수, 리셋, 후보
python -m runtime.runlog rescore logs/<폴더> --model synth_v1   # raw.csv를 다른 모델로 다시 채점해 기록값과 비교
```

`rescore`는 `raw.csv`를 실행 때와 같은 `WindowStream`에 넣습니다. 같은 모델이면 기록된 `p`와 1e-6 안에서 일치합니다. 새로 학습한 모델이 같은 실제 입력에서 어떻게 달라지는지 볼 때 씁니다. 손상된 시리얼 줄(`parse_error`) 뒤의 창은 그 줄이 `raw.csv`에 없어 다를 수 있습니다.
