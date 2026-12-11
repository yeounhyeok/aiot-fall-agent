# UNO R4 WiFi 착용 센서 → Jetson BLE

`보조배터리 → UNO R4 WiFi + MPU6050 → BLE → Jetson CNN` · `마이크 / 스피커 → Jetson 유선`

별도 공유기나 인터넷 없이 센서 신호만 전송합니다. Discord 알림을 사용할 때만 외부 네트워크가 필요합니다. 무선 음성 장치와 클라우드 추론은 사용하지 않습니다.

1. 전원을 끄고 MPU6050의 SDA/SCL을 UNO의 **SDA/SCL 표기 핀**에, GND를 공통 접지에 연결합니다. 센서 모듈 전원 및 풀업 전압을 회로도와 대조하세요. 3.3 V 전용 센서는 5 V 신호선에 직결하지 않습니다. AD0 Low(0x68)가 기본입니다.
2. PC의 Arduino IDE에서 **Arduino UNO R4 WiFi** 보드와 `ArduinoBLE` 라이브러리를 선택하고 [BLE 스케치](../firmware/ble_imu/ble_imu.ino)를 업로드합니다. R3용 스케치와 구분하세요. 보드 연결 펌웨어는 ArduinoBLE 호환 버전이 필요합니다. PC에서 분리한 뒤 USB-C 보조배터리로 전원을 공급하면 시리얼 터미널을 기다리지 않고 `Fall-IMU`로 광고합니다.
3. Jetson에 BlueZ와 에이전트 Python 환경의 `bleak` 패키지가 필요합니다(`python3 -m pip install bleak`). `bluetoothctl list`에 컨트롤러가 있는지 확인하고, `bluetoothctl`에서 `power on`, `scan on`으로 본인 보드의 `Fall-IMU` 주소를 확인한 뒤 `scan off`, `quit`를 실행합니다. 보드 이름만 보고 자동 연결하지 않습니다. 주소 선택은 암호 인증이 아니므로 이 버전은 통제된 시연 환경용입니다.
4. [로컬 대화 준비](local-dialogue.md)에 따라 기존 마이크·스피커와 WAV, 한국어 Zipformer, GGUF 서버를 준비한 뒤 저장소 루트에서 실행합니다. 주소와 경로는 실제 값으로 바꾸세요.

```sh
python3 -m runtime live --ble-address "$UNO_BLE_ADDRESS" --asr-dir "$HOME/models/sherpa-onnx-zipformer-korean-2024-06-24"
```

**데이터 계약:** 목표 측정 주기는 100 Hz입니다. 알림 1건 = 20바이트로, 표본 순번·보드 `micros()`(각 uint32 little-endian) + 가속도 XYZ·각속도 XYZ(각 int16 big-endian)입니다. CNN은 USB와 동일한 단위·전처리·3초 창을 사용합니다. 빠진 순번과 잘못된 표본 간격을 건너 이어 붙이지 않습니다. 단절·장기 지연은 ‘정상/회복’으로 판정하지 않고 오류로 종료합니다. 무선 상태를 복구한 뒤 프로그램을 다시 시작하세요.

**USB 백업:** 같은 R4 스케치에서 BLE 구독이 없고 PC/Jetson 시리얼 포트가 열려 있으면 USB로 `IMU1` 프레임을 출력합니다. BLE 프로그램을 종료하고 USB 데이터 케이블을 Jetson에 연결한 뒤 `--ble-address` 대신 `--port /dev/ttyACM0`(실제 포트로 교체)를 사용하세요. BLE 초기화 장애 시에는 기존 유선 스케치를 별도로 사용할 수 있습니다. 실제 보드 펌웨어 업로드, BLE 링크의 지속 처리율, 착용 상태에서의 동작은 검증 전입니다.


## Nano 33 BLE (무선 착용 센서)

UNO R4 WiFi 대신 Nano 33 BLE(BMI270)를 센서로 쓰는 경로입니다. 센서만 무선이며 음성은 BLE로 보내지 않습니다.
**상태: 컴파일(arduino:mbed_nano 4.6.0, ArduinoBLE 2.1.1, BMI270_BMM150 1.2.4)과 PC 시험(`runtime/test_fw_nano33.py`)까지만 검증. 보드 실기 미검증.**

1. 업로드: `firmware/nano33_ble_imu/` (`nano33_ble_imu.ino` + `fall_batch.h`, 보드 `Arduino Nano 33 BLE`). 업로드 뒤 USB를 뽑고 보조배터리로 켭니다. 이름 `Fall-IMU-N33`(수신부는 `Fall-IMU`로 시작하는 이름을 찾습니다).
2. 링크 점검(Jetson, torch 불필요): `python -m runtime.ble_imu scan` → `python -m runtime.ble_imu check <주소> --seconds 60`. 팀원의 `fall_ble_check.py`도 같은 디코더와 창 규칙을 쓰므로 그대로 쓸 수 있습니다.
   - 합격 기준: 약 100 Hz, `seq_gaps=0`, 간격 8~12 ms 이탈 0. 아니면 런타임이 3초 창을 계속 리셋합니다.
   - 정지 상태 평균 가속도 크기가 약 1 g인지 봅니다. 모델 입력은 ‖a‖, ‖ω‖, 창 시작 대비 기울기 각도라서 축의 순서·부호는 판정에 영향이 없습니다(유선 기준 방향 x≈+1.0 g와 다르더라도 무방).
   - 시리얼을 열어 두면 2초마다 `STAT produced= notif= K= ringFull= missed= backlogDrops=`가 나옵니다. `missed`/`ringFull`/`backlogDrops`가 0이 아니면 그만큼 seq 틈이 생긴 것입니다.
3. 실행: 기존 `BluetoothIMU` 경로 그대로(`runtime/__main__.py`).

설계 요점 (채취부는 팀원 스케치, 전송부는 이 저장소의 배치 방식을 합친 것)
- 채취: 별도 스레드가 BMI270 data-ready(accel·gyro 모두 새 값)일 때만 읽고, 같은 읽기에서 SENSORTIME(24비트, 39.0625 µs/LSB)을 받습니다. 센서가 만들었는데 못 읽은 표본은 `seq`를 건너뛰어 남깁니다(메우지 않음). `us`는 SENSORTIME을 풀어 쓴 실제 센서 시간입니다.
- 전송: 알림 하나에 표본 K개(1~5). 수신부가 K를 협상합니다(길이가 잘리면 줄임, 실패하면 오류). 100 Hz에 알림은 초당 20~100개입니다. K=1은 기존 20바이트 형식과 같습니다. 배치는 연속 seq 표본만 담고, 틈 앞의 표본은 버립니다(수신부가 거기서 창을 리셋하므로 손실 없음).
- 샘플은 MPU6050 스케일(가속도 2048 LSB/g, 자이로 16.4 LSB/dps)로 보내 수신부와 CNN을 바꾸지 않습니다.
- 라이브러리 기본 ±4 g는 실측 낙상 최대 5.3 g를 자르므로, 펌웨어가 ACC_RANGE를 ±16 g로 바꾸고 읽어서 확인합니다(실패 시 LED 3회 점멸). 오류 점멸: 2회 IMU 초기화, 3회 가속도 범위, 4회 BLE 초기화.
- 밀림 정책: 대기 표본이 48개(0.48초)를 넘으면 오래된 것을 버려 틈으로 남깁니다. 링 버퍼(128)가 차면 그 표본을 버립니다. 어느 쪽도 수신부의 창 리셋으로 드러납니다.
- BLE 구독이 없고 USB 시리얼이 열려 있으면 `IMU1` 프레임을 USB로 냅니다(`--port` 백업).

PC에서 확인한 것: 포장·스케일·포화가 수신부 디코더와 일치(최대 오차 0.001 g, 0.5 dps 미만), 놓친 표본 계산, 배치 조립(틈 처리, 링 감김, 가득 참, K 범위), 두 스레드 스트레스(30만 표본, 순서·내용 무결). 보드에서만 확인되는 것: BLE 지속 처리율과 K 협상 결과, ±16 g 레지스터 쓰기가 라이브러리 설정과 충돌하지 않는지, SENSORTIME 해석(놓친 표본 감지와 `us`가 여기에 의존), ARM에서의 스레드 간 메모리 순서(PC 시험은 x86이라 이를 검증하지 못함).
