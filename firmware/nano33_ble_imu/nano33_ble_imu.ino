// Arduino Nano 33 BLE Rev2 (BMI270): wearable fall-IMU BLE peripheral. Sensor only; no audio over BLE.
// Emits MPU6050-scale raw samples (accel 2048 LSB/g, gyro 16.4 LSB/dps) so runtime/ble_imu.py and the CNN
// path stay unchanged. Notification = seq u32 LE | first-sample us u32 LE | K x (ax ay az gx gy gz, int16 BE).
// K=1 -> 20 bytes (legacy format). The host picks K (1..5) through the Batch characteristic after it has seen
// which notification length actually fits the negotiated ATT MTU; the default is K=1.
#include <ArduinoBLE.h>
#include <Arduino_BMI270_BMM150.h>
#include <utility/ATT.h>
#include <Wire.h>

static const uint8_t  KMAX = 5;
static const uint16_t MTU_MAX = 8 + 12 * KMAX + 3 + 6;       // 77: room for the largest notification
static const uint32_t TICK_US = 10000;                       // 100 Hz sample grid

BLEService imuService("7e516880-7e4e-48f1-a2ab-792dbae80300");
BLECharacteristic sample("7e516880-7e4e-48f1-a2ab-792dbae80301", BLENotify, 8 + 12 * KMAX, false);
BLEByteCharacteristic batchChar("7e516880-7e4e-48f1-a2ab-792dbae80302", BLERead | BLEWrite);

uint8_t  K = 1, n = 0;
uint8_t  buf[8 + 12 * KMAX];
uint32_t seq = 0, nextUs = 0;
bool     started = false;
uint32_t late = 0;

void fault() {  // fast blink; the board never waits for a serial terminal (power-bank boot is the normal path)
  pinMode(LED_BUILTIN, OUTPUT);
  while (true) { digitalWrite(LED_BUILTIN, HIGH); delay(250); digitalWrite(LED_BUILTIN, LOW); delay(250); }
}

// The library hard-codes +-4 g, but the 42 wired trials were recorded at +-16 g (real falls peak at 5.3 g), so a
// +-4 g stream would clip the impact. Switch ACC_RANGE (0x41) to +-16 g and verify by reading it back;
// readAcceleration() still divides by the +-4 g factor, hence ACC_SCALE.
static const uint8_t BMI270_ADDR = 0x68, REG_ACC_RANGE = 0x41, ACC_RANGE_16G = 0x03;
static const float   ACC_SCALE = 4.0f;  // 16 g / 4 g
bool setAccel16g() {
#ifdef TARGET_ARDUINO_NANO33BLE
  TwoWire &w = Wire1;                   // BMI270 sits on the internal bus (same choice the library makes)
#else
  TwoWire &w = Wire;
#endif
  w.beginTransmission(BMI270_ADDR); w.write(REG_ACC_RANGE); w.write(ACC_RANGE_16G);
  if (w.endTransmission() != 0) return false;
  delay(5);
  w.beginTransmission(BMI270_ADDR); w.write(REG_ACC_RANGE);
  if (w.endTransmission(false) != 0) return false;
  if (w.requestFrom((int)BMI270_ADDR, 1) != 1) return false;
  return (w.read() & 0x03) == ACC_RANGE_16G;
}

void put32(uint8_t *p, uint32_t x) { for (unsigned i = 0; i < 4; ++i) p[i] = (uint8_t)(x >> (8 * i)); }

void put16be(uint8_t *p, float v, float scale) {  // saturate instead of wrapping (gyro +-2000 dps * 16.4 = 32800)
  long r = lroundf(v * scale);
  if (r > 32767) r = 32767; else if (r < -32768) r = -32768;
  p[0] = (uint8_t)((r >> 8) & 0xFF); p[1] = (uint8_t)(r & 0xFF);
}

void onBatch(BLEDevice, BLECharacteristic) {
  uint8_t k = batchChar.value();
  K = (k >= 1 && k <= KMAX) ? k : 1;
  n = 0;  // never mix batch sizes inside one notification
}

void onDisconnect(BLEDevice) {
  K = 1; n = 0; started = false; batchChar.writeValue((uint8_t)1);
  digitalWrite(LEDB, HIGH);
  BLE.advertise();
}

void setup() {
  pinMode(LEDB, OUTPUT); digitalWrite(LEDB, HIGH);  // RGB LEDs are active low
  if (!IMU.begin()) fault();
  if (!setAccel16g()) fault();                      // never stream clipped data silently
  if (!BLE.begin()) fault();
  ATT.setMaxMtu(MTU_MAX);                           // default is 23, i.e. a 20-byte payload
  BLE.setLocalName("Fall-IMU");
  BLE.setDeviceName("Fall-IMU");
  BLE.setAdvertisedService(imuService);
  imuService.addCharacteristic(sample);
  imuService.addCharacteristic(batchChar);
  BLE.addService(imuService);
  batchChar.writeValue((uint8_t)1);
  batchChar.setEventHandler(BLEWritten, onBatch);
  BLE.setEventHandler(BLEDisconnected, onDisconnect);
  BLE.setConnectionInterval(6, 12);                 // request 7.5..15 ms; the central decides
  BLE.advertise();
}

void loop() {
  BLE.poll();
  if (!sample.subscribed()) { n = 0; started = false; digitalWrite(LEDB, HIGH); return; }
  const uint32_t now = micros();
  if (!started) { nextUs = now; started = true; seq += 1; n = 0; digitalWrite(LEDB, LOW); }
  const int32_t lag = (int32_t)(now - nextUs);
  if (lag < 0) return;
  if (lag > 2 * (int32_t)TICK_US) { late++; nextUs = now; n = 0; }  // honest jump: the host drops its window
  float ax, ay, az, gx, gy, gz;
  if (!IMU.readAcceleration(ax, ay, az) || !IMU.readGyroscope(gx, gy, gz)) { nextUs += TICK_US; n = 0; return; }
  uint8_t *p = buf + 8 + 12 * n;
  if (n == 0) { put32(buf, seq); put32(buf + 4, nextUs); }
  put16be(p, ax * ACC_SCALE, 2048); put16be(p + 2, ay * ACC_SCALE, 2048); put16be(p + 4, az * ACC_SCALE, 2048);
  put16be(p + 6, gx, 16.4f); put16be(p + 8, gy, 16.4f); put16be(p + 10, gz, 16.4f);
  nextUs += TICK_US; seq++;
  if (++n >= K) { sample.writeValue(buf, 8 + 12 * K); n = 0; }
}
