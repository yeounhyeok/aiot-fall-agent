// Arduino Nano 33 BLE Rev2 (BMI270): wearable fall-IMU BLE peripheral. Sensor only; no audio over BLE.
// Hybrid of two designs:
//  - sampling (teammate's fall_nano33_ble): own thread, BMI270 data-ready + SENSORTIME, ring buffer. A sample the
//    sensor produced but we did not read shows up as a seq jump (never bridged); us is real sensor time.
//  - sending (this repo): K samples per notification (K = 1..5, host picks it through the Batch characteristic),
//    so 100 Hz needs only 20..100 notifications/s instead of always 100.
// Emits MPU6050-scale raw samples (accel 2048 LSB/g at +-16 g, gyro 16.4 LSB/dps) so runtime/ble_imu.py and the CNN
// stay unchanged. Notification = seq u32 LE | first-sample us u32 LE | K x (ax ay az gx gy gz, int16 BE).
// K=1 -> 20 bytes (legacy format). Default K=1 until the host writes the Batch characteristic.
// LED: built-in LED on = BLE subscribed. Fault blinks: 2 IMU init, 3 accel range, 4 BLE init (repeating).
// USB serial (if opened, and nobody subscribed over BLE): IMU1 lines for `--port`, and STAT counters every 2 s.
#include <ArduinoBLE.h>
#include <Arduino_BMI270_BMM150.h>
#include <utility/ATT.h>
#include <Wire.h>
#include <mbed.h>
#include "fall_batch.h"

using namespace fallbatch;

static const uint16_t MTU_MAX = HEAD + ROW * KMAX + 3 + 6;   // 77: room for the largest notification
static const uint16_t RING_N = 128;
static const uint16_t MAX_BACKLOG = 48;                      // >0.48 s behind: drop the old samples, leave a gap
static const uint8_t  BMI = 0x68;                            // BMI270 on the internal bus (Wire1)

BLEService imuService("7e516880-7e4e-48f1-a2ab-792dbae80300");
BLECharacteristic sample("7e516880-7e4e-48f1-a2ab-792dbae80301", BLENotify, HEAD + ROW * KMAX, false);
BLEByteCharacteristic batchChar("7e516880-7e4e-48f1-a2ab-792dbae80302", BLERead | BLEWrite);

static Ring<RING_N> ring;
static uint8_t K = 1;
static volatile uint32_t produced = 0, ringFull = 0, missedSamples = 0;
static volatile bool samplerOk = true;
static uint32_t sentNotif = 0, backlogDrops = 0;
static rtos::Thread samplerThread(osPriorityAboveNormal, 4096);

static void fault(uint8_t code) {
  pinMode(LED_BUILTIN, OUTPUT);
  while (true) {
    for (uint8_t i = 0; i < code; ++i) { digitalWrite(LED_BUILTIN, HIGH); delay(150); digitalWrite(LED_BUILTIN, LOW); delay(250); }
    delay(1200);
  }
}

static bool readRegs(uint8_t reg, uint8_t *buf, uint8_t n) {
  Wire1.beginTransmission(BMI);
  Wire1.write(reg);
  if (Wire1.endTransmission(false) != 0) return false;
  if (Wire1.requestFrom((uint8_t)BMI, (size_t)n) != n) return false;
  for (uint8_t i = 0; i < n; ++i) buf[i] = Wire1.read();
  return true;
}

static bool writeReg(uint8_t reg, uint8_t v) {
  Wire1.beginTransmission(BMI);
  Wire1.write(reg);
  Wire1.write(v);
  return Wire1.endTransmission() == 0;
}

static void samplerLoop() {
  bool have = false;
  uint32_t lastST = 0, seq = 0;
  uint64_t ticks = 0;                                     // unwrapped SENSORTIME
  while (true) {
    uint8_t st;
    if (!readRegs(0x03, &st, 1)) { samplerOk = false; delay(2); continue; }
    if ((st & 0xC0) != 0xC0) { delay(1); continue; }       // accel and gyro both have a new sample
    uint8_t b[15];                                         // 0x0C..0x1A: acc 6 B, gyr 6 B, SENSORTIME 3 B
    if (!readRegs(0x0C, b, 15)) { samplerOk = false; delay(2); continue; }
    samplerOk = true;
    uint32_t stime = (uint32_t)b[12] | ((uint32_t)b[13] << 8) | ((uint32_t)b[14] << 16);
    if (have) {
      ticks += (stime - lastST) & 0xFFFFFF;
      uint32_t m = missed(lastST, stime);                  // samples the sensor made while we were not reading
      if (m) { seq += m; missedSamples += m; }
    }
    have = true;
    lastST = stime;
    Sample f;
    f.seq = seq;
    f.us = ticks_to_us(ticks);
    pack_row(f.row, b);
    ++seq; ++produced;
    if (!ring.push(f)) ++ringFull;                         // full: dropped, appears as a seq gap
  }
}

void onBatch(BLEDevice, BLECharacteristic) {                // runs inside BLE.poll() (loop thread): no race with take()
  uint8_t k = batchChar.value();
  K = (k >= 1 && k <= KMAX) ? k : 1;
  ring.discard_all();                                       // never mix batch sizes around a change
}

void onDisconnect(BLEDevice) {
  K = 1;
  batchChar.writeValue((uint8_t)1);
  BLE.advertise();
}

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  Serial.begin(115200);                                     // never waits (power-bank boot is the normal path)
  if (!IMU.begin(BOSCH_ACCELEROMETER_ONLY)) fault(2);       // library: skips the magnetometer; BMI270 accel+gyro at 100 Hz
  Wire1.setClock(400000);
  if (!writeReg(0x41, 0x03)) fault(3);                      // ACC_RANGE = +-16 g (library default +-4 g would clip impacts)
  uint8_t rng = 0;
  if (!readRegs(0x41, &rng, 1) || (rng & 0x03) != 0x03) fault(3);  // verify by reading back
  if (!BLE.begin()) fault(4);
  ATT.setMaxMtu(MTU_MAX);                                   // default 23 = 20-byte payload
  BLE.setLocalName("Fall-IMU-N33");
  BLE.setDeviceName("Fall-IMU-N33");
  BLE.setAdvertisedService(imuService);
  imuService.addCharacteristic(sample);
  imuService.addCharacteristic(batchChar);
  BLE.addService(imuService);
  batchChar.writeValue((uint8_t)1);
  batchChar.setEventHandler(BLEWritten, onBatch);
  BLE.setEventHandler(BLEDisconnected, onDisconnect);
  BLE.setConnectionInterval(6, 12);                         // request 7.5..15 ms; the central decides
  BLE.advertise();
  samplerThread.start(samplerLoop);
}

static void printSample(const Sample &f) {                  // USB fallback: IMU1 line read by `runtime --port`
  const char hex[] = "0123456789ABCDEF";
  Serial.print(F("IMU1,")); Serial.print(f.seq); Serial.print(','); Serial.print(f.us); Serial.print(',');
  for (int i = 0; i < 6; ++i) { Serial.write(hex[f.row[i] >> 4]); Serial.write(hex[f.row[i] & 15]); }
  Serial.print(F("0000"));                                   // temperature slot (ignored by the runtime)
  for (int i = 6; i < 12; ++i) { Serial.write(hex[f.row[i] >> 4]); Serial.write(hex[f.row[i] & 15]); }
  Serial.println();
}

void loop() {
  BLE.poll();
  static uint32_t lastStat = 0;
  static bool wasLive = false;
  const bool live = BLE.connected() && sample.subscribed();
  digitalWrite(LED_BUILTIN, live ? HIGH : LOW);
  if (live != wasLive) { ring.discard_all(); wasLive = live; }  // start fresh: no stale samples after (un)subscribing

  if (live) {
    if (ring.backlog() > MAX_BACKLOG) { ring.discard_all(); ++backlogDrops; }   // far behind: leave an honest gap
    else {
      uint8_t buf[HEAD + ROW * KMAX];
      for (uint8_t i = 0; i < 3; ++i) {                      // a few notifications per pass; sampling continues in its thread
        uint16_t len = ring.take(K, buf);
        if (!len) break;
        sample.writeValue(buf, len);
        ++sentNotif;
      }
    }
  } else if (Serial && ring.backlog()) {
    printSample(ring.s[ring.tail]);
    ring.tail = (uint16_t)((ring.tail + 1) % RING_N);
  } else {
    ring.discard_all();
  }

  if (Serial && millis() - lastStat > 2000) {
    lastStat = millis();
    Serial.print(F("STAT produced=")); Serial.print(produced);
    Serial.print(F(" notif=")); Serial.print(sentNotif);
    Serial.print(F(" K=")); Serial.print(K);
    Serial.print(F(" ringFull=")); Serial.print(ringFull);
    Serial.print(F(" missed=")); Serial.print(missedSamples);
    Serial.print(F(" backlogDrops=")); Serial.print(backlogDrops);
    Serial.print(F(" live=")); Serial.print(live);
    Serial.print(F(" samplerOk=")); Serial.println(samplerOk);
  }
}
