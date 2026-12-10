// Pure logic of the Nano 33 BLE IMU firmware (no Arduino dependency, so it is unit-tested on the host:
// runtime/test_fw_nano33.py). Samples come from the BMI270 data-ready path (fall_nano33_ble sampler by the team),
// notifications are batched (K = 1..5) as runtime/ble_imu.py expects.
#pragma once
#include <stdint.h>

namespace fallbatch {

static const uint8_t  KMAX = 5;
static const uint16_t HEAD = 8, ROW = 12;

inline int16_t clamp16(int32_t v) { return v > 32767 ? 32767 : (v < -32768 ? -32768 : (int16_t)v); }
inline int16_t le16(const uint8_t *p) { return (int16_t)(uint16_t)(p[0] | (p[1] << 8)); }
inline void put32le(uint8_t *p, uint32_t x) { for (unsigned i = 0; i < 4; ++i) p[i] = (uint8_t)(x >> (8 * i)); }
inline void put16be(uint8_t *p, int16_t v) { p[0] = (uint8_t)((uint16_t)v >> 8); p[1] = (uint8_t)((uint16_t)v & 0xFF); }

// BMI270 gyro (+-2000 dps) is 16.384 LSB/dps; the runtime (MPU6050 scale) divides by 16.4.
inline int16_t gyro_to_mpu(int16_t r) {
  int64_t n = (int64_t)r * 16400;
  n += (n >= 0) ? 8192 : -8192;
  return clamp16((int32_t)(n / 16384));
}

// raw: BMI270 DATA_8..DATA_19 = acc x,y,z, gyr x,y,z (int16 little-endian). Accel range must be +-16 g (2048 LSB/g,
// the same scale as the MPU6050 +-16 g the wired data was recorded with). Output row: 6 x int16 big-endian.
inline void pack_row(uint8_t out[12], const uint8_t raw[12]) {
  for (int i = 0; i < 3; ++i) put16be(out + 2 * i, le16(raw + 2 * i));
  for (int i = 0; i < 3; ++i) put16be(out + 6 + 2 * i, gyro_to_mpu(le16(raw + 6 + 2 * i)));
}

// SENSORTIME: 24 bit, 39.0625 us/LSB, 100 Hz = 256 ticks. Number of samples missed between two reads.
inline uint32_t missed(uint32_t prev, uint32_t cur) {
  uint32_t d = (cur - prev) & 0xFFFFFF;
  uint32_t n = (d + 128) >> 8;
  return n > 1 ? n - 1 : 0;
}

// 39.0625 us = 625/16 us. Unwrapped 64-bit tick count -> microseconds modulo 2^32.
inline uint32_t ticks_to_us(uint64_t ticks) { return (uint32_t)((ticks * 625) / 16); }

struct Sample { uint32_t seq, us; uint8_t row[12]; };

// Single producer (sampler thread: push, writes head) / single consumer (BLE loop: take/discard, writes tail).
template <uint16_t N>
struct Ring {
  Sample s[N];
  volatile uint16_t head = 0, tail = 0;

  uint16_t backlog() const { return (uint16_t)((head + N - tail) % N); }

  bool push(const Sample &x) {  // false = full: the sample is dropped and shows up as a seq gap
    uint16_t h = head, nxt = (uint16_t)((h + 1) % N);
    if (nxt == tail) return false;
    s[h] = x;
    __sync_synchronize();       // publish the data before moving head
    head = nxt;
    return true;
  }

  void discard_all() { tail = head; }

  // Writes one notification of k whole samples with consecutive seq: seq u32 LE | first us u32 LE | k rows.
  // Samples in front of a seq discontinuity are discarded (the host would reset its window there anyway),
  // so a batch never hides a gap. Returns the notification length, 0 if no complete batch is ready.
  uint16_t take(uint8_t k, uint8_t *out) {
    if (k < 1 || k > KMAX) k = 1;
    uint16_t t = tail, n = backlog();
    while (n >= k) {
      uint16_t i = 1;
      for (; i < k; ++i)
        if (s[(t + i) % N].seq != s[(t + i - 1) % N].seq + 1) break;
      if (i == k) {
        const Sample &f = s[t];
        put32le(out, f.seq);
        put32le(out + 4, f.us);
        for (uint16_t j = 0; j < k; ++j)
          for (uint16_t b = 0; b < ROW; ++b) out[HEAD + ROW * j + b] = s[(t + j) % N].row[b];
        tail = (uint16_t)((t + k) % N);
        return (uint16_t)(HEAD + ROW * k);
      }
      t = (uint16_t)((t + i) % N);
      n = (uint16_t)(n - i);
      tail = t;
    }
    return 0;
  }
};

}  // namespace fallbatch
