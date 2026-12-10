// Host-side driver for fall_batch.h (built and driven by runtime/test_fw_nano33.py).
//   fw_dump pack <raw12 hex>              -> packed 12-byte row (hex)
//   fw_dump missed <prev> <cur>           -> missed sample count
//   fw_dump ticks <n>                     -> microseconds (mod 2^32) for an unwrapped tick count
//   fw_dump ring <ringN:16|128> <K> <seqs comma list> [<K2> <seqs2>...]
//        pushes samples (row bytes derived from seq, us = seq*10000), then take()s until empty; prints
//        "ok <accepted> <rejected>" then one notification hex per line. Several (K, seqs) groups run in order
//        on the same ring, which exercises index wrap-around.
//   fw_dump stress                        -> two threads, 300k samples with random gaps; prints "stress ok N" or the first error
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <random>
#include <thread>
#include <vector>
#include "fall_batch.h"

using namespace fallbatch;

static Sample make(uint32_t seq) {
  Sample s;
  s.seq = seq;
  s.us = seq * 10000u;
  for (int b = 0; b < 12; ++b) s.row[b] = (uint8_t)(seq * 7 + b);
  return s;
}

template <uint16_t N>
static int run_ring(int argc, char **argv) {
  static Ring<N> ring;
  unsigned accepted = 0, rejected = 0;
  std::vector<std::vector<uint8_t>> out;
  for (int a = 3; a + 1 < argc; a += 2) {        // argv[a] = K, argv[a+1] = seq list
    int k = atoi(argv[a]);
    char *list = strdup(argv[a + 1]);
    for (char *tok = strtok(list, ","); tok; tok = strtok(nullptr, ",")) {
      if (ring.push(make((uint32_t)strtoul(tok, 0, 10)))) ++accepted; else ++rejected;
    }
    free(list);
    uint8_t buf[HEAD + ROW * KMAX];
    while (uint16_t len = ring.take((uint8_t)k, buf)) out.emplace_back(buf, buf + len);
  }
  printf("ok %u %u\n", accepted, rejected);
  for (auto &v : out) { for (uint8_t c : v) printf("%02x", c); printf("\n"); }
  return 0;
}

static int stress() {
  static Ring<128> ring;
  const uint32_t TOTAL = 300000;
  std::atomic<bool> done{false};
  std::thread prod([&] {
    std::mt19937 g(1);
    uint32_t seq = 0;
    for (uint32_t n = 0; n < TOTAL; ++n) {
      if (g() % 50 == 0) seq += 1 + g() % 3;   // sampler-side gap (missed samples)
      while (!ring.push(make(seq))) { if (g() % 4 == 0) seq += 1; std::this_thread::yield(); }  // ring full: drop = gap
      ++seq;
      if (g() % 8 == 0) std::this_thread::yield();
    }
    done = true;
  });
  uint32_t got = 0, lastSeq = 0; bool have = false;
  std::mt19937 g(2);
  uint8_t buf[HEAD + ROW * KMAX];
  while (!done || ring.backlog()) {
    uint8_t k = 1 + g() % KMAX;
    uint16_t len = ring.take(k, buf);
    if (!len) { std::this_thread::yield(); continue; }
    uint32_t seq = buf[0] | buf[1] << 8 | buf[2] << 16 | (uint32_t)buf[3] << 24;
    uint32_t us = buf[4] | buf[5] << 8 | buf[6] << 16 | (uint32_t)buf[7] << 24;
    int n = (len - HEAD) / ROW;
    if (n != k || us != seq * 10000u) { printf("stress FAIL header seq=%u us=%u n=%d k=%d\n", seq, us, n, k); return 1; }
    for (int j = 0; j < n; ++j) for (int b = 0; b < 12; ++b)
      if (buf[HEAD + ROW * j + b] != (uint8_t)((seq + j) * 7 + b)) { printf("stress FAIL row seq=%u j=%d\n", seq, j); return 1; }
    if (have && seq <= lastSeq) { printf("stress FAIL order %u <= %u\n", seq, lastSeq); return 1; }
    lastSeq = seq + n - 1; have = true; got += n;
  }
  prod.join();
  printf("stress ok %u\n", got);
  return 0;
}

int main(int argc, char **argv) {
  if (argc >= 3 && !strcmp(argv[1], "pack")) {
    uint8_t raw[12], out[12];
    for (int i = 0; i < 12; ++i) { unsigned v; sscanf(argv[2] + 2 * i, "%2x", &v); raw[i] = (uint8_t)v; }
    pack_row(out, raw);
    for (int i = 0; i < 12; ++i) printf("%02x", out[i]);
    printf("\n");
    return 0;
  }
  if (argc == 4 && !strcmp(argv[1], "missed")) { printf("%u\n", missed(strtoul(argv[2], 0, 10), strtoul(argv[3], 0, 10))); return 0; }
  if (argc == 3 && !strcmp(argv[1], "ticks")) { printf("%u\n", ticks_to_us(strtoull(argv[2], 0, 10))); return 0; }
  if (argc >= 5 && !strcmp(argv[1], "ring")) return atoi(argv[2]) == 16 ? run_ring<16>(argc, argv) : run_ring<128>(argc, argv);
  if (argc == 2 && !strcmp(argv[1], "stress")) return stress();
  fprintf(stderr, "usage\n");
  return 2;
}
