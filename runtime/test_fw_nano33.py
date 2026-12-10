"""Host tests for the Nano 33 BLE firmware logic (firmware/nano33_ble_imu/fall_batch.h) against the runtime decoder.

Compiles test/fw_dump.cpp with g++ (skipped if there is no compiler). This checks packing, scaling, missed-sample
arithmetic and the batch assembler; it does NOT exercise the board, the BLE stack or the BMI270.
"""
import random
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from .ble_imu import to_imu1_frames
from .imu import parse_frame

FW = Path(__file__).resolve().parents[1] / 'firmware' / 'nano33_ble_imu'
CXX = shutil.which('g++') or shutil.which('c++')


@unittest.skipUnless(CXX, 'no C++ compiler')
class FirmwareLogicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.bin = str(Path(cls.tmp.name) / 'fw_dump')
        r = subprocess.run([str(CXX), '-std=c++17', '-O1', '-Wall', '-Wextra', '-pthread', '-I', str(FW),
                            str(FW / 'test' / 'fw_dump.cpp'), '-o', cls.bin], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_bin(self, *args, timeout=60):
        return subprocess.run([self.bin, *map(str, args)], capture_output=True, text=True, check=True, timeout=timeout).stdout.split('\n')

    def ring(self, n, *groups):
        args = []
        for k, seqs in groups:
            args += [k, ','.join(map(str, seqs))]
        out = self.run_bin('ring', n, *args)
        _, acc, rej = out[0].split()
        return int(acc), int(rej), [bytes.fromhex(x) for x in out[1:] if x]

    @staticmethod
    def notif_seqs(payload):
        seq = struct.unpack_from('<I', payload)[0]
        return list(range(seq, seq + (len(payload) - 8) // 12))

    # --- packing against the runtime decoder ---
    def decode(self, raw12, seq=7, us=123456):
        row = bytes.fromhex(self.run_bin('pack', raw12.hex())[0])
        payload = struct.pack('<II', seq, us) + row
        self.assertEqual(len(payload), 20)
        frames = to_imu1_frames(payload)
        s, u, vals = parse_frame(frames[0])
        self.assertEqual((s, u), (seq, us))
        return vals

    def sensor(self, a, g):
        """BMI270 raw: accel 2048 LSB/g (+-16 g), gyro 16.384 LSB/dps, little-endian int16."""
        return struct.pack('<6h', *[round(x * 2048) for x in a], *[round(x * 16.384) for x in g])

    def test_pack_scale_and_saturation(self):
        for a, g, tol_a, tol_g in [((0, 0, 1.0), (0, 0, 0), .002, .01), ((-0.5, 1.0, .25), (120.5, -300.25, 45.0), .002, .06),
                                   ((7.0, -6.8, 1.0), (0, 0, 0), .002, .01), ((15.99, -15.99, 0), (1990, -1990, 0), .002, .1)]:
            v = self.decode(self.sensor(a, g))
            for x, y in zip(v[:3], a): self.assertAlmostEqual(x, y, delta=tol_a)
            for x, y in zip(v[3:], g): self.assertAlmostEqual(x, y, delta=tol_g)
        v = self.decode(self.sensor((0, 0, 1), (1999.9, -1999.9, 0)))   # sensor full scale: saturates at the int16 limit
        self.assertAlmostEqual(v[3], 32767 / 16.4, delta=.1)
        self.assertAlmostEqual(v[4], -32768 / 16.4, delta=.1)

    def test_pack_random(self):
        rnd = random.Random(1)
        for _ in range(200):
            a = [rnd.uniform(-15.9, 15.9) for _ in range(3)]
            g = [rnd.uniform(-1990, 1990) for _ in range(3)]
            v = self.decode(self.sensor(a, g), seq=rnd.randrange(2 ** 32), us=rnd.randrange(2 ** 32))
            self.assertLess(max(abs(x - y) for x, y in zip(v[:3], a)), .001)
            self.assertLess(max(abs(x - y) for x, y in zip(v[3:], g)), .5)

    # --- SENSORTIME arithmetic ---
    def test_missed_and_ticks(self):
        for p, c, want in [(0, 256, 0), (0, 257, 0), (0, 255, 0), (0, 512, 1), (0, 768, 2), (0, 600, 1), (0xFFFF00, 0x000100, 1), (1000, 1256, 0)]:
            self.assertEqual(int(self.run_bin('missed', p, c)[0]), want, (p, c))
        self.assertEqual(int(self.run_bin('ticks', 256)[0]), 10000)
        self.assertEqual(int(self.run_bin('ticks', 256 * 100)[0]), 1_000_000)
        self.assertEqual(int(self.run_bin('ticks', 2 ** 24 + 256)[0]), (2 ** 24 * 625 // 16 + 10000) % 2 ** 32)  # 24-bit wrap is unwrapped upstream

    # --- batch assembler ---
    def test_batches_are_decoded_by_runtime(self):
        acc, rej, notifs = self.ring(128, (5, range(100, 112)))
        self.assertEqual((acc, rej), (12, 0))
        self.assertEqual([len(n) for n in notifs], [68, 68])           # 8 + 12*5
        self.assertEqual([self.notif_seqs(n) for n in notifs], [list(range(100, 105)), list(range(105, 110))])
        frames = [f for n in notifs for f in to_imu1_frames(n)]
        rows = [parse_frame(f) for f in frames]
        self.assertEqual([r[0] for r in rows], list(range(100, 110)))
        self.assertEqual([r[1] for r in rows], [s * 10000 for s in range(100, 110)])   # host rebuilds us as first + 10 ms*i

    def test_k1_is_the_legacy_20_byte_frame(self):
        _, _, notifs = self.ring(128, (1, range(3)))
        self.assertEqual([len(n) for n in notifs], [20, 20, 20])

    def test_invalid_k_falls_back_to_1(self):
        for k in (0, 9):
            _, _, notifs = self.ring(128, (k, range(3)))
            self.assertEqual([len(n) for n in notifs], [20, 20, 20], k)

    def test_gap_is_never_hidden_inside_a_batch(self):
        # 0,1 | gap | 3,4,5,6 with K=3: the pair in front of the gap cannot fill a batch and is dropped
        _, _, notifs = self.ring(128, (3, [0, 1, 3, 4, 5, 6]))
        got = [self.notif_seqs(n) for n in notifs]
        self.assertEqual(got, [[3, 4, 5]])
        for g in got:
            self.assertEqual(g, list(range(g[0], g[0] + len(g))))

    def test_partial_batch_waits_for_more(self):
        _, _, notifs = self.ring(128, (5, [0, 1, 2]), (5, [3, 4, 5]))
        self.assertEqual([self.notif_seqs(n) for n in notifs], [[0, 1, 2, 3, 4]])   # 5 stays queued for the next batch

    def test_wraparound_and_full_ring(self):
        _, _, notifs = self.ring(16, (5, range(12)), (5, range(12, 24)))           # indices wrap past 16
        # group 1 consumes 0..9 and leaves 10,11; group 2 then sees 10..23 (14 samples): two batches, 20..23 stay queued
        self.assertEqual([self.notif_seqs(n) for n in notifs],
                         [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12, 13, 14], [15, 16, 17, 18, 19]])
        acc, rej, notifs = self.ring(16, (4, range(20)))                           # holds N-1 = 15 samples, drops the rest
        self.assertEqual((acc, rej), (15, 5))
        self.assertEqual([s for n in notifs for s in self.notif_seqs(n)], list(range(12)))   # 3 full batches of 4; 3 samples left

    def test_two_thread_stress(self):
        out = self.run_bin('stress', timeout=120)
        self.assertTrue(out[0].startswith('stress ok'), out[0])


if __name__ == '__main__':
    unittest.main()
