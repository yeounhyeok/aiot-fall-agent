"""Hardware-free wire, streaming, controller-interface and frozen checkpoint tests."""
import csv
import io
import json
import os
from pathlib import Path
import struct
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from runtime import imu
from runtime.controller import monitor
from runtime.replay import Replay
from runtime.runlog import RunLog, summarize

FIXTURES = Path(__file__).resolve().parents[1] / 'tests/fixtures/imu'
DETECTOR = Path(os.environ.get('FALL_DETECTOR_DIR', imu.DETECTOR))
REST = (0, 0, 1, 0, 0, 0)


def archive(kind):
    # Stored team-generated trajectories, not generated signals or training windows.
    raw = np.load(FIXTURES / (kind + '.npy'), allow_pickle=False)
    assert raw.shape == (2100, 6) and raw.dtype == np.float32
    return raw.reshape(-1, 5, 6).mean(axis=1)


def wire(seq, axes):
    scale = [2048, 2048, 2048, 16.4, 16.4, 16.4]
    counts = np.rint(np.asarray(axes) * scale).clip(-32768, 32767).astype(int)
    raw = struct.pack('>7h', *counts[:3], -1111, *counts[3:])
    return f'IMU1,{seq},{seq * 10000 & imu.U32},{raw.hex()}\r\n'.encode()


class WireTests(unittest.TestCase):
    def test_signed_registers_units_and_temperature_skip(self):
        line = b'IMU1,42,1234,f800000008007fff00a4ff5c0000\r\n'
        seq, us, axes = imu.parse_frame(line)
        self.assertEqual((seq, us), (42, 1234))
        np.testing.assert_allclose(axes, (-1, 0, 1, 10, -10, 0))
        self.assertEqual(imu.decode_burst(bytes.fromhex('8000' * 7))[0], -16)

    def test_invalid_frames(self):
        good = wire(1, REST)
        for bad in [b'', good[:-2], good.replace(b'IMU1', b'IMU2'), good + b'\n',
                    good.replace(b',1,', b',4294967296,'), good.replace(b',1,', b',-1,'),
                    good[:-3] + b'Z\n', good.replace(b'10000,', b'10000,00')]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                imu.parse_frame(bad)
        with self.assertRaises(ValueError):
            imu.decode_burst(bytes(13))

    def test_gaps_duplicates_jitter_and_wrap(self):
        for seq_delta, us_delta in [(2, 10000), (0, 10000), (1, 50000), (1, 1000)]:
            s = imu.WindowStream(lambda _: 1.0)
            for i in range(299):
                self.assertIsNone(s.push((i, i * 10000, REST)))
            self.assertIsNone(s.push((298 + seq_delta, 2980000 + us_delta, REST)))
            self.assertEqual(s.count, 1)
        s = imu.WindowStream(lambda _: 1.0)
        for i in range(326):
            p = s.push(((imu.U32-100+i) & imu.U32, (imu.U32-1000000+i*10000) & imu.U32, REST))
            self.assertEqual(p is not None, i in (299, 324))
        self.assertEqual(len(s.rows), 300)

    def test_consistent_but_wrong_device_rate(self):
        s = imu.WindowStream(lambda _: self.fail('wrong rate reached the model'))
        for i in range(600):
            self.assertIsNone(s.push((i, i*11000, REST)))

    def test_threshold_rearm_and_dialogue_suppression(self):
        s = imu.WiredIMU('unused')
        s.thread = object()  # no worker; drive score transitions and clock explicitly
        with patch.object(imu.time, 'monotonic', return_value=10):
            s.last = 10
            s._consider(0.5, 10)
            self.assertIsNone(s.pending)
            s._consider(0.51, 10)
            self.assertEqual(s.wait_candidate(), 0.51)
            s._consider(0.1, 10)
            s._consider(1, 10)
            self.assertIsNone(s.pending)
            s.rearm()
        for p, t in [(0, 12), (1, 13), (0.36, 14), (1, 15)]:
            s._consider(p, t)
            self.assertIsNone(s.pending)
        s._consider(0.35, 16)
        s._consider(0.51, 17)
        self.assertEqual(s.pending, (17, 0.51))


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.score = imu.Checkpoint(DETECTOR, 'synth_v1')  # archived expected values belong to the original net

    def test_archived_stream_scores_and_first_candidate(self):
        for kind, expected, is_fall in [('stand', 0.0000430603, False), ('topple', 0.999999523, True)]:
            for over_wire in (False, True):
                with self.subTest(kind=kind, wire=over_wire):
                    stream = imu.WindowStream(self.score)
                    scores = []
                    for i, row in enumerate(archive(kind)):
                        frame = imu.parse_frame(wire(i, row)) if over_wire else (i, i*10000, row)
                        p = stream.push(frame)
                        if p is not None:
                            scores.append((i, p))
                    self.assertEqual([i for i, _ in scores], [299, 324, 349, 374, 399])
                    self.assertEqual([p > 0.5 for _, p in scores], [is_fall] * 5)
                    if not over_wire:
                        self.assertAlmostEqual(max(p for _, p in scores), expected, delta=1e-6)

    @unittest.skipUnless(os.environ.get('SISFALL_ROOT'), 'optional: provide local SisFall archive')
    def test_measured_record_replay(self):
        # No public records are distributed. The original model misses this fall:
        # this guards score parity, not an assumption that every fall is detected.
        for name, expected in [('F06_SA16_R01', .380829), ('D01_SA16_R01', .000136)]:
            src = Path(os.environ['SISFALL_ROOT']) / 'SA16' / (name + '.txt')
            with src.open() as f:
                raw = np.array([[float(v) for v in line.strip().rstrip(';').split(',')[:6]]
                                for line in f if line.strip()])
            raw *= [32/2**13]*3 + [4000/2**16]*3
            rows = raw[:len(raw)//2*2].reshape(-1, 2, 6).mean(axis=1).astype(np.float32)
            stream = imu.WindowStream(self.score)
            scores = [p for i, row in enumerate(rows)
                      if (p := stream.push((i, i*10000, row))) is not None]
            self.assertAlmostEqual(max(scores), expected, delta=2e-5)

    def test_real_serial_reader_candidate_followup_and_stall(self):
        # A POSIX pseudo-terminal exercises pySerial framing, not just a fake readline.
        master, slave = os.openpty()
        self.addCleanup(os.close, slave)
        self.addCleanup(os.close, master)
        follow = threading.Event()
        stopped = threading.Event()
        def device():
            i = 0
            for row in archive('topple'):
                if stopped.is_set() or follow.is_set():
                    break
                msg = wire(i, row)
                os.write(master, msg[:8]); os.write(master, msg[8:])
                i += 1
                time.sleep(0.01)
            while not stopped.is_set() and i < 800:
                os.write(master, wire(i, REST))
                i += 1
                time.sleep(0.01)
        with imu.WiredIMU(os.ttyname(slave), detector_dir=DETECTOR) as sensor:
            writer = threading.Thread(target=device, daemon=True)
            writer.start()
            try:
                self.assertGreater(sensor.wait_candidate(), 0.5)
                follow.set()
                sensor.snapshot()  # allow the last in-flight packet to drain
                self.assertEqual(sensor.snapshot(), '최근 0.5초 측정: 최대 가속도 크기 1.00 g, 평균 각속도 크기 0.0 °/s.')
                sensor.rearm()
            finally:
                stopped.set()
                writer.join(1)
            with self.assertRaisesRegex(imu.SensorError, 'stale'):
                sensor.snapshot()
        self.assertFalse(sensor.thread.is_alive())
        self.assertFalse(sensor.serial.is_open)

    def test_serial_disconnect(self):
        master, slave = os.openpty()
        self.addCleanup(os.close, slave)
        with imu.WiredIMU(os.ttyname(slave), detector_dir=DETECTOR) as sensor:
            os.close(master)  # real PTY hangup, not silence
            with self.assertRaises(imu.SensorError):
                sensor.wait_candidate()

    def test_i2c_fault_propagates_to_waiter(self):
        master, slave = os.openpty()
        self.addCleanup(os.close, slave)
        self.addCleanup(os.close, master)
        with imu.WiredIMU(os.ttyname(slave), detector_dir=DETECTOR) as sensor:
            os.write(master, b'ERR,I2C\r\n')
            with self.assertRaisesRegex(imu.SensorError, 'I2C fault'):
                sensor.wait_candidate()
            with self.assertRaisesRegex(imu.SensorError, 'I2C fault'):
                sensor.snapshot()


class EnsembleCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ens = imu.Checkpoint(DETECTOR)

    def test_default_is_five_net_ensemble(self):
        self.assertEqual((self.ens.variant, len(self.ens.nets)), ('ensemble', 5))

    def test_score_is_mean_of_member_probabilities(self):
        rows = np.array(archive('stand')[:300], dtype=np.float32)  # topple saturates at 1.0 for every member
        feats = self.ens.torch.from_numpy(self.ens.feats(rows[:, :3], rows[:, 3:]))[None]
        with self.ens.torch.inference_mode():
            member = [n(feats).sigmoid().item() for n in self.ens.nets]
        self.assertGreater(max(member) - min(member), 0.0)  # members really differ
        self.assertAlmostEqual(self.ens(rows), sum(member) / 5, places=9)

    def test_archived_streams_classified(self):
        for kind, is_fall in [('stand', False), ('topple', True)]:
            stream = imu.WindowStream(self.ens)
            ps = [p for i, row in enumerate(archive(kind)) if (p := stream.push((i, i*10000, row))) is not None]
            self.assertEqual([p > 0.5 for p in ps], [is_fall] * 5, kind)

    def test_tampered_checkpoint_rejected(self):
        import shutil, tempfile
        with tempfile.TemporaryDirectory() as d:
            shutil.copytree(DETECTOR / 'scripts', Path(d) / 'scripts')
            shutil.copytree(DETECTOR / 'weights', Path(d) / 'weights')
            w = Path(d) / 'weights/net_stage2_all_s3.pt'
            w.write_bytes(w.read_bytes() + b'x')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                imu.Checkpoint(Path(d))


class WindowStreamResetContract(unittest.TestCase):
    """fall_ble_check.py (teammate's BLE check script) wraps WindowStream.reset() with a no-argument function and counts calls."""

    def test_reset_is_argumentless_and_lost_goes_through_it(self):
        seen, calls = [], []
        ws = imu.WindowStream(lambda rows: 0.0, on_reset=lambda reason, info: seen.append(reason))
        orig = ws.reset
        ws.reset = lambda: (calls.append(1), orig())
        ws.push((0, 0, (0, 0, 1, 0, 0, 0)))
        ws.push((5, 50000, (0, 0, 1, 0, 0, 0)))   # seq jump
        self.assertEqual(seen, ['discontinuity'])
        self.assertEqual(len(calls), 1)


class RunLogTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def events(self, log):
        return [json.loads(l) for l in (log.path / 'events.jsonl').read_text(encoding='utf-8').splitlines()]

    def test_live_run_records_samples_scores_and_anomalies(self):
        master, slave = os.openpty()
        self.addCleanup(os.close, slave)
        self.addCleanup(os.close, master)
        log = RunLog(self.tmp.name)
        topple = archive('topple')[:340]
        sent = []  # (seq, axes) of every valid frame the fake device emits
        done = threading.Event()
        self.addCleanup(done.set)
        def device():
            seq = 0
            def put(row):
                nonlocal seq
                os.write(master, wire(seq, row)); sent.append((seq, row)); seq += 1; time.sleep(0.004)
            for _ in range(5): put(REST)
            os.write(master, b'IMU1,garbage\r\n')   # corrupt line: logged, stream reset, not fatal
            for _ in range(5): put(REST)
            seq += 2                                   # two lost samples: sequence gap
            for row in topple: put(row)
            while len(sent) < 600 and not done.is_set(): put(REST)
        with imu.WiredIMU(os.ttyname(slave), detector_dir=DETECTOR, log=log) as sensor:
            writer = threading.Thread(target=device, daemon=True)
            writer.start()
            self.assertGreater(sensor.wait_candidate(), 0.5)
            sensor.snapshot(); sensor.rearm()
            done.set(); writer.join(2)
            total = sensor.total
        log.close()
        ev = self.events(log)
        kinds = [e['kind'] for e in ev]
        self.assertEqual((kinds[0], kinds[-1]), ('start', 'end'))
        self.assertEqual(kinds.count('parse_error'), 1)
        self.assertEqual([e['reason'] for e in ev if e['kind'] == 'stream_reset'], ['parse_error', 'discontinuity'])
        self.assertEqual(next(e for e in ev if e['kind'] == 'stream_reset' and e['reason'] == 'discontinuity')['had_rows'], 5)
        windows = [e for e in ev if e['kind'] == 'window']
        self.assertGreaterEqual(len(windows), 2)
        self.assertTrue(all(len(w['members']) == 5 for w in windows))
        self.assertAlmostEqual(windows[0]['p'], sum(windows[0]['members']) / 5, places=5)
        for k in ('candidate', 'candidate_taken', 'snapshot', 'rearm', 'transport_open', 'sensor_stop'):
            self.assertIn(k, kinds, k)
        with (log.path / 'raw.csv').open(newline='') as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ['t', 'seq', 'us', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])
        got = rows[1:]
        self.assertEqual(len(got), total)                      # every accepted frame is on disk
        by_seq = dict(sent)
        for r in got[:50] + got[-50:]:                         # sensor counts are recovered exactly
            scale = np.array([2048]*3 + [16.4]*3)
            want = np.asarray(by_seq[int(r[1])]) * scale
            have = np.asarray([float(v) for v in r[3:]]) * scale
            self.assertTrue(np.allclose(np.rint(want), np.rint(have)), r)
        meta = json.loads((log.path / 'meta.json').read_text(encoding='utf-8'))
        self.assertEqual((meta['model'], meta['members'], meta['samples']), ('ensemble', 5, total))
        self.assertEqual(set(meta['weights']), set(imu.ENSEMBLE))

    def test_logging_failure_never_breaks_detection(self):
        log = RunLog(self.tmp.name)
        log._raw.close(); log._events.close()      # simulate a dead disk / closed handle
        with patch('sys.stderr', new_callable=io.StringIO):
            log.raw(1.0, 0, 0, REST); log.event('x'); log.window(1.0, 0, 0, 0.5, [0.5])
        self.assertTrue(log.dead)

    def test_controller_trace_records_dialogue(self):
        seen = []
        rp = Replay('help')
        monitor(rp, rp, one=True, alerts=True, log=lambda _: None, trace=lambda kind, **d: seen.append((kind, d)))
        turns = [d for k, d in seen if k == 'dialogue_turn']
        self.assertTrue(turns)
        self.assertTrue(all({'turn', 'transcript', 'observation', 'route'} <= set(d) for d in turns))
        self.assertEqual(turns[-1]['route'], 'raise_alert')

    def test_summarize(self):
        log = RunLog(self.tmp.name)
        log.raw(1.0, 0, 0, REST); log.window(1.0, 0, 0, 0.01, [0.01])
        log.close()
        with patch('sys.stdout', new_callable=io.StringIO) as out:
            summarize(log.path)
        self.assertIn('samples=1', out.getvalue())


if __name__ == '__main__':
    unittest.main()
