"""Wired MPU6050 -> frozen CPU CNN -> Fall Agent sensor interface."""
import argparse
from collections import deque
import hashlib
import importlib.util
import io
import math
from pathlib import Path
import re
import struct
import threading
import time

from .runlog import NULL, RunLog, DEFAULT_ROOT


DETECTOR = Path(__file__).resolve().parents[1] / 'detector'
SHA256 = '65e192e9b62cbd7458219029458fe7a2eb9811232def307d637bbe7402c592e4'
# Stage-2 ensemble: synthetic pre-train -> full fine-tune on the 42 Nano 33 trials (5 seeds, mean window probability).
ENSEMBLE = {
    'weights/net_stage2_all_s0.pt': '090e8a768d3c1378d766a1935398392db69c8d8258a0d036a407c61fcce415a1',
    'weights/net_stage2_all_s1.pt': '1569aeb0531c47a4f7b395c578a7f5dc09315c1e9d9416420e5b024c21660e5b',
    'weights/net_stage2_all_s2.pt': '32235c78d59fbe081a476d2c35a8d681f544988dd75a9b539478fdf51497e4b4',
    'weights/net_stage2_all_s3.pt': 'c8116b8260dba6762018925c6144f2bfb0393a7dcd1ac585182689571dcd71d1',
    'weights/net_stage2_all_s4.pt': 'e73f82ca6280b18ba7a3ea8c866c06684bdb41e8798bb4d2e7ea22de79ebffa3',
}
VARIANTS = {'ensemble': ENSEMBLE, 'synth_v1': {'weights/net_synth_v1.pt': SHA256}}
U32 = 0xffffffff
FRAME = re.compile(rb'IMU1,(\d{1,10}),(\d{1,10}),([0-9A-Fa-f]{28})\r?\n')
WINDOW, STRIDE, RECENT = 300, 25, 50
STALE, STARTUP = 0.75, 6.0
# Post-impact posture gate: gravity direction 4..2.5 s before the candidate vs 2..4 s after it.
# Nano 33 trials (left hip, 42): falls 72-101 deg; jump <=8, walk <=6, sit <=31 (lie_down 69-86 never scores).
POSTURE_PRE, POSTURE_POST, POSTURE_MIN_ROWS = (-4.0, -2.5), (2.0, 4.0), 50


class SensorError(RuntimeError):
    """Acquisition is unavailable; not evidence of inactivity."""


def decode_burst(raw):
    """ACCEL_XOUT_H..GYRO_ZOUT_L, big-endian int16; temperature excluded."""
    if len(raw) != 14:
        raise ValueError('expected a 14-byte MPU6050 burst')
    ax, ay, az, _, gx, gy, gz = struct.unpack('>7h', raw)
    return (ax / 2048, ay / 2048, az / 2048, gx / 16.4, gy / 16.4, gz / 16.4)


def parse_frame(line):
    match = FRAME.fullmatch(line)
    if not match:
        raise ValueError('invalid IMU1 serial frame')
    seq, us = map(int, match.groups()[:2])
    if max(seq, us) > U32:
        raise ValueError('counter overflow')
    return seq, us, decode_burst(bytes.fromhex(match[3].decode('ascii')))


class Checkpoint:
    """Frozen CPU CNN(s). 'ensemble' = mean sigmoid of the 5 stage-2 nets; 'synth_v1' = original synthetic-only net."""
    def __init__(self, detector_dir, variant='ensemble'):
        import numpy as np
        import torch
        if variant not in VARIANTS:
            raise ValueError(f'unknown model variant: {variant}')
        root = Path(detector_dir)
        # Use the released feature function and Net rather than maintaining a copy.
        spec = importlib.util.spec_from_file_location('_fall_detector', root / 'scripts/train_eval.py')
        model = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model)
        if (model.FS, model.W, model.STRIDE) != (100, WINDOW, STRIDE):
            raise ValueError('incompatible detector cadence')
        torch.set_num_threads(1)
        self.nets = []
        for rel, sha in VARIANTS[variant].items():
            raw = (root / rel).read_bytes()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError(f'unexpected checkpoint SHA-256: {rel}')
            net = model.Net().cpu().eval()  # hash and load the same bytes
            net.load_state_dict(torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True), strict=True)
            self.nets.append(net)
        self.variant = variant
        self.np, self.torch, self.feats = np, torch, model.feats

    def __call__(self, rows):
        x = self.np.asarray(rows, dtype=self.np.float32)
        features = self.torch.from_numpy(self.feats(x[:, :3], x[:, 3:]))[None]
        with self.torch.inference_mode():
            members = [net(features).sigmoid().item() for net in self.nets]
        self.members = members  # last call's per-net probabilities, for the run log
        p = sum(members) / len(members)
        if not math.isfinite(p):
            raise SensorError('non-finite checkpoint output')
        return p


class WindowStream:
    """Single writer. Never pad, bridge a loss, or infer from host arrival rate."""
    def __init__(self, score, on_reset=None):
        self.score = score
        self.on_reset = on_reset
        self.reset()

    def lost(self, reason, **info):
        """Drop the window because of a stream fault and report why (run log). reset() keeps its no-argument contract."""
        if self.on_reset:
            self.on_reset(reason, dict(info, had_rows=len(self.rows)))
        self.reset()

    def reset(self):
        self.rows = deque(maxlen=WINDOW)
        self.ticks = deque(maxlen=WINDOW)
        self.prev = None
        self.count = 0

    def push(self, frame):
        seq, us, axes = frame
        if self.prev is not None:
            old_seq, old_us = self.prev
            if seq != ((old_seq + 1) & U32) or not 8000 <= ((us - old_us) & U32) <= 12000:
                self.lost('discontinuity', seq=seq, prev_seq=old_seq, dt_us=(us - old_us) & U32)
        self.prev = seq, us
        self.ticks.append(us)
        self.rows.append(axes)
        self.count += 1
        if self.count >= WINDOW and (self.count - WINDOW) % STRIDE == 0:
            elapsed = (us - self.ticks[0]) & U32
            if abs(elapsed - (WINDOW - 1) * 10000) > (WINDOW - 1) * 300:
                self.lost('rate_drift', elapsed_us=elapsed)  # each interval looked plausible, but the rate drifted >3%
                return None
            return self.score(self.rows)
        return None


def _open_port(port, baudrate):
    import serial  # replay / decoder tests don't need hardware libraries
    return serial.Serial(port=port, baudrate=baudrate, timeout=0.10, exclusive=True)


class WiredIMU:
    """Single-consumer context manager. The reader keeps running during dialogue."""
    def __init__(self, port, *, baudrate=115200, detector_dir=DETECTOR, model='ensemble', log=None):
        self.port, self.baudrate, self.detector_dir, self.model = port, baudrate, detector_dir, model
        self.runlog = NULL if log is None else log
        self.cv = threading.Condition()
        self.stop = threading.Event()
        self.thread = None
        self.error = self.last = self.pending = None
        self.total = 0
        self.armed, self.active = True, False
        self.unlock_at = 0.0
        self.hist = deque(maxlen=900)  # (host time, (ax, ay, az) g) for the posture gate, ~9 s
        self.cand_at = None

    def _open_transport(self):
        return _open_port(self.port, self.baudrate)

    def __enter__(self):
        if self.thread is not None:
            raise RuntimeError('use a new WiredIMU context')
        score = Checkpoint(self.detector_dir, self.model)
        self.stream = WindowStream(score, on_reset=lambda why, info: self.runlog.event('stream_reset', reason=why, **info))
        self.runlog.meta(model=self.model, weights={rel: sha for rel, sha in VARIANTS[self.model].items()}, source=str(self.port),
                         window=WINDOW, stride=STRIDE, thresholds={'candidate': 0.5, 'rearm_below': 0.35},
                         members=len(score.nets))
        self.serial = self._open_transport()
        self.runlog.event('transport_open', source=str(self.port), ble_batch=getattr(self.serial, 'batch', None))
        try:
            self.serial.reset_input_buffer()
            self.started = time.monotonic()
            self.thread = threading.Thread(target=self._read, name='wired-imu', daemon=True)
            self.thread.start()
        except BaseException:
            self.serial.close()
            raise
        return self

    def __exit__(self, *_):
        self.runlog.event('sensor_stop', frames=self.total)
        with self.cv:
            self.stop.set()
            self.cv.notify_all()
        try:
            self.thread.join(timeout=2)
        finally:
            self.serial.close()
        if self.thread.is_alive():
            raise SensorError('sampler did not stop')

    def _check(self):
        if self.error is not None:
            raise SensorError('IMU acquisition failed: ' + str(self.error)) from self.error
        if self.thread is None or self.stop.is_set():
            raise SensorError('wired IMU is not running')
        if getattr(getattr(self, 'serial', None), 'reconnecting', False):
            return  # BLE link is being re-established (bounded by the transport); no samples is expected, not a fault
        if time.monotonic() > (self.started + STARTUP if self.last is None else self.last + STALE):
            raise SensorError('IMU stream is stale')

    def _read(self):
        try:
            last_score = self.started
            link_down = False
            while not self.stop.is_set():
                rec = bool(getattr(self.serial, 'reconnecting', False))
                if rec != link_down:
                    link_down = rec
                    self.runlog.event('ble_link_lost' if rec else 'ble_link_restored', reconnects=getattr(self.serial, 'reconnects', None))
                    if not rec:
                        self.stream.lost('ble_reconnect')
                        self.pending = None
                if rec:
                    self.last = last_score = time.monotonic()
                if self.serial.in_waiting > 1024:
                    raise SensorError('serial backlog; samples are not live')
                line = self.serial.read_until(b'\n', 80)
                with self.cv:
                    if self.stop.is_set():
                        return
                    self._check()
                    if time.monotonic() - last_score > STARTUP + WINDOW / 100:
                        raise SensorError('no contiguous 100 Hz inference window')
                    if not line:
                        continue
                    if line.startswith(b'ERR,'):
                        self.runlog.event('firmware_error', line=line[:60].decode('ascii', 'replace'))
                        raise SensorError('firmware reports an I2C fault')
                    try:
                        frame = parse_frame(line)
                    except ValueError:
                        self.runlog.event('parse_error', line=line[:60].decode('ascii', 'replace'))
                        self.stream.lost('parse_error')
                        self.pending = None
                        continue
                    now = time.monotonic()
                    self.runlog.raw(now, *frame)
                    self.hist.append((now, frame[2][:3]))
                    p = self.stream.push(frame)
                    if self.stream.count <= 1:
                        self.pending = None
                    self.last = now
                    self.total += 1
                    if p is not None:
                        last_score = now
                        self.runlog.window(now, frame[0], frame[1], p, getattr(self.stream.score, 'members', None))
                        self._consider(p, now)
                    self.cv.notify_all()
        except Exception as exc:
            self.runlog.event('sensor_error', error=repr(exc))
            with self.cv:
                self.error = exc
                self.cv.notify_all()

    def _consider(self, score, now):
        if not self.active and now >= self.unlock_at:
            if score <= 0.35:
                if not self.armed:
                    self.runlog.event('armed', now, p=round(score, 6))
                self.armed = True
            elif self.armed and score > 0.5:
                self.pending = now, score  # one-slot mailbox, never a trace queue
                self.armed = False
                self.runlog.event('candidate', now, p=round(score, 6))

    def wait_candidate(self):
        """Block until a fresh rising candidate. Return its score, not a diagnosis."""
        with self.cv:
            if self.active:
                raise RuntimeError('rearm before waiting for another candidate')
            while True:
                self._check()
                if self.pending is not None:
                    when, p = self.pending
                    self.pending = None
                    if time.monotonic() - when <= STALE:
                        self.active = True
                        self.cand_at = when
                        self.runlog.event('candidate_taken', p=round(p, 6))
                        return p
                    self.runlog.event('candidate_stale', p=round(p, 6))
                self.cv.wait(0.1)

    def posture_change(self):
        """Block until POSTURE_POST has elapsed after the taken candidate, then return the angle (deg) between the
        mean gravity vector before and after it. None = not enough contiguous samples (caller must not reject on it)."""
        with self.cv:
            if not self.active or self.cand_at is None:
                raise RuntimeError('posture_change needs a taken candidate')
            t0 = self.cand_at
            while time.monotonic() < t0 + POSTURE_POST[1]:
                self._check()
                self.cv.wait(0.1)
            rows = list(self.hist)
        def mean(lo, hi):
            sel = [x for t, x in rows if t0 + lo <= t < t0 + hi]
            return [sum(c) / len(sel) for c in zip(*sel)] if len(sel) >= POSTURE_MIN_ROWS else None
        pre, post = mean(*POSTURE_PRE), mean(*POSTURE_POST)
        if pre is None or post is None:
            self.runlog.event('posture_check', tilt_deg=None, reason='insufficient samples')
            return None
        n1, n2 = math.hypot(*pre), math.hypot(*post)
        if n1 < 1e-6 or n2 < 1e-6:
            self.runlog.event('posture_check', tilt_deg=None, reason='zero gravity vector')
            return None
        deg = math.degrees(math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(pre, post)) / (n1 * n2)))))
        self.runlog.event('posture_check', tilt_deg=round(deg, 1), pre=[round(v, 3) for v in pre], post=[round(v, 3) for v in post])
        return deg

    def snapshot(self):
        """Observe half a second after the call, independent of the triggering score."""
        with self.cv:
            start = self.total
            deadline = time.monotonic() + (STARTUP if self.last is None else 0) + 2
            while True:
                self._check()
                if self.total - start >= RECENT and self.stream.count >= RECENT:
                    rows = list(self.stream.rows)[-RECENT:]
                    break
                if time.monotonic() >= deadline:
                    raise SensorError('no contiguous follow-up observation')
                self.cv.wait(0.1)
        peak = max(math.hypot(*r[:3]) for r in rows)
        gyro = sum(math.hypot(*r[3:]) for r in rows) / RECENT
        text = f'최근 0.5초 측정: 최대 가속도 크기 {peak:.2f} g, 평균 각속도 크기 {gyro:.1f} °/s.'
        self.runlog.event('snapshot', peak_g=round(peak, 3), mean_gyro_dps=round(gyro, 2))
        return text

    def rearm(self):
        with self.cv:
            self._check()
            self.pending = None
            self.runlog.event('rearm')
            self.active = self.armed = False
            # A full window must age out, then a low score must precede a new high.
            self.unlock_at = time.monotonic() + 3.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', required=True)
    ap.add_argument('--baudrate', type=int, default=115200)
    ap.add_argument('--detector-dir', type=Path, default=DETECTOR)
    ap.add_argument('--model', choices=sorted(VARIANTS), default='ensemble')
    ap.add_argument('--observe', action='store_true', help='read one live observation without waiting for a candidate')
    ap.add_argument('--log-dir', type=Path, default=DEFAULT_ROOT, help='run logs (raw samples + scores + events)')
    ap.add_argument('--no-log', action='store_true')
    args = ap.parse_args()
    log = None if args.no_log else RunLog(args.log_dir)
    try:
        with WiredIMU(args.port, baudrate=args.baudrate, detector_dir=args.detector_dir, model=args.model, log=log) as sensor:
            if not args.observe:
                print(f'fall_candidate p={sensor.wait_candidate():.6f}', flush=True)
            print(sensor.snapshot())
    finally:
        if log:
            log.close()
            print(f'run log: {log.path}', flush=True)


if __name__ == '__main__':
    main()
