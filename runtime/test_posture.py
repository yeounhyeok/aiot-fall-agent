import math
import threading
import time
import unittest

from runtime.controller import monitor
from runtime.imu import WiredIMU, POSTURE_POST
from runtime.replay import Replay


class Tilted(Replay):
    def __init__(self, scenario, tilt):
        super().__init__(scenario)
        self.tilt, self.rearms = tilt, 0

    def posture_change(self):
        return self.tilt

    def rearm(self):
        self.rearms += 1


class Gate(unittest.TestCase):
    def run_case(self, tilt, scenario='help', posture_deg=50.0):
        io = Tilted(scenario, tilt)
        return io, monitor(io, io, one=True, log=lambda _: None, alerts=True, posture_deg=posture_deg)

    def test_unchanged_posture_skips_the_dialogue(self):
        io, out = self.run_case(8.0)
        self.assertEqual(out, 'posture_reject')
        self.assertEqual((io.questions, io.sent, io.rearms), ([], 0, 1))

    def test_changed_posture_runs_the_dialogue(self):
        io, out = self.run_case(82.0)
        self.assertEqual((out, io.sent), ('raise_alert', 1))

    def test_unknown_posture_never_suppresses(self):
        io, out = self.run_case(None)
        self.assertEqual((out, io.sent), ('raise_alert', 1))

    def test_gate_off_by_default_in_monitor(self):
        io = Tilted('help', 0.0)
        self.assertEqual(monitor(io, io, one=True, log=lambda _: None, alerts=True), 'raise_alert')

    def test_silence_after_real_fall_still_escalates(self):
        io, out = self.run_case(90.0, scenario='silence')
        self.assertEqual((out, io.sent), ('no_response_alert', 1))


class Angle(unittest.TestCase):
    def imu(self, cand_ago, pre, post):
        s = WiredIMU('none')
        now = time.monotonic()
        s.cand_at = now - cand_ago
        s.active, s.thread, s.started, s.last = True, threading.current_thread(), now, now + 60
        for i in range(800):
            t = s.cand_at - 4.5 + i * 0.01
            s.hist.append((t, pre if t < s.cand_at else post))
        return s

    def test_lying_after_impact_gives_about_90_degrees(self):
        s = self.imu(POSTURE_POST[1] + 0.1, (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))
        self.assertAlmostEqual(s.posture_change(), 90.0, places=3)

    def test_same_posture_gives_zero(self):
        s = self.imu(POSTURE_POST[1] + 0.1, (0.05, -1.0, 0.2), (0.05, -1.0, 0.2))
        self.assertLess(s.posture_change(), 1e-3)

    def test_missing_pre_samples_return_none(self):
        s = self.imu(POSTURE_POST[1] + 0.1, (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))
        cut = s.cand_at - 2.0
        s.hist = type(s.hist)([x for x in s.hist if x[0] > cut], maxlen=900)
        self.assertIsNone(s.posture_change())

    def test_requires_a_taken_candidate(self):
        s = WiredIMU('none')
        with self.assertRaises(RuntimeError):
            s.posture_change()


if __name__ == '__main__':
    unittest.main()
