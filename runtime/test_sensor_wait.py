import unittest
from runtime import __main__ as entry
from runtime.imu import SensorError


class Bus:
    def __init__(self): self.rows = []
    def error(self, src, msg, level='error'): self.rows.append(('error', src, msg, level))
    def publish(self, kind, **kw): self.rows.append((kind, kw))


class Cm:
    def __init__(self, fail): self.fail = fail
    def __enter__(self):
        if self.fail: raise SensorError(self.fail)
        return 'sensor'
    def __exit__(self, *a): return False


class SensorWait(unittest.TestCase):
    def test_retries_until_the_sensor_appears_then_runs(self):
        fails = ['board not found', 'board not found', None]
        bus, slept, logs = Bus(), [], []
        r = entry.run_with_sensor_wait(lambda: Cm(fails.pop(0)), lambda s: ('done', s), log=logs.append, bus=bus, retry_s=5, sleep=slept.append)
        self.assertEqual(r, ('done', 'sensor'))
        self.assertEqual(slept, [5, 5])
        self.assertIn(('ble', {'state': 'wait'}), bus.rows)

        self.assertEqual(sum(1 for x in bus.rows if x[0] == 'error'), 2)   # first failure + "connected"

    def test_sensor_lost_while_running_is_retried_too(self):
        calls = []
        def run(s):
            calls.append(1)
            if len(calls) == 1: raise SensorError('no contiguous follow-up observation')
            return 'ok'
        self.assertEqual(entry.run_with_sensor_wait(lambda: Cm(None), run, log=lambda m: None, sleep=lambda s: None), 'ok')
        self.assertEqual(len(calls), 2)

    def test_other_errors_still_end_the_run(self):
        def run(s): raise RuntimeError('phone is gone')
        with self.assertRaises(RuntimeError):
            entry.run_with_sensor_wait(lambda: Cm(None), run, log=lambda m: None, sleep=lambda s: None)

    def test_ctrl_c_ends_the_wait(self):
        def sleep(s): raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            entry.run_with_sensor_wait(lambda: Cm('board not found'), lambda s: 1, log=lambda m: None, sleep=sleep)

    def test_long_outage_does_not_flood_the_error_log(self):
        n = [0]
        def sleep(s):
            n[0] += 1
            if n[0] == 30: raise KeyboardInterrupt
        bus = Bus()
        with self.assertRaises(KeyboardInterrupt):
            entry.run_with_sensor_wait(lambda: Cm('board not found'), lambda s: 1, log=lambda m: None, bus=bus, sleep=sleep)
        self.assertLessEqual(sum(1 for x in bus.rows if x[0] == 'error'), 4)


if __name__ == '__main__':
    unittest.main()
