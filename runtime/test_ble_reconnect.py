"""BLE link-drop handling: bounded reconnect, honest 'blind' state, and no false 'stream is stale' during the gap."""
import threading
import time
import unittest
from unittest.mock import patch

from runtime import ble_imu, imu
from runtime.imu import SensorError


class ScriptedPort(ble_imu.BLEPort):
    """BLEPort with the Bleak session replaced by a script: each step is 'up' (hold the link), 'down' (fail to connect) or 'drop'."""
    script = []

    async def _receive(self):
        import asyncio
        step = self.script.pop(0) if self.script else 'down'
        if step == 'down':
            raise SensorError('board not found')
        self.reset_input_buffer()
        if self.ready.is_set():
            self.reconnects += 1
        self.reconnecting = False
        self.ready.set()
        end = time.monotonic() + (0.2 if step == 'drop' else 30)
        while not self.stop.is_set() and time.monotonic() < end:
            await asyncio.sleep(0.02)
        if step == 'drop':
            raise SensorError('BLE link lost')


class ReconnectTests(unittest.TestCase):
    def test_link_drop_then_board_returns(self):
        ScriptedPort.script = ['drop', 'down', 'down', 'up']
        port = ScriptedPort('AA')
        self.addCleanup(port.close)
        deadline = time.monotonic() + 10
        seen_down = False
        while time.monotonic() < deadline and not (port.reconnects == 1 and not port.reconnecting):
            seen_down |= port.reconnecting
            time.sleep(0.02)
        self.assertTrue(seen_down, 'the gap must be visible to consumers')
        self.assertEqual((port.reconnects, port.reconnecting, port.error), (1, False, None))

    def test_gives_up_after_the_bounded_window(self):
        ScriptedPort.script = ['drop']
        with patch.object(ble_imu, 'RECONNECT_S', 1.5):
            port = ScriptedPort('AA')
            self.addCleanup(port.close)
            deadline = time.monotonic() + 10
            while port.error is None and time.monotonic() < deadline:
                time.sleep(0.05)
        self.assertIsInstance(port.error, SensorError)
        self.assertIn('down for more than', str(port.error))

    def test_first_connection_failure_still_fails_startup(self):
        ScriptedPort.script = []  # always 'down'
        with patch.object(ble_imu, 'START_S', 1.0), patch.object(ScriptedPort, 'close', lambda self: self.stop.set()):
            with self.assertRaises(SensorError):
                ScriptedPort('AA')

    def test_startup_retries_a_missed_scan(self):
        ScriptedPort.script = ['down', 'down', 'up']
        port = ScriptedPort('AA')
        self.addCleanup(port.close)
        self.assertEqual((port.reconnects, port.error), (0, None))


class Rec:
    def __init__(self): self.events = []
    def event(self, name, *a, **kw): self.events.append(name)
    def meta(self, **kw): pass
    def raw(self, *a): pass
    def window(self, *a, **kw): pass


class FakeLink:
    in_waiting = 0
    reconnecting = False
    reconnects = 0
    batch = 1
    def read_until(self, *_): time.sleep(0.05); return b''
    def reset_input_buffer(self): pass
    def close(self): pass


class ImuGapTests(unittest.TestCase):
    def test_gap_longer_than_stale_limit_is_not_a_fault(self):
        link, log = FakeLink(), Rec()
        s = imu.WiredIMU('x', log=log)
        with patch.object(imu.WiredIMU, '_open_transport', lambda self: link):
            with s:
                time.sleep(0.3)
                link.reconnecting = True
                time.sleep(imu.STALE + 0.6)             # longer than the 0.75 s stale limit
                self.assertIsNone(s.error, s.error)
                s._check()                              # does not raise while the link is being re-established
                link.reconnecting = False
                time.sleep(0.4)
        self.assertEqual([e for e in log.events if e.startswith('ble_link')], ['ble_link_lost', 'ble_link_restored'])
        self.assertIn('stream_reset', log.events)


if __name__ == '__main__':
    unittest.main()
