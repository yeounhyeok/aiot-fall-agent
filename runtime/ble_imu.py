"""BLE GATT transport for the existing validated IMU1 window/CNN reader."""
import asyncio
import queue
import struct
import threading
import time

from .imu import WiredIMU, SensorError

SERVICE = '7e516880-7e4e-48f1-a2ab-792dbae80300'
SAMPLE = '7e516880-7e4e-48f1-a2ab-792dbae80301'
BATCH = '7e516880-7e4e-48f1-a2ab-792dbae80302'  # Nano 33 BLE firmware only; UNO R4 firmware stays K=1
HEAD, ROW, KMAX, TICK_US, U32 = 8, 12, 5, 10000, 0xffffffff
START_S = 26  # first connection: keep scanning this long before failing startup (weak signal / board still booting)
RECONNECT_S = 60  # how long a dropped link may stay down (sensor blind) before the runtime gives up


def to_imu1_frames(payload):
    """seq u32 | first-sample us u32 | K x 12-byte MPU6050-scale rows. K=1 is the 20-byte legacy frame."""
    n, rem = divmod(len(payload) - HEAD, ROW)
    if n < 1 or rem or n > 16:
        raise SensorError('invalid BLE IMU frame length')
    seq, us = struct.unpack_from('<II', payload)
    frames = []
    for i in range(n):
        row = bytes(payload[HEAD + ROW * i:HEAD + ROW * (i + 1)])
        # Restore the unused temperature slot for the shared MPU6050 decoder.
        raw = row[:6] + bytes(2) + row[6:]
        frames.append(f'IMU1,{(seq + i) & U32},{(us + TICK_US * i) & U32},{raw.hex()}\n'.encode('ascii'))
    return frames


def to_imu1(payload):
    if len(payload) != 20:
        raise SensorError('invalid BLE IMU frame length')
    return to_imu1_frames(payload)[0]


def fit_batch(length):
    """Rows that fit a notification of this length (a short one means the MTU truncated it)."""
    return max(1, min(KMAX, (length - HEAD) // ROW))


class BLEPort:
    def __init__(self, address):
        self.address = address
        self.frames = queue.Queue(maxsize=64)
        self.batch = 1
        self.lengths = []
        self.negotiating = False
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.reconnecting = False  # True while the link is down and being re-established (consumers must not read it as healthy)
        self.reconnects = 0
        self.thread = threading.Thread(target=self._worker, daemon=True, name='ble-notifications')
        self.thread.start()
        if not self.ready.wait(32) or self.error:
            self.close()
            raise SensorError('BLE subscription failed: ' + str(self.error or 'timeout'))

    def _worker(self):
        down_since, t0 = None, time.monotonic()
        try:
            while not self.stop.is_set():
                try:
                    asyncio.run(self._receive())
                    return  # stop requested
                except Exception as exc:
                    if self.stop.is_set():
                        return
                    if not self.ready.is_set():
                        if time.monotonic() - t0 > START_S:
                            raise  # never connected within the startup window: fail loudly
                        self.stop.wait(0.5)
                        continue
                    now = time.monotonic()
                    if down_since is None or self.reconnecting is False:
                        down_since = now
                    self.reconnecting = True
                    self.reset_input_buffer()
                    if now - down_since > RECONNECT_S:
                        raise SensorError(f'BLE link down for more than {RECONNECT_S}s: {exc}') from exc
                    self.stop.wait(1.0)
        except Exception as exc:
            self.error = exc
        finally:
            self.ready.set()

    async def _receive(self):
        from bleak import BleakClient, BleakScanner
        device = await BleakScanner.find_device_by_address(self.address, timeout=10)
        if device is None:
            raise SensorError('board not found')
        disconnected = asyncio.Event()
        def receive(_, data):
            if self.error is not None or self.stop.is_set():
                return
            now = time.monotonic()
            self.lengths.append((now, len(data)))
            try:
                for frame in to_imu1_frames(data):
                    self.frames.put_nowait((now, frame))
            except (queue.Full, SensorError):
                if not self.negotiating:
                    self.error = SensorError('BLE backlog or malformed frame')
        async with BleakClient(device, disconnected_callback=lambda _: disconnected.set(), timeout=12) as client:
            service = client.services.get_service(SERVICE)
            char = service.get_characteristic(SAMPLE) if service else None
            if char is None or 'notify' not in char.properties:
                raise SensorError('IMU notification characteristic missing')
            await asyncio.wait_for(client.start_notify(char, receive), 5)
            if service.get_characteristic(BATCH) is not None:
                await self._negotiate(client)
            self.reset_input_buffer()
            if self.ready.is_set():
                self.reconnects += 1
            self.reconnecting = False
            self.ready.set()
            while not self.stop.is_set() and self.error is None:
                if disconnected.is_set() or not client.is_connected:
                    raise SensorError('BLE link lost')
                await asyncio.sleep(0.03)

    async def _negotiate(self, client):
        """Ask for the largest batch the link really carries; truncation reveals the usable length."""
        self.negotiating = True
        try:
            want = KMAX
            for _ in range(4):
                await client.write_gatt_char(BATCH, bytes([want]), response=True)
                await asyncio.sleep(0.9)
                cut = time.monotonic() - 0.4
                seen = {n for t, n in self.lengths if t >= cut}
                self.lengths.clear()
                if seen == {HEAD + ROW * want}:
                    self.batch = want
                    return
                if not seen:
                    want = 3 if want > 3 else 1  # nothing arrived: the stack may drop long packets
                elif len(seen) == 1:
                    want = fit_batch(seen.pop())  # truncated to the negotiated MTU
                else:
                    continue
            raise SensorError('BLE notification size could not be negotiated')
        finally:
            self.negotiating = False
            self.reset_input_buffer()

    def reset_input_buffer(self):
        while True:
            try: self.frames.get_nowait()
            except queue.Empty: return

    @property
    def in_waiting(self):
        return 0  # bounded queue + frame age below replace serial byte backlog

    def read_until(self, delimiter, size):
        if self.error is not None:
            raise SensorError('BLE sensor unavailable') from self.error
        try:
            arrival, line = self.frames.get(timeout=0.10)
        except queue.Empty:
            return b''
        if time.monotonic() - arrival > 0.20:
            raise SensorError('stale BLE queue')
        return line

    def close(self):
        self.stop.set()
        self.thread.join(timeout=4)


class BluetoothIMU(WiredIMU):
    def _open_transport(self):
        return BLEPort(self.port)


async def _scan(timeout):
    from bleak import BleakScanner
    found = await BleakScanner.discover(timeout=timeout, return_adv=True)
    for device, adv in found.values():
        if SERVICE in [u.lower() for u in (adv.service_uuids or [])] or (device.name or '').startswith('Fall-IMU'):
            print(f'{device.address}  {device.name}  rssi={adv.rssi}')


def _check(address, seconds):
    """Hardware-side link test without torch: rate, K, sequence gaps and spacing."""
    port = BLEPort(address)
    rows, acc = [], []
    end = time.monotonic() + seconds
    try:
        while time.monotonic() < end:
            line = port.read_until(b'\n', 80)
            if line:
                _, seq, us, _ = line.split(b',')
                rows.append((int(seq), int(us)))
                raw = bytes.fromhex(line.split(b',')[3].decode().strip())
                acc.append(struct.unpack('>3h', raw[:6]))
    finally:
        port.close()
    gaps = sum(1 for a, b in zip(rows, rows[1:]) if b[0] != (a[0] + 1) & U32)
    spacing = [(b[1] - a[1]) & U32 for a, b in zip(rows, rows[1:])]
    bad = sum(1 for d in spacing if not 8000 <= d <= 12000)
    print(f'batch K={port.batch} frames={len(rows)} rate={len(rows) / seconds:.1f} Hz '
          f'seq_gaps={gaps} spacing_outside_8-12ms={bad}')
    if acc:
        mean = [sum(a[i] for a in acc) / len(acc) / 2048 for i in range(3)]
        print('mean accel g (hold still; wired reference, USB down at left pelvis: x~+1.0): '
              + ' '.join(f'{m:+.2f}' for m in mean))
    print('PASS: window-ready' if len(rows) >= 0.97 * 100 * seconds and not gaps and not bad else 'FAIL: runtime would keep resetting its 3 s window')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='BLE IMU link tools (no torch needed)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    s1 = sub.add_parser('scan'); s1.add_argument('--time', type=float, default=8)
    s2 = sub.add_parser('check'); s2.add_argument('address'); s2.add_argument('--seconds', type=float, default=15)
    a = ap.parse_args()
    asyncio.run(_scan(a.time)) if a.cmd == 'scan' else _check(a.address, a.seconds)
