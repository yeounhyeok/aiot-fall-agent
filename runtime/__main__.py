"""Use `python -m runtime live --help` from the repo root."""
import argparse
import os
import re
from pathlib import Path
from .controller import monitor
from .runlog import DEFAULT_ROOT, RunLog, Live


SENSOR_RETRY_S = 5.0


def run_with_sensor_wait(make_imu, run, *, log=print, bus=None, retry_s=SENSOR_RETRY_S, sleep=None):
    """Open the sensor and run; if it is missing or fails (SensorError) report that and try again, for as long as the
    process lives. Only SensorError is retried: dialogue, phone and programming errors still end the run."""
    import time
    from .imu import SensorError
    sleep = sleep or time.sleep
    tries = 0
    while True:
        try:
            with make_imu() as sensor:
                if tries and bus is not None:
                    bus.error('센서', '센서 연결됨', 'info')
                return run(sensor)
        except SensorError as exc:
            tries += 1
            log(f'sensor unavailable ({exc}); trying again in {retry_s:.0f}s [#{tries}]')
            if bus is not None:
                bus.publish('ble', state='wait')
                if tries == 1 or tries % 12 == 0:
                    bus.error('센서', f'센서를 못 찾음: {exc} - 계속 찾는 중 (보드 전원·거리 확인)', 'info')
            sleep(retry_s)



def main():
    p = argparse.ArgumentParser(description='Fall Agent (USB / BLE IMU)')
    sub = p.add_subparsers(dest='mode',required=True)
    rp = sub.add_parser('replay',help='offline scripted control-flow demonstration; sends nothing')
    rp.add_argument('scenario', choices=['help','clear','silence'])
    live = sub.add_parser('live')
    source = live.add_mutually_exclusive_group(required=True)
    source.add_argument('--port', help='wired IMU serial port')
    source.add_argument('--ble-address', help='BLE address of your UNO R4 WiFi')
    live.add_argument('--asr-dir', required=True, type=Path, help='local offline Korean Zipformer model directory')
    live.add_argument('--pack', type=Path, default=Path(__file__).resolve().parents[1]/'device_audio'/'wav')
    live.add_argument('--endpoint', default='http://127.0.0.1:8080')
    live.add_argument('--mic'); live.add_argument('--speaker')
    live.add_argument('--phone-bind', metavar='ADDR', help="use a phone browser as speaker+microphone: serve on this address ('auto' = this host's tailnet IPv4); excludes --mic/--speaker")
    live.add_argument('--phone-port', type=int, default=8790)
    live.add_argument('--phone-url', help='public HTTPS origin of the reverse proxy in front of the phone server (for the printed link)')
    live.add_argument('--phone-wait', type=int, default=180, help='seconds to wait for the phone at startup')
    live.add_argument('--max-turns',type=int,choices=range(1,11),default=4)
    live.add_argument('--log-dir', type=Path, default=DEFAULT_ROOT, help='run logs: raw samples, window scores, events (default logs/)')
    live.add_argument('--no-log', action='store_true', help='do not record this run')
    live.add_argument('--posture-deg', type=float, default=50.0, help='ask only if hip orientation changed by >= this many degrees 2-4 s after the impact (0 = off)')
    live.add_argument('--no-silence-alert',action='store_true',help='do not escalate when no question gets any spoken reply')
    live.add_argument('--once',action='store_true'); live.add_argument('--discord','--alerts',dest='discord',action='store_true',help='explicitly allow a real alert (backend: FALL_AGENT_ALERT_BACKEND=discord|telegram, default discord)')
    args = p.parse_args()
    if args.mode == 'replay':
        from .replay import Replay
        sim = Replay(args.scenario)
        return monitor(sim,sim,one=True,alerts=True)
    from .imu import WiredIMU, SensorError
    if args.phone_bind:
        if args.mic or args.speaker:
            p.error('--phone-bind replaces --mic/--speaker')
        from .phone_audio import PhoneDialogue
        token = os.environ.get('FALL_PHONE_TOKEN') or None   # fixed link across restarts of one demo session (demo/siyeon_run.sh)
        if token is not None and not re.fullmatch(r'[A-Za-z0-9_-]{16,64}', token):
            p.error('FALL_PHONE_TOKEN must be 16..64 characters of [A-Za-z0-9_-]')
        try:
            io = PhoneDialogue(pack=args.pack, asr_dir=args.asr_dir, endpoint=args.endpoint, bind=args.phone_bind,
                               port=args.phone_port, public_url=args.phone_url, connect_timeout=args.phone_wait, token=token)
            io.start()
        except (ValueError, OSError, RuntimeError) as exc:
            p.error(f'phone server: {exc}')
        # The link carries the run token: console only, never the run log.
        print(f'phone link (open on the phone, tap start): {io.url()}', flush=True)
    else:
        from .dialogue import LocalDialogue
        io = LocalDialogue(pack=args.pack, asr_dir=args.asr_dir, endpoint=args.endpoint, mic=args.mic, speaker=args.speaker)
    try:
        io.check()
    except BaseException:
        getattr(io, 'close', lambda: None)()
        raise
    runlog = None if args.no_log else RunLog(args.log_dir)
    bus = getattr(io, 'bus', None)       # phone page live view: mirrors run-log events, never changes a decision
    if bus is not None:
        if runlog is None:
            runlog = Live()
        runlog.add_listener(bus)
    log, trace = print, None
    if runlog:
        runlog.meta(alerts_enabled=bool(args.discord), max_turns=args.max_turns, endpoint=args.endpoint, silence_alert=not args.no_silence_alert, posture_deg=args.posture_deg or None)
        if runlog.path:
            print(f'run log: {runlog.path}', flush=True)
        def log(msg):
            print(msg, flush=True)
            runlog.event('controller', msg=msg)
        trace = runlog.event
    error = None
    try:
        def make_imu():
            if args.ble_address:
                from .ble_imu import BluetoothIMU
                return BluetoothIMU(args.ble_address, log=runlog)
            return WiredIMU(port=args.port, log=runlog)
        def run(sensor):
            return monitor(sensor,io,one=args.once,max_turns=args.max_turns,alerts=args.discord,log=log,trace=trace,silence_alert=not args.no_silence_alert,posture_deg=args.posture_deg or None)
        if os.environ.get('FALL_SENSOR_WAIT') == '1' and not args.once:
            # demo mode (demo/siyeon_run.sh): a missing or lost sensor never ends the run, so the phone page stays up
            return run_with_sensor_wait(make_imu, run, log=log, bus=bus)
        with make_imu() as sensor:
            return run(sensor)
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        if runlog:
            runlog.close(error=error)
        getattr(io, 'close', lambda: None)()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
