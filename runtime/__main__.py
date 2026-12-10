"""Use `python -m runtime live --help` from the repo root."""
import argparse
from pathlib import Path
from .controller import monitor
from .runlog import DEFAULT_ROOT, RunLog


def main():
    p = argparse.ArgumentParser(description='Fall Agent (USB / BLE IMU)')
    sub = p.add_subparsers(dest='mode',required=True)
    rp = sub.add_parser('replay',help='offline scripted control-flow demonstration; sends nothing')
    rp.add_argument('scenario', choices=['help','clear','silence'])
    live = sub.add_parser('live')
    source = live.add_mutually_exclusive_group(required=True)
    source.add_argument('--port', help='wired IMU serial port')
    source.add_argument('--ble-address', help='BLE address of your UNO R4 WiFi')
    live.add_argument('--asr-dir', required=True, type=Path, help='local Whisper-base model directory')
    live.add_argument('--pack', type=Path, default=Path(__file__).resolve().parents[1]/'device_audio'/'wav')
    live.add_argument('--endpoint', default='http://127.0.0.1:8080')
    live.add_argument('--mic'); live.add_argument('--speaker')
    live.add_argument('--max-turns',type=int,choices=range(1,11),default=4)
    live.add_argument('--log-dir', type=Path, default=DEFAULT_ROOT, help='run logs: raw samples, window scores, events (default logs/)')
    live.add_argument('--no-log', action='store_true', help='do not record this run')
    live.add_argument('--once',action='store_true'); live.add_argument('--discord',action='store_true',help='explicitly allow a real alert')
    args = p.parse_args()
    if args.mode == 'replay':
        from .replay import Replay
        sim = Replay(args.scenario)
        return monitor(sim,sim,one=True,alerts=True)
    from .imu import WiredIMU
    from .dialogue import LocalDialogue
    io = LocalDialogue(pack=args.pack, asr_dir=args.asr_dir, endpoint=args.endpoint, mic=args.mic, speaker=args.speaker)
    io.check()
    runlog = None if args.no_log else RunLog(args.log_dir)
    log, trace = print, None
    if runlog:
        runlog.meta(alerts_enabled=bool(args.discord), max_turns=args.max_turns, endpoint=args.endpoint)
        print(f'run log: {runlog.path}', flush=True)
        def log(msg):
            print(msg, flush=True)
            runlog.event('controller', msg=msg)
        trace = runlog.event
    error = None
    try:
        if args.ble_address:
            from .ble_imu import BluetoothIMU
            imu = BluetoothIMU(args.ble_address, log=runlog)
        else:
            imu = WiredIMU(port=args.port, log=runlog)
        with imu as sensor:
            return monitor(sensor,io,one=args.once,max_turns=args.max_turns,alerts=args.discord,log=log,trace=trace)
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        if runlog:
            runlog.close(error=error)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
