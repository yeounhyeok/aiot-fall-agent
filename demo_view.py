#!/usr/bin/env python3
"""Page preview without a board, phone or models for audio: replays recorded Nano 33 trials through the real detector and
scripts a dialogue, so the phone page (and a second screen with ?view=1) can be looked at and tested.

    python demo_view.py --trials ~/fall_live/data/nano33_fixed --sequence walk,fall_backward,sit_down --port 8791
    open the printed link (HTTP on loopback: view-only mode works, the audio buttons need the real HTTPS link)

It serves the same page and /api/events as the real run. Dialogue lines are scripted (clearly not Whisper/LLM output).
"""
import argparse, csv, sys, tempfile, threading, time, wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime.imu import Checkpoint, WindowStream, DETECTOR
from runtime.phone_audio import PhoneDialogue
from runtime.runlog import Live


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=Path, required=True)
    ap.add_argument('--sequence', default='walk,fall_backward')
    ap.add_argument('--port', type=int, default=8791)
    ap.add_argument('--bind', default='127.0.0.1', help="address to serve on; 'auto' = this host's tailnet IPv4 (view the demo from the phone)")
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--loop', action='store_true')
    ap.add_argument('--error-demo', action='store_true', help='also inject a BLE drop and a stream reset')
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.trials / 'manifest.csv', encoding='utf-8')))
    pick = {}
    for r in rows:
        pick.setdefault(r['label'], r)
    tmp = tempfile.mkdtemp()
    from device_audio import play
    for clip in play.CLIPS:
        with wave.open(str(Path(tmp) / (clip + '.wav')), 'wb') as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b'\0\0' * 1600)
    io = PhoneDialogue(pack=tmp, asr_dir='unused', endpoint='http://127.0.0.1:0', bind=a.bind, port=a.port, token='demo')
    io.start()
    print(f'page: http://{io.bind}:{a.port}/?t=demo&view=1', flush=True)
    ck = Checkpoint(DETECTOR, 'ensemble')
    live = Live(); live.add_listener(io.bus)
    live.event('transport_open', source='demo-replay', ble_batch=5)
    live.event('controller', msg='monitoring')

    def dialogue():
        bus = io.bus
        live.event('controller', msg='fall_candidate')
        bus.publish('say', clip='initial_check', text=io.subtitle('initial_check'), seconds=2.5); time.sleep(2.5)
        bus.publish('listen', seconds=5); time.sleep(5)
        bus.publish('transcribing'); time.sleep(1.2)
        bus.publish('heard', text='아야… 도와주세요', empty=False, level=900)
        live.event('dialogue_turn', turn=1, route='raise_alert', transcript='아야… 도와주세요',
                   decision={'evidence': '도와주세요', 'call': {'name': 'raise_alert', 'arguments': {'reason': 'help_requested'}}, 'next_prompt': None})
        bus.publish('say', clip='raise_alert', text=io.subtitle('raise_alert'), seconds=2.0); time.sleep(2.0)
        live.event('controller', msg='notification=disabled')
        live.event('controller', msg='rearmed after raise_alert')
        live.event('controller', msg='monitoring')

    def replay():
        seq_no = 0
        while True:
            for lab in a.sequence.split(','):
                r = pick[lab]
                z = np.load(a.trials / 'trials' / Path(r['file']).name)
                ws = WindowStream(ck, on_reset=lambda why, info: live.event('stream_reset', reason=why, **info))
                armed, fired = True, False
                t0 = time.monotonic()
                for i in range(len(z['x'])):
                    frame = (seq_no, int(z['us'][i]) + 0, tuple(float(v) for v in z['x'][i]))
                    seq_no += 1
                    now = time.monotonic()
                    live.raw(now, *frame)
                    p = ws.push((i, int(z['us'][i]), frame[2]))
                    if p is not None:
                        live.window(now, i, int(z['us'][i]), p, getattr(ck, 'members', None))
                        if p > 0.5 and armed:
                            armed = False
                            live.event('candidate', p=round(p, 6))
                            threading.Thread(target=dialogue, daemon=True).start()
                    if a.error_demo and lab == a.sequence.split(',')[0] and i == 700:
                        live.event('ble_link_lost', reconnects=0); time.sleep(1.5); live.event('ble_link_restored', reconnects=1)
                        live.event('stream_reset', reason='ble_reconnect', had_rows=300)
                    time.sleep(0.01 / a.speed)
                time.sleep(2)
            if not a.loop:
                break
        live.close()
        time.sleep(3600)

    threading.Thread(target=replay, daemon=True).start()
    time.sleep(10 ** 6)


if __name__ == '__main__':
    main()
