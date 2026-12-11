"""Live view feed: signs on real Nano 33 trials, RunLog -> bus plumbing, /api/events, subtitles from PhoneDialogue.

Real-trial tests need numpy + the checkpoints and run only if FALL_TRIALS points at a directory with manifest.csv and
trials/*.npz (the 42 recorded Nano 33 trials); everything else is stdlib only.
    FALL_TRIALS=~/fall_live/data/nano33_fixed python -m unittest runtime.test_phone_events -v
"""
import csv
import json
import os
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from . import phone_events as pe
from .runlog import Live

TRIALS = Path(os.environ['FALL_TRIALS']).expanduser() if os.environ.get('FALL_TRIALS') else None


def rows_const(n, a=(0.0, 0.0, 1.0), w=(0.0, 0.0, 0.0)):
    return [a + w for _ in range(n)]


class FeatureTests(unittest.TestCase):
    def test_still_board_has_no_signs(self):
        f = pe.features(rows_const(300))
        self.assertEqual(pe.signs(f), [])
        self.assertEqual(pe.activity_hint(f), '정지')
        self.assertAlmostEqual(f['a_peak'], 1.0, places=2)

    def test_too_few_rows_gives_nothing(self):
        self.assertIsNone(pe.features(rows_const(50)))

    def test_impact_rotation_posture_and_freefall_signs(self):
        rows = rows_const(300)
        rows[150] = (4.0, 0.0, 1.0, 0, 0, 0)           # impact
        rows[160] = (0, 0, 1.0, 400.0, 0, 0)            # fast rotation
        rows[200:230] = [(0, 0, 0.1, 0, 0, 0)] * 30     # 300 ms free fall
        rows[-60:] = [(1.0, 0.0, 0.0, 0, 0, 0)] * 60    # lying on its side: gravity moved from z to x
        ids = {s['id'] for s in pe.signs(pe.features(rows))}
        self.assertEqual(ids, {'impact', 'rotation', 'posture', 'freefall'})

    def test_levels_follow_detector_thresholds(self):
        self.assertEqual([pe.level_of(p) for p in (0.0, 0.34, 0.35, 0.49, 0.5, 1.0)],
                         ['normal', 'normal', 'caution', 'caution', 'candidate', 'candidate'])


class BusTests(unittest.TestCase):
    def test_long_poll_returns_new_events_only(self):
        bus = pe.EventBus()
        bus.publish('say', text='a')
        last = bus.get(0, 0.1)['last']
        out = {}
        t = threading.Thread(target=lambda: out.update(bus.get(last, 3.0)))
        t.start(); time.sleep(0.2)
        bus.publish('heard', text='b')
        t.join(2)
        self.assertEqual([e['k'] for e in out['events']], ['heard'])

    def test_empty_poll_times_out_with_cursor(self):
        bus = pe.EventBus()
        t0 = time.monotonic()
        r = bus.get(0, 0.3)
        self.assertEqual(r['events'], [])
        self.assertGreaterEqual(time.monotonic() - t0, 0.25)

    def test_new_run_has_a_new_id_and_an_old_cursor_is_answered_at_once(self):
        a, b = pe.EventBus(), pe.EventBus()
        self.assertNotEqual(a.id, b.id)
        for i in range(50):
            a.publish('say', text='x')
        t0 = time.monotonic()
        r = b.get(a.n, 5.0)                 # b is a restarted run: its counter is far below the page's cursor
        self.assertLess(time.monotonic() - t0, 0.5)
        self.assertEqual((r['events'], r['id']), ([], b.id))

    def test_posture_gate_and_reject_are_shown(self):
        live = Live(); bus = pe.EventBus(); live.add_listener(bus)
        live.event('posture_gate', tilt_deg=12.3, threshold_deg=50.0, passed=False)
        live.event('controller', msg='posture unchanged (12 deg < 50): no dialogue')
        live.event('controller', msg='rearmed after posture_reject')
        ev = bus.get(0, 0.1)['events']
        self.assertEqual([e['k'] for e in ev], ['posture', 'result'])
        self.assertEqual((ev[0]['tilt'], ev[0]['passed']), (12.3, False))
        self.assertEqual(ev[1]['result'], 'posture_reject')

    def test_errors_survive_a_telemetry_flood(self):
        bus = pe.EventBus()
        bus.error('BLE', 'lost')
        for i in range(5000):
            bus.publish('tele', a=1.0, w=0.0)
        kinds = [e['k'] for e in bus.get(0, 0.1)['events']]
        self.assertIn('error', kinds)

    def test_runlog_events_map_to_page_events(self):
        live = Live(); bus = pe.EventBus(); live.add_listener(bus)
        for i in range(300):
            live.raw(i * 0.01, i, i * 10000, (0.0, 0.0, 1.0, 0.0, 0.0, 0.0))
        live.window(3.0, 299, 2990000, 0.9)
        live.event('candidate', p=0.9)
        live.event('stream_reset', reason='discontinuity', seq=5, prev_seq=3, dt_us=20000, had_rows=100)
        live.event('ble_link_lost', reconnects=0)
        live.event('ble_link_restored', reconnects=1)
        live.event('sensor_error', error="SensorError('x')")
        live.event('controller', msg='fall_candidate')
        live.event('controller', msg='notification=disabled')
        live.event('controller', msg='policy_unavailable')
        live.event('controller', msg='rearmed after raise_alert')
        live.event('dialogue_turn', turn=1, route='raise_alert', transcript='x',
                   decision={'evidence': '도와주세요', 'call': {'name': 'raise_alert', 'arguments': {'reason': 'help_requested'}}, 'next_prompt': None})
        live.close(error='boom')
        ev = bus.get(0, 0.1)['events']
        kinds = [e['k'] for e in ev]
        for k in ('score', 'candidate', 'ble', 'phase', 'alert', 'result', 'turn', 'end', 'hz', 'tele'):
            self.assertIn(k, kinds, k)
        score = next(e for e in ev if e['k'] == 'score')
        self.assertEqual(score['level'], 'candidate')
        self.assertEqual(sum(1 for e in ev if e['k'] == 'error'), 6)   # reset, lost, restored, sensor_error, policy, end-error
        self.assertEqual(next(e for e in ev if e['k'] == 'turn')['evidence'], '도와주세요')

    def test_a_broken_listener_cannot_break_the_run_log(self):
        live = Live()
        class Bad:
            def on_event(self, rec): raise RuntimeError('x')
            def on_raw(self, *a): raise RuntimeError('x')
        live.add_listener(Bad())
        live.raw(0.0, 0, 0, (0,) * 6)
        live.event('candidate', p=1.0)   # must not raise


@unittest.skipUnless(TRIALS and (TRIALS / 'manifest.csv').exists(), 'set FALL_TRIALS to the Nano 33 trial directory')
class RealTrialTests(unittest.TestCase):
    """The 42 recorded trials. The stage-2 ensemble was fine-tuned on these same trials, so scores here show that the
    plumbing and thresholds agree with the recording, not how well the detector generalises."""

    @classmethod
    def setUpClass(cls):
        import numpy as np
        from .imu import Checkpoint, WindowStream, DETECTOR
        cls.np = np
        cls.ck = Checkpoint(Path(os.environ.get('FALL_DETECTOR', DETECTOR)), 'ensemble')
        cls.WindowStream = WindowStream
        cls.rows = list(csv.DictReader(open(TRIALS / 'manifest.csv', encoding='utf-8')))
        cls.out = {}
        for r in cls.rows:
            cls.out[r['trial_id']] = cls.replay(r)

    @classmethod
    def replay(cls, r):
        z = cls.np.load(TRIALS / 'trials' / Path(r['file']).name)
        live = Live(); bus = pe.EventBus(); live.add_listener(bus)
        ws = cls.WindowStream(cls.ck)
        t = 0.0
        for i in range(len(z['x'])):
            frame = (int(z['seq'][i]), int(z['us'][i]), tuple(float(v) for v in z['x'][i]))
            t = i * 0.01
            live.raw(t, *frame)
            p = ws.push(frame)
            if p is not None:
                live.window(t, frame[0], frame[1], p, getattr(cls.ck, 'members', None))
        scores = [e for e in bus.get(0, 0.1)['events'] if e['k'] == 'score']
        return scores

    def by_label(self, label):
        return [self.out[r['trial_id']] for r in self.rows if r['label'] == label]

    def test_every_trial_produced_scores(self):
        for r in self.rows:
            self.assertGreater(len(self.out[r['trial_id']]), 30, r['trial_id'])

    def test_falls_reach_candidate_and_carry_signs(self):
        for lab in ('fall_backward', 'fall_forward', 'fall_side'):
            for scores in self.by_label(lab):
                cand = [s for s in scores if s['level'] == 'candidate']
                self.assertTrue(cand, lab)
                ids = {g['id'] for s in cand for g in s['signs']}
                self.assertIn('posture', ids, lab)                       # all 18 falls end in a very different posture
                self.assertTrue(ids & {'impact', 'rotation'}, (lab, ids))  # and show a hit or a fast turn (one fall peaks at 1.97 g: no 'impact')

    def test_daily_activities_never_reach_candidate(self):
        for lab in ('walk', 'sit_down', 'jump', 'lie_down'):
            for scores in self.by_label(lab):
                self.assertFalse(any(s['level'] == 'candidate' for s in scores), lab)

    def test_candidate_is_held_for_six_seconds(self):
        for lab in ('fall_backward', 'fall_forward', 'fall_side'):
            for sc in self.by_label(lab):
                last = None
                for i, s in enumerate(sc):
                    if s['level'] == 'candidate':
                        last = i
                    elif last is not None and i - last <= pe.HOLD_WINDOWS:
                        self.assertEqual(s['level'], 'recent', (lab, i, last))
                        self.assertIsNone(s['hint'])
                self.assertTrue(any(s['level'] == 'recent' for s in sc), lab)

    def test_activity_hint_signatures(self):
        sig = {'jump': '점프·착지', 'lie_down': '천천히 눕기', 'sit_down': '앉기·일어서기'}
        for lab, name in sig.items():
            seen = sum(1 for sc in self.by_label(lab) if any(s['hint'] == name for s in sc))
            self.assertGreaterEqual(seen, 4, (lab, name, seen))          # shows up in at least 4 of 6 recordings
        # the two most specific names never appear for a different activity
        for lab in ('walk', 'sit_down', 'lie_down', 'fall_backward', 'fall_forward', 'fall_side'):
            self.assertFalse(any(s['hint'] == '점프·착지' for sc in self.by_label(lab) for s in sc), lab)
        for lab in ('walk', 'sit_down', 'jump', 'fall_backward', 'fall_forward', 'fall_side'):
            self.assertFalse(any(s['hint'] == '천천히 눕기' for sc in self.by_label(lab) for s in sc), lab)


class LiveViewEndpointTests(unittest.TestCase):
    """Real server on loopback + the scripted fake phone from test_phone_audio: /api/events and the subtitles."""

    def setUp(self):
        import http.client, tempfile
        from unittest.mock import patch
        from . import phone_audio as pa
        from .test_phone_audio import FakePhone, write_pack, tone
        self.tone, self.patch, self.FakePhone, self.http = tone, patch, FakePhone, http.client
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        write_pack(self.tmp.name)
        p = patch.object(pa, 'POLL_SECONDS', 1); p.start(); self.addCleanup(p.stop)
        self.io = pa.PhoneDialogue(pack=self.tmp.name, asr_dir='unused', endpoint='http://127.0.0.1:8080',
                                   bind='127.0.0.1', port=0, token='tok-test', connect_timeout=5)
        self.io.slack, self.io.connect_grace = 1.0, 1.0
        self.io.start(); self.addCleanup(self.io.close)
        self.phones = []

    def phone(self, script):   # the phone server's port is io.phone_port (io.port is the LLM server's)
        ph = self.FakePhone(self.io.phone_port, 'tok-test', script)
        ph.start(); self.phones.append(ph); self.addCleanup(setattr, ph, 'stop', True)
        return ph

    def raw(self, method, path, headers=None):
        c = self.http.HTTPConnection('127.0.0.1', self.io.phone_port, timeout=10)
        try:
            c.request(method, path, None, headers or {})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def events(self, since='now', token='tok-test'):
        s, body = self.raw('GET', f'/api/events?since={since}', headers={'X-Token': token} if token else {})
        return s, (json.loads(body) if s == 200 else None)

    def test_answers_carry_the_run_id(self):
        s, j = self.events('now')
        self.assertEqual(j['id'], self.io.bus.id)
        s, j = self.events(self.io.bus.n + 5)
        self.assertEqual((j['events'], j['id']), ([], self.io.bus.id))

    def test_a_fixed_token_gives_the_same_link_after_a_restart(self):
        from . import phone_audio as pa
        links = []
        for _ in range(2):
            io = pa.PhoneDialogue(pack=self.tmp.name, asr_dir='unused', endpoint='http://127.0.0.1:8080', bind='127.0.0.1', port=0, token='A' * 24)
            links.append(io.url()); io.close()
        self.assertEqual(links[0], links[1])
        self.assertNotEqual(pa.PhoneDialogue(pack=self.tmp.name, asr_dir='unused', endpoint='http://127.0.0.1:8080', bind='127.0.0.1', port=0).url(), links[0])

    def test_events_need_the_token(self):
        self.assertEqual(self.events(token=None)[0], 401)
        self.assertEqual(self.events(token='wrong')[0], 401)
        self.assertEqual(self.events(since='abc')[0], 400)

    def test_say_and_listen_publish_subtitles_in_order(self):
        ph = self.phone({'play': lambda ph, cmd: ph.done(cmd), 'record': lambda ph, cmd: ph.audio(cmd, self.tone(cmd['frames']))})
        with self.patch.object(self.io, 'transcribe_pcm', return_value='도와주세요.'):
            self.io.say('initial_check')
            text = self.io.listen()
        self.assertEqual(text, '도와주세요.')
        s, j = self.events(0)
        kinds = [e['k'] for e in j['events']]
        self.assertEqual(kinds, ['say', 'listen', 'transcribing', 'heard'])
        say, listen, _, heard = j['events']
        self.assertEqual(say['text'], '괜찮으세요? 지금 상태를 말씀해 주세요.')
        self.assertEqual(say['clip'], 'initial_check')
        self.assertEqual(listen['seconds'], 5)
        self.assertEqual((heard['text'], heard['empty']), ('도와주세요.', False))

    def test_silence_is_shown_as_empty_reply(self):
        self.phone({'record': lambda ph, cmd: ph.audio(cmd, self.tone(cmd['frames']))})
        with self.patch.object(self.io, 'transcribe_pcm', return_value=''):
            self.io.listen()
        heard = [e for e in self.events(0)[1]['events'] if e['k'] == 'heard'][0]
        self.assertTrue(heard['empty'])

    def test_phone_failures_become_error_events(self):
        self.phone({'play': lambda ph, cmd: ph.done(cmd, 'NotAllowedError: play blocked'),
                         'record': lambda ph, cmd: ph.done(cmd, 'NotAllowedError: mic denied')})
        with self.assertRaises(Exception):
            self.io.say('initial_check')
        with self.assertRaises(Exception):
            self.io.listen()
        errs = [e for e in self.events(0)[1]['events'] if e['k'] == 'error']
        self.assertEqual([e['src'] for e in errs], ['음성 출력', '음성 인식'])
        self.assertIn('mic denied', errs[1]['msg'])

    def test_first_call_returns_recent_history_then_cursor_polling_returns_only_new(self):
        self.io.bus.publish('say', clip='x', text='a', seconds=1)
        s, j = self.events('now')
        self.assertEqual([e['k'] for e in j['events']], ['say'])
        last = j['last']
        self.io.bus.publish('heard', text='b', empty=False, level=1)
        s, j2 = self.events(last)
        self.assertEqual([e['k'] for e in j2['events']], ['heard'])

    def test_telemetry_is_not_replayed_to_a_reloaded_page(self):
        for i in range(50):
            self.io.bus.publish('tele', a=1.0, w=0.0)
        self.assertEqual(self.events('now')[1]['events'], [])

    def test_texts_json_overrides_the_default_captions(self):
        Path(self.tmp.name, 'texts.json').write_text(json.dumps({'initial_check': '어르신, 괜찮으세요?'}, ensure_ascii=False), encoding='utf-8')
        self.assertEqual(self.io.subtitle('initial_check'), '어르신, 괜찮으세요?')
        self.assertEqual(self.io.subtitle('close_event'), '알겠습니다. 상황을 종료할게요.')

    def test_whole_event_shows_up_as_page_events(self):
        """controller -> run log hooks -> bus: the same sequence the page renders for one fall."""
        from .controller import check_event
        alert = {'evidence': '도와주세요.', 'call': {'name': 'raise_alert', 'arguments': {'reason': 'help_requested'}}, 'next_prompt': None}
        self.phone({'play': lambda ph, cmd: ph.done(cmd), 'record': lambda ph, cmd: ph.audio(cmd, self.tone(cmd['frames']))})
        live = Live(); live.add_listener(self.io.bus)

        class Sensor:
            def snapshot(self): return '충격 감지'

        def log(msg): live.event('controller', msg=msg)
        with self.patch.object(self.io, 'transcribe_pcm', return_value='도와주세요.'), \
                self.patch.object(self.io, 'decide', return_value=alert), self.patch.object(self.io, 'notify', return_value=('sent', '1')):
            out = check_event(Sensor(), self.io, log=log, alerts=True, trace=live.event)
        self.assertEqual(out, 'raise_alert')
        kinds = [e['k'] for e in self.events(0)[1]['events']]
        self.assertEqual(kinds, ['say', 'listen', 'transcribing', 'heard', 'turn', 'say', 'alert'])
        turn = [e for e in self.events(0)[1]['events'] if e['k'] == 'turn'][0]
        self.assertEqual((turn['route'], turn['evidence']), ('raise_alert', '도와주세요.'))
        alert_ev = [e for e in self.events(0)[1]['events'] if e['k'] == 'alert'][0]
        self.assertEqual(alert_ev['status'], 'sent')

    def test_view_only_clients_do_not_count_as_the_phone(self):
        self.events('now')
        self.assertFalse(self.io.bridge.connected())   # only /api/poll marks the audio phone as connected


if __name__ == '__main__':
    unittest.main()
