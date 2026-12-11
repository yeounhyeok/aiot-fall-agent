"""Phone audio bridge tests: a scripted fake phone speaks the real HTTP protocol to a real server on loopback.

No browser, microphone, model weights or webhook. The browser side (page JS) is tested separately by hand.
"""
import http.client
import json
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from device_audio import play
from runtime import dialogue as d
from runtime import phone_audio as pa
from runtime.controller import check_event


def write_pack(path):
    for clip in play.CLIPS:
        with wave.open(str(Path(path) / (clip + '.wav')), 'wb') as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(b'\x01\x00' * 1600)


class FakePhone(threading.Thread):
    """Plays the page's role. `script` maps a command kind to a handler(phone, cmd)."""

    def __init__(self, port, token, script):
        super().__init__(daemon=True)
        self.port, self.token, self.script = port, token, script
        self.seen, self.stop = [], False
        self.H = {'X-Token': token}

    def call(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        try:
            c.request(method, path, body, dict(self.H, **(headers or {})))
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def run(self):
        while not self.stop:
            try:
                status, body = self.call('GET', '/api/poll')
            except OSError:
                return
            if status != 200:
                return
            cmd = json.loads(body)
            if cmd['kind'] == 'idle':
                continue
            self.seen.append(cmd)
            self.script[cmd['kind']](self, cmd)

    def done(self, cmd, error=None):
        return self.call('POST', f'/api/done?id={cmd["id"]}', json.dumps({'error': error} if error else {}))

    def audio(self, cmd, pcm):
        return self.call('POST', f'/api/audio?id={cmd["id"]}', pcm, {'Content-Type': 'application/octet-stream'})


def tone(frames, amp=3000):
    return b''.join((amp if i % 2 else -amp).to_bytes(2, 'little', signed=True) for i in range(frames))


class PhoneBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        write_pack(self.tmp.name)
        p = patch.object(pa, 'POLL_SECONDS', 1); p.start(); self.addCleanup(p.stop)
        self.io = pa.PhoneDialogue(pack=self.tmp.name, asr_dir='unused', endpoint='http://127.0.0.1:8080',
                                   bind='127.0.0.1', port=0, token='tok-test', connect_timeout=5)
        self.io.slack, self.io.connect_grace = 1.0, 1.0
        self.io.start(); self.addCleanup(self.io.close)
        self.phones = []

    def phone(self, script):
        ph = FakePhone(self.io.phone_port, 'tok-test', script)
        ph.start(); self.phones.append(ph); self.addCleanup(setattr, ph, 'stop', True)
        return ph

    def raw(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection('127.0.0.1', self.io.phone_port, timeout=10)
        try:
            c.request(method, path, body, headers or {})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()


class ProtocolTests(PhoneBase):
    def test_say_plays_clip_and_waits_for_ack(self):
        def play_cmd(ph, cmd):
            s, body = ph.call('GET', cmd.get('url') or f'/api/clip/{cmd["clip"]}')
            self.assertEqual(s, 200)
            self.assertEqual(body, (Path(self.tmp.name) / 'initial_check.wav').read_bytes())
            ph.done(cmd)
        ph = self.phone({'play': play_cmd})
        self.io.say('initial_check')
        self.assertEqual([c['kind'] for c in ph.seen], ['play'])
        self.assertEqual(self.io._last_question, 'initial_check')

    def test_repeat_last_uses_last_question(self):
        ph = self.phone({'play': lambda ph, cmd: ph.done(cmd)})
        self.io.say('offer_help'); self.io.say('repeat_last')
        self.assertEqual([c['clip'] for c in ph.seen], ['offer_help', 'offer_help'])

    def test_listen_returns_audio_to_whisper_path(self):
        frames = d.RATE * d.LISTEN_SECONDS
        pcm = tone(frames)
        ph = self.phone({'record': lambda ph, cmd: ph.audio(cmd, pcm)})
        with patch.object(self.io, 'transcribe_pcm', return_value='도와주세요.') as t:
            self.assertEqual(self.io.listen(), '도와주세요.')
        self.assertEqual(t.call_args.args[0], pcm)
        self.assertEqual((ph.seen[0]['frames'], ph.seen[0]['rate']), (frames, 16000))

    def test_wrong_length_is_not_silence(self):
        self.phone({'record': lambda ph, cmd: ph.audio(cmd, b'\0\0' * 100)})
        with self.assertRaises(d.DialogueError):
            self.io._capture(1600)

    def test_phone_error_is_reported_not_swallowed(self):
        self.phone({'record': lambda ph, cmd: ph.done(cmd, 'NotAllowedError: Permission denied')})
        with self.assertRaisesRegex(d.DialogueError, 'Permission denied'):
            self.io._capture(1600)

    def test_no_phone_fails_fast(self):
        with self.assertRaisesRegex(d.DialogueError, 'not connected'):
            self.io.say('initial_check')

    def test_phone_that_never_answers_times_out(self):
        self.phone({'record': lambda ph, cmd: None})   # takes the command, never replies
        with self.assertRaisesRegex(d.DialogueError, 'did not complete'):
            self.io._capture(1600)

    def test_stale_or_unknown_ids_are_rejected(self):
        got, finished = {}, threading.Event()
        def rec(ph, cmd):
            got['stale'] = ph.call('POST', f'/api/audio?id={cmd["id"] + 5}', tone(1600))[0]
            got['ok'] = ph.audio(cmd, tone(1600))[0]
            got['again'] = ph.audio(cmd, tone(1600))[0]
            finished.set()
        self.phone({'record': rec})
        self.io._capture(1600)
        self.assertTrue(finished.wait(5))
        self.assertEqual(got, {'stale': 409, 'ok': 200, 'again': 409})
        self.assertEqual(self.raw('POST', '/api/audio?id=1', tone(10), {'X-Token': 'tok-test'})[0], 409)   # nothing pending

    def test_commands_are_redelivered_if_the_response_was_lost(self):
        b = self.io.bridge
        t = threading.Thread(target=lambda: self.assertRaises(d.DialogueError, b.request, 'beep', wait=1.5), daemon=True)
        t.start()
        first = b.poll()
        self.assertEqual(first['kind'], 'beep')
        b.requeue(first['id'])
        self.assertEqual(b.poll()['id'], first['id'])
        t.join(3)


class SecurityTests(PhoneBase):
    def test_token_required_on_every_api(self):
        for method, path in [('GET', '/api/poll'), ('GET', '/api/clip/initial_check'),
                             ('POST', '/api/audio?id=1'), ('POST', '/api/done?id=1')]:
            for headers in ({}, {'X-Token': 'wrong'}, {'X-Token': 'tok-tes'}, {'X-Token': 'tok-test2'}):
                body = b'' if method == 'POST' else None
                self.assertEqual(self.raw(method, path, body, headers)[0], 401, (path, headers))

    def test_page_is_public_but_has_no_token(self):
        s, body = self.raw('GET', '/')
        self.assertEqual(s, 200)
        self.assertNotIn(b'tok-test', body)

    def test_only_allowlisted_clips(self):
        h = {'X-Token': 'tok-test'}
        for name in ('..%2F..%2Fetc%2Fpasswd', '../README', 'nope', 'initial_check.wav', '', 'repeat_last'):
            self.assertEqual(self.raw('GET', '/api/clip/' + name, None, h)[0], 404, name)
        self.assertEqual(self.raw('GET', '/api/clip/raise_alert', None, h)[0], 200)

    def test_oversized_and_unframed_uploads_are_refused(self):
        h = {'X-Token': 'tok-test'}
        self.assertEqual(self.raw('POST', '/api/audio?id=1', b'\0' * (pa.MAX_PCM + 2), h)[0], 413)
        c = http.client.HTTPConnection('127.0.0.1', self.io.phone_port, timeout=5)
        c.putrequest('POST', '/api/done?id=1'); c.putheader('X-Token', 'tok-test'); c.putheader('Transfer-Encoding', 'chunked'); c.endheaders()
        self.assertEqual(c.getresponse().status, 411); c.close()

    def test_refuses_wildcard_bind_and_logs_nothing(self):
        for bind in ('0.0.0.0', '::', ''):
            with self.assertRaises(ValueError):
                pa.PhoneDialogue(pack='.', asr_dir='.', endpoint='http://127.0.0.1:8080', bind=bind)
        self.assertIn('?t=tok-test', self.io.url())

    def test_url_uses_public_name_when_given(self):
        io = pa.PhoneDialogue(pack='.', asr_dir='.', endpoint='http://127.0.0.1:8080', bind='127.0.0.1', port=1,
                              token='abc', public_url='https://fall.example.org/')
        self.assertEqual(io.url(), 'https://fall.example.org/?t=abc')


class CheckAndFlowTests(PhoneBase):
    def check(self):
        with patch.object(self.io, '_check_server'), patch.object(self.io, '_load_asr'):
            self.io.check()

    def test_check_beeps_and_needs_nonsilent_mic(self):
        ph = self.phone({'beep': lambda ph, cmd: ph.done(cmd), 'record': lambda ph, cmd: ph.audio(cmd, tone(cmd['frames']))})
        self.check()
        self.assertEqual([c['kind'] for c in ph.seen], ['beep', 'record'])

    def test_check_rejects_digital_silence(self):
        self.phone({'beep': lambda ph, cmd: ph.done(cmd), 'record': lambda ph, cmd: ph.audio(cmd, bytes(cmd['frames'] * 2))})
        with self.assertRaisesRegex(d.DialogueError, 'digital silence'):
            self.check()

    def test_check_without_phone_fails(self):
        self.io.connect_timeout = 1
        with self.assertRaisesRegex(d.DialogueError, 'not connected'):
            self.check()

    def test_full_event_with_controller(self):
        """fall candidate -> prompt on the phone -> spoken reply -> policy -> alert prompt, through the real controller."""
        alert = {'evidence': '도와주세요.', 'call': {'name': 'raise_alert', 'arguments': {'reason': 'help_requested'}}, 'next_prompt': None}
        ph = self.phone({'play': lambda ph, cmd: ph.done(cmd), 'record': lambda ph, cmd: ph.audio(cmd, tone(cmd['frames']))})

        class Sensor:
            def snapshot(self): return '충격 감지'

        with patch.object(self.io, 'transcribe_pcm', return_value='도와주세요.'), \
                patch.object(self.io, 'decide', return_value=alert) as decide, patch.object(self.io, 'notify') as notify:
            out = check_event(Sensor(), self.io, log=lambda m: None, alerts=False)
        self.assertEqual(out, 'raise_alert')
        self.assertEqual([(c['kind'], c.get('clip')) for c in ph.seen],
                         [('play', 'initial_check'), ('record', None), ('play', 'raise_alert')])
        decide.assert_called_once()
        notify.assert_not_called()   # alerts=False: no real webhook

    def test_alert_still_dispatched_if_phone_dies_before_the_alert_prompt(self):
        alert = {'evidence': '도와주세요.', 'call': {'name': 'raise_alert', 'arguments': {'reason': 'help_requested'}}, 'next_prompt': None}
        plays = []
        def play_cmd(ph, cmd):
            plays.append(cmd['clip'])
            if cmd['clip'] == 'initial_check':
                ph.done(cmd)          # the confirmation prompt gets no ack: a phone that went away
        ph = self.phone({'play': play_cmd, 'record': lambda ph, cmd: ph.audio(cmd, tone(cmd['frames']))})

        class Sensor:
            def snapshot(self): return 's'
        self.io.slack = 0.3
        with patch.object(self.io, 'transcribe_pcm', return_value='도와주세요.'), patch.object(self.io, 'decide', return_value=alert), \
                patch.object(self.io, 'notify', return_value=('sent', None)) as notify:
            # a dead phone no longer ends monitoring: the alert prompt failure is logged, the outcome is still the alert
            self.assertEqual(check_event(Sensor(), self.io, log=lambda m: None, alerts=True), 'raise_alert')
        notify.assert_called_once_with(alert)   # speaker and webhook are independent


class RunCheckTests(PhoneBase):
    def run_it(self, script):
        ph = self.phone(script)
        logs = []
        return ph, pa.run_check(self.io, seconds=1, log=logs.append), logs

    def test_phone_server_port_never_replaces_the_llm_port(self):
        # regression: both used self.port, so `runtime live --phone-bind` sent LLM requests to the phone server
        self.assertEqual(self.io.port, 8080)
        self.assertNotIn(self.io.phone_port, (0, 8080))

    def test_all_steps_run_in_order(self):
        ph, res, logs = self.run_it({'beep': lambda ph, c: ph.done(c), 'play': lambda ph, c: ph.done(c),
                                     'record': lambda ph, c: ph.audio(c, tone(c['frames']))})
        self.assertTrue(res['ok'], res)
        self.assertEqual([c['kind'] for c in ph.seen], ['beep'] + ['play'] * len(play.CLIPS) + ['record'])
        rec = res['steps'][-1]
        self.assertEqual((rec['step'], rec['rms'], rec['peak']), ('record', 3000, 3000))

    def test_silence_and_phone_errors_fail_the_check(self):
        _, res, _ = self.run_it({'beep': lambda ph, c: ph.done(c), 'play': lambda ph, c: ph.done(c),
                                 'record': lambda ph, c: ph.audio(c, bytes(c['frames'] * 2))})
        self.assertFalse(res['ok']); self.assertIn('silence', res['steps'][-1]['error'])

    def test_a_failing_step_does_not_hide_later_steps(self):
        def play_cmd(ph, c):
            ph.done(c, 'EncodingError: cannot decode') if c['clip'] == 'offer_help' else ph.done(c)
        _, res, _ = self.run_it({'beep': lambda ph, c: ph.done(c), 'play': play_cmd,
                                 'record': lambda ph, c: ph.audio(c, tone(c['frames']))})
        self.assertFalse(res['ok'])
        self.assertEqual([x['step'] for x in res['steps'] if not x['ok']], ['play:offer_help'])
        self.assertEqual(res['steps'][-1]['step'], 'record')


if __name__ == '__main__':
    unittest.main()
