import unittest
from runtime.replay import Replay
from runtime.controller import monitor, route

class Flow(unittest.TestCase):
    def run_case(self, name, **kwargs):
        io = Replay(name)
        return io, monitor(io,io,one=True,log=lambda _:None,**kwargs)
    def test_help_repeat_and_fresh_observations(self):
        io,out = self.run_case('help', alerts=True)
        self.assertEqual(out,'raise_alert'); self.assertEqual(io.sent,1)
        self.assertEqual(io.questions,['initial_check','initial_check','raise_alert'])
        self.assertNotEqual(io.histories[-1][0]['sensor'], io.histories[-1][1]['sensor'])
    def test_no_alert_by_default(self): self.assertEqual(self.run_case('help')[0].sent,0)
    def test_clear(self):
        io,out=self.run_case('clear',alerts=True);self.assertEqual((out,io.sent),('close_event',0))
    def test_silence_escalates_by_default(self):
        io,out=self.run_case('silence',alerts=True)
        self.assertEqual((out,io.sent,io.no_response),('no_response_alert',1,True));self.assertFalse(io.histories)
        self.assertEqual(io.questions,['initial_check','clarify_status','raise_alert']+['sos_alarm']*3)
    def test_silence_without_alerts_flag_sends_nothing(self):
        io,out=self.run_case('silence');self.assertEqual((out,io.sent),('no_response_alert',0))
    def test_silence_alert_can_be_disabled(self):
        io,out=self.run_case('silence',alerts=True,silence_alert=False);self.assertEqual((out,io.sent,len(io.questions)),('unresolved',0,4))
    def test_one_spoken_reply_between_silences_is_not_an_emergency(self):
        class Mumble(Replay):
            def listen(self):
                self.turn += 1
                return '잘 못 들었어요.' if self.turn == 2 else ''
        io=Mumble('x');out=monitor(io,io,one=True,log=lambda _:None,alerts=True,max_turns=3)
        self.assertEqual((out,io.sent),('unresolved',0))
    def test_two_silences_in_a_row_after_speech_escalate(self):
        class Fade(Replay):
            def listen(self):
                self.turn += 1
                return '잘 못 들었어요.' if self.turn == 1 else ''
        io=Fade('x');out=monitor(io,io,one=True,log=lambda _:None,alerts=True)
        self.assertEqual((out,io.sent,io.no_response),('no_response_alert',1,True))
    def test_no_fabricated_evidence(self):
        io=Replay('help');d=io.decide([{'transcript':'도와주세요.'}]);self.assertIsNone(route(d,'다시요.'));self.assertIsNone(route({},'네'))


class NoResponseWording(unittest.TestCase):
    def test_discord_text_differs_and_is_sent_only_for_the_help_decision(self):
        import json, os
        from unittest.mock import patch, MagicMock
        from notifications import discord_alert as d
        sent = []
        class Conn:
            def __init__(self, *a, **k): pass
            def request(self, method, path, body, headers): sent.append(json.loads(body)['content'])
            def getresponse(self):
                r = MagicMock(); r.status = 200; r.read.return_value = json.dumps({'id': '123', 'content': sent[-1]}).encode(); return r
            def close(self): pass
        env = {'FALL_AGENT_DISCORD_WEBHOOK_URL': 'https://discord.com/api/webhooks/1/abc'}
        with patch.dict(os.environ, env), patch('http.client.HTTPSConnection', Conn):
            from runtime.controller import NO_RESPONSE
            self.assertEqual(d.notify_decision(NO_RESPONSE, no_response=True)[0], 'sent')
            self.assertEqual(d.notify_decision(NO_RESPONSE)[0], 'sent')
        self.assertEqual(sent, [d.NO_RESPONSE_TEXT, d.LIVE_TEXT])
        self.assertNotEqual(d.NO_RESPONSE_TEXT, d.LIVE_TEXT); self.assertIn('응답이 없습니다', d.NO_RESPONSE_TEXT)


if __name__ == '__main__':
    unittest.main()
