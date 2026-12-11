import unittest
from runtime.controller import monitor, safety_net
from runtime.dialogue import DialogueError
from runtime.replay import Replay

CLOSE = lambda t: dict(evidence=t, call=dict(name='close_event', arguments=dict(reason='false_alarm')), next_prompt=None)


class Net(unittest.TestCase):
    def name(self, text):
        d, why = safety_net(CLOSE(text), text)
        return d['call']['name'], d['next_prompt'], why

    def test_negated_ok_is_an_alert(self):
        for t in ['안 괜찮아', '안 괜찮아요', '안 괜찮아 안 괜찮아', '괜찮지 않아요', '살려줘', '못 일어나겠어요', '다리가 안 움직여요']:
            self.assertEqual(self.name(t)[0], 'raise_alert', t)

    def test_risk_words_ask_again_instead_of_closing(self):
        for t in ['넘어졌어요', '허리가 아파서요', '119 안 불러도 돼요', '도와줄 필요 없어요']:
            self.assertEqual(self.name(t)[:2], ('ask_checkin', 'offer_help'), t)

    def test_short_question_back_repeats(self):
        self.assertEqual(self.name('네?')[:2], ('ask_checkin', 'repeat_last'))

    def test_plain_reassurance_still_closes(self):
        for t in ['괜찮아요', '네 괜찮아요', '앉은 거예요', '아무 일 없어요']:
            self.assertEqual(self.name(t), ('close_event', None, None), t)

    def test_never_touches_alert_or_ask(self):
        d = dict(evidence='괜찮아요', call=dict(name='raise_alert', arguments=dict(reason='help_requested')), next_prompt=None)
        self.assertIs(safety_net(d, '괜찮아요')[0], d)
        self.assertEqual(safety_net(None, '안 괜찮아'), (None, None))


class ModelSaysClose(Replay):
    def __init__(self, reply):
        super().__init__('x'); self.reply = reply
    def listen(self):
        self.turn += 1; return self.reply
    def decide(self, history):
        self.histories.append(list(history)); return CLOSE(history[-1]['transcript'])


class Flow(unittest.TestCase):
    def test_model_close_on_distress_becomes_alert(self):
        io = ModelSaysClose('안 괜찮아 안 괜찮아')
        out = monitor(io, io, one=True, log=lambda _: None, alerts=True)
        self.assertEqual((out, io.sent, io.questions), ('raise_alert', 1, ['initial_check', 'raise_alert']))

    def test_playback_failure_never_kills_monitoring_and_alerts(self):
        class Mute(Replay):
            def say(self, clip):
                self.questions.append(clip); raise DialogueError('phone did not complete play')
        io = Mute('help')
        out = monitor(io, io, one=True, log=lambda _: None, alerts=True)
        self.assertEqual((out, io.sent, io.no_response), ('device_error_alert', 1, True))
        self.assertEqual(io.questions, ['initial_check', 'initial_check'])  # one retry, then escalate

    def test_alert_clip_failure_still_returns_alert(self):
        class MuteAlert(Replay):
            def say(self, clip):
                self.questions.append(clip)
                if clip == 'raise_alert':
                    raise DialogueError('phone did not complete play')
        io = MuteAlert('help')
        self.assertEqual((monitor(io, io, one=True, log=lambda _: None, alerts=True), io.sent), ('raise_alert', 1))

    def test_listen_failure_counts_as_no_answer(self):
        class Deaf(Replay):
            def listen(self):
                raise DialogueError('phone record failed: mic timeout')
        io = Deaf('x')
        self.assertEqual(monitor(io, io, one=True, log=lambda _: None, alerts=True), 'no_response_alert')


    def test_sensor_drop_mid_dialogue_does_not_end_the_episode(self):
        from runtime.imu import SensorError
        class Dropped(Replay):
            def snapshot(self):
                if self.turn >= 1:
                    raise SensorError('no contiguous follow-up observation')
                return 's'
        io = Dropped('help')
        self.assertEqual((monitor(io, io, one=True, log=lambda _: None, alerts=True), io.sent), ('raise_alert', 1))
        self.assertTrue(all(h['sensor'] for hist in io.histories for h in hist))


if __name__ == '__main__':
    unittest.main()
