import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from . import dialogue as d
from . import micgate

R = 16000


def tone(seconds, rms, amp_at=None):
    x = np.zeros(int(R * seconds), 'float32')
    return x


def clip(noise_rms=50, voice_rms=0, voice_ms=0, seed=3):
    rs = np.random.RandomState(seed)
    x = (rs.randn(R * 5) * noise_rms / 32768.0).astype('float32')
    n = int(R * voice_ms / 1000)
    if n:
        a = R * 2
        x[a:a + n] += (rs.randn(n) * voice_rms / 32768.0).astype('float32')
    return x


def pcm(x):
    return (np.clip(x, -1, 1) * 32767).astype('<i2').tobytes()


class Gate(unittest.TestCase):
    def test_quiet_room_is_below_threshold(self):
        r = micgate.check(clip(noise_rms=300))
        self.assertFalse(r['ok']); self.assertEqual(r['loud_ms'], 0)

    def test_voice_above_threshold_passes(self):
        r = micgate.check(clip(noise_rms=100, voice_rms=4000, voice_ms=600))
        self.assertTrue(r['ok']); self.assertGreaterEqual(r['loud_ms'], 500); self.assertGreaterEqual(r['level'], 3000)

    def test_a_click_shorter_than_the_minimum_is_ignored(self):
        self.assertFalse(micgate.check(clip(noise_rms=100, voice_rms=6000, voice_ms=60))['ok'])

    def test_threshold_is_adjustable_and_zero_means_off(self):
        x = clip(noise_rms=100, voice_rms=500, voice_ms=600)
        self.assertFalse(micgate.check(x)['ok'])
        with patch.dict(os.environ, {'FALL_MIC_THRESHOLD': '300'}):
            self.assertTrue(micgate.check(x)['ok'])
        with patch.dict(os.environ, {'FALL_MIC_THRESHOLD': '0'}):
            self.assertTrue(micgate.check(clip(noise_rms=5))['ok'])
        with patch.dict(os.environ, {'FALL_MIC_THRESHOLD': 'abc'}):
            self.assertFalse(micgate.check(clip(noise_rms=5))['ok'])   # bad value -> default, not a crash

    def test_edge_cases(self):
        self.assertFalse(micgate.check(np.zeros(R, 'float32'))['ok'])
        self.assertFalse(micgate.check(np.zeros(10, 'float32'))['ok'])


class Adapter(unittest.TestCase):
    def setUp(self):
        self.a = d.LocalDialogue(pack='.', asr_dir='.', endpoint='http://127.0.0.1:8080')
        self.rec = MagicMock(); self.rec.create_stream.return_value.result.text = ' 응 '

    def test_quiet_input_never_reaches_the_recognizer(self):
        with patch.object(self.a, '_load_asr', return_value=self.rec) as load:
            self.assertEqual(self.a.transcribe_pcm(pcm(clip(noise_rms=300))), '')
            load.assert_not_called()
        self.assertFalse(self.a.last_gate['ok'])

    def test_loud_enough_input_is_decoded(self):
        with patch.object(self.a, '_load_asr', return_value=self.rec):
            self.assertEqual(self.a.transcribe_pcm(pcm(clip(voice_rms=4000, voice_ms=800))), '응')

    def test_gate_off_behaves_like_before(self):
        with patch.dict(os.environ, {'FALL_MIC_THRESHOLD': '0'}), patch.object(self.a, '_load_asr', return_value=self.rec):
            self.assertEqual(self.a.transcribe_pcm(pcm(clip(noise_rms=300))), '응')


if __name__ == '__main__':
    unittest.main()
