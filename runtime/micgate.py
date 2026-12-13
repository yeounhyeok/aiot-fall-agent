"""Input-level threshold in front of the ASR: a reply is only decoded when the microphone clip contains sound at or above
a set level for long enough. Below it the clip counts as "no answer", so the recognizer cannot invent "응"/"음" from
room noise. No audio is stored; only the level numbers are reported (phone page, never speech).

Level unit: RMS of a 20 ms frame on the int16 scale (0..32767).
FALL_MIC_THRESHOLD  frame level that counts as sound (default 800; 0 turns the gate off)
FALL_MIC_MIN_MS     how long the sound must last in total (default 100)
"""
import os

import numpy as np

FRAME_MS = 20


def _env(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


def check(samples, rate=16000):
    """samples: float32 in [-1, 1]. Returns {'ok', 'level', 'loud_ms', 'threshold', 'min_ms'}; level = loudest frame."""
    threshold, min_ms = _env('FALL_MIC_THRESHOLD', 800), _env('FALL_MIC_MIN_MS', 100)
    frame = rate * FRAME_MS // 1000
    n = len(samples) // frame
    if n < 1:
        return {'ok': threshold <= 0, 'level': 0, 'loud_ms': 0, 'threshold': threshold, 'min_ms': min_ms}
    x = np.asarray(samples[:n * frame], dtype='float32').reshape(n, frame) * 32768.0
    r = np.sqrt(np.mean(x * x, axis=1))
    loud = int(np.count_nonzero(r >= threshold)) * FRAME_MS if threshold > 0 else n * FRAME_MS
    return {'ok': threshold <= 0 or loud >= min_ms, 'level': int(r.max()), 'loud_ms': int(loud),
            'threshold': int(threshold), 'min_ms': int(min_ms)}
