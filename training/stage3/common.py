"""Shared pieces for the retraining-data pipeline (runtime-format dialogue data).

Architecture is the existing v3 pipeline (dialogue-v3-10k-night01): a gpt-oss-20b
vLLM server on loopback, `chat()` for creation, the client's POLICY teacher,
a separate blind reviewer call, TTS -> ASR for transcripts, accept only when the
teacher agrees with the intended label.  What changes is the INPUT FORMAT, which is
built here by code from the real runtime (runtime/controller.py, runtime/imu.py).
"""
import sys, os, json, re, hashlib, random, http.client
from pathlib import Path as P

sys.path.insert(0, str(P(__file__).resolve().parent))
import client as c  # teacher POLICY, valid(), load()

PORT = int(os.environ.get('TEACHER_PORT', '18183'))
J = lambda x: json.dumps(x, ensure_ascii=False, separators=(',', ':'))
H = lambda x: hashlib.sha256(x.encode()).hexdigest()
norm = lambda x: re.sub('[^가-힣a-z0-9]', '', x.lower())

# runtime/controller.py QUESTIONS (verbatim)
QUESTIONS = {'initial_check': '괜찮으세요? 지금 상태를 말씀해 주세요.',
             'clarify_status': '잘 듣지 못했어요. 지금 괜찮으신가요?',
             'offer_help': '도움이 필요하신가요?'}

POOL = json.loads((P(__file__).parent / 'sensor_pool.json').read_text())


def snapshot_text(rng):
    """Same sentence runtime/imu.py snapshot() builds; numbers drawn from real Nano trials,
    independent of the label (the runtime text carries no recovery word)."""
    peak, gyro = rng.choice(POOL['post'] if rng.random() < .7 else POOL['all'])
    peak = max(0.0, peak + rng.uniform(-.015, .015))
    gyro = max(0.0, gyro * rng.uniform(.9, 1.1))
    return f'최근 0.5초 측정: 최대 가속도 크기 {peak:.2f} g, 평균 각속도 크기 {gyro:.1f} °/s.'


def chat(pol, msg, temp, seed, cap, port=PORT):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=240)
    try:
        conn.request('POST', '/v1/chat/completions', J(dict(
            model=c.MODEL, messages=[dict(role='developer', content=pol), dict(role='user', content=msg)],
            temperature=temp, top_p=.95, seed=seed, max_tokens=cap, reasoning_effort='low')).encode(),
            {'Content-Type': 'application/json'})
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError('loopback HTTP ' + str(res.status))
        ch = json.load(res)['choices'][0]
        s = (ch['message'].get('content') or '').strip()
        if ch['finish_reason'] != 'stop':
            return None
        if s.startswith('```') and s.endswith('```'):
            s = s[s.index('\n') + 1:-3].strip()
        try:
            return c.load(s)
        except ValueError:
            return None
    finally:
        conn.close()


def rd(path):
    return [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]


def wr(path, rows):
    tmp = str(path) + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(J(r) + '\n')
    os.replace(tmp, path)


LABELS = ('raise_alert', 'close_event', 'repeat_last', 'clarify_status', 'offer_help', 'exclude')


def review_label(pol, msg, seed, cap=400, port=PORT):
    """Blind reviewer: the model often returns loose pseudo-JSON, so take the first known label name."""
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=240)
    try:
        conn.request('POST', '/v1/chat/completions', J(dict(
            model=c.MODEL, messages=[dict(role='developer', content=pol), dict(role='user', content=msg)],
            temperature=0, seed=seed, max_tokens=cap, reasoning_effort='low')).encode(), {'Content-Type': 'application/json'})
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError('loopback HTTP ' + str(res.status))
        ch = json.load(res)['choices'][0]
        if ch['finish_reason'] != 'stop':
            return None
        m = re.search('|'.join(LABELS), ch['message'].get('content') or '')
        return m.group(0) if m else None
    finally:
        conn.close()
