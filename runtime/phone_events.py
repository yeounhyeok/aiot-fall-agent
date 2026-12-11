"""Live view feed for the phone page: sensor link, fall score, physical signs, subtitles and errors.

`EventBus` is a plain in-memory ring that the run log (`RunLog.add_listener`) and `PhoneDialogue` publish into and the
phone page reads with a long poll (`GET /api/events?since=N`). Nothing here writes to disk or changes a decision: it only
mirrors what the detector and the dialogue already did.

Two things are shown for a fall, and they are kept apart on purpose:
  * the VERDICT is the CNN ensemble score `p` (>= 0.5 candidate, 0.35..0.5 caution, < 0.35 daily activity),
  * the SIGNS are physical readings computed here from the same 3 s window (peak acceleration, peak rotation, posture
    change, free-fall time). They explain what the sensor saw; they do not decide anything.
"""
import math
import secrets
import threading
import time
from collections import deque

WINDOW = 300                      # 3 s at 100 Hz, same as the detector
CANDIDATE, CAUTION = 0.5, 0.35    # same thresholds as WiredIMU (candidate / rearm_below)
TELE_EVERY = 10                   # one telemetry point per 10 samples = 10 Hz

# Signs: id, label, threshold. Values come from `features()`. Thresholds were set on the 42 recorded Nano 33 trials
# (walk, sit_down, jump, lie_down, fall_*): see test_phone_events.py. They are a reading aid, not a classifier.
IMPACT_G = 2.0
ROTATION_DPS = 200.0
POSTURE_DEG = 60.0
FREEFALL_MS = 150
HOLD_WINDOWS = 24                 # after a candidate, keep showing 'recent' for 6 s (24 windows x 0.25 s): the score drops once the impact leaves the 3 s window


def features(rows):
    """rows: iterable of (ax, ay, az, gx, gy, gz) in g and deg/s. Returns the readings of that window."""
    rows = list(rows)
    n = len(rows)
    if n < 100:
        return None
    a = [math.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2) for r in rows]
    w = [math.sqrt(r[3] ** 2 + r[4] ** 2 + r[5] ** 2) for r in rows]

    def mean3(lo, hi):
        k = hi - lo
        return [sum(r[i] for r in rows[lo:hi]) / k for i in range(3)]

    v0, v1 = mean3(0, 50), mean3(n - 50, n)
    n0 = math.sqrt(sum(x * x for x in v0)) or 1e-9
    n1 = math.sqrt(sum(x * x for x in v1)) or 1e-9
    cos = max(-1.0, min(1.0, sum(x * y for x, y in zip(v0, v1)) / (n0 * n1)))
    ma = sum(a) / n
    return {
        'a_peak': round(max(a), 2),
        'w_peak': round(max(w)),
        'tilt': round(math.degrees(math.acos(cos))),
        'freefall_ms': sum(1 for x in a if x < 0.4) * 10,
        'motion': round(math.sqrt(sum((x - ma) ** 2 for x in a) / n), 3),
    }


def signs(f):
    out = []
    if f['a_peak'] >= IMPACT_G:
        out.append({'id': 'impact', 'label': '충격', 'detail': f"최대 {f['a_peak']:.1f} g", 'level': 'warn'})
    if f['w_peak'] >= ROTATION_DPS:
        out.append({'id': 'rotation', 'label': '빠른 회전', 'detail': f"최대 {f['w_peak']} °/s", 'level': 'warn'})
    if f['tilt'] >= POSTURE_DEG:
        out.append({'id': 'posture', 'label': '자세 급변', 'detail': f"{f['tilt']}° 기울어짐", 'level': 'warn'})
    if f['freefall_ms'] >= FREEFALL_MS:
        out.append({'id': 'freefall', 'label': '자유낙하 구간', 'detail': f"{f['freefall_ms']} ms", 'level': 'info'})
    return out


def activity_hint(f):
    """Rough everyday-activity guess for windows the model scored below the candidate line. Reference only."""
    if f['freefall_ms'] >= FREEFALL_MS and f['tilt'] < 40:
        return '점프·착지'
    if f['tilt'] >= POSTURE_DEG and f['a_peak'] < IMPACT_G:
        return '천천히 눕기'
    if f['w_peak'] >= 120 and f['a_peak'] >= 1.5:
        return '앉기·일어서기'
    if f['motion'] >= 0.04:
        return '걷기·움직임'
    return '정지'


def level_of(p):
    return 'candidate' if p >= CANDIDATE else 'caution' if p >= CAUTION else 'normal'


class EventBus:
    """Thread-safe ring buffers + long poll. `since` is the last id the reader has seen."""

    def __init__(self, main_len=600, tele_len=1500):
        self.cv = threading.Condition()
        self.id = secrets.token_hex(4)       # changes when the run restarts: the page then drops its old cursor
        self.main = deque(maxlen=main_len)   # everything except telemetry: errors never scroll out behind it
        self.tele = deque(maxlen=tele_len)
        self.n = 0
        self.rows = deque(maxlen=WINDOW)
        self.count = 0
        self.hz_t = None
        self.hz_n = 0
        self.last_p = None
        self.win_n = 0
        self.hold_until = -1
        self.closed = False

    # -- publishing ------------------------------------------------------------------------------------------------
    def publish(self, kind, **data):
        with self.cv:
            self.n += 1
            ev = {'n': self.n, 'ts': round(time.time(), 3), 'k': kind, **data}
            (self.tele if kind in ('tele', 'hz') else self.main).append(ev)
            self.cv.notify_all()

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()

    def error(self, src, msg, level='error'):
        self.publish('error', src=src, msg=str(msg)[:200], level=level)

    # -- reading ---------------------------------------------------------------------------------------------------
    def get(self, since, wait=12.0):
        end = time.monotonic() + wait
        with self.cv:
            if since > self.n:     # cursor from a previous run of the program: answer at once so the page can resync
                return {'events': [], 'last': self.n, 'id': self.id}
            while True:
                out = [e for e in self.main if e['n'] > since] + [e for e in self.tele if e['n'] > since]
                if out or self.closed:
                    out.sort(key=lambda e: e['n'])
                    return {'events': out, 'last': self.n, 'id': self.id}
                left = end - time.monotonic()
                if left <= 0:
                    return {'events': [], 'last': self.n, 'id': self.id}
                self.cv.wait(left)

    # -- RunLog listeners ------------------------------------------------------------------------------------------
    def on_raw(self, now, seq, us, axes):
        self.rows.append(axes)
        self.count += 1
        self.hz_n += 1
        if self.hz_t is None:
            self.hz_t = now
        if self.count % TELE_EVERY == 0:
            a = math.sqrt(axes[0] ** 2 + axes[1] ** 2 + axes[2] ** 2)
            w = math.sqrt(axes[3] ** 2 + axes[4] ** 2 + axes[5] ** 2)
            self.publish('tele', a=round(a, 3), w=round(w, 1))
        if now - self.hz_t >= 1.0:
            self.publish('hz', hz=round(self.hz_n / (now - self.hz_t), 1), total=self.count)
            self.hz_t, self.hz_n = now, 0

    def on_event(self, rec):
        k = rec.get('kind')
        if k == 'window':
            f = features(self.rows)
            if f is None:
                return
            p = rec['p']
            lv = level_of(p)
            self.win_n += 1
            if p >= CANDIDATE:
                self.hold_until = self.win_n + HOLD_WINDOWS
            elif self.win_n <= self.hold_until:
                lv = 'recent'          # score fell back under the line, but a candidate was seen a moment ago
            self.last_p = p
            self.publish('score', p=round(p, 4), members=rec.get('members'), level=lv, feat=f, signs=signs(f),
                         hint=activity_hint(f) if lv == 'normal' else None)
        elif k == 'candidate':
            self.publish('candidate', p=rec.get('p'))
        elif k == 'transport_open':
            self.publish('ble', state='open', batch=rec.get('ble_batch'), source=rec.get('source'))
        elif k == 'ble_link_lost':
            self.publish('ble', state='lost', reconnects=rec.get('reconnects'))
            self.error('BLE', '센서 연결이 끊김. 다시 연결하는 중', 'warn')
        elif k == 'ble_link_restored':
            self.publish('ble', state='ok', reconnects=rec.get('reconnects'))
            self.error('BLE', '센서 연결이 복구됨', 'info')
        elif k == 'stream_reset':
            why = rec.get('reason')
            detail = {'discontinuity': '표본이 끊김(순번·간격 이상)', 'rate_drift': '수신 속도가 100 Hz에서 3% 넘게 벗어남',
                      'parse_error': '잘못된 프레임', 'ble_reconnect': 'BLE 재연결로 창을 다시 채움'}.get(why, str(why))
            self.error('센서', '3초 창 초기화: ' + detail, 'warn')
        elif k in ('parse_error', 'firmware_error', 'sensor_error', 'raw_stopped'):
            self.error('센서', f"{k}: {rec.get('line') or rec.get('error') or rec.get('why') or ''}")
        elif k == 'posture_gate':
            self.publish('posture', tilt=rec.get('tilt_deg'), threshold=rec.get('threshold_deg'), passed=bool(rec.get('passed')))
        elif k == 'dialogue_turn':
            dec = rec.get('decision') or {}
            call = (dec.get('call') or {}) if isinstance(dec, dict) else {}
            self.publish('turn', turn=rec.get('turn'), route=rec.get('route'), evidence=dec.get('evidence') if isinstance(dec, dict) else None,
                         call=call.get('name'), next_prompt=dec.get('next_prompt') if isinstance(dec, dict) else None,
                         observation=rec.get('observation'))
        elif k == 'controller':
            msg = str(rec.get('msg', ''))
            if msg == 'monitoring':
                self.publish('phase', phase='monitoring')
            elif msg == 'fall_candidate':
                self.publish('phase', phase='dialogue')
            elif msg.startswith('notification='):
                self.publish('alert', status=msg.split('=', 1)[1])
            elif msg == 'policy_unavailable':
                self.error('모델', '대화 모델 서버에서 답을 받지 못함 → 재질문으로 진행', 'warn')
            elif msg.startswith('rearmed after '):
                self.publish('result', result=msg[len('rearmed after '):])
            elif msg.startswith('no response'):
                self.publish('result', result='no_response_alert')
        elif k == 'end':
            self.publish('end', error=rec.get('error'))
            if rec.get('error'):
                self.error('실행', rec['error'])
