"""Phone browser as the speaker and microphone of the dialogue (stdlib only).

The Jetson runs a small HTTP server. The phone opens its page, taps one button (browser autoplay and microphone rules
need a user gesture) and long-polls for commands: play a prompt clip, record N frames, beep (self-test). Recorded
audio comes back as mono 16 kHz signed little-endian PCM and goes straight to the existing Whisper/policy path in
`LocalDialogue`; nothing is written to disk. TLS is terminated in front of this server (the homelab NPM): browsers only
allow microphone access on HTTPS pages.

Security: a random per-run token (header `X-Token`, never logged); the server refuses wildcard binds; clip names are
allow-listed. This is a demo link, not a public service: publish it only while demonstrating.
"""
import hmac
import json
import secrets
import subprocess
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .dialogue import DialogueError, LocalDialogue, RATE, LISTEN_SECONDS
from .controller import QUESTIONS
from .phone_events import EventBus

WEB = Path(__file__).with_name('phone_web')
POLL_SECONDS = 15        # long-poll length; must stay below the reverse proxy's read timeout (NPM default 60 s)
ALIVE_SECONDS = 25       # phone counts as connected this long after its last poll
MAX_PCM = RATE * 2 * 12  # largest upload accepted (12 s)
MAX_DONE = 512


class PhoneBridge:
    """One command in flight at a time, shared between the HTTP threads and the dialogue thread."""

    def __init__(self, token=None):
        self.token = token or secrets.token_urlsafe(18)
        self.cv = threading.Condition()
        self._gate = threading.Lock()
        self._cmd = None
        self._sent = False
        self._result = None
        self._seen = float('-inf')
        self._next = 0
        self._closed = False

    def authorized(self, given):
        return isinstance(given, str) and hmac.compare_digest(given.encode(), self.token.encode())

    def connected(self):
        return time.monotonic() - self._seen < ALIVE_SECONDS

    def wait_connected(self, timeout):
        with self.cv:
            return self.cv.wait_for(lambda: self._closed or self.connected(), timeout) and not self._closed

    def close(self):
        with self.cv:
            self._closed = True
            self.cv.notify_all()

    # --- HTTP side ---
    def poll(self):
        deadline = time.monotonic() + POLL_SECONDS
        with self.cv:
            self._seen = time.monotonic()
            self.cv.notify_all()
            while True:
                if self._cmd is not None and not self._sent:
                    self._sent = True
                    return dict(self._cmd)
                left = deadline - time.monotonic()
                if left <= 0 or self._closed:
                    return {'kind': 'idle'}
                self.cv.wait(left)

    def requeue(self, cid):
        """The poll response never reached the phone: hand the command out again."""
        with self.cv:
            if self._cmd is not None and self._cmd['id'] == cid and self._result is None:
                self._sent = False
                self.cv.notify_all()

    def complete(self, cid, payload):
        with self.cv:
            if self._cmd is None or self._cmd['id'] != cid or not self._sent or self._result is not None:
                return False
            self._result = payload
            self.cv.notify_all()
            return True

    # --- dialogue side ---
    def request(self, kind, *, wait, **fields):
        with self._gate:
            with self.cv:
                self._next += 1
                self._cmd = dict(fields, kind=kind, id=self._next)
                self._sent, self._result = False, None
                self.cv.notify_all()
                ok = self.cv.wait_for(lambda: self._result is not None or self._closed, wait)
                result, self._cmd = self._result, None
        if not ok or result is None:
            raise DialogueError(f'phone did not complete {kind}')
        if 'error' in result:
            raise DialogueError(f'phone {kind} failed: {result["error"]}')
        return result


def make_handler(bridge, clips_dir, clip_names, bus=None):
    web = {'/': ('index.html', 'text/html; charset=utf-8')}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        server_version = 'FallPhone'

        def log_message(self, format, *args):  # no access log: keeps run output free of tokens and timing
            pass

        def _send(self, code, body=b'', ctype='application/json', extra=None):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode())

        def _auth(self):
            if bridge.authorized(self.headers.get('X-Token')):
                return True
            self._json(401, {'error': 'unauthorized'})
            return False

        def _id(self, query):
            try:
                return int(parse_qs(query).get('id', [''])[0])
            except ValueError:
                return None

        def do_GET(self):
            u = urlsplit(self.path)
            try:
                if u.path in web:
                    name, ctype = web[u.path]
                    self._send(200, (WEB / name).read_bytes(), ctype,
                               {'Content-Security-Policy': "default-src 'self'; script-src 'self' 'unsafe-inline' blob:; "
                                                           "worker-src 'self' blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'"})
                elif u.path == '/healthz':
                    self._json(200, {'ok': True})
                elif u.path == '/api/poll':
                    if self._auth():
                        cmd = bridge.poll()
                        try:
                            self._json(200, cmd)
                        except OSError:
                            if 'id' in cmd:
                                bridge.requeue(cmd['id'])
                            raise
                elif u.path == '/api/events':
                    if self._auth():
                        if bus is None:
                            return self._json(404, {'error': 'no live view'})
                        q = parse_qs(u.query)
                        raw = q.get('since', ['now'])[0]
                        if raw == 'now':   # first call after (re)load: recent non-telemetry history, no backlog flood
                            with bus.cv:
                                recent = list(bus.main)[-40:]
                                self._json(200, {'events': recent, 'last': bus.n, 'id': bus.id})
                        else:
                            try:
                                since = int(raw)
                            except ValueError:
                                return self._json(400, {'error': 'bad since'})
                            self._json(200, bus.get(since, 12.0))
                elif u.path.startswith('/api/clip/'):
                    name = u.path[len('/api/clip/'):]
                    if self._auth():
                        if name not in clip_names:
                            self._json(404, {'error': 'unknown clip'})
                        else:
                            self._send(200, (Path(clips_dir) / (name + '.wav')).read_bytes(), 'audio/wav')
                else:
                    self._json(404, {'error': 'not found'})
            except (OSError, ConnectionError):
                self.close_connection = True

        def do_POST(self):
            u = urlsplit(self.path)
            try:
                if u.path not in ('/api/audio', '/api/done'):
                    return self._json(404, {'error': 'not found'})
                if not self._auth():
                    return
                try:
                    length = int(self.headers.get('Content-Length', '-1'))
                except ValueError:
                    length = -1
                limit = MAX_PCM if u.path == '/api/audio' else MAX_DONE
                if length < 0:
                    return self._json(411, {'error': 'length required'})
                if length > limit:
                    self.close_connection = True
                    return self._json(413, {'error': 'too large'})
                body = self.rfile.read(length)
                cid = self._id(u.query)
                if cid is None:
                    return self._json(400, {'error': 'bad id'})
                if u.path == '/api/audio':
                    payload = {'pcm': body}
                else:
                    try:
                        info = json.loads(body or b'{}')
                    except ValueError:
                        return self._json(400, {'error': 'bad json'})
                    err = info.get('error') if isinstance(info, dict) else None
                    payload = {'error': str(err)[:80]} if err else {'ok': True}
                ok = bridge.complete(cid, payload)
                self._json(200 if ok else 409, {'ok': ok})
            except (OSError, ConnectionError):
                self.close_connection = True

    return Handler


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # a phone that drops mid-request is routine, not a traceback
        import sys
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


def tailscale_ip():
    try:
        out = subprocess.run(['tailscale', 'ip', '-4'], capture_output=True, text=True, timeout=5, check=True).stdout.split()
    except (OSError, subprocess.SubprocessError):
        out = []
    if not out:
        raise DialogueError('cannot determine the tailnet address (tailscale ip -4); pass --phone-bind explicitly')
    return out[0]


def rms(pcm):
    mv = memoryview(pcm[:len(pcm) // 2 * 2]).cast('h')
    return (sum(s * s for s in mv) / len(mv)) ** .5 if len(mv) else 0.0


class PhoneDialogue(LocalDialogue):
    """LocalDialogue with the phone as speaker and microphone. ASR, policy model and alerts are unchanged."""
    slack = 20.0           # seconds on top of the expected duration before a phone command counts as failed
    connect_grace = 15.0   # a briefly disconnected phone (screen blink, network switch) may come back within this

    def __init__(self, *, pack, asr_dir, endpoint, bind, port=8790, token=None, public_url=None, connect_timeout=180):
        super().__init__(pack=pack, asr_dir=asr_dir, endpoint=endpoint)
        if bind in ('', '0.0.0.0', '::'):
            raise ValueError('refusing a wildcard bind; use the tailnet address (or loopback)')
        self.bind = tailscale_ip() if bind == 'auto' else bind
        self.phone_port, self.public_url, self.connect_timeout = port, public_url, connect_timeout  # NOT self.port: that is the LLM server's port
        self.bridge = PhoneBridge(token)
        self.bus = EventBus()
        self.server = self.thread = None

    def start(self):
        from device_audio import play
        if self.server:
            return
        handler = make_handler(self.bridge, self.pack, frozenset(play.CLIPS), self.bus)
        self.server = QuietServer((self.bind, self.phone_port), handler)
        self.phone_port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .2}, daemon=True)
        self.thread.start()

    def close(self):
        self.bridge.close()
        self.bus.close()
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.server = None

    def url(self):
        """Link for the phone. Contains the run token: print it to the operator's console only, never to logs."""
        base = (self.public_url or f'http://{self.bind}:{self.phone_port}').rstrip('/')
        return f'{base}/?t={self.bridge.token}'

    def _wait_phone(self, timeout):
        if not self.bridge.wait_connected(timeout):
            raise DialogueError('phone not connected')

    def check(self):
        """Assets, policy server, ASR, then the phone itself: it must connect, beep and return non-silent audio."""
        from device_audio import play
        if not self.server:
            raise DialogueError('call start() before check()')
        for clip in play.CLIPS:
            play.play(clip, pack=self.pack, dry_run=True)
        self._check_server()
        self._load_asr()
        self._wait_phone(self.connect_timeout)
        self.bridge.request('beep', wait=self.slack)
        if rms(self._capture(RATE)) == 0:
            raise DialogueError('phone microphone returned digital silence')

    def say(self, clip_id):
        from device_audio import play
        clip = play.resolve(clip_id, self._last_question)
        path = play.play(clip, pack=self.pack, dry_run=True)
        with wave.open(str(path), 'rb') as w:
            seconds = w.getnframes() / w.getframerate()
        self._wait_phone(self.connect_grace)
        self.bus.publish('say', clip=clip, text=self.subtitle(clip), seconds=round(seconds, 1))
        try:
            self.bridge.request('play', wait=seconds + self.slack, clip=clip)
        except DialogueError as exc:
            self.bus.error('음성 출력', exc)
            raise
        self._last_question = clip if clip in play.QUESTIONS else None

    def subtitle(self, clip):
        """Caption for a prompt clip. The WAV pack is recorded separately: if its wording differs, put the real text in
        <pack>/texts.json ({"initial_check": "..."}) and the page shows that instead of the defaults."""
        texts = dict(QUESTIONS, raise_alert='도움을 요청했어요. 곧 연락이 갈 거예요.', close_event='알겠습니다. 상황을 종료할게요.',
                     sos_alarm='도와주세요! 도와주세요! 사람이 쓰러졌어요!')
        try:
            import json as _json
            texts.update(_json.loads((Path(self.pack) / 'texts.json').read_text(encoding='utf-8')))
        except (OSError, ValueError):
            pass
        return texts.get(clip, clip)

    def listen(self):
        self.bus.publish('listen', seconds=LISTEN_SECONDS)
        try:
            pcm = self._capture(RATE * LISTEN_SECONDS)
            self.bus.publish('transcribing')
            text = self.transcribe_pcm(pcm)
        except DialogueError as exc:
            self.bus.error('음성 인식', exc)
            raise
        g = getattr(self, 'last_gate', None) or {}
        self.bus.publish('heard', text=text, empty=not text.strip(), level=round(rms(pcm)),
                         peak_level=g.get('level'), threshold=g.get('threshold'), loud_ms=g.get('loud_ms'))
        return text

    def _capture(self, frames):
        self._wait_phone(self.connect_grace)
        res = self.bridge.request('record', wait=frames / RATE + self.slack, frames=frames, rate=RATE)
        data = res.get('pcm', b'')
        if len(data) != frames * 2:
            raise DialogueError('incomplete microphone capture')
        return data


def peak(pcm):
    import array
    a = array.array('h'); a.frombytes(pcm)
    return max((abs(x) for x in a), default=0)


def run_check(io, seconds=3, log=print):
    """Phone-only I/O check, no sensor/ASR/model: beep, every clip in the pack, then one recording per prompt.

    Returns {'ok': bool, 'steps': [...]}. Digital silence fails the recording step; a quiet room is not an error
    (the operator is asked to speak or play a sound while it records).
    """
    from device_audio import play
    steps = []

    def step(name, fn):
        t = time.time()
        try:
            extra = fn() or {}
            steps.append({'step': name, 'ok': True, 'seconds': round(time.time() - t, 2), **extra})
        except DialogueError as exc:
            steps.append({'step': name, 'ok': False, 'seconds': round(time.time() - t, 2), 'error': str(exc)})
        log(' '.join(f'{k}={v}' for k, v in steps[-1].items()))
        return steps[-1]['ok']

    io._wait_phone(io.connect_timeout)
    log('phone connected')
    step('beep', lambda: io.bridge.request('beep', wait=io.slack) and None)
    for clip in play.CLIPS:
        step('play:' + clip, lambda c=clip: io.say(c))
    log(f'recording {seconds} s: speak now')

    def record():
        pcm = io._capture(RATE * seconds)
        level, top = rms(pcm), peak(pcm)
        if top == 0:
            raise DialogueError('phone microphone returned digital silence')
        return {'rms': round(level), 'peak': top}
    step('record', record)
    return {'ok': all(x['ok'] for x in steps), 'steps': steps}


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description='Check the phone browser as speaker+microphone (no sensor, no models)')
    p.add_argument('--pack', type=Path, default=Path(__file__).resolve().parents[1] / 'device_audio' / 'wav')
    p.add_argument('--bind', default='auto', help="address to serve on ('auto' = tailnet IPv4); wildcard is refused")
    p.add_argument('--port', type=int, default=8790)
    p.add_argument('--public-url', help='HTTPS origin of the reverse proxy, for the printed link')
    p.add_argument('--wait', type=int, default=300, help='seconds to wait for the phone')
    p.add_argument('--seconds', type=int, default=3, help='length of the recording step')
    args = p.parse_args(argv)
    try:
        io = PhoneDialogue(pack=args.pack, asr_dir='.', endpoint='http://127.0.0.1:0', bind=args.bind, port=args.port,
                           public_url=args.public_url, connect_timeout=args.wait)
        io.start()
    except (ValueError, OSError, DialogueError) as exc:
        p.error(f'phone server: {exc}')
    try:
        print(f'phone link (open on the phone, tap start): {io.url()}', flush=True)
        result = run_check(io, args.seconds, log=lambda m: print(m, flush=True))
        print('RESULT', 'OK' if result['ok'] else 'FAILED', flush=True)
        return 0 if result['ok'] else 1
    except DialogueError as exc:
        print('RESULT FAILED', exc, flush=True)
        return 1
    finally:
        io.close()


if __name__ == '__main__':
    raise SystemExit(main())
