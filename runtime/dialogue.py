"""Local Korean speech and step-592 dialogue adapters. No model downloads or event loop."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from urllib.parse import urlsplit


# SHA-256 of the offline Korean Zipformer assets from the sherpa-onnx release.
ASR_ASSETS = {
    'encoder-epoch-99-avg-1.onnx': '61cf3748b57222b214d60dd6ff5bdd08b22c0700043cc76eeeb6799de5138a25',
    'decoder-epoch-99-avg-1.onnx': 'b486221625f4680659c21eaf0505c50e64a897583af4f9ca6f87dea762a33885',
    'joiner-epoch-99-avg-1.onnx': '5ca771cfe39f1f865651c610394e3ff7fbfc437d900efe30e2079b6c1c125aa0',
    'tokens.txt': '016bdf0965029263b7ad01b742366ee542ef0bef38261510e8176ff6f2e9e668',
}
GGUF = 'Fall-Agent-Qwen3.5-2B-stage3-Q4_K_M.gguf'
SYSTEM = '낙상 확인 장치의 관측 대화(history)를 읽고 마지막 발화에 근거해 JSON 객체 하나만 출력하세요. evidence는 관측 발화의 근거, call은 name과 arguments.reason, next_prompt는 후속 질문 경로입니다. 도움 요청은 raise_alert/help_requested, 오경보 확인은 close_event/false_alarm, 불명확하면 ask_checkin/unclear_reply를 사용하세요. ask_checkin의 경로는 clarify_status, repeat_last, offer_help 중 하나이고 그 밖에는 null입니다. 관측되지 않은 말을 추측하지 마세요.'
RATE = 16000
LISTEN_SECONDS = 5
ROUTES = ('clarify_status', 'repeat_last', 'offer_help')


class DialogueError(RuntimeError):
    """Unresolved adapter/model failure; never an actionable event."""


def verify_asr(directory):
    directory = Path(directory)
    for name, expected in ASR_ASSETS.items():
        digest = hashlib.sha256()
        try:
            with (directory / name).open('rb') as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b''):
                    digest.update(block)
        except OSError as exc:
            raise DialogueError(f'cannot read Korean Zipformer asset: {name}') from exc
        if digest.hexdigest() != expected:
            raise DialogueError(f'wrong Korean Zipformer asset: {name}')


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))


def make_prompt(history):
    if not isinstance(history, (list, tuple)) or not history:
        raise DialogueError('history must contain an observed turn')
    observed = []
    keys = ('sensor', 'device', 'transcript')
    for row in history[-2:]:
        if not isinstance(row, dict) or set(row) != set(keys):
            raise DialogueError('invalid observed turn fields')
        for key in keys:
            value = row[key]
            if (not isinstance(value, str) or len(value) > 1024 or '<|' in value or
                    (key != 'transcript' and not value.strip())):
                raise DialogueError('invalid observation')
        observed.append({key: row[key] for key in keys})
    user = compact({'history': observed})
    return (f'<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n\n</think>\n\n')


def parse_object(raw):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise DialogueError('duplicate JSON key')
        return result
    try:
        value = json.loads(raw, object_pairs_hook=unique)
    except (ValueError, RecursionError, TypeError):
        raise DialogueError('invalid JSON') from None
    if not isinstance(value, dict):
        raise DialogueError('expected JSON object')
    return value


def validate(decision):
    if (not isinstance(decision, dict) or set(decision) != {'evidence', 'call', 'next_prompt'} or
            not isinstance(decision['evidence'], str) or not decision['evidence'].strip()):
        raise DialogueError('invalid decision fields')
    call, route = decision['call'], decision['next_prompt']
    for name, reason in (('ask_checkin', 'unclear_reply'), ('close_event', 'false_alarm'),
                         ('raise_alert', 'help_requested')):
        if call == {'name': name, 'arguments': {'reason': reason}}:
            if (route in ROUTES if name == 'ask_checkin' else route is None):
                return decision
    raise DialogueError('invalid call, reason or follow-up route')


def alsa(tool, device, *args, data=None, timeout=10):
    cmd = [tool, '-q', *(['-D', device] if device else []), *args]
    try:
        return subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              check=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        raise DialogueError(f'{tool} failed or timed out') from None


class LocalDialogue:
    def __init__(self, *, pack, asr_dir, endpoint, mic=None, speaker=None):
        u = urlsplit(endpoint)
        if (u.scheme != 'http' or u.hostname not in ('localhost', '127.0.0.1', '::1') or
                u.username is not None or u.password is not None or u.query or u.fragment or
                u.path not in ('', '/')):
            raise ValueError('expected a loopback HTTP origin, without credentials or path')
        self.host = '::1' if u.hostname == '::1' else '127.0.0.1'
        self.port = 80 if u.port is None else u.port
        self.pack, self.asr_dir = Path(pack), Path(asr_dir).resolve()
        self.mic, self.speaker = mic, speaker
        self._asr = None
        self._last_question = None

    def _request(self, path, payload=None):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=90 if payload else 4)
        try:
            body = None if payload is None else compact(payload).encode()
            conn.request('GET' if body is None else 'POST', path, body,
                         {'Content-Type': 'application/json'})
            response = conn.getresponse()
            if response.status != 200:
                raise DialogueError(f'llama-server {path}: HTTP {response.status}')
            raw = response.read(131073)
            if len(raw) > 131072:
                raise DialogueError('oversized llama-server response')
            return parse_object(raw)
        except (OSError, http.client.HTTPException):
            raise DialogueError(f'llama-server {path} unavailable') from None
        finally:
            conn.close()

    def _check_server(self):
        if self._request('/health').get('status') != 'ok':
            raise DialogueError('llama-server not ready')
        path = self._request('/props').get('model_path')
        if not isinstance(path, str) or Path(path).name != GGUF:
            raise DialogueError('unexpected llama-server model')

    def _load_asr(self):
        if self._asr is None:
            verify_asr(self.asr_dir)
            from sherpa_onnx import OfflineRecognizer

            self._asr = OfflineRecognizer.from_transducer(
                encoder=str(self.asr_dir / 'encoder-epoch-99-avg-1.onnx'),
                decoder=str(self.asr_dir / 'decoder-epoch-99-avg-1.onnx'),
                joiner=str(self.asr_dir / 'joiner-epoch-99-avg-1.onnx'),
                tokens=str(self.asr_dir / 'tokens.txt'),
                num_threads=2,
                sample_rate=RATE,
                provider='cpu',
            )
        return self._asr

    def check(self):
        """Validate assets and open actual configured PCMs (brief silence; no dispatch)."""
        from device_audio import play
        for clip in play.CLIPS:
            play.play(clip, pack=self.pack, dry_run=True)
        self._check_server()
        self._load_asr()
        self._capture(1600)
        alsa('aplay', self.speaker, '-t', 'raw', '-f', 'S16_LE', '-r', str(RATE), '-c', '1',
             data=bytes(3200), timeout=4)

    def say(self, clip_id):
        from device_audio import play
        clip = play.resolve(clip_id, self._last_question)
        # Run the repository player synchronously with a deadline even for a stuck PCM.
        cmd = [sys.executable, play.__file__, clip, '--pack', str(self.pack)]
        if self.speaker:
            cmd += ['--device', self.speaker]
        try:
            with subprocess.Popen(cmd, start_new_session=True, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL) as player:
                try:
                    status = player.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(player.pid, signal.SIGKILL)  # include the player's aplay child
                    raise
                if status:
                    raise DialogueError('prompt playback failed')
        except (OSError, subprocess.SubprocessError):
            raise DialogueError('prompt playback failed or timed out') from None
        self._last_question = clip if clip in play.QUESTIONS else None

    def _capture(self, frames):
        data = alsa('arecord', self.mic, '-t', 'raw', '-f', 'S16_LE', '-r', str(RATE),
                    '-c', '1', '-s', str(frames), '-', timeout=frames / RATE + 4)
        if len(data) != frames * 2:
            raise DialogueError('incomplete microphone capture')
        return data

    def listen(self):
        return self.transcribe_pcm(self._capture(RATE * LISTEN_SECONDS))

    def transcribe_pcm(self, data):
        """Decode mono 16 kHz signed little-endian PCM in RAM, without writing audio."""
        import numpy as np
        if len(data) % 2 or len(data) > 2 * RATE * 30:
            raise DialogueError('invalid PCM length')
        samples = np.frombuffer(data, dtype='<i2').astype('float32') / 32768.0
        if not samples.size or np.sqrt(np.mean(samples ** 2)) <= 1e-4:
            return ''
        from . import micgate
        self.last_gate = micgate.check(samples)
        if not self.last_gate['ok']:
            return ''           # quieter than the input threshold: treat as no answer, never let the ASR invent a word
        recognizer = self._load_asr()
        stream = recognizer.create_stream()
        stream.accept_waveform(RATE, samples)
        recognizer.decode_stream(stream)
        return stream.result.text.strip()

    def decide(self, history):
        prompt = make_prompt(history)
        self._check_server()  # check before disclosing observations, even without check()
        reply = self._request('/completion', {'prompt': prompt, 'temperature': 0, 'seed': 42,
                                              'n_predict': 160, 'repeat_penalty': 1.0,
                                              'stream': False, 'cache_prompt': False})
        if (reply.get('stopped_limit') or reply.get('truncated') or
                reply.get('stop_type') == 'limit' or not isinstance(reply.get('content'), str)):
            raise DialogueError('incomplete llama-server completion')
        decision = validate(parse_object(reply['content']))
        if not history[-1]['transcript'].strip() and decision['call']['name'] != 'ask_checkin':
            raise DialogueError('terminal decision on silence')
        return decision

    def notify(self, decision, *, no_response=False):
        backend = os.environ.get('FALL_AGENT_ALERT_BACKEND', 'discord')  # 'discord' (default) or 'telegram'
        if backend == 'telegram':
            from notifications.telegram_alert import notify_decision
        elif backend == 'discord':
            from notifications.discord_alert import notify_decision
        else:
            return 'invalid_config', None
        extra = {'no_response': True} if no_response else {}  # ordinary help alerts keep the original call shape
        return notify_decision(validate(decision), **extra)
