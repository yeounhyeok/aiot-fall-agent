"""Per-run record of everything the detector saw and decided, for later model improvement.

logs/<YYYYmmdd-HHMMSS>/
  raw.csv       every accepted IMU sample (t,seq,us,ax,ay,az,gx,gy,gz; g and deg/s; lossless w.r.t. the sensor counts)
  events.jsonl  one JSON object per line: window scores (ensemble + each member), candidates, stream resets,
                parse/sensor errors, controller log lines and dialogue turns (incl. transcripts)
  meta.json     model variant, weight hashes, git commit, source, thresholds, final counts

Local files only (logs/ is git-ignored). Logging must never stop detection: the first I/O error turns it off.
"""
import argparse
import csv
import datetime as dt
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / 'logs'
MIN_FREE = 200 * 1024 ** 2  # stop writing raw samples below this much free disk; events keep going
FLUSH_ROWS = 50             # raw.csv is flushed at least every 0.5 s at 100 Hz


def _dispatch(listeners, *args):
    """Live view hooks (phone page). A listener must never be able to break detection or logging."""
    for fn in tuple(listeners):
        try:
            fn(*args)
        except Exception:
            pass


class _Null:
    """No-op sink so the detector code never has to test for 'logging disabled'."""
    def add_listener(self, bus): pass
    path = None
    def raw(self, *a, **k): pass
    def window(self, *a, **k): pass
    def event(self, *a, **k): pass
    def meta(self, **k): pass
    def close(self): pass


NULL = _Null()


class Live(_Null):
    """No files: only feeds listeners (phone page) when the run log is disabled with --no-log."""
    path = None

    def __init__(self):
        self.t0 = time.monotonic()
        self.listeners, self.raw_listeners = [], []

    def add_listener(self, bus):
        self.listeners.append(bus.on_event)
        self.raw_listeners.append(bus.on_raw)

    def event(self, kind, _now=None, **data):
        _dispatch(self.listeners, {'t': round((time.monotonic() if _now is None else _now) - self.t0, 3), 'kind': kind, **data})

    def raw(self, now, seq, us, axes):
        _dispatch(self.raw_listeners, now, seq, us, axes)

    def window(self, now, seq, us, p, members=None):
        self.event('window', now, seq=seq, us=us, p=float(p), members=None if members is None else [float(m) for m in members])

    def close(self, **final):
        self.event('end', **final)


def _git_commit():
    try:
        out = subprocess.run(['git', '-C', str(Path(__file__).resolve().parent), 'rev-parse', 'HEAD'],
                             capture_output=True, text=True, timeout=3)
        dirty = subprocess.run(['git', '-C', str(Path(__file__).resolve().parent), 'status', '--porcelain', '--', '.'],
                               capture_output=True, text=True, timeout=3).stdout.strip()
        return (out.stdout.strip() + ('+dirty' if dirty else '')) if out.returncode == 0 and out.stdout.strip() else 'unknown'
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


class RunLog:
    def __init__(self, root=DEFAULT_ROOT, *, argv=None):
        self.t0 = time.monotonic()
        self.lock = threading.Lock()
        self.listeners, self.raw_listeners = [], []
        self.dead = False
        self.closed = False
        self.rows = 0
        self.windows = 0
        self.raw_ok = True
        self.last_disk_check = 0.0
        self.started = dt.datetime.now().astimezone()
        base = Path(root)
        name = self.started.strftime('%Y%m%d-%H%M%S')
        self.path = base / name
        n = 1
        while self.path.exists():  # two runs in the same second
            self.path = base / f'{name}-{n}'
            n += 1
        self.path.mkdir(parents=True)
        self._events = open(self.path / 'events.jsonl', 'a', buffering=1, encoding='utf-8')
        self._raw = open(self.path / 'raw.csv', 'a', newline='', encoding='utf-8')
        self._csv = csv.writer(self._raw, lineterminator='\n')
        self._csv.writerow(['t', 'seq', 'us', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])
        self._meta = {'started': self.started.isoformat(timespec='milliseconds'), 'argv': list(argv if argv is not None else sys.argv),
                      'git': _git_commit(), 'raw_columns': 't = host monotonic seconds since start; us = sensor microsecond counter'}
        self._write_meta()
        self.event('start', path=str(self.path))

    # -- internals -------------------------------------------------------------------------------------------------
    def _fail(self, exc):
        if not self.dead:
            self.dead = True
            print(f'[runlog] logging disabled after I/O error: {exc!r} (detection continues)', file=sys.stderr, flush=True)

    def _write_meta(self):
        tmp = self.path / 'meta.json.tmp'
        tmp.write_text(json.dumps(self._meta, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        tmp.replace(self.path / 'meta.json')

    def _rel(self, now=None):
        return round((time.monotonic() if now is None else now) - self.t0, 3)

    # -- public API (all thread-safe, never raises) ----------------------------------------------------------------
    def add_listener(self, bus):
        """Mirror events and raw samples to a live view (`phone_events.EventBus`). Does not touch the files."""
        self.listeners.append(bus.on_event)
        self.raw_listeners.append(bus.on_raw)

    def meta(self, **kw):
        with self.lock:
            if self.dead:
                return
            try:
                self._meta.update(kw)
                self._write_meta()
            except Exception as exc:
                self._fail(exc)

    def event(self, kind, _now=None, **data):
        rec = {'t': self._rel(_now), 'wall': dt.datetime.now().astimezone().isoformat(timespec='milliseconds'), 'kind': kind, **data}
        _dispatch(self.listeners, rec)
        with self.lock:
            if self.dead:
                return
            try:
                self._events.write(json.dumps(rec, ensure_ascii=False, default=str) + '\n')
            except Exception as exc:
                self._fail(exc)

    def raw(self, now, seq, us, axes):
        _dispatch(self.raw_listeners, now, seq, us, axes)
        with self.lock:
            if self.dead or not self.raw_ok:
                return
            try:
                if now - self.last_disk_check > 60:
                    self.last_disk_check = now
                    if shutil.disk_usage(self.path).free < MIN_FREE:
                        self.raw_ok = False
                        self._events.write(json.dumps({'t': self._rel(now), 'kind': 'raw_stopped', 'why': 'low disk space'}) + '\n')
                        return
                self._csv.writerow([f'{now - self.t0:.4f}', seq, us] + [f'{a:.5f}' for a in axes[:3]] + [f'{a:.3f}' for a in axes[3:]])
                self.rows += 1
                if self.rows % FLUSH_ROWS == 0:
                    self._raw.flush()
            except Exception as exc:
                self._fail(exc)

    def window(self, now, seq, us, p, members=None):
        self.windows += 1
        self.event('window', now, seq=seq, us=us, p=float(f'{p:.6g}'),
                   members=None if members is None else [float(f'{m:.6g}') for m in members])

    def close(self, **final):
        with self.lock:
            if self.closed:
                return
        self.event('end', samples=self.rows, windows=self.windows, **final)
        with self.lock:
            try:
                self._meta.update(ended=dt.datetime.now().astimezone().isoformat(timespec='milliseconds'),
                                  duration_s=self._rel(), samples=self.rows, windows=self.windows)
                self._write_meta()
            except Exception as exc:
                self._fail(exc)
            self.closed = True
            for f in (self._raw, self._events):
                try:
                    f.close()
                except Exception:
                    pass


def summarize(path):
    """Quick sanity view of one run directory (no torch needed)."""
    path = Path(path)
    meta = json.loads((path / 'meta.json').read_text(encoding='utf-8'))
    kinds, ps, resets, cands = {}, [], {}, []
    for line in (path / 'events.jsonl').read_text(encoding='utf-8').splitlines():
        e = json.loads(line)
        kinds[e['kind']] = kinds.get(e['kind'], 0) + 1
        if e['kind'] == 'window':
            ps.append(e['p'])
        elif e['kind'] == 'stream_reset':
            resets[e.get('reason')] = resets.get(e.get('reason'), 0) + 1
        elif e['kind'] == 'candidate':
            cands.append((e['t'], e['p']))
    with open(path / 'raw.csv', encoding='utf-8') as f:
        n = sum(1 for _ in f) - 1
    dur = meta.get('duration_s')
    print(f'{path.name}: model={meta.get("model")} git={meta.get("git")} duration={dur}s')
    print(f'samples={n}' + (f' ({n / dur:.1f} Hz avg)' if dur else '') + f' windows={len(ps)}' + (f' p_max={max(ps):.4f}' if ps else ''))
    print('events:', dict(sorted(kinds.items())))
    print('stream resets:', resets or 'none', '| candidates:', cands or 'none')


def rescore(path, variant='ensemble', detector_dir=None):
    """Feed a run's raw.csv back through the same WindowStream with any model. Returns ({seq: logged p}, {seq: new p}).
    Windows after a corrupt serial line can differ (that line is not in raw.csv), so compare only common seqs."""
    from . import imu
    path = Path(path)
    logged = {}
    for line in (path / 'events.jsonl').read_text(encoding='utf-8').splitlines():
        e = json.loads(line)
        if e['kind'] == 'window':
            logged[e['seq']] = e['p']
    stream = imu.WindowStream(imu.Checkpoint(detector_dir or imu.DETECTOR, variant))
    new = {}
    with open(path / 'raw.csv', newline='', encoding='utf-8') as f:
        next(f)
        for r in csv.reader(f):
            p = stream.push((int(r[1]), int(r[2]), tuple(float(v) for v in r[3:9])))
            if p is not None:
                new[int(r[1])] = p
    return logged, new


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Run log tools')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('summarize').add_argument('path', type=Path)
    rs = sub.add_parser('rescore', help='re-score raw.csv with a model and compare with the logged scores')
    rs.add_argument('path', type=Path)
    rs.add_argument('--model', default='ensemble')
    a = ap.parse_args()
    if a.cmd == 'summarize':
        summarize(a.path)
    else:
        old, new = rescore(a.path, a.model)
        common = sorted(set(old) & set(new))
        diff = max((abs(old[k] - new[k]) for k in common), default=0.0)
        print(f'{a.model}: windows logged={len(old)} rescored={len(new)} common={len(common)} max|dp|={diff:.2e}')
        print(f'  >0.5: logged {sum(old[k] > .5 for k in common)} / rescored {sum(new[k] > .5 for k in common)}')
