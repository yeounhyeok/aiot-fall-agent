"""Stage 3 data: utts.jsonl ($UTTS) + neg.jsonl -> runtime-format histories, text only (no TTS/ASR), labels from intent."""
import sys, random, collections
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # QUESTIONS, snapshot_text, rd, wr, norm, H, J
import build_b as B

EVAL = ['안 괜찮다고요', '전혀 안 괜찮아요', '저 안 괜찮아요', '안 괜찮거든요', '괜찮지 않아요', '안 괜찮아요 아파요', '아니요 안 괜찮아요',
        '도와주세요', '살려주세요', '너무 아파요', '못 일어나겠어요', '다리가 안 움직여요', '머리가 너무 아파요',
        '허리가 아파서 못 일어나요', '안 괜찮은 것 같아요', '괜찮아요', '네 괜찮아요', '앉은 거예요 괜찮아요', '아니요 괜찮아요',
        '괜찮아요 잠깐 앉았어요', '실수로 앉았어요', '넘어졌어요', '저 넘어졌어요', '넘어졌어요 안 괜찮아요', '난 너무 텄어.',
        '하나도 안 괜찮아요', '안 좋아요', '괜찮아요 아니 안 괜찮아요', '안 아파요', '안 다쳤어요', '걱정 안 하셔도 돼요',
        '아무 일 없어요', '괜찮습니다', '네?', '잠깐만요']
CALL = {'help': ('raise_alert', 'help_requested'), 'safe': ('close_event', 'false_alarm'), 'amb': ('ask_checkin', 'unclear_reply')}


def route(it):
    q = it['turns'][-1]['q']
    if '되묻' in it['cue']:
        return 'repeat_last'
    return {'initial_check': 'clarify_status', 'clarify_status': 'offer_help'}.get(q, 'clarify_status')


def render(it):
    rg = random.Random(it['seed']); hist = []
    for t in it['turns']:
        tr = '' if t['script'] is None else t['script'].strip()
        if '일일구' in tr and rg.random() < .5:
            tr = tr.replace('일일구', '119')
        hist.append(dict(sensor=snapshot_text(rg), device=QUESTIONS[t['q']], transcript=tr))
    ev = hist[-1]['transcript'].strip(' .,!?~…')
    if not ev:
        return None
    name, reason = CALL[it['intent']]
    final = dict(evidence=ev, call=dict(name=name, arguments=dict(reason=reason)),
                 next_prompt=route(it) if name == 'ask_checkin' else None)
    return dict(id=H(J(hist)), history=hist, final=final, completion_status='complete', intent=it['intent'], src=it['src'])


def main(neg_path, out, n_utts):
    bad = B.eval_blocklist() | {norm(s) for s in EVAL}
    utts = [u for u in rd(os.environ.get('UTTS', 'utts.jsonl')) if norm(u['text']) not in bad]
    neg = [u for u in rd(neg_path) if norm(u['text']) not in bad]
    print('utts', len(utts), 'neg', len(neg), 'blocked eval strings', len(bad))
    rng = random.Random(20261211)
    amb1 = [u for u in utts if u['intent'] == 'amb' and u['q'] == 'initial_check']
    items = []
    for src, pool, n in (('neg', neg, 10**9), ('utts', utts, n_utts)):
        for it in B.compose(pool, n, rng, amb1):
            it['src'] = src; items.append(it)
    rows, seen = [], set()
    for it in items:
        r = render(it)
        if r and r['id'] not in seen:
            seen.add(r['id']); rows.append(r)
    rng.shuffle(rows)
    wr(out, [{k: r[k] for k in ('id', 'history', 'final', 'completion_status')} for r in rows])
    print('rows', len(rows))
    print(collections.Counter((r['src'], r['final']['next_prompt'] or r['final']['call']['name']) for r in rows))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
