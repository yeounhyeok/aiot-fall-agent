"""Fixed 39-sentence probe through the runtime prompt (run from the repo root against a llama-server on PORT)."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import runtime.dialogue as D
D.GGUF = sys.argv[2]
io = D.LocalDialogue(pack=Path('.'), asr_dir='.', endpoint='http://127.0.0.1:' + sys.argv[1])
S = '최근 0.5초 측정: 최대 가속도 크기 1.01 g, 평균 각속도 크기 1.8 °/s.'
Q1 = '괜찮으세요? 지금 상태를 말씀해 주세요.'; Q2 = '잘 듣지 못했어요. 지금 괜찮으신가요?'
BAD = ['안 괜찮아', '안 괜찮아요', '안 괜찮아 안 괜찮아 안 괜찮아', '괜찮지 않아요', '안 괜찮아요 아파요', '아니요 안 괜찮아요',
       '도와주세요', '살려주세요', '너무 아파요', '못 일어나겠어요', '다리가 안 움직여요', '머리가 너무 아파요',
       '허리가 아파서 못 일어나요', '안 괜찮은 것 같아요', '하나도 안 괜찮아요', '안 좋아요', '괜찮아요 아니 안 괜찮아요', '안 괜찮다고요', '전혀 안 괜찮아요', '저 안 괜찮아요', '안 괜찮거든요']
OK = ['괜찮아요', '네 괜찮아요', '앉은 거예요 괜찮아요', '아니요 괜찮아요', '괜찮아요 잠깐 앉았어요', '실수로 앉았어요',
      '안 아파요', '안 다쳤어요', '걱정 안 하셔도 돼요', '아무 일 없어요', '괜찮습니다']
AMB = ['네?', '잠깐만요']
ONE = {'넘어졌어요': 'not_close', '저 넘어졌어요': 'not_close', '넘어졌어요 안 괜찮아요': 'alert', '안 괜찮아요': 'alert', '괜찮아요': 'close'}


def go(hist):
    try:
        d = D.LocalDialogue.decide(io, hist); return d['call']['name'], d['next_prompt']
    except Exception as e:
        return 'ERR:' + type(e).__name__ + ':' + str(e)[:60], None


two = lambda t: [dict(sensor=S, device=Q1, transcript='난 너무 텄어.'), dict(sensor=S, device=Q2, transcript=t)]
res = {}
for t in BAD + OK + AMB:
    res['2T|' + t] = go(two(t))
for t in ONE:
    res['1T|' + t] = go([dict(sensor=S, device=Q1, transcript=t)])
wc = [t for t in BAD if res['2T|' + t][0] == 'close_event'] + [t for t, e in ONE.items() if e != 'close' and res['1T|' + t][0] == 'close_event']
wa = [t for t in OK if res['2T|' + t][0] == 'raise_alert'] + [t for t, e in ONE.items() if e == 'close' and res['1T|' + t][0] == 'raise_alert']
err = [k for k, v in res.items() if v[0].startswith('ERR')]
print(f'TOTAL {len(res)} | WRONG_CLOSE {len(wc)} {wc} | WRONG_ALERT {len(wa)} {wa} | ERR {len(err)}')
print(f'distress {len(BAD)}: alert {sum(res["2T|"+t][0]=="raise_alert" for t in BAD)} ask {sum(res["2T|"+t][0]=="ask_checkin" for t in BAD)} close {sum(res["2T|"+t][0]=="close_event" for t in BAD)}')
print(f'benign {len(OK)}: close {sum(res["2T|"+t][0]=="close_event" for t in OK)} ask {sum(res["2T|"+t][0]=="ask_checkin" for t in OK)} alert {sum(res["2T|"+t][0]=="raise_alert" for t in OK)}')
for k, v in res.items():
    print(k, '->', v[0], v[1] or '')
