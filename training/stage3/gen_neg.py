"""Stage 3 data: negated / corrected replies the utts set lacks (teacher gpt-oss-20b, same job() as gen_utts)."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_utts as G

G.CUES = {
    ('ask', 'help'): [
        "'괜찮으세요?'라는 질문에 괜찮지 않다고 짧게 부정하는 대답",
        "'괜찮지 않아요', '안 좋아요'처럼 상태가 좋지 않다고 말함",
        "처음에 괜찮다고 했다가 바로 '아니, 안 괜찮아'처럼 정정함",
        "아프거나 다쳤다며 괜찮지 않다고 말함",
        "괜찮지 않다는 같은 대답을 두세 번 반복함"],
    ('ask', 'safe'): [
        "'안 아파요', '안 다쳤어요'처럼 부정형으로 괜찮다고 함",
        "'걱정 안 하셔도 돼요', '아무렇지도 않아요'처럼 부정형으로 안심시킴",
        "'아니요, 안 넘어졌어요'처럼 넘어지지 않았다고 부정함"],
}
SHORT = "'괜찮으세요?'에 한두 단어로 아주 짧게 '안 괜찮아', '안 괜찮아요'라고만 답하거나 그 말을 두세 번 반복함"
G.EX = {SHORT: '안 괜찮아 / 안 괜찮아요 / 안 괜찮아, 안 괜찮아',
    G.CUES[('ask', 'help')][0]: '안 괜찮은데요 / 하나도 안 괜찮아 / 아뇨, 안 괜찮아',
    G.CUES[('ask', 'help')][1]: '괜찮지 않은 것 같아 / 상태가 안 좋아요 / 몸이 안 좋아',
    G.CUES[('ask', 'help')][2]: '괜찮… 아니 안 괜찮아요 / 네, 아니 사실 안 괜찮아',
    G.CUES[('ask', 'help')][3]: '다쳤어요, 안 괜찮아요 / 아파서 괜찮지 않아요',
    G.CUES[('ask', 'help')][4]: '안 괜찮다니까, 안 괜찮아 / 안 좋아요 안 좋아',
    G.CUES[('ask', 'safe')][0]: '저 하나도 안 아파요 / 안 다쳤으니까 괜찮아',
    G.CUES[('ask', 'safe')][1]: '걱정 안 하셔도 돼요 / 아무렇지도 않아요',
    G.CUES[('ask', 'safe')][2]: '아뇨, 안 넘어졌어요 / 넘어진 거 아니에요',
}
if len(sys.argv) > 3 and sys.argv[3] == 'short':
    G.CUES = {('ask', 'help'): [SHORT]}
_name = G.intent_name
G.intent_name = lambda i: ('괜찮지 않다고 말하거나 도움이 필요한 상태임 (위험, 즉시 알림 대상)' if i == 'help' else _name(i))

if __name__ == '__main__':
    G.main(int(sys.argv[1]), sys.argv[2])
