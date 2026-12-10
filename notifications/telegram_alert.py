"""Telegram output for one validated Fall Agent event; standard library only.

Same contract as discord_alert.notify_decision: returns (status, message_id), call once per confirmed event.
Configuration (environment only; never logged or printed):
  FALL_AGENT_TELEGRAM_BOT_TOKEN   bot token from @BotFather
  FALL_AGENT_TELEGRAM_CHAT_ID     numeric chat id (a private chat with the bot, or a group)
"""
import argparse
import http.client
import json
import os
import re
import sys

try:
    from .discord_alert import HELP, LIVE_TEXT, NO_RESPONSE_TEXT, TEST_TEXT
except ImportError:  # run as a plain script
    from discord_alert import HELP, LIVE_TEXT, NO_RESPONSE_TEXT, TEST_TEXT

HOST = 'api.telegram.org'


def notify_decision(decision, *, test=False, no_response=False):
    if not isinstance(decision, dict) or decision.get('call') != HELP or 'next_prompt' not in decision or decision['next_prompt'] is not None:
        return 'ignored', None
    token = os.environ.get('FALL_AGENT_TELEGRAM_BOT_TOKEN', '')
    chat = os.environ.get('FALL_AGENT_TELEGRAM_CHAT_ID', '')
    if not token or not chat:
        return 'not_configured', None
    if not re.fullmatch(r'[0-9]{5,}:[A-Za-z0-9_-]{20,}', token) or not re.fullmatch(r'-?[0-9]{3,}', chat):
        return 'invalid_config', None
    text = TEST_TEXT if test else NO_RESPONSE_TEXT if no_response else LIVE_TEXT
    conn = None
    try:
        conn = http.client.HTTPSConnection(HOST, timeout=4)
        payload = {'chat_id': int(chat), 'text': text, 'disable_notification': False, 'disable_web_page_preview': True}
        conn.request('POST', f'/bot{token}/sendMessage', json.dumps(payload).encode(),
                     {'Content-Type': 'application/json', 'User-Agent': 'AIoT-Fall-Agent/1.0'})
        response = conn.getresponse()
        if response.status != 200:
            return 'http_' + str(response.status), None
        body = json.loads(response.read(65536))
        msg = body.get('result') if isinstance(body, dict) and body.get('ok') is True else None
        if not isinstance(msg, dict) or not isinstance(msg.get('message_id'), int) or msg.get('text') != text:
            return 'unconfirmed', None
        return 'sent', str(msg['message_id'])
    except (ValueError, OSError, http.client.HTTPException):
        return 'unconfirmed', None  # never print the URL (it carries the token) or retry an ambiguous POST
    finally:
        if conn is not None:
            conn.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--test', action='store_true', help='send one visibly labelled test')
    mode.add_argument('--decision-stdin', action='store_true', help='consume one model decision as JSON')
    args = parser.parse_args()
    try:
        decision = {'call': HELP, 'next_prompt': None} if args.test else json.load(sys.stdin)
    except ValueError:
        parser.exit(2, 'invalid decision JSON\n')
    status, mid = notify_decision(decision, test=args.test)
    print(json.dumps({'status': status, 'message_id': mid}))
    sys.exit(0 if status in ('sent', 'ignored') else 1)
