import json
import os
import unittest
from unittest.mock import patch
from notifications import telegram_alert as api

TOKEN = '123456789:' + 'A' * 35
ENV = {'FALL_AGENT_TELEGRAM_BOT_TOKEN': TOKEN, 'FALL_AGENT_TELEGRAM_CHAT_ID': '1234567890'}
D = {'call': api.HELP, 'next_prompt': None, 'evidence': 'PRIVATE'}


class Alerts(unittest.TestCase):
    @patch('notifications.telegram_alert.http.client.HTTPSConnection')
    def test_gate(self, conn):
        for obj in (None, {}, {'call': api.HELP}, {'call': api.HELP, 'next_prompt': 'offer_help'}, {'call': {'name': 'close_event'}, 'next_prompt': None}):
            self.assertEqual(api.notify_decision(obj), ('ignored', None))
        conn.assert_not_called()

    @patch.dict(os.environ, {'FALL_AGENT_TELEGRAM_BOT_TOKEN': '', 'FALL_AGENT_TELEGRAM_CHAT_ID': ''})
    def test_missing(self):
        self.assertEqual(api.notify_decision(D)[0], 'not_configured')

    @patch('notifications.telegram_alert.http.client.HTTPSConnection')
    def test_invalid_config_never_connects(self, conn):
        for env in ({'FALL_AGENT_TELEGRAM_BOT_TOKEN': 'x', 'FALL_AGENT_TELEGRAM_CHAT_ID': '1234567890'},
                    {'FALL_AGENT_TELEGRAM_BOT_TOKEN': TOKEN, 'FALL_AGENT_TELEGRAM_CHAT_ID': 'abc'}):
            with patch.dict(os.environ, env):
                self.assertEqual(api.notify_decision(D)[0], 'invalid_config')
        conn.assert_not_called()

    @patch.dict(os.environ, ENV)
    @patch('notifications.telegram_alert.http.client.HTTPSConnection')
    def test_transport(self, conn):
        c = conn.return_value; r = c.getresponse.return_value; r.status = 200
        for test, nr, text in ((True, False, api.TEST_TEXT), (False, False, api.LIVE_TEXT), (False, True, api.NO_RESPONSE_TEXT)):
            r.read.return_value = json.dumps({'ok': True, 'result': {'message_id': 77, 'text': text}}).encode()
            self.assertEqual(api.notify_decision(D, test=test, no_response=nr), ('sent', '77'))
            payload = json.loads(c.request.call_args.args[2])
            self.assertEqual(payload['text'], text); self.assertEqual(payload['chat_id'], 1234567890)
            self.assertIs(payload['disable_notification'], False); self.assertNotIn('PRIVATE', str(payload))
        r.read.return_value = json.dumps({'ok': True, 'result': {'message_id': 78, 'text': 'other'}}).encode()
        self.assertEqual(api.notify_decision(D), ('unconfirmed', None))
        r.status = 401; self.assertEqual(api.notify_decision(D), ('http_401', None))
        r.status = 200; c.request.side_effect = TimeoutError()
        n = c.request.call_count; self.assertEqual(api.notify_decision(D), ('unconfirmed', None))
        self.assertEqual(c.request.call_count, n + 1)  # ambiguous send is never retried

    @patch.dict(os.environ, ENV)
    @patch('notifications.telegram_alert.http.client.HTTPSConnection')
    def test_token_not_in_results(self, conn):
        conn.return_value.request.side_effect = OSError(TOKEN)
        self.assertNotIn(TOKEN, str(api.notify_decision(D)))


if __name__ == '__main__':
    unittest.main()
