"""Bounded single-event controller. Keep logs free of speech and sensor traces."""

QUESTIONS = {'initial_check': '괜찮으세요? 지금 상태를 말씀해 주세요.', 'clarify_status': '잘 듣지 못했어요. 지금 괜찮으신가요?', 'offer_help': '도움이 필요하신가요?'}

NO_RESPONSE = {'evidence': '무응답', 'call': {'name': 'raise_alert', 'arguments': {'reason': 'help_requested'}}, 'next_prompt': None}


def route(decision, transcript):
    # Actions are allowlisted, never executable names supplied by a model.
    if not isinstance(decision, dict) or set(decision) != {'evidence','call','next_prompt'}:
        return None
    ev, call, prompt = (decision[k] for k in ('evidence','call','next_prompt'))
    if not isinstance(ev, str) or not ev.strip() or ev not in transcript:
        return None
    for name, reason in [('raise_alert','help_requested'), ('close_event','false_alarm'), ('ask_checkin','unclear_reply')]:
        if call == {'name':name, 'arguments':{'reason':reason}}:
            if name == 'ask_checkin':
                return prompt if prompt in ('clarify_status','repeat_last','offer_help') else None
            return name if prompt is None else None
    return None


import re

DEVICE_ERRORS = (ValueError, RuntimeError, OSError)  # DialogueError is a RuntimeError; sensor faults are raised elsewhere
SENSOR_GAP = '최근 0.5초 측정: 센서 연결이 끊겨 값이 없습니다.'
SILENT_LIMIT = 2      # consecutive unanswered questions after a confirmed fall -> emergency (scenario D)
SOS_REPEAT = 3        # times the on-device 'help me' alarm is played after a no-response escalation
# Safety net over the language model: a close decision is never accepted when the reply itself says otherwise.
STRONG = re.compile(r'안괜찮|괜찮지않|괜찮지가않|안좋아|살려|못일어|못움직|안움직')
WEAK = re.compile(r'넘어졌|넘어짐|쓰러|아파|아프|다쳤|다친|어지러|도와|일일구|119|구급')


def safety_net(decision, text):
    """Return (decision, reason). Only ever turns a close_event into something more cautious."""
    if not isinstance(decision, dict) or decision.get('call', {}).get('name') != 'close_event':
        return decision, None
    t = re.sub(r'\s', '', text)
    if STRONG.search(t):
        return {'evidence': text, 'call': {'name': 'raise_alert', 'arguments': {'reason': 'help_requested'}}, 'next_prompt': None}, 'distress_phrase'
    if WEAK.search(t):
        return {'evidence': text, 'call': {'name': 'ask_checkin', 'arguments': {'reason': 'unclear_reply'}}, 'next_prompt': 'offer_help'}, 'risk_phrase'
    if t.endswith('?') and len(t) <= 5:
        return {'evidence': text, 'call': {'name': 'ask_checkin', 'arguments': {'reason': 'unclear_reply'}}, 'next_prompt': 'repeat_last'}, 'question_back'
    return decision, None


def _try(fn, what, log, trace):
    """Run a phone/speaker call; a device failure is logged and reported, never fatal to monitoring."""
    try:
        return True, fn()
    except DEVICE_ERRORS as exc:
        log(f'device_error {what}: {exc}')
        if trace:
            trace('device_error', what=what, error=str(exc)[:200])
        return False, None


def _alert(io, decision, *, alerts, log, no_response=False):
    if not alerts:
        log('notification=disabled')
        return
    try:
        status, _ = io.notify(decision, no_response=no_response) if no_response else io.notify(decision)
    except DEVICE_ERRORS:
        status = 'unconfirmed'
    log('notification='+status)


def check_event(sensor, io, *, max_turns=4, log=print, alerts=False, trace=None, silence_alert=True):
    """Return one outcome. An unresolved episode is never called a false alarm.

    silence_alert: SILENT_LIMIT consecutive unanswered questions after a fall candidate escalate as
    'no_response_alert' (alert + on-device alarm) instead of 'unresolved'.
    A phone/speaker failure never ends monitoring: if the device cannot ask, the episode escalates as 'device_error_alert'.
    """
    if not 1 <= max_turns <= 10:
        raise ValueError('max_turns outside 1..10')
    question, history, silent = 'initial_check', [], 0
    for turn in range(1, max_turns + 1):
        ok, _ = _try(lambda: io.say(question), 'say ' + question, log, trace)  # finish playback before the microphone
        if not ok:
            ok, _ = _try(lambda: io.say(question), 'say ' + question + ' (retry)', log, trace)
        if not ok:
            log('cannot ask: escalating')
            _alert(io, NO_RESPONSE, alerts=alerts, log=log, no_response=True)
            return 'device_error_alert'
        ok, text = _try(io.listen, 'listen', log, trace)
        text = (text or '').strip() if ok else ''
        silent = 0 if text else silent + 1
        try:
            observation = sensor.snapshot()  # fresh after this reply, not the triggering window
        except DEVICE_ERRORS as exc:
            # The sensor can drop mid-dialogue (BLE link lost after a hard fall). The person still gets asked and the
            # alert path still works; the transport reconnects or ends the run once this episode is over.
            observation = history[-1]['sensor'] if history else SENSOR_GAP
            log(f'sensor_gap: {exc}')
            if trace:
                trace('sensor_gap', error=str(exc)[:200])
        history.append({'sensor':observation,'device':QUESTIONS[question],'transcript':text})
        history = history[-2:]
        decision = None
        if text:
            try:
                decision = io.decide(history)
            except DEVICE_ERRORS:
                log('policy_unavailable')
            guarded, why = safety_net(decision, text)
            if why:
                log(f'safety_net {why}: close_event overridden')
                if trace:
                    trace('safety_override', reason=why, model=decision, used=guarded)
                decision = guarded
        action = route(decision,text) or 'clarify_status'
        log(f'turn={turn} route={action}')
        if trace:
            trace('dialogue_turn', turn=turn, question=question, device=QUESTIONS[question], transcript=text, observation=observation,
                  decision=decision, route=action)
        if action == 'raise_alert':
            # Speaker and alert are independent. Failed playback must not suppress the alert.
            _try(lambda: io.say(action), 'say raise_alert', log, trace)
            _alert(io, decision, alerts=alerts, log=log)
            return action
        if action == 'close_event':
            _try(lambda: io.say(action), 'say close_event', log, trace)
            return action
        if silence_alert and silent >= SILENT_LIMIT:
            break
        if action != 'repeat_last':
            question = action
    if silence_alert and silent >= SILENT_LIMIT:
        log(f'no response to {silent} questions in a row: escalating')
        _try(lambda: io.say('raise_alert'), 'say raise_alert', log, trace)
        _alert(io, NO_RESPONSE, alerts=alerts, log=log, no_response=True)
        for _ in range(SOS_REPEAT):
            ok, _ = _try(lambda: io.say('sos_alarm'), 'say sos_alarm', log, trace)
            if not ok:
                break
        return 'no_response_alert'
    log('unresolved: turn limit reached; no close or external dispatch')
    return 'unresolved'


def monitor(sensor, io, *, one=False, max_turns=4, alerts=False, log=print, trace=None, silence_alert=True, posture_deg=None):
    """posture_deg: if set and the sensor supports it, ask only when the body orientation changed by at least this many
    degrees after the impact (jumps/stumbles keep the posture). Unknown posture (missing samples) never suppresses."""
    while True:
        log('monitoring')
        sensor.wait_candidate()
        log('fall_candidate')
        if posture_deg is not None and hasattr(sensor, 'posture_change'):
            tilt = sensor.posture_change()
            if trace:
                trace('posture_gate', tilt_deg=None if tilt is None else round(tilt, 1), threshold_deg=posture_deg,
                      passed=tilt is None or tilt >= posture_deg)
            if tilt is not None and tilt < posture_deg:
                log(f'posture unchanged ({tilt:.0f} deg < {posture_deg:g}): no dialogue')
                sensor.rearm()
                log('rearmed after posture_reject')
                if one:
                    return 'posture_reject'
                continue
            log('posture changed (' + ('unknown' if tilt is None else f'{tilt:.0f} deg') + ')')
        result = check_event(sensor,io,max_turns=max_turns,alerts=alerts,log=log,trace=trace,silence_alert=silence_alert)
        sensor.rearm()  # do not open a second episode for the same sustained score
        log('rearmed after '+result)
        if one:
            return result
