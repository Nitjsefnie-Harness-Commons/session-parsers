"""Suite for parse_session.py on records that name a slash command or link a turn to its last assistant record."""
import _util

_PS = _util.load(_util.script("parse_session.py"))

TS = "2026-12-30T10:00:0{}.000Z"


def _user(uuid, parent, content, **fields):
    return {"type": "user", "uuid": uuid, "parentUuid": parent, "timestamp": TS.format(1),
            "message": {"role": "user", "content": content}, **fields}


def _system(uuid, parent, subtype, **fields):
    return {"type": "system", "subtype": subtype, "uuid": uuid, "parentUuid": parent, "timestamp": TS.format(2), **fields}


def test_slash_lists_a_command_recorded_as_a_user_message(tmp):
    _, meta = _util.linked_events(_PS, tmp, [
        _user("u1", None, "<command-name>/clear</command-name>\n<command-message>clear</command-message>\n<command-args></command-args>"),
        _user("u2", None, "<command-message>loop</command-message>\n<command-name>/loop</command-name>\n<command-args>5m</command-args>"),
        _user("u3", None, "what does <command-name>/compact</command-name> do?")])

    assert [line.split("] ")[1] for line in _PS.compute_slash(meta).splitlines()[2:]] == ["/clear", "/loop  args=5m"]


def test_turns_finds_a_turns_usage_past_the_records_after_its_last_assistant_message(tmp):
    events, meta = _util.linked_events(_PS, tmp, [
        {"type": "assistant", "uuid": "a1", "timestamp": TS.format(1), "requestId": "req_1", "message": {
            "role": "assistant", "id": "m1", "content": [{"type": "text", "text": "Done."}],
            "usage": {"input_tokens": 2, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 30, "output_tokens": 45}}},
        {"type": "attachment", "uuid": "h1", "parentUuid": "a1", "timestamp": TS.format(1), "attachment": {"type": "hook_success"}},
        _system("s1", "h1", "stop_hook_summary"),
        _user("i1", "s1", "<system-reminder>note</system-reminder>", isMeta=True),
        _system("d1", "i1", "turn_duration", durationMs=5000),
        # A turn no assistant record answered has no usage: the one before its prompt is another turn's.
        _user("u2", "d1", "go on"),
        _system("s2", "u2", "stop_hook_summary"),
        _system("d2", "s2", "turn_duration", durationMs=4000),
        _system("s3", "s4", "stop_hook_summary"), _system("s4", "s3", "stop_hook_summary"),  # a damaged chain
        _system("d3", "s3", "turn_duration", durationMs=3000)])

    rows = [line.split()[3:] for line in _PS.compute_turns(events, meta).splitlines()[-3:]]
    assert rows == [["5000", "0", "req_1", "1,032", "45"], ["4000", "0", "0", "0"], ["3000", "0", "0", "0"]]
