"""The workloads perf_gate.py counts under callgrind.

--list names them; NAME --repeat K builds NAME's seeded transcript once, then
runs its command's --stats K times, each in a fresh directory, so --repeat 0
is what the gate subtracts. Each run raises unless the command exited 0 or
None and printed its statistics. Every transcript is synthetic, in the
record shapes the suites use.
"""
import argparse
import contextlib
import gc
import importlib
import io
import json
import random
import re
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SIZE = 256 * 1024
T0 = datetime(2026, 8, 1, tzinfo=timezone.utc)
WORDS = ('session', 'transcript', 'parser', 'model', 'project', 'reply', 'tool', 'result', 'file', 'line',
         'read', 'write', 'token', 'cache', 'turn', 'step', 'stats', 'shell', 'patch', 'error', 'list')


def _package(name):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return importlib.import_module(f'session_parsers.{name}')


def _text(rng):
    return ' '.join(rng.choice(WORDS) for _ in range(rng.randint(8, 40)))


def _iso(second):
    return (T0 + timedelta(seconds=second)).strftime('%Y-%m-%dT%H:%M:%S.000Z')


def _fixture(path, seed, head, turn):
    """JSONL of `head`, then `turn(rng, index)`'s records until at least SIZE bytes; the turn count."""
    rng = random.Random(seed)
    lines = [json.dumps(record, separators=(',', ':')) for record in head]
    total, turns = sum(len(line) + 1 for line in lines), 0
    while total < SIZE:
        for record in turn(rng, turns):
            lines.append(json.dumps(record, separators=(',', ':')))
            total += len(lines[-1]) + 1
        turns += 1
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    return turns


def _stats(command, module, fixture, calls):
    main = _package(module).main
    expected = re.compile(rf'^Tool calls: {calls}\b', re.M)

    def run(_tmp):
        saved, out, code = sys.argv, io.StringIO(), None
        sys.argv = [command, str(fixture), '--stats']
        try:
            with contextlib.redirect_stdout(out):
                code = main()
        except SystemExit as exit_:
            code = exit_.code
        finally:
            sys.argv = saved
        if code not in (0, None) or not expected.search(out.getvalue()):
            raise RuntimeError(f'{command} --stats exited {code!r} without a line matching {expected.pattern!r}')
    return run


def _claude_turn(rng, turn):
    second, user, asst = turn * 10, f'u{turn}', f'a{turn}'
    usage = {'input_tokens': rng.randint(1, 5000), 'output_tokens': rng.randint(1, 2000),
             'cache_creation_input_tokens': rng.randint(0, 3000), 'cache_read_input_tokens': rng.randint(0, 90000)}
    blocks = [{'type': 'text', 'text': _text(rng)},
              {'type': 'tool_use', 'id': f't{turn}', 'name': 'Bash', 'input': {'command': f'echo {_text(rng)}'}}]
    return [{'type': 'user', 'uuid': user, 'parentUuid': f'r{turn - 1}' if turn else None, 'timestamp': _iso(second),
             'message': {'role': 'user', 'content': _text(rng)}},
            {'type': 'assistant', 'uuid': asst, 'parentUuid': user, 'timestamp': _iso(second + 1), 'requestId': f'req-{asst}',
             'message': {'role': 'assistant', 'id': f'm{turn}', 'model': 'claude-x', 'content': blocks, 'usage': usage}},
            {'type': 'user', 'uuid': f'r{turn}', 'parentUuid': asst, 'timestamp': _iso(second + 2),
             'message': {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': f't{turn}', 'content': _text(rng)}]}}]


def _wire_turn(rng, turn):
    time, turn_id, call = 1_784_300_000_000 + turn * 10_000, f't{turn}', f'c{turn}'

    def loop(offset, event):
        return {'type': 'context.append_loop_event', 'time': time + offset, 'event': {'turnId': turn_id, **event}}
    return [{'type': 'turn.prompt', 'time': time, 'input': [{'type': 'text', 'text': _text(rng)}]},
            loop(1000, {'type': 'step.begin', 'step': 1}),
            loop(2000, {'type': 'content.part', 'part': {'type': 'text', 'text': _text(rng)}}),
            loop(3000, {'type': 'tool.call', 'name': 'Shell', 'toolCallId': call, 'args': {'command': f'echo {_text(rng)}'}}),
            loop(4000, {'type': 'tool.result', 'toolCallId': call, 'result': {'isError': turn % 7 == 0, 'output': _text(rng)}}),
            {'type': 'usage.record', 'time': time + 5000, 'model': 'k3',
             'usage': {'inputOther': rng.randint(1, 5000), 'output': rng.randint(1, 2000)}}]


def _codex_usage(rng):
    total = rng.randint(1000, 100000)
    return {'input_tokens': total, 'cached_input_tokens': total // 2, 'cache_write_input_tokens': 0,
            'output_tokens': rng.randint(1, 2000), 'reasoning_output_tokens': 0, 'total_tokens': total}


def _codex_turn(rng, turn):
    second, call = turn * 10, f'call_{turn}'
    info = {'total_token_usage': _codex_usage(rng), 'last_token_usage': _codex_usage(rng), 'model_context_window': 258400}
    return [{'timestamp': _iso(second), 'type': 'event_msg', 'payload': {'type': 'user_message', 'message': _text(rng)}},
            {'timestamp': _iso(second), 'type': 'turn_context', 'payload': {'turn_id': f't{turn}', 'model': 'gpt-5.6-sol', 'effort': 'xhigh'}},
            {'timestamp': _iso(second + 1), 'type': 'response_item',
             'payload': {'type': 'custom_tool_call', 'name': 'exec', 'call_id': call, 'input': f'tools.exec_command({{cmd:"ls {turn}"}})'}},
            {'timestamp': _iso(second + 2), 'type': 'response_item',
             'payload': {'type': 'custom_tool_call_output', 'call_id': call, 'output': [{'type': 'input_text', 'text': _text(rng)}]}},
            {'timestamp': _iso(second + 3), 'type': 'event_msg', 'payload': {'type': 'agent_message', 'message': _text(rng)}},
            {'timestamp': _iso(second + 3), 'type': 'event_msg', 'payload': {'type': 'token_count', 'info': info}}]


def _pi_turn(rng, turn):
    second, call = turn * 10, f'c{turn}'
    usage = {'input': rng.randint(1, 5000), 'output': rng.randint(1, 2000), 'cacheRead': rng.randint(0, 9000), 'cacheWrite': 0,
             'reasoning': 0, 'totalTokens': 0, 'cost': {'total': 0.01}}

    def assistant(offset, parts, stop):
        return {'type': 'message', 'timestamp': _iso(second + offset),
                'message': {'role': 'assistant', 'content': parts, 'model': 'anthropic/claude-x', 'provider': 'anthropic',
                            'stopReason': stop, 'usage': usage, 'responseId': f'resp-{turn}-{offset}'}}
    return [{'type': 'message', 'timestamp': _iso(second), 'message': {'role': 'user', 'content': _text(rng)}},
            assistant(1, [{'type': 'text', 'text': _text(rng)},
                          {'type': 'toolCall', 'id': call, 'name': 'bash', 'arguments': {'command': f'echo {_text(rng)}'}}], 'toolUse'),
            {'type': 'message', 'timestamp': _iso(second + 2),
             'message': {'role': 'toolResult', 'toolCallId': call, 'toolName': 'bash',
                         'content': [{'type': 'text', 'text': _text(rng)}], 'isError': False}},
            assistant(3, [{'type': 'text', 'text': _text(rng)}], 'stop')]


def session_stats(shared):
    fixture = shared / 'session.jsonl'
    return _stats('parse-session', 'parse_session', fixture, _fixture(fixture, 1, [], _claude_turn))


def wire_stats(shared):
    fixture = shared / 'wire.jsonl'
    head = [{'type': 'metadata', 'created_at': 1_784_300_000_000, 'protocol_version': '1.1'}]
    return _stats('parse-wire', 'parse_wire', fixture, _fixture(fixture, 2, head, _wire_turn))


def codex_stats(shared):
    fixture = shared / 'rollout-perf.jsonl'
    head = [{'timestamp': _iso(0), 'type': 'session_meta', 'payload': {'session_id': 'perf', 'cwd': '/work', 'cli_version': '0.146.0'}}]
    return _stats('parse-codex', 'parse_codex', fixture, _fixture(fixture, 3, head, _codex_turn))


def pi_stats(shared):
    fixture = shared / 'pi-session.jsonl'
    head = [{'type': 'session', 'timestamp': _iso(0), 'id': 'perf', 'cwd': '/work', 'version': '0.9.0'}]
    return _stats('parse-pi', 'parse_pi', fixture, _fixture(fixture, 4, head, _pi_turn))


WORKLOADS = {'session-stats': session_stats, 'wire-stats': wire_stats, 'codex-stats': codex_stats, 'pi-stats': pi_stats}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', nargs='?', choices=sorted(WORKLOADS))
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args(argv)
    if args.list:
        print('\n'.join(WORKLOADS))
        return 0
    if args.name is None or args.repeat < 0:
        parser.error('name a workload and a --repeat of 0 or more')
    root = Path(tempfile.mkdtemp(prefix='perf-'))
    try:
        (root / 'shared').mkdir()
        run = WORKLOADS[args.name](root / 'shared')
        gc.collect()  # so a collection the set-up owes never lands in a measured run
        for index in range(args.repeat):
            tmp = root / f'run-{index}'
            tmp.mkdir()
            run(tmp)
            shutil.rmtree(tmp)
    finally:
        shutil.rmtree(root)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
