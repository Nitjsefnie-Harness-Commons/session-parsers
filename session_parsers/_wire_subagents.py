"""parse_wire --subagents: kimi-cli's sub-agent events and Kimi Code's sub-agent calls."""
import re
from collections import defaultdict
from collections.abc import Callable

_TOOLS = ("Agent", "AgentSwarm")
_FIELD_RE = re.compile(r"^(task_id|status|actual_subagent_type): (\S+)$", re.MULTILINE)
_SWARM_RE = re.compile(r"<summary>(.+?)</summary>")
_ENDED_RE = re.compile(r'<notification id="task:([^":]+):(\w+)"')


def _outcome(call: dict, ended: dict[str, str]) -> tuple[str, str]:
    """(agent type, how the call ended); a background agent ends in a later notification."""
    asked = call["tool_input"].get("subagent_type") or "?"
    result = call.get("paired_result")
    if result is None:
        return asked, "no result"
    if result.get("is_error"):
        return asked, "error"
    fields = dict(_FIELD_RE.findall(result["detail"].partition("\n\n[summary]")[0]))
    swarm = _SWARM_RE.search(result["detail"]) if call["tool_name"] == "AgentSwarm" else None
    status = swarm[1] if swarm else fields.get("status", "completed")
    return fields.get("actual_subagent_type", asked), ended.get(fields.get("task_id", ""), status)


def _call_rows(calls: list[dict], events: list[dict], short_time: Callable[[float | str], str]) -> list[str]:
    ended = {m[1]: m[2] for e in events if e.get("origin") == "background_task" and (m := _ENDED_RE.match(e["detail"]))}
    rows = [f"Total sub-agent calls: {len(calls)}", ""]
    for call in calls:
        inp = call["tool_input"]
        title = inp.get("description") or inp.get("prompt") or inp.get("prompt_template") or "?"
        kind, outcome = _outcome(call, ended)
        rows.append(f"  L{call['line']:<4} [{short_time(call['ts'])}] {call['tool_name']}({title[:80].replace('\n', ' ')})  "
                    f"type={kind}  {outcome}")
    return [*rows, ""]


def compute(events: list[dict], short_time: Callable[[float | str], str]) -> str:
    """Sub-agent events by their parent call, after the sub-agent calls that have none."""
    lines = ["SUBAGENTS", "=" * 40]
    by_parent: dict[str, list[dict]] = defaultdict(list)
    for e in events:
        if e["type"] == "subagent_event":
            by_parent[e.get("parent_tool_call_id", "?")].append(e)
    calls = [e for e in events if e["type"] == "tool_call" and e["tool_name"] in _TOOLS and e["tool_call_id"] not in by_parent]
    if calls:
        lines.extend(_call_rows(calls, events, short_time))
    if not by_parent:
        return "\n".join(lines if calls else [*lines, "(no subagent events found)"])

    lines.append(f"Total subagent events: {sum(map(len, by_parent.values()))}")
    lines.append("")
    for parent_id, evs in sorted(by_parent.items()):
        lines.append(f"Parent tool_call_id: {parent_id}  ({len(evs)} events)")
        for e in evs:
            lines.append(
                f"  L{e['line']:<4} [{short_time(e['ts'])}] "
                f"agent={e.get('agent_id', '?')}  type={e.get('subagent_type', '?')}  "
                f"event={e.get('event', {}).get('type', '?')}"
            )
        lines.append("")
    return "\n".join(lines)
