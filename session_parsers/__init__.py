"""Transcript parsers for the agent harnesses the bundle installs.

Four formats, four modules, one wheel: `parse_session` reads Claude Code
session JSONL, `parse_wire` reads Kimi `wire.jsonl`, `parse_codex` reads
Codex rollout JSONL, and `parse_pi` reads Pi session JSONL. All share
`_wrong_types` and one CI. `parse_pi` skips `_session_pricing`; only
`parse_session` and `parse_wire` use `_session_edit_churn`.

Each module keeps its own `__version__`, and that is what its `--version`
prints: the four tools have independent histories and a caller pinning one of
them is not pinning the others. The `__version__` here is the DISTRIBUTION's,
and the only one setuptools reads.
"""

__version__ = "1.4.6"
