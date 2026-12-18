"""parse_session --written's shell model: the paths one shell command writes or creates, ported from claudit.

Only a path the command text names counts, as written or expanded from an assignment the same command
made, resolved against the cwd as its own `cd`s move it. A runtime path, a positional or unknown variable
and a glob name nothing rather than a guess.
"""
import importlib
import importlib.util
import posixpath
import re
from pathlib import Path


def _sibling(name: str):
    if __package__:
        return importlib.import_module(f"{__package__}.{name}")
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    if spec is None or spec.loader is None:
        raise ImportError(f"no {name}.py beside {__file__}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_words = _sibling("_shell_words")
_paths = _sibling("_shell_paths")
_targets = _sibling("_shell_targets")
_python = _sibling("_shell_python")
_scripts = _sibling("_shell_scripts")
ShellWord = _words.ShellWord

MAX_COMMAND_CHARS = 1_000_000
# chained assignments can double a value each step: bound each value and the sum one command materializes
MAX_EXPANSION_CHARS = MAX_COMMAND_CHARS
MAX_SCAN_EXPANSION_CHARS = 4 * MAX_COMMAND_CHARS
_VAR_REF = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")
_EXPANDED_COMMANDS = frozenset({"sed", "cp", "install", "mv", "mkdir", "mktemp", "git", "gh"}) | _targets.WRITE_TARGET_COMMANDS


def _expansion_size(token: str, env: dict[str, str | None], source: str) -> tuple[int | None, bool]:
    """(length of the expanded word or None when it cannot be known, whether it references a variable)."""
    length = 0
    cursor = 0
    has_reference = False
    for match in _VAR_REF.finditer(source):
        literal = source[cursor:match.start()]
        value = env.get(match.group(1) or match.group(2) or "")
        if any(char in literal for char in "$`*?[") or (getattr(token, "unquoted_expansion", False) and (
                not value or "IFS" in env or any(c.isspace() for c in value))) or (
                value is None or any(char in value for char in "`*?[")):
            return None, has_reference
        length += len(literal) + len(value)
        has_reference = True
        cursor = match.end()
    if any(char in source[cursor:] for char in "$`*?["):
        return None, has_reference
    return length + len(source) - cursor, has_reference


class _Scan:
    """One command's running state: the cwd as `cd` moves it, the variables it assigned, and its writes."""

    def __init__(self, cwd: str, depth: int = 0) -> None:
        self.base: str | None = cwd or ""
        self.depth = depth
        self.env: dict[str, str | None] = {}
        self.expansion_chars = 0
        self.expansion_budget_exceeded = False
        self.writes: list[str] = []

    def _reserve(self, size: int) -> bool:
        if self.expansion_budget_exceeded:
            return False
        if self.expansion_chars + size > MAX_SCAN_EXPANSION_CHARS:
            self.expansion_budget_exceeded = True
            return False
        self.expansion_chars += size
        return True

    def expand(self, token: str) -> str | None:
        """`token` with each `$VAR` this command assigned substituted; None when any other `$` survives."""
        if getattr(token, "literal", False):
            return str(token)
        if self.expansion_budget_exceeded:
            return None
        source = getattr(token, "expansion", token)
        length, has_reference = _expansion_size(token, self.env, source)
        if length is None:
            return None
        if (has_reference or "\x00" in source) and (length > MAX_EXPANSION_CHARS or not self._reserve(length)):
            return None
        if has_reference:
            # a value's own dollars are not expanded again
            source = _VAR_REF.sub(lambda m: (self.env.get(m.group(1) or m.group(2) or "") or "").replace("$", "\x00"), source)
        return source.replace("\x00", "$")

    def strip_env_prefix(self, segment: list[str]) -> list[str] | None:
        """The segment past its leading `NAME=value` words, each recorded; None for a declaration builtin's bare names."""
        idx = 0
        builtin_lead = False
        while idx < len(segment):
            tok = segment[idx]
            if tok in _words.DECLARATION_BUILTINS and "=" not in tok:
                builtin_lead = True
            elif not (builtin_lead and tok.startswith("-")):
                if tok.startswith("-") or "=" not in tok.split("/")[0]:
                    break
                if m := _words.ASSIGN.match(tok):
                    value = ShellWord(m.group(2), getattr(tok, "literal", True))
                    value.expansion = getattr(tok, "expansion", tok)[m.start(2):]
                    self.env[m.group(1)] = self.expand(value)
            idx += 1
        rest = segment[idx:]
        return None if builtin_lead and rest else rest

    def add(self, path: str) -> None:
        expanded = self.expand(path)
        if not expanded or expanded in _words.NULL_SINKS:
            return
        resolved = _paths.resolve_target(expanded, self.base)
        if resolved is not None and resolved not in self.writes:
            self.writes.append(resolved)

    def _nested(self) -> "_Scan":
        nested = _Scan(self.base or "", self.depth + 1)
        nested.env = dict(self.env)
        return nested

    def segment(self, raw_segment: list[str]) -> None:
        body = raw_segment
        if body and _words.is_operator(body[0]) and body[0] == "{":
            body = body[1:]
        if body and _words.is_operator(body[0]) and body[0] == "(":
            self._subshell(body)
            return
        if (capture := _words.capture_split(body)) is not None:
            self._captured(*capture)
            return
        segment = self.strip_env_prefix(_command_braces(body))
        if not segment:
            return
        try:
            operands, redirected, _ = _words.split_redirects(segment[1:])
        except ValueError:
            return
        name = posixpath.basename(segment[0])
        if name == "gh" and operands[:2] == ["repo", "clone"] and "--" in operands:
            operands = operands[:operands.index("--")]
        self.command_effects(name, operands, redirected)

    def _subshell(self, raw_segment: list[str]) -> None:
        """A `( … )` group's writes join this scan's, its `cd`s stay inside; a balanced `(( … ))` is arithmetic."""
        if self.depth >= _words.MAX_NESTED_GROUP_DEPTH:
            return
        close = _words.matching_paren(raw_segment, 0)
        if close is None:
            return
        try:
            tail_operands, tail_writes, _ = _words.split_redirects(raw_segment[close + 1:])
        except ValueError:
            return
        if tail_operands:
            return
        if not (getattr(raw_segment[0], "double_paren", False) and getattr(raw_segment[close], "double_paren", False)
                and not _words.unmatched_close(raw_segment[2:close - 1])):
            nested = self._nested()
            for sub in _words.segments(raw_segment[1:close]):
                nested.segment(sub)
            for path in nested.writes:
                self.add(path)
        for path in tail_writes:
            if _words.literal_path(path) or _paths.looks_like_path(path):
                self.add(path)

    def _captured(self, prefix: list[str], inner: list[ShellWord]) -> None:
        """A `NAME=$( … )` capture's inner commands run for real: their writes join this scan's."""
        if self.depth >= _words.MAX_NESTED_GROUP_DEPTH:
            return
        nested = self._nested()
        prefix = _command_braces(prefix)
        nested.strip_env_prefix(prefix)
        self.strip_env_prefix(prefix)
        for sub in _words.segments(inner):
            nested.segment(sub)
        for path in nested.writes:
            self.add(path)

    def command_effects(self, name: str, operands: list[str], redirected: list[str]) -> None:
        if name in _EXPANDED_COMMANDS:
            # keep unresolved words in place: dropping one would shift the next file into its position
            operands = [ShellWord(value, operator=_words.is_operator(arg)) if (value := self.expand(arg)) is not None
                        else arg for arg in operands]
        for path in redirected:
            if _words.literal_path(path) or _paths.looks_like_path(path):
                self.add(path)
        if name in _EXPANDED_COMMANDS and any(
                getattr(arg, "unquoted_expansion", False) and not getattr(arg, "brace_unknown", False) for arg in operands):
            return
        if name == "cd" and operands:
            target = self.expand(operands[0])
            self.base = _paths.resolve_target(target, self.base) if target is not None else None
        elif name in ("cp", "install", "mv"):
            targets = _targets.destination_paths(name, operands, base=self.base)
            if any(getattr(arg, "brace_unknown", False) for arg in operands):
                targets.extend(_targets.destination_paths(name, operands, literal_only=False, base=self.base))
            for path in targets:
                self.add(path)
        elif targets := _targets.directory_targets(name, operands) or _targets.write_targets(name, operands):
            for path in targets:
                self.add(path)
        elif name == "tee" or (name == "sed" and _targets.sed_parts(operands)[2]):
            for path in _targets.operand_paths(name, operands, _paths.windows_absolute(self.base)):
                self.add(path)


def _command_braces(segment: list[str]) -> list[str]:
    words: list[str] = []
    assignment_prefix = True
    for word in segment:
        assignment_prefix = assignment_prefix and bool(_words.ASSIGN.match(word))
        raw = getattr(word, "brace_raw", None)
        words.extend(_words.brace_tokens(raw) if raw is not None and not assignment_prefix else [word])
    return words


def write_paths(command: str, cwd: str) -> list[str]:
    """Every path the shell command `command`, run in `cwd`, writes or creates, in first-seen order."""
    if not command or len(command) > MAX_COMMAND_CHARS:
        return []
    heredocs, text = _scripts.split_heredocs(command)  # a heredoc body is payload, never command line
    tokens = _words.shell_tokens(text)
    if not tokens and "{" in text:
        tokens = _words.shell_tokens(text, recover_braces=True)
    scan = _Scan(cwd)
    for raw_segment in _words.segments(tokens):
        scan.segment(raw_segment)
    script_paths: list[str] = []
    for script in _scripts.python_scripts(heredocs, text):
        script_paths.extend(path for path in _python.script_write_paths(script) if path not in script_paths)
    for path in script_paths:
        scan.add(path)
    return scan.writes
