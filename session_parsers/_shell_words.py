"""Bounded shell words, brace lists, option parsing and command segments, ported from claudit.

Nothing is expanded or run: a word keeps its quote provenance so a caller can tell a literal path
from one built at runtime, and malformed or unsupported syntax yields no tokens rather than a guess.
"""
import re
from typing import cast

MAX_LITERAL_CHARS = 100_000
MAX_BRACE_WORDS = 256
MAX_BRACE_CHARS = 100_000
MAX_NESTED_GROUP_DEPTH = 32
NULL_SINKS = ("/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty")
DECLARATION_BUILTINS = frozenset({"export", "readonly", "local", "declare", "typeset"})
ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.S)
_OPERATORS = frozenset({"|", "||", "&&", ";", "&", "|&"})
_WORD = re.compile(r'''(?:'[^']*'|"(?:\\.|[^"\\])*"|\$\{[^}]*\}|\\[\s\S]|[^\s'"\\|;&<>()])+''')
_RUNTIME = re.compile(r'''\$|`|[*?\[]|^~''')
_PART = re.compile(r'''('[^']*'|"(?:\\.|[^"\\])*"|\\[\s\S]|[^'"\\]+)''')
_PROTECTED = re.compile(r'''(?:'[^']*'|"(?:\\.|[^"\\])*"|\\[\s\S])''')
_QUOTING = re.compile(r'''['"\\\x00]''')
_RANGE = re.compile(r"(?:-?[0-9]+\.\.-?[0-9]+|[a-zA-Z]\.\.[a-zA-Z])(?:\.\.-?[0-9]+)?")
_REDIRECT = re.compile(r"([0-9]*)(>>?|<|>&|<&|>\||&>>?)")
_FD_TARGET = re.compile(r"[0-9]+|-")


class ShellWord(str):
    literal: bool
    operator: bool
    expansion: str
    unquoted_expansion: bool
    double_paren: bool
    brace_unknown: bool
    brace_raw: str | None

    def __new__(cls, value: str, literal: bool = True, operator: bool = False) -> "ShellWord":
        word = super().__new__(cls, value)
        word.literal = literal
        word.operator = operator
        word.expansion = value
        word.unquoted_expansion = False
        word.double_paren = False
        word.brace_unknown = False
        word.brace_raw = None
        return word


def is_operator(word: str) -> bool:
    return getattr(word, "operator", False)


def _decode_word(raw: str) -> ShellWord:
    if not _QUOTING.search(raw):
        word = ShellWord(raw, not _RUNTIME.search(raw))
        word.unquoted_expansion = "$" in raw or "`" in raw
        return word
    parts: list[str] = []
    literal = True
    unquoted_expansion = False
    for match in _PART.finditer(raw):
        part = match.group()
        if part.startswith("'"):
            parts.append(part[1:-1].replace("$", "\x00"))
        elif part.startswith('"'):
            value = re.sub(r'\\([$`"\\\n])', lambda m: "\x00" if m[1] == "$" else ("" if m[1] == "\n" else m[1]), part[1:-1])
            literal &= not re.search(r"[$`]", value)
            parts.append(value)
        elif part.startswith("\\"):
            parts.append("\x00" if part[1:] == "$" else ("" if part[1:] == "\n" else part[1:]))
        else:
            literal &= not _RUNTIME.search(part)
            unquoted_expansion |= bool(re.search(r"[$`]", part))
            parts.append(part)
    expansion = "".join(parts)
    word = ShellWord(expansion.replace("\x00", "$"), literal)
    word.expansion = expansion
    word.unquoted_expansion = unquoted_expansion
    return word


def _brace_choices(raw: str) -> list[tuple[int, int, list[int]]]:
    syntax = _PROTECTED.sub(lambda match: "_" * len(match[0]), raw)
    opens: list[tuple[int, list[int]]] = []
    choices: list[tuple[int, int, list[int]]] = []
    for idx, char in enumerate(syntax):
        if char == "{":
            opens.append((idx, []))
        elif char == "," and opens:
            opens[-1][1].append(idx)
        elif char == "}" and opens:
            start, commas = opens.pop()
            if commas or _RANGE.fullmatch(syntax, start + 1, idx):
                choices.append((start, idx, commas))
    return sorted(choices, key=lambda choice: choice[0])


def brace_words(raw: str) -> list[str] | None:
    """Finite comma lists expanded in shell order; None for a range, a runtime body or past the limits."""
    pending = [raw]
    words: list[str] = []
    materialized = len(raw)
    while pending:
        word = pending.pop()
        choices = _brace_choices(word)
        if not choices:
            words.append(word)
            continue
        start, end, commas = choices[0]
        if not commas or any(char in _PROTECTED.sub("", word[start:end]) for char in "$`*?["):
            return None
        bounds = [start, *commas, end]
        materialized += sum(len(word) - (end - start + 1) + right - left - 1 for left, right in zip(bounds, bounds[1:]))
        if len(words) + len(pending) + len(bounds) - 1 > MAX_BRACE_WORDS or materialized > MAX_BRACE_CHARS:
            return None
        pending.extend(reversed([word[:start] + word[left + 1:right] + word[end + 1:] for left, right in zip(bounds, bounds[1:])]))
    return words


def _brace_expands(raw: str) -> bool:
    if "{" not in raw:
        return False
    syntax = _PART.sub(lambda m: "_" if m[0][0] in "'\"\\" else m[0], raw)
    opens: list[tuple[int, bool]] = []
    for idx, char in enumerate(syntax):
        if char == "{":
            opens.append((idx, False))
        elif char == "," and opens:
            opens[-1] = (opens[-1][0], True)
        elif char == "}" and opens:
            start, comma = opens.pop()
            if comma or _RANGE.fullmatch(syntax, start + 1, idx):
                return True
    return False


def brace_tokens(raw: str) -> list[ShellWord]:
    expanded = brace_words(raw)
    if expanded is None:
        unknown = ShellWord(raw, literal=False)
        unknown.brace_unknown = True
        unknown.expansion = "$"
        return [unknown]
    words = [_decode_word(word) for word in expanded]
    for word in words:
        word.brace_unknown = not word.literal
    return words


def shell_tokens(command: str, *, recover_braces: bool = False) -> list[ShellWord]:
    if "\x00" in command:
        return []
    tokens: list[ShellWord] = []
    idx = 0
    while idx < len(command):
        char = command[idx]
        if char in " \t\r":
            idx += 1
            continue
        if char == "#":
            end = command.find("\n", idx)
            idx = len(command) if end < 0 else end
            continue
        if char in "\n|;&<>()":
            end = idx + 1
            if command[idx:end + 2] == "&>>":
                end += 2
            elif command[idx:end + 1] in ("&&", "||", ">>", "<<", "|&", ">&", "<&", ">|", "&>"):
                end += 1
            operator = ";" if char == "\n" else command[idx:end]
            if char in "<>" and idx and command[idx - 1].isdigit() and tokens and tokens[-1].isdigit():
                operator = tokens.pop() + operator
            token = ShellWord(operator, operator=True)
            # `((` and `))` mark bash's arithmetic command; spaced apart they are real subshells
            token.double_paren = (token == "(" and end < len(command) and command[end] == "(") or (
                token == ")" and idx > 0 and command[idx - 1] == ")")
            tokens.append(token)
            idx = end
            continue
        match = _WORD.match(command, idx)
        if not match:
            return []
        raw = match.group()
        if _brace_expands(raw):
            if not recover_braces:
                return []
            word = _decode_word(raw)
            word.brace_raw = raw
            tokens.append(word)
        else:
            tokens.append(ShellWord(raw, operator=True) if raw in ("{", "}") else _decode_word(raw))
        idx = match.end()
    return tokens


def literal_path(word: str) -> bool:
    return bool(word and word != "-" and word not in NULL_SINKS and not is_operator(word)
                and getattr(word, "literal", not _RUNTIME.search(word)))


def file_sink(word: str) -> bool:
    return bool(word and word != "-" and word not in NULL_SINKS and not is_operator(word))


def fold_fd(fd: str) -> str:
    return fd and (fd.lstrip("0") or "0")


def _option_value(word: str, offset: int) -> ShellWord:
    value = ShellWord(word[offset:], getattr(word, "literal", True))
    value.expansion = getattr(word, "expansion", word)[offset:]
    value.unquoted_expansion = getattr(word, "unquoted_expansion", False)
    return value


def command_options(args: list[str], modes: dict[str, int]) -> tuple[list[tuple[str, str | None]], list[str]]:
    """(options, operands) by `modes` (0 flag, 1 required value, 2 attached optional value).

    An unknown option raises ValueError: the caller then names no operand rather than a guessed one.
    """
    if any(is_operator(word) for word in args):
        raise ValueError("shell operator is not a command operand")
    options: list[tuple[str, str | None]] = []
    operands: list[str] = []
    idx = 0
    try:
        while idx < len(args):
            word = args[idx]
            idx += 1
            if word == "--":
                operands.extend(args[idx:])
                break
            if not word.startswith("-") or word == "-":
                operands.append(word)
                continue
            flag = word.partition("=")[0]
            if word.startswith("--") or (len(flag) > 2 and flag in modes):
                flag, sep, _ = word.partition("=")
                if sep and modes[flag] == 0:
                    raise ValueError("flag does not take a value")
                parsed: list[tuple[str, str | None]] = [(flag, _option_value(word, len(flag) + 1) if sep else None)]
            else:
                parsed = []
                for offset, char in enumerate(word[1:], 2):
                    mode = modes["-" + char]
                    parsed.append(("-" + char, _option_value(word, offset) if mode else None))
                    if mode:
                        break
            for flag, value in parsed:
                if modes[flag] == 1 and not value:
                    value = args[idx]
                    idx += 1
                options.append((flag, value))
    except (KeyError, IndexError) as exc:
        raise ValueError("unknown option or missing option value") from exc
    return options, operands


def segments(tokens: list[ShellWord]) -> list[list[str]]:
    """Command segments; a `( … )` group, a capture's included, stays whole inside one segment."""
    found: list[list[str]] = []
    current: list[str] = []
    depth = 0
    for tok in tokens:
        if is_operator(tok):
            if tok == "(":
                depth += 1
            elif tok == ")" and depth > 0:
                depth -= 1
            if tok in _OPERATORS and depth == 0:
                if current:
                    found.append(current)
                current = []
                continue
        current.append(tok)
    if current:
        found.append(current)
    return found


def matching_paren(tokens: list[str], open_idx: int) -> int | None:
    depth = 0
    for idx in range(open_idx, len(tokens)):
        tok = tokens[idx]
        if is_operator(tok) and tok in ("(", ")"):
            depth += 1 if tok == "(" else -1
            if tok == ")" and depth == 0:
                return idx
    return None


def unmatched_close(expr: list[str]) -> bool:
    depth = 0
    for tok in expr:
        if is_operator(tok) and tok in ("(", ")"):
            if tok == ")" and depth == 0:
                return True
            depth += 1 if tok == "(" else -1
    return False


def _capture_close(value: str) -> int | None:
    depth = 1
    idx = 2
    while idx < len(value):
        ch = value[idx]
        if ch in '"`\\':
            return None
        if ch == "'":
            end = value.find("'", idx + 1)
            if end < 0:
                return None
            idx = end + 1
            continue
        if ch in "()":
            depth += 1 if ch == "(" else -1
            if depth == 0:
                return idx if idx == len(value) - 1 else None
        idx += 1
    return None


def capture_split(raw_segment: list[str]) -> tuple[list[str], list[ShellWord]] | None:
    """(prefix, inner tokens) of a segment that is one `NAME=$( … )` capture, quoted or not."""
    saw_builtin = False
    for idx, tok in enumerate(raw_segment):
        if is_operator(tok):
            return None
        if tok in DECLARATION_BUILTINS:
            saw_builtin = True
            continue
        if saw_builtin and tok.startswith("-"):
            continue
        m = ASSIGN.match(tok)
        if m is None:
            return None
        value = getattr(tok, "expansion", tok)[m.start(2):]
        nxt = raw_segment[idx + 1] if idx + 1 < len(raw_segment) else None
        if nxt is not None and is_operator(nxt) and nxt == "(" and value.endswith("$"):
            nxt2 = raw_segment[idx + 2] if idx + 2 < len(raw_segment) else None
            if nxt2 is None or not is_operator(nxt2) or nxt2 != "(":
                close = matching_paren(raw_segment, idx + 1)
                if close != len(raw_segment) - 1:
                    return None
                return raw_segment[:idx], cast("list[ShellWord]", raw_segment[idx + 2:close])
            continue  # `$((` opens arithmetic: the operator refusal above ends the scan
        if nxt is None and value.startswith("$(") and value[2:3] != "(":
            close = _capture_close(value)
            if close is not None:
                return raw_segment[:idx], shell_tokens(value[2:close], recover_braces=True)
    return None


def split_redirects(args: list[str]) -> tuple[list[str], list[str], list[str]]:
    """(operands, written files, stdin files) of one segment's words; an unsupported redirect raises ValueError."""
    operands: list[str] = []
    writes: list[str] = []
    inputs: list[str] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if not is_operator(tok):
            operands.append(tok)
            idx += 1
            continue
        match = _REDIRECT.fullmatch(tok)
        if not match or idx + 1 == len(args) or is_operator(args[idx + 1]):
            raise ValueError("unsupported or incomplete shell redirection")
        fd, operator = match.groups()
        if fd and operator in ("&>", "&>>"):
            raise ValueError("the stream redirects take no fd prefix")
        target = args[idx + 1]
        if operator in (">", ">>", ">|", "&>", "&>>"):
            writes.append(target)
        elif operator == ">&" and fold_fd(fd) in ("", "1") and not _FD_TARGET.fullmatch(target):
            writes.append(target)  # `>& file`: stdout and stderr to a file, `&>`'s twin
        elif operator == "<" and fold_fd(fd) in ("", "0"):
            inputs.append(target)
        elif operator in (">&", "<&") and not _FD_TARGET.fullmatch(target):
            raise ValueError("unsupported descriptor target")
        idx += 2
    return operands, writes, inputs
