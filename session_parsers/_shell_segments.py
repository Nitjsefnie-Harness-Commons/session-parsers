"""Command segments, captures, redirects and the names and cwd a builtin changes, ported from claudit."""
import importlib
import importlib.util
import posixpath
import re
from pathlib import Path
from typing import cast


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
ShellWord = _words.ShellWord
is_operator, fold_fd, shell_tokens = _words.is_operator, _words.fold_fd, _words.shell_tokens

MAX_NESTED_GROUP_DEPTH = 32
DECLARATION_BUILTINS = frozenset({"export", "readonly", "local", "declare", "typeset"})
ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.S)
LEADS = frozenset({"if", "while", "until", "then", "do", "!", "{", "time", "elif", "else"})  # a command follows
_IMPLICIT_NAMES = {"read": ("REPLY",), "mapfile": ("MAPFILE",), "readarray": ("MAPFILE",),
                   "getopts": ("OPTARG", "OPTIND"), "unset": ()}
REASSIGNING = frozenset({*_IMPLICIT_NAMES, "let", "printf", "builtin", "command"})
CD_LIKE = frozenset({"cd", "pushd", "popd", "builtin", "command"})
_OPERATORS = frozenset({"|", "||", "&&", ";", "&", "|&"})
_NAME = re.compile(r"[A-Za-z_]\w*")
_EXPRESSION_NAME = re.compile(r"(?<!\w)[A-Za-z_]\w*")
_ARITHMETIC_ASSIGNMENT = re.compile(r"(?<![=!])=(?!=)|\+\+|--")
_REDIRECT = re.compile(r"([0-9]*)(>>?|<<<|<|>&|<&|>\||&>>?)")
_FD_TARGET = re.compile(r"[0-9]+|-")


def _plain_tests(tokens: list[str]) -> list[str]:
    """The tokens, each operator between `[[` and `]]` an ordinary word."""
    plain: list[str] = []
    depth = 0
    lead, inside = True, False
    for tok in tokens:
        if is_operator(tok):
            depth += (tok == "(") - (tok == ")" and depth > 0)
            if inside and depth == 0 and tok in _OPERATORS:
                tok = ShellWord(tok)
            else:
                lead = tok in _OPERATORS or tok == "{"
        elif inside:
            inside = tok != "]]" or getattr(tok, "quoted", False)
        else:
            unquoted = not getattr(tok, "quoted", False)
            inside = lead and depth == 0 and tok == "[[" and unquoted
            lead = lead and tok in LEADS and unquoted
        plain.append(tok)
    return plain


def segments(tokens: list[str], tests: bool = True) -> tuple[list[list[str]], list[str | None]]:
    """Command segments and the operator before each, a closing one appended.

    A `( … )` group, a capture's included, stays whole inside one segment. Of operators in a row the first counts.
    """
    found: list[list[str]] = []
    ops: list[str | None] = [None]
    current: list[str] = []
    depth = 0
    for tok in tokens:
        if is_operator(tok):
            if tok == "(":
                depth += 1
            elif tok == ")" and depth > 0:
                depth -= 1
            if tok in _OPERATORS and depth == 0:
                if tests and "[[" in current:
                    return segments(_plain_tests(tokens), False)
                if current:
                    found.append(current)
                    ops.append(tok)
                    current = []
                continue
        current.append(tok)
    if current:
        found.append(current)
    return found, ops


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


def expression_names(words: list[str]) -> list[str]:
    return _EXPRESSION_NAME.findall(" ".join(words))


def arithmetic_assigned_names(words: list[str]) -> list[str]:
    """The names a `$(( … ))` in `words` may assign."""
    texts: list[str] = []
    idx = 0
    while idx < len(words):
        word = words[idx]
        idx += 1
        if is_operator(word):
            continue
        if "$((" in word:
            texts.append(word.partition("$((")[2])
        if word.endswith("$") and idx < len(words) and words[idx] == "(" and getattr(words[idx], "double_paren", False):
            close = matching_paren(words, idx)
            end = len(words) if close is None else close - 1
            texts.append(" ".join(words[idx + 2:end]))
            idx = end + 1
    return [name for text in texts if _ARITHMETIC_ASSIGNMENT.search(text) for name in _EXPRESSION_NAME.findall(text)]


def _operand_name(word: str) -> str | None:
    if word.startswith("-"):
        word = word[1:].partition("a")[2] if word[1:2] != "-" else ""
    found = _NAME.match(word)
    return found[0] if found else None


def _behind_builtin(name: str, words: list[str]) -> tuple[str, int]:
    at = 0
    while name in ("builtin", "command"):
        while at < len(words) and words[at] in (("--", "-p") if name == "command" else ("--",)):
            at += 1
        name = posixpath.basename(words[at]) if at < len(words) and words[at][:1] != "-" else ""
        at += 1
    return name, at


def cd_operands(name: str, words: list[str]) -> list[str] | None:
    """The `cd` operands a cd-like builtin amounts to ([]: an unknown cwd), else None."""
    name, at = _behind_builtin(name, words)
    if name not in ("cd", "pushd", "popd") or at and words[at - 1] != name:
        return None  # `command /bin/cd` runs no builtin
    words = words[at:]
    if name == "pushd" and (len(words) == 1 and words[0][:1] not in "-+" or len(words) == 2 and words[0] == "--"):
        return words
    return words if name == "cd" else []


def reassigned_names(name: str, words: list[str]) -> list[str]:
    name, at = _behind_builtin(name, words)
    if name not in REASSIGNING:
        return []
    words = words[at:]
    if name == "let":
        return expression_names(words)
    if name == "printf":
        if not words or not words[0].startswith("-v"):
            return []
        target = _operand_name(words[0][2:] or (words[1] if len(words) > 1 else ""))
        return [target] if target else []
    return [found for word in words if (found := _operand_name(word))] + list(_IMPLICIT_NAMES[name])
