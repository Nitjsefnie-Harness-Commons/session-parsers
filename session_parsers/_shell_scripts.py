"""The heredoc bodies and inline Python scripts one shell command carries, ported from claudit."""
import importlib
import importlib.util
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
_python = _sibling("_shell_python")
ShellWord = _words.ShellWord
is_operator = _words.is_operator

PYTHON = re.compile(r"python(?:3(?:\.\d+)?)?")
_HEREDOC_OPEN = re.compile(r"(?<!<)<<(-?)\s*(?:'([^']*)'|\"([^\"]*)\"|([A-Za-z_][A-Za-z0-9_]*))")
_STDIN_CLOSE = re.compile(r"([0-9]*)<&")
_STDIN = re.compile(r"0*<\D*")


def split_heredocs(command: str) -> tuple[list[ShellWord], str]:
    """(each heredoc's body, the command without them and each opener closing stdin)."""
    lines = command.split("\n")
    bodies: list[ShellWord] = []
    leftover: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        openers = list(_HEREDOC_OPEN.finditer(line))
        leftover.append(_HEREDOC_OPEN.sub("<&-", line))
        i += 1
        for m in openers:
            tag = m.group(2) or m.group(3) or m.group(4) or ""
            body: list[str] = []
            while i < len(lines):
                cur = lines[i]
                i += 1
                if (cur.lstrip("\t") if m.group(1) == "-" else cur).strip() == tag:
                    break
                body.append(cur)
            bodies.append(ShellWord("\n".join(body), m.group(4) is None))
    return bodies, "\n".join(leftover)


def heredoc_bodies(bodies: list[ShellWord], text: str, tokens: list[ShellWord]) -> dict[int, ShellWord | list[ShellWord]]:
    """Each body by its opener's token id; {} if a `<&` of the command's own may shift them."""
    markers = [id(tok) for tok, following in zip(tokens, tokens[1:])
               if is_operator(tok) and following == "-" and (close := _STDIN_CLOSE.fullmatch(tok)) and _words.fold_fd(close[1]) in ("", "0")]
    return dict(zip(markers, bodies)) if len(markers) == len(bodies) == text.count("<&") else {}


def _paths(script: ShellWord) -> list[ShellWord]:
    """The script's paths; in one the shell expands, a path that holds an escaped dollar is left out."""
    found = _python.script_write_paths(script)
    if script.literal:
        return [ShellWord(path) for path in found]
    escaped = "$" if "\x00" in script.expansion else "\\$"  # a word's decoding drops the backslash
    return [ShellWord(path, False) for path in found if escaped not in path]


def script_writes(words: list[ShellWord], operands: list[ShellWord],
                  heredocs: dict[int, ShellWord | list[ShellWord]]) -> list[ShellWord]:
    if operands[:1] == ["-c"] and len(operands) > 1:
        return _paths(operands[1])
    if operands[:1] != ["-"]:
        return []
    stdin = [id(word) for word in words if is_operator(word) and _STDIN.fullmatch(word)]
    script = heredocs.get(stdin[-1], []) if stdin else []
    if isinstance(script, ShellWord):
        heredocs[stdin[-1]] = script = _paths(script)
    return script
