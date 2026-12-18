"""The heredoc bodies and inline Python scripts one shell command carries, ported from claudit."""
import re

_HEREDOC_OPEN = re.compile(r"<<(-?)\s*(?:'([^']*)'|\"([^\"]*)\"|([A-Za-z_][A-Za-z0-9_]*))")
_PYTHON_STDIN = re.compile(r"(?<![^\s|;&(/])python(?:3(?:\.\d+)?)?\s+-(?:\s|$)")
_PYTHON_CANDIDATE = re.compile(r"python(?:3(?:\.\d+)?)?\s+-c\s")
_SHLEX_SPECIAL = re.compile(r"[ \t\r\n'\"\\]")
# shlex's next state from each of: between words, word, 'quote, "quote, escape, escape in "quote
_SHLEX_ORDINARY = (1, 1, 2, 3, 1, 3)
_SHLEX_WHITESPACE = (0, 0, 2, 3, 1, 3)
_SHLEX_TRANSITIONS = {"'": (2, 2, 1, 3, 1, 3), '"': (3, 3, 2, 1, 1, 3), "\\": (4, 4, 2, 5, 1, 3)}
MAX_SCRIPT_SPAN_CHARS = 1_000_000


def split_heredocs(command: str) -> tuple[list[tuple[str, str]], str]:
    """((opener line, body) per heredoc, the command with every body cut out and each opener closing stdin)."""
    lines = command.split("\n")
    pairs: list[tuple[str, str]] = []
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
            pairs.append((_HEREDOC_OPEN.sub(" ", line), "\n".join(body)))
    return pairs, "\n".join(leftover)


def _largest_valid_start(text: str, position: int) -> int | None:
    if position == 0:
        return 0
    preceding = text[position - 1]
    if preceding.isspace() or preceding in "|;&(":
        return position - 1
    if preceding != "/":
        return None
    run_start = position - 1
    while run_start > 0 and not text[run_start - 1].isspace():
        run_start -= 1
    for index in range(position - 2, run_start - 1, -1):
        if text[index] in "|;&(":
            return index
    return run_start - 1 if run_start else 0


def _first_token(text: str, position: int, span_chars: int) -> str | None:
    """shlex's first posix token of the span, without its quadratic concatenation."""
    chars: list[str] = []
    state, started = 0, False
    for char in text[position:position + span_chars]:
        if state <= 1:
            if char in " \t\r\n":
                if state:
                    break
                continue
            started = True
            state = {"'": 2, '"': 3, "\\": 4}.get(char, 1)
            if state == 1:
                chars.append(char)
        elif state == 2:
            if char == "'":
                state = 1
            else:
                chars.append(char)
        elif state == 3:
            if char in '"\\':
                state = 1 if char == '"' else 5
            else:
                chars.append(char)
        elif state == 4:
            chars.append(char)
            state = 1
        else:
            chars.append(char if char in '"\\' else "\\" + char)
            state = 3
    return "".join(chars) if started else None


def _script_tokens(text: str, positions: list[int]) -> dict[int, str | None]:
    """Each position's first shlex token, None when its suffix would not lex; one backward pass keeps it linear."""
    specials = list(_SHLEX_SPECIAL.finditer(text, positions[0])) if positions else []
    cursor = len(text)
    raises: tuple[bool, ...] = (False, False, True, True, True, True)
    ends: tuple[int, ...] = (len(text),) * 6
    valid: dict[int, bool] = {}
    spans: dict[int, int] = {}

    def advance(transition: tuple[int, ...], blank: int | None = None) -> None:
        nonlocal raises, ends
        raises = tuple(raises[transition[state]] for state in range(6))
        ends = tuple(blank + 1 if state == 1 and blank is not None else ends[transition[state]] for state in range(6))

    for position in reversed(positions):
        while specials and specials[-1].start() >= position:
            special = specials.pop()
            if cursor > special.start() + 1:
                advance(_SHLEX_ORDINARY)
            if special.group() in _SHLEX_TRANSITIONS:
                advance(_SHLEX_TRANSITIONS[special.group()])
            else:
                advance(_SHLEX_WHITESPACE, special.start())
            cursor = special.start()
        if cursor > position:
            advance(_SHLEX_ORDINARY)
        valid[position], spans[position] = not raises[0], ends[0] - position
        cursor = position
    tokens: dict[int, str | None] = {}
    kept = 0
    for position in positions:
        token = None
        if valid[position] and kept + spans[position] <= MAX_SCRIPT_SPAN_CHARS:
            token = _first_token(text, position, spans[position])
            kept += spans[position] if token is not None else 0
        tokens[position] = token
    return tokens


def python_scripts(heredocs: list[tuple[str, str]], text: str) -> list[str]:
    """Each heredoc body fed to `python -`, then each `python -c '<code>'` script in the heredoc-free text."""
    positions: list[int] = []
    last_end = 0
    for match in _PYTHON_CANDIDATE.finditer(text):
        start = _largest_valid_start(text, match.start())
        # the prefix consumes one character, so a candidate may not start inside the previous match
        if start is not None and start >= last_end:
            last_end = match.end()
            positions.append(match.end())
    tokens = _script_tokens(text, positions)
    return ([body for context, body in heredocs if _PYTHON_STDIN.search(context)]
            + [token for position in positions if (token := tokens[position]) is not None])
