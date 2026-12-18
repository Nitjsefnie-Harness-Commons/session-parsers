"""Literal destinations of the shell commands that create or rewrite files, ported from claudit.

An unknown option or a runtime operand refuses the command: it names nothing rather than a guess.
"""
import importlib
import importlib.util
import re
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit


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
ShellWord, command_options, literal_path, file_sink = (
    _words.ShellWord, _words.command_options, _words.literal_path, _words.file_sink)

# Flags of a reading command whose value is the next word, never a file the command names
_VALUE_FLAGS = frozenset({
    "-e", "-f", "--regexp", "--file", "-n", "--lines", "-c", "--bytes", "-m", "--max-count", "-A", "-B", "-C",
    "--after-context", "--before-context", "--context", "--include", "--exclude", "--exclude-dir", "-d",
    "--delimiter", "-t"})


def _modes(short: str, long: tuple[str, ...] = (), values: tuple[str, ...] = (), **optional: int) -> dict[str, int]:
    modes = dict.fromkeys(["-" + char for char in short] + list(long), 0)
    modes.update(dict.fromkeys(values, 1))
    modes.update({"--" + name.replace("_", "-"): mode for name, mode in optional.items()})
    return modes


_LN_MODES = _modes(
    "sfnviLPT", ("--symbolic", "--force", "--no-dereference", "--verbose", "--interactive", "--logical", "--physical",
                 "--no-target-directory"), ("-t", "--target-directory", "-S", "--suffix"), backup=2)
_TOUCH_MODES = _modes("acmh", ("--no-create", "--no-dereference"), ("-d", "-t", "-r", "--date", "--reference", "--time"))
_RSYNC_MODES = _modes(
    "avzrlptgoDHAXSnqhcIRLuKkOWx",
    ("--archive", "--verbose", "--recursive", "--compress", "--delete", "--delete-excluded", "--progress", "--partial",
     "--checksum", "--dry-run", "--relative", "--links", "--copy-links"),
    ("--exclude", "--include", "--exclude-from", "--include-from", "--filter", "-f", "-e", "--rsh", "--rsync-path",
     "--chmod", "--chown", "--bwlimit"))
_TAR_MODES = _modes(
    "xzjJvpfctrukOm", ("--extract", "--get", "--create", "--list", "--append", "--update", "--gzip", "--bzip2", "--xz",
                       "--verbose", "--to-stdout"), ("-f", "--file", "-C", "--directory", "--strip-components"))
_UNZIP_MODES = _modes("oqnufjCLlvtpcZz", values=("-d", "-P", "-x"))
_CURL_MODES = _modes(
    "fsSLOkvI", ("--fail", "--silent", "--show-error", "--location", "--remote-name", "--insecure", "--verbose",
                 "--head"),
    ("-o", "--output", "--connect-timeout", "--max-time", "--retry", "-H", "--header", "-A", "--user-agent", "-u",
     "--user", "-X", "--request"))
_WGET_MODES = _modes("qcv", ("--quiet", "--continue", "--verbose"), ("-O",))
_VENV_MODES = _modes("", ("--system-site-packages", "--symlinks", "--copies", "--clear", "--upgrade", "--without-pip",
                          "--upgrade-deps"))
_WORKTREE_MODES = _modes(
    "fq", ("--force", "--detach", "--checkout", "--lock", "--no-track", "--guess-remote", "--overwrite", "--orphan",
           "--bare", "--quiet", "--verbose"), ("-b", "-B", "--prefix", "--reason"), track=2)
_CLONE_MODES = _modes(
    "lsnq", ("--local", "--no-hardlinks", "--shared", "--no-checkout", "--bare", "--mirror", "--quiet", "--verbose",
             "--progress", "--no-single-branch", "--no-tags", "--sparse", "--dissociate", "--also-filter-submodules"),
    ("-c", "-b", "-B", "--branch", "-o", "--origin", "--template", "--reference", "-u", "--upload-pack", "--depth",
     "--deepen", "-j", "--jobs", "--filter", "--bundle-uri", "--separate-git-dir", "--ref-format", "--server-option",
     "--shallow-exclude", "--shallow-since"), recurse_submodules=2)
_CHECKOUT_MODES = _modes("fpq", ("--force", "--patch", "--quiet", "--ours", "--theirs", "--detach"),
                         ("-b", "-B", "--conflict"))
_RESTORE_MODES = _modes(
    "SWpq", ("--staged", "--worktree", "--patch", "--quiet", "--pathspec-file-nul", "--ours", "--theirs", "--merge",
             "--ignore-unmerged"), ("-s", "--source", "--pathspec-from-file", "--conflict"))
_INIT_MODES = _modes("q", ("--quiet", "--bare"), ("-b", "-B", "--initial-branch", "--template", "--separate-git-dir"),
                     shared=2)
_COMPILER_MODES = _modes(
    "cSEsv", ("-Wall", "-Wextra", "-Werror", "-pedantic", "-pthread", "-shared", "-static", "-fPIC", "-fsyntax-only",
              "--version", "-Q"), ("-o", "-I", "-D", "-U", "-L", "-l", "-x", "-include", "-isystem", "-std"), help=2)
_COMPILER_MODES.update({"-g": 2, "-O": 2})
_PDF_MODES = _modes("", tuple("-" + flag for flag in ("layout", "raw", "nopgbrk", "htmlmeta", "bbox", "bbox-layout", "q")),
                    ("-f", "-l") + tuple("-" + flag for flag in ("opw", "oupw", "upw", "enc", "eol", "r", "x", "y", "W", "H")))
_INITDB_MODES = _modes(
    "dknsW", ("--debug", "--no-clean", "--no-sync", "--data-checksums", "--no-locale", "--show"),
    ("-D", "--pgdata", "-U", "--username", "-A", "--auth", "--auth-local", "--auth-host", "-E", "--encoding",
     "--locale", "--locale-provider", "--icu-locale", "--icu-rules", "--builtin-locale", "--lc-collate", "--lc-ctype",
     "--lc-messages", "--lc-monetary", "--lc-numeric", "--lc-time", "--pwfile", "-X", "--waldir"))
_RUSTFMT_MODES = _modes("qv", ("--quiet", "--verbose", "--check", "--files-with-diff"),
                        ("--config", "--config-path", "--edition", "--emit", "--style-edition"))
_PERL_MODES = _modes("pnwWlc0", values=("-e", "-E", "-I", "-M", "-m", "-F"))
_PERL_MODES["-i"] = 2
_MKDIR_MODES = _modes("pvZ", ("--parents", "--verbose", "--context"), ("-m", "--mode"))
_MKTEMP_MODES = _modes("dqu", ("--directory", "--quiet", "--dry-run"), ("-p",), tmpdir=2)
_SED_MODES = _modes("nErusz", ("--quiet", "--silent", "--regexp-extended", "--posix", "--unbuffered"),
                    ("-e", "-f", "--expression", "--file"), in_place=2)
_SED_MODES["-i"] = 2


def _flags(options: list[tuple[str, str | None]]) -> set[str]:
    return {flag for flag, _ in options}


def _values(options: list[tuple[str, str | None]], *names: str) -> list[str]:
    return [value for flag, value in options if flag in names and value is not None]


def _ln_targets(args: list[str]) -> list[str]:
    options, operands = command_options(args, _LN_MODES)
    if directories := _values(options, "-t", "--target-directory"):
        return [] if not operands or _flags(options) & {"-T", "--no-target-directory"} else directories[-1:]
    return operands[-1:] if len(operands) >= 2 else []


def _rsync_targets(args: list[str]) -> list[str]:
    options, operands = command_options(args, _RSYNC_MODES)
    if len(operands) < 2 or _flags(options) & {"-n", "--dry-run"}:
        return []
    destination = operands[-1]
    return [] if not _paths.windows_absolute(destination) and re.match(r"^[^/]+:", destination) else [destination]


def _tar_targets(args: list[str]) -> list[str]:
    options, _ = command_options(args, _TAR_MODES)
    flags = _flags(options)
    if not flags & {"-x", "--extract", "--get"} or flags & {
            "-c", "-t", "-r", "-u", "--create", "--list", "--append", "--update", "-O", "--to-stdout"}:
        return []
    directories = _values(options, "-C", "--directory")
    return directories if len(directories) == 1 else []


def _unzip_targets(args: list[str]) -> list[str]:
    options, operands = command_options(args, _UNZIP_MODES)
    if not operands or _flags(options) & {"-l", "-v", "-t", "-p", "-c", "-Z", "-z"}:
        return []
    directories = _values(options, "-d")
    return directories if len(directories) == 1 else []


def _download_targets(name: str, args: list[str]) -> list[str]:
    options, urls = command_options(args, _CURL_MODES if name == "curl" else _WGET_MODES)
    if len(urls) != 1:
        return []
    if outputs := _values(options, *(("-o", "--output") if name == "curl" else ("-O",))):
        return outputs[-1:]
    if name != "wget" and not _flags(options) & {"-O", "--remote-name"}:
        return []
    parsed = urlsplit(urls[0])
    if not parsed.scheme or not (parsed.netloc or (parsed.scheme == "file" and parsed.path.startswith("/"))):
        return []
    url_name = parsed.path.rsplit("/", 1)[-1]
    return [ShellWord(url_name)] if url_name and url_name not in (".", "..") else []


def _venv_targets(args: list[str]) -> list[str]:
    return command_options(args[2:], _VENV_MODES)[1] if args[:2] == ["-m", "venv"] else []


def _clone_targets(args: list[str]) -> list[str]:
    paths = command_options(args, _CLONE_MODES)[1]
    if len(paths) >= 2:
        return paths[1:2]
    if not paths or not getattr(paths[0], "literal", True):
        return []
    name = paths[0].rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
    return [ShellWord(name)] if name and not any(char in name for char in "*?[") else []


def _git_targets(args: list[str]) -> list[str]:
    if args[:2] == ["worktree", "add"]:
        return command_options(args[2:], _WORKTREE_MODES)[1][:1]
    name, operands = (args[0], args[1:]) if args else ("", [])
    if name == "checkout" and "--" in operands:
        boundary = operands.index("--")
        options, _ = command_options(operands[:boundary], _CHECKOUT_MODES)
        return [] if _flags(options) & {"-p", "--patch"} else operands[boundary + 1:]
    if name == "restore":
        options, paths = command_options(operands, _RESTORE_MODES)
        flags = _flags(options)
        staged_only = flags & {"-S", "--staged"} and not flags & {"-W", "--worktree"}
        return [] if flags & {"-p", "--patch"} or staged_only else paths
    if name == "clone":
        return _clone_targets(operands)
    if name == "init":
        paths = command_options(operands, _INIT_MODES)[1]
        return paths if len(paths) == 1 else ([ShellWord(".")] if not paths else [])
    return []


def _compiler_targets(args: list[str]) -> list[str]:
    options, _ = command_options(args, _COMPILER_MODES)
    return [] if _flags(options) & {"--version", "--help", "-fsyntax-only"} else _values(options, "-o")[-1:]


def _pdftotext_targets(args: list[str]) -> list[str]:
    paths = command_options(args, _PDF_MODES)[1]
    return paths[1:] if len(paths) == 2 else []


def _initdb_targets(args: list[str]) -> list[str]:
    options, paths = command_options(args, _INITDB_MODES)
    if _flags(options) & {"-s", "--show"}:
        return []
    directories = _values(options, "-D", "--pgdata")
    return (directories or paths) if len(directories) + len(paths) == 1 else []


def _rustfmt_targets(args: list[str]) -> list[str]:
    options, paths = command_options(args, _RUSTFMT_MODES)
    return [] if any(flag == "--check" or (flag == "--emit" and value != "files") for flag, value in options) else paths


def _perl_targets(args: list[str]) -> list[str]:
    options, files = command_options(args, _PERL_MODES)
    flags = _flags(options)
    if "-i" not in flags or "-c" in flags:
        return []
    return files if flags & {"-e", "-E"} else files[1:]


def _mkdir_targets(args: list[str]) -> list[str]:
    return [tok for tok in command_options(args, _MKDIR_MODES)[1] if not any(ch in tok for ch in "*?[")]


def _mktemp_targets(args: list[str]) -> list[str]:
    """An explicit template, verbatim; a relocating -p/--tmpdir or a creating-nothing -u/--dry-run names none."""
    options, operands = command_options(args, _MKTEMP_MODES)
    if _flags(options) & {"-u", "--dry-run", "-p", "--tmpdir"} or not operands:
        return []
    return [] if any(ch in operands[0] for ch in "*?[") else operands[:1]


_TARGETS: dict[str, Callable[[list[str]], list[str]]] = {
    "ln": _ln_targets, "touch": lambda args: command_options(args, _TOUCH_MODES)[1], "rsync": _rsync_targets,
    "tar": _tar_targets, "unzip": _unzip_targets, "python": _venv_targets, "python3": _venv_targets,
    "git": _git_targets, "gcc": _compiler_targets, "g++": _compiler_targets, "cc": _compiler_targets,
    "clang": _compiler_targets, "clang++": _compiler_targets, "pdftotext": _pdftotext_targets,
    "initdb": _initdb_targets, "rustfmt": _rustfmt_targets, "perl": _perl_targets,
    "curl": lambda args: _download_targets("curl", args), "wget": lambda args: _download_targets("wget", args),
}
WRITE_TARGET_COMMANDS = frozenset(_TARGETS)


def directory_targets(name: str, operands: list[str]) -> list[str]:
    handler = {"mkdir": _mkdir_targets, "mktemp": _mktemp_targets}.get(name)
    try:
        return handler(operands) if handler else []
    except ValueError:
        return []


def write_targets(name: str, operands: list[str]) -> list[str]:
    if name == "gh" and operands[:2] == ["repo", "clone"]:
        args = operands[2:]
        # gh's `--` starts git's passthrough arguments, not a directory
        return write_targets("git", [ShellWord("clone"), *(args[:args.index("--")] if "--" in args else args)])
    handler = _TARGETS.get(name)
    if handler is None or any(_words.is_operator(arg) or not getattr(arg, "literal", False) for arg in operands):
        return []
    try:
        return [path for path in handler(operands) if literal_path(path)]
    except ValueError:
        return []


def sed_parts(args: list[str]) -> tuple[list[str], list[str], bool]:
    try:
        options, files = command_options(args, _SED_MODES)
    except ValueError:
        return [], [], False
    scripts = _values(options, "-e", "--expression")
    if _flags(options) & {"-f", "--file"}:
        scripts.append(ShellWord("", literal=False))
    elif not scripts and files:
        scripts.append(files.pop(0))
    return scripts, files, bool(_flags(options) & {"-i", "--in-place"})


def _copy_parts(name: str, args: list[str]) -> tuple[dict[str, str | None], list[str], str | None]:
    modes = _modes("abcfHilLnprRsTuvDZ", ("--no-target-directory", "--force", "--verbose", "--no-clobber",
                                          "--interactive", "--strip", "--compare"),
                   ("-t", "--target-directory", "-S", "--suffix", "--no-preserve"),
                   backup=2, update=2, preserve=2, reflink=2, sparse=2)
    if name == "install":
        modes.update(_modes("d", ("--directory",), ("-o", "--owner", "-g", "--group", "-m", "--mode", "--strip-program")))
    try:
        options, operands = command_options(args, modes)
    except ValueError:
        return {}, [], None
    flags = dict(options)
    if name == "install" and ("-d" in flags or "--directory" in flags):
        return flags, [], None
    if "-t" in flags or "--target-directory" in flags:
        return flags, operands, flags.get("-t", flags.get("--target-directory"))
    if len(operands) >= 2:
        return flags, operands[:-1], operands[-1]
    return flags, [], None


def destination_paths(name: str, args: list[str], *, literal_only: bool = True, base: str | None = "") -> list[str]:
    """cp/install/mv destinations; a directory destination joins each source's name, when the text shows it is one."""
    flags, sources, target = _copy_parts(name, args)
    if target is None or not (literal_path(target) if literal_only else file_sink(target)) or not sources:
        return []
    directory = ("-t" in flags or "--target-directory" in flags or _paths.directory_spelling(target, base)
                 or len(sources) > 1)
    if not literal_only:
        return [target]
    if directory and "-T" not in flags and "--no-target-directory" not in flags:
        children = (_paths.copy_source_name(source, base) for source in sources if literal_path(source))
        return [ShellWord(_paths.join_child(target, child, base)) for child in children if child is not None]
    return [target] if len(sources) == 1 and not directory else []


def operand_paths(name: str, args: list[str], windows: bool = False) -> list[str]:
    """The files `tee` or an in-place `sed` names as operands."""
    if name == "sed":
        return [path for path in sed_parts(args)[1] if literal_path(path)]
    paths: list[str] = []
    idx = 0
    while idx < len(args):
        if args[idx] in _VALUE_FLAGS:
            idx += 2
            continue
        if _paths.looks_like_path(args[idx], windows):
            paths.append(args[idx])
        idx += 1
    return paths
