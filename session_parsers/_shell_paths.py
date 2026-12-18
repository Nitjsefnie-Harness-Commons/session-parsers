"""Target paths in the transcript's namespace, never the host's, ported from claudit.

Drive-absolute and backslash UNC paths are Windows paths, slash-rooted ones POSIX; nothing is looked up on disk.
"""
import ntpath
import posixpath
import re
from string import ascii_letters

_EXTENSION = re.compile(r"\.[A-Za-z0-9_]{1,8}$")


def _drive_absolute(path: str) -> bool:
    return len(path) >= 3 and path[1] == ":" and path[2] in "/\\" and path[0] in ascii_letters


def _verbatim(path: str) -> bool:
    return path.startswith(("\\\\?\\", "\\\\.\\"))


def windows_absolute(path: str | None) -> bool:
    if not path:
        return False
    if _drive_absolute(path) or _verbatim(path):
        return True
    if not path.startswith("\\\\"):
        return False
    parts = path[2:].replace("/", "\\").split("\\", 2)
    return len(parts) >= 2 and bool(parts[0] and parts[1])


def _windows_flavor(path: str, base: str | None) -> bool:
    return not path.startswith("/") and (windows_absolute(path) or windows_absolute(base))


def _normalize_windows(path: str) -> str:
    return path if _verbatim(path) else ntpath.normpath(path)


def resolve_target(path: str, base: str | None = "") -> str | None:
    """`path` against the cwd `base`; None when it is relative and `base` is None (a `cd` to an unknown place)."""
    if path.startswith("/"):
        return path
    if windows_absolute(path):
        return _normalize_windows(path)
    if base is None:
        return None
    if not base:
        return path
    if windows_absolute(base):
        return _normalize_windows(ntpath.join(base, path))
    return posixpath.normpath(posixpath.join(base, path))


def directory_spelling(path: str, base: str | None = "") -> bool:
    if _windows_flavor(path, base):
        return (path.endswith(("/", "\\")) or ntpath.basename(path) in (".", "..")
                or (windows_absolute(path) and not ntpath.splitdrive(path)[1]))
    return path.endswith("/") or posixpath.basename(path) in (".", "..")


def join_child(directory: str, child: str, base: str | None = "") -> str:
    return ntpath.join(directory, child) if _windows_flavor(directory, base) else posixpath.join(directory, child)


def copy_source_name(path: str, base: str | None = "") -> str | None:
    windows = _windows_flavor(path, base)
    if base is None and "\\" in path and not windows:
        return None
    stripped = path.rstrip("/\\" if windows else "/")
    if stripped in (".", ".."):
        return None
    return ntpath.basename(stripped) if windows else posixpath.basename(stripped)


def looks_like_path(token: str, windows: bool = False, *, windows_roots: bool = True) -> bool:
    """A word with a separator or a short extension; bare words and globs name no file."""
    if not token or token.startswith("-") or token in (".", "..", "*"):
        return False
    if windows_roots and windows_absolute(token):
        return True
    if any(ch in token for ch in "*?["):
        return False
    return bool("/" in token or (windows and "\\" in token) or _EXTENSION.search(token))
