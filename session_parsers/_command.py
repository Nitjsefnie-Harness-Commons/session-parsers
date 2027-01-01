"""File and output errors of the parsers' commands."""
import errno
import functools
import io
import lzma
import os
import sys
from collections.abc import Callable, Iterator
from typing import TextIO

unread: list[str] = []


def open_text(path) -> TextIO:
    if str(path).endswith(".xz"):
        return io.TextIOWrapper(lzma.LZMAFile(path, "rb"), encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def note_unread(path: str, exc: Exception) -> None:
    unread.append(path)
    print(f"error: cannot read {path}: {getattr(exc, 'strerror', None) or exc}", file=sys.stderr)


def stop_if_none_read(files: list[str]) -> None:
    if len(unread) == len(files):
        raise SystemExit(1)


def read_readable[T](files: list[str], read: Callable[[str], T]) -> Iterator[T]:
    for path in files:
        try:
            yield read(path)
        except (OSError, EOFError, lzma.LZMAError) as exc:
            note_unread(path, exc)


def read_each[T](files: list[str], read: Callable[[str], T]) -> Iterator[T]:
    yield from read_readable(files, read)
    stop_if_none_read(files)


def segment_error(exc: BaseException) -> int:
    if isinstance(exc, OSError) and exc.filename is None:  # a write to stdout
        raise exc
    print("segment error: " + ("" if isinstance(exc, SystemExit) else f"{type(exc).__name__}: ") + str(exc), file=sys.stderr)
    return 2


def command(main: Callable) -> Callable:
    """Exit with 1 if a file failed; end quietly once nobody reads the output."""
    @functools.wraps(main)
    def run(*args):
        unread.clear()
        try:
            try:
                status = main(*args)
            finally:
                sys.stdout.flush()
        except OSError as exc:
            if exc.filename is not None:
                raise SystemExit(f"error: {exc.strerror}: {exc.filename}") from None
            # Stdout failed: its buffer would fail again at exit.
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
            if isinstance(exc, BrokenPipeError) or os.name == "nt" and exc.errno == errno.EINVAL:
                return 0
            raise SystemExit(f"error: cannot write the report: {exc.strerror}") from None
        if unread and not status:
            raise SystemExit(1)
        return status
    return run
