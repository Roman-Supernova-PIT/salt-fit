"""The light-curve files of a run: given on the command line, in file lists, or both.

A file list (`--file-list`, any name or ending) names one light-curve file per line; blank lines
and lines starting with `#` are ignored, and a relative path is read relative to the list's own
folder. Lists and files may be local or `s3://`, and may be mixed. On AWS every shard is given the
same short list, so the command stays small however many objects a run has.
"""

from __future__ import annotations

import posixpath
from collections.abc import Callable, Sequence
from pathlib import PurePath


def _is_remote(path: str) -> bool:
    return "://" in path


def _resolve(entry: str, list_path: str) -> str:
    """An entry of a file list as a full path: absolute and remote paths stay as they are."""
    if _is_remote(entry) or PurePath(entry).is_absolute():
        return entry
    if _is_remote(list_path):
        return posixpath.join(posixpath.dirname(list_path), entry)
    return str(PurePath(list_path).parent / entry)


def parse_list(text: str, list_path: str) -> list[str]:
    """The light-curve paths that a file list's text names; an empty list is refused."""
    paths = [
        _resolve(entry, list_path)
        for raw in text.splitlines()
        if (entry := raw.strip()) and not entry.startswith("#")
    ]
    if not paths:
        raise ValueError(f"file list {list_path} names no light-curve files")
    return paths


def read_text(path: str) -> str:
    """The text of a local or remote (s3://, with s3fs) file."""
    if not _is_remote(path):
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    import fsspec

    with fsspec.open(path, "rt", encoding="utf-8") as handle:
        return str(handle.read())


def expand_inputs(
    files: Sequence[str], file_lists: Sequence[str], read: Callable[[str], str] = read_text
) -> list[str]:
    """Every light-curve path: the files as given, then the entries of each file list."""
    paths = list(files)
    for list_path in file_lists:
        paths.extend(parse_list(read(list_path), list_path))
    if not paths:
        raise ValueError("no light-curve files: give files, --file-list, or both")
    return paths
