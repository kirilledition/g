"""Content identity for native code that other processes may be executing."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
import sys
import typing
from dataclasses import dataclass

if typing.TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class FileDigest:
    """Identity of one verified native artifact.

    Attributes:
        sha256: Hexadecimal SHA-256 digest of the entire file.
        size_bytes: Number of bytes in the verified file.

    """

    sha256: str
    size_bytes: int


def splice_sha256(descriptor: int, size_bytes: int) -> str | None:
    """Hash through an empty pipe, leaving the file position untouched for fallback."""
    digest = hashlib.sha256()
    reader, writer = os.pipe()
    try:
        offset = 0
        while offset < size_bytes:
            try:
                pending = os.splice(descriptor, writer, min(size_bytes - offset, 1024 * 1024), offset_src=offset)
            except OSError as error:
                if error.errno in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP, errno.EXDEV):
                    return None
                raise
            if pending == 0:
                raise ValueError("Native artifact truncated during verification.")
            offset += pending
            # Drain every byte before the next splice can block on a full pipe.
            while pending:
                block = os.read(reader, pending)
                if not block:
                    raise OSError("Unexpected end of native artifact pipe.")
                digest.update(block)
                pending -= len(block)
        return digest.hexdigest()
    finally:
        os.close(writer)
        os.close(reader)


def file_digest(path: Path) -> FileDigest:
    """Hash a native artifact without evicting a running process's code on BeeGFS.

    Args:
        path: Path to a native library or executable.

    Returns:
        The digest and size of the same open file.

    Raises:
        ValueError: The file is irregular, changed or was replaced during verification.
        OSError: The artifact could not be read.

    """
    # Reject named pipes before opening them can block a Workbench launch.
    candidate = path.stat()
    if not stat.S_ISREG(candidate.st_mode):
        raise ValueError(f"Expected a regular native artifact: {path}.")
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        if not os.path.samestat(candidate, before):
            raise ValueError(f"Native artifact replaced before verification: {path}.")
        # Buffered BeeGFS with coherent buffers invalidates mapped pages on
        # every ordinary read. Linux splice uses the page cache directly and
        # reports a short file safely even if a concurrent build truncates it.
        checksum = None
        if sys.platform == "linux" and hasattr(os, "splice"):
            checksum = splice_sha256(source.fileno(), before.st_size)
        if checksum is None:
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
        after = path.stat()
        if (
            not os.path.samestat(before, after)
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or before.st_ctime_ns != after.st_ctime_ns
        ):
            raise ValueError(f"Native artifact changed during verification: {path}.")
        return FileDigest(sha256=checksum, size_bytes=before.st_size)
