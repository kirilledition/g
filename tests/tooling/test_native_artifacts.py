"""Checks for whole-file native artifact fingerprints and their Linux pipe path."""

from __future__ import annotations

import errno
import hashlib
import os
import random
import stat
import sys
import typing

import pytest

from tooling.common import native_artifacts

if typing.TYPE_CHECKING:
    from pathlib import Path

requires_splice = pytest.mark.skipif(
    sys.platform != "linux" or not hasattr(os, "splice"), reason="Requires Linux splice."
)


@pytest.mark.parametrize("size", [0, 37, 3 * 1024 * 1024 + 19])
def test_file_digest_matches_original_bytes(tmp_path: Path, size: int) -> None:
    """Verify the reported extent and digest across pipe and buffer boundaries."""
    path = tmp_path / "library.so"
    contents = random.Random(42).randbytes(size)
    path.write_bytes(contents)

    result = native_artifacts.file_digest(path)

    assert result.size_bytes == len(contents)
    assert result.sha256 == hashlib.sha256(contents).hexdigest()


def test_file_digest_requires_a_regular_file_before_opening(tmp_path: Path) -> None:
    """Reject non-files before attempting to open a potentially blocking path."""
    with pytest.raises(ValueError, match="regular native artifact"):
        native_artifacts.file_digest(tmp_path)


@requires_splice
@pytest.mark.parametrize("failure", [None, errno.EINVAL, errno.EIO])
def test_splice_drains_short_reads_and_handles_partial_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: int | None
) -> None:
    """Unsupported splices restart hashing from byte zero. Real read errors propagate."""
    path = tmp_path / "library.so"
    contents = random.Random(42).randbytes(128 * 1024 + 27)
    path.write_bytes(contents)
    original_splice = os.splice
    original_read = os.read
    descriptors: set[int] = set()
    transferred = 0
    drained = 0

    def splice(source: int, destination: int, count: int, offset_src: int | None = None) -> int:
        nonlocal transferred
        descriptors.update((source, destination))
        if failure is not None and transferred:
            raise OSError(failure, os.strerror(failure))
        copied = original_splice(source, destination, min(count, 4096), offset_src=offset_src)
        transferred += copied
        return copied

    def short_read(descriptor: int, count: int) -> bytes:
        nonlocal drained
        if not stat.S_ISFIFO(os.fstat(descriptor).st_mode):
            return original_read(descriptor, count)
        descriptors.add(descriptor)
        block = original_read(descriptor, min(count, 173))
        drained += len(block)
        return block

    with monkeypatch.context() as patched:
        patched.setattr(os, "splice", splice)
        patched.setattr(os, "read", short_read)
        if failure == errno.EIO:
            with pytest.raises(OSError) as error:
                native_artifacts.file_digest(path)
            assert error.value.errno == errno.EIO
        else:
            result = native_artifacts.file_digest(path)
            assert result.size_bytes == len(contents)
            assert result.sha256 == hashlib.sha256(contents).hexdigest()

    assert drained == transferred > 0
    if failure is None:
        assert transferred == len(contents)
    else:
        assert transferred < len(contents)
    for descriptor in descriptors:
        with pytest.raises(OSError) as closed:
            os.fstat(descriptor)
        assert closed.value.errno == errno.EBADF


@requires_splice
def test_file_digest_rejects_atomic_replacement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A digest for an open inode must not describe a replacement at the same path."""
    path = tmp_path / "library.so"
    replacement = tmp_path / "other.so"
    path.write_bytes(b"a" * 8192)
    replacement.write_bytes(b"b" * 8192)
    original_read = os.read

    def replace_during_read(descriptor: int, count: int) -> bytes:
        block = original_read(descriptor, count)
        if replacement.exists():
            replacement.replace(path)
        return block

    monkeypatch.setattr(os, "read", replace_during_read)
    with pytest.raises(ValueError):
        native_artifacts.file_digest(path)
    assert not replacement.exists()


@requires_splice
def test_file_digest_rejects_truncation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A truncated file must never produce the checksum of a shorter payload."""
    path = tmp_path / "library.so"
    path.write_bytes(b"x" * 8192)
    original_splice = os.splice

    def truncate_before_copy(source: int, destination: int, count: int, offset_src: int) -> int:
        path.write_bytes(b"")
        return original_splice(source, destination, count, offset_src=offset_src)

    monkeypatch.setattr(os, "splice", truncate_before_copy)
    with pytest.raises(ValueError, match="truncated"):
        native_artifacts.file_digest(path)
