"""Prepare a copy of an unsigned g wheel before signing and distribution."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import tooling.release.wheel as wheel


def main() -> int:
    """Normalize local dependency identities and report the hash of the new wheel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to the original unsigned wheel")
    parser.add_argument("directory", type=Path, help="Existing directory for the new copy")
    arguments = parser.parse_args()
    source: Path = arguments.source
    directory: Path = arguments.directory
    if source.suffix != ".whl" or not source.name.startswith("g-"):
        parser.error("Expected a g-*.whl file")
    if not directory.is_dir():
        parser.error("The output directory must exist")
    destination = directory / source.name
    try:
        wheel.normalize_wheel(source, destination)
        with destination.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{checksum}  {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
