"""Stage 5 result schema and the file hashing helpers shared by Stages 5-7."""

from __future__ import annotations

import hashlib
from pathlib import Path

SCHEMA_VERSION = 8


def file_token(path: str | Path) -> str:
    path = Path(path)
    stat = path.stat()
    return f"{path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
