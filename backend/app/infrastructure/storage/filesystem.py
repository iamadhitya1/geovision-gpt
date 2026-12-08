"""Filesystem-backed object storage — the local-lite profile's default.

Not production-safe across multiple replicas (each would see only its own disk), which is
exactly why :func:`~app.infrastructure.storage.factory.build_storage` is the only place
that decides which backend to construct: swapping to MinIO is a configuration change, not
a code change, the same discipline Module 1 applied to the cache backend.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from app.core.logging import get_logger
from app.domain.interfaces import ObjectStorage

logger = get_logger(__name__)


class FilesystemStorage(ObjectStorage):
    """Stores objects as files under ``root``, keyed by their storage key as a relative
    path. ``content_type`` is accepted for interface parity with the MinIO backend but has
    nowhere to be recorded on a bare filesystem, so it is intentionally unused here."""

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    async def put(self, key: str, data: bytes, *, content_type: str) -> None:
        await asyncio.to_thread(self._write, key, data)

    async def get(self, key: str) -> bytes:
        return await asyncio.to_thread(self._read, key)

    async def delete(self, key: str) -> None:
        await asyncio.to_thread(self._delete, key)

    async def exists(self, key: str) -> bool:
        return await asyncio.to_thread(lambda: self._resolve(key).is_file())

    def _resolve(self, key: str) -> Path:
        """Reject any key that would escape ``root`` via ``..`` traversal — the key is
        built from server-generated UUIDs, never from user input directly, but this is the
        cheap invariant to enforce anyway rather than trust that stays true forever."""
        candidate = (self._root / key).resolve()
        if self._root not in candidate.parents and candidate != self._root:
            raise ValueError(f"Storage key escapes the storage root: {key!r}")
        return candidate

    def _write(self, key: str, data: bytes) -> None:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def _read(self, key: str) -> bytes:
        return self._resolve(key).read_bytes()

    def _delete(self, key: str) -> None:
        path = self._resolve(key)
        path.unlink(missing_ok=True)
