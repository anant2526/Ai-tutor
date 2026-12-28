"""A folder on this computer in place of Google Drive, for tests and for a first try."""
from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timezone
from pathlib import Path

from .base import DOCX, MARKDOWN, PDF, TEXT, ConnectorError, Listing, RemoteFile

TYPES = {".pdf": PDF, ".docx": DOCX, ".txt": TEXT, ".md": MARKDOWN}


class LocalFolder:
    source = "local"

    def __init__(self, folder: Path):
        self.folder = Path(folder)

    def _list(self) -> Listing:
        if not self.folder.is_dir():
            raise ConnectorError(f"Folder not found: {self.folder}")
        files = [p for p in sorted(self.folder.rglob("*")) if p.is_file() and not p.name.startswith(".")]
        found = []
        for p in files:
            if p.suffix.lower() in TYPES:
                name = p.relative_to(self.folder).as_posix()
                found.append(RemoteFile(
                    doc_id=hashlib.sha256(name.encode()).hexdigest()[:16], file_name=p.name,
                    mime_type=TYPES[p.suffix.lower()], checksum=hashlib.md5(p.read_bytes()).hexdigest(),
                    modified_time=datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    link=name, size=p.stat().st_size))
        return Listing(found, skipped=len(files) - len(found))

    async def list_files(self) -> Listing:
        return await asyncio.to_thread(self._list)

    async def download(self, file: RemoteFile) -> bytes:
        try:
            return await asyncio.to_thread((self.folder / file.link).read_bytes)
        except OSError as e:
            raise ConnectorError(f"Could not read the file: {e.strerror}") from e

    async def close(self) -> None:
        pass
