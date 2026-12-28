"""What every document source must offer. A new source (Notion, S3 ...) only needs these methods."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

PDF = "application/pdf"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
GOOGLE_DOC = "application/vnd.google-apps.document"
TEXT = "text/plain"
MARKDOWN = "text/markdown"
SUPPORTED = {PDF, DOCX, GOOGLE_DOC, TEXT, MARKDOWN}


class ConnectorError(Exception):
    """A problem the user can fix, with a message that says how."""


@dataclass(frozen=True)
class RemoteFile:
    doc_id: str
    file_name: str
    mime_type: str
    modified_time: str        # ISO 8601, for example 2026-12-29T03:34:00Z
    checksum: str = ""        # empty for Google Docs, which have no fixed file content
    link: str = ""
    size: int = 0


@dataclass
class Listing:
    files: list[RemoteFile]
    skipped: int = 0          # files of a type we cannot read


class Connector(Protocol):
    source: str

    async def list_files(self) -> Listing: ...

    async def download(self, file: RemoteFile) -> bytes: ...

    async def close(self) -> None: ...
