"""The Google Drive connector against a fake Drive that answers like the real API."""
import asyncio

import httpx
import pytest

from connectors.base import DOCX, GOOGLE_DOC, PDF, ConnectorError, RemoteFile
from connectors.google_drive import FOLDER, GoogleDrive


class Credentials:
    valid, token = True, "good"

    def refresh(self, request):
        self.token = "good"


def drive(handler, **kwargs):
    return GoogleDrive(kwargs.pop("credentials", Credentials()), transport=httpx.MockTransport(handler), pause=0, **kwargs)


def item(i, mime=PDF, **extra):
    return {"id": i, "name": f"{i}.pdf", "mimeType": mime, "modifiedTime": "2026-12-01T10:00:00.000Z", **extra}


def test_folders_pages_and_unreadable_types():
    def handler(r):
        q, page = r.url.params["q"], r.url.params.get("pageToken")
        assert r.headers["Authorization"] == "Bearer good" and "trashed = false" in q
        if "'top'" in q and not page:
            return httpx.Response(200, json={"files": [item("a"), item("sub", FOLDER)], "nextPageToken": "2"})
        if "'top'" in q:
            return httpx.Response(200, json={"files": [item("b", GOOGLE_DOC), item("pic", "image/png")]})
        return httpx.Response(200, json={"files": [item("c", size="12"), item("top", FOLDER)]})  # a loop of folders
    listing = asyncio.run(drive(handler, folder_id="top").list_files())
    assert {f.doc_id for f in listing.files} == {"a", "b", "c"} and listing.skipped == 1


def test_google_docs_are_exported_and_files_downloaded():
    def handler(r):
        if r.url.path.endswith("/g/export"):
            assert r.url.params["mimeType"] == DOCX
            return httpx.Response(200, content=b"word")
        assert r.url.params["alt"] == "media"
        return httpx.Response(200, content=b"pdf")
    d = drive(handler)

    async def run():
        return (await d.download(RemoteFile("g", "g", GOOGLE_DOC, "")), await d.download(RemoteFile("p", "p", PDF, "")))
    assert asyncio.run(run()) == (b"word", b"pdf")


def test_waits_on_rate_limit_and_refreshes_a_rejected_token():
    replies = [httpx.Response(429), httpx.Response(403, json={"error": {"message": "x", "errors": [
        {"reason": "userRateLimitExceeded"}]}}), httpx.Response(200, json={"files": []})]
    asyncio.run(drive(lambda r: replies.pop(0)).list_files())
    assert not replies

    old = Credentials()
    old.token = "old"
    ok = lambda r: httpx.Response(200 if "good" in r.headers["Authorization"] else 401, json={"files": []})
    asyncio.run(drive(ok, credentials=old).list_files())
    assert old.token == "good"


def test_no_access_is_not_retried():
    calls = []

    def handler(r):
        calls.append(1)
        return httpx.Response(404, json={"error": {"message": "File not found"}})
    with pytest.raises(ConnectorError, match="shared"):
        asyncio.run(drive(handler, folder_id="x").list_files())
    assert len(calls) == 1


def test_too_large_file():
    with pytest.raises(ConnectorError, match="larger"):
        asyncio.run(drive(None, max_file_mb=1).download(RemoteFile("p", "p", PDF, "", size=2_000_000)))
