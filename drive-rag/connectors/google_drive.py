"""Reads files from Google Drive (read-only).

Sign in with either
- a service account: share the Drive folder with its e-mail address. Best for servers.
- OAuth: run `python -m connectors.login` once. It opens the browser and saves the token in secrets/.
"""
from __future__ import annotations

import asyncio
import os
import random

import httpx

from core.config import Settings

from .base import DOCX, GOOGLE_DOC, SUPPORTED, ConnectorError, Listing, RemoteFile

API = "https://www.googleapis.com/drive/v3/files"
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
FOLDER = "application/vnd.google-apps.folder"
FIELDS = "nextPageToken, files(id, name, mimeType, modifiedTime, md5Checksum, webViewLink, size)"
RETRIES = 5


def load_credentials(settings: Settings):
    if settings.service_account_file:
        from google.oauth2 import service_account
        path = settings.path(settings.service_account_file)
        if not path.exists():
            raise ConnectorError(f"Service account file not found: {path}")
        return service_account.Credentials.from_service_account_file(str(path), scopes=SCOPES)

    from google.oauth2.credentials import Credentials
    path = settings.path(settings.oauth_token_file)
    if not path.exists():
        raise ConnectorError("Not signed in to Google Drive. Run: python -m connectors.login")
    return Credentials.from_authorized_user_file(str(path), SCOPES)


def _refresh(credentials) -> None:
    from google.auth.exceptions import RefreshError, TransportError
    from google.auth.transport.requests import Request
    try:
        credentials.refresh(Request())
    except RefreshError as e:
        raise ConnectorError("Google sign-in has expired or was revoked. Run: python -m connectors.login") from e
    except TransportError as e:
        raise ConnectorError("Could not reach Google to sign in. Check the internet connection.") from e


class GoogleDrive:
    source = "gdrive"

    def __init__(self, credentials, folder_id: str = "", max_file_mb: int = 50, transport=None, pause: float = 1.0):
        self.credentials = credentials
        self.folder_id = folder_id
        self.max_bytes = max_file_mb * 1024 * 1024
        self.pause = pause  # first waiting time after a rate limit
        self.client = httpx.AsyncClient(timeout=60, follow_redirects=True, transport=transport)
        self.signing_in = None

    async def _token(self, rejected: str = "") -> str:
        if self.signing_in is None:  # made here because Python 3.9 needs a running event loop for it
            self.signing_in = asyncio.Lock()
        async with self.signing_in:  # several downloads must not refresh the token at once
            if not self.credentials.valid or self.credentials.token == rejected:
                await asyncio.to_thread(_refresh, self.credentials)
            return self.credentials.token

    async def _get(self, url: str, params: dict) -> httpx.Response:
        """GET with sign-in, and with waiting and trying again when Google says 'too fast'."""
        rejected = ""
        for attempt in range(RETRIES):
            token = await self._token(rejected)
            try:
                r = await self.client.get(url, params=params, headers={"Authorization": f"Bearer {token}"})
            except httpx.TransportError:
                if attempt == RETRIES - 1:
                    raise ConnectorError("Could not reach Google Drive. Check the internet connection.")
                await asyncio.sleep(self.pause * 2 ** attempt)
                continue
            if r.is_success:
                return r
            if r.status_code == 401 and not rejected:
                rejected = token  # the token was revoked or expired early: get a new one, once
                continue
            too_fast = r.status_code == 429 or r.status_code >= 500 or (
                r.status_code == 403 and "ateLimitExceeded" in r.text)
            if not too_fast or attempt == RETRIES - 1:
                raise ConnectorError(_explain(r))
            wait = r.headers.get("Retry-After", "")
            await asyncio.sleep(float(wait) if wait.isdigit() else self.pause * 2 ** attempt * (1 + random.random() / 4))
        raise ConnectorError("Google Drive did not accept the sign-in. Run: python -m connectors.login")

    async def _query(self, q: str) -> list[dict]:
        items, page = [], None
        while True:
            params = {"q": q, "fields": FIELDS, "pageSize": 1000, "supportsAllDrives": "true",
                      "includeItemsFromAllDrives": "true"}
            if page:
                params["pageToken"] = page
            data = (await self._get(API, params)).json()
            items += data.get("files", [])
            page = data.get("nextPageToken")
            if not page:
                return items

    async def list_files(self) -> Listing:
        if self.folder_id:
            items, folders, seen = [], [self.folder_id], set()
            while folders:  # the folder and all folders inside it
                folder = folders.pop()
                if folder in seen:
                    continue
                seen.add(folder)
                safe = folder.replace("\\", "\\\\").replace("'", "\\'")
                for item in await self._query(f"'{safe}' in parents and trashed = false"):
                    if item["mimeType"] == FOLDER:
                        folders.append(item["id"])
                    else:
                        items.append(item)
        else:
            items = await self._query(f"trashed = false and mimeType != '{FOLDER}'")
        good = {i["id"]: i for i in items if i["mimeType"] in SUPPORTED}
        return Listing([
            RemoteFile(i["id"], i["name"], i["mimeType"], i["modifiedTime"], i.get("md5Checksum", ""),
                       i.get("webViewLink", ""), int(i.get("size", 0)))
            for i in good.values()
        ], skipped=sum(i["mimeType"] not in SUPPORTED for i in items))

    async def download(self, file: RemoteFile) -> bytes:
        if file.size > self.max_bytes:
            raise ConnectorError(f"File is larger than {self.max_bytes // 1024 // 1024} MB")
        if file.mime_type == GOOGLE_DOC:  # exported as Word, which keeps headings and tables
            r = await self._get(f"{API}/{file.doc_id}/export", {"mimeType": DOCX})
        else:
            r = await self._get(f"{API}/{file.doc_id}", {"alt": "media", "supportsAllDrives": "true"})
        return r.content

    async def close(self) -> None:
        await self.client.aclose()


def _explain(r: httpx.Response) -> str:
    try:
        message = r.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        message = r.reason_phrase
    if r.status_code == 404:
        return f"Not found in Google Drive. Is the folder shared with this account? ({message})"
    return f"Google Drive error {r.status_code}: {message}"


def login(settings: Settings) -> str:
    """Opens the browser for Google sign-in and saves the token for later runs."""
    from google_auth_oauthlib.flow import InstalledAppFlow
    client = settings.path(settings.oauth_client_file)
    if not client.exists():
        raise ConnectorError(f"{client} not found. Create an OAuth client (type: Desktop app) in the Google "
                             "Cloud console, download its JSON and save it under this name.")
    credentials = InstalledAppFlow.from_client_secrets_file(str(client), SCOPES).run_local_server(port=0)
    token = settings.path(settings.oauth_token_file)
    token.parent.mkdir(exist_ok=True)
    descriptor = os.open(token, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # only you can read it
    with os.fdopen(descriptor, "w") as f:
        f.write(credentials.to_json())
    return str(token)
