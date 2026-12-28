"""The whole app through its HTTP API: sync, ask, change files, sync again."""
import shutil

import pytest
from fastapi.testclient import TestClient

from answering.llm import LLMError, SentencePicker
from answering.service import EMPTY, NOT_FOUND
from api.main import create_app
from connectors.base import ConnectorError
from connectors.local_folder import LocalFolder
from core.config import ROOT, Settings
from embedding.embedder import HashEmbedder


class CountingEmbedder(HashEmbedder):
    texts = 0

    def documents(self, texts):
        self.texts += len(texts)
        return super().documents(texts)


class CountingLLM(SentencePicker):
    calls, broken = 0, False

    async def answer(self, system, user):
        self.calls += 1
        if self.broken:
            raise LLMError("The language model cannot be reached.")
        return await super().answer(system, user)


class World:
    def __init__(self, tmp_path):
        self.folder = tmp_path / "docs"
        shutil.copytree(ROOT / "sample_docs", self.folder)
        self.embedder, self.llm = CountingEmbedder(), CountingLLM()
        self.settings = Settings(connector="local", local_folder=str(self.folder), data_dir=str(tmp_path / "data"),
                                 embed_provider="hash", embed_model="test", min_score=0.15, vector_store="faiss",
                                 llm_model="none", api_key="", sync_every_minutes=0, chunk_words=150, overlap_words=30, top_k=5)

    def client(self, **kwargs):
        return TestClient(create_app(self.settings, embedder=self.embedder, llm=self.llm, **kwargs))


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def sync(c, **params):
    r = c.post("/sync-drive", params={"wait": True, **params})
    return r.json()


def ask(c, query, **more):
    r = c.post("/ask", json={"query": query, **more})
    assert r.status_code == 200, r.text
    return r.json()


def test_ask_before_sync(world):
    with world.client() as c:
        assert ask(c, "What is our refund policy?")["answer"] == EMPTY


def test_answers_come_from_the_right_document(world):
    with world.client() as c:
        job = sync(c)
        assert job["status"] == "done" and len(job["added"]) == 4 and not job["failed"]
        r = ask(c, "What is our refund policy?")
        assert r["sources"] == ["refund_policy.docx"]
        r = ask(c, "How fast must a suspected data breach be reported?")
        assert "4 hours" in r["answer"] and r["citations"][0]["page"] == 2
        assert ask(c, "Which volcano erupted in Iceland?")["answer"] == NOT_FOUND


def test_nothing_relevant_does_not_ask_the_model(world):
    with world.client() as c:
        sync(c)
        r = ask(c, "zebra quantum volcano")
        assert (r["answer"], r["sources"], world.llm.calls) == (NOT_FOUND, [], 0)


def test_incremental_sync(world):
    with world.client() as c:
        sync(c)
        first = world.embedder.texts
        assert sync(c)["unchanged"] == 4 and world.embedder.texts == first  # nothing was done twice

        f = world.folder / "leave_policy.md"
        f.write_text(f.read_text().replace("24 days", "27 days"))
        (world.folder / "support_sop.txt").unlink()
        (world.folder / "broken.pdf").write_bytes(b"not a pdf")
        (world.folder / "photo.png").write_bytes(b"x")
        job = sync(c)
        assert job["updated"] == ["leave_policy.md"] and job["deleted"] == ["support_sop.txt"]
        assert job["failed"][0]["file_name"] == "broken.pdf" and job["skipped"] == 1 and job["status"] == "done"
        assert (job["chunks_embedded"], job["chunks_reused"]) == (1, 2)  # only the changed section
        assert "27 days" in ask(c, "How many days of annual paid leave?")["answer"]
        assert {d["file_name"] for d in c.get("/documents").json()} == {"compliance_policy.pdf", "leave_policy.md", "refund_policy.docx"}


def test_answer_cache_ends_with_the_next_change(world):
    with world.client() as c:
        sync(c)
        q = "How many days of annual paid leave?"
        assert not ask(c, q)["cached"] and ask(c, q)["cached"] and world.llm.calls == 1
        assert not ask(c, q, use_cache=False)["cached"]
        f = world.folder / "leave_policy.md"
        f.write_text(f.read_text().replace("24 days", "27 days"))
        sync(c)
        r = ask(c, q)
        assert not r["cached"] and "27 days" in r["answer"]


def test_everything_is_there_after_a_restart(world):
    with world.client() as c:
        sync(c)
    with world.client() as c:
        assert ask(c, "Who approves a refund amount?", use_cache=False)["sources"] == ["refund_policy.docx"]
        assert sync(c)["unchanged"] == 4


def test_other_settings_index_everything_again(world):
    with world.client() as c:
        sync(c)
    world.settings.chunk_words = 40
    with world.client() as c:
        assert len(sync(c)["updated"]) == 4


def test_filters(world):
    with world.client() as c:
        sync(c)
        r = ask(c, "How many days?", filters={"file_type": "text", "file_name": "LEAVE"})
        assert r["sources"] == ["leave_policy.md"]
        assert ask(c, "refund", filters={"file_name": "nope"})["answer"] == NOT_FOUND
        assert ask(c, "refund", filters={"modified_after": "2999-01-01T00:00:00Z"})["answer"] == NOT_FOUND
        assert ask(c, "refund", filters={"modified_before": "2999-01-01T00:00:00+05:30"})["sources"]
        assert c.post("/ask", json={"query": "refund", "filters": {"filename": "x"}}).status_code == 422


def test_empty_listing_does_not_wipe_the_index(world):
    with world.client() as c:
        sync(c)
        for f in world.folder.iterdir():
            f.unlink()
        assert sync(c)["status"] == "failed" and len(c.get("/documents").json()) == 4
        assert len(sync(c, allow_empty=True)["deleted"]) == 4 and c.get("/documents").json() == []


def test_background_job_and_one_failing_download(world):
    class Flaky(LocalFolder):
        async def download(self, file):
            if file.file_name == "refund_policy.docx":
                raise ConnectorError("Google Drive error 403: no download")
            return await super().download(file)
    with world.client(new_connector=lambda: Flaky(world.folder)) as c:
        r = c.post("/sync-drive")
        assert r.status_code == 202
        same = c.post("/sync-drive", params={"wait": True}).json()  # a second call joins the running job
        assert c.get(f"/sync-drive/{same['job_id']}").json()["status"] == "done"
        assert len(same["added"]) == 3 and "403" in same["failed"][0]["error"]
        assert c.get("/sync-drive/unknown").status_code == 404


def test_errors_and_key(world):
    world.settings.api_key = "secret"
    with world.client() as c:
        assert c.post("/ask", json={"query": "hello"}).status_code == 401
        assert c.get("/health").status_code == 200
        c.headers["X-API-Key"] = "secret"
        sync(c)
        world.llm.broken = True
        assert c.post("/ask", json={"query": "refund policy"}).status_code == 503
        assert c.post("/ask", json={"query": "  "}).status_code == 422


def test_not_signed_in_says_what_to_do(world):
    world.settings.connector, world.settings.oauth_token_file, world.settings.service_account_file = "gdrive", "nope.json", ""
    with world.client() as c:
        r = c.post("/sync-drive", params={"wait": True})
        assert r.status_code == 502 and "connectors.login" in r.json()["error"]
