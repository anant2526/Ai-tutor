"""Parsing, chunking, embedding requests and the vector stores."""
import io
import json

import docx
import httpx
import numpy as np
import pymupdf
import pytest

from answering.service import AnswerService
from connectors.base import DOCX, MARKDOWN, PDF, TEXT
from embedding.embedder import OllamaEmbedder
from processing.chunk import chunk
from processing.parse import Block, ParseError, parse
from search.vectors import FaissIndex, OpenSearchIndex


def test_pdf_headers_page_numbers_and_split_words():
    pdf = pymupdf.open()
    for n in range(1, 5):
        page = pdf.new_page()
        page.insert_text((72, 40), "Internal document")
        page.insert_text((72, 100), f"Rule {n}", fontsize=18)
        page.insert_text((72, 130), ["This is about compli-", f"ance in case {n}."])
        page.insert_text((72, 800), f"Page {n} of 4")
    blocks = parse(PDF, pdf.tobytes())
    assert [b.text for b in blocks if b.page == 2] == ["Rule 2", "This is about compliance in case 2."]
    assert blocks[0].heading and not blocks[1].heading


def test_word_table_rows_keep_their_column_names():
    d = docx.Document()
    d.add_heading("Limits", 1)
    t = d.add_table(rows=2, cols=2)
    for cell, text in zip([*t.rows[0].cells, *t.rows[1].cells], ["Amount", "Who", "5,000", "Agent"]):
        cell.text = text
    f = io.BytesIO()
    d.save(f)
    assert parse(DOCX, f.getvalue()) == [Block("Limits", heading=True), Block("Amount: 5,000; Who: Agent.")]


def test_text_encodings_and_bad_files():
    assert parse(TEXT, "Café".encode("cp1252"))[0].text == "Café"
    assert parse(TEXT, "Café".encode("utf-16"))[0].text == "Café"
    assert parse(MARKDOWN, b"## Leave\ntext")[0] == Block("Leave", heading=True)
    for mime, data in ((PDF, b"not a pdf"), (DOCX, b"nothing"), (TEXT, b"  \n")):
        with pytest.raises(ParseError):
            parse(mime, data)


def test_chunks_overlap_and_stay_inside_their_section():
    text = " ".join(f"Sentence number {i} has seven words here." for i in range(40))
    chunks = chunk([Block("One", 1, True), Block(text, 1), Block("Two", 2, True), Block("Short text.", 2)], 60, 14)
    assert all(len(c.text.split()) <= 60 for c in chunks)
    assert {c.section for c in chunks} == {"One", "Two"} and chunks[-1].text == "Short text." and chunks[-1].page == 2
    for a, b in zip(chunks[:-2], chunks[1:-1]):
        assert a.text.split(". ")[-1].rstrip(".") in b.text  # the last sentence is repeated
    joined = " ".join(c.text for c in chunks)
    assert all(f"number {i} has" in joined for i in range(40))  # nothing is lost
    assert chunk([Block("word " * 500)], 60, 14)  # one endless 'sentence' does not hang


def test_ollama_batches_and_prefixes():
    sent = []

    def handler(r):
        sent.append(json.loads(r.content)["input"])
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0]] * len(sent[-1])})
    e = OllamaEmbedder("nomic-embed-text", 2, "http://x", httpx.MockTransport(handler))
    assert np.allclose(e.documents(["a", "b", "c"]), [[0.6, 0.8]] * 3)
    e.query("q")
    assert sent == [["search_document: a", "search_document: b"], ["search_document: c"], ["search_query: q"]]


def test_faiss_filter_replace_and_delete():
    f, v = FaissIndex(), np.eye(3, dtype="float32")
    assert f.search(v[0], 3) == []
    f.add("a", [1, 2], v[:2])
    f.add("b", [3], v[2:])
    assert f.search(v[0], 1) == [(1, 1.0)]
    assert [i for i, _ in f.search(v[0], 3, ["b"])] == [3] and f.search(v[0], 3, ["gone"]) == []
    f.add("a", [4], v[:1])
    assert sorted(i for i, _ in f.search(v[0], 9)) == [3, 4]
    f.delete("a")
    f.delete("a")
    assert [i for i, _ in f.search(v[0], 9)] == [3]


def test_opensearch_requests():
    """Only the shape of the requests: this does not replace a try with a real server."""
    calls = []

    def handler(r):
        calls.append((r.method, r.url.path, r.content))
        if r.method == "HEAD":
            return httpx.Response(404)
        if r.url.path.endswith("_search"):
            return httpx.Response(200, json={"hits": {"hits": [{"_id": "7", "_score": 0.9}]}})
        return httpx.Response(200, json={"errors": False})
    o = OpenSearchIndex("http://x", "chunks", httpx.MockTransport(handler))
    o.add("a", [7], np.array([[1, 0]], dtype="float32"))
    assert [c[:2] for c in calls] == [("POST", "/chunks/_delete_by_query"), ("HEAD", "/chunks"), ("PUT", "/chunks"), ("POST", "/chunks/_bulk")]
    (found, score), = o.search(np.array([1, 0]), 5, ["a"])
    assert found == 7 and abs(score - 0.8) < 1e-9
    assert json.loads(calls[-1][2])["query"]["knn"]["embedding"]["filter"] == {"terms": {"doc_id": ["a"]}}


def test_only_cited_passages_become_sources():
    chunks = [{"doc_id": n, "file_name": n, "source": "gdrive", "page": 0, "section": "", "link": "", "score": 1, "text": "t"}
              for n in ("a.pdf", "b.pdf", "c.pdf")]
    service = AnswerService(None, None, None, None, None)
    r = service._cite("Yes [1, 3]. Invented [9].", chunks)
    assert r["answer"] == "Yes [1][3]. Invented." and r["sources"] == ["a.pdf", "c.pdf"]
    assert len(service._cite("Yes.", chunks)["sources"]) == 3


def test_chat_model_request_and_errors():
    import asyncio

    from answering.llm import ChatModel, LLMError
    from core.config import Settings
    settings = Settings(llm_base_url="http://x/v1", llm_model="m", llm_api_key="k")

    def handler(r):
        body = json.loads(r.content)
        assert r.url.path == "/v1/chat/completions" and r.headers["Authorization"] == "Bearer k" and body["model"] == "m"
        if body["messages"][1]["content"] == "limit":
            return httpx.Response(429)
        return httpx.Response(200, json={"choices": [{"message": {"content": " Yes [1] "}}]})
    model = ChatModel(settings, httpx.MockTransport(handler))
    assert asyncio.run(model.answer("s", "u")) == "Yes [1]"
    with pytest.raises(LLMError, match="rate limit"):
        asyncio.run(model.answer("s", "limit"))
