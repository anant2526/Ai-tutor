"""Asks the sample questions and writes the real answers to docs/sample_outputs.md.

Start the server and sync first, then run: python -m scripts.run_samples
"""
import json
import os
import sys

import httpx

from core.config import ROOT, Settings

URL = os.getenv("APP_URL", "http://localhost:8000")
QUESTIONS = [
    {"query": "What is our refund policy?"},
    {"query": "What are our company policies on compliance?"},
    {"query": "Who approves a refund of 20,000 rupees?"},
    {"query": "How fast must a data breach be reported?"},
    {"query": "How many unused leave days can I move to the next year?"},
    {"query": "When do we first reply to a P1 ticket?", "filters": {"file_name": "sop"}},
    {"query": "What is the capital of Australia?"},
]


def main():
    client = httpx.Client(base_url=URL, timeout=300, headers={"X-API-Key": Settings().api_key})
    try:
        about = client.get("/health").json()
        out = ["# Sample queries and outputs", "",
               "Written by `python -m scripts.run_samples`. Nothing here was edited by hand.", "",
               f"- Language model: {about['llm']}", f"- Embeddings: {about['embeddings']}",
               f"- Vector store: {about['vector_store']}", f"- Documents from: {about['connector']}", ""]
        for body in QUESTIONS:
            r = client.post("/ask", json={**body, "use_cache": False})
            r.raise_for_status()
            answer = r.json()
            short = {"answer": answer["answer"], "sources": answer["sources"], "citations": [
                {k: c[k] for k in ("number", "file_name", "page", "section", "score")} for c in answer["citations"]]}
            out += [f"## {body['query']}", "", "```json", json.dumps(body, ensure_ascii=False), "```", "",
                    "```json", json.dumps(short, indent=2, ensure_ascii=False), "```", ""]
            print(body["query"], "->", answer["answer"][:100])
    except httpx.HTTPStatusError as e:
        sys.exit(f"The server answered: {e.response.text}")
    except httpx.HTTPError as e:
        sys.exit(f"No answer from {URL} ({type(e).__name__}). Is the server running?")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "sample_outputs.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
