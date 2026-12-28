"""SQLite: documents, chunk texts, metadata, embeddings, the keyword index and cached answers.

This is the source of truth. The vector index is only a fast copy of the embeddings and can be
rebuilt from here, so the two can never disagree for long.
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import RLock

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  doc_id TEXT PRIMARY KEY, file_name TEXT, source TEXT, mime_type TEXT, modified_time TEXT,
  checksum TEXT, link TEXT, signature TEXT, synced_at TEXT);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT REFERENCES documents ON DELETE CASCADE,
  position INTEGER, page INTEGER, section TEXT, text TEXT, embedding BLOB);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5(section, text, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB);
CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, answer TEXT);
"""
STOP = set("a an and are as at be by can do does for from how i in is it many me much my of on or our please tell "
           "that the their there these this to us was we what when where which who why will with you your".split())


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Store:
    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()  # one connection shared by the API and the sync
        self.db = sqlite3.connect(folder / "knowledge.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.executescript(SCHEMA)
        self.version = 0  # goes up with every change, so an answer from before a change is not cached after it

    def close(self):
        self.db.close()

    # ---- documents
    def documents(self) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.doc_id) AS chunks "
                                   "FROM documents d ORDER BY file_name").fetchall()
        return [dict(r) for r in rows]

    def replace_document(self, doc: dict, chunks, vectors: np.ndarray) -> list[int]:
        """Stores a document and its chunks in one step: either all of it changes or nothing."""
        with self.lock, self.db:
            self._remove(doc["doc_id"])
            self.db.execute(
                "INSERT INTO documents VALUES (:doc_id, :file_name, :source, :mime_type, :modified_time, "
                ":checksum, :link, :signature, :synced_at)", {**doc, "synced_at": now()})
            ids = []
            for c, v in zip(chunks, vectors):
                row = self.db.execute("INSERT INTO chunks (doc_id, position, page, section, text, embedding) "
                                      "VALUES (?, ?, ?, ?, ?, ?)",
                                      (doc["doc_id"], c.position, c.page, c.section, c.text, v.astype("float32").tobytes()))
                self.db.execute("INSERT INTO words (rowid, section, text) VALUES (?, ?, ?)",
                                (row.lastrowid, c.section, c.text))
                ids.append(row.lastrowid)
            self._changed()
            return ids

    def update_metadata(self, doc: dict):
        """For a renamed or moved file: its text did not change, so its chunks stay."""
        with self.lock, self.db:
            self.db.execute("UPDATE documents SET file_name = :file_name, modified_time = :modified_time, link = :link, "
                            "mime_type = :mime_type, checksum = :checksum WHERE doc_id = :doc_id", doc)
            self._changed()

    def _changed(self):
        """Old answers may be wrong now."""
        self.db.execute("DELETE FROM answers")
        self.version += 1

    def _remove(self, doc_id: str):
        self.db.execute("DELETE FROM words WHERE rowid IN (SELECT id FROM chunks WHERE doc_id = ?)", (doc_id,))
        self.db.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

    def delete_document(self, doc_id: str):
        with self.lock, self.db:
            self._remove(doc_id)
            self._changed()

    # ---- chunks
    def chunks(self, ids: list[int]) -> dict[int, dict]:
        marks = ",".join("?" * len(ids))
        with self.lock:
            rows = self.db.execute(f"SELECT c.id, c.doc_id, c.page, c.section, c.text, d.file_name, d.source, d.link, "
                                   f"d.mime_type, d.modified_time FROM chunks c JOIN documents d USING (doc_id) "
                                   f"WHERE c.id IN ({marks})", ids).fetchall()
        return {r["id"]: dict(r) for r in rows}

    def all_vectors(self, signature: str):
        """(chunk ids, doc ids, vectors) made with the current settings, to rebuild the vector index."""
        with self.lock:
            rows = self.db.execute("SELECT c.id, c.doc_id, c.embedding FROM chunks c JOIN documents d USING (doc_id) "
                                   "WHERE d.signature = ? ORDER BY c.id", (signature,)).fetchall()
        return ([r["id"] for r in rows], [r["doc_id"] for r in rows],
                np.array([np.frombuffer(r["embedding"], "float32") for r in rows]))

    def keyword_search(self, query: str, limit: int, doc_ids=None) -> list[int]:
        """Chunk ids, best BM25 match first. A word in the section title counts double."""
        words = [w for w in re.findall(r"\w+", query.lower()) if w not in STOP and len(w) > 1]
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in dict.fromkeys(words))
        only, values = "", []
        if doc_ids is not None:
            only = f"AND c.doc_id IN ({','.join('?' * len(doc_ids))})"
            values = list(doc_ids)
        with self.lock:
            rows = self.db.execute(f"SELECT c.id FROM words JOIN chunks c ON c.id = words.rowid WHERE words MATCH ? {only} "
                                   f"ORDER BY bm25(words, 2.0, 1.0) LIMIT ?", [match, *values, limit]).fetchall()
        return [r["id"] for r in rows]

    # ---- metadata filters
    def matching_documents(self, filters: dict):
        """Ids of the documents that fit the filters, or None when there is no filter."""
        rules, values = [], []
        for name, sql in (("doc_id", "doc_id = ?"), ("source", "source = ?"), ("modified_after", "modified_time >= ?"),
                          ("modified_before", "modified_time < ?")):
            if filters.get(name):
                rules.append(sql)
                values.append(filters[name])
        if filters.get("file_name"):
            rules.append("instr(lower(file_name), lower(?)) > 0")
            values.append(filters["file_name"])
        if filters.get("mime_types"):
            rules.append(f"mime_type IN ({','.join('?' * len(filters['mime_types']))})")
            values += filters["mime_types"]
        if not rules:
            return None
        with self.lock:
            return [r["doc_id"] for r in self.db.execute(f"SELECT doc_id FROM documents WHERE {' AND '.join(rules)}", values)]

    # ---- caches
    @staticmethod
    def key(*parts) -> str:
        return sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def cached_vectors(self, keys: list[str]) -> dict[str, np.ndarray]:
        found = {}
        with self.lock:
            for i in range(0, len(keys), 500):
                part = keys[i : i + 500]
                for r in self.db.execute(f"SELECT * FROM embeddings WHERE key IN ({','.join('?' * len(part))})", part):
                    found[r["key"]] = np.frombuffer(r["vector"], "float32")
        return found

    def save_vectors(self, items: dict):
        with self.lock, self.db:
            self.db.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?)",
                                [(k, v.astype("float32").tobytes()) for k, v in items.items()])

    def cached_answer(self, key: str):
        with self.lock:
            row = self.db.execute("SELECT answer FROM answers WHERE key = ?", (key,)).fetchone()
        return json.loads(row["answer"]) if row else None

    def save_answer(self, key: str, answer: dict, version: int):
        with self.lock, self.db:
            if version == self.version:
                self.db.execute("INSERT OR REPLACE INTO answers VALUES (?, ?)", (key, json.dumps(answer)))
