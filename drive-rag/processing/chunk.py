"""Text blocks -> chunks.

A chunk never mixes two sections, ends at a sentence, and repeats the last sentences of the
chunk before it. It keeps its section title and page, so an answer can say where it came from.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .parse import Block

SENTENCE = re.compile(r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bNo\.)(?<!\bRs\.)(?<=[.!?])\s+(?=[\"'(A-Z0-9])")


@dataclass
class Chunk:
    text: str
    section: str
    page: int
    position: int

    @property
    def search_text(self) -> str:
        """What gets embedded. The section title often holds the word people ask for."""
        return f"{self.section}\n{self.text}" if self.section else self.text


def _count(sentences) -> int:
    return sum(len(text.split()) for text, _ in sentences)


def _sentences(block: Block, limit: int):
    for sentence in SENTENCE.split(block.text):
        words = sentence.split()
        for i in range(0, len(words), limit):  # a 'sentence' longer than a whole chunk is cut
            yield " ".join(words[i : i + limit]), block.page


def _tail(sentences, overlap: int):
    tail = []
    for item in reversed(sentences):
        if _count(tail) >= overlap or _count(tail + [item]) > overlap * 2:
            break
        tail.insert(0, item)
    return tail


def chunk(blocks: list[Block], words: int = 150, overlap: int = 30) -> list[Chunk]:
    chunks: list[Chunk] = []
    section, current, has_new = "", [], False

    def save():
        if has_new:
            chunks.append(Chunk(" ".join(t for t, _ in current), section, current[0][1], len(chunks)))

    for block in blocks:
        if block.heading:
            save()
            # Two headings in a row, such as a title and its first section, are joined.
            joined = section and not has_new and not current and len(section) + len(block.text) < 120
            section = f"{section} > {block.text}" if joined else block.text
            current, has_new = [], False
            continue
        for sentence in _sentences(block, words):
            if has_new and _count(current + [sentence]) > words:
                save()
                current, has_new = _tail(current, overlap), False
            current.append(sentence)
            has_new = True
    save()
    if not chunks and section:  # a document that has only headings
        chunks.append(Chunk(section, "", blocks[0].page, 0))
    return chunks
