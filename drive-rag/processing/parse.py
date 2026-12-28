"""File bytes -> a list of text blocks that know their page and whether they are a heading."""
from __future__ import annotations

import io
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from connectors.base import DOCX, GOOGLE_DOC, MARKDOWN, PDF


class ParseError(ValueError):
    pass


@dataclass
class Block:
    text: str
    page: int = 0          # 0 = the format has no pages
    heading: bool = False


# '3. Refunds', '4.2 Who can apply' or 'REFUND POLICY'
NUMBERED = re.compile(r"^(section\s+)?\d{1,2}(\.\d{1,2}){0,3}[.)]?\s+[A-Z][^.!?]{2,70}$", re.I)
CAPITALS = re.compile(r"^[A-Z][A-Z0-9 &/,()\-]{4,70}$")


def clean(text: str) -> str:
    """The same characters for the same things, and no stray spaces."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "").replace("\u00a0", " ")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def looks_like_heading(line: str) -> bool:
    return bool(NUMBERED.match(line) or CAPITALS.match(line)) and len(line.split()) <= 10


def parse(mime_type: str, data: bytes) -> list[Block]:
    try:
        if mime_type == PDF:
            blocks = _pdf(data)
        elif mime_type in (DOCX, GOOGLE_DOC):  # Google Docs arrive exported as Word
            blocks = _docx(data)
        else:
            blocks = _text(data, markdown=mime_type == MARKDOWN)
    except ParseError:
        raise
    except Exception as e:  # damaged files fail in many ways; one of them must not stop a sync
        raise ParseError(f"The file could not be read ({type(e).__name__}).") from e
    blocks = [b for b in blocks if b.text]
    if not any(re.search(r"\w", b.text) for b in blocks):
        raise ParseError("No readable text found. Scanned documents are not supported.")
    return blocks


def _pdf(data: bytes) -> list[Block]:
    import pymupdf
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:
        raise ParseError("The PDF could not be opened. It may be damaged.") from e
    with doc:
        if doc.needs_pass:
            raise ParseError("The PDF is password protected.")
        pages, sizes = [], Counter()
        flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
        for page in doc:
            blocks = []
            for b in page.get_text("dict", flags=flags, sort=True)["blocks"]:
                lines = []
                for line in b.get("lines", []):
                    text = clean("".join(s["text"] for s in line["spans"]))
                    if text:
                        size = round(max(s["size"] for s in line["spans"]), 1)
                        bold = all(s["flags"] & 16 for s in line["spans"] if s["text"].strip())
                        sizes[size] += len(text)
                        middle = (line["bbox"][1] + line["bbox"][3]) / 2 / page.rect.height
                        lines.append((text, size, bold, not 0.1 < middle < 0.9))
                if lines:
                    blocks.append(lines)
            pages.append(blocks)

    normal = sizes.most_common(1)[0][0] if sizes else 0
    # Lines in the top or bottom margin of most pages are headers or footers.
    # 'Page 3 of 9' differs only in its numbers.
    def shape(text):
        return re.sub(r"\d+", "#", text)
    edges = Counter()
    for blocks in pages:
        edges.update({shape(text) for b in blocks for text, _, _, margin in b if margin})
    repeated = {t for t, n in edges.items() if len(pages) >= 3 and n > len(pages) / 2}

    result = []
    for number, blocks in enumerate(pages, start=1):
        for lines in blocks:
            paragraph = []

            def finish():
                if paragraph:
                    # 'compli-' + 'ance' -> 'compliance'
                    result.append(Block(re.sub(r"(?<=[a-z])- (?=[a-z])", "", " ".join(paragraph)), number))
                    paragraph.clear()
            for text, size, bold, margin in lines:
                if margin and (shape(text) in repeated or re.fullmatch(r"(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?", text, re.I)):
                    continue
                short = len(text.split()) <= 12 and not text.endswith((".", ",", ";"))
                if short and (size > normal * 1.12 or (bold and len(lines) <= 2) or looks_like_heading(text)):
                    finish()
                    result.append(Block(text, number, heading=True))
                else:
                    paragraph.append(text)
            finish()
    return result


def _docx(data: bytes) -> list[Block]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as e:
        raise ParseError("The Word document could not be opened. It may be damaged.") from e
    result = []
    for element in document.element.body.iterchildren():  # paragraphs and tables in reading order
        if element.tag.endswith("}p"):
            p = Paragraph(element, document)
            text = clean(p.text)
            style = (p.style.name if p.style is not None else "") or ""
            result.append(Block(text, heading=style.startswith(("Heading", "Title")) or looks_like_heading(text)))
        elif element.tag.endswith("}tbl"):
            rows = [[clean(c.text) for c in row.cells] for row in Table(element, document).rows]
            if len(rows) > 1 and all(rows[0]):  # repeat the column names, so each row makes sense alone
                for row in rows[1:]:
                    result.append(Block("; ".join(f"{h}: {v}" for h, v in zip(rows[0], row) if v) + "."))
            else:
                result += [Block(" | ".join(dict.fromkeys(v for v in row if v))) for row in rows]
    return result


def _text(data: bytes, markdown: bool) -> list[Block]:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = data.decode("utf-16", errors="replace")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252", errors="replace")
    result, paragraph = [], []

    def finish():
        if paragraph:
            result.append(Block(clean(" ".join(paragraph))))
            paragraph.clear()
    for line in text.splitlines():
        line = line.strip()
        title = re.match(r"^#{1,6}\s+(.+?)\s*#*$", line) if markdown else None
        if not line:
            finish()
        elif title or looks_like_heading(line):
            finish()
            result.append(Block(clean(title[1] if title else line), heading=True))
        elif re.match(r"^([-*•]|\d{1,2}[.)])\s", line):  # every list item stays separate
            finish()
            paragraph.append(line)
        elif not re.fullmatch(r"[-=_*]{3,}", line):
            paragraph.append(line)
    finish()
    return result
