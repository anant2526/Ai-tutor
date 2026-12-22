"""PDF -> clean text, page by page, in the order a person would read it."""
import re

import pymupdf

# Running headers and footers, removed wherever they are a whole piece of text.
HEADER = re.compile(r"^(Reprint\s+\d{4}-\d{2}|(SCIENCE|SOUND|OUND)(\s+(SCIENCE|SOUND|OUND))*)$")
# Page numbers, removed ONLY near the top or bottom edge. Elsewhere a small number
# may be real data, such as a speed in a table, so we keep it.
PAGE_NUMBER = re.compile(r"^((\d{1,3}|SCIENCE|SOUND)\s*)+$")
# The same phrase printed 3+ times in a row: 'Fig. 11.7: Fig. 11.7: Fig. 11.7:'
REPEATED = re.compile(r"(\S.{2,60}?)(?:\s*\1){2,}")


def _pieces(page) -> list[tuple]:
    """Every useful piece of text as (column, y, x, text)."""
    width, height = page.rect.width, page.rect.height
    pieces = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):  # image blocks have no lines
            text = " ".join("".join(s["text"] for s in line["spans"]).split())
            text = REPEATED.sub(r"\1", text)
            x = line["bbox"][0]
            y = line["spans"][0]["origin"][1]  # the line the letters sit on
            near_edge = y < height * 0.1 or y > height * 0.9
            if not text or HEADER.match(text) or (near_edge and PAGE_NUMBER.match(text)):
                continue
            if any(t == text and abs(px - x) < 3 and abs(py - y) < 3 for _, py, px, t in pieces):
                continue  # same words on the same spot = bold effect, not new text
            # Text starting in the left half, including a full-width title, counts as left.
            pieces.append((0 if x < width / 2 - 20 else 1, y, x, text))
    return pieces


def _page_lines(page) -> list[str]:
    """Reading order: the whole left column from top to bottom, then the right column."""
    rows = []  # each row is [column, y, [(x, text), ...]]
    for column, y, x, text in sorted(_pieces(page)):
        if rows and rows[-1][0] == column and y - rows[-1][1] < 3:
            rows[-1][2].append((x, text))  # same height = same printed line
        else:
            rows.append([column, y, [(x, text)]])
    return [" ".join(text for _, text in sorted(parts)) for _, _, parts in rows]


def extract_pages(pdf) -> list[dict]:
    """pdf is a file path or raw bytes. Returns [{"page": 1, "text": "..."}, ...]."""
    try:
        doc = pymupdf.open(stream=pdf, filetype="pdf") if isinstance(pdf, bytes) else pymupdf.open(pdf)
    except Exception as e:
        raise ValueError("This PDF could not be opened. It may be damaged.") from e
    with doc:
        if doc.needs_pass:
            raise ValueError("This PDF is password protected.")
        pages = []
        for number, page in enumerate(doc, start=1):
            lines = _page_lines(page)
            # Some PDFs contain the same page twice. A copy would only crowd the search.
            if lines and "\n".join(lines) not in [p["text"] for p in pages]:
                pages.append({"page": number, "text": "\n".join(lines)})
    if sum(len(p["text"]) for p in pages) < 200:
        raise ValueError("No readable text found. Scanned PDFs are not supported.")
    return pages
