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


CONTENTS_LINE = re.compile(r"(\.\s?){4,}\s*\d+$")  # 'Branching ........ 63'


def open_pdf(pdf):
    """pdf is a file path or raw bytes."""
    try:
        doc = pymupdf.open(stream=pdf, filetype="pdf") if isinstance(pdf, bytes) else pymupdf.open(pdf)
    except Exception as e:
        raise ValueError("This PDF could not be opened. It may be damaged.") from e
    if doc.needs_pass:
        doc.close()
        raise ValueError("This PDF is password protected.")
    return doc


def text_blocks(page) -> list[dict]:
    """The page's text with positions. Leaving the picture data out makes this much faster."""
    return page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]


def has_two_columns(page, blocks) -> bool:
    """In a one-column page, most long lines cross the middle of the page."""
    middle = page.rect.width / 2
    boxes = [line["bbox"] for b in blocks for line in b.get("lines", [])]
    long = [b for b in boxes if b[2] - b[0] > page.rect.width * 0.25]
    crossing = sum(b[0] < middle - 20 and b[2] > middle + 20 for b in long)
    return crossing <= len(long) * 0.4


def _pieces(page, blocks) -> list[tuple]:
    """Every useful piece of text as (column, y, x, text)."""
    width, height = page.rect.width, page.rect.height
    two_columns = has_two_columns(page, blocks)
    pieces = []
    for block in blocks:
        for line in block.get("lines", []):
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
            pieces.append((1 if two_columns and x >= width / 2 - 20 else 0, y, x, text))
    return pieces


def page_lines(page, blocks) -> list[str]:
    """Reading order: the whole left column from top to bottom, then the right column."""
    rows = []  # each row is [column, y, [(x, text), ...]]
    for column, y, x, text in sorted(_pieces(page, blocks)):
        if rows and rows[-1][0] == column and y - rows[-1][1] < 3:
            rows[-1][2].append((x, text))  # same height = same printed line
        else:
            rows.append([column, y, [(x, text)]])
    return [" ".join(text for _, text in sorted(parts)) for _, _, parts in rows]


def build_pages(raw: list[dict], contents: list) -> list[dict]:
    """[{"page", "lines"}] -> [{"page", "text", "headings"}], without repeats and contents pages.

    contents is the PDF's own bookmark list. It gives exact headings for books that do not
    number them, such as 'What is Version Control?'.
    """
    headings = {}
    for _, title, page in contents:
        headings.setdefault(page, []).append(" ".join(title.split()))
    pages, seen = [], set()
    for p in raw:
        lines = p["lines"]
        text = "\n".join(lines)
        is_contents = sum(bool(CONTENTS_LINE.search(line)) for line in lines) >= 8
        if not lines or is_contents or text in seen:  # some PDFs contain the same page twice
            continue
        seen.add(text)
        pages.append({"page": p["page"], "text": text, "headings": headings.get(p["page"], [])})
    if sum(len(p["text"]) for p in pages) < 200:
        raise ValueError("No readable text found. Scanned PDFs are not supported.")
    return pages


def extract_pages(pdf) -> list[dict]:
    """Text only, one page after another. The app uses reader.read_pdf, which adds figures."""
    with open_pdf(pdf) as doc:
        raw = [{"page": n, "lines": page_lines(page, text_blocks(page))} for n, page in enumerate(doc, start=1)]
        return build_pages(raw, doc.get_toc())
