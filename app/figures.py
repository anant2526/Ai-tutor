"""Finds the figures inside the uploaded PDF and cuts each one out as a picture.

Textbook diagrams are often hundreds of small lines, not one image file. So we look for a
caption such as 'Fig. 11.9: Reflection of sound', find the drawing just above it,
and take a picture of that part of the page.
"""
import re
from collections import Counter

import pymupdf

CAPTION = re.compile(r"^(?:Fig|Figure|Diagram)\b\.?\s*(\d+(?:[.\-]\d+)*)\s*[:.\-–]?\s*(.*)$", re.I)
STOP_WORDS = set("a an and are as at be by for from in into is it its just of off on one or shown "
                 "both high low large small big some that the their this through to used using which with".split())


def _area(r) -> float:
    return max(r.width, 0) * max(r.height, 0)


def _overlap(a, b) -> float:
    """How much of rectangle a lies inside rectangle b (0 to 1)."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ax1, ay1 = max(ax1, ax0 + 1), max(ay1, ay0 + 1)  # a thin line still needs some area
    w, h = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
    return max(w, 0) * max(h, 0) / ((ax1 - ax0) * (ay1 - ay0))


def _graphics(page) -> list:
    """Rectangles of every image and drawing on the page, without page-sized backgrounds."""
    rects = [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()]
    rects += [pymupdf.Rect(d["rect"]) for d in page.get_drawings()]
    limit = _area(page.rect) * 0.4
    return [r for r in rects if _area(r & page.rect) < limit]


def _rows(page, left, right) -> list[dict]:
    """Printed lines of text between two x positions, from top to bottom."""
    rows = []
    lines = [line for b in page.get_text("dict")["blocks"] for line in b.get("lines", [])]
    for line in sorted(lines, key=lambda n: (n["bbox"][3], n["bbox"][0])):
        box = pymupdf.Rect(line["bbox"])
        text = " ".join("".join(s["text"] for s in line["spans"]).split())
        if not text or not left <= (box.x0 + box.x1) / 2 <= right:
            continue
        if rows and abs(rows[-1]["box"].y1 - box.y1) < 3:
            row = rows[-1]
            if text not in row["text"]:  # skip the copies that make text look bold
                row["text"] = text if row["text"] in text else row["text"] + " " + text
            row["box"] |= box
        else:
            rows.append({"text": text, "box": box})
    return rows


def _end_of_text_above(rows, i) -> float:
    """Bottom of the nearest paragraph above row i. Two long lines together make a paragraph;
    a single line may just be a label inside the figure."""
    def close(n):
        return rows[n + 1]["box"].y0 - rows[n]["box"].y1 < 5

    def long(n):
        return len(rows[n]["text"].split()) >= 5

    for n in range(i - 2, -1, -1):
        if long(n) and long(n + 1) and close(n):
            n += 1
            while n + 1 < i and close(n) and rows[n + 1]["box"].x0 - rows[n]["box"].x0 < 40:
                n += 1  # the paragraph's short last line
            return rows[n]["box"].y1
    return 0


def _nearest_group(parts, labels, bottom) -> list:
    """Walk up from the caption and stop at a big empty gap, to drop things like a page title."""
    kept, top = [], bottom
    boxes = [(r, True) for r in parts] + [(r, False) for r in labels]
    for box, is_graphic in sorted(boxes, key=lambda b: -b[0].y1):
        if top - box.y1 > 30 and kept:
            break
        top = min(top, box.y0)
        if is_graphic:
            kept.append(box)
    return kept


def _caption_text(rows, start) -> str:
    """The caption line plus the lines right under it, until a full stop or a gap."""
    text, last = rows[start]["text"], rows[start]["box"]
    for row in rows[start + 1 : start + 4]:
        if text.endswith(".") or row["box"].y0 - last.y1 > 6:
            break
        text, last = f"{text} {row['text']}", row["box"]
    return text


def _captioned_figures(page, number) -> list[dict]:
    width, middle = page.rect.width, page.rect.width / 2
    graphics, found = _graphics(page), []
    # Try captions in the left column, the right column, and across the full page.
    for name, left, right in (("left", 0, middle), ("right", middle, width), ("full", 0, width)):
        rows = _rows(page, left, right)
        for i, row in enumerate(rows):
            is_wide = row["box"].width > width * 0.6
            if not CAPTION.match(row["text"]) or is_wide != (name == "full"):
                continue
            # The figure sits between the caption and the paragraph above it.
            top = _end_of_text_above(rows, i)
            space = pymupdf.Rect(left, top, right, row["box"].y0)
            parts = [g for g in graphics if _overlap(g, space) > 0.7]
            labels = [r["box"] for r in rows[:i] if r["box"].y0 >= top - 1]
            parts = _nearest_group(parts, labels, row["box"].y0)
            if not parts:
                continue  # a sentence that starts with 'Fig. 11.9', not a real caption
            box = pymupdf.Rect(parts[0])
            for p in parts:
                box |= p
            for label in labels:  # keep words such as 'Wall' that sit next to the drawing
                if _overlap(label, box + (-40, -14, 40, 14)) > 0.6:
                    box |= label
            if box.width >= 50 and box.height >= 30:
                m = CAPTION.match(_caption_text(rows, i))
                found.append({"page": number, "box": (box + (-6, -6, 6, 6)) & space,
                              "label": f"Fig. {m[1]}", "title": m[2].strip(" .") or f"Fig. {m[1]}"})
    return found


def _plain_images(doc) -> list[dict]:
    """For PDFs without captions: every normal-sized image, described by the text around it."""
    uses = Counter(xref for page in doc for xref in {i[0] for i in page.get_images()})
    found = []
    for number, page in enumerate(doc, start=1):
        for info in page.get_image_info(xrefs=True):
            box = pymupdf.Rect(info["bbox"]) & page.rect
            if box.width < 90 or box.height < 70 or _area(box) > _area(page.rect) * 0.8:
                continue  # an icon or a background
            if doc.page_count > 1 and uses[info["xref"]] > 1:
                continue  # a logo or watermark repeated on many pages
            nearby = page.get_textbox(box + (-20, -60, 20, 60))
            words = " ".join(nearby.split())[:300]
            if words:
                found.append({"page": number, "box": box, "label": f"Image on page {number}",
                              "title": " ".join(words.split()[:10])})
    return found


def _mention(label):
    """Matches text that refers to this figure, such as 'as shown in Fig. 11.9'."""
    number = re.escape(label.split()[-1])
    return re.compile(rf"\bFig(?:ure)?\b\.?\s*{number}(?!\.?\d)", re.I)


def _describe(label, title, chapter) -> str:
    """The caption plus up to two sentences from the chapter that mention this figure."""
    if not label.startswith("Fig"):
        return title
    mention = _mention(label)
    sentences = re.split(r"(?<!Fig\.)(?<=[.!?])\s+(?=[A-Z])", chapter)
    return " ".join([title + "."] + [s[:300] for s in sentences if mention.search(s)][:2])


def extract_figures(pdf: bytes, pages: list[dict]) -> list[dict]:
    """Returns one item per figure: metadata plus the picture itself under 'png'."""
    chapter = " ".join(p["text"].replace("\n", " ") for p in pages)
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        found = [f for n, page in enumerate(doc, start=1) for f in _captioned_figures(page, n)]
        found = found or _plain_images(doc)
        figures, seen = [], {}
        for f in found:
            key = f["label"] if f["label"].startswith("Fig") else (f["page"], tuple(f["box"]))
            if key in seen:  # some PDFs contain the same page twice
                seen[key]["pages"] = sorted({*seen[key]["pages"], f["page"]})
                continue
            shown_on = {f["page"]}
            if f["label"].startswith("Fig"):
                shown_on |= {p["page"] for p in pages if _mention(f["label"]).search(p["text"])}
            name = f"fig_{len(figures) + 1:03d}"
            words = re.findall(r"[a-z]{4,}", f["title"].lower())
            figures.append({
                "id": name,
                "filename": f"{name}.png",
                "title": f["title"],
                "label": f["label"],
                "pages": sorted(shown_on),  # pages that show or mention it
                "keywords": list(dict.fromkeys(w for w in words if w not in STOP_WORDS)),
                "description": _describe(f["label"], f["title"], chapter),
                "png": doc[f["page"] - 1].get_pixmap(clip=f["box"], dpi=170).tobytes("png"),
            })
            seen[key] = figures[-1]
    # A word found in many captions ('sound') says nothing about which figure is right.
    common = Counter(k for f in figures for k in f["keywords"])
    for f in figures:
        f["keywords"] = [k for k in f["keywords"] if common[k] <= max(1, len(figures) // 4)]
    return figures
