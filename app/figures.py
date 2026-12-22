"""Finds the figures inside the uploaded PDF and cuts each one out as a picture.

Textbook diagrams are often hundreds of small lines, not one image file. So we look for a
caption such as 'Fig. 11.9: Reflection of sound', start at the drawing just above it, and add
everything next to it until we meet a paragraph. Then we take a picture of that area.
"""
import re
from collections import Counter

import numpy as np
import pymupdf

from . import extract

CAPTION = re.compile(r"^(?:Fig|Figure|Diagram)\b\.?\s*(\d+(?:[.\-]\d+)*)\s*[:.\-–]?\s*(.*)$", re.I)
STOP_WORDS = set("a an and are as at be by for from in into is it its just of off on one or shown "
                 "both high low large small big some that the their this through to used using which with".split())


def _area(r) -> float:
    return max(r.width, 0) * max(r.height, 0)


def _picture(page, box) -> bytes:
    return page.get_pixmap(clip=box, dpi=170).tobytes("png")


def _touch(boxes: np.ndarray, box, gap=0.0) -> np.ndarray:
    """Which of these boxes (rows of x0, y0, x1, y1) come within `gap` points of `box`?"""
    return ((boxes[:, 0] < box[2] + gap) & (boxes[:, 2] > box[0] - gap)
            & (boxes[:, 1] < box[3] + gap) & (boxes[:, 3] > box[1] - gap))


def _array(boxes) -> np.ndarray:
    return np.array([tuple(b) for b in boxes], dtype=float).reshape(-1, 4)


def _join(boxes: np.ndarray) -> np.ndarray:
    return np.array([boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()])


def _graphics(page, body: np.ndarray) -> np.ndarray:
    """Every image and drawing, without page backgrounds and tinted boxes behind paragraphs."""
    rects = [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()]
    rects += [pymupdf.Rect(d["rect"]) for d in page.get_drawings()]
    limit, wide, flat = _area(page.rect) * 0.6, page.rect.width * 0.9, page.rect.height * 0.12
    boxes = _array(r for r in rects if _area(r & page.rect) < limit
                   and not (r.width > wide and r.height < flat))  # a decorative header or footer
    keep = [np.count_nonzero(_touch(body, b, -1)) < 3 for b in boxes] if len(body) else [True] * len(boxes)
    return boxes[np.array(keep, dtype=bool)]


def _is_paragraph(line, lines, style) -> bool:
    """Normal text, as opposed to a label inside a figure."""
    needed = 3 if line["font"] == style[0] else 5  # words; labels are usually in another font
    if len(line["text"].split()) < needed:
        return False
    if (line["font"], line["size"]) == style:
        return True
    x0, y0, _, y1 = line["box"]  # other styles: long lines stacked on each other
    return any(o is not line and (o["font"], o["size"]) == (line["font"], line["size"])
               and len(o["text"].split()) >= needed and abs(o["box"][0] - x0) < 20
               and (abs(o["box"][1] - y1) < 5 or abs(o["box"][3] - y0) < 5) for o in lines)


def _ends_paragraph(line, paragraphs) -> bool:
    """Is this the short last line of a paragraph?"""
    x0, y0 = line["box"][:2]
    return any((p["font"], p["size"]) == (line["font"], line["size"]) and abs(p["box"][0] - x0) < 20
               and -2 < y0 - p["box"][3] < 5 for p in paragraphs)


def _caption(lines, n) -> tuple[str, np.ndarray]:
    """The caption's full text and box: this line plus the lines right under it in the same font."""
    text, box = lines[n]["text"], np.array(lines[n]["box"], dtype=float)
    style = (lines[n]["font"], lines[n]["size"])
    # Some PDFs print 'Fig. 1.2:' and the rest of the same row as separate pieces.
    for line in sorted(lines, key=lambda line: line["box"][0]):
        x0, y0, x1, y1 = line["box"]
        if abs(y1 - box[3]) < 3 and -5 < x0 - box[2] < 15 and line["text"] not in text:
            text, box = f"{text} {line['text']}", _join(np.array([box, line["box"]]))
            style = (line["font"], line["size"])
    below = sorted((line for line in lines if line["box"][1] > box[1] + 3), key=lambda line: line["box"][1])
    for line in below:
        x0, y0, x1, y1 = line["box"]
        if y0 - box[3] > 6 or text.endswith("."):
            break
        middle = (x0 + x1) / 2
        if (line["font"], line["size"]) == style and box[0] - 15 < middle < box[2] + 15 and not CAPTION.match(line["text"]):
            text, box = f"{text} {line['text']}", _join(np.array([box, line["box"]]))
    return text, box


def _grow(caption, graphics, labels, walls):
    """The picture above a caption. Start with the nearest graphic and keep adding what is next to
    it, but never cross a wall (a paragraph or another caption)."""
    def blocked(box):
        return len(walls) > 0 and bool(_touch(walls, box, -1.5).any())

    gap = caption[1] - graphics[:, 3]
    beside = (graphics[:, 0] < caption[2]) & (graphics[:, 2] > caption[0])
    above = np.flatnonzero(beside & (gap > -40) & (gap < 60) & (graphics[:, 1] < caption[1] - 20))
    parts = np.vstack([graphics, labels]) if len(labels) else graphics
    parts = parts[(parts[:, 3] < caption[1] + 40) & (parts[:, 1] < caption[1] - 2)]
    best, tried = None, np.zeros(len(graphics), dtype=bool)
    for n in above[np.argsort(gap[above])]:
        between = np.array([max(graphics[n, 0], caption[0]), graphics[n, 3], min(graphics[n, 2], caption[2]), caption[1]])
        if tried[n] or blocked(graphics[n]) or (between[3] - between[1] > 3 and blocked(between)):
            continue
        box = _spread(graphics[n].copy(), parts, blocked)
        tried |= ((graphics[:, 0] >= box[0]) & (graphics[:, 1] >= box[1])
                  & (graphics[:, 2] <= box[2]) & (graphics[:, 3] <= box[3]))
        if box[2] - box[0] >= 40 and box[3] - box[1] >= 25:  # smaller ones are decoration, so go on
            best = box
            break
    return best


def _spread(box, parts, blocked):
    """Keep adding everything close to the box (13 points, or 28 upwards) without crossing a wall."""
    refused = np.zeros(len(parts), dtype=bool)
    while True:
        inside = ((parts[:, 0] >= box[0]) & (parts[:, 1] >= box[1]) & (parts[:, 2] <= box[2]) & (parts[:, 3] <= box[3]))
        reach = box - np.array([0, 15, 0, 0])  # look further up: two graphs are often stacked
        new = np.flatnonzero(_touch(parts, reach, 13) & ~inside & ~refused)
        if not len(new):
            return box
        together = _join(np.vstack([box, parts[new]]))
        if not blocked(together):
            box = together
            continue
        for n in new:  # one of them crosses a wall, so add them one by one
            wider = _join(np.vstack([box, parts[n]]))
            if blocked(wider):
                refused[n] = True
            else:
                box = wider


def page_figures(page, blocks, number) -> list[dict]:
    lines = extract.styled_lines(blocks)
    if not any(CAPTION.match(line["text"]) for line in lines):
        return []  # most pages have no caption, so skip the slow part
    body_style = extract.body_style(lines)

    def is_body(line):
        return (line["font"], line["size"]) == body_style

    starts = []  # captions: 'Fig. 1.2: ...', or 'Figure 3. ...' printed in a font of its own
    for n, line in enumerate(lines):
        m = CAPTION.match(line["text"])
        if m and (re.match(r"\S+\s*[\d.\-]+\s*:", line["text"]) or not is_body(line)):
            starts.append(n)
    captions, seen = [], set()
    # A colon means a real caption. After that, take the longest copy of overprinted text.
    for n in sorted(starts, key=lambda n: (":" not in lines[n]["text"][:16], -len(lines[n]["text"]))):
        text, box = _caption(lines, n)
        label = CAPTION.match(text)[1]
        if label not in seen:
            seen.add(label)
            captions.append((label, text, box))

    boxes = _array(box for _, _, box in captions)
    others = [line for line in lines if not (len(boxes) and _touch(boxes, line["box"], -1).any())]
    paragraphs = [line for line in others if _is_paragraph(line, lines, body_style)]
    paragraphs += [line for line in others if line not in paragraphs and _ends_paragraph(line, paragraphs)]
    body = _array(line["box"] for line in paragraphs)
    labels = _array(line["box"] for line in others if line not in paragraphs and not is_body(line)
                    and len(line["text"]) < 60 and line["box"][3] > page.rect.height * 0.09)
    graphics, found = _graphics(page, body), []
    for n, (label, text, box) in enumerate(captions):
        walls = np.vstack([body, np.delete(boxes, n, axis=0)])
        for m, other in enumerate(boxes):  # figures side by side: a wall halfway between captions
            if m != n and abs(other[3] - box[3]) < 40 and (other[0] > box[2] or other[2] < box[0]):
                x = (box[2] + other[0]) / 2 if other[0] > box[2] else (other[2] + box[0]) / 2
                walls = np.vstack([walls, [x - 2, box[1] - 60, x + 2, box[1]]])
        area = _grow(box, graphics, labels, walls) if len(graphics) else None
        if area is None:
            continue
        padded = area + np.array([-5, -5, 5, 5])
        if len(body) and _touch(body, padded, -1).any():
            padded = area  # no margin where a paragraph is right next to the figure
        clip = pymupdf.Rect(padded[0], padded[1], padded[2], min(padded[3], box[1])) & page.rect
        title = CAPTION.match(text)[2].strip(" .") or f"Fig. {label}"
        found.append({"page": number, "label": f"Fig. {label}", "title": title,
                      "png": _picture(page, clip), "y": (box[1], box[0])})
    found.sort(key=lambda f: f.pop("y"))
    return found


def plain_images(doc) -> list[dict]:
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
                found.append({"page": number, "png": _picture(page, box), "label": f"Image on page {number}",
                              "title": " ".join(words.split()[:10])})
    return found


MENTION = re.compile(r"\bFig(?:ure)?s?\b\.?\s*(\d+(?:[.\-]\d+)*)(?!\s*:)", re.I)


def _mentions(pages) -> tuple[dict, dict]:
    """One pass over the book: figure number -> sentences that mention it, and their pages."""
    sentences, shown_on = {}, {}
    for p in pages:
        for sentence in re.split(r"(?<!Fig\.)(?<=[.!?])\s+(?=[A-Z])", p["text"].replace("\n", " ")):
            for number in set(MENTION.findall(sentence)):
                sentences.setdefault(number, []).append((p["page"], sentence[:300]))
                shown_on.setdefault(number, set()).add(p["page"])
    return sentences, shown_on


def finish(found: list[dict], pages: list[dict]) -> list[dict]:
    """Adds id, filename, keywords, description and pages to the figures that were found."""
    sentences, shown_on = _mentions(pages)
    figures, seen = [], {}
    for f in found:
        key = (f["label"], f["title"])  # chapters may each have their own 'Fig. 1'
        if key in seen:  # some PDFs contain the same page twice
            seen[key]["pages"] = sorted({*seen[key]["pages"], f["page"]})
            continue
        number, description, near = f["label"].split()[-1], f["title"], {f["page"]}
        if f["label"].startswith("Fig"):
            # Only text within 5 pages, so 'Fig. 1' of another chapter is not mixed in.
            nearby = [s for page, s in sentences.get(number, []) if abs(page - f["page"]) <= 5]
            near |= {page for page in shown_on.get(number, ()) if abs(page - f["page"]) <= 5}
            description = " ".join([f["title"] + "."] + nearby[:2])
        name = f"fig_{len(figures) + 1:03d}"
        words = re.findall(r"[a-z]{4,}", f["title"].lower())
        figures.append({
            "id": name,
            "filename": f"{name}.png",
            "title": f["title"],
            "label": f["label"],
            "pages": sorted(near),  # pages that show or mention it
            "keywords": list(dict.fromkeys(w for w in words if w not in STOP_WORDS)),
            "description": description,
            "png": f["png"],
        })
        seen[key] = figures[-1]
    # A word found in many captions ('sound') says nothing about which figure is right.
    common = Counter(k for f in figures for k in f["keywords"])
    for f in figures:
        f["keywords"] = [k for k in f["keywords"] if common[k] <= max(1, len(figures) // 4)]
    return figures


def extract_figures(pdf, pages: list[dict]) -> list[dict]:
    """Figures only, one page after another. The app uses reader.read_pdf, which is faster."""
    with extract.open_pdf(pdf) as doc:
        found = [f for n, page in enumerate(doc, start=1)
                 for f in page_figures(page, extract.text_blocks(page), n)]
        return finish(found or plain_images(doc), pages)
