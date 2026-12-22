"""Picks the one picture that fits an answer, or none. The model never looks at a picture.

There are two sources:
A. Supplied diagrams (data/images.json). Used when the QUESTION names one: 'school bell'.
B. Figures cut out of the uploaded PDF. A figure must pass three checks:
1. The section being explained refers to it, for example 'as shown in Fig. 11.9'.
2. The question or answer uses a main word from its caption.
3. Its similarity score reaches IMG_MIN_SIM.
"""
import json
import logging
import re

import numpy as np

from . import config as C, llm
from .search import words


log = logging.getLogger("uvicorn.error")


def supplied_images(chapter: str) -> list[dict]:
    """The supplied diagrams whose topic appears in this chapter. Another chapter gets none."""
    found = []
    for item in json.loads(C.IMAGES_JSON.read_text(encoding="utf-8")):
        if not (C.IMAGE_DIR / item["filename"]).exists():
            log.warning("Image skipped, file missing: static/images/%s", item["filename"])
        elif re.search(rf"\b{re.escape(item['topic'])}", chapter, re.I):
            found.append({**item, "supplied": True, "label": "Diagram", "pages": []})
    return found


def embed_images(items: list[dict]) -> np.ndarray:
    return llm.embed([
        f"search_document: {i['title']}. {', '.join(i['keywords'])}. {i['description']}" for i in items
    ])


def supplied_match(question, items, vectors):
    """The supplied diagram that the question names, or None."""
    named = [n for n, i in enumerate(items) if i.get("supplied") and keyword_hits(i, question)]
    if not named:
        return None
    q = llm.embed(["search_query: " + question])[0]
    return items[max(named, key=lambda n: float(vectors[n] @ q))]


def caption_match(question, items, asked=True):
    """For 'diagram of human ear': the figure whose caption has every main word of the question.

    Note the direction. The question must fit inside the caption, never the other way round:
    'uses of multiple reflection of sound' must not match the caption 'Reflection of sound'.
    """
    wanted = set(words(question))
    if len(wanted) < (1 if asked else 2):  # one word like 'sound' fits too many captions
        return None
    fits = [i for i in items if not i.get("supplied") and wanted <= set(words(i["title"]))]
    return min(fits, key=lambda i: len(i["title"]), default=None)  # the shortest is the closest


def in_topic(item: dict, topic_chunks: list[dict]) -> bool:
    """Does the section being explained refer to this figure?"""
    if not item["label"].startswith("Fig"):  # an image without a caption: compare pages instead
        return any(set(item["pages"]) & set(c["pages"]) for c in topic_chunks)
    number = re.escape(item["label"].split()[-1])
    mention = re.compile(rf"\bFig(?:ure)?\b\.?\s*{number}(?!\.?\d)", re.I)
    # The page check keeps 'Fig. 1' of one chapter apart from 'Fig. 1' of another.
    return any(mention.search(c["text"]) and set(item["pages"]) & set(c["pages"]) for c in topic_chunks)


def keyword_hits(item: dict, text: str) -> int:
    """How many caption words appear in the text. 'megaphone' also matches 'megaphones'."""
    return sum(bool(re.search(rf"\b{re.escape(k.rstrip('s'))}(s|es)?\b", text, re.I))
               for k in item["keywords"])


def pick_image(question, answer, items, vectors, topic_chunks, asked=False):
    """The best figure from the PDF as (figure or None, best score).

    asked: the student asked for a diagram, so any figure of this section is welcome.
    """
    text = f"{question} {answer}"
    fits = [n for n, item in enumerate(items)
            if not item.get("supplied") and in_topic(item, topic_chunks) and (asked or keyword_hits(item, text))]
    if not fits:
        return None, None  # this topic has no diagram, so show none
    q, a = llm.embed(["search_query: " + question, "search_query: " + answer[:500]])
    scores = 0.6 * (vectors[fits] @ q) + 0.4 * (vectors[fits] @ a)
    # Small bonuses for caption words. A word from the question itself counts more.
    scores += [0.03 * min(keyword_hits(items[n], text), 3)
               + 0.05 * min(keyword_hits(items[n], question), 2) for n in fits]
    best = int(np.argmax(scores))
    score = round(float(scores[best]), 3)
    return (items[fits[best]] if asked or score >= C.IMG_MIN_SIM else None), score
