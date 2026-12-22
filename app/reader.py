"""Reads a whole PDF: text, headings and figures, using several processor cores for big files.

Pages do not depend on each other, so a 100-page PDF can be split into parts that are read at
the same time. Each part runs in its own process, because PyMuPDF must not be used from two
threads at once.
"""
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import pymupdf

from . import extract, figures

PART = 10            # pages per part
PARALLEL_FROM = 30   # smaller PDFs are faster without starting extra processes


def _read_part(path: str, start: int, end: int) -> list[dict]:
    with pymupdf.open(path) as doc:
        result = []
        for i in range(start, end):
            page = doc[i]
            blocks = extract.text_blocks(page)  # the slow step, so it is done once and shared
            result.append({"page": i + 1, "lines": extract.page_lines(page, blocks),
                           "figures": figures.page_figures(page, blocks, i + 1)})
        return result


def read_pdf(path: str, parallel: bool = False, on_progress=lambda done, total: None):
    """Returns (pages, figures). Raises ValueError if the PDF cannot be used."""
    with extract.open_pdf(path) as doc:
        total = doc.page_count
        contents = doc.get_toc()
    parts = [(path, s, min(s + PART, total)) for s in range(0, total, PART)]
    cores = min(4, os.cpu_count() or 1, len(parts))
    results, done = {}, 0
    if parallel and total >= PARALLEL_FROM and cores > 1:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(cores, mp_context=context) as pool:
            jobs = {pool.submit(_read_part, *part): part for part in parts}
            for job in as_completed(jobs):
                results[jobs[job][1]] = job.result()
                done += jobs[job][2] - jobs[job][1]
                on_progress(done, total)
    else:
        for part in parts:
            results[part[1]] = _read_part(*part)
            done += part[2] - part[1]
            on_progress(done, total)

    raw = [page for start in sorted(results) for page in results[start]]
    pages = extract.build_pages(raw, contents)
    found = [f for page in raw for f in page["figures"]]
    if not found:
        with extract.open_pdf(path) as doc:
            found = figures.plain_images(doc)
    return pages, figures.finish(found, pages)
