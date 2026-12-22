"""Clean pages -> overlapping chunks that remember their page and section."""
import re

from . import config as C

# Split after . ! ? but not after 'Fig.' or 'Eq.', which are not sentence ends.
SENTENCE = re.compile(r"(?<!Fig\.)(?<!Eq\.)(?<=[.!?])\s+(?=[A-Z0-9(])")
HEADING = re.compile(r"^\d{1,2}\.\d{1,2}(\.\d{1,2})?\s+[A-Z].{2,80}$")  # '11.2 Propagation of Sound'
SUMMARY = re.compile(r"^((what you have )?learnt|summary|key points)$", re.I)
EXERCISES = re.compile(r"^(exercises?|review questions|revise,? reflect,? refine)$", re.I)  # questions without answers
QUESTION_BOX = re.compile(r"^(Q\s*)?(Q?uestions?|In-?text questions?)$", re.I)
END_PAGES = 3   # a summary or exercise part never runs longer than this
MIN_WORDS = 15  # anything shorter is not worth storing


def _listed_heading(line, headings):
    """The bookmark title that this line is (or starts), or None."""
    for title in headings:
        if line == title or (len(line.split()) >= 4 and title.startswith(line)):
            return title
    return None


def _count(sentences) -> int:
    return sum(len(text.split()) for text, _ in sentences)


def _sentences(lines, limit):
    """Join wrapped lines, split into sentences, and cut any 'sentence' longer than the limit."""
    for s in SENTENCE.split(" ".join(lines)):
        words = s.split()
        for i in range(0, len(words), limit):
            yield " ".join(words[i : i + limit])


def _tail(sentences, overlap_words):
    """The last few sentences, repeated in the next chunk so an idea is not cut in half."""
    tail = []
    for item in reversed(sentences):
        if _count(tail) >= overlap_words or _count(tail + [item]) > overlap_words * 2:
            break
        tail.insert(0, item)
    return tail


def _without_question_boxes(lines) -> list[str]:
    """Drop the 'Questions' boxes inside a chapter. They ask things without answering them, so
    a box such as 'Explain how sound is produced by your school bell' would win the search
    and leave the model with nothing to answer from."""
    kept, in_box, finished = [], False, False
    for line in lines:
        if in_box and line.startswith("Q "):  # the big decorative Q stuck to a question
            line = line[2:]
        numbered = re.match(r"^(\d{1,2}\.|\([a-z]\))\s", line)
        if QUESTION_BOX.match(line):
            in_box, finished = True, False
        elif in_box and (HEADING.match(line) or (finished and not numbered and line != "Q")):
            in_box = False
            kept.append(line)
        elif in_box:
            finished = line == "Q" and finished or line.endswith(("?", "."))
        elif line != "Q":  # the big decorative Q next to a box
            kept.append(line)
    return kept


def chunk_pages(pages, target_words=None, overlap_words=None) -> list[dict]:
    target = target_words or C.CHUNK_WORDS
    overlap = C.OVERLAP_WORDS if overlap_words is None else overlap_words
    chunks, section = [], "Introduction"
    current = []       # list of (sentence, page): each sentence keeps its own page number
    has_new = False    # False when current holds only overlap from the previous chunk

    def save():
        if section != "Exercises" and has_new and _count(current) >= MIN_WORDS:
            chunks.append({
                "id": f"c{len(chunks):03d}",
                "text": " ".join(text for text, _ in current),
                "pages": sorted({page for _, page in current}),
                "section": section,
            })

    section_page = 0  # where the current section began

    for p in pages:
        if section in ("Summary", "Exercises") and p["page"] - section_page >= END_PAGES:
            save()  # a new chapter must have started without a heading we recognise
            current, has_new, section = [], False, "Introduction"
        # Group the page into (heading, lines below it). The first group has no new heading.
        groups = [(None, [])]
        for line in _without_question_boxes(p["text"].split("\n")):
            listed = _listed_heading(line, p.get("headings", []))
            if listed or HEADING.match(line):
                groups.append((listed or line, []))
            elif SUMMARY.match(line):
                groups.append(("Summary", []))
            elif EXERCISES.match(line):
                groups.append(("Exercises", []))
            elif groups[-1][0] and not groups[-1][1] and line.isupper() and groups[-1][0].isupper():
                groups[-1] = (f"{groups[-1][0]} {line}", [])  # a heading that wraps to a second line
            else:
                groups[-1][1].append(line)

        for heading, lines in groups:
            if heading:  # a new section starts: close the old chunk, carry nothing over
                save()
                current, has_new, section, section_page = [], False, heading, p["page"]
            for sentence in _sentences(lines, target):
                current.append((sentence, p["page"]))
                has_new = True
                if _count(current) >= target:
                    save()
                    current, has_new = _tail(current, overlap), False
    save()
    return chunks
