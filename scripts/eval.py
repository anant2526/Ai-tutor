"""Ask every golden question and score the results. The server does not need to be running.

Run from the project folder: python -m scripts.eval Sound.pdf
"""
import json
import sys

from app import chunker, config as C, images, rag, reader

if len(sys.argv) != 2:
    sys.exit(__doc__)
pages, found = reader.read_pdf(sys.argv[1])
chunks = chunker.chunk_pages(pages)
vectors = rag.embed_chunks(chunks)
chapter = " ".join(p["text"].replace("\n", " ") for p in pages)
items = found + images.supplied_images(chapter)
image_vectors = images.embed_images(items)
golden = json.loads((C.ROOT / "tests" / "golden.json").read_text(encoding="utf-8"))

print(f"{len(chunks)} chunks | MIN_SIM={C.MIN_SIM} | IMG_MIN_SIM={C.IMG_MIN_SIM} | {len(items)} figures\n")
print(f"{'question':58} {'score':>5}  {'reason':16} {'figure':10} {'score':>5}  result")
answer_ok = image_ok = image_total = 0
for g in golden:
    question = rag.clean_question(g["q"])
    diagram = images.supplied_match(question, items, image_vectors)
    asked = rag.wants_diagram(g["q"])
    diagram = diagram or images.caption_match(question, items, asked)
    r = rag.answer(question, chunks, vectors, diagram, asked=asked)
    image = score = None
    if r["grounded"] and diagram:
        image = diagram
    elif r["grounded"]:
        image, score = images.pick_image(question, r["answer"], items, image_vectors, r["topic_chunks"], asked)
    label = None
    if image:  # supplied diagrams are checked by id, figures from the PDF by number
        label = image["id"] if image.get("supplied") else image["label"]

    if g.get("expect_refusal"):
        good = not r["grounded"] and r["reason"] == g.get("expect_reason", r["reason"])
    else:  # must be answered AND contain at least one expected word
        good = r["grounded"] and any(w.lower() in r["answer"].lower() for w in g["expect_words"])
    answer_ok += good
    problems = [] if good else ["ANSWER"]

    if "expect_image" in g:  # questions without this key are not scored on images
        image_total += 1
        # One name, or a list when several are fine. null means no picture should appear.
        wanted = g["expect_image"]
        if label in wanted if isinstance(wanted, list) else label == wanted:
            image_ok += 1
        else:
            problems.append("IMAGE")
    print(f"{g['q'][:57]:58} {r['top_score']:5.2f}  {r['reason']:16} {label or '-':10} "
          f"{'-' if score is None else score:>5}  "
          f"{'ok' if not problems else 'CHECK ' + ' + '.join(problems)}")

print(f"\nAnswers {answer_ok}/{len(golden)}   Images {image_ok}/{image_total}")
