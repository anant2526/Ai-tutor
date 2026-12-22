"""Compare chunk sizes: does a retrieved chunk contain an expected word? (No LLM call, so it is quick.)

Run from the project folder: python -m scripts.chunk_experiment Sound.pdf
"""
import json
import sys

from app import chunker, config as C, extract, rag

if len(sys.argv) != 2:
    sys.exit(__doc__)
pages = extract.extract_pages(sys.argv[1])
golden = json.loads((C.ROOT / "tests" / "golden.json").read_text(encoding="utf-8"))
questions = [g for g in golden if g.get("expect_words")]

print("words per chunk | chunks | right chunk ranked first | right chunk in top", C.TOP_K)
for size in (80, 140, 250):
    chunks = chunker.chunk_pages(pages, target_words=size)
    vectors = rag.embed_chunks(chunks)
    first = top_k = 0
    for g in questions:
        found = [
            any(w.lower() in chunks[i]["text"].lower() for w in g["expect_words"])
            for i, _ in rag.retrieve(rag.clean_question(g["q"]), chunks, vectors)[0]
        ]
        first += found[0]
        top_k += any(found)
    print(f"{size:15} | {len(chunks):6} | {first:>21}/{len(questions)} | {top_k}/{len(questions)}")
