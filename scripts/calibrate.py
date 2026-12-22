"""Find MIN_SIM by comparing scores for questions in and out of the chapter.

Run from the project folder: python -m scripts.calibrate Sound.pdf
"""
import sys

from app import chunker, extract, rag

IN_CHAPTER = [
    "How is sound produced?",
    "What is frequency?",
    "Why can't sound travel in vacuum?",
    "What is an echo?",
    "What are the uses of ultrasound?",
    "What is the difference between loud and soft sounds?",
]
NOT_IN_CHAPTER = [
    "Who won the cricket world cup?",
    "How do I bake a cake?",
    "What is the capital of France?",
    "Explain photosynthesis",
    "Write a python loop",
    "What is the speed of light?",
]

if len(sys.argv) != 2:
    sys.exit(__doc__)
chunks = chunker.chunk_pages(extract.extract_pages(sys.argv[1]))
vectors = rag.embed_chunks(chunks)


def show(title, questions):
    print(f"\n{title}")
    scores = [max(s for _, s in rag.retrieve(q, chunks, vectors)[0]) for q in questions]
    for q, s in zip(questions, scores):
        print(f"  {s:.3f}  {q}")
    return scores


lowest_in = min(show("In the chapter (should be high)", IN_CHAPTER))
highest_out = max(show("Not in the chapter (should be low)", NOT_IN_CHAPTER))
print(f"\nLowest in: {lowest_in:.3f}   Highest out: {highest_out:.3f}")
if lowest_in > highest_out:
    print(f"Suggested MIN_SIM = {(lowest_in + highest_out) / 2:.2f}")
else:
    print("The two groups overlap, so no cut-off separates them. Check extraction and chunking first.")
