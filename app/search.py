"""Keyword search (BM25), used together with embedding search.

Embeddings match meaning. BM25 matches exact words and gives rare words more weight, so
'stethoscope' quickly finds the one page that has it, even among a thousand chunks.
"""
import math
import re
from collections import Counter, defaultdict

GENERIC = set("a an and are about be can define describe detail do does explain for from give how in is "
              "it its me my of on please tell the this to topic what why with work works you".split())


def words(text: str) -> list[str]:
    """Main words, without a plural s: 'Uses of ultrasound' -> ['use', 'ultrasound']"""
    found = re.findall(r"[a-z]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in found if w not in GENERIC]


class KeywordIndex:
    """Built once per PDF. A question then only touches the chunks that share a word with it."""

    def __init__(self, chunks: list[dict]):
        counts = [Counter(words(f"{c['section']} {c['text']}")) for c in chunks]
        lengths = [sum(c.values()) for c in counts]
        average = sum(lengths) / max(len(lengths), 1) or 1
        self.postings = defaultdict(list)  # word -> [(chunk number, score), ...]
        for n, count in enumerate(counts):
            for word, times in count.items():
                score = times * 2.5 / (times + 1.5 * (0.25 + 0.75 * lengths[n] / average))
                self.postings[word].append((n, score))
        self.total = len(chunks)
        self.starts = {w[:6] for w in self.postings if len(w) >= 6}

    def rank(self, question: str, limit: int = 50) -> list[int]:
        """Chunk numbers, best first."""
        scores = Counter()
        for word in set(words(question)):
            found = self.postings.get(word, [])
            rarity = math.log(1 + (self.total - len(found) + 0.5) / (len(found) + 0.5))
            for n, score in found:
                scores[n] += rarity * score
        return [n for n, _ in scores.most_common(limit)]

    def shares_a_word(self, question: str) -> bool:
        """Is any main word of the question in the PDF? 'Vibrates' also matches 'vibrating'."""
        return any(w in self.postings or (len(w) >= 6 and w[:6] in self.starts) for w in words(question))
