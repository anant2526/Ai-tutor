"""Tests for the calculator. No Ollama needed. Run: python -m pytest"""
import pymupdf
import pytest

from app import config as C, extract, guards, llm, maths, rag

QUESTION = ("A polynomial is divided by (x – 1). The quotient obtained is 3 x – x – x – 4, and the "
            "remainder is – 5. Which polynomial meets these conditions")
BOOK = [{"id": "c0", "section": "Polynomials", "pages": [10],
         "text": "12. A polynomial is divided by (x – 1). The quotient obtained is 3x^3 – x^2 – x – 4, and the "
                 "remainder is – 5. Factorise and solve each equation. The distance is speed multiplied by time."}]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(C, "FAKE_MODELS", True)
    monkeypatch.setattr(C, "MIN_SIM", 0.0)
    monkeypatch.setattr(llm, "chat", lambda *a: "LLM answer")


def ask(question, chunks=BOOK):
    return rag.answer(question, chunks, rag.embed_chunks(chunks))


@pytest.mark.parametrize("question,expected", [
    ("Factorise x^2 - 5x + 6", "(x − 3)(x − 2)"),
    ("Factorise x² + 1", "cannot be factorised"),
    ("Expand (2x + 3)^2", "4x² + 12x + 9"),
    ("Simplify 2x + 3x", "= 5x"),
    ("Find the value of 3x^2 - 2x + 1 at x = -2", "The value is 17."),
    ("Solve 2x + 3 = 11", "x = 4"),
    ("Solve 2x + 3x = 10", "x = 2"),
    ("Solve x^2 - 5x + 6 = 0", "x = 2 or x = 3"),
    ("Solve x^2 + 1 = 0", "no real solution"),
    ("Find the zeroes of x^2 - 2", "x = −√2 ≈ −1.4142"),
    ("Divide x^3 - 3x^2 + 5 by x - 2", "quotient is x² − x − 2 and the remainder is 1"),
    ("Find the remainder when x^3 - 6x^2 + 2x - 4 is divided by 1 - 2x", "−x²/2 + 11x/4 + 3/8 and the remainder is −35/8"),
    ("Find the value of 5x + 2 at x = 3", "The value is 17."),
    ("Factorise x2 - 5x + 6", "(x − 3)(x − 2)"),
])
def test_calculations(question, expected):
    r = ask(question)
    assert r["reason"] == "calculated" and expected in r["answer"]


def test_lost_powers_are_restored_from_the_book():
    r = ask(QUESTION)
    assert r["answer"].startswith("The polynomial is 3x⁴ − 4x³ − 3x − 1.")
    assert "at x = 1 the value is −5" in r["answer"]


@pytest.mark.parametrize("question,reason", [
    (QUESTION, "lost_powers"),                                       # not in this book, so no guessing
    ("Factorise x - 5x + 6", "lost_powers"),
    ("If 2x + 1 = 5, find the value of x^2", "cannot_calculate"),    # solving alone is not the answer
    ("If x + 1/x = 3, find x^2 + 1/x^2", "cannot_calculate"),
    ("Find p if x - 1 is a factor of 4x^3 + 3x^2 - 4x + p", "cannot_calculate"),
])
def test_no_guessing(question, reason):
    chunks = [{**BOOK[0], "text": "A polynomial has a quotient, a value and a factor. We factorise with x and find p."}]
    r = ask(question, chunks)
    assert r["reason"] == reason and r["answer"] == guards.REPLIES[reason]


@pytest.mark.parametrize("question", [
    "What is a polynomial?", "Explain why x^2 - 1 has two factors", "What is the remainder theorem?", "How is sound produced?",
])
def test_explanations_still_go_to_the_llm(question):
    assert ask(question, [{**BOOK[0], "text": BOOK[0]["text"] + " Sound theorem."}])["reason"] == "ok"


def test_word_problem_llm_plans_python_calculates(monkeypatch):
    question = "An echo is heard in 3 s. The speed of sound is 342 m/s. Find the distance."
    monkeypatch.setattr(llm, "fill_plan", lambda *a: {"tool": "calculate", "expression": "342 * 3 / 2"})
    assert "342 × 3 ÷ 2 = 513" in ask(question)["answer"]
    monkeypatch.setattr(llm, "fill_plan", lambda *a: {"tool": "calculate", "expression": "343 * 3 / 2"})
    assert ask(question)["reason"] == "ok"  # 343 was invented, so the plan is thrown away


@pytest.mark.parametrize("text", [
    "__import__('os').system('id')", "exec(a)", "x.y", "lambda: 1", "9^9^9", "(((9^20)^20)^20)^20", "2^x", "1/0",
])
def test_unsafe_or_huge_input_is_blocked(text):
    with pytest.raises(maths.CannotCalculate):
        maths.read(text)


def test_powers_are_kept_when_reading_a_pdf():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_htmlbox((50, 50, 500, 100), "3x<sup>3</sup> - x<sup>2</sup> - 4 and 344 m s<sup>-1</sup>, the 9<sup>th</sup>")
    text = " ".join(extract.page_lines(page, extract.text_blocks(page)))
    assert "3x^3 - x^2 - 4 and 344 m s^-1" in text and "^th" not in text
