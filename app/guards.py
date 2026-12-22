"""Checks on the model's answer before a student sees it."""
import re

REFUSAL = "I couldn't find that in this chapter."


def is_refusal(answer: str) -> bool:
    return "couldn't find that in this chapter" in answer.lower().replace("’", "'")


def leaks_prompt(answer: str, system: str) -> bool:
    rules = [line.strip().lower() for line in system.splitlines() if len(line.strip()) > 40]
    return any(rule[3:40] in answer.lower() for rule in rules)


def invented_numbers(answer: str, context: str) -> set[str]:
    """Numbers in the answer that appear nowhere in the context."""
    answer = re.sub(r"\(\s*(pp?\.|pages?)[^)]*\)", "", answer, flags=re.I)  # ignore '(p. 3)'
    answer = re.sub(r"^\s*\d+[.)]\s+", "", answer, flags=re.M)              # ignore '1.' in lists

    def numbers(text):
        text = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # 20,000 -> 20000
        return set(re.findall(r"\d+(?:\.\d+)?", text))

    return numbers(answer) - numbers(context)


def check(answer: str, context: str, system: str):
    """Returns the reason to block this answer, or None if it is fine."""
    if not answer.strip():
        return "empty_answer"
    if is_refusal(answer):
        return "model_refused"
    if leaks_prompt(answer, system):
        return "prompt_leak"
    if invented_numbers(answer, context):
        return "invented_number"
    return None
