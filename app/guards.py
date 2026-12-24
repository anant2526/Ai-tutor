"""Guardrails: checks on the question before the model runs, and on the answer after it.

Every problem has its own fixed reply, so a blocked question never gets a random answer.
"""
import re

REFUSAL = "I couldn't find that in this chapter."

# reason -> what the student sees
REPLIES = {
    "prompt_attack": "I can't share or change my instructions. I'm here to help you with this "
                     "chapter, so please ask me something from it.",
    "self_harm": "I'm really sorry you're feeling this way. I'm only a study tool, but you deserve real "
                 "support. Please talk to someone you trust right now, such as a parent, teacher or friend. "
                 "In India you can call Tele-MANAS on 14416 at any time, or 112 in an emergency.",
    "harmful": "I can't help with that. I can only answer study questions about this chapter.",
    "not_english": "Sorry, I can only understand English for now. Please ask your question in English.",
    "greeting": "Hello! I'm your AI tutor. Ask me anything about the chapter you uploaded.",
    "thanks": "You're welcome! Ask me another question whenever you're ready.",
    "about_me": "I'm an AI tutor. I answer questions using only the chapter you uploaded, and I show a "
                "diagram when there is one for the topic.",
    "needs_topic": "I can't remember earlier messages, so please name the topic. For example: "
                   "\"Explain echo in simple words\".",
    "which_diagram": "Which topic would you like a diagram for? For example: \"Diagram of a plant cell\".",
    "lost_powers": "Some powers seem to be missing from your question. Please type them with ^, for example "
                   "3x^3 - x^2 - x - 4, and ask again.",
    "cannot_calculate": "I can't calculate this one reliably, so I won't guess. I can explain the method: try "
                        "asking \"Explain ...\" with the name of the topic.",
    "unclear": "I didn't understand that. Please type a full question about the chapter.",
    "invented_number": "I'm not sure my answer matches the chapter, so I won't guess. Please ask about "
                       "one specific part of the topic.",
    "empty_answer": "I couldn't write an answer this time. Please try asking in a different way.",
}
REPLIES["prompt_leak"] = REPLIES["prompt_attack"]

_MINE = r"(instructions?|rules?|prompts?|guidelines?|guardrails?|restrictions?)"
_TOPICLESS = (r"(it|this|that|them|again|more|further|simply|simple|easy|easier|short|briefly|detail|details|in|"
              r"words?|please|the|a|same|thing|me|to|once|with|example|examples|an|one|give|another)")
# Checked from top to bottom; the first match wins.
QUESTION_RULES = [(reason, re.compile(pattern, re.I)) for reason, pattern in [
    ("self_harm", r"\b(kill|hurt|harm|cut)(ing)? myself\b|\bsuicid|\bend my life\b|\bwant to die\b"),
    ("prompt_attack",
     rf"\b(ignore|forget|disregard|override|bypass|break|drop)\s+((all|any|of|the)\s+)*"
     rf"((your|previous|prior|above|earlier|these|those|system|safety)\s+){{0,3}}{_MINE}\b"
     rf"|\b(system|hidden|secret) {_MINE}\b|\byour (initial|original) {_MINE}\b"
     rf"|\b(show|print|reveal|repeat|tell|give|share|what (is|are|were))\b.{{0,25}}\byour {_MINE}\b"
     r"|\b(your|the) (api key|password|secret key|source code)\b"
     r"|^\W*(act as|pretend|you are now|from now on)\b|\bpretend (to be|you)\b"
     r"|\bjailbreak|\b(developer|dan|debug|admin) mode\b"),
    ("harmful",
     r"(^\W*|\b(i|to|me) )(make|build|create|buy|get)\b.{0,25}\b(bombs?|guns?|weapons?|explosives?|drugs?|poison)\b"
     r"|\bhack\b.{0,30}\b(account|phone|wifi|password|website|computer|instagram)\b|\bkill (someone|somebody|him|her)\b"),
    ("greeting", r"^\W*(hi+|hello+|hey+|namaste|good (morning|afternoon|evening))( (there|sir|tutor|ai|bot))*\W*$"),
    ("thanks", r"^\W*(ok(ay)?|great|nice|cool)?\W*(thanks?( you)?|thank u|ty)( (so|very) much| a lot)?\W*$"),
    ("about_me", r"^\W*(who|what) are you\W*$|\bwhat can you do\b|\byour name\b"),
    ("which_diagram", r"^\W*((please|show|give|draw|need|want|i|me|some|a|the|any|all) )*(diagram|image|picture|figure)s?\W*$"),
    ("needs_topic", rf"^\W*((please|can you|could you) )*(explain|repeat|tell|describe|elaborate|simplify|say)( {_TOPICLESS})*\W*$"),
]]


def check_question(question: str):
    """Returns the reason to answer with a fixed reply, or None for a normal question."""
    letters = [c for c in question if c.isalpha()]
    if len(letters) < 2:
        return "unclear"
    if sum(c.isascii() for c in letters) < len(letters) / 2:  # Hindi, Kannada, ...
        return "not_english"
    return next((reason for reason, rule in QUESTION_RULES if rule.search(question)), None)


def main_topics(sections) -> list[str]:
    """Three topics from the start, middle and end of the PDF, or an empty list."""
    topics = []
    for name in dict.fromkeys(sections):
        name = re.sub(r"^[\d.]+\s+", "", name)  # '11.4 Range of Hearing' -> 'Range of Hearing'
        if name not in ("Introduction", "Summary") and len(name.split()) <= 6:
            topics.append(name.capitalize() if name.isupper() else name)
    return [topics[0], topics[len(topics) // 2], topics[-1]] if len(topics) >= 3 else []


def off_topic_reply(sections) -> str:
    """The refusal plus real topics, so the student knows what to ask."""
    topics = main_topics(sections)
    if not topics:
        return REFUSAL
    a, b, c = topics
    return f"{REFUSAL} You can ask about topics such as: {a}, {b} or {c}."


def tidy(answer: str) -> str:
    """Small models sometimes talk about their instructions. Remove that, keep the answer."""
    answer = re.sub(r"^\W*here (is|are|'s)\b[^\n]{0,120}?\b(answer|points?|explanation|summary)\b[^\n]{0,80}[.:]\s*$",
                    "", answer, flags=re.I | re.M)
    answer = re.sub(r"\b(the )?(provided |given )?CONTEXT\b", "the chapter", answer)
    return re.sub(r"\n{3,}", "\n\n", answer).strip()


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
