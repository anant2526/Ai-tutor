"""Real calculations. The LLM predicts words and cannot compute, so Python (SymPy) does the maths.

1. understand(): turn the question into a plan, such as
   {"tool": "expand", "expression": "(x + 1)^2"}. Common wordings are matched by rules.
   For the rest the LLM fills in the plan, but it never calculates.
2. run(): SymPy works out the plan, and we write the steps from its results.
"""
import re

import sympy
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application, parse_expr,
                                        rationalize, standard_transformations)

RULES = standard_transformations + (convert_xor, implicit_multiplication_application, rationalize)
SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
NORMAL = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")

# A piece of algebra or arithmetic inside a sentence: single letters, numbers, brackets, operators.
_ATOM = r"(?:\d+(?:\.\d+)?|(?<![A-Za-z])[a-z](?![A-Za-z])|(?<=\d)[a-z](?![A-Za-z])|(?<=[a-z\d)])\^-?\d+)"
EXPRESSION = rf"(?:[-(\s]*{_ATOM}[)\s]*(?:[-+*/=]|\*\*)?[\s]*)+"

UNIT = re.compile(r"\d+(?:\.\d+)?\s*[msghlnjwvk](?:\^\d)?(?:\s*/?\s*[msghlnjwvk](?:\^-?\d)?)?")


class CannotCalculate(ValueError):
    pass


def normalise(text: str) -> str:
    """One way of writing: 3x³ − 2 × y  ->  3x^3 - 2 * y"""
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "^" + m[0].translate(NORMAL), text)
    for old, new in (("–", "-"), ("−", "-"), ("—", "-"), ("×", "*"), ("÷", "/"), ("·", "*"), ("**", "^"), ("²", "^2")):
        text = text.replace(old, new)
    return text


def read(text: str):
    """Text -> SymPy expression. SymPy's parser can run code hidden in text, so only plain
    algebra gets through: numbers, single letters, brackets and + - * / ^ with small powers."""
    text = normalise(text).strip().rstrip(".,;:?")
    if not re.fullmatch(r"[0-9a-z+\-*/^(). ]{1,120}", text) or re.search(r"[a-z]\s*[a-z]{2}|[a-z]{3}", text):
        raise CannotCalculate("not plain algebra")
    powers = re.findall(r"\^\s*(\(?\s*-?\s*\d*)", text)
    size = 1
    for p in powers:
        digits = re.sub(r"\D", "", p)
        if not digits or int(digits) > 20:
            raise CannotCalculate("power too large")
        size *= max(int(digits), 1) if ")^" in text.replace(" ", "") or "^(" in text.replace(" ", "") else 1
    if size > 400 or re.search(r"\^\s*\(?\s*-?\d+\s*\^", text):
        raise CannotCalculate("power too large")
    try:
        result = parse_expr(text, transformations=RULES)
    except Exception as e:
        raise CannotCalculate("could not read the expression") from e
    if not isinstance(result, sympy.Expr) or result.has(sympy.zoo, sympy.nan, sympy.oo):
        raise CannotCalculate("not a number or expression")
    return result


def show(value) -> str:
    """SymPy expression -> school notation: 3*x**4 - 1 -> 3x⁴ − 1"""
    text = str(value)
    text = re.sub(r"\*\*(?:\((-\d+)\)|(\d+))", lambda m: (m[1] or m[2]).translate(SUPERSCRIPT), text)
    text = text.replace("**", "^")
    text = re.sub(r"sqrt\((\w+)\)", r"√\1", text)
    text = re.sub(r"(?<=[\d)a-z⁰¹²³⁴⁵⁶⁷⁸⁹])\*(?=[a-z(√])", "", text)
    return text.replace("*", " × ").replace("-", "−")


def number(value) -> str:
    """513 -> 513, 7/2 -> 7/2 = 3.5, 1/3 -> 1/3 ≈ 0.3333"""
    if value.is_Integer or not value.is_number:
        return show(value)
    decimal = f"{float(value):.4f}".rstrip("0").rstrip(".") if value.is_real else ""
    exact = value.is_Rational and sympy.Rational(decimal) == value
    return f"{show(value)} {'=' if exact else '≈'} {decimal}".replace("-", "−") if decimal else show(value)


def _symbol(*expressions):
    symbols = sorted(set().union(*(e.free_symbols for e in expressions)), key=str)
    if len(symbols) != 1:
        raise CannotCalculate("needs exactly one unknown")
    return symbols[0]


# ---------------------------------------------------------------- the tools

def evaluate(expression, value):
    e, v = read(expression), read(value)
    x = _symbol(e)
    if not v.is_number:
        raise CannotCalculate("the value must be a number")
    parts = e.as_ordered_terms()
    terms = [t.subs(x, v) for t in parts]
    result = e.subs(x, v)
    steps = [f"Put {x} = {show(v)} in {show(e)}."]
    if len(terms) > 1:
        steps.append("Work out each term: " + ", ".join(f"{show(t)} becomes {show(w)}"
                                                         for t, w in zip(parts, terms)) + ".")
        steps.append("Add them.")
    return f"The value is {number(result)}.", steps


def expand(expression):
    e = read(expression)
    result = sympy.expand(e)
    return f"{show(e)} = {show(result)}", ["Multiply out the brackets.", "Add the terms with the same power."]


def factorise(expression):
    e = read(expression)
    result = sympy.factor(e)
    if result == e or not isinstance(result, (sympy.Mul, sympy.Pow)):
        return f"{show(e)} cannot be factorised further using whole numbers and fractions.", []
    return f"{show(e)} = {show(result)}", [
        "Write the expression as a product of factors.",
        f"Check by multiplying the factors: {show(result)} = {show(sympy.expand(result))}."]


def solve(equation):
    sides = equation.split("=")
    if len(sides) != 2:
        raise CannotCalculate("needs one equals sign")
    left, right = read(sides[0]), read(sides[1])
    x = _symbol(left, right)
    standard = sympy.expand(left - right)
    if not standard.is_polynomial(x) or sympy.degree(standard, x) not in (1, 2):
        raise CannotCalculate("only linear and quadratic equations")
    answers = sympy.solve(standard, x)
    steps = [f"Bring everything to one side: {show(standard)} = 0."]
    if any(not a.is_real for a in answers):
        return f"{show(left)} = {show(right)} has no real solution.", steps
    if sympy.degree(standard, x) == 2 and sympy.factor(standard) != standard:
        steps.append(f"Factorise: {show(sympy.factor(standard))} = 0.")
    for a in answers:
        steps.append(f"Check {x} = {show(a)}: left side = {show(sympy.simplify(left.subs(x, a)))}, "
                     f"right side = {show(sympy.simplify(right.subs(x, a)))}.")
    return " or ".join(f"{x} = {number(a)}" for a in answers), steps


def find_dividend(divisor, quotient, remainder):
    d, q, r = read(divisor), read(quotient), read(remainder)
    product, result = sympy.expand(d * q), sympy.expand(d * q + r)
    if d.is_number:
        raise CannotCalculate("the divisor must be a polynomial")
    steps = ["Use: polynomial = divisor × quotient + remainder.",
             f"Multiply: ({show(d)})({show(q)}) = {show(product)}.",
             f"Add the remainder {show(r)}: {show(result)}."]
    x = _symbol(d, q)
    if sympy.degree(d, x) == 1:
        root = sympy.solve(d, x)[0]
        steps.append(f"Check: at {x} = {show(root)} the value is {show(result.subs(x, root))}, the same as the remainder.")
    return f"The polynomial is {show(result)}.", steps


def divide(dividend, divisor):
    p, d = read(dividend), read(divisor)
    x = _symbol(p, d)
    if not (p.is_polynomial(x) and d.is_polynomial(x)) or not d.has(x):
        raise CannotCalculate("needs two polynomials")
    q, r = sympy.div(p, d, x)
    steps = [f"Divide {show(p)} by {show(d)}.",
             f"Check: ({show(d)})({show(q)}) + ({show(r)}) = {show(sympy.expand(d * q + r))}."]
    if sympy.degree(d, x) == 1:
        root = sympy.solve(d, x)[0]
        steps.insert(1, f"Remainder theorem: the value at {x} = {show(root)} is {show(p.subs(x, root))}, so that is the remainder.")
    return f"The quotient is {show(q)} and the remainder is {show(r)}.", steps


def calculate(expression):
    e = read(expression)
    if not e.is_number:
        raise CannotCalculate("not a pure number")
    return f"{normalise(expression).strip().replace('*', ' × ').replace('/', ' ÷ ').replace('  ', ' ')} = {number(e)}", []


TOOLS = {  # tool -> (function, the values it needs)
    "evaluate": (evaluate, ("expression", "value")),
    "expand": (expand, ("expression",)),
    "factorise": (factorise, ("expression",)),
    "solve": (solve, ("equation",)),
    "find_dividend": (find_dividend, ("divisor", "quotient", "remainder")),
    "divide": (divide, ("dividend", "divisor")),
    "calculate": (calculate, ("expression",)),
}


def run(plan: dict) -> str:
    """The finished answer with its steps. Raises CannotCalculate if the plan does not work."""
    function, needed = TOOLS.get(plan.get("tool"), (None, ()))
    if function is None or any(not str(plan.get(k) or "").strip() for k in needed):
        raise CannotCalculate("no complete plan")
    try:
        result, steps = function(*(str(plan[k]) for k in needed))
    except CannotCalculate:
        raise
    except Exception as e:  # anything SymPy itself cannot handle
        raise CannotCalculate(str(e)) from e
    return "\n".join([result, *([""] if steps else []), *(f"{n}. {s}" for n, s in enumerate(steps, 1))])


# ---------------------------------------------------------------- understanding the question

def expressions(text: str) -> list[str]:
    """The pieces of algebra in a sentence that contain a letter and an operator or a power."""
    found = []
    for m in re.finditer(EXPRESSION, normalise(text)):
        piece = m[0].strip().strip("=").strip()
        while piece.count("(") > piece.count(")") and piece.startswith("("):
            piece = piece[1:].strip()
        while piece.count(")") > piece.count("(") and piece.endswith(")"):
            piece = piece[:-1].strip()
        if UNIT.fullmatch(piece):  # '342 m/s' is a measurement, not algebra
            continue
        if re.search(r"[a-z]", piece) and re.search(r"[-+*/^=(]|\d[a-z]", piece) and re.search(r"\d", piece):
            found.append(re.sub(r"\s*[-+*/]$", "", piece))
    return found


def restore_powers(question: str, chunks: list[dict]) -> str:
    """Copying from a PDF turns 3x³ into '3 x'. If the book has the same expression with its
    powers, put them back. Two different matches would be a guess, so then nothing changes."""
    def flat(e):
        return re.sub(r"\^-?\d+|\s", "", e)

    question = re.sub(r"(?<![A-Za-z])([a-z])(\d)(?!\d)", r"\1^\2", normalise(question))  # a pasted x2 is x^2
    missing = [e for e in expressions(question) if "^" not in e and lost_powers(e)]
    if missing:
        wanted, matches = {flat(e) for e in missing}, {}
        for c in chunks:
            if "^" in c["text"]:
                for e in expressions(c["text"]):
                    if "^" in e and flat(e) in wanted:
                        matches.setdefault(flat(e), {})[re.sub(r"\s", "", e)] = e
        for e in missing:
            if len(matches.get(flat(e), ())) == 1:
                question = question.replace(e, next(iter(matches[flat(e)].values())))
    return question


def lost_powers(expression: str, times: int = 2) -> bool:
    """'3x - x - x - 4': the same plain letter again and again usually means that the powers
    were lost when copying from a PDF."""
    side = max(re.sub(r"\([^()]*\)", "", expression).split("="), key=len)
    plain = re.findall(r"(?<![a-z^])([a-z])(?!\s*\^)(?![a-z])", side)
    return any(plain.count(x) >= times for x in plain)


def is_problem(question: str) -> bool:
    """Does this ask for a calculation, not for an explanation?"""
    q = normalise(question)
    return bool(expressions(q)) and bool(re.search(
        r"\b(find|solve|simplify|evaluate|calculate|expand|factori[sz]e|divide[ds]?|which|value|roots?|zeroe?s?|remainder|quotient)\b",
        q, re.I)) and not re.match(r"\W*(explain|why|define|describe|state|prove|what (is|are) (a|an|the meaning))\b", q, re.I)


def understand(question: str):
    """A plan from common wordings, without the LLM. None if the wording is not recognised."""
    q = normalise(question)
    E = rf"({EXPRESSION})"
    found = expressions(q)

    def clean(text):
        inside = expressions(text)
        return inside[0] if inside else text.strip()

    if re.search(r"quotient", q, re.I) and re.search(r"divided by|divisor", q, re.I):
        d = re.search(rf"(?:divided by|divisor(?: is|:)?)\s*{E}", q, re.I)
        k = re.search(rf"quotient(?:\s+(?:obtained|is|as|was|=|:))*\s*{E}", q, re.I)
        r = re.search(rf"remainder(?:\s+(?:obtained|is|as|was|=|:))*\s*({EXPRESSION}|-?\s*\d+)", q, re.I)
        if d and k and r:
            return {"tool": "find_dividend", "divisor": clean(d[1]), "quotient": clean(k[1]), "remainder": r[1].strip()}
    m = re.search(rf"divide\s+{E}\s*by\s+{E}", q, re.I) or \
        re.search(rf"{E}\s*is\s+divided\s+by\s+{E}", q, re.I)
    if m:
        return {"tool": "divide", "dividend": clean(m[1]), "divisor": clean(m[2])}
    if re.search(r"\bfactori[sz]e\b|\bfactors? of\b", q, re.I) and len(found) == 1:
        return {"tool": "factorise", "expression": found[0]}
    if re.search(r"\b(expand|simplify|multiply)\b", q, re.I) and len(found) == 1 and "=" not in found[0]:
        return {"tool": "expand", "expression": found[0]}
    m = re.search(r"(?:\b(?:at|when|if|for|where|put)\s+)([a-z])\s*=\s*(-?\s*\d+(?:\.\d+)?(?:/\d+)?)", q)
    if m and re.search(r"\b(value|evaluate|find|calculate)\b", q, re.I):
        rest = [e for e in expressions(q.replace(m[0], " ; ")) if "=" not in e and m[1] in e]
        if len(rest) == 1:
            return {"tool": "evaluate", "expression": rest[0], "value": m[2]}
    equations = [e for e in found if e.count("=") == 1 and not re.fullmatch(r"[a-z]\s*=\s*\S+", e)]
    if len(equations) == 1 and len(found) == 1 and re.search(r"\b(solve|find|value|roots?|what)\b", q, re.I):
        return {"tool": "solve", "equation": equations[0]}
    if len(found) == 1 and "=" not in found[0] and re.search(r"\bzeroe?s?\b", q, re.I):
        return {"tool": "solve", "equation": f"{found[0]} = 0"}
    m = re.match(r"\W*(?:what is|calculate|find|work out|evaluate|how much is)?\s*([\d(][\d\s.+\-*/^()]*[\d)])\s*[?.=]*\s*$", q, re.I)
    if m and re.search(r"\d\s*[-+*/^]\s*[\d(]", m[1]):
        return {"tool": "calculate", "expression": m[1]}
    return None


# ---------------------------------------------------------------- when the rules do not match

PLANNER = """You turn a maths question into a plan. Do NOT calculate and do NOT answer.
Tools:
- evaluate: value of an expression at a number (expression, value)
- expand: multiply out or simplify (expression)
- factorise: write as a product (expression)
- solve: an equation in one unknown (equation)
- find_dividend: the polynomial, when divisor, quotient and remainder are given
- divide: quotient and remainder of two polynomials (dividend, divisor)
- calculate: arithmetic with numbers only (expression), using a formula from the CONTEXT
- none: anything else, such as proofs, geometry, graphs or definitions
Write powers with ^ and use only numbers from the question. Leave unused fields empty."""

FIELDS = ("expression", "value", "equation", "divisor", "quotient", "remainder", "dividend")
SCHEMA = {
    "type": "object",
    "properties": {"tool": {"type": "string", "enum": [*TOOLS, "none"]}, **{f: {"type": "string"} for f in FIELDS}},
    "required": ["tool"],
}


def covers(plan: dict, question: str) -> bool:
    """Does the plan use every expression of the question? 'If 2x + 1 = 5, find x^2' is not
    answered by solving the equation alone."""
    used = re.sub(r"[\s()*]", "", normalise(" ; ".join(str(plan.get(k) or "") for k in FIELDS)))
    return all(re.sub(r"[\s()*]", "", e) in used or re.fullmatch(r"[a-z]\s*=\s*\S+", e) for e in expressions(question))


def invented(plan: dict, question: str, context: str) -> bool:
    """Did the LLM put a number into the plan that nobody gave? Formulas may add a 2 or a 60."""
    def numbers(text):
        return set(re.findall(r"\d+(?:\.\d+)?", normalise(text)))
    allowed = numbers(question) | {"0", "1", "2"}
    if plan.get("tool") == "calculate":
        allowed |= numbers(context) | {"60", "100", "1000", "3600"}
    return bool(numbers(" ".join(str(plan.get(k) or "") for k in FIELDS)) - allowed)
