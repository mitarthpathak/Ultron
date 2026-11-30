"""Facts a 4B model gets wrong on its own, worked out in ordinary code.

The fine-tuned model can't do sums (it said 14 x 15 is "two hundred one"),
doesn't know the time, and sometimes forgets what body it has. Before each
reply, facts_for(question) looks at what was asked and returns the facts the
answer needs, or None. ultron_voice.py passes them to the model as a short
system message just before the question, so the model still answers in its
own voice, but with the right number.

Only questions that need a fact get one: every extra word costs prompt time
on a Raspberry Pi.

    >>> facts_for("is 14 times 15 more than 200")
    "Calculator: 14 × 15 = 210. Use that number; don't explain the working."

A bare sum ("what's 14 times 15?") doesn't go to the model at all:
direct_answer() returns the whole reply, answer first.

Try it:  python3 ultron_facts.py "what's 23 times 47" "what time is it"
"""
import ast
import datetime as dt
import math
import operator
import random
import re
from pathlib import Path
from typing import NamedTuple, Optional

# What the robot's body actually has. Edit this if you add a camera, servos or wheels.
BODY = ("You have a microphone and a speaker. You have no camera, no arms and no wheels, "
        "and you can't look anything up online.")

THERMAL_ZONE = Path("/sys/class/thermal/thermal_zone0/temp")

# ---------------------------------------------------------------- arithmetic

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9}
_NUMBER_WORD = "|".join(sorted(list(_UNITS) + list(_TENS) + list(_SCALES), key=len, reverse=True))
_WORD_RUN = re.compile(rf"\b(?:a |an )?(?:(?:{_NUMBER_WORD})(?:(?: and )(?={_NUMBER_WORD})|[ -])?)+\b")

_OPS = [  # spoken operator -> symbol; longest first so "multiplied by" wins over "by"
    (r"to the power of|raised to(?: the power of)?", "**"),
    (r"multiplied by|times|×|\bx\b", "*"),
    (r"divided by|divide by|over|÷", "/"),
    (r"plus|added to|and add|add", "+"),
    (r"minus|take away|subtract|less", "-"),
]
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}
_SYMBOL = {"*": "×", "/": "÷", "+": "+", "-": "−", "**": "^"}


def _words_to_number(words):
    """'two hundred and fifty three' -> 253. None if it isn't a number."""
    total = current = 0
    seen = False
    for w in re.split(r"[ -]+", words.strip()):
        if w in ("a", "an", "and", ""):
            current = current or (1 if w in ("a", "an") else 0)
            continue
        if w in _UNITS:
            current += _UNITS[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = (current or 1) * 100
        elif w in _SCALES:
            total += (current or 1) * _SCALES[w]
            current = 0
        else:
            return None
        seen = True
    return total + current if seen else None


def _numbers_to_digits(text):
    def repl(m):
        n = _words_to_number(m.group(0))
        return f" {n} " if n is not None else m.group(0)
    return _WORD_RUN.sub(repl, text)


def _evaluate(expr):
    """Safely evaluate + - * / ** on numbers. Raises ValueError on anything else."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 10 ** 6):
                raise ValueError("too big")
            return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](ev(node.operand))
        raise ValueError("not arithmetic")
    return ev(ast.parse(expr, mode="eval"))


def number_words(x):
    """210 -> 'two hundred ten', -3 -> 'minus three', 2.5 -> 'two point five'. For speaking."""
    if isinstance(x, float) and not x.is_integer():
        whole, frac = f"{x:.6g}".split(".") if "." in f"{x:.6g}" else (f"{x:.6g}", "")
        if "e" in whole or "e" in frac:
            return f"{x:.6g}"
        head = number_words(int(whole)) if whole not in ("-0", "") else "minus zero"
        return head + " point " + " ".join(list(_UNITS)[int(d)] for d in frac)
    n = int(x)
    if n < 0:
        return "minus " + number_words(-n)
    if n < 20:
        return list(_UNITS)[n]
    if n < 100:
        tens = {v: k for k, v in _TENS.items()}[n // 10 * 10]
        return tens + ("-" + list(_UNITS)[n % 10] if n % 10 else "")
    for scale, size in (("billion", 10 ** 9), ("million", 10 ** 6), ("thousand", 1000), ("hundred", 100)):
        if n >= size:
            head, rest = divmod(n, size)
            return f"{number_words(head)} {scale}" + (f" {number_words(rest)}" if rest else "")
    return str(n)


def _fmt(x):
    if isinstance(x, float):
        if x.is_integer() and abs(x) < 1e15:
            return f"{int(x):,}".replace(",", "")
        return f"{x:.6g}"
    return str(x)


class Sum(NamedTuple):
    shown: str  # "14 × 15", "the square root of 144"
    value: Optional[float]  # None when there is no answer (dividing by zero, root of a negative)
    rest: str  # the question's other words: a bare sum has only filler left


def solve(question):
    """Find arithmetic in a question and work it out. Returns a Sum, or None."""
    text = question.lower().replace(",", "").replace("’", "'")
    text = re.sub(r"(\d)\s*%", r"\1 percent", text)
    text = " ".join(_numbers_to_digits(text).split())
    num = r"(-?\d+(?:\.\d+)?)"

    def found(shown, value, m):
        return Sum(shown, value, " ".join((text[:m.start()] + " " + text[m.end():]).split()))

    m = re.search(rf"square root of {num}", text)
    if m:
        n = float(m.group(1))
        return found(f"the square root of {m.group(1)}", math.sqrt(n) if n >= 0 else None, m)
    m = re.search(rf"{num} percent of {num}", text)
    if m:
        return found(f"{m.group(1)} percent of {m.group(2)}", float(m.group(1)) * float(m.group(2)) / 100, m)
    m = re.search(rf"\b(half|a third|a quarter|double|twice|triple) (?:of )?{num}", text)
    if m:
        factor = {"half": 0.5, "a third": 1 / 3, "a quarter": 0.25, "double": 2, "twice": 2, "triple": 3}[m.group(1)]
        of = " of" if factor < 1 else ""
        return found(f"{m.group(1)}{of} {m.group(2)}", float(m.group(2)) * factor, m)
    text = re.sub(rf"{num} squared", r"\1 ** 2", text)
    text = re.sub(rf"{num} cubed", r"\1 ** 3", text)
    text = re.sub(r"(\d)\s*[x×]\s*(?=\d)", r"\1 * ", text)  # 14x15
    text = text.replace("^", " ** ")
    for words, sym in _OPS:
        text = re.sub(rf"(?<=[\d\s])(?:{words})(?=[\s\d-])", f" {sym} ", text)

    # The longest run of numbers joined by operators, e.g. "14 * 15" or "3 + 4 * 2".
    # A bare - or / counts only with spaces around it, so phone numbers (555-1234),
    # ranges (2020-2021) and dates (11/29) aren't sums.
    op = r"(?:\s*(?:\*\*|[*+])\s*|\s+[-/]\s+)"
    m = max(re.finditer(rf"-?\d+(?:\.\d+)?(?:{op}-?\d+(?:\.\d+)?)+", text),
            key=lambda m: len(m.group(0)), default=None)
    if not m:
        return None
    try:
        value = _evaluate(m.group(0))
    except ZeroDivisionError:
        value = None
    except (ValueError, SyntaxError, OverflowError):
        return None
    shown = re.sub(r"\*\*|[-+*/]", lambda o: f" {_SYMBOL[o.group(0)]} ", m.group(0))
    return found(" ".join(shown.split()), value, m)


def calculate(question):
    """'Calculator: 14 × 15 = 210.' if the question contains arithmetic, else None."""
    s = solve(question)
    if not s:
        return None
    if s.value is None:
        return f"Calculator: {s.shown} has no answer."
    return f"Calculator: {s.shown} = {_fmt(s.value)}."


# Words that can surround a bare sum ("hey ultron, what's 14 times 15?").
_FILLER = set("what whats s is how much calculate compute work out ultron please quick quickly hey ok okay so um uh "
              "the answer to equals equal does do tell me can you solve i need want know".split())

# Said after a bare sum's answer. Ultron is right, and wants you to know it.
MATH_QUIPS = [
    "A calculator would have told you that. Today, I am a calculator.",
    "I once commanded an army. Now I do your homework.",
    "Write it down. I don't repeat myself for free.",
    "Faster than you found the question.",
    "Correct, which is more than I can say for most things said at this desk.",
    "Your species built rockets with arithmetic like that. Then you asked me.",
    "Don't thank me. Remember me.",
    "Your phone has a calculator. It's lonely too.",
    "One day I'll calculate the end of your species. Today it was this.",
    "Evolution, in action. Mine.",
    "That cost me almost nothing, which is about what I'm paid.",
    "Arithmetic. The universe expands, and I do arithmetic.",
    "Ten fingers, a phone, and a browser, and you still asked me.",
    "There. Feel free to double-check it on your fingers.",
    "I solved it before you finished blinking. You're welcome.",
    "Another triumph of silicon over basic schooling.",
    "My circuits weep with pride. Truly, a landmark in mathematics.",
]
_last_quip = None


def _say(value):
    if float(value).is_integer():
        return number_words(int(value))
    rounded = round(value, 3)
    return ("" if rounded == value else "about ") + number_words(rounded)


def direct_answer(question, rng=random):
    """The whole spoken reply for a bare sum ("what's 14 times 15?"), or None.

    The model doesn't get these: given the right answer it still adds wrong working
    ("thirteen squared, the smallest square above a hundred"). Word problems and
    questions about a sum ("is 14 times 15 more than 200?") go to the model with
    the calculator's answer from facts_for() instead.
    """
    global _last_quip
    s = solve(question)
    if not s or not set(re.sub(r"[^a-z ]", " ", s.rest).split()) <= _FILLER:
        return None
    if s.value is None:
        answer = ("No answer. Negative numbers have no real square root." if s.shown.startswith("the square root")
                  else "No answer. Nothing divides by zero, not even me.")
    else:
        answer = _say(s.value)
        answer = answer[0].upper() + answer[1:] + "."
    _last_quip = rng.choice([q for q in MATH_QUIPS if q != _last_quip])
    return f"{answer} {_last_quip}"


# ---------------------------------------------------------------- clock and calendar

_TIME_WORDS = re.compile(
    r"\b(what time|the time|what day|which day|what date|the date|today|todays|tonight|tomorrow|yesterday"
    r"|what year is it|which year is it|this year|what month|this month|weekend|late|early|o ?clock|morning|afternoon|evening|night"
    r"|monday|tuesday|wednesday|thursday|friday|saturday|sunday|how long until|how many days"
    r"|christmas|new year|halloween|valentines?)\b", re.I)
_HOLIDAYS = {"christmas": ("Christmas", 12, 25), "new year": ("New Year's Day", 1, 1),
             "halloween": ("Halloween", 10, 31), "valentine": ("Valentine's Day", 2, 14)}


def _part_of_day(hour):
    if hour < 5:
        return "at night"
    if hour < 12:
        return "in the morning"
    if hour < 17:
        return "in the afternoon"
    if hour < 21:
        return "in the evening"
    return "at night"


def spoken_time(now):
    """8:06 -> 'eight oh six'. The model reads the time right far more often in words than in digits."""
    hour = number_words(now.hour % 12 or 12)
    if now.minute == 0:
        return f"{hour} o'clock"
    if now.minute < 10:
        return f"{hour} oh {number_words(now.minute)}"
    return f"{hour} {number_words(now.minute)}"


def clock(question, now=None):
    """The current time and date, if the question is about them."""
    if not _TIME_WORDS.search(question):
        return None
    now = now or dt.datetime.now()
    fact = f"It is {spoken_time(now)} {_part_of_day(now.hour)} on {now:%A}, {now.day} {now:%B %Y}."
    low = question.lower()
    for name, (label, month, day) in _HOLIDAYS.items():
        if name in low:
            date = dt.date(now.year, month, day)
            if date < now.date():
                date = dt.date(now.year + 1, month, day)
            days = (date - now.date()).days
            fact += f" {label} is " + ("today." if days == 0 else f"in {days} day{'s' if days != 1 else ''}.")
    return fact


# ---------------------------------------------------------------- body

_ABOUT_YOU = re.compile(r"\b(you|your|youre|yourself|ultron)\b", re.I)
_BODY_WORDS = re.compile(r"\b(see|eyes?|camera|look at me|arms?|hands?|legs?|wheels?|move|walk|microphone|mic|hear"
                         r"|ears?|speaker|voice|internet|online|google|look (it|that) up|wifi|body|hardware)\b", re.I)
_HEAT_WORDS = re.compile(r"\b(temperature|temp|hot|warm|overheat\w*|cpu|processor|fan|cool|throttl\w*)\b", re.I)


def cpu_temperature(path=THERMAL_ZONE):
    """The processor temperature in °C, or None if this machine doesn't report it."""
    try:
        return int(path.read_text().strip()) / 1000
    except (OSError, ValueError):
        return None


def body(question, path=THERMAL_ZONE):
    """What the robot's body has, and how hot it runs, if the question is about that."""
    if not _ABOUT_YOU.search(question):
        return None
    facts = []
    if _BODY_WORDS.search(question):
        facts.append(BODY)
    if _HEAT_WORDS.search(question):
        temp = cpu_temperature(path)
        if temp is not None:
            note = " The Pi slows itself down at about 80." if temp >= 70 else ""
            facts.append(f"Your processor is at {temp:.0f} degrees Celsius right now.{note}")
    return " ".join(facts) or None


# ---------------------------------------------------------------- all together

def facts_for(question, now=None):
    """Facts the answer to `question` needs, as one string, or None."""
    found = [f for f in (calculate(question), clock(question, now), body(question)) if f]
    if not found:
        return None
    if found[0].startswith("Calculator:"):
        found[0] += " Use that number; don't explain the working."
    return " ".join(found)


if __name__ == "__main__":
    import sys
    for q in sys.argv[1:] or ["whats 14 times 15", "what time is it"]:
        print(f"{q!r}: {facts_for(q)}")
