"""Text normalisation for Arabic and English keyword search."""

import re

_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")  # short vowels + tatweel
_TOKEN = re.compile(r"[a-z0-9]+(?::[0-9]+)?|[\u0621-\u064A]+")
_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
# Longest first. "وال" = "and the", "بال" = "with the", and so on.
_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و")
_SUFFIXES = ("هما", "ات", "ون", "ين", "ها", "ان", "ه", "ي")

# Question words and particles that say nothing about the topic.
_STOPWORDS = frozenset(
    """a an and any are as at be before by can do does for from get have how i if in into is it
    long many me most much my need of off on or our should so take tell that the then there they
    this to up use we what when which while who will with you your
    ما ماذا من في علي الي عن هل كم متي كيف اي او ان لا الا قبل بعد كل هذا هذه التي الذي عند عندما
    يجب يمكن يمكنني لي بي خلال ثم دون بدون اثناء""".split()
)


def detect_language(text: str) -> str:
    """Return 'ar' if Arabic letters outnumber Latin ones, else 'en'."""
    arabic = len(re.findall(r"[\u0621-\u064A]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    return "ar" if arabic > latin else "en"


def normalise(text: str) -> str:
    """Remove spelling variation that does not change meaning."""
    text = _DIACRITICS.sub("", text.lower())
    return text.translate(_LETTERS).translate(_DIGITS)


def _stem(token: str) -> str:
    """Light stemming: strip one common prefix and suffix, keep at least 3 letters."""
    if "\u0621" <= token[0] <= "\u064a":
        for prefix in _PREFIXES:
            if token.startswith(prefix) and len(token) - len(prefix) >= 3:
                token = token[len(prefix) :]
                break
        for suffix in _SUFFIXES:
            if token.endswith(suffix) and len(token) - len(suffix) >= 3:
                return token[: -len(suffix)]
        return token
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


def tokenise(text: str, light_stem: bool = True) -> list[str]:
    """Split into search tokens. With light_stem=False, only lowercase and split."""
    if not light_stem:
        return re.findall(r"\w+", text.lower())
    return [_stem(t) for t in _TOKEN.findall(normalise(text)) if t not in _STOPWORDS]


def numbers(text: str) -> set[str]:
    """All numbers in a text, with Arabic-Indic digits converted. '09:00' stays whole."""
    return set(re.findall(r"\d+(?::\d+)?", text.translate(_DIGITS)))
