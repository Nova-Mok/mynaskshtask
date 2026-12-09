"""Decide what in a user message is worth remembering long-term.

Two strategies share one interface (`MemoryExtractor`):

* `RuleBasedExtractor` – deterministic regex/keyword rules. Fast, free, testable; the default.
* `LLMExtractor`       – structured JSON from the LLM; handles any phrasing. Wrapped in
                         `FallbackExtractor` so it degrades to the rules if the LLM fails.

Only *useful* facts become memories (goals, preferences, interests, personal facts).
Questions, greetings and small talk produce nothing, so not every message is stored.
"""

import logging
import re
from typing import Any, Protocol

from app.llm.base import LLMClient, LLMError
from app.memory import topics
from app.models import MemoryCandidate

logger = logging.getLogger(__name__)

MAX_VALUE_CHARS = 300
MIN_LLM_CONFIDENCE = 0.5


class MemoryExtractor(Protocol):
    def extract(self, message: str) -> list[MemoryCandidate]: ...


# --------------------------------------------------------------------------------------
# Rule-based extraction
# --------------------------------------------------------------------------------------

_LANGUAGES = (
    "hindi",
    "english",
    "hinglish",
    "tamil",
    "telugu",
    "bengali",
    "marathi",
    "gujarati",
    "kannada",
    "malayalam",
    "punjabi",
    "urdu",
    "odia",
    "assamese",
)
_LANG = "|".join(_LANGUAGES)
_ZODIAC = "aries|taurus|gemini|cancer|leo|virgo|libra|scorpio|sagittarius|capricorn|aquarius|pisces"
_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_END = r"(?=\s+(?:and|but|with|since|for|on|at)\b|[,.!?;]|$)"

_LANGUAGE_PATTERNS = [
    re.compile(rf"\b(?:prefer|use|want)\s+({_LANG})\b", re.I),
    re.compile(rf"\b(?:prefer|like|want|need)\b[^.!?]*?\bin\s+({_LANG})\b", re.I),
    re.compile(rf"\b(?:reply|respond|answer|talk|speak|write|explain)\b[^.!?]*?\bin\s+({_LANG})\b", re.I),
    re.compile(rf"\blanguage\b[^.!?]*?\b({_LANG})\b", re.I),
]

# (key, category, pattern, value template, confidence)
_FACT_RULES: list[tuple[str, str, re.Pattern[str], str, float]] = [
    (
        "name",
        topics.PROFILE,
        re.compile(r"\b(?:my name is|call me)\s+([a-z]+(?:\s+[a-z]+)?)" + _END, re.I),
        "Name is {}",
        0.9,
    ),
    (
        "birth_date",
        topics.ASTRO_PROFILE,
        re.compile(
            r"\b(?:born (?:on|in)|birth ?date is|date of birth is|dob is)\s+"
            r"((?:\d{1,2}(?:st|nd|rd|th)?\s+)?(?:" + _MONTHS + r")\s*\d{0,2}(?:st|nd|rd|th)?,?\s*\d{4}"
            r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})",
            re.I,
        ),
        "Born on {}",
        0.9,
    ),
    (
        "birth_time",
        topics.ASTRO_PROFILE,
        re.compile(
            r"\b(?:born\b[^.!?]*?\bat|birth time is|time of birth is)\s+"
            r"(\d{1,2}:\d{2}\s*(?:am|pm)?|\d{1,2}\s*(?:am|pm))",
            re.I,
        ),
        "Born at {}",
        0.9,
    ),
    (
        "birth_place",
        topics.ASTRO_PROFILE,
        re.compile(
            r"\b(?:born\b[^.!?]*?\bin|birth ?place is|place of birth is)\s+"
            r"(?!(?:" + _MONTHS + r")\b)([a-z][a-z .'-]*?)" + _END,
            re.I,
        ),
        "Born in {}",
        0.85,
    ),
    (
        "zodiac_sign",
        topics.ASTRO_PROFILE,
        re.compile(rf"\b(?:i(?:'m| am) an?|my (?:sun |moon )?sign is|my rashi is)\s+({_ZODIAC})\b", re.I),
        "Zodiac sign is {}",
        0.85,
    ),
    (
        "location",
        topics.PERSONAL,
        re.compile(
            r"\b(?:i (?:live|stay) in|i(?:'m| am) based in|i(?:'m| am) from)\s+"
            r"([a-z][a-z .'-]*?)" + _END,
            re.I,
        ),
        "Lives in {}",
        0.8,
    ),
    (
        "occupation",
        "career",
        re.compile(
            r"\bi(?:'m| am)?\s*(?:working|work) as\s+(?:an?\s+)?([a-z][a-z ]*?)"
            r"(?=\s+(?:at|in|for)\b|[,.!?;]|$)",
            re.I,
        ),
        "Occupation: {}",
        0.85,
    ),
    (
        "occupation",
        "career",
        re.compile(
            r"\bi(?:'m| am) an?\s+((?:[a-z]+\s+){0,2}(?:engineer|developer|doctor|teacher|"
            r"designer|manager|student|lawyer|analyst|consultant|nurse|accountant|founder|"
            r"architect|scientist|writer|artist|entrepreneur|banker))\b",
            re.I,
        ),
        "Occupation: {}",
        0.8,
    ),
    (
        "employer",
        "career",
        re.compile(
            r"\bi work (?:at|for)\s+([a-z0-9][a-z0-9 &.'-]*?)"
            r"(?=\s+(?:as|and|but|since)\b|[,.!?;]|$)",
            re.I,
        ),
        "Works at {}",
        0.8,
    ),
    (
        "relationship_status",
        "relationship",
        re.compile(
            r"\bi(?:'m| am) (?:currently |now )?(single|married|engaged|divorced|separated|"
            r"widowed|in a relationship)\b",
            re.I,
        ),
        "Is {}",
        0.85,
    ),
]

_FAMILY_RE = re.compile(
    r"\bi have (a|an|one|two|three|four|\d+) (kids?|children|sons?|daughters?|brothers?|"
    r"sisters?|siblings?)\b",
    re.I,
)

_GOAL_MARKER = re.compile(
    r"\b(?:plan|plans|planning|planned|want|wants|wanting|hope|hoping|goal|aim|aiming|"
    r"intend|intending|thinking (?:of|about)|trying|going to|gonna|would like to|"
    r"'d like to|wish to|dream|looking to|considering|preparing)\b",
    re.I,
)
_STRONG_GOAL_MARKER = re.compile(r"\b(?:plan|plans|planning|goal|aim|aiming|intend|intending)\b", re.I)
# "I want to know my horoscope" is a request, not a goal.
_REQUEST_RE = re.compile(
    r"\bwant(?:s)? to (?:know|ask|understand|see|check|hear|find out|learn about)\b", re.I
)
_INTEREST_RE = re.compile(
    r"^(?:i|we)\s+(?:really\s+|also\s+|absolutely\s+)?(?:love|enjoy|like|adore)\s+"
    r"(?!to\b|it\b|that\b|this\b|you\b|your\b|when\b|how\b)(?P<obj>.+)$"
    r"|^i(?:'m| am)\s+(?:really\s+|also\s+)?(?:into|interested in|passionate about|fond of)\s+(?P<obj2>.+)$",
    re.I,
)
_QUESTION_START = re.compile(
    r"^(?:what|why|how|when|where|who|which|whom|whose|should|could|would|can|will|do|does|"
    r"did|is|are|am|was|were|shall|may|might|tell me)\b",
    re.I,
)
_FILLER = re.compile(r"^(?:actually|also|btw|by the way|well|so|and|but|ok|okay|hey|hi|hello)[,\s]+", re.I)
_FIRST_PERSON = re.compile(r"\b(?:i|i'm|im|i've|i'd|i'll|my|me|we|our)\b", re.I)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE_SPLIT = re.compile(r",?\s+(?:and|but|also|so)\s+(?=(?:i|i'm|im|i've|i'd|my|we)\b)|;\s*", re.I)
_STOP_SLUG = {"the", "a", "an", "and", "of", "to", "in", "on", "my", "playing", "doing", "reading"}


def _clean(text: str) -> str:
    text = text.strip().strip(" ,.;:!?\"'")
    return text[:MAX_VALUE_CHARS]


def _split_statements(message: str) -> list[str]:
    """Split a message into clauses and keep only statements (drop questions)."""
    statements = []
    for sentence in _SENTENCE_SPLIT.split(message):
        is_question = sentence.strip().endswith("?")
        for clause in _CLAUSE_SPLIT.split(sentence):
            clause = clause.strip()
            while _FILLER.match(clause):
                clause = _FILLER.sub("", clause, count=1).strip()
            if not clause or is_question or _QUESTION_START.match(clause):
                continue
            statements.append(clause)
    return statements


def _slug(text: str) -> str:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP_SLUG]
    return "_".join(words[:3]) or "general"


class RuleBasedExtractor:
    def extract(self, message: str) -> list[MemoryCandidate]:
        found: dict[str, MemoryCandidate] = {}

        def add(candidate: MemoryCandidate) -> None:
            # First match per key wins within a single message.
            found.setdefault(candidate.key, candidate)

        # Explicit preferences and facts are captured even inside a question
        # ("Can you answer in Hindi?").
        for pattern in _LANGUAGE_PATTERNS:
            if m := pattern.search(message):
                add(
                    MemoryCandidate(
                        "language_preference",
                        topics.PREFERENCE,
                        f"Prefers responses in {m.group(1).title()}",
                        0.9,
                    )
                )
                break

        for key, category, pattern, template, confidence in _FACT_RULES:
            if m := pattern.search(message):
                add(MemoryCandidate(key, category, template.format(_clean(m.group(1))), confidence))

        for m in _FAMILY_RE.finditer(message):
            noun = m.group(2).lower()
            add(
                MemoryCandidate(
                    f"family:{noun.rstrip('s')}", "family", f"Has {m.group(1).lower()} {noun}", 0.85
                )
            )

        # Goals and interests come only from statements, never from questions.
        for clause in _split_statements(message):
            if m := _INTEREST_RE.match(clause):
                obj = _clean(m.group("obj") or m.group("obj2"))
                if obj and not any(lang in obj.lower() for lang in _LANGUAGES):
                    add(
                        MemoryCandidate(
                            f"interest:{_slug(obj)}", topics.INTERESTS, f"Interested in {obj}", 0.75
                        )
                    )
                continue

            if self._is_goal(clause):
                topic = topics.primary_topic(clause)
                if topic:
                    add(MemoryCandidate(f"{topic}_goal", topic, _clean(clause), 0.7))
                elif _STRONG_GOAL_MARKER.search(clause):
                    add(MemoryCandidate("personal_goal", topics.PERSONAL, _clean(clause), 0.6))

        return list(found.values())

    @staticmethod
    def _is_goal(clause: str) -> bool:
        return (
            len(clause.split()) >= 4
            and _FIRST_PERSON.search(clause) is not None
            and _GOAL_MARKER.search(clause) is not None
            and _REQUEST_RE.search(clause) is None
        )


# --------------------------------------------------------------------------------------
# LLM-based extraction
# --------------------------------------------------------------------------------------

_CATEGORIES = sorted({topics.PREFERENCE, topics.PROFILE, topics.PERSONAL, *topics.TOPIC_KEYWORDS.keys()})
_KEY_RE = re.compile(r"^[a-z_]+(?::[a-z0-9_]+)?$")

_EXTRACTION_SYSTEM = f"""You extract long-term memories about a user from one chat message \
sent to an astrology assistant.

Save only durable, useful facts: goals and plans, preferences (e.g. preferred language), \
interests, and important personal facts (birth details, occupation, relationship status, \
family, location). Save nothing for questions, greetings, small talk or one-off requests. \
Most messages contain nothing worth saving; return an empty list then.

Keys: use these where they fit: language_preference, name, birth_date, birth_time, \
birth_place, zodiac_sign, location, occupation, employer, relationship_status, \
<topic>_goal (e.g. career_goal, finance_goal), interest:<slug> (e.g. interest:painting), \
family:<slug>. Keys are lowercase snake_case.
Categories: one of {", ".join(_CATEGORIES)}.
Value: one short third-person sentence, e.g. "Plans to switch jobs next year".
Confidence: 0-1, how certain it is that the user stated this as a lasting fact about themselves."""

_EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "memories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "category": {"type": "string", "enum": _CATEGORIES},
                    "value": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["key", "category", "value", "confidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["memories"],
    "additionalProperties": False,
}


class LLMExtractor:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def extract(self, message: str) -> list[MemoryCandidate]:
        """Raises LLMError on provider failure so the caller can fall back to rules."""
        data = self._llm.generate_json(_EXTRACTION_SYSTEM, message, _EXTRACTION_SCHEMA)
        try:
            items = [
                (
                    item["key"].strip().lower(),
                    item["category"],
                    _clean(item["value"]),
                    float(item["confidence"]),
                )
                for item in data["memories"]
            ]
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            # Schema-constrained output should never get here, but a malformed reply must
            # trigger the rules fallback rather than fail the whole chat request.
            raise LLMError(f"LLM returned malformed memories: {exc!r}") from exc
        return [
            MemoryCandidate(key, category, value, confidence)
            for key, category, value, confidence in items
            if _KEY_RE.match(key) and category in _CATEGORIES and value and confidence >= MIN_LLM_CONFIDENCE
        ]


class FallbackExtractor:
    """Uses the LLM extractor, and the rules only if the LLM fails.

    The two are not merged: they name the same fact differently (e.g. `interest:painting`
    vs `interest:painting_weekends`), so a union would store duplicates.
    """

    def __init__(self, primary: LLMExtractor, fallback: RuleBasedExtractor) -> None:
        self._primary = primary
        self._fallback = fallback

    def extract(self, message: str) -> list[MemoryCandidate]:
        try:
            return self._primary.extract(message)
        except LLMError as exc:
            logger.warning("LLM memory extraction failed, using rules: %s", exc)
            return self._fallback.extract(message)


def build_extractor(mode: str, llm: LLMClient) -> MemoryExtractor:
    if mode == "llm":
        return FallbackExtractor(LLMExtractor(llm), RuleBasedExtractor())
    return RuleBasedExtractor()
