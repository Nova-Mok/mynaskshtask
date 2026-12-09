"""Keyword lexicon used both to categorise memories and to detect what a question is about.

Sharing one lexicon between extraction and retrieval keeps the two sides consistent: a memory
filed under "career" is found by any question that the same lexicon tags as "career".
"""

import re

# Memory categories that are not life-topics but are handled specially by the retriever.
PREFERENCE = "preference"
PROFILE = "profile"
ASTRO_PROFILE = "astro_profile"
INTERESTS = "interests"
PERSONAL = "personal"

TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "career": (
        "job",
        "career",
        "work",
        "office",
        "promotion",
        "boss",
        "business",
        "startup",
        "profession",
        "salary",
        "interview",
        "resign",
        "employer",
        "company",
        "manager",
        "colleague",
        "hike",
        "appraisal",
        "occupation",
        "freelanc",
    ),
    "relationship": (
        "love",
        "relationship",
        "partner",
        "marriage",
        "married",
        "marry",
        "wedding",
        "boyfriend",
        "girlfriend",
        "spouse",
        "husband",
        "wife",
        "dating",
        "breakup",
        "compatib",
        "romance",
        "engaged",
        "fiance",
    ),
    "health": (
        "health",
        "fitness",
        "exercise",
        "diet",
        "sleep",
        "stress",
        "anxiety",
        "illness",
        "gym",
        "yoga",
        "medical",
        "weight",
        "disease",
        "wellness",
    ),
    "finance": (
        "money",
        "financ",
        "invest",
        "saving",
        "loan",
        "debt",
        "wealth",
        "property",
        "stock",
        "income",
        "budget",
        "expense",
        "house",
        "flat",
        "apartment",
    ),
    "education": (
        "study",
        "studies",
        "exam",
        "college",
        "university",
        "degree",
        "course",
        "school",
        "masters",
        "mba",
        "phd",
        "admission",
    ),
    "family": (
        "family",
        "parent",
        "mother",
        "father",
        "mom",
        "dad",
        "kid",
        "children",
        "child",
        "son",
        "daughter",
        "sibling",
        "brother",
        "sister",
        "baby",
    ),
    "travel": (
        "travel",
        "abroad",
        "relocat",
        "visa",
        "trip",
        "overseas",
        "migrat",
        "emigrat",
    ),
    "spirituality": (
        "meditat",
        "spiritual",
        "puja",
        "temple",
        "mantra",
        "remedy",
        "remedies",
        "gemstone",
        "prayer",
        "karma",
    ),
    INTERESTS: ("hobby", "hobbies", "interest", "passion", "free time", "leisure"),
    ASTRO_PROFILE: (
        "horoscope",
        "kundli",
        "kundali",
        "birth chart",
        "chart",
        "planet",
        "saturn",
        "jupiter",
        "mars",
        "venus",
        "mercury",
        "rahu",
        "ketu",
        "zodiac",
        "rashi",
        "nakshatra",
        "dasha",
        "transit",
        "astrolog",
        "retrograde",
        "sun sign",
        "moon sign",
        "ascendant",
        "lagna",
    ),
}

_WORD_RE = re.compile(r"[a-z][a-z']+")
_NOT_LIFE_TOPICS = frozenset({ASTRO_PROFILE, INTERESTS})


def _keyword_in(keyword: str, text: str, tokens: list[str]) -> bool:
    if " " in keyword:
        return keyword in text
    # Short keywords match whole words (plus a plural "s"); longer ones also match as
    # prefixes (invest -> investment).
    if len(keyword) <= 3:
        return keyword in tokens or f"{keyword}s" in tokens
    return any(tok.startswith(keyword) for tok in tokens)


def detect_topics(text: str) -> set[str]:
    """Return every topic whose keywords appear in `text`."""
    lowered = text.lower()
    tokens = _WORD_RE.findall(lowered)
    return {
        topic
        for topic, keywords in TOPIC_KEYWORDS.items()
        if any(_keyword_in(kw, lowered, tokens) for kw in keywords)
    }


def primary_topic(text: str) -> str | None:
    """Pick the single best life-topic for a piece of text (most keyword hits wins)."""
    lowered = text.lower()
    tokens = _WORD_RE.findall(lowered)
    best, best_hits = None, 0
    for topic, keywords in TOPIC_KEYWORDS.items():
        if topic in _NOT_LIFE_TOPICS:
            continue
        hits = sum(_keyword_in(kw, lowered, tokens) for kw in keywords)
        if hits > best_hits:
            best, best_hits = topic, hits
    return best
