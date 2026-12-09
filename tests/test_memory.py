"""Unit tests for memory extraction and retrieval."""

import pytest

from app.llm.mock import MockLLM
from app.memory.extractors import FallbackExtractor, LLMExtractor, RuleBasedExtractor
from app.memory.retriever import MemoryRetriever
from app.models import Memory


def keys(message: str) -> dict[str, str]:
    return {c.key: c.value for c in RuleBasedExtractor().extract(message)}


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "I'm planning to switch jobs next year, and I prefer advice in Hindi.",
            {"career_goal", "language_preference"},
        ),
        ("I love painting and I'm a software engineer.", {"interest:painting", "occupation"}),
        (
            "My name is Riya. I was born on 12 March 1995 at 6:30 am in Jaipur.",
            {"name", "birth_date", "birth_time", "birth_place"},
        ),
        ("I'm married and I have two kids.", {"relationship_status", "family:kid"}),
        ("We are hoping to buy a house in Pune.", {"finance_goal"}),
        ("I live in Bangalore and I work at Infosys.", {"location", "employer"}),
    ],
)
def test_rule_extractor_captures_useful_facts(message, expected):
    assert set(keys(message)) == expected


@pytest.mark.parametrize(
    "message",
    [
        "What should I focus on for my career?",
        "Why do you say that?",
        "I want to know my horoscope for today",
        "Hi! How are you?",
        "Should I switch jobs next year?",
    ],
)
def test_rule_extractor_ignores_questions_and_small_talk(message):
    assert keys(message) == {}


def test_language_preference_is_captured_even_inside_a_question():
    assert keys("Can you answer in Hindi?") == {"language_preference": "Prefers responses in Hindi"}


def test_llm_extractor_validates_llm_output():
    llm = MockLLM(
        json_response={
            "memories": [
                {
                    "key": "career_goal",
                    "category": "career",
                    "value": "Plans to switch jobs next year",
                    "confidence": 0.95,
                },
                {"key": "Bad Key!", "category": "career", "value": "dropped", "confidence": 0.9},
                {"key": "career_hunch", "category": "career", "value": "dropped", "confidence": 0.2},
            ]
        }
    )
    extractor = FallbackExtractor(LLMExtractor(llm), RuleBasedExtractor())

    result = {c.key: c.value for c in extractor.extract("I'm planning to switch jobs next year.")}

    # Malformed keys and low-confidence items are dropped.
    assert result == {"career_goal": "Plans to switch jobs next year"}


@pytest.mark.parametrize(
    "malformed",
    [{"memories": [{"key": "career_goal"}]}, {"memories": [None]}, ["not", "an", "object"]],
)
def test_llm_extractor_falls_back_to_rules_on_malformed_output(malformed):
    extractor = FallbackExtractor(LLMExtractor(MockLLM(json_response=malformed)), RuleBasedExtractor())
    assert {c.key for c in extractor.extract("I prefer advice in Hindi.")} == {"language_preference"}


def test_llm_extractor_falls_back_to_rules_when_llm_fails():
    extractor = FallbackExtractor(LLMExtractor(MockLLM(fail=True)), RuleBasedExtractor())
    assert {c.key for c in extractor.extract("I prefer advice in Hindi.")} == {"language_preference"}


def _memory(id_: int, key: str, category: str, value: str) -> Memory:
    return Memory(key, category, value, 0.8, f"2026-01-0{id_}")


MEMORIES = [
    _memory(1, "career_goal", "career", "I'm planning to switch jobs next year"),
    _memory(2, "language_preference", "preference", "Prefers responses in Hindi"),
    _memory(3, "interest:painting", "interests", "Interested in painting"),
    _memory(4, "relationship_goal", "relationship", "I'm hoping to get married soon"),
    _memory(5, "birth_date", "astro_profile", "Born on 12 March 1995"),
]


def selected(query: str, previous: str | None = None) -> list[str]:
    return [s.memory.key for s in MemoryRetriever(top_k=5).select(query, MEMORIES, previous)]


def test_retriever_prioritises_topic_and_always_includes_language():
    assert selected("What should I focus on for my career?") == ["language_preference", "career_goal"]


def test_retriever_matches_on_shared_keywords():
    assert "interest:painting" in selected("Is painting a good side income?")


def test_retriever_uses_astro_profile_for_chart_questions():
    assert "birth_date" in selected("What does my birth chart say?")


def test_retriever_borrows_topic_from_previous_question_for_follow_ups():
    assert selected("Why do you say that?") == ["language_preference"]
    assert "career_goal" in selected("Why do you say that?", previous="How is my career looking?")


def test_retriever_returns_everything_for_general_recall():
    assert set(selected("What do you remember about me?")) == {m.key for m in MEMORIES}
    # ...even right after a topical question, whose topic must not be borrowed.
    after_career = selected("What do you remember about me?", previous="How is my career looking?")
    assert set(after_career) == {m.key for m in MEMORIES}
