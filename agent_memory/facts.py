"""Tiny rule-based fact extractor for user messages.

It catches explicit statements ("my name is ...", "I prefer ...",
"remember that ...") so they can go to long-term memory without an LLM call.
For richer extraction, pass your own ``extractor`` to :class:`AgentMemory`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_END = r"(?=[.!?;,\n]|\s+(?:and|but|so)\s+i\b|$)"
_THING = r"(.+?)" + _END
_THIRD_PERSON = {
    "prefer": "prefers", "like": "likes", "love": "loves", "hate": "hates",
    "dislike": "dislikes", "don't like": "doesn't like", "do not like": "does not like",
}


@dataclass(frozen=True)
class Fact:
    text: str
    importance: float
    kind: str


_RULES: list[tuple[str, re.Pattern[str], str, float]] = [
    ("name", re.compile(r"\bmy name is ([\w'-]+(?: [\w'-]+)?)", re.I), "User's name is {0}", 0.9),
    ("name", re.compile(r"\bcall me ([\w'-]+)", re.I), "User wants to be called {0}", 0.9),
    ("location", re.compile(r"\bi(?:'m| am) (?:based|located|living) in " + _THING, re.I), "User is based in {0}", 0.7),
    ("location", re.compile(r"\bi live in " + _THING, re.I), "User lives in {0}", 0.7),
    ("work", re.compile(r"\bi work (?:at|for) " + _THING, re.I), "User works at {0}", 0.7),
    ("constraint", re.compile(r"\bi(?:'m| am) allergic to " + _THING, re.I), "User is allergic to {0}", 1.0),
    ("preference", re.compile(r"\bi (?:really )?(prefer|like|love|hate|dislike|don't like|do not like) " + _THING, re.I),
     "User {0} {1}", 0.6),
    ("explicit", re.compile(r"\bremember (?:that )?" + _THING, re.I), "{0}", 0.8),
]


def extract_facts(text: str) -> list[Fact]:
    """Return explicit user facts found in ``text`` (first-person statements only).

    >>> [f.text for f in extract_facts("Hi, my name is Priya. I prefer aisle seats!")]
    ["User's name is Priya", 'User prefers aisle seats']
    >>> extract_facts("What is the weather?")
    []
    """
    facts: list[Fact] = []
    seen: set[str] = set()
    for kind, pattern, template, importance in _RULES:
        for match in pattern.finditer(text):
            groups = [g.strip() for g in match.groups()]
            if not all(groups):
                continue
            if kind == "preference":
                groups[0] = _THIRD_PERSON[groups[0].lower()]
            elif kind == "explicit":
                groups[0] = _to_third_person(groups[0])
            fact = template.format(*groups)
            key = fact.lower()
            if key not in seen:
                seen.add(key)
                facts.append(Fact(fact, importance, kind))
    return facts


def _to_third_person(clause: str) -> str:
    """'my flight is Friday' -> "User's flight is Friday"; 'I am vegan' -> 'User is vegan'."""
    clause = re.sub(r"^my\b", "User's", clause, flags=re.I)
    clause = re.sub(r"^i(?:'m| am)\b", "User is", clause, flags=re.I)
    clause = re.sub(r"^i\b", "User", clause, flags=re.I)
    return clause
