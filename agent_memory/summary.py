"""Rolling summaries of messages that fell out of the recent window.

A summarizer is any ``fn(previous_summary: str, messages: list[dict]) -> str``.
Plug in an LLM call (see README); :class:`ExtractiveSummarizer` is a
deterministic offline default that keeps the first sentence of each message.
"""
from __future__ import annotations

import re
from typing import Any, Callable

from .buffer import is_tool_result
from .tokens import message_text

Summarizer = Callable[[str, list[dict[str, Any]]], str]

_SENTENCE_END = re.compile(r"(?<=[.!?])\s")


def first_sentence(text: str, max_chars: int = 160) -> str:
    """First sentence of ``text`` on one line, cut at ``max_chars``.

    >>> first_sentence("Book a flight to Austin. Then a hotel.")
    'Book a flight to Austin.'
    >>> first_sentence("x" * 10, max_chars=5)
    'xxxx…'
    """
    text = " ".join(text.split())
    sentence = _SENTENCE_END.split(text, maxsplit=1)[0]
    if len(sentence) > max_chars:
        sentence = sentence[: max_chars - 1].rstrip() + "…"
    return sentence


class ExtractiveSummarizer:
    """Keeps one short line per message, at most ``max_lines`` lines (newest kept)."""

    def __init__(self, max_lines: int = 20, max_chars: int = 160, include_tools: bool = False) -> None:
        if max_lines < 1:
            raise ValueError("max_lines must be >= 1")
        self.max_lines = max_lines
        self.max_chars = max_chars
        self.include_tools = include_tools

    def __call__(self, previous: str, messages: list[dict[str, Any]]) -> str:
        lines = [ln for ln in previous.splitlines() if ln.strip()]
        for msg in messages:
            if is_tool_result(msg) and not self.include_tools:
                continue
            text = message_text(msg) if isinstance(msg.get("content"), str) else _text_blocks(msg)
            if msg.get("tool_calls") and not self.include_tools and not text:
                continue
            if text:
                lines.append(f"- {msg.get('role', '?')}: {first_sentence(text, self.max_chars)}")
        return "\n".join(lines[-self.max_lines:])


def _text_blocks(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, list):
        return " ".join(str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text")
    return "" if content is None else str(content)


SUMMARY_PROMPT = (
    "Update the running summary of a conversation between a user and an AI assistant.\n"
    "Keep facts, decisions, open tasks and user preferences. Drop small talk. "
    "Use short bullet points.\n\n"
    "Current summary:\n{previous}\n\nNew messages:\n{transcript}\n\nUpdated summary:"
)


def llm_summarizer(complete: Callable[[str], str], prompt: str = SUMMARY_PROMPT) -> Summarizer:
    """Wrap any ``complete(prompt) -> str`` LLM call as a summarizer.

    >>> s = llm_summarizer(lambda p: "- user wants Austin")
    >>> s("", [{"role": "user", "content": "Fly me to Austin"}])
    '- user wants Austin'
    """

    def summarize(previous: str, messages: list[dict[str, Any]]) -> str:
        transcript = "\n".join(f"{m.get('role', '?')}: {message_text(m)}" for m in messages)
        return complete(prompt.format(previous=previous or "(empty)", transcript=transcript)).strip()

    return summarize
