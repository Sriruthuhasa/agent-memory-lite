"""AgentMemory: recent window + rolling summary + long-term recall in one budget."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from .buffer import ConversationBuffer, Message, group_units
from .facts import Fact, extract_facts
from .longterm import LongTermMemory, Recall, _atomic_write_json
from .summary import ExtractiveSummarizer, Summarizer
from .tokens import Counter, estimate_tokens, message_text

Extractor = Callable[[str], list[Fact]]


@dataclass
class Context:
    """What to send to the model for the next call."""

    system: str
    messages: list[Message]
    tokens: int
    recalled: list[Recall] = field(default_factory=list)
    dropped_messages: int = 0

    def to_openai(self) -> list[Message]:
        """Chat Completions style: system prompt as the first message."""
        head = [{"role": "system", "content": self.system}] if self.system else []
        return head + [dict(m) for m in self.messages]

    def to_anthropic(self) -> dict[str, Any]:
        """Messages API style: ``system`` is a separate field."""
        return {"system": self.system, "messages": [dict(m) for m in self.messages]}


class AgentMemory:
    """Memory for a chat agent.

    * every message goes into a :class:`ConversationBuffer`;
    * when the buffer passes ``max_recent_tokens`` the oldest units are moved
      into a rolling summary (``summarizer``), keeping tool calls with results;
    * user facts are optionally extracted into :class:`LongTermMemory`;
    * :meth:`build_context` packs system prompt, summary, recalled memories and
      the newest messages into one token budget.
    """

    def __init__(
        self,
        system: str = "",
        *,
        max_recent_tokens: int = 2000,
        compact_to: float = 0.6,
        keep_last_units: int = 2,
        summarizer: Summarizer | None = None,
        long_term: LongTermMemory | None = None,
        auto_extract: bool | Extractor = False,
        counter: Counter = estimate_tokens,
        user: str | None = None,
    ) -> None:
        if not 0 < compact_to <= 1:
            raise ValueError("compact_to must be in (0, 1]")
        self.system = system
        self.max_recent_tokens = max_recent_tokens
        self.compact_to = compact_to
        self.keep_last_units = keep_last_units
        self.summarizer: Summarizer = summarizer or ExtractiveSummarizer()
        self.long_term = long_term if long_term is not None else LongTermMemory()
        self.extractor: Extractor | None = (
            extract_facts if auto_extract is True else (auto_extract or None)
        )
        self.counter = counter
        self.user = user
        self.buffer = ConversationBuffer(counter)
        self.summary = ""
        self.compactions = 0

    # -- writing ---------------------------------------------------------
    def add(self, role: str, content: Any, **extra: Any) -> Message:
        msg = self.buffer.add(role, content, **extra)
        self._after_add(msg)
        return msg

    def add_message(self, message: Message) -> Message:
        msg = self.buffer.add_message(message)
        self._after_add(msg)
        return msg

    def _after_add(self, msg: Message) -> None:
        if self.extractor and msg.get("role") == "user" and isinstance(msg.get("content"), str):
            for fact in self.extractor(msg["content"]):
                self.remember(fact.text, importance=fact.importance, meta={"kind": fact.kind})
        self._maybe_compact()

    def remember(self, text: str, importance: float = 0.5, meta: dict[str, Any] | None = None, **kwargs: Any):
        meta = dict(meta or {})
        if self.user is not None:
            meta.setdefault("user", self.user)
        return self.long_term.remember(text, importance=importance, meta=meta, **kwargs)

    def _maybe_compact(self) -> None:
        if self.buffer.tokens() <= self.max_recent_tokens:
            return
        target = int(self.max_recent_tokens * self.compact_to)
        popped: list[Message] = []
        while (
            self.buffer.tokens() > target
            and len(self.buffer.units()) > self.keep_last_units
        ):
            popped.extend(self.buffer.pop_oldest(1))
        if popped:
            self.summary = self.summarizer(self.summary, popped)
            self.compactions += 1

    # -- reading ---------------------------------------------------------
    def last_user_text(self) -> str:
        for msg in reversed(self.buffer.messages):
            if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                return msg["content"]
        return ""

    def build_context(
        self,
        query: str | None = None,
        *,
        max_tokens: int = 4000,
        recall_k: int = 5,
        min_similarity: float = 0.1,
        memory_share: float = 0.25,
    ) -> Context:
        """Pack everything into ``max_tokens``.

        Order of priority: base system prompt, newest unit, summary, recalled
        memories (capped at ``memory_share`` of the budget), older messages.
        """
        count = self.counter
        query = self.last_user_text() if query is None else query
        newest = self.buffer.window(0, min_units=1) if self.buffer.messages else []
        newest_cost = sum(self.buffer.unit_tokens([m]) for m in newest)

        sections: list[str] = [self.system.strip()] if self.system.strip() else []
        used = count("\n\n".join(sections)) + newest_cost

        if self.summary:
            block = "## Earlier in this conversation\n" + self.summary
            if used + count(block) <= max_tokens:
                sections.append(block)
                used += count(block)

        recalled: list[Recall] = []
        if query and recall_k > 0 and len(self.long_term):
            filters = {"user": self.user} if self.user is not None else None
            cap = int(max_tokens * memory_share)
            lines: list[str] = []
            for r in self.long_term.recall(query, recall_k, filters=filters, min_similarity=min_similarity):
                line = f"- {r.text}"
                header = 0 if lines else count("## Things to remember\n")
                cost = count(line) + header
                if cost > cap or used + cost > max_tokens:
                    continue
                lines.append(line)
                recalled.append(r)
                cap -= cost
                used += cost
            if lines:
                sections.append("## Things to remember\n" + "\n".join(lines))

        system = "\n\n".join(sections)
        system_cost = count(system)
        remaining = max(0, max_tokens - system_cost)
        messages = self.buffer.window(remaining, min_units=1)
        tokens = system_cost + sum(self.buffer.unit_tokens([m]) for m in messages)
        return Context(system, messages, tokens, recalled, len(self.buffer) - len(messages))

    def stats(self) -> dict[str, Any]:
        return {
            "messages": len(self.buffer),
            "units": len(group_units(self.buffer.messages)),
            "recent_tokens": self.buffer.tokens(),
            "summary_tokens": self.counter(self.summary),
            "long_term_items": len(self.long_term),
            "compactions": self.compactions,
        }

    # -- persistence -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "system": self.system,
            "user": self.user,
            "summary": self.summary,
            "compactions": self.compactions,
            "messages": self.buffer.messages,
            "long_term": self.long_term.to_dict(),
        }

    def save(self, path: str) -> None:
        _atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str, **kwargs: Any) -> "AgentMemory":
        """Load a saved memory. Pass the same ``summarizer``/``long_term`` embedder as before."""
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        kwargs.setdefault("system", data.get("system", ""))
        kwargs.setdefault("user", data.get("user"))
        mem = cls(**kwargs)
        mem.summary = data.get("summary", "")
        mem.compactions = data.get("compactions", 0)
        mem.buffer.messages = list(data.get("messages", []))
        mem.long_term.load_items(data.get("long_term", {}).get("items", []))
        return mem

    def transcript(self) -> str:
        return "\n".join(f"{m.get('role')}: {message_text(m)}" for m in self.buffer.messages)
