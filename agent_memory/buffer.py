"""Short-term memory: the recent conversation, trimmed to a token budget.

Messages are grouped into *units* so trimming never separates a tool call
from its result (an API error on both OpenAI and Anthropic). A tool result is
either an OpenAI ``{"role": "tool"}`` message or an Anthropic user message whose
content holds ``tool_result`` blocks; it is kept in the same unit as the
assistant message before it.
"""
from __future__ import annotations

from typing import Any

from .tokens import Counter, estimate_tokens, message_tokens

Message = dict[str, Any]


def is_tool_result(message: Message) -> bool:
    """True for OpenAI ``tool`` messages and Anthropic ``tool_result`` turns."""
    if message.get("role") == "tool":
        return True
    content = message.get("content")
    return (
        message.get("role") == "user"
        and isinstance(content, list)
        and bool(content)
        and all(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
    )


def group_units(messages: list[Message]) -> list[list[Message]]:
    """Split messages into units that must be kept or dropped together.

    >>> msgs = [{"role": "user", "content": "q"},
    ...         {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
    ...         {"role": "tool", "tool_call_id": "1", "content": "42"},
    ...         {"role": "assistant", "content": "It is 42."}]
    >>> [len(u) for u in group_units(msgs)]
    [1, 2, 1]
    """
    units: list[list[Message]] = []
    for msg in messages:
        if units and is_tool_result(msg):
            units[-1].append(msg)
        else:
            units.append([msg])
    return units


class ConversationBuffer:
    """Ordered list of chat messages with token-aware windowing."""

    def __init__(self, counter: Counter = estimate_tokens) -> None:
        self.counter = counter
        self.messages: list[Message] = []

    def __len__(self) -> int:
        return len(self.messages)

    def add(self, role: str, content: Any, **extra: Any) -> Message:
        """Append a message; extra keys (``tool_calls``, ``tool_call_id``, ``name``) are kept."""
        msg: Message = {"role": role, "content": content, **extra}
        self.messages.append(msg)
        return msg

    def add_message(self, message: Message) -> Message:
        if "role" not in message:
            raise ValueError("message needs a 'role'")
        msg = dict(message)
        self.messages.append(msg)
        return msg

    def units(self) -> list[list[Message]]:
        return group_units(self.messages)

    def unit_tokens(self, unit: list[Message]) -> int:
        return sum(message_tokens(m, self.counter) for m in unit)

    def tokens(self) -> int:
        return sum(message_tokens(m, self.counter) for m in self.messages)

    def window(self, max_tokens: int, min_units: int = 1) -> list[Message]:
        """Newest messages that fit in ``max_tokens``, oldest first.

        The newest ``min_units`` units are always included, even over budget,
        so the model always sees the latest turn.
        """
        picked: list[list[Message]] = []
        used = 0
        for unit in reversed(self.units()):
            cost = self.unit_tokens(unit)
            if len(picked) >= min_units and used + cost > max_tokens:
                break
            picked.append(unit)
            used += cost
        return [m for unit in reversed(picked) for m in unit]

    def pop_oldest(self, n_units: int = 1) -> list[Message]:
        """Remove and return the oldest ``n_units`` units."""
        units = self.units()
        removed = [m for unit in units[:n_units] for m in unit]
        self.messages = self.messages[len(removed):]
        return removed

    def clear(self) -> None:
        self.messages.clear()
