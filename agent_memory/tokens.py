"""Token estimates and plain-text views of chat messages.

The estimate is model-free on purpose (no tokenizer download). Pass your own
``counter`` (for example a tiktoken or Anthropic count function) anywhere a
``counter`` argument is accepted to get exact numbers.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Callable

Counter = Callable[[str], int]

_PIECES = re.compile(r"\w+|[^\w\s]", re.UNICODE)

#: Fixed per-message cost (role, separators), close to what chat APIs add.
MESSAGE_OVERHEAD = 4


def estimate_tokens(text: str) -> int:
    """Rough token count: the larger of word/punctuation pieces and chars / 4.

    >>> estimate_tokens("")
    0
    >>> estimate_tokens("hello world")
    3
    >>> estimate_tokens("a, b, c")
    5
    """
    if not text:
        return 0
    return max(1, math.ceil(max(len(_PIECES.findall(text)), len(text) / 4)))


def message_text(message: dict[str, Any]) -> str:
    """Flatten a chat message (OpenAI or Anthropic shape) to plain text.

    String content is returned as is. Content blocks contribute their ``text``;
    other blocks (tool_use, tool_result, images) and ``tool_calls`` are
    serialised as compact JSON so they still count towards the budget.

    >>> message_text({"role": "user", "content": "hi"})
    'hi'
    >>> message_text({"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]})
    'a\\nb'
    """
    parts: list[str] = []
    content = message.get("content")
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            else:
                parts.append(json.dumps(block, separators=(",", ":"), sort_keys=True, default=str))
    elif content is not None:
        parts.append(str(content))
    if message.get("tool_calls"):
        parts.append(json.dumps(message["tool_calls"], separators=(",", ":"), sort_keys=True, default=str))
    return "\n".join(p for p in parts if p)


def message_tokens(message: dict[str, Any], counter: Counter = estimate_tokens) -> int:
    """Tokens for one message including :data:`MESSAGE_OVERHEAD`."""
    return MESSAGE_OVERHEAD + counter(message_text(message))
