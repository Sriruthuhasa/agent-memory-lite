# agent-memory-lite

**Short-term, summary and long-term memory for LLM agents**, in plain Python (3.10+, no dependencies).

Chat agents forget things in two ways: old turns fall out of the context window, and facts the user
said ("I am allergic to peanuts") are lost between sessions. `agent-memory-lite` keeps three layers and
packs them into one token budget before every model call:

```
add(message) ─► recent buffer ──(over max_recent_tokens)──► oldest turns ─► summarizer ─► rolling summary
      │                                                                                         │
      └─► fact extractor ─► long-term memory (vectors + recency + importance + TTL)             │
                                         │                                                       │
build_context(query, max_tokens) ◄── recall top-k ◄─┘          system prompt + summary ◄────────┘
      └─► Context(system, messages) ─► .to_openai() / .to_anthropic()
```

## Features

- **Token-aware recent window** that never splits a tool call from its result
  (OpenAI `role: "tool"` and Anthropic `tool_result` blocks), so trimmed history is always a valid request.
- **Rolling summary**: when the buffer passes `max_recent_tokens`, the oldest turns are compacted with any
  summarizer: the offline `ExtractiveSummarizer`, or `llm_summarizer(complete)` around your own model call.
- **Long-term memory**: cosine similarity + recency decay (half-life) + importance, near-duplicate merge,
  TTL, metadata filters, per-user scoping, pluggable embedder (OpenAI, Bedrock Titan, sentence-transformers...).
  The default `HashingEmbedder` works offline.
- **Fact extraction** from user messages ("my name is", "I prefer", "I am allergic to", "remember that"...)
  without an LLM call, or plug in your own extractor.
- **One budget**: `build_context()` packs system prompt, summary, recalled memories (capped share) and as many
  recent messages as fit, and reports the exact token count. Bring your own `counter` for exact tokenizer numbers.
- **Persistence**: atomic JSON save/load for the whole memory or just the long-term store.
- 30 unit tests + doctests, CI on Python 3.10 / 3.12 / 3.13.

## Quick start

```python
from agent_memory import AgentMemory

mem = AgentMemory("You are a helpful travel assistant.", max_recent_tokens=2000, auto_extract=True, user="priya")

mem.add("user", "Hi, my name is Priya. I am allergic to peanuts and I prefer aisle seats.")
mem.add("assistant", "Noted!")
# ... many more turns: old ones are summarised automatically ...
mem.add("user", "Pick a snack for the flight, mind my allergy.")

ctx = mem.build_context(max_tokens=4000)
ctx.system        # base prompt + "## Earlier in this conversation" + "## Things to remember\n- User is allergic to peanuts"
ctx.messages      # newest messages that fit, tool pairs intact
ctx.tokens        # total tokens of what will be sent

# OpenAI Chat Completions
client.chat.completions.create(model=..., messages=ctx.to_openai())
# Anthropic Messages API
client.messages.create(model=..., max_tokens=1024, **ctx.to_anthropic())

mem.save("priya.json")
mem = AgentMemory.load("priya.json", auto_extract=True)
```

Use a real summarizer and embedder:

```python
from agent_memory import AgentMemory, LongTermMemory, llm_summarizer

def complete(prompt: str) -> str:              # any LLM call
    return my_client.generate(prompt)

def embed(texts: list[str]) -> list[list[float]]:
    return my_client.embed(texts)

mem = AgentMemory(
    "You are a support agent.",
    summarizer=llm_summarizer(complete),
    long_term=LongTermMemory(embed, half_life_days=14),
)
```

Long-term memory on its own:

```python
from agent_memory import LongTermMemory

ltm = LongTermMemory()
ltm.remember("User is allergic to peanuts", importance=1.0, meta={"user": "priya"}, id="m1")
ltm.remember("Session code is 4411", ttl_seconds=600)          # expires
ltm.remember("user is allergic to peanuts.")                   # near-duplicate: merged, not added
for r in ltm.recall("which foods is the user allergic to?", k=3, filters={"user": "priya"}):
    print(r.explain())   # m1: 0.864 = sim 0.564, recency 1.000, importance 1.00
```

## How the budget is spent

`build_context(query=None, max_tokens=4000, recall_k=5, min_similarity=0.1, memory_share=0.25)`

1. Base system prompt and the newest unit (the latest turn) are always included.
2. The rolling summary, if it fits.
3. Recalled memories for `query` (default: the last user message), at most `memory_share` of the budget.
4. Older recent messages, newest first, as long as they fit.

## Run the demo and tests

```bash
python examples/demo.py
python -m unittest discover -s tests -v
```

## Limits

- `estimate_tokens` is an estimate (max of word pieces and chars/4). Pass `counter=` for exact counts.
- The offline `HashingEmbedder` matches words and spelling (allergy ~ allergic), not deeper meaning
  (it will not link "snack" to "peanuts"). Use a real embedding model in production.
- The rule-based fact extractor only catches explicit first-person statements.

## License

MIT
