"""Offline demo: a travel assistant that remembers facts across a long chat.

Run: python examples/demo.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from agent_memory import AgentMemory  # noqa: E402


def fake_llm_reply(ctx):
    """Stand-in for a model call: answer using only what the context holds."""
    system = ctx.system.lower()
    last = ctx.messages[-1]["content"].lower()
    if "snack" in last:
        return "Pretzels - I left out peanuts because of your allergy." if "peanut" in system else "Peanut bar!"
    return "Noted."


mem = AgentMemory(
    "You are a helpful travel assistant.",
    max_recent_tokens=250,      # small on purpose, to force summaries
    auto_extract=True,          # pull 'my name is', 'I am allergic to', ... into long-term memory
    user="priya",
)

mem.add("user", "Hi, my name is Priya. I am allergic to peanuts and I prefer aisle seats.")
mem.add("assistant", "Hi Priya! Noted your allergy and seat preference.")
for city in ["Austin", "Denver", "Seattle", "Boston", "Chicago", "Miami"]:
    mem.add("user", f"What is a good weekend plan for {city}? Keep it cheap and walkable please.")
    mem.add("assistant", f"For {city}: free museums, a walking tour of downtown and a food market on Saturday.")

mem.add("assistant", None, tool_calls=[{"id": "f1", "type": "function",
                                        "function": {"name": "book_flight", "arguments": '{"to": "MIA"}'}}])
mem.add("tool", '{"status": "booked", "seat": "14C"}', tool_call_id="f1")
mem.add("user", "Great. Pick a snack for the flight, mind my allergy.")

ctx = mem.build_context(max_tokens=600)
print("== stats ==")
print(mem.stats())
print("\n== system prompt sent to the model ==")
print(ctx.system)
print(f"\n== {len(ctx.messages)} recent messages sent, {mem.compactions} compactions so far, {ctx.tokens} tokens ==")
for r in ctx.recalled:
    print("recalled:", r.explain())
print("\nassistant:", fake_llm_reply(ctx))

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "priya.json")
    mem.save(path)
    restored = AgentMemory.load(path, max_recent_tokens=250, auto_extract=True)
    print("\nafter reload, recall('seat'):", [r.text for r in restored.long_term.recall("which seat do I like", k=1)])
