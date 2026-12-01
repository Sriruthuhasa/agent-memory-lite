import os
import tempfile
import unittest

from agent_memory import AgentMemory, ExtractiveSummarizer, extract_facts, first_sentence, llm_summarizer
from agent_memory.tokens import message_tokens


def chat(mem, n, words=20):
    for i in range(n):
        mem.add("user", f"Question {i}: " + "detail " * words + ".")
        mem.add("assistant", f"Answer {i}. " + "info " * words)


class FactTests(unittest.TestCase):
    def test_extracts_common_statements(self):
        facts = [f.text for f in extract_facts(
            "Remember that my flight is on Friday. I am allergic to peanuts and I really like window seats.")]
        self.assertEqual(facts, ["User is allergic to peanuts", "User likes window seats", "User's flight is on Friday"])
        self.assertEqual([f.text for f in extract_facts("I work at Acme, I live in Dallas")],
                         ["User lives in Dallas", "User works at Acme"])
        self.assertEqual(extract_facts("Can you summarise this file?"), [])

    def test_kinds_and_importance(self):
        (fact,) = extract_facts("I'm allergic to shellfish")
        self.assertEqual((fact.kind, fact.importance), ("constraint", 1.0))


class SummaryTests(unittest.TestCase):
    def test_extractive_summarizer_caps_lines_and_skips_tools(self):
        s = ExtractiveSummarizer(max_lines=3)
        out = s("- user: old line", [
            {"role": "user", "content": "Book Austin. Thanks."},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
            {"role": "tool", "content": "{...}", "tool_call_id": "1"},
            {"role": "assistant", "content": "Booked flight AA12."},
            {"role": "user", "content": [{"type": "text", "text": "Great, now a hotel."}]},
        ])
        self.assertEqual(out.splitlines(), ["- user: Book Austin.", "- assistant: Booked flight AA12.",
                                            "- user: Great, now a hotel."])
        self.assertEqual(first_sentence("one two"), "one two")

    def test_llm_summarizer_receives_transcript(self):
        seen = {}

        def fake_llm(prompt):
            seen["p"] = prompt
            return "  - summary  "

        out = llm_summarizer(fake_llm)("- old", [{"role": "user", "content": "hi there"}])
        self.assertEqual(out, "- summary")
        self.assertIn("user: hi there", seen["p"])
        self.assertIn("- old", seen["p"])


class AgentMemoryTests(unittest.TestCase):
    def test_compaction_moves_old_turns_into_summary(self):
        mem = AgentMemory(max_recent_tokens=200)
        chat(mem, 10)
        self.assertLessEqual(mem.buffer.tokens(), 200)
        self.assertGreater(mem.compactions, 0)
        self.assertIn("Question 0:", mem.summary)
        self.assertEqual(mem.buffer.messages[-1]["content"].split(".")[0], "Answer 9")

    def test_compaction_keeps_last_units_even_if_large(self):
        mem = AgentMemory(max_recent_tokens=10, keep_last_units=2)
        mem.add("user", "word " * 100)
        mem.add("assistant", "word " * 100)
        mem.add("user", "word " * 100)
        self.assertEqual(len(mem.buffer), 2)

    def test_compaction_never_orphans_tool_results(self):
        mem = AgentMemory(max_recent_tokens=60, keep_last_units=1)
        mem.add("user", "weather in Dallas? " + "pad " * 20)
        mem.add("assistant", None, tool_calls=[{"id": "w", "function": {"name": "weather"}}])
        mem.add("tool", "72F sunny " + "x " * 20, tool_call_id="w")
        mem.add("assistant", "It is 72F and sunny.")
        self.assertNotEqual(mem.buffer.messages[0]["role"], "tool")

    def test_auto_extract_and_recall_in_context(self):
        mem = AgentMemory("You are a travel assistant.", auto_extract=True)
        mem.add("user", "Hi! My name is Priya and I am allergic to peanuts.")
        mem.add("assistant", "Nice to meet you, Priya.")
        chat(mem, 3, words=5)
        mem.add("user", "Pick a snack for my flight, keep my allergy in mind")
        ctx = mem.build_context(max_tokens=1000)
        self.assertIn("You are a travel assistant.", ctx.system)
        self.assertIn("User is allergic to peanuts", ctx.system)
        self.assertEqual(ctx.recalled[0].text, "User is allergic to peanuts")
        self.assertEqual(ctx.messages[-1]["content"], "Pick a snack for my flight, keep my allergy in mind")

    def test_context_fits_budget(self):
        mem = AgentMemory("System prompt.", max_recent_tokens=5000)
        for i in range(20):
            mem.remember(f"Fact number {i} about deployment pipelines and FastAPI")
        chat(mem, 30)
        ctx = mem.build_context("deployment", max_tokens=400)
        real = mem.counter(ctx.system) + sum(message_tokens(m) for m in ctx.messages)
        self.assertEqual(ctx.tokens, real)
        self.assertLessEqual(ctx.tokens, 400)
        self.assertGreater(ctx.dropped_messages, 0)
        self.assertLessEqual(sum(mem.counter("- " + r.text) for r in ctx.recalled), 100)

    def test_output_formats(self):
        mem = AgentMemory("Be brief.")
        mem.add("user", "hello")
        ctx = mem.build_context()
        self.assertEqual(ctx.to_openai(), [{"role": "system", "content": "Be brief."},
                                           {"role": "user", "content": "hello"}])
        self.assertEqual(ctx.to_anthropic(), {"system": "Be brief.", "messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(AgentMemory().build_context().to_openai(), [])

    def test_user_scoping(self):
        from agent_memory import LongTermMemory
        shared = LongTermMemory()
        alice = AgentMemory(long_term=shared, user="alice", auto_extract=True)
        bob = AgentMemory(long_term=shared, user="bob", auto_extract=True)
        alice.add("user", "I am allergic to peanuts")
        bob.add("user", "I am allergic to cats")
        ctx = bob.build_context("what am I allergic to")
        self.assertEqual([r.text for r in ctx.recalled], ["User is allergic to cats"])

    def test_save_load_round_trip(self):
        mem = AgentMemory("Sys", max_recent_tokens=150, auto_extract=True, user="u1")
        mem.add("user", "Remember that the launch is on May 5.")
        chat(mem, 6)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.json")
            mem.save(path)
            again = AgentMemory.load(path, max_recent_tokens=150)
        self.assertEqual(again.summary, mem.summary)
        self.assertEqual(again.buffer.messages, mem.buffer.messages)
        self.assertEqual((again.system, again.user), ("Sys", "u1"))
        self.assertEqual(again.build_context("when is the launch").recalled[0].text, "the launch is on May 5")
        self.assertEqual(again.stats()["long_term_items"], 1)

    def test_bad_args(self):
        with self.assertRaises(ValueError):
            AgentMemory(compact_to=0)


if __name__ == "__main__":
    unittest.main()
