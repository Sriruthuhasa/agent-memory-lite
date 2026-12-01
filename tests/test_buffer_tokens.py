import unittest

from agent_memory import ConversationBuffer, estimate_tokens, group_units, is_tool_result, message_text, message_tokens


class TokenTests(unittest.TestCase):
    def test_estimate_grows_with_text(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertLess(estimate_tokens("short"), estimate_tokens("a much longer sentence with many words"))

    def test_message_text_handles_blocks_and_tool_calls(self):
        msg = {"role": "assistant", "content": [{"type": "text", "text": "Checking"},
                                                {"type": "tool_use", "id": "t1", "name": "weather", "input": {"city": "Dallas"}}]}
        text = message_text(msg)
        self.assertIn("Checking", text)
        self.assertIn('"city":"Dallas"', text)
        oa = {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "f"}}]}
        self.assertIn('"name":"f"', message_text(oa))

    def test_custom_counter(self):
        self.assertEqual(message_tokens({"role": "user", "content": "abc"}, counter=len), 4 + 3)


class BufferTests(unittest.TestCase):
    def test_tool_results_grouped_openai_and_anthropic(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "x", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "1"}]},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "a"}, {"id": "b"}]},
            {"role": "tool", "tool_call_id": "a", "content": "A"},
            {"role": "tool", "tool_call_id": "b", "content": "B"},
            {"role": "assistant", "content": "done"},
        ]
        self.assertEqual([len(u) for u in group_units(msgs)], [1, 2, 3, 1])
        self.assertTrue(is_tool_result(msgs[2]))
        self.assertFalse(is_tool_result(msgs[0]))

    def test_window_respects_budget_and_keeps_order(self):
        buf = ConversationBuffer()
        for i in range(10):
            buf.add("user", f"message number {i} " + "word " * 10)
        win = buf.window(60)
        self.assertTrue(0 < len(win) < 10)
        self.assertEqual(win[-1]["content"], buf.messages[-1]["content"])
        self.assertLessEqual(sum(message_tokens(m) for m in win), 60)
        idx = [buf.messages.index(m) for m in win]
        self.assertEqual(idx, sorted(idx))

    def test_window_always_includes_newest_unit(self):
        buf = ConversationBuffer()
        buf.add("user", "word " * 200)
        self.assertEqual(len(buf.window(5)), 1)
        self.assertEqual(buf.window(5, min_units=0), [])

    def test_window_never_splits_tool_pair(self):
        buf = ConversationBuffer()
        buf.add("user", "hello " * 30)
        buf.add("assistant", None, tool_calls=[{"id": "c"}])
        buf.add("tool", "result " * 5, tool_call_id="c")
        win = buf.window(1)
        self.assertEqual([m["role"] for m in win], ["assistant", "tool"])

    def test_pop_oldest_and_add_message_validation(self):
        buf = ConversationBuffer()
        buf.add("user", "a")
        buf.add("assistant", None, tool_calls=[{"id": "c"}])
        buf.add("tool", "r", tool_call_id="c")
        self.assertEqual(len(buf.pop_oldest(1)), 1)
        self.assertEqual(len(buf.pop_oldest(1)), 2)
        self.assertEqual(len(buf), 0)
        with self.assertRaises(ValueError):
            buf.add_message({"content": "no role"})


if __name__ == "__main__":
    unittest.main()
