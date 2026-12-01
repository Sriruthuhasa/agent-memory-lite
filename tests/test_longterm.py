import os
import tempfile
import unittest

from agent_memory import HashingEmbedder, LongTermMemory, cosine


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


DAY = 86400


class LongTermTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.mem = LongTermMemory(clock=self.clock)

    def test_embedder_is_deterministic_and_normalised(self):
        e = HashingEmbedder(dim=64)
        a, b = e(["Peanut allergy"])[0], e(["Peanut allergy"])[0]
        self.assertEqual(a, b)
        self.assertAlmostEqual(sum(x * x for x in a), 1.0, places=6)
        self.assertEqual(e([""])[0], [0.0] * 64)
        self.assertGreater(cosine(e(["allergic to peanuts"])[0], e(["peanut allergies"])[0]),
                           cosine(e(["allergic to peanuts"])[0], e(["window seat"])[0]))

    def test_recall_finds_relevant_fact(self):
        self.mem.remember("User is allergic to peanuts", importance=1.0)
        self.mem.remember("User likes window seats")
        self.mem.remember("Project deadline is March 3")
        top = self.mem.recall("which foods is the user allergic to?", k=1)
        self.assertEqual(top[0].text, "User is allergic to peanuts")
        self.assertIn("sim", top[0].explain())
        self.assertEqual(top[0].item.access_count, 1)

    def test_dedupe_merges_near_duplicates(self):
        a = self.mem.remember("User likes window seats", importance=0.4)
        b = self.mem.remember("user likes window seats.", importance=0.9)
        self.assertIs(a, b)
        self.assertEqual(len(self.mem), 1)
        self.assertEqual(a.importance, 0.9)
        self.assertEqual(a.text, "user likes window seats.")

    def test_dedupe_is_scoped_per_user(self):
        self.mem.remember("Likes window seats", meta={"user": "a"})
        self.mem.remember("Likes window seats", meta={"user": "b"})
        self.assertEqual(len(self.mem), 2)
        self.assertEqual(len(self.mem.recall("window", filters={"user": "b"})), 1)

    def test_recency_breaks_ties(self):
        self.mem.remember("Favourite colour is blue", id="old")
        self.clock.t += 90 * DAY
        self.mem.remember("Favourite colour is blue", id="new")
        top = self.mem.recall("favourite colour", k=2)
        self.assertEqual(top[0].item.id, "new")
        self.assertGreater(top[0].recency, top[1].recency)

    def test_ttl_and_prune(self):
        self.mem.remember("Temporary one-time code context", ttl_seconds=60)
        self.mem.remember("Permanent fact about code reviews")
        self.clock.t += 120
        self.assertTrue(all("Temporary" not in r.text for r in self.mem.recall("code", k=5)))
        self.assertEqual(self.mem.prune_expired(), 1)
        self.assertEqual(len(self.mem), 1)

    def test_filters_forget_and_validation(self):
        x = self.mem.remember("Uses FastAPI", meta={"kind": "stack"})
        self.mem.remember("Lives in Dallas", meta={"kind": "location"})
        self.assertEqual([r.text for r in self.mem.recall("anything", filters={"kind": "stack"})], ["Uses FastAPI"])
        self.assertEqual(len(self.mem.recall("x", filters=lambda i: i.meta.get("kind") == "location")), 1)
        self.assertTrue(self.mem.forget(x.id))
        self.assertFalse(self.mem.forget(x.id))
        self.assertEqual(self.mem.forget_where({"kind": "location"}), 1)
        self.assertEqual(self.mem.recall("x"), [])
        with self.assertRaises(ValueError):
            self.mem.remember("  ")
        with self.assertRaises(ValueError):
            self.mem.remember("x", importance=2)

    def test_min_similarity(self):
        self.mem.remember("User is allergic to peanuts")
        self.assertEqual(self.mem.recall("quantum chromodynamics lecture", min_similarity=0.5), [])

    def test_save_and_load_round_trip(self):
        self.mem.remember("User is allergic to peanuts", importance=1.0, meta={"kind": "constraint"})
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "mem.json")
            self.mem.save(path)
            loaded = LongTermMemory.load(path, clock=self.clock)
        self.assertEqual(len(loaded), 1)
        item = next(iter(loaded))
        self.assertEqual(item.meta, {"kind": "constraint"})
        self.assertEqual(loaded.recall("peanuts")[0].text, "User is allergic to peanuts")


if __name__ == "__main__":
    unittest.main()
