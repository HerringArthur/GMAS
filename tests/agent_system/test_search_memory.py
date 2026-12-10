"""Search evidence rendering, window eviction, and environment isolation."""

import json
import unittest
from copy import deepcopy

from agent_system.memory import SearchMemory, SimpleMemory


def observation(text):
    return '\n<information>' + json.dumps({"result": text}) + '</information>\n'


class SearchMemoryTests(unittest.TestCase):
    def setUp(self):
        self.memory = SearchMemory()
        self.memory.reset(1)

    def store(self, *observations):
        self.memory.store({"search": ["<search>query</search>"] * len(observations), "information": list(observations)})

    def fetch(self, length=10):
        return self.memory.fetch(length, obs_key="information", action_key="search")

    def test_decodes_json_escapes_without_corrupting_unicode_or_literal_backslashes(self):
        body = 'Doc 1: 中文 café 😀 "quoted"\nSecond line with literal \\n and C:\\new\\file.'
        raw = observation(body)
        self.store(raw)
        contexts, lengths = self.fetch()
        self.assertIn('<information>' + body + '</information>', contexts[0])
        self.assertNotIn('{"result":', contexts[0])
        self.assertEqual(lengths, [1])
        self.assertEqual(self.memory[0][0]["information"], raw)

    def test_accepts_bare_dict_and_nested_json_serialization(self):
        for raw in ({"result": "Doc 1: Evidence"}, json.dumps(json.dumps({"result": "Doc 1: Evidence"}))):
            with self.subTest(raw=raw):
                self.memory.reset(1)
                self.store(raw)
                self.assertIn("Doc 1: Evidence", self.fetch()[0][0])
                self.assertNotIn('"result"', self.fetch()[0][0])

    def test_keeps_plain_text_malformed_json_and_unsupported_payloads(self):
        for raw in ('中文 \\n \\u4e2d', '<information>{"result": "broken}</information>', '{"result": [1, 2]}', '{"other": "value"}', ''):
            with self.subTest(raw=raw):
                self.memory.reset(1)
                self.store(raw)
                self.assertEqual(self.fetch()[0][0], f"Step 1:<search>query</search> {raw}\n")

    def test_deduplicates_document_body_independent_of_rank_and_whitespace(self):
        self.store(observation("Doc 1: Same evidence.\nDoc 2: Same   evidence.\nDoc 3: New evidence.\n"))
        self.store(observation("Doc 9: Same evidence.\nDoc 1: More evidence.\n"))
        context = self.fetch()[0][0]
        self.assertEqual(context.count("Same evidence."), 1)
        self.assertEqual(context.count("[Repeated Doc omitted]"), 2)
        self.assertIn("Doc 2: [Repeated Doc omitted]\nDoc 3: New evidence.", context)
        self.assertIn("Doc 9: [Repeated Doc omitted]\nDoc 1: More evidence.", context)
        self.assertEqual(context.count("<search>query</search>"), 2)

    def test_paragraph_overlap_keeps_new_evidence_and_small_factual_changes(self):
        self.store(observation("Doc 1: Shared paragraph.\n\nOpened in 1990.\n"))
        self.store(observation("Doc 2: Shared paragraph.\n\nOpened in 1991.\n\nNew paragraph.\n"))
        context = self.fetch()[0][0]
        self.assertEqual(context.count("Shared paragraph."), 1)
        self.assertIn("Opened in 1990.", context)
        self.assertIn("Opened in 1991.", context)
        self.assertIn("New paragraph.", context)

    def test_deduplicates_paragraphs_without_doc_headers(self):
        self.store(observation("First paragraph.\n\nFirst paragraph.\n\nNew paragraph."))
        context = self.fetch()[0][0]
        self.assertEqual(context.count("First paragraph."), 1)
        self.assertIn("[Repeated Doc omitted]\n\nNew paragraph.", context)

    def test_multi_query_separators_do_not_change_document_matching(self):
        self.store(observation("Doc 1: Shared.\n\n---\nDoc 1: Shared.\nDoc 2: Unique.\n"))
        context = self.fetch()[0][0]
        self.assertEqual(context.count("Shared."), 1)
        self.assertIn("\n---\nDoc 1: [Repeated Doc omitted]\nDoc 2: Unique.", context)

    def test_evicted_document_cannot_hide_remaining_copy_and_fetch_is_repeatable(self):
        self.store(observation("Doc 1: Evidence.\n"))
        self.store(observation("Doc 2: Evidence.\n"))
        stored = deepcopy(self.memory[0])
        first = self.fetch(2)
        self.assertIn("[Repeated Doc omitted]", first[0][0])
        self.assertEqual(self.fetch(2), first)
        short, lengths = self.fetch(1)
        self.assertIn("Step 2:", short[0])
        self.assertIn("Doc 2: Evidence.", short[0])
        self.assertNotIn("[Repeated Doc omitted]", short[0])
        self.assertEqual(lengths, [1])
        self.assertEqual(self.memory[0], stored)
        self.assertEqual(self.fetch(0), ([""], [0]))

    def test_environments_and_resets_do_not_share_seen_evidence(self):
        self.memory.reset(2)
        self.store(observation("Doc 1: Evidence."), observation("Doc 1: Evidence."))
        contexts, lengths = self.fetch()
        self.assertEqual(lengths, [1, 1])
        self.assertTrue(all("Doc 1: Evidence." in text for text in contexts))
        self.memory.reset(1)
        self.store(observation("Doc 1: Evidence."))
        self.assertNotIn("[Repeated Doc omitted]", self.fetch()[0][0])

    def test_simple_memory_still_renders_raw_observations(self):
        memory = SimpleMemory()
        memory.reset(1)
        raw = observation("Doc 1: Evidence.\nDoc 2: Evidence.")
        memory.store({"text_obs": [raw], "action": ["search"]})
        self.assertIn(raw, memory.fetch(1)[0][0])


if __name__ == "__main__":
    unittest.main()
