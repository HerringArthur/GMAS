"""Regression cases for visible evidence reviews in search rollouts."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.agent_system.test_role_router_agent import role_modules


class SearchVerifyProtocolTests(unittest.TestCase):
    def test_final_step_shares_negative_review_without_executing_query(self):
        module = role_modules["search"]["VERIFY"]
        agent = module.VerifierAgent("verify", None, None, SimpleNamespace(env=SimpleNamespace(max_steps=2)))
        batch = SimpleNamespace(non_tensor_batch={})
        responses = ["Date missing. <search>date</search><verify>no</verify>",
                     "Source missing. <verify>no</verify>"]
        with patch.object(module, "preprocess_batch", return_value=batch), \
             patch.object(agent, "_generate_with_llm", return_value=(batch, responses)):
            batch, reviews = agent.call(SimpleNamespace(meta_info={}), {"text": ["A", "B"]}, ["", ""],
                                        object(), np.ones(2, dtype=bool), 2, ["", ""])
        self.assertEqual(reviews, responses)
        self.assertEqual(batch.non_tensor_batch["is_action_valid"].tolist(), [True, True])
        self.assertEqual(batch.non_tensor_batch["search_executable"].tolist(), [False, False])

    def test_query_must_be_unique_nonempty_and_accompany_a_negative_review(self):
        parse = role_modules["search"]["VERIFY"].parse_report
        for suffix in ("<verify>no</verify>", "<search> </search><verify>no</verify>",
                       "<search>a</search><search>b</search><verify>no</verify>",
                       "<search>a</search><verify>yes</verify>"):
            with self.subTest(suffix=suffix):
                self.assertIsNone(parse("The source omits the date. " + suffix))
        self.assertIsNone(parse("No date. <verify>no</verify>", retrieval_available=False).query)

    def test_invalid_prefix_cannot_stand_in_for_a_review(self):
        parse = role_modules["search"]["VERIFY"].parse_report
        for prefix in ("...", "<think>unfinished", "<THINK>hidden</THINK>", "<answer>Paris</answer>"):
            with self.subTest(prefix=prefix):
                self.assertIsNone(parse(prefix + " <verify>yes</verify>"))

    def test_plain_text_can_include_comparisons_and_non_english_evidence(self):
        parse = role_modules["search"]["VERIFY"].parse_report
        review = "文档给出的温度 < 20°C，但没有说明测量日期。"
        self.assertEqual(parse(review + "\n<search>测量日期</search><verify>no</verify>").assessment, review)
