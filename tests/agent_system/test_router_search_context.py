"""Search collaboration rendering through the real role classes, with mocked generation."""

import sys
import json
import ast
import time
import unittest
from copy import deepcopy
from collections import deque
from contextlib import ExitStack
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import test_role_router_agent as agent_fixture
from test_role_router_agent import RouterOrchestra, role_modules, router_module, router_package
from agent_system.memory import SearchMemory
from agent_system.memory.router_state import search_history_state, state_from_observation, verification_state, render_verification


class RouterStateTests(unittest.TestCase):
    def test_environment_reset_and_step_attach_state_alongside_full_evidence(self):
        path = agent_fixture.ROOT / "agent_system/environments/env_manager.py"
        cls = next(node for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef) and node.name == "SearchEnvironmentManager")

        class Base:
            def __init__(self, envs, projection_f, config):
                self.envs, self.projection_f, self.config = envs, projection_f, config

        class Environment:
            def reset(self, kwargs):
                return ["Original question"], [{}]

            def step(self, actions):
                return ['<information>{"result": "Doc 1: Full evidence."}</information>'], [0.0], [False], [{}]

        scope = {"EnvironmentManagerBase": Base, "SearchMemory": SearchMemory, "search_history_state": search_history_state,
                 "time": time, "np": np, "to_numpy": np.asarray}
        exec((agent_fixture.ROOT / "agent_system/environments/prompts/search.py").read_text(), scope)
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, cls], type_ignores=[])), str(path), "exec"), scope)
        config = SimpleNamespace(agent=SimpleNamespace(multi_agent=True, use_agent_memory=False),
                                 env=SimpleNamespace(history_length=1))
        manager = scope["SearchEnvironmentManager"](Environment(), None, config)
        initial, _ = manager.reset({})
        self.assertEqual(initial["router_state"][0]["question"], "Original question")
        self.assertEqual(initial["router_state"][0]["searches"], [])
        first, *_ = manager.step(["<search>first query</search>"])
        second, *_ = manager.step(["<search>second query</search>"])
        self.assertEqual([s["new_docs"] for s in second["router_state"][0]["searches"]], [1, 0])
        self.assertEqual(len(first["router_state"][0]["searches"]), 1)
        self.assertIn("Full evidence.", second["text"][0])
        self.assertNotIn("Full evidence.", str(second["router_state"]))
        again, _ = manager.reset({})
        self.assertEqual(again["router_state"][0]["searches"], [])

    def test_counts_unique_passages_across_calls_and_distinguishes_unknown_results(self):
        def record(query, text):
            return {"search": f"<search>{query}</search>", "information": '<information>' + json.dumps({"result": text}) + '</information>'}
        records = [
            record("first", "Doc 1: Alpha.\nDoc 2: Alpha.\nDoc 3: Beta.\n"),
            record("second", "Doc 8: Alpha.\nDoc 1: Gamma.\n\n---\nDoc 1: Gamma.\n"),
            record("third", "Doc 1: Alpha.\nDoc 2: Beta.\n"),
            record("empty", "No search results found."),
            record("error", "Search error: timeout"),
            {"search": "", "information": ""},
            {"search": "<answer>A</answer>", "information": ""},
        ]
        snapshot = deepcopy(records)
        history = search_history_state(records)
        self.assertEqual([r["new_docs"] for r in history], [2, 1, 0, 0, None])
        self.assertEqual([r["status"] for r in history], ["ok", "ok", "ok", "no_results", "unavailable"])
        self.assertEqual(records, snapshot)
        self.assertEqual(search_history_state([records[0]])[0]["new_docs"], 2)

    def test_environment_state_uses_full_memory_independent_of_worker_window(self):
        path = agent_fixture.ROOT / "agent_system/environments/env_manager.py"
        cls = next(node for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef) and node.name == "SearchEnvironmentManager")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "build_router_state")
        scope = {"search_history_state": search_history_state}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
        memory = SearchMemory()
        memory.reset(2)
        for _ in range(3):
            memory.store({"search": ["<search>A</search>", "<search>B</search>"],
                          "information": ['{"result": "Doc 1: Same passage."}'] * 2})
        state = scope["build_router_state"](SimpleNamespace(tasks=["Question A", "Question B"], memory=memory))
        self.assertEqual([s["question"] for s in state], ["Question A", "Question B"])
        self.assertEqual([r["new_docs"] for r in state[0]["searches"]], [1, 0, 0])
        self.assertEqual([r["new_docs"] for r in state[1]["searches"]], [1, 0, 0])
        self.assertIn("Same passage.", memory.fetch(1, "information", "search")[0][0])
        self.assertNotIn("Same passage.", str(state))
        memory.reset(2)
        self.assertEqual(scope["build_router_state"](SimpleNamespace(tasks=["A", "B"], memory=memory))[0]["searches"], [])

    def test_fallback_parses_question_without_leaking_evidence(self):
        text = ('The question is: Which city?\nInclude its country.\nYour team can access a search engine.\n'
                'History:\nStep 2:<search>city name</search> <information>{"result": "Doc 1: Secret evidence."}</information>\n'
                'Step 3:<search>city country</search> <information>Doc 1: [Repeated Doc omitted]\nDoc 2: Other evidence.</information>')
        state = state_from_observation(text)
        self.assertEqual(state["question"], "Which city?\nInclude its country.")
        self.assertEqual([s["new_docs"] for s in state["searches"]], [1, 1])
        self.assertEqual([s["step"] for s in state["searches"]], [2, 3])
        self.assertNotIn("Secret evidence.", str(state))
        self.assertEqual(state["count_scope"], "visible history only")

    def test_router_uses_only_compact_state_while_workers_keep_documents(self):
        config = SimpleNamespace(agent=SimpleNamespace(role_ids=["SEARCH", "VERIFY", "ANSWER"]),
                                 env=SimpleNamespace(env_name="search", max_steps=4))
        router = router_module.RouterAgent("router-policy", None, None, config)
        full = "Question\nHistory:\nStep 1:<search>query</search> <information>DOCUMENT_BODY " + "long evidence " * 100 + "</information>"
        obs = {"text": [full, full], "router_state": [
            {"question": "Original A {literal}", "searches": [{"step": 1, "query": "query", "new_docs": 2, "status": "ok"}]},
            {"question": "Original B", "searches": []},
        ], "router_verify": [verification_state("Short assessment. " + "details " * 100 + "<verify>yes</verify>", "<answer>A</answer>", 2), None]}
        snapshot = deepcopy(obs)
        team = ['The output of "ANSWER": <answer>old</answer>\nLONG_TEAM_CONTEXT'] * 2
        candidates = ["<answer>A</answer>", ""]
        prompts = router.build_prompt(obs, team, 2, candidates)["text"]
        self.assertIn("Original A {literal}", prompts[0])
        self.assertIn("<search>query</search>; new Docs: 2", prompts[0])
        self.assertIn("Latest VERIFY: yes", prompts[0])
        self.assertIn("Candidate unchanged since review: yes", prompts[0])
        self.assertEqual(prompts[0].count(candidates[0]), 1)
        self.assertIn("VERIFY: None", prompts[1])
        self.assertNotIn("Original A", prompts[1])
        for prompt in prompts:
            self.assertNotIn("DOCUMENT_BODY", prompt)
            self.assertNotIn("LONG_TEAM_CONTEXT", prompt)
            self.assertNotIn("<answer>old</answer>", prompt)
            self.assertNotIn("<information>", prompt)
        worker = role_modules["search"]["VERIFY"].VerifierAgent("verify-policy", None, None, config)
        self.assertIn(full, worker.build_prompt(obs, team, 2, candidates)["text"][0])
        self.assertEqual(obs, snapshot)

    def test_review_excerpt_is_bounded_and_marks_state_changes(self):
        review = verification_state("<think>Hidden</think>" + "Evidence. " * 100 + "<verify>no</verify>", "<answer>A</answer>", 2)
        self.assertLessEqual(len(review["excerpt"]), 241)
        self.assertNotIn("Hidden", review["excerpt"])
        rendered = render_verification(review, "<answer>B</answer>", 3)
        self.assertIn("Latest VERIFY: no", rendered)
        self.assertIn("Candidate unchanged since review: no", rendered)
        self.assertIn("Environment step unchanged since review: no", rendered)
        self.assertIsNone(verification_state("Broken report", "", 2))


class CandidateStatePromptTests(unittest.TestCase):
    call_router = agent_fixture.RoleRouterAgentTests.call_router

    def test_all_role_prompts_warn_only_when_a_candidate_exists(self):
        classes = {"SEARCH": "SearchAgent", "ANSWER": "AnswerAgent", "VERIFY": "VerifierAgent",
                   "SOLVE": "SolverAgent", "REVISE": "ReviserAgent"}
        candidates = ["", " \n ", None, "<answer>0 {literal}</answer>"]
        for scene, modules in role_modules.items():
            for role, module in modules.items():
                with self.subTest(scene=scene, role=role):
                    config = SimpleNamespace(env=SimpleNamespace(env_name=scene))
                    agent = getattr(module, classes[role])("policy", None, None, config)
                    obs = {"text": ["Problem"] * len(candidates)}
                    prompts = agent.build_prompt(obs, [""] * len(candidates), 1, candidate_answers=candidates)["text"]
                    for prompt in prompts[:3]:
                        self.assertIn("# Current Candidate Answer\nCandidate Answer: None", prompt)
                        self.assertNotIn(agent.candidate_warning, prompt)
                        self.assertNotIn("No candidate answer has been generated yet.", prompt)
                    self.assertIn(agent.candidate_warning, prompts[3])
                    self.assertIn(candidates[3], prompts[3])
                    self.assertNotIn("Candidate Answer: None", prompts[3])
                    self.assertEqual(obs, {"text": ["Problem"] * len(candidates)})

    def test_router_finish_option_is_conditional_per_sample_and_environment_step(self):
        for scene, roles in (("search", ["SEARCH", "VERIFY", "ANSWER"]), ("math", ["SOLVE", "VERIFY", "REVISE"])):
            self.config = SimpleNamespace(agent=SimpleNamespace(role_ids=roles), env=SimpleNamespace(env_name=scene, max_steps=4))
            self.router = router_module.RouterAgent("router-policy", None, None, self.config)
            for step in (1, 4):
                with self.subTest(scene=scene, step=step):
                    _, obs = self.call_router(["<route>VERIFY</route>"] * 4, step=step,
                                              candidate_answers=["", "<answer>A</answer>", " \n ", None])
                    for i, prompt in enumerate(obs["text"]):
                        options = prompt.split("# Available Roles\n", 1)[1].split("# Output Format", 1)[0]
                        self.assertEqual("<route>FINISH</route>" in options, i == 1)
                        self.assertEqual("Candidate Answer: None" in prompt, i != 1)
                        self.assertEqual(self.router.candidate_warning in prompt, i == 1)
                        self.assertEqual("FINISH is unavailable" in options, i != 1)
                        for role in roles:
                            expected = not (scene == "search" and step == 4 and role == "SEARCH")
                            self.assertEqual(f"<route>{role}</route>" in options, expected)
                    self.assertEqual(self.config.agent.role_ids, roles)

    def test_finish_rendering_updates_when_candidate_appears_and_after_reset(self):
        self.config = SimpleNamespace(agent=SimpleNamespace(role_ids=["SEARCH", "VERIFY", "ANSWER"]),
                                      env=SimpleNamespace(env_name="search", max_steps=4))
        self.router = router_module.RouterAgent("router-policy", None, None, self.config)
        for candidate in ("", "<answer>Paris</answer>", ""):
            self.router.reset()
            _, obs = self.call_router(["<route>VERIFY</route>"], candidate_answers=[candidate])
            self.assertEqual("<route>FINISH</route>" in obs["text"][0], bool(candidate))


class SearchCollaborationPromptTests(unittest.TestCase):
    def test_search_role_prompts_share_collaboration_without_history_echoes(self):
        roles = ["SEARCH", "VERIFY", "ANSWER"]
        config = SimpleNamespace(
            agent=SimpleNamespace(role_ids=roles, orchestra=SimpleNamespace(
                router=SimpleNamespace(max_context_runs=4))),
            env=SimpleNamespace(env_name="search", max_steps=3),
        )
        names = ["Router Agent", *roles]
        mapping = {name: f"policy:{name}" for name in names}
        groups = dict.fromkeys(mapping.values())
        with patch.dict(sys.modules, {"agent_system.agent.agents.router": router_package}):
            orchestra = RouterOrchestra(names, roles, ["checkpoint"] * 4, mapping,
                                        dict.fromkeys(groups), dict.fromkeys(groups), config)
        query = "<search>founding date</search>"
        answer = "<answer>1991</answer>"
        review = "The passage establishes 1991. ANSWER should use that date. <verify>yes</verify>"
        assignment = "Check that the passage names the correct institution."
        raw_query = "<think>Find the date.</think>" + query
        raw_answer = "<think>The passage supports the date.</think>" + answer
        scripts = {
            "Router Agent": deque([
                ["<route>SEARCH</route>"],
                [f"<think>{assignment}</think><route>VERIFY</route>"],
                ["<route>ANSWER</route>"],
                ["<route>ANSWER</route>"],
                ["<route>FINISH</route>"],
            ]),
            "SEARCH": deque([[raw_query]]),
            "VERIFY": deque([[review]]),
            "ANSWER": deque([[raw_answer], [raw_answer]]),
        }
        prompts = []

        def preprocess(**kwargs):
            prompts.append(kwargs["obs"]["text"][0])
            return SimpleNamespace(batch={}, non_tensor_batch={})

        def generate(name, batch, group, mask, meta_info):
            responses = scripts[name].popleft()
            batch.batch["responses"] = tuple(responses)
            batch.non_tensor_batch["agent_active_mask"] = mask.copy()
            return batch, responses

        with ExitStack() as stack:
            for module in (router_module, *role_modules["search"].values()):
                stack.enter_context(patch.object(module, "preprocess_batch", side_effect=preprocess))
            for name, agent in orchestra.agents.items():
                stack.enter_context(patch.object(agent, "_generate_with_llm", side_effect=partial(generate, name)))
            gen_batch = SimpleNamespace(meta_info={})
            actions, search_buffer = orchestra.run(gen_batch, {"text": ["Question"]}, groups, np.ones(1, dtype=bool), 1)
            self.assertEqual(actions, [query])
            self.assertEqual(search_buffer[-1]["batch"].batch["responses"], (raw_query,))
            obs = {"text": [f"Question\nHistory:\nStep 1:{query} <information>Founded in 1991.</information>"]}
            orchestra.initialize_context(obs)
            for _ in range(4):
                actions, _ = orchestra.run(gen_batch, obs, groups, np.ones(1, dtype=bool), 2)

        self.assertEqual(actions, [answer])
        self.assertEqual(orchestra.return_reasons.tolist(), ["finish"])
        self.assertTrue(all(not script for script in scripts.values()))
        for prompt in prompts[2:]:
            self.assertEqual(prompt.count(query), 1)
            header = "# Latest VERIFY Conclusion" if "# Latest VERIFY Conclusion" in prompt else "# Your Teammates' Outputs"
            collaboration = prompt.split(header, 1)[1].split("# Your Role", 1)[0]
            self.assertNotIn("<route>", collaboration)
            self.assertNotIn(query, collaboration)
        self.assertIn(assignment, prompts[3])
        self.assertIn(review, prompts[5])
        self.assertIn("Latest VERIFY: yes", prompts[4])
        self.assertIn("Candidate unchanged since review: no", prompts[6])
        self.assertIn("Search opportunities remaining: 1", prompts[4])
        self.assertNotIn("Founded in 1991.", prompts[4])
        self.assertIn("Founded in 1991.", prompts[5])
        context = "".join(orchestra.team_context[0])
        self.assertEqual(context.count(answer), 1)
        self.assertIn(review, context)

