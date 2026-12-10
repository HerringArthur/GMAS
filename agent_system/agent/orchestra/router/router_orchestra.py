# Copyright 2026 Nanyang Technological University (NTU), Singapore
# Copyright 2026 Dr. MAS Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Role-based routing using the shared Orchestra call/update/buffer interface.

Agent contract:

* The router agent package registers Router Agent and each configured role with
  AgentRegistry so BaseOrchestra can create them by name.
* All agents expose the usual ``call(...) -> (DataProto, List[str])`` interface
  and return a full-size batch with ``is_action_valid``, ``agent_active_mask``,
  ``wg_id`` and ``env_step`` for each input row. Inactive rows are invalid.
  Each call receives the latest ``candidate_answers`` separately from history,
  so agents can read a candidate even when its original history entry is absent.
* RouterAgent additionally returns ``non_tensor_batch['selected_role']``: an
  exact configured role name or ``FINISH``, and marks other selections invalid
  through ``is_action_valid``. Its text contains any assignment
  instructions, which are passed to the selected role through team_context.
* Each role has its own agent class and prompt. VERIFY is selected by scene.
  SEARCH and ANSWER use the shared general_projection checks and return only
  the tagged search request or answer. SEARCH additionally checks for one
  nonempty query and supplies ``search_executable`` independently of format
  validity, allowing a complete query without think tags to execute.
  Math SOLVE/REVISE use math_projection;
  math VERIFY checks verify tags with general_projection. All math roles
  preserve complete responses. Search VERIFY requires one terminal yes/no verdict
  and preserves the complete report.
  Role agents supply an empty ``selected_role`` field.
  Display-only filtering removes routing and search echoes; agent metadata
  remains the authority for execution and validity.
  Orchestra snapshots ``has_candidate`` and ``last_role_id`` before each Router
  call for macro-state credit grouping; ``parent_prefix_key`` retains the path
  for diagnostics.
  Role credit uses the task and role identity, independently of this prefix.
  Valid role responses and executable SEARCH queries update team_context. Only
  SOLVE/REVISE in math and SEARCH/ANSWER in search update text_actions. Answer
  roles also save candidate_answers, which FINISH copies into text_actions.
  An executable SEARCH query pauses that sample for environment execution.

Example configuration, alongside a matching agent-to-worker-group mapping::

    agent:
      agent_ids: ["Router Agent", "SOLVE", "VERIFY", "REVISE"]
      role_ids: ["SOLVE", "VERIFY", "REVISE"]
      model_sharing: false
      orchestra:
        router:
          max_loop_num: 4
          max_context_runs: 2

Role prompts and output validation belong to the agents. Credit is computed
in the trainer from collected trajectory rewards and routing metadata.
"""

import importlib
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from transformers import PreTrainedTokenizer

from verl import DataProto

from agent_system.agent.orchestra.base import BaseOrchestra
from agent_system.memory.router_state import verification_state


def _router_context(response: str) -> str:
    """Share an optional assignment, not the routing control block itself."""
    match = re.fullmatch(
        r"\s*(?:<think>(.*?)</think>\s*)?<route>[^<>]+</route>\s*",
        response, flags=re.DOTALL,
    )
    return (match[1] or "").strip() if match else response


def _history_queries(observation: str) -> set:
    """Read executed actions from History, excluding quoted tool evidence."""
    _, marker, history = observation.partition("History:")
    if not marker:
        return set()
    history = re.sub(r"<information>.*?</information>", "", history, flags=re.DOTALL)
    return {
        " ".join(match[1].split())
        for match in re.finditer(r"^Step \d+:\s*(<search>.*?</search>)", history, flags=re.MULTILINE | re.DOTALL)
    }


def _without_search_echoes(run: str, queries: set) -> str:
    """Remove only SEARCH's own output; reviews and assignments stay intact."""
    run = re.sub(
        r'\nThe output of "SEARCH": (<search>.*?</search>)\n',
        lambda match: "" if " ".join(match[1].split()) in queries else match[0],
        run, flags=re.DOTALL,
    )
    # A run with no remaining collaboration content does not occupy the window.
    return "" if re.fullmatch(r"\s*\[Environment step \d+\]\s*", run) else run


def update_team_context(
    agent_id: str,
    team_context: List[List[str]],
    text_response: List[str],
    agent_active_mask: Optional[np.ndarray] = None,
    *,
    step: int,
) -> List[List[str]]:
    """Assemble the current run without evicting preceding collaboration.

    Router starts a provisional entry; its selected role appends to that entry.
    Empty entries are discarded and the window is trimmed after role dispatch.
    """
    if agent_active_mask is None:
        agent_active_mask = np.ones(len(team_context), dtype=bool)

    for i in range(len(team_context)):
        if agent_active_mask[i]:
            if agent_id == "Router Agent":
                team_context[i].append(f'\n[Environment step {step}]\n' if text_response[i].strip() else "")
            if text_response[i].strip():
                if not team_context[i][-1]:
                    team_context[i][-1] = f'\n[Environment step {step}]\n'
                team_context[i][-1] += f'\nThe output of "{agent_id}": {text_response[i]}\n'
    return team_context


def update_text_action(
    text_actions: List[str],
    text_response: List[str],
    agent_active_mask: Optional[np.ndarray] = None,
) -> List[str]:
    """Replace selected entries in an action or candidate-answer list in place.

    The caller chooses which roles may update the list. Sources can be fresh
    responses or saved candidates submitted by FINISH or the round limit.
    """
    if agent_active_mask is None:
        agent_active_mask = np.ones(len(text_actions), dtype=bool)

    for i in range(len(text_actions)):
        if agent_active_mask[i]:
            text_actions[i] = text_response[i]
    return text_actions


class RouterMultiAgentOrchestra(BaseOrchestra):
    """Let each active sample choose its next role independently.

    Each run() performs one Router call and at most one role call per sample.
    The rollout collector repeats run() and owns the round budget. Each sample
    retains its latest max_context_runs nonempty completed runs across environment
    steps. Empty attempts do not evict prior collaboration.
    During a run, the selected role also sees the current Router assignment.
    Candidate answers persist independently until reset() starts a new rollout.
    Role paths also persist for Router credit, independently of history eviction.
    initialize_context() clears pending actions and return reasons for each
    environment step. FINISH and executable SEARCH queries mark samples ready for
    the next environment interaction.
    """

    ROUTER_AGENT = "Router Agent"
    FINISH = "FINISH"

    def __init__(
        self,
        agent_ids: List[str],
        role_ids: List[str],
        model_ids: List[str],
        agents_to_wg_mapping: Dict[str, str],
        tokenizers: Dict[str, PreTrainedTokenizer] = None,
        processors: Dict[str, Any] = None,
        config: Any = None,
    ):
        importlib.import_module("agent_system.agent.agents.router")
        super().__init__(
            agent_ids=agent_ids,
            model_ids=model_ids,
            agents_to_wg_mapping=agents_to_wg_mapping,
            tokenizers=tokenizers,
            processors=processors,
            config=config,
        )
        self.role_ids = role_ids
        self.max_context_runs = config.agent.orchestra.router.max_context_runs
        self.team_context = None
        self.text_actions = None
        self.candidate_answers = None
        self.return_reasons = None
        self.role_paths = None
        self.last_role_ids = None
        self.latest_verification = None

    def reset(self):
        super().reset()
        self.team_context = None
        self.text_actions = None
        self.candidate_answers = None
        self.return_reasons = None
        self.role_paths = None
        self.last_role_ids = None
        self.latest_verification = None

    def save_to_buffer(self, name: str, batch: DataProto):
        # All role rows need the same metadata columns when the collector
        # collates them. Non-SEARCH calls never carry an executable query.
        batch.non_tensor_batch.setdefault(
            "search_executable",
            np.zeros_like(batch.non_tensor_batch["is_action_valid"], dtype=bool),
        )
        # Only this call's actual context addition, not the accumulated history.
        batch.non_tensor_batch.setdefault(
            "handoff_text", np.full(len(batch.non_tensor_batch["is_action_valid"]), "", dtype=object),
        )
        super().save_to_buffer(name, batch)

    def initialize_context(self, env_obs):
        """Start an environment step, retaining team context and candidate answers."""
        text_actions, _, env_obs = super().initialize_context(env_obs)
        if self.team_context is None:
            self.team_context = [[] for _ in text_actions]
        if self.candidate_answers is None:
            self.candidate_answers = [""] * len(text_actions)
        if self.role_paths is None:
            self.role_paths = [()] * len(text_actions)
        if self.last_role_ids is None:
            self.last_role_ids = np.full(len(text_actions), "INIT", dtype=object)
        if self.latest_verification is None:
            self.latest_verification = [None] * len(text_actions)
        self.text_actions = text_actions
        self.return_reasons = np.full(len(self.text_actions), "", dtype=object)
        return self.text_actions, ["".join(runs) for runs in self.team_context], env_obs

    def run(
        self,
        gen_batch: DataProto,
        env_obs: Dict[str, Any],
        actor_rollout_wgs,
        active_masks: np.ndarray,
        step: int,
        round_index: int = 1,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        self.reset_buffer()
        if self.team_context is None:
            self.initialize_context(env_obs)
        pending_mask = active_masks & (self.return_reasons == "")
        if not pending_mask.any():
            return self.text_actions.copy(), self.multiagent_batch_buffer

        scene = self.config.env.env_name
        history_queries = [set() for _ in self.team_context]
        if scene == "search":
            for i in np.flatnonzero(pending_mask):
                history_queries[i] = _history_queries(env_obs["text"][i])
                self.team_context[i] = [
                    _without_search_echoes(run, history_queries[i]) for run in self.team_context[i]
                ]
                self.team_context[i] = [run for run in self.team_context[i] if run.strip()]

        # 1. Route each pending sample once, using work from preceding calls.
        # Snapshot before dispatch: answer updates and role execution below must
        # not change the state associated with this Router decision. Role rows
        # carry the same columns so the collector can concatenate all calls.
        has_candidate = np.array([bool(answer) for answer in self.candidate_answers], dtype=bool)
        last_role_ids = self.last_role_ids.copy()
        prompt_context = ["".join(runs) for runs in self.team_context]
        actor_rollout_wg = actor_rollout_wgs[self.agents_to_wg_mapping[self.ROUTER_AGENT]]
        router_batch, router_responses = self.agents[self.ROUTER_AGENT].call(
            gen_batch=gen_batch,
            env_obs={**env_obs, "router_verify": self.latest_verification.copy()} if scene == "search" else env_obs,
            team_context=prompt_context,
            candidate_answers=self.candidate_answers,
            actor_rollout_wg=actor_rollout_wg,
            agent_active_mask=pending_mask,
            step=step,
            round_index=round_index,
        )
        selections = router_batch.non_tensor_batch["selected_role"]
        finish_mask = selections == self.FINISH
        route_mask = pending_mask & router_batch.non_tensor_batch["is_action_valid"]
        if scene == "search" and step == self.config.env.max_steps:
            route_mask &= selections != "SEARCH"
        router_batch.non_tensor_batch["is_action_valid"] = route_mask
        parent_prefix_keys = np.fromiter(self.role_paths, dtype=object, count=len(self.role_paths))
        router_batch.non_tensor_batch["parent_prefix_key"] = parent_prefix_keys
        router_batch.non_tensor_batch["has_candidate"] = has_candidate.copy()
        router_batch.non_tensor_batch["last_role_id"] = last_role_ids.copy()
        # Training-only snapshots. Correctness is scored after rollout, never
        # exposed to agents or inserted into the shared collaboration context.
        router_batch.non_tensor_batch["candidate_answer_before"] = np.array(self.candidate_answers, dtype=object)
        router_batch.non_tensor_batch["candidate_answer_after"] = np.array(self.candidate_answers, dtype=object)
        router_context = [_router_context(text) for text in router_responses] if scene == "search" else router_responses
        self.team_context = update_team_context(
            self.ROUTER_AGENT, self.team_context,
            np.where(route_mask, router_context, "").tolist(),
            agent_active_mask=pending_mask, step=step,
        )
        # The role sees all preceding runs plus the current Router assignment.
        # Do not evict anything until the complete run's content is known.
        prompt_context = [
            context + self.team_context[i][-1] if pending_mask[i] else context
            for i, context in enumerate(prompt_context)
        ]
        self.save_to_buffer(self.ROUTER_AGENT, router_batch)
        submit_mask = route_mask & finish_mask
        self.text_actions = update_text_action(self.text_actions, self.candidate_answers, submit_mask)
        self.return_reasons[submit_mask] = "finish"

        # 2. Dispatch each sample to its selected role. This traversal groups
        # batch rows by model; it does not run additional collaboration rounds.
        for role in self.role_ids:
            role_mask = route_mask & (selections == role)
            if not role_mask.any():
                continue
            actor_rollout_wg = actor_rollout_wgs[self.agents_to_wg_mapping[role]]
            batch, responses = self.agents[role].call(
                gen_batch=gen_batch,
                env_obs=env_obs,
                team_context=prompt_context,
                candidate_answers=self.candidate_answers,
                actor_rollout_wg=actor_rollout_wg,
                agent_active_mask=role_mask,
                step=step,
            )
            # Every actual role call advances the path, even if its output is
            # invalid. FINISH and invalid Router attempts do not append a role.
            for i in np.flatnonzero(role_mask):
                self.role_paths[i] += (role,)
            batch.non_tensor_batch["parent_prefix_key"] = parent_prefix_keys.copy()
            batch.non_tensor_batch["has_candidate"] = has_candidate.copy()
            batch.non_tensor_batch["last_role_id"] = last_role_ids.copy()
            batch.non_tensor_batch["candidate_answer_before"] = np.array(self.candidate_answers, dtype=object)
            update_answer = (
                scene == "math" and role in ("SOLVE", "REVISE")
            ) or (
                scene == "search" and role == "ANSWER"
            )
            if update_answer:
                # A blank output cannot erase a previously usable candidate.
                batch.non_tensor_batch["is_action_valid"] &= np.array(
                    [bool(response and response.strip()) for response in responses], dtype=bool,
                )
            valid_mask = role_mask & batch.non_tensor_batch["is_action_valid"]
            # Macro state tracks only Workers whose output passed validation.
            # Invalid outputs leave the previous role intact, even when a
            # SEARCH response contains an independently executable query.
            self.last_role_ids[valid_mask] = role
            if scene == "search" and role == "VERIFY":
                for i in np.flatnonzero(valid_mask):
                    review = verification_state(responses[i], self.candidate_answers[i], step)
                    if review is not None:
                        self.latest_verification[i] = review
            is_search = scene == "search" and role == "SEARCH"
            usable_mask = valid_mask
            if is_search:
                usable_mask = role_mask & batch.non_tensor_batch["search_executable"]
            context_responses = responses.copy()
            if is_search:
                context_responses = [
                    "" if " ".join(response.split()) in history_queries[i] else response
                    for i, response in enumerate(responses)
                ]
            elif scene == "search" and role == "ANSWER":
                context_responses = [
                    "" if response.strip() == self.candidate_answers[i].strip() else response
                    for i, response in enumerate(responses)
                ]
            batch.non_tensor_batch["handoff_text"] = np.array(
                [text if usable_mask[i] else "" for i, text in enumerate(context_responses)],
                dtype=object,
            )
            self.team_context = update_team_context(
                role, self.team_context, context_responses, usable_mask,
                step=step,
            )
            if update_answer:
                self.candidate_answers = update_text_action(self.candidate_answers, responses, valid_mask)
            if update_answer or is_search:
                self.text_actions = update_text_action(self.text_actions, responses, usable_mask)
            if is_search:
                self.return_reasons[usable_mask] = "search"
            batch.non_tensor_batch["candidate_answer_after"] = np.array(self.candidate_answers, dtype=object)
            self.save_to_buffer(role, batch)

        for i in np.flatnonzero(pending_mask):
            runs = [run for run in self.team_context[i] if run.strip()]
            self.team_context[i] = runs[-self.max_context_runs:] if self.max_context_runs > 0 else []

        return self.text_actions.copy(), self.multiagent_batch_buffer
