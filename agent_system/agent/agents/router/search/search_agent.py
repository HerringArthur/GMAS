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

from typing import Any, Dict, List, Tuple
import re

import numpy as np
from transformers import PreTrainedTokenizer
from verl import DataProto

from agent_system.agent.agents.base import BaseAgent
from agent_system.agent.registry import AgentRegistry
from agent_system.agent.utils import general_projection
from agent_system.multi_turn_rollout.utils import preprocess_batch


SEARCH_PROMPT = r"""
# Task Introduction
{env_prompt}

# Current Candidate Answer
{candidate_answer_state}

# Your Teammates' Outputs at Step {step}
{team_context}

# Your Role
You are SEARCH. Use the Router assignment and available evidence to identify
one missing fact needed to answer the original question. Write one focused,
nonempty search query preserving the relevant entities and constraints.
If a previous query was unhelpful, refine it instead of repeating it unchanged.
The environment executes your query; do not invent search results.

# Output Format
Return exactly these two blocks in order:
<think>Briefly explain what information is missing and why this query helps.</think>
<search>your query</search>
Output nothing else and end immediately after </search>.
"""


def _has_single_search_query(response: str) -> bool:
    """Accept one nonempty query after optional, complete reasoning.

    Missing reasoning is executable but remains a format error. Nested,
    repeated, mixed or unfinished control tags must not be hidden by the
    shared projection's extraction of the first search block.
    """
    match = re.fullmatch(
        r"\s*(?:<think>(?P<thought>.*?)</think>\s*)?"
        r"<search>(?P<query>.*?)</search>\s*",
        response,
        flags=re.DOTALL,
    )
    if match is None or not match.group("query").strip():
        return False
    content = (match.group("thought") or "") + match.group("query")
    return re.search(r"</?(?:think|search|answer)\b", content, flags=re.IGNORECASE) is None


@AgentRegistry.register("SEARCH")
class SearchAgent(BaseAgent):
    """Generate a search request for the environment to execute."""

    candidate_warning = "Treat this candidate as unverified."

    def __init__(self, wg_id: str, tokenizer: PreTrainedTokenizer, processor, config: Any):
        super().__init__(
            "SEARCH", SEARCH_PROMPT,
            wg_id=wg_id,
            tokenizer=tokenizer,
            processor=processor,
            config=config,
        )
        self.start_tag = "<search>"
        self.end_tag = "</search>"

    def call(
        self,
        gen_batch: DataProto,
        env_obs: Dict[str, Any],
        team_context: List[str],
        actor_rollout_wg,
        agent_active_mask,
        step: int,
        candidate_answers: List[str],
    ) -> Tuple[DataProto, List[str]]:
        obs = self.build_prompt(env_obs, team_context, step, candidate_answers=candidate_answers)
        batch = preprocess_batch(
            gen_batch=gen_batch,
            obs=obs,
            config=self.config,
            tokenizer=self.tokenizer,
            processor=self.processor,
            agent_active_mask=agent_active_mask,
        )
        batch, text_responses = self._generate_with_llm(batch, actor_rollout_wg, agent_active_mask, gen_batch.meta_info)

        # general_projection mutates its input list. Check execution against
        # the original text so extraction cannot conceal malformed actions.
        raw_responses = text_responses.copy()
        _, query_valids = general_projection(
            raw_responses.copy(),
            start_tag=self.start_tag,
            end_tag=self.end_tag,
            check_think_tag=False,
            return_tag=True,
            return_whole_response=False,
        )
        query_valids &= np.array([_has_single_search_query(text) for text in raw_responses], dtype=bool)
        query_valids &= agent_active_mask

        text_responses, valids = general_projection(
            text_responses,
            start_tag=self.start_tag,
            end_tag=self.end_tag,
            check_think_tag=True,
            return_tag=True,
            return_whole_response=False,
        )
        batch.non_tensor_batch["is_action_valid"] = valids & query_valids
        batch.non_tensor_batch["search_executable"] = query_valids
        batch.non_tensor_batch["selected_role"] = np.full(len(text_responses), "", dtype=object)
        batch.non_tensor_batch["env_step"] = np.full(len(text_responses), step, dtype=object)
        return batch, text_responses
