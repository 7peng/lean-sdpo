# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

from collections import defaultdict
from typing import Any

import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager

_LEAN_DATA_SOURCES = {"tasksource/leandojo", "sorrydb", "internlm/Lean-Workbook"}


@register("naive")
class NaiveRewardManager(AbstractRewardManager):
    """The reward manager."""

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source") -> None:
        """
        Initialize the NaiveRewardManager instance.

        Args:
            tokenizer: The tokenizer used to decode token IDs into text.
            num_examine: The number of batches of decoded responses to print to the console for debugging purpose.
            compute_score: A function to compute the reward score. If None, `default_compute_score` will be used.
            reward_fn_key: The key used to access the data source in the non-tensor batch data. Defaults to
                "data_source".
        """
        self.tokenizer = tokenizer  # Store the tokenizer for decoding token IDs
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key  # Store the key for accessing the data source

    def _decode_item(self, data_item):
        """Decode a single data item into strings and metadata."""
        prompt_ids = data_item.batch["prompts"]
        prompt_length = prompt_ids.shape[-1]

        valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
        valid_prompt_ids = prompt_ids[-valid_prompt_length:]

        response_ids = data_item.batch["responses"]
        valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
        valid_response_ids = response_ids[:valid_response_length]

        prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
        response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)

        ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
        data_source = data_item.non_tensor_batch[self.reward_fn_key]
        extra_info = data_item.non_tensor_batch.get("extra_info", {})
        num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
        rollout_reward_scores = data_item.non_tensor_batch.get("reward_scores", {})
        extra_info["num_turns"] = num_turns
        extra_info["rollout_reward_scores"] = rollout_reward_scores
        extra_info["truncated"] = not (valid_response_ids == self.tokenizer.eos_token_id).any().item()

        return {
            "prompt_str": prompt_str,
            "response_str": response_str,
            "ground_truth": ground_truth,
            "data_source": data_source,
            "extra_info": extra_info,
            "valid_response_length": int(valid_response_length),
        }

    def __call__(self, data: DataProto, return_dict: bool = True) -> torch.Tensor | dict[str, Any]:
        """Compute rewards for a batch, with parallel Lean proof verification."""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        reward_from_rm_scores = self._extract_reward_from_rm_scores(data, return_dict)
        if reward_from_rm_scores is not None:
            return reward_from_rm_scores

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        # Phase 1: Decode all items
        decoded_items = []
        for i in range(len(data)):
            decoded_items.append(self._decode_item(data[i]))

        # Phase 2: Batch-verify all Lean proofs in parallel
        lean_indices = []
        lean_solutions = []
        lean_states = []
        lean_data_sources = []
        for i, item in enumerate(decoded_items):
            if item["data_source"] in _LEAN_DATA_SOURCES:
                lean_indices.append(i)
                lean_solutions.append(item["response_str"])
                ei = item["extra_info"]
                theorem_state = (
                    ei.get("formal_statement", "")
                    or ei.get("problem", "")
                    or ei.get("goal_state", "")
                ) if ei else ""
                lean_states.append(theorem_state)
                lean_data_sources.append(item["data_source"])

        lean_results = {}
        if lean_indices:
            from verl.utils.reward_score.lean import compute_scores_batch
            batch_results = compute_scores_batch(
                lean_solutions, lean_states, lean_data_sources, timeout=60,
            )
            for idx, result in zip(lean_indices, batch_results):
                lean_results[idx] = result

        # Phase 3: Assign scores
        already_print_data_sources = {}

        for i, item in enumerate(decoded_items):
            if i in lean_results:
                score = lean_results[i]
            else:
                score = self.compute_score(
                    data_source=item["data_source"],
                    solution_str=item["response_str"],
                    ground_truth=item["ground_truth"],
                    extra_info=item["extra_info"],
                )

            if isinstance(score, dict):
                reward = score["score"]
                for key, value in score.items():
                    reward_extra_info[key].append(value)
            else:
                reward = score

            reward_tensor[i, item["valid_response_length"] - 1] = reward

            ds = item["data_source"]
            if ds not in already_print_data_sources:
                already_print_data_sources[ds] = 0

            if already_print_data_sources[ds] < self.num_examine:
                already_print_data_sources[ds] += 1
                print("[prompt]", item["prompt_str"])
                print("[response]", item["response_str"])
                print("[ground_truth]", item["ground_truth"])
                if isinstance(score, dict):
                    for key, value in score.items():
                        print(f"[{key}]", value)
                else:
                    print("[score]", score)

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor
