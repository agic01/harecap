from __future__ import annotations

import os
import json
import openai
import tiktoken
import uuid
from collections import Counter
from pathlib import Path

from typing import List

import time
from alfworld_llm import (
    build_completion_kwargs,
    create_openai_client,
    get_context_token_limit,
    get_model,
    load_local_env,
    trim_history_to_token_budget,
)

import re
_quad_fence = re.compile(r'`+(?:json)?', re.IGNORECASE)
#from prompts import get_few_shot

def remove_json_fence(text: str) -> str:
    """
    Remove the JSON fence from the text.
    """
    # Remove the JSON fence
    text = _quad_fence.sub('', text)
    return text

# 1) Define model pricing (per 1 000 tokens)
MODEL_PRICING = {
    "gpt-4o": {
        "prompt": 0.0025,     # $0.03 per 1 000 prompt tokens
        "completion": 0.01  # $0.06 per 1 000 completion tokens
    },
    "gpt-4.1": {
        "prompt": 0.002,
        "completion": 0.008
    },
    # add other models/prices here…
}

def count_chat_tokens(messages, model):
    """Count tokens in a list of chat messages for the given model."""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    # per OpenAI chat-token guidelines:
    tokens_per_message = 3
    tokens_per_name    = 1
    total = 0
    for msg in messages:
        total += tokens_per_message
        for k, v in msg.items():
            total += len(enc.encode(v))
            if k == "name":
                total += tokens_per_name
    total += 3  # assistant priming
    return total

def call_llm(user_prompt, history, client, model, ctx_len, context_token_limit=None):
    """Prompts the LLM with messages and parameters.
    
    Parameters:
        user_prompt (str)
            The user prompt to query the LLM with.
        params (dict)
            The parameters to prompt the LLM with.
        history (list)
            The history of the conversation.
    
    Returns:
        response (str)
            The response from the LLM.
        truncated_history (list)
            The truncated history that fits within the context length.
    """
    success = False
    truncated_history = history
    context_token_limit = (
        get_context_token_limit() if context_token_limit is None else context_token_limit
    )
    while not success:
        try:
            while len(truncated_history) > ctx_len:
                del truncated_history[2:4]
            truncated_history = trim_history_to_token_budget(
                truncated_history,
                model,
                context_token_limit,
            )
            request_history = truncated_history + [{'role': 'user', 'content': user_prompt}]
            request_history = trim_history_to_token_budget(
                request_history,
                model,
                context_token_limit,
            )
            # 2) Count prompt tokens
            prompt_tokens = count_chat_tokens(request_history, model)
            response = client.chat.completions.create(
                **build_completion_kwargs(
                    messages=request_history,
                    model=model,
                    response_format={"type": "json_object"},
                )
            )
            response = response.choices[0].message.content
            truncated_history = request_history + [{'role': 'assistant', 'content': response}]
            success = True
        except openai.BadRequestError as e:
            error_code = e.code
            error_text = str(e).lower()
            is_context_error = (
                error_code == 'context_length_exceeded'
                or 'maximum context length' in error_text
                or ('context' in error_text and 'tokens' in error_text)
            )
            if is_context_error:
                assert len(truncated_history) > 3, "The starter prompt is too long."
                del truncated_history[2:34]

            else:
                raise e # Raise other errors for user to handle
        # 4) Count completion tokens. For local Qwen models this is an
        # approximation through cl100k_base, but it is consistent across methods.
        try:
            enc = tiktoken.encoding_for_model(model)
        except KeyError:
            enc = tiktoken.get_encoding("cl100k_base")
        completion_tokens = len(enc.encode(response))
        total_tokens = prompt_tokens + completion_tokens

        # 5) Compute cost when pricing exists; otherwise keep token usage only.
        pricing = MODEL_PRICING.get(model, {})
        prompt_cost = prompt_tokens / 1_000 * pricing.get("prompt", 0)
        completion_cost = completion_tokens / 1_000 * pricing.get("completion", 0)
        cost = prompt_cost + completion_cost

        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "prompt_cost": prompt_cost,
            "completion_cost": completion_cost,
            "cost_usd": cost
        }
    return response, truncated_history, usage


class ChatGPTWithMemory:
    def __init__(self, fixed_prompt, ctx_len, context_token_limit=None):
        load_local_env()
        self.client = create_openai_client()
        self.model = get_model()
        # self.client = Together()
        # self.model = "Qwen/Qwen3-235B-A22B-fp8-tput"
        # self.model = "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"
        # self.model = "deepseek-ai/DeepSeek-V3"
        self.fixed_prompt = fixed_prompt
        self.truncated_chat_history = [fixed_prompt]
        self.ctx_len = ctx_len
        self.context_token_limit = (
            get_context_token_limit() if context_token_limit is None else context_token_limit
        )
        self.usage_history = []
        self.total_prompt_cost = 0
        self.total_completion_cost = 0
        self.total_cost = 0

    def invoke(self, user_prompt: str) -> str:
        response, self.truncated_chat_history, usage = call_llm(
            user_prompt,
            self.truncated_chat_history,
            self.client,
            self.model,
            self.ctx_len,
            context_token_limit=self.context_token_limit,
        )
        self.total_prompt_cost += usage["prompt_cost"]
        self.total_completion_cost += usage["completion_cost"]
        self.total_cost += usage["cost_usd"]
        usage["cumulated_prompt_cost"] = self.total_prompt_cost
        usage["cumulated_completion_cost"] = self.total_completion_cost
        usage["cumulated_cost"] = self.total_cost
        self.usage_history.append(usage)
        return response

    def append_synthetic_response(self, user_prompt: str, response: str):
        self.truncated_chat_history = trim_history_to_token_budget(
            self.truncated_chat_history,
            self.model,
            self.context_token_limit,
        )
        self.truncated_chat_history.extend(
            [
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": response},
            ]
        )

    def reset(self):
        """ """
        self.truncated_chat_history = [self.fixed_prompt]
    
    def save_history_to_json(self, file_path: str = "history.json"):
        """
         json 
        """
        with open(file_path, "w") as f:
            json.dump(self.truncated_chat_history, f, ensure_ascii=False, indent=4)
    
    def save_cost_to_json(self, file_path: str = "cost.json"):
        """
         json 
        """
        with open(file_path, "w") as f:
            json.dump(self.usage_history, f, ensure_ascii=False, indent=4)


def canonical_action(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\b\d+\b", "<id>", text)
    return text


class HabitualActionRuntime:
    """Frozen, abstaining habitual-action matcher used by HaReCAP."""

    def __init__(self):
        self.enabled = os.getenv("HARECAP_ENABLED", "0").lower() in {"1", "true", "yes"}
        self.min_support = int(os.getenv("HARECAP_MIN_SUPPORT", "2"))
        self.library_path = os.getenv("HARECAP_SKILL_LIBRARY", "")
        self.support = Counter()
        self.lookup_count = 0
        self.hit_count = 0
        self.abort_count = 0
        self.complete_count = 0
        if self.enabled and self.library_path:
            path = Path(self.library_path)
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                for item in data.get("skills", []):
                    self.support[item["canonical_action"]] = int(item.get("support", 0))

    def try_match(self, task_name: str, valid_actions: List[str]) -> str | None:
        if not self.enabled:
            return None
        self.lookup_count += 1
        key = canonical_action(task_name)
        if self.support.get(key, 0) < self.min_support:
            self.abort_count += 1
            return None
        matches = [action for action in valid_actions if canonical_action(action) == key]
        if len(matches) != 1:
            self.abort_count += 1
            return None
        self.hit_count += 1
        return matches[0]

    def mark_complete(self):
        self.complete_count += 1

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "library_path": self.library_path,
            "min_support": self.min_support,
            "skill_lookup_count": self.lookup_count,
            "skill_hit_count": self.hit_count,
            "skill_complete_count": self.complete_count,
            "skill_abort_count": self.abort_count,
        }


class Node:
    def __init__(self, task_name, parent=None):
        self.children = []
        self.parent = None
        self.info_list = []
        self.task_name = task_name
        self.obs_list = []
    
    def add_child(self, child):
        self.children.append(child)
        child.parent = self
    
    def set_info(self, info):
        self.info_list.append(info)
    
    def get_latest_info(self):
        if len(self.info_list) == 0:
            return None
        return self.info_list[-1]
    
    def set_obs(self, obs):
        self.obs_list.append(obs)
    
    def get_latest_obs(self):
        if len(self.obs_list) == 0:
            return None
        return self.obs_list[-1]


def tree_to_dict(node: Node):
    """
     
    """
    if node is None:
        return None
    return {
        "task_name": node.task_name,
        "children": [tree_to_dict(child) for child in node.children],
        "info_list": node.info_list,
        "obs_list": node.obs_list
    }


def save_tree_to_json(node: Node, file_path: str):
    """
     json 
    """
    tree_dict = tree_to_dict(node)
    with open(file_path, "w") as f:
        json.dump(tree_dict, f, ensure_ascii=False, indent=4)


def print_tree(node:Node, level=0):
    """
     
    """
    if node is None:
        return
    indent = "    " * level
    print(indent + f"Task: {node.task_name}")
    print(indent + f"Info: {node.info_list}")
    print(indent + f"Obs: {node.obs_list}")
    for child in node.children:
        print_tree(child, level + 1)



class Prompt:
    def __init__(self, ):
        pass
    
    #  prompt， obs
    def generate_init_prompt(self, task_name: str, init_obs: str, rule: str, system_prompt: str):

        return f"""
{system_prompt}

Here's the rule of the environment:
{rule}

{init_obs}

Your current task: {task_name}
"""
    
    #  prompt
    def generate_down_prompt(self, task_name: str):
        return f"""OK.

Your current task: {task_name}

We wish you to generate a list of subtasks for the current task.
"""


    #  prompt
    def generate_leaf_up_prompt(self,
                           obs = None,
                           done_task_name: str = None,
                           previous_stage_task_name: str = None,
                           previous_stage_think: str = None,
                           remaining_subtask: List[str] = [],
                           ):

        if remaining_subtask:
            remaining_subtask_str = '\n'.join(remaining_subtask)
        else:
            remaining_subtask_str = "No remaining subtasks."
        return f"""You have successfully completed the task: {done_task_name}

{obs}

Now, you return to the previous stage.
Your current task: {previous_stage_task_name}

Your previous think: {previous_stage_think}

Your remaining subtasks:
{remaining_subtask_str}

We wish you to refine your list of subtasks. If there are no remaining subtasks, you need to check whether the current goal has been achieved. If yes, simply return an empty list of subtasks. If not, return the subtasks required to accomplish the current goal. Do not generate any subtasks beyond the scope of the current task.
"""
    
    def generate_nonleaf_judge_done_prompt(self, 
                            done_task_name,
                            previous_stage_task_name: str,
                            previous_stage_think: str):
        return f"""You have successfully completed the task: {done_task_name}

Now, you return to the previous stage.
Your current task: {previous_stage_task_name}

Your previous think: {previous_stage_think}

There are no remaining subtasks for the current task. Please determine whether the task has been completed. If it has, set the subtasks to an empty list; if not, generate the necessary subtasks required to complete the current task.
"""

    def generate_root_goal_not_done_prompt(self,
                            obs: str,
                            root_task_name: str,
                            previous_think: str,
                            valid_actions: List[str],
                            block_count: int):
        valid_actions_str = "\n".join(valid_actions)
        return f"""The root task is NOT complete yet according to the external ALFWorld environment completion signal.
Returning an empty subtasks list now would end the episode with failure.

Current observation:
{obs}

Your root task:
{root_task_name}

Your previous think:
{previous_think}

Valid actions:
{valid_actions_str}

This is goal-verifier block #{block_count}. Continue planning by generating concrete remaining subtasks that can make progress toward the root task. Do not return an empty subtasks list unless the environment has already marked the episode as complete.
"""
    def generate_leaf_judge_done_prompt(self,
                            obs,
                            done_task_name,
                            previous_stage_task_name: str,
                            previous_stage_think: str):
        return f"""You have successfully completed the task: {done_task_name}

{obs}

Now, you return to the previous stage.
Your current task: {previous_stage_task_name}

Your previous think: {previous_stage_think}

There are no remaining subtasks for the current task. Please determine whether the task has been completed. If it has, set the subtasks to an empty list; if not, generate the necessary subtasks required to complete the current task.
"""
    
    def generate_leaf_up_fail_prompt(self,
                           obs = None,
                           fail_task_name: str = None,
                           previous_stage_task_name: str = None,
                           previous_stage_think: str = None,
                           remaining_subtask: List[str] = [],
                           ):
        remaining_subtask_str = '\n'.join(remaining_subtask)
        return f"""You fail to complete the task: {fail_task_name}
Because the task name is not included in the valid actions provided in the observation. Your assumptions may not be valid.
Potential cause of the problem might be:
1. The action name is not the EXACT match of the valid action name.

{obs}

Now, you return to the previous stage.
Your current task: {previous_stage_task_name}

Your previous think: {previous_stage_think}

Your remaining subtasks:
{remaining_subtask_str}

We wish you to modify your subtasks in order to fix the error.
"""
    
    def generate_nonleaf_up_prompt(self,
                           done_task_name: str = None,
                           previous_stage_task_name: str = None,
                           previous_stage_think: str = None,
                           remaining_subtask: List[str] = [],
                           ):
        if remaining_subtask:
            remaining_subtask_str = '\n'.join(remaining_subtask)
        else:
            remaining_subtask_str = "No remaining subtasks."
        return f"""You have successfully completed the task: {done_task_name}

Now, you return to the previous stage.
Your current task: {previous_stage_task_name}

Your previous think: {previous_stage_think}

Your remaining subtasks:
{remaining_subtask_str}

We wish you to refine your list of subtasks. Do not generate any subtasks beyond the scope of the current task.
"""


def check_valid_action(action: str, valid_actions: List[str]) -> bool:
    return action in valid_actions


def chatbot(
    system_prompt: str,
    few_shot_key: str,
    task_name: str,
    init_obs: str,
    rule: str,
    valid_actions: List[str],
    ctx_len: int,
    enable_goal_verifier: bool = False,
    max_goal_verifier_blocks: int = 5,
    context_token_limit=None,
    run_recorder=None,
):
    # Log 
    cur_time = f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    # log_dir = f"logs_ctx_{ctx_len}_{task_name}"
    log_dir = f"logs_ctx_{ctx_len}"
    os.makedirs(log_dir, exist_ok=True)
    log_tree_json_file_path = f"{log_dir}/tree_{cur_time}.json"
    log_history_json_file_path = f"{log_dir}/history_{cur_time}.json"
    log_cost_json_file_path = f"{log_dir}/cost_{cur_time}.json"
    log_harecap_summary_file_path = f"{log_dir}/harecap_summary_{cur_time}.json"
    
    # Start
    alfworld_prompt_file = './MATRIX/MATRIX/alfworld_3prompts_no_json_all_loc.json'
    with open(alfworld_prompt_file, 'r') as f:
        d = json.load(f)
    few_shot_list = d[few_shot_key]
    few_shot_str = '\n'.join(f"{d['role']}: {d['content']}" for d in few_shot_list)
    few_shot_str = f"""Interact with a household to solve a task. Here is one example.
{few_shot_str}

END OF EXAMPLE
"""
    llm = ChatGPTWithMemory(
        fixed_prompt={'role': 'user', 'content': few_shot_str},
        ctx_len=ctx_len,
        context_token_limit=context_token_limit,
    )
    prompt_obj = Prompt()
    #  Prompt：Rule + FewShot + TaskName + Init Observation
    prompt = prompt_obj.generate_init_prompt(
        task_name=task_name,
        init_obs=init_obs,
        rule=rule,
        system_prompt=system_prompt
    )


    #  
    root = Node(task_name=task_name, parent=None)
    #  
    node_ptr = root #  
    cur_obs = init_obs #  
    during_down = True #  （ ）
    invoke_cnt = 0 # LLM call 
    goal_verifier_blocks = 0
    habitual_runtime = HabitualActionRuntime()

    def write_harecap_summary() -> None:
        usage = {
            "prompt_tokens": sum(item.get("prompt_tokens", 0) for item in llm.usage_history),
            "completion_tokens": sum(item.get("completion_tokens", 0) for item in llm.usage_history),
            "total_tokens": sum(item.get("total_tokens", 0) for item in llm.usage_history),
            "llm_call_count": len(llm.usage_history),
        }
        summary = {
            "timestamp": time.time(),
            "task_name": task_name,
            "usage": usage,
            "habitual_action": habitual_runtime.to_dict(),
            "summary_file_path": log_harecap_summary_file_path,
        }
        if run_recorder is not None:
            run_recorder.clear()
            run_recorder.update(summary)
        with open(log_harecap_summary_file_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    while node_ptr:

        invoke_cnt += 1

        habitual_action = habitual_runtime.try_match(node_ptr.task_name, valid_actions)
        if during_down and habitual_action:
            synthetic_response = json.dumps(
                {
                    "think": f"The task {habitual_action} is directly executable. I will call it directly.",
                    "subtasks": [habitual_action],
                },
                ensure_ascii=False,
            )
            llm.append_synthetic_response(prompt, synthetic_response)
            node_ptr.set_info(json.loads(synthetic_response))
            node_ptr.set_obs(cur_obs)
            save_tree_to_json(root, log_tree_json_file_path)
            llm.save_history_to_json(log_history_json_file_path)
            llm.save_cost_to_json(log_cost_json_file_path)
            write_harecap_summary()
            cur_obs, valid_actions = yield habitual_action
            habitual_runtime.mark_complete()
            during_down = False
            done_task_name = node_ptr.task_name
            node_ptr = node_ptr.parent
            if not node_ptr:
                break
            if node_ptr.get_latest_info()['subtasks'][1:]:
                prompt = prompt_obj.generate_leaf_up_prompt(
                    obs=cur_obs,
                    done_task_name=done_task_name,
                    previous_stage_task_name=node_ptr.task_name,
                    previous_stage_think=node_ptr.get_latest_info()['think'],
                    remaining_subtask=node_ptr.get_latest_info()['subtasks'][1:],
                )
            else:
                prompt = prompt_obj.generate_leaf_judge_done_prompt(
                    obs=cur_obs,
                    done_task_name=done_task_name,
                    previous_stage_task_name=node_ptr.task_name,
                    previous_stage_think=node_ptr.get_latest_info()['think'],
                )
            continue

        response = llm.invoke(prompt)


        try:
            response = json.loads(remove_json_fence(response))
            #  
            # 1.  context tree 
            node_ptr.set_info(response)
            node_ptr.set_obs(cur_obs)
            # 2.  
            if during_down and len(response['subtasks']) == 1:
                action = response["subtasks"][0]
                if check_valid_action(action, valid_actions):
                    # yield log
                    save_tree_to_json(root, log_tree_json_file_path)
                    llm.save_history_to_json(log_history_json_file_path)
                    llm.save_cost_to_json(log_cost_json_file_path)
                    write_harecap_summary()
                    #  valid action,  
                    cur_obs, valid_actions = yield action
                    #  
                    during_down = False
                    
                    #  remaining_subtask,  
                    done_task_name = node_ptr.task_name
                    node_ptr = node_ptr.parent
                    if not node_ptr:
                        break
                    
                    #  Prompt
                    if node_ptr.get_latest_info()['subtasks'][1:]:
                        prompt = prompt_obj.generate_leaf_up_prompt(
                            obs=cur_obs,
                            done_task_name=done_task_name,
                            previous_stage_task_name=node_ptr.task_name,
                            previous_stage_think=node_ptr.get_latest_info()['think'],
                            remaining_subtask=node_ptr.get_latest_info()['subtasks'][1:], #  
                        )
                    else:
                        prompt = prompt_obj.generate_leaf_judge_done_prompt(
                            obs=cur_obs,
                            done_task_name=done_task_name,
                            previous_stage_task_name=node_ptr.task_name,
                            previous_stage_think=node_ptr.get_latest_info()['think'],
                        )
                else:
                    #  valid action,  
                    node_ptr = node_ptr.parent
                    during_down = False
                    #  Prompt
                    prompt = prompt_obj.generate_leaf_up_fail_prompt(
                        obs=cur_obs,
                        fail_task_name=action,
                        previous_stage_task_name=node_ptr.task_name,
                        previous_stage_think=node_ptr.get_latest_info()['think'],
                        remaining_subtask=node_ptr.get_latest_info()['subtasks'], #  ， 
                    )
                    print('Fail to execute action:', action)
                    
            # 3.  (subtasks )
            elif not response['subtasks']:
                if node_ptr.parent is None:
                    if enable_goal_verifier and goal_verifier_blocks < max_goal_verifier_blocks:
                        goal_verifier_blocks += 1
                        print(f"[GoalVerifier] blocked premature root completion #{goal_verifier_blocks}: {task_name}")
                        prompt = prompt_obj.generate_root_goal_not_done_prompt(
                            obs=cur_obs,
                            root_task_name=node_ptr.task_name,
                            previous_think=response.get("think", ""),
                            valid_actions=valid_actions,
                            block_count=goal_verifier_blocks,
                        )
                        continue
                    break
                during_down = False 
                done_task_name = node_ptr.task_name
                node_ptr = node_ptr.parent
                if not node_ptr:
                    break
                #  Prompt
                if node_ptr.get_latest_info()['subtasks'][1:]:
                    prompt = prompt_obj.generate_nonleaf_up_prompt(
                        done_task_name=done_task_name,
                        previous_stage_task_name=node_ptr.task_name,
                        previous_stage_think=node_ptr.get_latest_info()['think'],
                        remaining_subtask=node_ptr.get_latest_info()['subtasks'][1:], #  
                    )
                else:
                    prompt = prompt_obj.generate_nonleaf_judge_done_prompt(
                        done_task_name=done_task_name,
                        previous_stage_task_name=node_ptr.task_name,
                        previous_stage_think=node_ptr.get_latest_info()['think'],
                    )
            # 4.  ， 
            else:
                child = Node(task_name=response["subtasks"][0], parent=node_ptr)
                node_ptr.add_child(child)
                node_ptr = child
                during_down = True
                prompt = prompt_obj.generate_down_prompt(task_name=response["subtasks"][0])
        except Exception as e:
            if type(e) == json.JSONDecodeError:
                #llm.batch_add([{"role": "system", "content": "Error occurred in parsing json, please check the format of your response."}])
                llm.truncated_chat_history.append({"role": "user", "content": "Error occurred in parsing json, please check the format of your response."})
            print("Error: ", e)
            pass

    save_tree_to_json(root, log_tree_json_file_path)
    llm.save_history_to_json(log_history_json_file_path)
    llm.save_cost_to_json(log_cost_json_file_path)
    write_harecap_summary()
