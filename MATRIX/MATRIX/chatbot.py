import os
import json
import openai
import tiktoken

from functools import lru_cache
from pathlib import Path
from typing import List

import time
from together import Together
import re
from utils.llm_provider import (
    create_openai_client,
    get_chat_completion_extra_body,
    get_chat_completion_response_format,
    get_default_llm_model,
    load_local_env,
)
from memory import format_memory_items
from memory.bank import build_state_signature
from memory.schemas import MemoryItem
_quad_fence = re.compile(r'`+(?:json)?', re.IGNORECASE)
#from prompts import get_few_shot

load_local_env()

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

MAX_API_RETRIES = 5
INITIAL_API_RETRY_DELAY_SECONDS = 2.0
MAX_API_RETRY_DELAY_SECONDS = 20.0

TOKENIZER_PATH_ENV_KEYS = (
    "LLM_TOKENIZER_PATH",
    "QWEN_TOKENIZER_PATH",
    "HF_TOKENIZER_PATH",
    "TOKENIZER_PATH",
)

# Local tokenizer locations are machine-specific. Set LLM_TOKENIZER_PATH or
# QWEN_TOKENIZER_PATH in the environment when exact local token counting is
# required; otherwise the conservative fallback counter is used.
HF_TOKENIZER_ALIASES = {}


def get_api_retry_delay(attempt):
    return min(
        INITIAL_API_RETRY_DELAY_SECONDS * (2 ** max(attempt - 1, 0)),
        MAX_API_RETRY_DELAY_SECONDS,
    )


def _model_key(model):
    value = str(model or "").strip().split("/")[-1].lower()
    return value.replace("_", "-")


def _is_qwen_model(model):
    return "qwen" in str(model or "").lower()


def _message_content_to_text(content):
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, sort_keys=True)


def _normalize_messages_for_tokenizer(messages):
    normalized = []
    for msg in messages:
        normalized.append(
            {
                "role": str(msg.get("role", "user")),
                "content": _message_content_to_text(msg.get("content", "")),
            }
        )
    return normalized


def _candidate_hf_tokenizers(model):
    for env_key in TOKENIZER_PATH_ENV_KEYS:
        env_value = os.getenv(env_key)
        if env_value:
            yield env_value
    alias = HF_TOKENIZER_ALIASES.get(_model_key(model))
    if alias:
        yield alias
    if model:
        yield str(model)


@lru_cache(maxsize=16)
def _load_hf_tokenizer(model):
    for candidate in _candidate_hf_tokenizers(model):
        candidate_path = Path(candidate)
        if candidate_path.is_absolute() and not candidate_path.exists():
            continue
        try:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(
                candidate,
                trust_remote_code=True,
                local_files_only=True,
            )
        except Exception:
            continue
    return None


def _rough_chat_token_count(messages):
    # Conservative fallback for local OpenAI-compatible models when no tokenizer
    # is available. Robotouille prompts are mostly English, so two characters per
    # token intentionally overestimates compared with the usual ratio.
    total = 8
    for msg in messages:
        content = _message_content_to_text(msg.get("content", ""))
        role = str(msg.get("role", "user"))
        total += max(1, (len(role) + len(content) + 1) // 2) + 12
    return total


def count_chat_tokens(messages, model):
    """Count tokens in a list of chat messages for the given model.

    Qwen/vLLM uses the HuggingFace chat template, so OpenAI tiktoken counts are
    not reliable. Prefer a local HF tokenizer and fall back conservatively.
    """
    normalized_messages = _normalize_messages_for_tokenizer(messages)
    hf_tokenizer = _load_hf_tokenizer(model)
    if hf_tokenizer is not None:
        try:
            return len(
                hf_tokenizer.apply_chat_template(
                    normalized_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
        except Exception:
            total = 8
            for msg in normalized_messages:
                total += len(hf_tokenizer.encode(msg["role"], add_special_tokens=False))
                total += len(hf_tokenizer.encode(msg["content"], add_special_tokens=False))
                total += 12
            return total

    if _is_qwen_model(model):
        return _rough_chat_token_count(normalized_messages)

    try:
        enc = tiktoken.encoding_for_model(model)
    except Exception:
        try:
            enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            return _rough_chat_token_count(normalized_messages)
    # per OpenAI chat-token guidelines:
    tokens_per_message = 3
    tokens_per_name    = 1
    total = 0
    for msg in normalized_messages:
        total += tokens_per_message
        for k, v in msg.items():
            total += len(enc.encode(v))
            if k == "name":
                total += tokens_per_name
    total += 3  # assistant priming
    return total


def trim_history_to_token_budget(messages, model, budget, reserve_tokens=2048):
    if not budget:
        return messages
    trimmed = list(messages)
    while len(trimmed) > 3:
        current_tokens = count_chat_tokens(trimmed, model)
        if current_tokens + reserve_tokens <= budget:
            break
        del trimmed[1:3]
        print(
            "Trimmed history to fit within token budget "
            f"({current_tokens}+{reserve_tokens}>{budget})."
        )
    return trimmed


def is_context_overflow_error(error: openai.BadRequestError) -> bool:
    message = str(error).lower()
    return (
        getattr(error, "code", None) == "context_length_exceeded"
        or "maximum context length" in message
        or "maximum model length" in message
        or "context length" in message
    )

def call_llm(user_prompt, history, client, model, ctx_len, temperature=0.5, api_config=None, context_token_limit=None):
    """Prompts the LLM with messages and parameters.
    
    Parameters:-Wno-error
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
    api_retry_count = 0
    while not success:
        try:
            if len(truncated_history) > ctx_len: #16 32 64 128
                del truncated_history[2:4]
                print("Truncated history to fit within context length.")
            truncated_history = trim_history_to_token_budget(
                truncated_history,
                model,
                context_token_limit,
            )

            # Only persist the user turn after a successful API call so retries
            # do not duplicate the same prompt in conversation history.
            request_history = truncated_history + [{'role': 'user', 'content': user_prompt}]
            request_history = trim_history_to_token_budget(
                request_history,
                model,
                context_token_limit,
            )
            if model == "gpt-4o":
                prompt_tokens = count_chat_tokens(request_history, model)
            completion_kwargs = {
                "model": model,
                "messages": request_history,
                "temperature": temperature,
            }
            for optional_param in ("top_p", "presence_penalty", "frequency_penalty"):
                optional_value = (api_config or {}).get(optional_param)
                if optional_value is not None:
                    completion_kwargs[optional_param] = optional_value
            extra_body = get_chat_completion_extra_body(model, api_config)
            if extra_body:
                completion_kwargs["extra_body"] = extra_body
            response_format = get_chat_completion_response_format(api_config)
            if response_format:
                completion_kwargs["response_format"] = response_format
            max_tokens = (api_config or {}).get("max_tokens")
            if max_tokens is not None:
                max_tokens = int(max_tokens)
                if context_token_limit:
                    try:
                        prompt_tokens_for_cap = count_chat_tokens(request_history, model)
                        max_tokens = min(
                            max_tokens,
                            max(1, int(context_token_limit) - prompt_tokens_for_cap),
                        )
                    except Exception:
                        pass
                completion_kwargs["max_tokens"] = max_tokens
            completion = client.chat.completions.create(**completion_kwargs)
            response_usage = completion.usage
            response = completion.choices[0].message.content
            truncated_history = request_history + [{'role': 'assistant', 'content': response}]
            success = True
        except openai.BadRequestError as e:
            if is_context_overflow_error(e):
                assert len(truncated_history) > 3, "The starter prompt is too long."
                del truncated_history[1:min(len(truncated_history), 11)]
                continue

            else:
                raise e # Raise other errors for user to handle
        except (openai.APIConnectionError, openai.APITimeoutError) as e:
            api_retry_count += 1
            if api_retry_count > MAX_API_RETRIES:
                raise e

            retry_delay = get_api_retry_delay(api_retry_count)
            print(
                f"Transient API error on attempt {api_retry_count}/{MAX_API_RETRIES}: {e}. "
                f"Retrying in {retry_delay:.1f}s."
            )
            time.sleep(retry_delay)
            continue
        if success:
            if response_usage is not None:
                prompt_tokens = response_usage.prompt_tokens
                completion_tokens = response_usage.completion_tokens
                total_tokens = response_usage.total_tokens
            elif model == "gpt-4o":
                enc = tiktoken.encoding_for_model(model)
                completion_tokens = len(enc.encode(response))
                total_tokens = prompt_tokens + completion_tokens
            else:
                prompt_tokens = None
                completion_tokens = None
                total_tokens = None

            pricing = MODEL_PRICING.get(model)
            prompt_cost = None
            completion_cost = None
            cost = None
            if pricing and prompt_tokens is not None and completion_tokens is not None:
                prompt_cost = prompt_tokens / 1_000 * pricing.get("prompt", 0)
                completion_cost = completion_tokens / 1_000 * pricing.get("completion", 0)
                cost = prompt_cost + completion_cost

            usage = {
                "model": model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "prompt_cost": prompt_cost,
                "completion_cost": completion_cost,
                "cost_usd": cost,
            }
    return response, truncated_history, usage


class ChatGPTWithMemory:
    def __init__(self, fixed_prompt, ctx_len, model_name=None, temperature=0.5, api_config=None, context_token_limit=None):
        self.client = create_openai_client(api_config)
        self.model = get_default_llm_model(model_name)
        self.temperature = temperature
        self.api_config = api_config or {}
        self.fixed_prompt = fixed_prompt
        self.truncated_chat_history = [fixed_prompt]
        self.ctx_len = ctx_len
        self.context_token_limit = context_token_limit
        self.usage_history = []
        self.total_prompt_cost = 0
        self.total_completion_cost = 0
        self.total_cost = 0

    def invoke(self, user_prompt: str) -> str:
        response, self.truncated_chat_history, usage = (
            call_llm(
                user_prompt,
                self.truncated_chat_history,
                self.client,
                self.model,
                self.ctx_len,
                temperature=self.temperature,
                api_config=self.api_config,
                context_token_limit=self.context_token_limit,
            ))
        if usage:
            if usage["prompt_cost"] is not None:
                self.total_prompt_cost += usage["prompt_cost"]
            if usage["completion_cost"] is not None:
                self.total_completion_cost += usage["completion_cost"]
            if usage["cost_usd"] is not None:
                self.total_cost += usage["cost_usd"]
            usage["cumulated_prompt_cost"] = self.total_prompt_cost
            usage["cumulated_completion_cost"] = self.total_completion_cost
            usage["cumulated_cost"] = self.total_cost
            self.usage_history.append(usage)
        return response

    def reset(self):
        """重置对话历史"""
        self.truncated_chat_history = [self.fixed_prompt]
    
    def save_history_to_json(self, file_path: str = "history.json"):
        """
        将历史记录保存到json文件
        """
        with open(file_path, "w") as f:
            json.dump(self.truncated_chat_history, f, ensure_ascii=False, indent=4)

    def save_cost_to_json(self, file_path: str = "cost.json"):
        """
        将历史花费保存到json文件
        """
        with open(file_path, "w") as f:
            json.dump(self.usage_history, f, ensure_ascii=False, indent=4)

class Node:
    def __init__(self, task_name, parent=None):
        self.children = []
        self.parent = None
        self.info_list = []
        self.task_name = task_name
        self.obs_list = []
        self.retrieved_memory_ids = []
    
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
    将树结构转换为字典结构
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
    将树结构保存为json文件
    """
    tree_dict = tree_to_dict(node)
    with open(file_path, "w") as f:
        json.dump(tree_dict, f, ensure_ascii=False, indent=4)


def print_tree(node:Node, level=0):
    """
    打印树结构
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
    
      
    def generate_init_prompt(self, task_name: str, init_obs: str, rule: str, system_prompt: str, memory_context: str = ""):

        return f"""
{system_prompt}
        
Here's the rule of the environment:
{rule}

{init_obs}

Now you need to make a new meal. Here is the goal description:
{task_name}

{memory_context}

Now, start the task. Note that you should NOT only generate one subtask.
"""
    
      
    def generate_down_prompt(self, task_name: str, memory_context: str = ""):
        return f"""OK.

Your current task: {task_name}

{memory_context}

We wish you to generate a list of subtasks for the current task.
"""


      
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

Now, you return to the parent task.
Your current task: {previous_stage_task_name}

Your previous think: {previous_stage_think}

Your remaining subtasks:
{remaining_subtask_str}

We wish you to refine your list of subtasks based on the latest observation to achieve your goal. If there are no remaining subtasks, you need to check whether the current goal has been achieved. If yes, simply return an empty list of subtasks. If not, return the subtasks required to accomplish the current goal. Do not generate any subtasks beyond the scope of the current task.
"""
    
    def generate_nonleaf_judge_done_prompt(self, 
                            done_task_name,
                            previous_stage_task_name: str,
                            previous_stage_think: str):
        return f"""You have successfully completed the task: {done_task_name}

Now, you return to the parent task.
Your current task: {previous_stage_task_name}

Your previous think: {previous_stage_think}

There are no remaining subtasks for the current task. Please determine whether the task has been completed. If it has, set the subtasks to an empty list; if not, generate the necessary subtasks required to complete the current task.
"""
    def generate_leaf_judge_done_prompt(self,
                            obs,
                            done_task_name,
                            previous_stage_task_name: str,
                            previous_stage_think: str):
        return f"""You have successfully completed the task: {done_task_name}

{obs}

Now, you return to the parent task.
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
                           memory_context: str = "",
                           ):
        remaining_subtask_str = '\n'.join(remaining_subtask)
        return f"""You fail to complete the task: {fail_task_name}
Because the task name is not included in the valid actions provided in the observation. Your assumptions may not be valid.
Potential cause of the problem might be:
1. The action name is not the EXACT match of the valid action name.
2. You can't place an object directly on a Station when it's occupied by another object. Otherwise you will stack on it.
3. You can't cut an object that is stacked on another object. It must be directly on the board. You should remove the object underneath first.
4. You can't pick up an item that is being stacked under another item. It must be on the top.

{obs}

Now, you return to the parent task.
Your current task: {previous_stage_task_name}

Your previous think: {previous_stage_think}

Your remaining subtasks:
{remaining_subtask_str}

{memory_context}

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

Now, you return to the parent task.
Your current task: {previous_stage_task_name}

Your previous think: {previous_stage_think}

Your remaining subtasks:
{remaining_subtask_str}

We wish you to refine your list of subtasks based on the latest observation to achieve your goal. Do not generate any subtasks beyond the scope of the current task.
"""


def check_valid_action(action: str, valid_actions: List[str]) -> bool:
    return action in valid_actions


def _write_memory(memory_bank, **kwargs):
    if memory_bank is None or not memory_bank.enabled:
        return
    memory_bank.add(MemoryItem(**kwargs))


def chatbot(
    system_prompt: str,
    few_shot_list,
    task_name: str,
    init_obs: str,
    rule: str,
    valid_actions: List[str],
    ctx_len: int,
    model_name=None,
    temperature=0.5,
    api_config=None,
    memory_bank=None,
    memory_cfg=None,
    root_memories=None,
    context_token_limit=None,
):


      
    cur_time = time.strftime('%Y%m%d_%H%M%S')
    # log_dir = f"logs_original_ctx_{ctx_len}_{task_name}"
    matrix_log_root = os.getenv("RECAP_MATRIX_LOG_DIR")
    log_dir_name = f"logs_original_ctx_{ctx_len}"
    log_dir = os.path.join(matrix_log_root, log_dir_name) if matrix_log_root else log_dir_name
    os.makedirs(log_dir, exist_ok=True)
    log_tree_json_file_path = f"{log_dir}/tree_{cur_time}.json"
    log_history_json_file_path = f"{log_dir}/history_{cur_time}.json"
    log_cost_json_file_path = f"{log_dir}/cost_{cur_time}.json"
    
    # Start
    few_shot_str = '\n'.join(f"{d['role']}: {d['content']}" for d in few_shot_list)
    few_shot_str = f"""Here is a demo of making an onion cheese sandwich:
{few_shot_str}

END OF DEMO.
    """
    llm = ChatGPTWithMemory(
        fixed_prompt={'role': 'user', 'content': few_shot_str},
        ctx_len=ctx_len,
        model_name=model_name,
        temperature=temperature,
        api_config=api_config,
        context_token_limit=context_token_limit,
    )
    prompt_obj = Prompt()
    memory_cfg = memory_cfg or {}
    root_memory_context = format_memory_items(
        root_memories or [],
        "Relevant high-level memories from previous runs. Use them as hints, not as hard constraints:",
    )
      
    prompt = prompt_obj.generate_init_prompt(
        task_name=task_name,
        init_obs=init_obs,
        rule=rule,
        system_prompt=system_prompt,
        memory_context=root_memory_context,
    )


      
    root = Node(task_name=task_name, parent=None)
    # 初始化状态变量
    node_ptr = root # 指向当前节点
    cur_obs = init_obs # 当前观察
    during_down = True # 当前是否是递归（反之则是回溯）
    invoke_cnt = 0 # LLM被call的次数
    need_call = True
    response = None
    json_parse_errors = 0
    max_json_parse_errors = int((api_config or {}).get("max_parse_errors", 3))
    while node_ptr:
        # 生成回答
        invoke_cnt += 1
        # Rule提醒
        if invoke_cnt % 10 == 0:
            rule_str = f"""Since we’ve gone through many rounds of dialogue, here’s a reminder to prevent you from forgetting the operation rules. The rules are as follows:

{rule}

END OF RULE

"""
            prompt = rule_str + prompt
        if need_call:
            response = llm.invoke(prompt)
        
        # 解析回答
        # response结构: {
        #     "think": str
        #     "subtasks": [str]
        # }

        try:
            need_call = True
            response = json.loads(remove_json_fence(response))
            json_parse_errors = 0
            # 处理回答
            # 1. 外部context tree设置
            node_ptr.set_info(response)
            node_ptr.set_obs(cur_obs)
            #pretty print response
            print(json.dumps(response, indent=4, ensure_ascii=False))
            # 2. 判断是否是叶子结点
            if during_down and len(response['subtasks']) == 1:
                action = response["subtasks"][0]
                if check_valid_action(action, valid_actions):
                    # yield之前先log
                    save_tree_to_json(root, log_tree_json_file_path)
                    llm.save_history_to_json(log_history_json_file_path)
                    llm.save_cost_to_json(log_cost_json_file_path)
                    # 如果当前动作是valid action, 则执行
                    cur_obs, valid_actions = yield action
                    done_task_name = node_ptr.task_name
                    if memory_bank and memory_bank.enabled:
                        _write_memory(
                            memory_bank,
                            memory_type="episodic",
                            environment_name=memory_bank.environment_name,
                            goal_pattern=root.task_name,
                            subgoal_pattern=done_task_name,
                            state_signature=build_state_signature(cur_obs),
                            plan_sketch=node_ptr.parent.get_latest_info()["think"] if node_ptr.parent and node_ptr.parent.get_latest_info() else "",
                            action_sketch=action,
                            outcome="success",
                            cost={"depth": len(node_ptr.children)},
                            confidence=0.6,
                        )
                        if node_ptr.retrieved_memory_ids:
                            memory_bank.update_confidence(node_ptr.retrieved_memory_ids, success=True)
                            memory_bank.maybe_promote_procedural(root.task_name, done_task_name)
                    # 更新状态
                    during_down = False
                    
                    # 如果没有remaining_subtask, 则直接回溯
                    node_ptr = node_ptr.parent
                    if not node_ptr:
                        break
                    
                    # 生成下一轮的Prompt
                    if node_ptr.get_latest_info()['subtasks'][1:]:
                        prompt = prompt_obj.generate_leaf_up_prompt(
                            obs=cur_obs,
                            done_task_name=done_task_name,
                            previous_stage_task_name=node_ptr.task_name,
                            previous_stage_think=node_ptr.get_latest_info()['think'],
                            remaining_subtask=node_ptr.get_latest_info()['subtasks'][1:], # 这里去掉第一个子任务
                        )
                    else:
                        prompt = prompt_obj.generate_leaf_judge_done_prompt(
                            obs=cur_obs,
                            done_task_name=done_task_name,
                            previous_stage_task_name=node_ptr.task_name,
                            previous_stage_think=node_ptr.get_latest_info()['think'],
                        )
                else:
                    # 如果当前动作不是valid action, 则回溯错误信息
                    failure_memories = []
                    if memory_bank and memory_bank.enabled:
                        _write_memory(
                            memory_bank,
                            memory_type="failure_recovery",
                            environment_name=memory_bank.environment_name if memory_bank else None,
                            goal_pattern=root.task_name,
                            subgoal_pattern=node_ptr.task_name,
                            state_signature=build_state_signature(cur_obs),
                            plan_sketch=node_ptr.parent.get_latest_info()["think"] if node_ptr.parent and node_ptr.parent.get_latest_info() else "",
                            action_sketch=action,
                            outcome="failure",
                            failure_type="invalid_action",
                            recovery_strategy="Revise the subtask list using valid actions and current local state.",
                            confidence=0.55,
                        )
                        if node_ptr.retrieved_memory_ids:
                            memory_bank.update_confidence(node_ptr.retrieved_memory_ids, contradiction=True)
                        failure_memories = memory_bank.retrieve_failure(
                            goal_pattern=root.task_name,
                            subgoal_pattern=node_ptr.task_name,
                            state_signature=build_state_signature(cur_obs),
                        )[: memory_cfg.get("failure_top_k", 3)]
                    if node_ptr.parent:
                        node_ptr = node_ptr.parent
                    during_down = False
                    # 生成下一轮的Prompt
                    prompt = prompt_obj.generate_leaf_up_fail_prompt(
                        obs=cur_obs,
                        fail_task_name=action,
                        previous_stage_task_name=node_ptr.task_name,
                        previous_stage_think=node_ptr.get_latest_info()['think'],
                        remaining_subtask=node_ptr.get_latest_info()['subtasks'], # 这里不需要去掉第一个子任务，因为当前任务失败了
                        memory_context=format_memory_items(
                            failure_memories,
                            "Relevant failure-recovery memories from previous runs:",
                        ),
                    )
                    print('Fail to execute action:', action, 'Valid actions:', valid_actions)
                    
            # 3. 判断是否非叶子结点已经完成(subtasks为空)
            elif not response['subtasks']:
                if node_ptr.parent is None:
                    break
                # 更新状态
                during_down = False
                # 如果没有remaining_subtask, 则直接回溯
                done_task_name = node_ptr.task_name
                node_ptr = node_ptr.parent
                # while node_ptr and not node_ptr.get_latest_info()['subtasks'][1:]:
                #     done_task_list.append(node_ptr.task_name)
                #     node_ptr = node_ptr.parent
                if not node_ptr:
                    break
                # 生成下一轮的Prompt
                if node_ptr.get_latest_info()['subtasks'][1:]:
                    prompt = prompt_obj.generate_nonleaf_up_prompt(
                        done_task_name=done_task_name,
                        previous_stage_task_name=node_ptr.task_name,
                        previous_stage_think=node_ptr.get_latest_info()['think'],
                        remaining_subtask=node_ptr.get_latest_info()['subtasks'][1:], # 这里去掉第一个子任务
                    )
                else:
                    prompt = prompt_obj.generate_nonleaf_judge_done_prompt(
                        done_task_name=done_task_name,
                        previous_stage_task_name=node_ptr.task_name,
                        previous_stage_think=node_ptr.get_latest_info()['think'],
                    )
            # 4. 如果当前子任务没有完成，执行第一个子任务
            else:
                child = Node(task_name=response["subtasks"][0], parent=node_ptr)
                node_ptr.add_child(child)
                node_ptr = child
                during_down = True
                child_memories = []
                if memory_bank and memory_bank.enabled:
                    child_memories = memory_bank.retrieve(
                        goal_pattern=root.task_name,
                        subgoal_pattern=response["subtasks"][0],
                        state_signature=build_state_signature(cur_obs),
                        top_k=memory_cfg.get("subgoal_top_k", 3),
                    )
                    child.retrieved_memory_ids = [item.memory_id for item in child_memories]
                prompt = prompt_obj.generate_down_prompt(
                    task_name=response["subtasks"][0],
                    memory_context=format_memory_items(
                        child_memories,
                        "Relevant subgoal memories from previous runs:",
                    ),
                )
                if child.task_name in valid_actions:
                    need_call = False
                    msg = f"The task {child.task_name} is directly executable. I will call it directly."
                    print(msg)
                    response = {"think": msg, "subtasks": [child.task_name]}
                    #response to json
                    response = json.dumps(response, ensure_ascii=False)
                    llm.truncated_chat_history.append({"role": "user", "content": prompt})
                    llm.truncated_chat_history.append({"role": "assistant", "content": response})


        except Exception as e:
            if type(e) == json.JSONDecodeError:
                json_parse_errors += 1
                if json_parse_errors >= max_json_parse_errors:
                    save_tree_to_json(root, log_tree_json_file_path)
                    llm.save_history_to_json(log_history_json_file_path)
                    llm.save_cost_to_json(log_cost_json_file_path)
                    print(
                        f"JSON parse error limit reached "
                        f"({json_parse_errors}/{max_json_parse_errors}); ending episode."
                    )
                    return "JSON_PARSE_ERROR"
                #llm.batch_add([{"role": "system", "content": "Error occurred in parsing json, please check the format of your response."}])
                llm.truncated_chat_history.append({"role": "user", "content": "Error occurred in parsing json, please check the format of your response."})
            else:
                llm.truncated_chat_history.append({"role": "user", "content": f"An error occurred: {e}. Please retry."})
            print("Error: ", e)
            pass

    save_tree_to_json(root, log_tree_json_file_path)
    llm.save_history_to_json(log_history_json_file_path)
    llm.save_cost_to_json(log_cost_json_file_path)
