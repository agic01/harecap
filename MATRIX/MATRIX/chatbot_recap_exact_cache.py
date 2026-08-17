"""ExactCache-ReCAP diagnostic baseline.

This ablation keeps the original ReCAP recursive control flow and replaces only
the leaf LLM grounding call when a raw leaf-task/action pair can be replayed
with exact string equality:

* cache key: raw ReCAP leaf task text;
* cache value: raw exact valid action text;
* runtime trigger: current leaf task exactly equals a cache key and exactly one
  cached action is present verbatim in the current valid-action set.

There is no canonicalization, object renaming, action repair, online update, or
macro execution. Misses and ambiguous matches fall back to the normal ReCAP leaf
LLM path.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, List

import openai

from .chatbot_recap_skill import (
    ChatGPTWithMemory,
    DEFAULT_WRITEBACK_TEMPLATE,
    Node,
    Prompt,
    _compact_text,
    _format_writeback,
    _strip_json_fence,
    _unpack_env_feedback,
    check_valid_action,
    save_tree_to_json,
)


class ExactCacheLibrary:
    """Frozen raw leaf-task/action cache."""

    def __init__(self, cfg: dict[str, Any], log_dir: str):
        self.cfg = cfg or {}
        self.enabled = bool(self.cfg.get("skill_enabled", True))
        default_path = Path(log_dir).parent / "exact_leaf_cache.json"
        self.path = Path(
            self.cfg.get("exact_cache_path")
            or self.cfg.get("skill_library_path")
            or os.getenv("RECAP_EXACT_CACHE_PATH")
            or os.getenv("RECAP_SKILL_LIBRARY_PATH")
            or default_path
        )
        self.min_support = int(
            self.cfg.get("exact_cache_min_support")
            or self.cfg.get("skill_min_execute_support")
            or self.cfg.get("skill_min_support")
            or 1
        )
        self.entries_by_task: dict[str, list[dict[str, Any]]] = {}
        self.entry_count = 0
        self.load()

    def load(self) -> None:
        if not self.enabled or not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        raw_entries = payload.get("entries", []) if isinstance(payload, dict) else []
        for item in raw_entries:
            if not isinstance(item, dict):
                continue
            task = str(item.get("task") or "").strip()
            action = str(item.get("action") or "").strip()
            support = int(item.get("support") or 0)
            if not task or not action or support < self.min_support:
                continue
            entry = {
                "id": item.get("id") or f"exact_{self.entry_count:06d}",
                "task": task,
                "action": action,
                "support": support,
                "examples": item.get("examples") or [],
            }
            self.entries_by_task.setdefault(task, []).append(entry)
            self.entry_count += 1

    def retrieve(self, task_name: str, valid_actions: List[str]) -> tuple[dict[str, Any], str, dict[str, Any]] | None:
        if not self.enabled or not self.entries_by_task:
            return None
        task = str(task_name or "").strip()
        entries = self.entries_by_task.get(task) or []
        if not entries:
            return None
        valid_set = set(str(action) for action in (valid_actions or []))
        valid_entries = [entry for entry in entries if entry["action"] in valid_set]
        unique_actions = sorted({entry["action"] for entry in valid_entries})
        if len(unique_actions) != 1:
            return None
        action = unique_actions[0]
        supporting = [entry for entry in valid_entries if entry["action"] == action]
        best = max(supporting, key=lambda item: int(item.get("support") or 0))
        certificate = {
            "trigger_mode": "exact_cache",
            "task": _compact_text(task, 240),
            "cache_entry_id": best.get("id"),
            "support": best.get("support"),
            "action": action,
            "candidate_count_for_task": len(entries),
            "valid_cached_action_count": len(unique_actions),
        }
        return best, action, certificate


class ExactCacheRuntime:
    """Episode-local runtime for ExactCache-ReCAP."""

    def __init__(self, cfg: dict[str, Any], log_dir: str, cur_time: str, root_task: str, initial_obs: str):
        self.cfg = cfg or {}
        self.root_task = root_task
        self.last_obs = initial_obs
        self.executed_actions: list[str] = []
        self.pending_cache: dict[str, Any] | None = None
        self.used_cache: list[dict[str, Any]] = []
        self.library = ExactCacheLibrary(self.cfg, log_dir)
        self.include_observation_in_history_writeback = bool(
            self.cfg.get("skill_writeback_include_observation", False)
        )
        self.events_path = os.path.join(log_dir, f"exact_cache_events_{cur_time}.jsonl")
        self.summary_path = os.path.join(log_dir, f"exact_cache_summary_{cur_time}.json")
        self.counters = {
            "exact_cache_lookup_count": 0,
            "exact_cache_hit_count": 0,
            "exact_cache_started_count": 0,
            "exact_cache_action_count": 0,
            "exact_cache_complete_count": 0,
            "exact_cache_fallback_count": 0,
            "llm_action_count": 0,
            "invalid_action_count": 0,
            "parse_error_count": 0,
            "api_error_count": 0,
        }

    def log_event(self, event_type: str, **payload: Any) -> None:
        os.makedirs(os.path.dirname(self.events_path), exist_ok=True)
        item = {"timestamp": time.time(), "event_type": event_type, **payload}
        with open(self.events_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    def record_action(self, action: str, source: str) -> None:
        self.executed_actions.append(str(action))
        if source == "exact_cache":
            self.counters["exact_cache_action_count"] += 1
        else:
            self.counters["llm_action_count"] += 1

    def next_cached_action(self, task_name: str, valid_actions: List[str]) -> str | None:
        if not self.library.enabled:
            return None
        self.counters["exact_cache_lookup_count"] += 1
        retrieved = self.library.retrieve(task_name, valid_actions)
        if not retrieved:
            self.counters["exact_cache_fallback_count"] += 1
            return None
        entry, action, certificate = retrieved
        self.pending_cache = {"entry": entry, "task": task_name, "action": action, "certificate": certificate}
        self.counters["exact_cache_hit_count"] += 1
        self.counters["exact_cache_started_count"] += 1
        self.log_event("exact_cache_started", task=task_name, action=action, binding_certificate=certificate)
        return action

    def format_pending_writeback(self, obs_after: str = "", include_observation: bool = False) -> str:
        if self.pending_cache is None:
            return ""
        item = self.pending_cache
        return _format_writeback(
            DEFAULT_WRITEBACK_TEMPLATE,
            str(item.get("task") or ""),
            str(item.get("action") or ""),
            obs_after,
            include_observation=include_observation,
        )

    def after_cached_action(self, obs_before: str, obs_after: str) -> bool:
        del obs_before
        if self.pending_cache is None:
            return False
        item = self.pending_cache
        self.used_cache.append(item)
        self.counters["exact_cache_complete_count"] += 1
        self.log_event("exact_cache_completed", task=item.get("task"), action=item.get("action"))
        self.pending_cache = None
        self.last_obs = obs_after
        return True

    def on_invalid_action(self, action: str, valid_actions: List[str]) -> None:
        self.counters["invalid_action_count"] += 1
        self.log_event("invalid_action", action=action, valid_actions=valid_actions[:80])

    def on_parse_error(self, response: object, error: Exception) -> None:
        self.counters["parse_error_count"] += 1
        self.log_event("parse_error", response=_compact_text(response, 2000), error=str(error))

    def on_api_error(self, error: Exception) -> None:
        self.counters["api_error_count"] += 1
        self.log_event("api_error", error_type=type(error).__name__, error=str(error))

    def on_episode_end(self, root: Node | None, outcome: str, steps: int, usage_history: list[dict[str, Any]], final_obs: str) -> None:
        total_prompt = sum((item.get("prompt_tokens") or 0) for item in usage_history if isinstance(item, dict))
        total_completion = sum((item.get("completion_tokens") or 0) for item in usage_history if isinstance(item, dict))
        total_tokens = sum((item.get("total_tokens") or 0) for item in usage_history if isinstance(item, dict))
        summary = {
            "timestamp": time.time(),
            "method": "exact_cache_recap",
            "root_task": root.task_name if root else self.root_task,
            "outcome": outcome,
            "steps": steps,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "total_tokens": total_tokens,
            "exact_cache_path": str(self.library.path),
            "exact_cache_size": self.library.entry_count,
            "final_obs_tail": _compact_text(final_obs, 1200),
            **self.counters,
        }
        with open(self.summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        self.log_event("episode_end", **summary)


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
    """ReCAP with exact raw leaf-task/action cache."""

    del memory_bank, root_memories
    cur_time = time.strftime("%Y%m%d_%H%M%S")
    matrix_log_root = os.getenv("RECAP_MATRIX_LOG_DIR")
    log_dir_name = f"logs_exact_cache_ctx_{ctx_len}"
    log_dir = os.path.join(matrix_log_root, log_dir_name) if matrix_log_root else log_dir_name
    os.makedirs(log_dir, exist_ok=True)
    log_tree_json_file_path = f"{log_dir}/tree_{cur_time}.json"
    log_history_json_file_path = f"{log_dir}/history_{cur_time}.json"
    log_cost_json_file_path = f"{log_dir}/cost_{cur_time}.json"
    few_shot_str = "\n".join(f"{d['role']}: {d['content']}" for d in few_shot_list)
    few_shot_str = f"""Here is a demo of completing an embodied task:
{few_shot_str}

END OF DEMO.
    """
    llm = ChatGPTWithMemory(
        fixed_prompt={"role": "user", "content": few_shot_str},
        ctx_len=ctx_len,
        model_name=model_name,
        temperature=temperature,
        api_config=api_config,
        context_token_limit=context_token_limit,
    )
    prompt_obj = Prompt()
    runtime = ExactCacheRuntime(memory_cfg or {}, log_dir, cur_time, task_name, init_obs)
    prompt = prompt_obj.generate_init_prompt(task_name=task_name, init_obs=init_obs, rule=rule, system_prompt=system_prompt)
    root = Node(task_name=task_name, parent=None)
    node_ptr = root
    cur_obs = init_obs
    during_down = True
    invoke_cnt = 0
    need_call = True
    response = None
    outcome = "agent_finished"

    def persist_state() -> None:
        save_tree_to_json(root, log_tree_json_file_path)
        llm.save_history_to_json(log_history_json_file_path)
        llm.save_cost_to_json(log_cost_json_file_path)

    def complete_leaf_node(done_task_name: str, execution_note: str = ""):
        nonlocal node_ptr, during_down, prompt
        during_down = False
        node_ptr = node_ptr.parent if node_ptr else None
        if not node_ptr:
            return
        latest = node_ptr.get_latest_info() or {"think": "", "subtasks": []}
        remaining = latest.get("subtasks", [])[1:]
        if remaining:
            prompt = prompt_obj.generate_leaf_up_prompt(
                obs=cur_obs,
                done_task_name=done_task_name,
                previous_stage_task_name=node_ptr.task_name,
                previous_stage_think=latest.get("think", ""),
                remaining_subtask=remaining,
                execution_note=execution_note,
            )
        else:
            prompt = prompt_obj.generate_leaf_judge_done_prompt(
                obs=cur_obs,
                done_task_name=done_task_name,
                previous_stage_task_name=node_ptr.task_name,
                previous_stage_think=latest.get("think", ""),
                execution_note=execution_note,
            )

    while node_ptr:
        try:
            if need_call and during_down and node_ptr.parent is not None:
                cached_action = runtime.next_cached_action(node_ptr.task_name, valid_actions)
                if cached_action:
                    cache_msg = f"The task {cached_action} is directly executable. I will call it directly."
                    synthetic_response = {"think": cache_msg, "subtasks": [cached_action]}
                    node_ptr.set_info(synthetic_response)
                    node_ptr.set_obs(cur_obs)
                    llm.truncated_chat_history.append({"role": "user", "content": prompt})
                    llm.truncated_chat_history.append(
                        {"role": "assistant", "content": json.dumps(synthetic_response, ensure_ascii=False)}
                    )
                    print(cache_msg)
                    print(json.dumps(synthetic_response, indent=4, ensure_ascii=False))
                    persist_state()
                    obs_before = cur_obs
                    runtime.record_action(cached_action, source="exact_cache")
                    feedback = yield cached_action
                    cur_obs, valid_actions, episode_feedback = _unpack_env_feedback(feedback)
                    runtime.last_obs = cur_obs
                    note = runtime.format_pending_writeback(
                        cur_obs,
                        include_observation=runtime.include_observation_in_history_writeback,
                    )
                    runtime.after_cached_action(obs_before, cur_obs)
                    complete_leaf_node(node_ptr.task_name, execution_note=note)
                    if episode_feedback.get("episode_terminal"):
                        outcome = "environment_success" if episode_feedback.get("done") else "environment_failure"
                        runtime.on_episode_end(root, outcome, episode_feedback.get("steps") or invoke_cnt, llm.usage_history, cur_obs)
                        return "ENVIRONMENT_DONE" if episode_feedback.get("done") else "ENVIRONMENT_STOPPED"
                    continue
            invoke_cnt += 1
            if invoke_cnt % 10 == 0:
                rule_str = f"""Since we have gone through many rounds of dialogue, here is a reminder of the environment rules:

{rule}

END OF RULE

"""
                prompt = rule_str + prompt
            if need_call:
                response = llm.invoke(prompt)
            need_call = True
            response = json.loads(_strip_json_fence(response))
            if not isinstance(response, dict) or "subtasks" not in response or not isinstance(response["subtasks"], list):
                raise ValueError("response must be a JSON object with list key 'subtasks'")
            response["subtasks"] = [str(item).strip() for item in response["subtasks"] if str(item).strip()]
            response["think"] = _compact_text(response.get("think", ""), 900)
            node_ptr.set_info(response)
            node_ptr.set_obs(cur_obs)
            print(json.dumps(response, indent=4, ensure_ascii=False))
            if during_down and len(response["subtasks"]) == 1:
                action = response["subtasks"][0]
                if check_valid_action(action, valid_actions):
                    persist_state()
                    obs_before = cur_obs
                    runtime.record_action(action, source="recap")
                    feedback = yield action
                    cur_obs, valid_actions, episode_feedback = _unpack_env_feedback(feedback)
                    runtime.last_obs = cur_obs
                    done_task_name = node_ptr.task_name
                    complete_leaf_node(done_task_name)
                    if episode_feedback.get("episode_terminal"):
                        outcome = "environment_success" if episode_feedback.get("done") else "environment_failure"
                        runtime.on_episode_end(root, outcome, episode_feedback.get("steps") or invoke_cnt, llm.usage_history, cur_obs)
                        return "ENVIRONMENT_DONE" if episode_feedback.get("done") else "ENVIRONMENT_STOPPED"
                else:
                    runtime.on_invalid_action(action, valid_actions)
                    if node_ptr.parent:
                        node_ptr = node_ptr.parent
                    during_down = False
                    latest = node_ptr.get_latest_info() or {"think": "", "subtasks": []}
                    prompt = prompt_obj.generate_leaf_up_fail_prompt(obs=cur_obs, fail_task_name=action, previous_stage_task_name=node_ptr.task_name, previous_stage_think=latest.get("think", ""), remaining_subtask=latest.get("subtasks", []))
                    print("Fail to execute action:", action, "Valid actions:", valid_actions)
            elif not response["subtasks"]:
                if node_ptr.parent is None:
                    break
                during_down = False
                done_task_name = node_ptr.task_name
                node_ptr = node_ptr.parent
                if not node_ptr:
                    break
                latest = node_ptr.get_latest_info() or {"think": "", "subtasks": []}
                remaining = latest.get("subtasks", [])[1:]
                if remaining:
                    prompt = prompt_obj.generate_nonleaf_up_prompt(done_task_name=done_task_name, previous_stage_task_name=node_ptr.task_name, previous_stage_think=latest.get("think", ""), remaining_subtask=remaining)
                else:
                    prompt = prompt_obj.generate_nonleaf_judge_done_prompt(done_task_name=done_task_name, previous_stage_task_name=node_ptr.task_name, previous_stage_think=latest.get("think", ""))
            else:
                child = Node(task_name=response["subtasks"][0], parent=node_ptr)
                node_ptr.add_child(child)
                node_ptr = child
                during_down = True
                prompt = prompt_obj.generate_down_prompt(task_name=response["subtasks"][0])
                if child.task_name in valid_actions:
                    need_call = False
                    msg = f"The task {child.task_name} is directly executable. I will call it directly."
                    print(msg)
                    response = json.dumps({"think": msg, "subtasks": [child.task_name]}, ensure_ascii=False)
        except Exception as exc:
            if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
                runtime.on_api_error(exc)
                prompt = f"""The previous LLM call failed with a transient API error: {exc}

Retry the current recursive task using the same JSON schema.
Current task: {node_ptr.task_name if node_ptr else task_name}
Current observation:
{_compact_text(cur_obs, 3600)}
"""
            elif isinstance(exc, (json.JSONDecodeError, ValueError)):
                runtime.on_parse_error(response, exc)
                llm.truncated_chat_history.append({"role": "user", "content": "Error occurred in parsing JSON. Return only a JSON object with keys think and subtasks."})
            else:
                llm.truncated_chat_history.append({"role": "user", "content": f"An error occurred: {exc}. Please retry."})
            print("Error:", exc)
    persist_state()
    runtime.on_episode_end(root, outcome, invoke_cnt, llm.usage_history, cur_obs)
