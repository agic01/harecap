"""ReCAP-Leaf Reflex core implementation.

This variant keeps the original ReCAP recursive planner, but the learned
shortcut is intentionally narrow:

1. ReCAP still decomposes goals into subtasks.
2. Only successful leaf decisions are collected:
   leaf task + valid action executed by ReCAP.
3. The library learns an abstaining one-step grounding policy.
4. At runtime the reflex can skip the leaf LLM call only when it can map the
   current leaf-like task to exactly one current valid action.

There is no middle-node macro execution here. No typed role binding, no
multi-step policy, no opportunistic parent-goal takeover, and no postcondition
simulation. If the reflex is not uniquely confident, control falls back to
normal ReCAP.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, List

import openai

from utils.llm_provider import create_openai_client, get_default_llm_model, load_local_env
from .chatbot import call_llm as adapted_call_llm


load_local_env()

_quad_fence = re.compile(r"`+(?:json)?", re.IGNORECASE)


def remove_json_fence(text: str) -> str:
    return _quad_fence.sub("", text)


class ChatGPTWithMemory:
    """LLM wrapper used by ReCAP.

    The leaf reflex is deliberately outside the prompt. When it fires, no LLM
    call is made and no synthetic long reasoning trace is appended.
    """

    def __init__(
        self,
        fixed_prompt,
        ctx_len,
        model_name=None,
        temperature=0.5,
        api_config=None,
        context_token_limit=None,
    ):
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
        response, self.truncated_chat_history, usage = adapted_call_llm(
            user_prompt,
            self.truncated_chat_history,
            self.client,
            self.model,
            self.ctx_len,
            temperature=self.temperature,
            api_config=self.api_config,
            context_token_limit=self.context_token_limit,
        )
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
        self.truncated_chat_history = [self.fixed_prompt]

    def save_history_to_json(self, file_path: str = "history.json"):
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.truncated_chat_history, f, ensure_ascii=False, indent=4)

    def save_cost_to_json(self, file_path: str = "cost.json"):
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.usage_history, f, ensure_ascii=False, indent=4)


class Node:
    def __init__(self, task_name, parent=None):
        self.children = []
        self.parent = parent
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
    if node is None:
        return None
    return {
        "task_name": node.task_name,
        "children": [tree_to_dict(child) for child in node.children],
        "info_list": node.info_list,
        "obs_list": node.obs_list,
    }


def save_tree_to_json(node: Node, file_path: str):
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(tree_to_dict(node), f, ensure_ascii=False, indent=4)


def print_tree(node: Node, level=0):
    if node is None:
        return
    indent = "    " * level
    print(indent + f"Task: {node.task_name}")
    print(indent + f"Info: {node.info_list}")
    print(indent + f"Obs: {node.obs_list}")
    for child in node.children:
        print_tree(child, level + 1)


class Prompt:
    def generate_init_prompt(self, task_name: str, init_obs: str, rule: str, system_prompt: str):
        return f"""
{system_prompt}

Here's the rule of the environment:
{rule}

{init_obs}

Now you need to make a new meal. Here is the goal description:
{task_name}

Now, start the task. Note that you should NOT only generate one subtask.
"""

    def generate_down_prompt(self, task_name: str):
        return f"""OK.

Your current task: {task_name}

We wish you to generate a list of subtasks for the current task.
"""

    def generate_leaf_up_prompt(
        self,
        obs=None,
        done_task_name: str = None,
        previous_stage_task_name: str = None,
        previous_stage_think: str = None,
        remaining_subtask: List[str] = [],
        execution_note: str = "",
    ):
        if remaining_subtask:
            remaining_subtask_str = "\n".join(remaining_subtask)
        else:
            remaining_subtask_str = "No remaining subtasks."
        execution_note_block = f"\n{execution_note}\n" if execution_note else "\n"
        return f"""You have successfully completed the task: {done_task_name}

{obs}
{execution_note_block}

Now, you return to the parent task.
Your current task: {previous_stage_task_name}

Your previous think: {previous_stage_think}

Your remaining subtasks:
{remaining_subtask_str}

We wish you to refine your list of subtasks based on the latest observation to achieve your goal. If there are no remaining subtasks, you need to check whether the current goal has been achieved. If yes, simply return an empty list of subtasks. If not, return the subtasks required to accomplish the current goal. Do not generate any subtasks beyond the scope of the current task.
"""

    def generate_nonleaf_judge_done_prompt(
        self,
        done_task_name,
        previous_stage_task_name: str,
        previous_stage_think: str,
    ):
        return f"""You have successfully completed the task: {done_task_name}

Now, you return to the parent task.
Your current task: {previous_stage_task_name}

Your previous think: {previous_stage_think}

There are no remaining subtasks for the current task. Please determine whether the task has been completed. If it has, set the subtasks to an empty list; if not, generate the necessary subtasks required to complete the current task.
"""

    def generate_leaf_judge_done_prompt(
        self,
        obs,
        done_task_name,
        previous_stage_task_name: str,
        previous_stage_think: str,
        execution_note: str = "",
    ):
        execution_note_block = f"\n{execution_note}\n" if execution_note else "\n"
        return f"""You have successfully completed the task: {done_task_name}

{obs}
{execution_note_block}

Now, you return to the parent task.
Your current task: {previous_stage_task_name}

Your previous think: {previous_stage_think}

There are no remaining subtasks for the current task. Please determine whether the task has been completed. If it has, set the subtasks to an empty list; if not, generate the necessary subtasks required to complete the current task.
"""

    def generate_leaf_up_fail_prompt(
        self,
        obs=None,
        fail_task_name: str = None,
        previous_stage_task_name: str = None,
        previous_stage_think: str = None,
        remaining_subtask: List[str] = [],
    ):
        remaining_subtask_str = "\n".join(remaining_subtask)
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

We wish you to modify your subtasks in order to fix the error.
"""

    def generate_nonleaf_up_prompt(
        self,
        done_task_name: str = None,
        previous_stage_task_name: str = None,
        previous_stage_think: str = None,
        remaining_subtask: List[str] = [],
    ):
        if remaining_subtask:
            remaining_subtask_str = "\n".join(remaining_subtask)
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


OBJECT_ID_RE = re.compile(r"\b[A-Za-z_]+[0-9]+\b")
SPACED_OBJECT_ID_RE = re.compile(r"\b([A-Za-z_]+)\s+([0-9]+)\b")


def _compact_text(text: object, max_chars: int = 420) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= max_chars:
        return value
    return value[: max_chars - 3].rstrip() + "..."


def _canonical_leaf_text(text: object) -> str:
    """Normalize a ReCAP leaf string while preserving word order.

    The normalization is intentionally domain-agnostic: it does not classify
    action types.  It only lowercases token text and abstracts object indices,
    e.g. ``bread12`` -> ``bread#``.
    """

    value = SPACED_OBJECT_ID_RE.sub(lambda match: f"{match.group(1)}{match.group(2)}", str(text or "").lower())
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9]*|\d+", value)
    normalized: list[str] = []
    for token in tokens:
        match = re.match(r"^([a-zA-Z]+)\d+$", token)
        if match:
            normalized.append(f"{match.group(1)}#")
        else:
            normalized.append(token)
    return " ".join(normalized)


def _object_ids(text: object) -> list[str]:
    value = str(text or "")
    compact_ids = OBJECT_ID_RE.findall(value)
    spaced_ids = [f"{name}{number}" for name, number in SPACED_OBJECT_ID_RE.findall(value)]
    return compact_ids + [item for item in spaced_ids if item not in compact_ids]


def _leaf_ids_compatible(task_name: str, action: str) -> bool:
    task_ids = _object_ids(task_name)
    if not task_ids:
        return False
    action_ids = _object_ids(action)
    return set(task_ids) <= set(action_ids)


def _looks_like_leaf_task(text: str) -> bool:
    return bool(_canonical_leaf_text(text)) and bool(_object_ids(text))


def _leaf_task_key(task: str) -> str:
    return _canonical_leaf_text(task)


def _strip_json_fence(text: str) -> str:
    text = remove_json_fence(str(text or "")).strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text


def _unpack_env_feedback(feedback):
    if isinstance(feedback, tuple) and len(feedback) == 3 and isinstance(feedback[2], dict):
        return feedback[0], feedback[1], feedback[2]
    obs, valid_actions = feedback
    return obs, valid_actions, {}


DEFAULT_WRITEBACK_TEMPLATE = (
    "A cached habitual action was executed for leaf task '{task}'.\n"
    "Executed action: {action}\n"
    "This note records the executed action only; use the latest observation to "
    "verify whether the leaf task is complete and to refine the parent task."
)


def _format_writeback(template: object, task: str, action: str, obs: str = "", include_observation: bool = False) -> str:
    template_text = str(template or DEFAULT_WRITEBACK_TEMPLATE)
    try:
        note = template_text.format(task=task, action=action)
    except Exception:
        note = DEFAULT_WRITEBACK_TEMPLATE.format(task=task, action=action)
    if include_observation:
        note = f"{note}\nLatest observation:\n{_compact_text(obs, 3600)}"
    return note


class SkillLibrary:
    """Persistent leaf-reflex library.

    Public name is kept for compatibility with existing runners/tools, but the
    stored unit is now a one-step leaf grounding rule, not a multi-action skill.
    """

    def __init__(self, cfg: dict[str, Any], log_dir: str):
        self.cfg = cfg or {}
        self.enabled = bool(self.cfg.get("skill_enabled", True))
        default_path = Path(log_dir).parent / "recap_leaf_reflex_library.json"
        self.path = Path(self.cfg.get("skill_library_path") or os.getenv("RECAP_SKILL_LIBRARY_PATH") or default_path)
        self.min_support = int(self.cfg.get("skill_min_support") or 1)
        self.min_execute_support = int(self.cfg.get("skill_min_execute_support", 2))
        self.min_confidence = float(self.cfg.get("skill_min_confidence") or 0.55)
        self.frozen = bool(self.cfg.get("skill_library_frozen", False)) or os.getenv("RECAP_SKILL_LIBRARY_FROZEN") == "1"
        self.skills: list[dict[str, Any]] = []
        self.failures_path = self.path.with_name(self.path.stem + "_failures.jsonl")
        self.load()

    def load(self) -> None:
        if not self.enabled or not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                self.frozen = self.frozen or bool(payload.get("frozen"))
                self.skills = [
                    item
                    for item in payload.get("skills", [])
                    if isinstance(item, dict) and item.get("skill_kind") == "leaf_reflex"
                ]
        except Exception:
            self.skills = []

    def save(self) -> None:
        if not self.enabled or self.frozen:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "canonical_leaf_task_action_v1",
            "updated_at": time.time(),
            "frozen": self.frozen,
            "skills": self.skills,
        }
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.path)

    def _recompute_confidence(self, skill: dict[str, Any]) -> None:
        successes = int(skill.get("success_count") or 0)
        failures = int(skill.get("failure_count") or 0)
        skill["confidence"] = round((successes + 1) / (successes + failures + 2), 4)

    def record_success(
        self,
        task_name: str,
        actions: list[str],
        initial_obs: str = "",
        final_obs: str = "",
        completion_note: str = "",
    ) -> dict[str, Any] | None:
        del initial_obs, final_obs
        if not self.enabled or self.frozen or len(actions) != 1:
            return None
        task_name = _compact_text(task_name, 240)
        action = _compact_text(actions[0], 240)
        task_key = _leaf_task_key(task_name)
        action_key = _canonical_leaf_text(action)
        if not task_key or not action_key:
            return None
        if not _leaf_ids_compatible(task_name, action):
            return None
        writeback_template = _compact_text(completion_note or DEFAULT_WRITEBACK_TEMPLATE, 800)
        schema_key = json.dumps({"kind": "leaf_reflex", "task_key": task_key, "action_key": action_key}, sort_keys=True)
        skill_id = "leaf_" + hashlib.sha1(schema_key.encode("utf-8")).hexdigest()[:12]
        existing = next((item for item in self.skills if item.get("id") == skill_id), None)
        example = {"task": task_name, "action": action, "writeback": writeback_template, "created_at": time.time()}
        if existing:
            existing["support"] = int(existing.get("support") or 0) + 1
            existing["success_count"] = int(existing.get("success_count") or 0) + 1
            existing["last_success_at"] = time.time()
            examples = [item for item in existing.get("examples", []) if isinstance(item, dict)]
            examples.append(example)
            existing["examples"] = examples[-12:]
            existing["canonical_task"] = task_key
            existing["canonical_action"] = action_key
            existing["writeback_template"] = existing.get("writeback_template") or writeback_template
            self._recompute_confidence(existing)
            self.save()
            return existing
        skill = {
            "id": skill_id,
            "skill_kind": "leaf_reflex",
            "intent": task_name,
            "task_key": task_key,
            "canonical_task": task_key,
            "canonical_action": action_key,
            "writeback_template": writeback_template,
            "support": 1,
            "success_count": 1,
            "failure_count": 0,
            "confidence": 0.6667,
            "examples": [example],
            "created_at": time.time(),
            "last_success_at": time.time(),
            "failure_guards": [],
            "variants": [],
        }
        self._recompute_confidence(skill)
        self.skills.append(skill)
        self.save()
        return skill

    def retrieve(self, task_name: str, valid_actions: List[str], blocked_skill_ids: set[str] | None = None) -> tuple[dict[str, Any], str, dict[str, Any]] | None:
        if not self.enabled or not self.skills:
            return None
        if not _looks_like_leaf_task(task_name):
            return None
        blocked_skill_ids = blocked_skill_ids or set()
        query_key = _leaf_task_key(task_name)
        query_ids = set(_object_ids(task_name))
        if not query_key:
            return None
        scored: list[tuple[float, dict[str, Any], str, dict[str, Any]]] = []
        for skill in self.skills:
            if skill.get("id") in blocked_skill_ids:
                continue
            if int(skill.get("support") or 0) < self.min_support:
                continue
            if int(skill.get("support") or 0) < self.min_execute_support:
                continue
            if float(skill.get("confidence") or 0.0) < self.min_confidence:
                continue
            skill_task_key = str(skill.get("canonical_task") or skill.get("task_key") or "")
            if skill_task_key != query_key:
                continue
            expected_action_key = str(skill.get("canonical_action") or "")
            if not expected_action_key:
                continue
            task_score = 1.0
            local_matches: list[tuple[float, str]] = []
            for valid in valid_actions or []:
                if _canonical_leaf_text(valid) != expected_action_key:
                    continue
                valid_ids = set(_object_ids(valid))
                if query_ids and not query_ids <= valid_ids:
                    continue
                action_score = 1.0
                score = task_score + (0.25 * action_score) + (0.08 * float(skill.get("confidence") or 0.0)) + (0.005 * min(int(skill.get("support") or 0), 10))
                local_matches.append((score, str(valid)))
            unique_actions = {action for _, action in local_matches}
            if len(unique_actions) != 1:
                continue
            best_score, action = max(local_matches, key=lambda item: item[0])
            certificate = {
                "trigger_mode": "leaf_reflex",
                "task": _compact_text(task_name, 240),
                "skill_id": skill.get("id"),
                "skill_support": skill.get("support"),
                "skill_confidence": skill.get("confidence"),
                "task_score": round(task_score, 4),
                "match_score": round(best_score, 4),
                "canonical_task": query_key,
                "canonical_action": expected_action_key,
                "query_ids": sorted(query_ids),
                "action": action,
            }
            scored.append((best_score, skill, action, certificate))
        if not scored:
            return None
        scored.sort(key=lambda item: item[0], reverse=True)
        if len(scored) > 1 and scored[0][2] != scored[1][2] and scored[0][0] - scored[1][0] < 0.05:
            return None
        _, skill, action, certificate = scored[0]
        return skill, action, certificate

    def update_skill_failure(self, skill: dict[str, Any], reason: str, task_name: str = "", action: str | None = None) -> None:
        if not self.enabled or not skill or self.frozen:
            return
        skill["failure_count"] = int(skill.get("failure_count") or 0) + 1
        guard = {
            "timestamp": time.time(),
            "task": _compact_text(task_name or skill.get("intent", ""), 240),
            "reason": _compact_text(reason, 320),
            "action": _compact_text(action, 240) if action else "",
        }
        guards = [item for item in skill.get("failure_guards", []) if isinstance(item, dict)]
        guards.append(guard)
        skill["failure_guards"] = guards[-24:]
        self._recompute_confidence(skill)
        self.save()

    def record_failure_attribution(self, task_name: str, outcome: str, actions: list[str], obs: str, reason: str = "") -> None:
        if not self.enabled or self.frozen:
            return
        self.failures_path.parent.mkdir(parents=True, exist_ok=True)
        item = {
            "timestamp": time.time(),
            "task": _compact_text(task_name, 240),
            "outcome": outcome,
            "reason": _compact_text(reason, 320),
            "last_actions": actions[-8:],
            "observation_tail": _compact_text(obs, 1600),
        }
        with self.failures_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")


class SkillRuntime:
    """Episode-local leaf-reflex runtime."""

    def __init__(self, cfg: dict[str, Any], log_dir: str, cur_time: str, root_task: str, initial_obs: str):
        self.cfg = cfg or {}
        self.root_task = root_task
        self.last_obs = initial_obs
        self.executed_actions: list[str] = []
        self.leaf_candidates: list[dict[str, Any]] = []
        self._candidate_keys: set[str] = set()
        self.episode_blacklist: set[str] = set()
        self.pending_reflex: dict[str, Any] | None = None
        self.used_reflexes: list[dict[str, Any]] = []
        self.library = SkillLibrary(self.cfg, log_dir)
        self.include_observation_in_history_writeback = bool(
            self.cfg.get("skill_writeback_include_observation", True)
        )
        self.events_path = os.path.join(log_dir, f"recap_skill_events_{cur_time}.jsonl")
        self.summary_path = os.path.join(log_dir, f"recap_skill_summary_{cur_time}.json")
        self.counters = {
            "skill_lookup_count": 0,
            "skill_hit_count": 0,
            "skill_direct_hit_count": 0,
            "skill_opportunistic_hit_count": 0,
            "skill_started_count": 0,
            "skill_action_count": 0,
            "skill_complete_count": 0,
            "skill_direct_complete_count": 0,
            "skill_opportunistic_complete_count": 0,
            "skill_abort_count": 0,
            "skill_compiled_count": 0,
            "skill_failure_attribution_count": 0,
            "llm_action_count": 0,
            "invalid_action_count": 0,
            "parse_error_count": 0,
            "api_error_count": 0,
            "leaf_candidate_count": 0,
        }

    def log_event(self, event_type: str, **payload: Any) -> None:
        os.makedirs(os.path.dirname(self.events_path), exist_ok=True)
        item = {"timestamp": time.time(), "event_type": event_type, **payload}
        with open(self.events_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    def record_action(self, action: str, source: str) -> None:
        self.executed_actions.append(str(action))
        if source == "skill":
            self.counters["skill_action_count"] += 1
        else:
            self.counters["llm_action_count"] += 1

    def record_leaf_decision(self, task_name: str, action: str, obs_before: str, obs_after: str, source: str) -> None:
        key = json.dumps({"task": task_name, "action": action}, sort_keys=True)
        if key in self._candidate_keys:
            return
        self._candidate_keys.add(key)
        candidate = {
            "task": _compact_text(task_name, 240),
            "action": _compact_text(action, 240),
            "initial_obs": obs_before,
            "final_obs": obs_after,
            "source": source,
        }
        self.leaf_candidates.append(candidate)
        self.counters["leaf_candidate_count"] += 1
        self.log_event("leaf_candidate_collected", task=candidate["task"], action=candidate["action"], source=source)

    def next_skill_action(self, task_name: str, valid_actions: List[str]) -> str | None:
        if not self.library.enabled:
            return None
        self.counters["skill_lookup_count"] += 1
        retrieved = self.library.retrieve(task_name, valid_actions, self.episode_blacklist)
        if not retrieved:
            return None
        skill, action, certificate = retrieved
        self.pending_reflex = {"skill": skill, "task": task_name, "action": action, "certificate": certificate}
        self.counters["skill_hit_count"] += 1
        self.counters["skill_direct_hit_count"] += 1
        self.counters["skill_started_count"] += 1
        self.log_event("leaf_reflex_started", skill_id=skill.get("id"), task=task_name, action=action, binding_certificate=certificate)
        return action

    def format_pending_writeback(self, obs_after: str = "", include_observation: bool = False) -> str:
        if self.pending_reflex is None:
            return ""
        item = self.pending_reflex
        skill = item.get("skill") or {}
        return _format_writeback(
            skill.get("writeback_template"),
            str(item.get("task") or ""),
            str(item.get("action") or ""),
            obs_after,
            include_observation=include_observation,
        )

    def after_skill_action(self, obs_before: str, obs_after: str) -> bool:
        if self.pending_reflex is None:
            return False
        item = self.pending_reflex
        skill = item["skill"]
        task = item["task"]
        action = item["action"]
        self.record_leaf_decision(task, action, obs_before, obs_after, source="skill")
        self.used_reflexes.append(item)
        self.counters["skill_complete_count"] += 1
        self.counters["skill_direct_complete_count"] += 1
        self.log_event("leaf_reflex_completed", skill_id=skill.get("id"), task=task, action=action)
        self.pending_reflex = None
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
        self.last_obs = final_obs or self.last_obs
        if outcome == "environment_success":
            for candidate in self.leaf_candidates:
                compiled = self.library.record_success(
                    candidate["task"],
                    [candidate["action"]],
                    candidate["initial_obs"],
                    candidate["final_obs"],
                    completion_note=DEFAULT_WRITEBACK_TEMPLATE,
                )
                if compiled:
                    self.counters["skill_compiled_count"] += 1
                    self.log_event("leaf_reflex_compiled", skill_id=compiled.get("id"), task=candidate["task"], action=candidate["action"], support=compiled.get("support"))
        else:
            for item in self.used_reflexes:
                self.library.update_skill_failure(item.get("skill") or {}, reason=f"episode ended with outcome={outcome}", task_name=str(item.get("task") or ""), action=str(item.get("action") or ""))
            if self.used_reflexes:
                self.counters["skill_abort_count"] += len(self.used_reflexes)
            self.library.record_failure_attribution(self.root_task, outcome, self.executed_actions, self.last_obs, reason="episode did not reach environment success")
            self.counters["skill_failure_attribution_count"] += 1
        total_prompt = sum((item.get("prompt_tokens") or 0) for item in usage_history if isinstance(item, dict))
        total_completion = sum((item.get("completion_tokens") or 0) for item in usage_history if isinstance(item, dict))
        total_tokens = sum((item.get("total_tokens") or 0) for item in usage_history if isinstance(item, dict))
        summary = {
            "timestamp": time.time(),
            "method": "recap_leaf_reflex",
            "root_task": root.task_name if root else self.root_task,
            "outcome": outcome,
            "steps": steps,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "total_tokens": total_tokens,
            "skill_library_path": str(self.library.path),
            "skill_library_size": len(self.library.skills),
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
    """ReCAP with a leaf-only learned reflex."""

    del memory_bank, root_memories
    cur_time = time.strftime("%Y%m%d_%H%M%S")
    matrix_log_root = os.getenv("RECAP_MATRIX_LOG_DIR")
    log_dir_name = f"logs_recap_skill_ctx_{ctx_len}"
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
    runtime = SkillRuntime(memory_cfg or {}, log_dir, cur_time, task_name, init_obs)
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
                skill_action = runtime.next_skill_action(node_ptr.task_name, valid_actions)
                if skill_action:
                    skill_msg = (
                        f"The task {skill_action} is directly executable. I will call it directly."
                    )
                    synthetic_response = {"think": skill_msg, "subtasks": [skill_action]}
                    node_ptr.set_info(synthetic_response)
                    node_ptr.set_obs(cur_obs)
                    llm.truncated_chat_history.append({"role": "user", "content": prompt})
                    llm.truncated_chat_history.append(
                        {"role": "assistant", "content": json.dumps(synthetic_response, ensure_ascii=False)}
                    )
                    print(skill_msg)
                    print(json.dumps(synthetic_response, indent=4, ensure_ascii=False))
                    persist_state()
                    obs_before = cur_obs
                    runtime.record_action(skill_action, source="skill")
                    feedback = yield skill_action
                    cur_obs, valid_actions, episode_feedback = _unpack_env_feedback(feedback)
                    runtime.last_obs = cur_obs
                    runtime.after_skill_action(obs_before, cur_obs)
                    complete_leaf_node(node_ptr.task_name)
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
                    runtime.record_leaf_decision(node_ptr.task_name, action, obs_before, cur_obs, source="recap")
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
