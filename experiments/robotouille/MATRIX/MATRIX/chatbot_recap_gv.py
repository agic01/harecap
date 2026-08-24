"""ReCAP-GV with LLM-induced goal contracts and generic DSL verification.

This module keeps the ReCAP recursive task tree, but removes the hand-written
Robotouille task-name parser. The hard code provides only a schema, primitive
fact extraction, a small DSL interpreter, and the root completion gate. The LLM
induces task-specific goal slots, goal predicates, and optional predicate
semantics from the same task description and initial observation that the agent
already receives.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import time
import copy
from dataclasses import dataclass, field
from typing import Any, Iterable, List

from .chatbot import (
    ChatGPTWithMemory,
    Node,
    Prompt,
    check_valid_action,
    remove_json_fence,
    save_tree_to_json,
)


MAX_CONTRACT_SLOTS = 24
MAX_CONTRACT_GOALS = 40
MAX_ASSIGNMENTS_TO_CHECK = 50000
ABSTRACT_TYPES = {"water", "heat", "temperature", "timer", "time"}


# ---------------------------------------------------------------------------
# Generic normalization and JSON helpers
# ---------------------------------------------------------------------------


def _canonical_text(text: object) -> str:
    value = re.sub(r"\d+$", "", str(text or "").strip().lower())
    value = value.replace("_", " ").replace("-", " ")
    aliases = [
        ("bread slice", "bread"),
        ("cheese slice", "cheese"),
        ("bottom bun", "bottombun"),
        ("top bun", "topbun"),
        ("hamburger patty", "patty"),
        ("chicken breast", "chicken"),
        ("head of lettuce", "lettuce"),
        ("lettuce leaf", "lettuce"),
        ("tomato slice", "tomato"),
        ("tomato slices", "tomato"),
        ("cutting board", "board"),
        ("fried onion rings", "onion"),
        ("onion rings", "onion"),
        ("onion slice", "onion"),
        ("onion slices", "onion"),
        ("french fries", "potato"),
    ]
    for phrase, canonical in aliases:
        if phrase in value:
            return canonical
    return value.replace(" ", "") or value


def _canonical_state(text: object) -> str:
    value = _canonical_text(text)
    aliases = {
        "iscooked": "cooked",
        "cooked": "cooked",
        "grilled": "cooked",
        "iscut": "cut",
        "cut": "cut",
        "fullycut": "cut",
        "isfried": "fried",
        "fried": "fried",
        "isboiling": "boiling",
        "boiling": "boiling",
        "isboiled": "boiled",
        "boiled": "boiled",
        "clear": "clear",
        "topmost": "clear",
        "held": "held",
    }
    return aliases.get(value, value)


def _canonical_relation(name: object) -> str:
    value = _canonical_text(name)
    aliases = {
        "itemon": "on",
        "atop": "on",
        "ontopof": "on",
        "directlyon": "on",
        "on": "on",
        "itemat": "at",
        "containerat": "at",
        "locatedat": "at",
        "at": "at",
        "inside": "in",
        "addedto": "in",
        "in": "in",
        "contains": "contains",
    }
    return aliases.get(value, value)


def _object_kind(entity_type: str, name: str = "") -> str:
    entity_type = _canonical_text(entity_type)
    name = str(name or "").lower()
    if entity_type in {"table", "board", "sink", "stove", "fryer", "station"}:
        return "station"
    if entity_type in {"pot", "bowl", "container"} or re.match(r"^(pot|bowl)\d*$", name):
        return "container"
    return "item"


def _strip_json_fence(text: str) -> str:
    text = remove_json_fence(str(text or "")).strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start:end + 1]
    return text


def _compact_text(text: object, max_chars: int = 320) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _sanitize_chat_history(history: list[dict]) -> list[dict]:
    sanitized = []
    for message in history:
        clean = dict(message)
        content = clean.get("content")
        if not isinstance(content, str):
            clean["content"] = json.dumps(content, ensure_ascii=False)
        sanitized.append(clean)
    return sanitized


def _unpack_env_feedback(feedback):
    if isinstance(feedback, tuple) and len(feedback) == 3 and isinstance(feedback[2], dict):
        return feedback[0], feedback[1], feedback[2]
    obs, valid_actions = feedback
    return obs, valid_actions, {}


def _node_depth(node: Node | None) -> int:
    depth = 0
    while node and node.parent:
        depth += 1
        node = node.parent
    return depth


def _coerce_response_schema(response: object, max_think_chars: int, max_subtasks: int) -> dict:
    if not isinstance(response, dict):
        raise ValueError("response must be a JSON object")
    if "subtasks" not in response:
        raise ValueError("response JSON must contain key 'subtasks'")
    subtasks = response.get("subtasks")
    if not isinstance(subtasks, list):
        raise ValueError("response['subtasks'] must be a list")
    response["subtasks"] = [str(item).strip() for item in subtasks if str(item).strip()]
    if max_subtasks > 0:
        response["subtasks"] = response["subtasks"][:max_subtasks]
    response["think"] = _compact_text(response.get("think", ""), max_chars=max_think_chars)
    return response


# ---------------------------------------------------------------------------
# Primitive observation facts
# ---------------------------------------------------------------------------


@dataclass
class FactGraph:
    objects: dict[str, dict[str, str]] = field(default_factory=dict)
    relations: set[tuple[str, str, str]] = field(default_factory=set)
    states: set[tuple[str, str]] = field(default_factory=set)

    def add_object(self, name: str, entity_type: str = "", kind: str = "") -> None:
        name = str(name or "").strip()
        if not name:
            return
        canonical_type = _canonical_text(entity_type or name)
        canonical_kind = kind or _object_kind(canonical_type, name)
        current = self.objects.setdefault(name, {"type": canonical_type, "kind": canonical_kind})
        if current.get("type") in {"", _canonical_text(name)} and canonical_type:
            current["type"] = canonical_type
        if current.get("kind") == "item" and canonical_kind != "item":
            current["kind"] = canonical_kind

    def add_relation(self, name: str, lhs: str, rhs: str) -> None:
        lhs = str(lhs or "").strip()
        rhs = str(rhs or "").strip()
        if lhs and rhs:
            self.relations.add((_canonical_relation(name), lhs, rhs))

    def add_state(self, obj: str, state: str) -> None:
        obj = str(obj or "").strip()
        if obj:
            self.states.add((obj, _canonical_state(state)))


def _parse_observation_to_facts(obs: str) -> FactGraph:
    """Parse environment text into primitive facts.

    This is an observation adapter, not a task-goal parser: it extracts only
    low-level visible facts such as object type, location, containment, support,
    and simple object states.
    """
    facts = FactGraph()
    text = str(obs or "")
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue

        header = re.search(r"(?:^|\n)(Station|Item|Container)\s+([A-Za-z0-9_]+):", block)
        name = ""
        kind = ""
        if header:
            header_kind = header.group(1).lower()
            name = header.group(2)
            kind = "station" if header_kind == "station" else "container" if header_kind == "container" else "item"
        else:
            generic_header = re.search(r"(?:^|\n)([A-Za-z0-9_]+):", block)
            if generic_header:
                name = generic_header.group(1)

        if name:
            type_match = re.search(rf"^{re.escape(name)} is (?:a|an) ([^\n]+)", block, re.MULTILINE)
            entity_type = type_match.group(1) if type_match else name
            facts.add_object(name, entity_type, kind or _object_kind(entity_type, name))

        for match in re.finditer(r"^([A-Za-z0-9_]+) is (?:a|an) ([A-Za-z][A-Za-z ]+)$", block, re.MULTILINE):
            facts.add_object(match.group(1), match.group(2))

        for match in re.finditer(r"^([A-Za-z0-9_]+) is at ([A-Za-z0-9_]+)", block, re.MULTILINE):
            obj, target = match.groups()
            facts.add_object(obj)
            facts.add_object(target)
            facts.add_relation("at", obj, target)

        for match in re.finditer(r"^([A-Za-z0-9_]+) is directly on top of ([A-Za-z0-9_]+)", block, re.MULTILINE):
            obj, target = match.groups()
            facts.add_object(obj)
            facts.add_object(target)
            facts.add_relation("on", obj, target)

        for match in re.finditer(r"^([A-Za-z0-9_]+) (?:contains|has) ([A-Za-z0-9_]+)", block, re.MULTILINE):
            container, obj = match.groups()
            if obj.lower() == "nothing":
                continue
            facts.add_object(container, kind="container")
            facts.add_object(obj)
            facts.add_relation("in", obj, container)

        for match in re.finditer(r"^([A-Za-z0-9_]+) has nothing above it", block, re.MULTILINE):
            facts.add_state(match.group(1), "clear")

        for match in re.finditer(r"^([A-Za-z0-9_]+) is held by\b", block, re.MULTILINE):
            facts.add_state(match.group(1), "held")

        for match in re.finditer(
            r"^([A-Za-z0-9_]+) is (cooked|fully cut|cut|fried|boiling|boiled)\b",
            block,
            re.MULTILINE,
        ):
            obj, state_text = match.groups()
            facts.add_object(obj)
            facts.add_state(obj, state_text)

        if name and ("is boiling" in block.lower() or "boiling water" in block.lower()):
            facts.add_state(name, "boiling")

    return facts


def _facts_summary(facts: FactGraph, max_objects: int = 80, max_facts: int = 120) -> str:
    objects = [
        {"id": name, "type": info.get("type", ""), "kind": info.get("kind", "")}
        for name, info in sorted(facts.objects.items())
    ][:max_objects]
    relations = [{"name": rel, "args": [lhs, rhs]} for rel, lhs, rhs in sorted(facts.relations)][:max_facts]
    states = [{"object": obj, "state": state} for obj, state in sorted(facts.states)][:max_facts]
    return json.dumps({"objects": objects, "relations": relations, "states": states}, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# LLM goal contract induction
# ---------------------------------------------------------------------------


CONTRACT_SYSTEM_PROMPT = """You convert an embodied task goal into a verifiable goal contract.

You must output one strict JSON object and no extra text.

The contract must use only information available in the task description and initial observation.
Do not use hidden environment goal JSON. Do not decide whether the task is already done.

Output schema:
{
  "version": "recap-gv-contract-v1",
  "slots": [
    {"id": "s1", "type": "object_type_or_kind", "description": "short noun phrase", "unique": true}
  ],
  "predicate_definitions": [
    {
      "name": "task_specific_predicate_name",
      "params": ["x", "y"],
      "expr": {"all": [{"relation": "in", "args": ["x", "y"]}]}
    }
  ],
  "goals": [
    {
      "description": "human readable requirement",
      "hard": true,
      "expr": {"relation": "on", "args": ["s2", "s1"]}
    }
  ]
}

Allowed primitive DSL expressions:
- {"all": [expr, ...]}
- {"any": [expr, ...]}
- {"and": [expr, ...]} or {"or": [expr, ...]} are accepted aliases, but prefer all/any
- {"not": expr}
- {"exists": "slot_id_or_object_type"}
- {"type": {"arg": "slot_id", "value": "object_type_or_kind"}}
- {"state": {"arg": "slot_id", "value": "cut|cooked|fried|boiling|boiled|clear|held|other_state"}}
- {"relation": "on|at|in|other_relation", "args": ["slot_or_param_or_type", "slot_or_param_or_type"]}
- {"predicate": "defined_predicate_name", "args": ["slot_or_param", ...]}

Guidelines:
- Use slots for required objects or locations. Slot ids must be s1, s2, ...
- Use object types from the task or observation, such as bread, cheese, table, bowl, pot, station, container, item.
- If a task-specific concept is needed, define it in predicate_definitions using the primitive DSL.
- If a requirement cannot be checked from observation facts, omit it or make it a non-hard goal.
- Do not encode benchmark task names. Induce the contract compositionally from the current task text.
- Prefer hard goals only for conditions that can be grounded in primitive facts.
- For artifact-building tasks, specify the complete final artifact, not only a partial ingredient set.
- For stack-like food artifacts, explicitly encode every required visible layer from bottom to top and required preparation states.
- Robotouille preparation semantics: lettuce, tomato, and onion requested as ingredients must be cut unless the task explicitly says whole/uncut; hamburger patties must be cooked before serving.
- A sandwich normally requires bread below and bread above the requested fillings unless the task explicitly says open-faced.
- A burger/hamburger normally requires a bottom bun, required fillings, and a top bun; do not add cheese unless the task asks for cheese.
- Before finalizing the contract, ask whether a visibly incomplete artifact could satisfy it. If yes, strengthen the hard goals.
"""


CONTRACT_CRITIC_SYSTEM_PROMPT = """You are a goal-contract critic for an embodied planning agent.

You receive a task, initial observation facts, valid action examples, and a proposed verifiable goal contract.
Your job is to find underspecified contracts before execution.

Return one strict JSON object and no extra text:
{
  "decision": "accept" | "repair",
  "issues": ["short issue", ...],
  "counterexamples": ["state that satisfies the contract but not the task", ...],
  "repaired_contract": { ... same goal contract schema ... } | null
}

Evaluation criteria:
- Accept only if every hard requirement needed for task completion is explicit and verifiable.
- Reject contracts that allow partial artifacts, wrong ingredients, missing top/bottom layers, or missing preparation states.
- For stack-like food artifacts, the repaired contract should spell out the bottom-to-top visible stack.
- In Robotouille, lettuce, tomato, and onion ingredients must be cut unless the task explicitly says whole/uncut; patties must be cooked. Reject contracts that omit these state requirements.
- For sandwiches, require bread below and bread above requested fillings unless the task explicitly says open-faced.
- For burgers/hamburgers, require bottom bun, cooked patty if a patty is required, task-mentioned toppings, and top bun.
- For double or multi-layer artifacts, require all repeated layers and their order.
- Do not use hidden goal JSON or benchmark ids. Repair compositionally from task text, observation object types, and general cooking semantics.
- Use only the primitive DSL: all, any, not, exists, type, state, relation, predicate with defined predicates.
- Prefer simple explicit goals over opaque task-specific predicates.
"""


def _normalize_expr(expr: object) -> object:
    if isinstance(expr, list):
        return [_normalize_expr(item) for item in expr]
    if not isinstance(expr, dict):
        return expr

    # LLMs often emit {"exists": "s1", "and": [...]}.
    # Treat mixed connector objects as conjunction/disjunction over the base
    # expression plus connector children instead of silently ignoring children.
    for alias, canonical in (("and", "all"), ("or", "any")):
        if alias in expr and canonical not in expr:
            base = {key: value for key, value in expr.items() if key not in {"and", "or"}}
            items = expr.get(alias)
            if not isinstance(items, list):
                items = [items]
            normalized_items = []
            if base:
                normalized_items.append(_normalize_expr(base))
            normalized_items.extend(_normalize_expr(item) for item in items)
            return {canonical: normalized_items}

    normalized = {}
    for key, value in expr.items():
        if key in {"all", "any"}:
            normalized[key] = [_normalize_expr(item) for item in (value if isinstance(value, list) else [value])]
        elif key == "not":
            normalized[key] = _normalize_expr(value)
        elif key == "relation":
            normalized[key] = _canonical_relation(value)
        elif key == "state" and isinstance(value, dict):
            data = dict(value)
            if "value" in data:
                data["value"] = _canonical_state(data["value"])
            normalized[key] = data
        elif key == "type" and isinstance(value, dict):
            data = dict(value)
            if "value" in data:
                data["value"] = _canonical_text(data["value"])
            normalized[key] = data
        elif key in {"predicate", "name"}:
            normalized[key] = _canonical_text(value)
        else:
            normalized[key] = _normalize_expr(value)
    return normalized


def _validate_slot_id(value: object, fallback_index: int) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"s[0-9]+", text) or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", text):
        return text
    return f"s{fallback_index}"


def _sanitize_contract(raw: object) -> tuple[dict[str, Any], list[str]]:
    errors = []
    if not isinstance(raw, dict):
        return {"version": "recap-gv-contract-v1", "slots": [], "predicate_definitions": [], "goals": []}, ["contract is not a JSON object"]

    slots = []
    seen_slots = set()
    for idx, slot in enumerate(raw.get("slots", []) or [], start=1):
        if not isinstance(slot, dict):
            errors.append(f"slot {idx} is not an object")
            continue
        slot_id = _validate_slot_id(slot.get("id"), idx)
        if slot_id in seen_slots:
            errors.append(f"duplicate slot id {slot_id}")
            continue
        seen_slots.add(slot_id)
        slots.append(
            {
                "id": slot_id,
                "type": _canonical_text(slot.get("type") or slot.get("kind") or "object"),
                "description": _compact_text(slot.get("description", ""), 120),
                "unique": bool(slot.get("unique", True)),
            }
        )
        if len(slots) >= MAX_CONTRACT_SLOTS:
            break

    definitions = []
    raw_defs = raw.get("predicate_definitions", []) or []
    if isinstance(raw_defs, dict):
        raw_defs = [
            {"name": name, **(definition if isinstance(definition, dict) else {"expr": definition})}
            for name, definition in raw_defs.items()
        ]
    for definition in raw_defs:
        if not isinstance(definition, dict):
            errors.append("predicate definition is not an object")
            continue
        name = _canonical_text(definition.get("name"))
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name or ""):
            errors.append(f"invalid predicate definition name: {name}")
            continue
        params = [str(param).strip() for param in definition.get("params", []) or [] if str(param).strip()]
        if not isinstance(definition.get("expr"), dict):
            errors.append(f"predicate definition {name} has no DSL expr")
            continue
        definitions.append({"name": name, "params": params[:8], "expr": _normalize_expr(definition["expr"])})

    goals = []
    for idx, goal in enumerate(raw.get("goals", raw.get("predicates", [])) or [], start=1):
        if not isinstance(goal, dict):
            errors.append(f"goal {idx} is not an object")
            continue
        expr = goal.get("expr")
        if expr is None:
            expr = {"predicate": goal.get("name") or goal.get("predicate"), "args": goal.get("args", [])}
        if not isinstance(expr, dict):
            errors.append(f"goal {idx} has no DSL expr")
            continue
        goals.append(
            {
                "description": _compact_text(goal.get("description", f"goal_{idx}"), 180),
                "hard": bool(goal.get("hard", True)),
                "expr": _normalize_expr(expr),
            }
        )
        if len(goals) >= MAX_CONTRACT_GOALS:
            break

    return (
        {
            "version": "recap-gv-contract-v1",
            "source": "llm_contract",
            "slots": slots,
            "predicate_definitions": definitions,
            "goals": goals,
        },
        errors,
    )


PREPARATION_STATE_BY_TYPE = {
    "lettuce": "cut",
    "tomato": "cut",
    "onion": "cut",
    "patty": "cooked",
}


def _task_exempts_preparation_state(task_name: str, ingredient_type: str, state: str) -> bool:
    text = str(task_name or "").lower().replace("_", " ").replace("-", " ")
    ingredient_type = _canonical_text(ingredient_type)
    state = _canonical_state(state)
    if state == "cut":
        patterns = [
            rf"\bwhole\s+{re.escape(ingredient_type)}\b",
            rf"\buncut\s+{re.escape(ingredient_type)}\b",
            rf"\bun\s*cut\s+{re.escape(ingredient_type)}\b",
        ]
        return any(re.search(pattern, text) for pattern in patterns)
    return False


def _expr_has_state_requirement(expr: object, slot_id: str, state: str) -> bool:
    if not isinstance(expr, dict):
        return False
    if "state" in expr and isinstance(expr["state"], dict):
        data = expr["state"]
        arg = str(data.get("arg") or data.get("slot") or "").strip()
        return arg == slot_id and _canonical_state(data.get("value")) == _canonical_state(state)
    for key in ("all", "any", "and", "or"):
        items = expr.get(key)
        if isinstance(items, list) and any(_expr_has_state_requirement(item, slot_id, state) for item in items):
            return True
    if "not" in expr:
        return _expr_has_state_requirement(expr.get("not"), slot_id, state)
    return False


def _contract_has_state_requirement(contract: dict[str, Any], slot_id: str, state: str) -> bool:
    for goal in contract.get("goals", []) or []:
        if not isinstance(goal, dict) or not bool(goal.get("hard", True)):
            continue
        if _expr_has_state_requirement(goal.get("expr"), slot_id, state):
            return True
    return False


def _preparation_type_for_slot(slot: dict[str, Any]) -> str:
    slot_type = _canonical_text(slot.get("type"))
    if slot_type in PREPARATION_STATE_BY_TYPE:
        return slot_type
    description = _canonical_text(slot.get("description"))
    for ingredient_type in PREPARATION_STATE_BY_TYPE:
        if ingredient_type in description:
            return ingredient_type
    return ""


def _augment_contract_with_preparation_obligations(contract: dict[str, Any], task_name: str) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Add deterministic prep-state goals for visible food ingredients.

    This is still task-level goal induction: the LLM chooses the required slots,
    while this small adapter encodes Robotouille's stable preparation semantics
    for ingredients whose required state is easy to verify from observations.
    """
    if not isinstance(contract, dict):
        return contract, []
    augmented = copy.deepcopy(contract)
    goals = augmented.setdefault("goals", [])
    obligations: list[dict[str, str]] = []
    task_text = str(task_name or "")

    for slot in augmented.get("slots", []) or []:
        if not isinstance(slot, dict):
            continue
        slot_id = str(slot.get("id") or "").strip()
        slot_type = _preparation_type_for_slot(slot)
        if not slot_id or slot_type not in PREPARATION_STATE_BY_TYPE:
            continue
        required_state = PREPARATION_STATE_BY_TYPE[slot_type]
        if _task_exempts_preparation_state(task_text, slot_type, required_state):
            continue
        if _contract_has_state_requirement(augmented, slot_id, required_state):
            continue
        goal = {
            "description": f"{slot_type} ingredient is {required_state} before serving",
            "hard": True,
            "expr": {"state": {"arg": slot_id, "value": required_state}},
        }
        goals.append(goal)
        obligations.append({"slot": slot_id, "type": slot_type, "state": required_state})

    if obligations:
        source = str(augmented.get("source") or "llm_contract")
        extractor = str(augmented.get("extractor") or "llm_contract_dsl_v1")
        if "prep_state" not in source:
            augmented["source"] = f"{source}+prep_state"
        if "prep_state" not in extractor:
            augmented["extractor"] = f"{extractor}+prep_state"
        augmentations = augmented.setdefault("augmentations", [])
        if isinstance(augmentations, list):
            augmentations.append({"name": "preparation_state_obligations", "obligations": obligations})
    return augmented, obligations


def _induce_goal_contract(
    task_name: str,
    init_obs: str,
    rule: str,
    valid_actions: List[str],
    *,
    model_name,
    api_config,
    context_token_limit,
    temperature: float,
    max_retries: int,
) -> tuple[dict[str, Any], list[dict], list[str]]:
    facts = _parse_observation_to_facts(init_obs)
    contract_llm = ChatGPTWithMemory(
        fixed_prompt={"role": "user", "content": CONTRACT_SYSTEM_PROMPT},
        ctx_len=8,
        model_name=model_name,
        temperature=temperature,
        api_config=api_config,
        context_token_limit=context_token_limit,
    )

    errors = []
    retry_note = ""
    for _ in range(max(1, max_retries + 1)):
        prompt = f"""Task description:
{task_name}

Environment rules, for terminology only:
{_compact_text(rule, 1800)}

Initial observation fact graph:
{_facts_summary(facts)}

Valid action examples:
{json.dumps([str(action) for action in (valid_actions or [])[:24]], ensure_ascii=False)}

{retry_note}

Return the goal contract JSON now."""
        try:
            raw_response = contract_llm.invoke(prompt)
            parsed = json.loads(_strip_json_fence(raw_response))
            contract, validation_errors = _sanitize_contract(parsed)
            if contract["slots"] and contract["goals"]:
                contract["extractor"] = "llm_contract_dsl_v1"
                contract["validation_errors"] = validation_errors
                return contract, contract_llm.usage_history, validation_errors
            retry_note = (
                "Your previous contract was incomplete. It must contain non-empty slots and goals. "
                f"Validation errors: {validation_errors}"
            )
            errors.extend(validation_errors or ["empty slots or goals"])
        except Exception as exc:
            retry_note = f"Your previous response was invalid JSON or schema-invalid: {exc}"
            errors.append(str(exc))

    return (
        {
            "version": "recap-gv-contract-v1",
            "source": "llm_contract_failed",
            "extractor": "llm_contract_dsl_v1",
            "slots": [],
            "predicate_definitions": [],
            "goals": [],
            "validation_errors": errors,
        },
        contract_llm.usage_history,
        errors,
    )


def _critique_and_repair_goal_contract(
    contract: dict[str, Any],
    task_name: str,
    init_obs: str,
    rule: str,
    valid_actions: List[str],
    *,
    model_name,
    api_config,
    context_token_limit,
    temperature: float,
    repair_rounds: int,
) -> tuple[dict[str, Any], list[dict], list[str], list[dict[str, Any]]]:
    if repair_rounds <= 0:
        return contract, [], [], []

    facts = _parse_observation_to_facts(init_obs)
    critic_llm = ChatGPTWithMemory(
        fixed_prompt={"role": "user", "content": CONTRACT_CRITIC_SYSTEM_PROMPT},
        ctx_len=8,
        model_name=model_name,
        temperature=temperature,
        api_config=api_config,
        context_token_limit=context_token_limit,
    )

    current_contract = contract
    errors: list[str] = []
    critiques: list[dict[str, Any]] = []
    retry_note = ""
    for round_index in range(max(0, repair_rounds)):
        prompt = f"""Task description:
{task_name}

Environment rules, for terminology only:
{_compact_text(rule, 1800)}

Initial observation fact graph:
{_facts_summary(facts)}

Valid action examples:
{json.dumps([str(action) for action in (valid_actions or [])[:24]], ensure_ascii=False)}

Proposed goal contract:
{json.dumps(current_contract, ensure_ascii=False, indent=2)}

{retry_note}

Return the contract critique JSON now."""
        try:
            raw_response = critic_llm.invoke(prompt)
            parsed = json.loads(_strip_json_fence(raw_response))
            if not isinstance(parsed, dict):
                raise ValueError("critic response must be a JSON object")
            critique = {
                "round": round_index + 1,
                "decision": str(parsed.get("decision", "")).strip().lower(),
                "issues": [str(item) for item in (parsed.get("issues") or [])[:8]],
                "counterexamples": [str(item) for item in (parsed.get("counterexamples") or [])[:6]],
            }
            critiques.append(critique)
            if critique["decision"] != "repair":
                return current_contract, critic_llm.usage_history, errors, critiques

            repaired_raw = parsed.get("repaired_contract")
            repaired_contract, validation_errors = _sanitize_contract(repaired_raw)
            if repaired_contract["slots"] and repaired_contract["goals"]:
                repaired_contract["source"] = "llm_contract_critic_repaired"
                repaired_contract["extractor"] = "llm_contract_dsl_v1_critic"
                repaired_contract["validation_errors"] = validation_errors
                current_contract = repaired_contract
                errors.extend(validation_errors)
                retry_note = (
                    "A repaired contract was accepted by schema validation. "
                    "If another repair round is available, critique the repaired contract for remaining under-specification."
                )
                continue
            errors.extend(validation_errors or ["critic requested repair but returned an empty contract"])
            retry_note = (
                "Your previous repair was schema-invalid or empty. Return a complete repaired_contract "
                f"with non-empty slots and goals. Validation errors: {validation_errors}"
            )
        except Exception as exc:
            errors.append(str(exc))
            retry_note = f"Your previous response was invalid JSON or schema-invalid: {exc}"

    return current_contract, critic_llm.usage_history, errors, critiques


# ---------------------------------------------------------------------------
# Generic contract grounding and DSL execution
# ---------------------------------------------------------------------------


def _definition_map(contract: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        _canonical_text(definition.get("name")): definition
        for definition in contract.get("predicate_definitions", []) or []
        if isinstance(definition, dict)
    }


def _type_matches(info: dict[str, str], expected: str) -> bool:
    expected = _canonical_text(expected)
    if expected in {"", "object", "any"}:
        return True
    return info.get("type") == expected or info.get("kind") == expected


def _slot_candidates(slot: dict[str, Any], facts: FactGraph) -> tuple[list[str], bool]:
    slot_type = _canonical_text(slot.get("type", "object"))
    if slot_type in ABSTRACT_TYPES:
        return [], True
    return [name for name, info in facts.objects.items() if _type_matches(info, slot_type)], False


def _build_assignments(contract: dict[str, Any], facts: FactGraph) -> tuple[list[dict[str, str]], list[str], bool]:
    slots = contract.get("slots", []) or []
    if not slots:
        return [{}], [], False

    slot_ids = []
    candidate_lists = []
    missing = []
    has_abstract_missing = False
    for slot in slots:
        slot_id = slot.get("id")
        candidates, abstract_missing = _slot_candidates(slot, facts)
        if abstract_missing:
            has_abstract_missing = True
            continue
        if not candidates:
            missing.append(f"No visible candidate for slot {slot_id} with type {slot.get('type')}.")
            continue
        slot_ids.append(slot_id)
        candidate_lists.append(candidates)

    if missing:
        return [], missing, has_abstract_missing

    unique_slots = {
        slot.get("id")
        for slot in slots
        if bool(slot.get("unique", True)) and _canonical_text(slot.get("type", "")) not in ABSTRACT_TYPES
    }
    assignments = []
    for combo in itertools.product(*candidate_lists):
        assignment = dict(zip(slot_ids, combo))
        unique_values = [assignment[slot_id] for slot_id in slot_ids if slot_id in unique_slots]
        if len(unique_values) != len(set(unique_values)):
            continue
        assignments.append(assignment)
        if len(assignments) >= MAX_ASSIGNMENTS_TO_CHECK:
            break
    return assignments, [], has_abstract_missing


def _objects_matching_ref(ref: object, assignment: dict[str, str], bindings: dict[str, object], facts: FactGraph) -> list[str]:
    if isinstance(ref, dict):
        if "slot" in ref:
            return _objects_matching_ref(ref["slot"], assignment, bindings, facts)
        if "type" in ref:
            expected = _canonical_text(ref["type"])
            return [name for name, info in facts.objects.items() if _type_matches(info, expected)]
    key = str(ref or "").strip()
    if key in bindings:
        return _objects_matching_ref(bindings[key], assignment, bindings, facts)
    if key in assignment:
        return [assignment[key]]
    if key in facts.objects:
        return [key]
    expected = _canonical_text(key)
    if expected in {"", "none"}:
        return []
    return [name for name, info in facts.objects.items() if _type_matches(info, expected)]


def _relation_holds(name: object, lhs_ref: object, rhs_ref: object, assignment: dict[str, str], bindings: dict[str, object], facts: FactGraph) -> bool | None:
    raw_relation = _canonical_relation(name)
    relation = "in" if raw_relation == "contains" else raw_relation
    if raw_relation == "contains":
        lhs_ref, rhs_ref = rhs_ref, lhs_ref
    lhs_candidates = _objects_matching_ref(lhs_ref, assignment, bindings, facts)
    rhs_candidates = _objects_matching_ref(rhs_ref, assignment, bindings, facts)
    if not lhs_candidates or not rhs_candidates:
        return None
    for lhs in lhs_candidates:
        for rhs in rhs_candidates:
            if (relation, lhs, rhs) in facts.relations:
                return True
            if relation == "at" and ("on", lhs, rhs) in facts.relations:
                return True
    return False


def _state_holds(ref: object, state: object, assignment: dict[str, str], bindings: dict[str, object], facts: FactGraph) -> bool | None:
    objects = _objects_matching_ref(ref, assignment, bindings, facts)
    if not objects:
        return None
    target_state = _canonical_state(state)
    return any((obj, target_state) in facts.states for obj in objects)


def _type_holds(ref: object, value: object, assignment: dict[str, str], bindings: dict[str, object], facts: FactGraph) -> bool | None:
    objects = _objects_matching_ref(ref, assignment, bindings, facts)
    if not objects:
        return None
    expected = _canonical_text(value)
    return any(_type_matches(facts.objects.get(obj, {}), expected) for obj in objects)


def _truth_all(values: Iterable[bool | None]) -> bool | None:
    saw_unknown = False
    for value in values:
        if value is False:
            return False
        if value is None:
            saw_unknown = True
    return None if saw_unknown else True


def _truth_any(values: Iterable[bool | None]) -> bool | None:
    saw_unknown = False
    for value in values:
        if value is True:
            return True
        if value is None:
            saw_unknown = True
    return None if saw_unknown else False


def _eval_predicate_call(
    name: object,
    args: list,
    assignment: dict[str, str],
    bindings: dict[str, object],
    facts: FactGraph,
    definitions: dict[str, dict[str, Any]],
    depth: int,
) -> bool | None:
    canonical_name = _canonical_text(name)
    relation_name = _canonical_relation(name)
    if relation_name in {"on", "at", "in", "contains"} and len(args) >= 2:
        return _relation_holds(relation_name, args[0], args[1], assignment, bindings, facts)
    if canonical_name in {"state", "hasstate"} and len(args) >= 2:
        return _state_holds(args[0], args[1], assignment, bindings, facts)
    if canonical_name in {"type", "isoftype"} and len(args) >= 2:
        return _type_holds(args[0], args[1], assignment, bindings, facts)
    if canonical_name in {"exists", "visible"} and args:
        return bool(_objects_matching_ref(args[0], assignment, bindings, facts))

    definition = definitions.get(canonical_name)
    if not definition or depth > 8:
        return None
    scoped_bindings = dict(bindings)
    for param, arg in zip(definition.get("params", []) or [], args):
        scoped_bindings[str(param)] = arg
    return _eval_expr(definition.get("expr", {}), assignment, scoped_bindings, facts, definitions, depth + 1)


def _eval_expr(
    expr: object,
    assignment: dict[str, str],
    bindings: dict[str, object],
    facts: FactGraph,
    definitions: dict[str, dict[str, Any]],
    depth: int = 0,
) -> bool | None:
    if depth > 12 or not isinstance(expr, dict):
        return None

    if "and" in expr or "or" in expr:
        return _eval_expr(_normalize_expr(expr), assignment, bindings, facts, definitions, depth + 1)

    if "all" in expr:
        items = expr.get("all")
        if not isinstance(items, list):
            return None
        return _truth_all(_eval_expr(item, assignment, bindings, facts, definitions, depth + 1) for item in items)

    if "any" in expr:
        items = expr.get("any")
        if not isinstance(items, list):
            return None
        return _truth_any(_eval_expr(item, assignment, bindings, facts, definitions, depth + 1) for item in items)

    if "not" in expr:
        value = _eval_expr(expr.get("not"), assignment, bindings, facts, definitions, depth + 1)
        return None if value is None else not value

    if "exists" in expr:
        return bool(_objects_matching_ref(expr.get("exists"), assignment, bindings, facts))

    if "type" in expr and isinstance(expr["type"], dict):
        data = expr["type"]
        return _type_holds(data.get("arg") or data.get("slot"), data.get("value"), assignment, bindings, facts)

    if "state" in expr and isinstance(expr["state"], dict):
        data = expr["state"]
        return _state_holds(data.get("arg") or data.get("slot"), data.get("value"), assignment, bindings, facts)

    if "relation" in expr:
        args = expr.get("args", [])
        if isinstance(args, list) and len(args) >= 2:
            return _relation_holds(expr.get("relation"), args[0], args[1], assignment, bindings, facts)
        return None

    if "predicate" in expr or "name" in expr:
        args = expr.get("args", [])
        return _eval_predicate_call(
            expr.get("predicate") or expr.get("name"),
            args if isinstance(args, list) else [],
            assignment,
            bindings,
            facts,
            definitions,
            depth + 1,
        )

    return None


def _goal_description(goal: dict[str, Any], index: int) -> str:
    return str(goal.get("description") or f"goal_{index}")


def _verify_contract(contract: dict[str, Any], obs: str) -> tuple[bool | None, list[str]]:
    goals = [goal for goal in contract.get("goals", []) or [] if isinstance(goal, dict) and bool(goal.get("hard", True))]
    if not goals:
        return None, ["No hard verifiable goals were induced."]

    facts = _parse_observation_to_facts(obs)
    assignments, missing, has_abstract_missing = _build_assignments(contract, facts)
    if missing:
        return (None if has_abstract_missing else False), missing[:6]
    if not assignments:
        return None, ["No valid slot grounding could be constructed."]

    definitions = _definition_map(contract)
    unknown_reasons = []
    first_failures = []
    for assignment in assignments:
        assignment_unknowns = []
        assignment_failures = []
        for index, goal in enumerate(goals, start=1):
            value = _eval_expr(goal.get("expr", {}), assignment, {}, facts, definitions)
            if value is False:
                assignment_failures.append(_goal_description(goal, index))
                break
            if value is None:
                assignment_unknowns.append(_goal_description(goal, index))
        if not assignment_failures and not assignment_unknowns:
            return True, []
        if not assignment_failures:
            unknown_reasons.extend(assignment_unknowns)
        elif not first_failures:
            first_failures = assignment_failures

    if unknown_reasons:
        return None, list(dict.fromkeys(unknown_reasons))[:6]
    return False, first_failures[:6] or ["No grounding satisfies the induced hard goal contract."]


def _contract_context(contract: dict[str, Any]) -> str:
    if not contract or not contract.get("goals"):
        return ""
    lines = ["LLM-induced goal contract:"]
    for slot in contract.get("slots", [])[:16]:
        desc = f": {slot.get('description')}" if slot.get("description") else ""
        lines.append(f"- slot {slot.get('id')} type={slot.get('type')}{desc}")
    for index, goal in enumerate(contract.get("goals", [])[:16], start=1):
        hardness = "hard" if goal.get("hard", True) else "soft"
        lines.append(f"- {hardness} goal {index}: {_goal_description(goal, index)}")
    lines.append("Before returning an empty subtasks list for the root goal, the current observation must satisfy all hard goals in this contract.")
    lines.append("End LLM-induced goal contract.")
    return "\n".join(lines) + "\n"


def _goal_obligations(root_task: str, current_task: str, obs: str, valid_actions: List[str] | None) -> str:
    valid_actions = valid_actions or []
    if current_task in valid_actions:
        valid_hint = f"- Current task is executable now; return exactly this action: {current_task}"
    elif valid_actions:
        sample = "; ".join(str(action) for action in valid_actions[:6])
        valid_hint = f"- If choosing a primitive action, copy one valid action exactly. Nearby valid actions: {sample}"
    else:
        valid_hint = "- Advance the current task while preserving the root goal and current observation constraints."
    return (
        "Recursive obligation interface:\n"
        "Need:\n"
        f"{valid_hint}\n"
        "- Preserve the root task description and avoid introducing unrequested objects or relations.\n"
        "Return:\n"
        "- Return only the remaining subtasks for the current task.\n"
        "- If the current task is complete, return an empty subtasks list.\n"
        "End obligation interface.\n"
    )


# ---------------------------------------------------------------------------
# Runtime hooks and ReCAP loop
# ---------------------------------------------------------------------------


class GoalVerifierRuntime:
    def __init__(self, memory_cfg, log_dir: str, cur_time: str, root_task: str, environment_name: str = ""):
        self.cfg = memory_cfg or {}
        self.root_task = root_task
        self.environment_name = environment_name
        self.episode_id = f"{environment_name}_{cur_time}" if environment_name else cur_time
        self.enable_goal_verifier = bool(self.cfg.get("enable_goal_verifier", True))
        self.goal_verifier_inject_context = bool(self.cfg.get("goal_verifier_inject_context", True))
        self.goal_verifier_block_completion = bool(self.cfg.get("goal_verifier_block_completion", True))
        self.enable_obligation_context = bool(self.cfg.get("enable_obligation_context", False))
        self.max_think_chars = int(self.cfg.get("max_think_chars", 900))
        self.max_subtasks = int(self.cfg.get("max_subtasks", 0))
        self.log_events = bool(self.cfg.get("log_events", True))
        self.contract_temperature = float(self.cfg.get("goal_contract_temperature", 0.0))
        self.contract_retries = int(self.cfg.get("goal_contract_retries", 1))
        self.contract_critic_enabled = bool(self.cfg.get("goal_contract_critic_enabled", False))
        self.contract_repair_rounds = int(self.cfg.get("goal_contract_repair_rounds", 0))
        self.contract_preparation_obligations_enabled = bool(self.cfg.get("goal_contract_preparation_obligations", False))
        self.goal_verifier_block_unknown = bool(self.cfg.get("goal_verifier_block_unknown", False))
        self.goal_verifier_unknown_max_blocks = int(self.cfg.get("goal_verifier_unknown_max_blocks", 1))
        self._unknown_completion_blocks = 0
        self.goal_contract: dict[str, Any] = {
            "version": "recap-gv-contract-v1",
            "source": "not_induced",
            "slots": [],
            "predicate_definitions": [],
            "goals": [],
        }
        self.contract_usage_history: list[dict] = []
        self.contract_errors: list[str] = []
        self.contract_critiques: list[dict[str, Any]] = []
        self.contract_preparation_obligations: list[dict[str, str]] = []
        self.events_path = os.path.join(log_dir, f"recap_em_events_{cur_time}.jsonl")
        self.summary_path = os.path.join(log_dir, f"recap_em_summary_{cur_time}.json")
        self.counters = {
            "invalid_action_count": 0,
            "parse_error_count": 0,
            "memory_retrieval_count": 0,
            "memory_write_count": 0,
            "helpful_memory_count": 0,
            "harmful_memory_count": 0,
            "episodic_retrieval_count": 0,
            "failure_recovery_retrieval_count": 0,
            "procedural_retrieval_count": 0,
            "episodic_write_count": 0,
            "failure_recovery_write_count": 0,
            "procedural_write_count": 0,
            "subtask_return_count": 0,
            "llm_response_count": 0,
            "goal_contract_induction_count": 0,
            "goal_contract_critic_count": 0,
            "goal_contract_repair_count": 0,
            "goal_contract_preparation_obligation_count": 0,
            "goal_contract_error_count": 0,
            "goal_verifier_check_count": 0,
            "goal_verifier_pass_count": 0,
            "goal_verifier_block_count": 0,
            "goal_verifier_unverified_count": 0,
            "goal_verifier_unknown_block_count": 0,
        }

    def _log_event(self, event_type: str, stage: str, **payload) -> None:
        if not self.log_events:
            return
        event = {"timestamp": time.time(), "episode_id": self.episode_id, "event_type": event_type, "stage": stage, **payload}
        with open(self.events_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    def induce_goal_contract(self, task: str, init_obs: str, rule: str, valid_actions: List[str], *, model_name, api_config, context_token_limit) -> None:
        if not self.enable_goal_verifier:
            return
        self.counters["goal_contract_induction_count"] += 1
        contract, usage_history, errors = _induce_goal_contract(
            task,
            init_obs,
            rule,
            valid_actions,
            model_name=model_name,
            api_config=api_config,
            context_token_limit=context_token_limit,
            temperature=self.contract_temperature,
            max_retries=self.contract_retries,
        )
        self.goal_contract = contract
        self.contract_usage_history = usage_history
        self.contract_errors = errors
        if self.contract_critic_enabled and contract.get("slots") and contract.get("goals"):
            self.counters["goal_contract_critic_count"] += 1
            repaired_contract, critic_usage, critic_errors, critiques = _critique_and_repair_goal_contract(
                contract,
                task,
                init_obs,
                rule,
                valid_actions,
                model_name=model_name,
                api_config=api_config,
                context_token_limit=context_token_limit,
                temperature=self.contract_temperature,
                repair_rounds=self.contract_repair_rounds,
            )
            self.contract_usage_history = list(self.contract_usage_history) + list(critic_usage)
            self.contract_errors.extend(critic_errors)
            self.contract_critiques = critiques
            if repaired_contract is not contract and repaired_contract.get("source") == "llm_contract_critic_repaired":
                self.goal_contract = repaired_contract
                self.counters["goal_contract_repair_count"] += 1
            self._log_event(
                "goal_contract_critiqued",
                "contract",
                critic_enabled=True,
                repair_rounds=self.contract_repair_rounds,
                repaired=self.goal_contract.get("source") == "llm_contract_critic_repaired",
                errors=critic_errors[:6],
                critiques=critiques[:4],
                contract=self.goal_contract,
            )
        if self.contract_preparation_obligations_enabled and self.goal_contract.get("slots") and self.goal_contract.get("goals"):
            augmented_contract, obligations = _augment_contract_with_preparation_obligations(self.goal_contract, task)
            if obligations:
                self.goal_contract = augmented_contract
                self.contract_preparation_obligations = obligations
                self.counters["goal_contract_preparation_obligation_count"] += len(obligations)
                self._log_event(
                    "goal_contract_preparation_augmented",
                    "contract",
                    obligations=obligations,
                    contract=self.goal_contract,
                )
        self.counters["goal_contract_error_count"] += len(self.contract_errors)
        self._log_event(
            "goal_contract_induced",
            "contract",
            source=self.goal_contract.get("source"),
            extractor=self.goal_contract.get("extractor"),
            slot_count=len(self.goal_contract.get("slots", []) or []),
            goal_count=len(self.goal_contract.get("goals", []) or []),
            errors=self.contract_errors[:6],
            contract=self.goal_contract,
        )

    def on_root_start(self, task: str, init_obs: str, valid_actions: List[str]) -> None:
        self._log_event("root_start", "root", task=task, goal_verifier_enabled=self.enable_goal_verifier, valid_action_count=len(valid_actions or []))

    def on_subgoal_descend(self, parent_node: Node, child_node: Node, obs: str, valid_actions: List[str]) -> None:
        self._log_event(
            "subgoal_descend",
            "subgoal",
            parent_task=parent_node.task_name if parent_node else "",
            child_task=child_node.task_name,
            recursion_depth=_node_depth(child_node),
        )

    def on_leaf_action_success(self, node: Node, action: str, obs_before: str, obs_after: str, valid_actions_before: List[str]) -> None:
        self._log_event("leaf_action_success", "leaf", task=node.task_name, action=action, recursion_depth=_node_depth(node))

    def on_invalid_action(self, node: Node, action: str, valid_actions: List[str], obs: str) -> None:
        self.counters["invalid_action_count"] += 1
        self._log_event("invalid_action", "failure", task=node.task_name if node else "", action=action, valid_action_count=len(valid_actions or []))

    def on_parse_error(self, node: Node, raw_response: str, error: Exception, obs: str, valid_actions: List[str]) -> None:
        self.counters["parse_error_count"] += 1
        self._log_event("parse_error", "llm", task=node.task_name if node else "", error=str(error), raw_response_prefix=str(raw_response)[:500])

    def on_subtask_return(self, child_node: Node, parent_node: Node | None, obs: str) -> None:
        self.counters["subtask_return_count"] += 1
        self._log_event(
            "subtask_return",
            "return",
            child_task=child_node.task_name if child_node else "",
            parent_task=parent_node.task_name if parent_node else "",
        )

    def on_llm_response(self, node: Node, response: dict, obs: str, valid_actions: List[str], invoke_count: int) -> None:
        self.counters["llm_response_count"] += 1
        self._log_event(
            "llm_response",
            "reasoning",
            task=node.task_name if node else "",
            recursion_depth=_node_depth(node),
            invoke_count=invoke_count,
            think=_compact_text(response.get("think", ""), max_chars=600),
            subtasks=response.get("subtasks", []),
            valid_action_count=len(valid_actions or []),
        )

    def format_goal_verifier_context(self, current_task: str) -> str:
        if not (self.enable_goal_verifier and self.goal_verifier_inject_context):
            return ""
        if str(current_task or "").strip().lower() != str(self.root_task or "").strip().lower():
            return ""
        return _contract_context(self.goal_contract)

    def format_obligation_context(self, current_task: str, obs: str, valid_actions: List[str] | None) -> str:
        if not self.enable_obligation_context:
            return ""
        return _goal_obligations(self.root_task, current_task, obs, valid_actions)

    def goal_completion_feedback(self, node: Node | None, response: dict, obs: str, valid_actions: List[str] | None) -> str:
        if not (
            self.enable_goal_verifier
            and self.goal_verifier_block_completion
            and node is not None
            and node.parent is None
            and not response.get("subtasks")
        ):
            return ""

        self.counters["goal_verifier_check_count"] += 1
        satisfied, missing = _verify_contract(self.goal_contract, obs)
        if satisfied is True:
            self.counters["goal_verifier_pass_count"] += 1
            self._log_event("goal_verifier_pass", "verifier", task=node.task_name)
            return ""
        if satisfied is None:
            self.counters["goal_verifier_unverified_count"] += 1
            self._log_event("goal_verifier_unverified", "verifier", task=node.task_name, reason=missing[:6])
            if self.goal_verifier_block_unknown and self._unknown_completion_blocks < max(1, self.goal_verifier_unknown_max_blocks):
                self._unknown_completion_blocks += 1
                self.counters["goal_verifier_unknown_block_count"] += 1
                self.counters["goal_verifier_block_count"] += 1
                valid_hint = ""
                if valid_actions:
                    valid_hint = "\nNearby valid actions:\n" + "\n".join(str(action) for action in valid_actions[:10])
                return (
                    "The contract verifier cannot confirm completion of the root task.\n"
                    "Do not return an empty subtasks list yet.\n"
                    "Unverified or unsupported hard contract requirements:\n"
                    + "\n".join(f"- {item}" for item in missing[:8])
                    + f"{valid_hint}\n"
                    + "Continue with concrete subtasks that make the final artifact visibly complete and verifiable. "
                    + "If the induced contract appears too weak, satisfy the literal root task rather than the weakest contract interpretation.\n"
                )
            return ""

        self.counters["goal_verifier_block_count"] += 1
        self._log_event("goal_verifier_block", "verifier", task=node.task_name, missing=missing[:8])
        valid_hint = ""
        if valid_actions:
            valid_hint = "\nNearby valid actions:\n" + "\n".join(str(action) for action in valid_actions[:10])
        return (
            "The contract verifier rejected completion of the root task.\n"
            "Do not return an empty subtasks list yet.\n"
            "Unsatisfied hard contract requirements:\n"
            + "\n".join(f"- {item}" for item in missing[:8])
            + f"{valid_hint}\n"
            + "Generate the remaining subtasks needed to satisfy the induced goal contract from the current observation.\n"
        )

    def on_episode_end(self, root: Node, outcome: str, steps: int, llm_usage: list[dict]) -> None:
        token_summary = {
            "llm_calls": len(llm_usage),
            "prompt_tokens": sum(item.get("prompt_tokens") or 0 for item in llm_usage),
            "completion_tokens": sum(item.get("completion_tokens") or 0 for item in llm_usage),
            "total_tokens": sum(item.get("total_tokens") or 0 for item in llm_usage),
        }
        summary = {
            "timestamp": time.time(),
            "root_task": root.task_name if root else self.root_task,
            "outcome": outcome,
            "steps": steps,
            "memory_enabled": False,
            "goal_verifier_enabled": self.enable_goal_verifier,
            "goal_verifier_goal_source": self.goal_contract.get("source", "llm_contract"),
            "goal_verifier_constraint_count": len(self.goal_contract.get("goals", []) or []),
            "goal_contract_slot_count": len(self.goal_contract.get("slots", []) or []),
            "goal_contract_extractor": self.goal_contract.get("extractor", ""),
            "goal_contract_errors": self.contract_errors[:8],
            "goal_contract_critiques": self.contract_critiques[:4],
            "goal_contract_preparation_obligations": self.contract_preparation_obligations[:8],
            **self.counters,
            **token_summary,
        }
        with open(self.summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        self._log_event("episode_end", "episode", **summary)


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
    cur_time = time.strftime("%Y%m%d_%H%M%S")
    matrix_log_root = os.getenv("RECAP_MATRIX_LOG_DIR")
    log_dir_name = f"logs_recap_gv_ctx_{ctx_len}"
    log_dir = os.path.join(matrix_log_root, log_dir_name) if matrix_log_root else log_dir_name
    os.makedirs(log_dir, exist_ok=True)
    log_tree_json_file_path = f"{log_dir}/tree_{cur_time}.json"
    log_history_json_file_path = f"{log_dir}/history_{cur_time}.json"
    log_cost_json_file_path = f"{log_dir}/cost_{cur_time}.json"

    few_shot_str = "\n".join(f"{d['role']}: {d['content']}" for d in few_shot_list)
    few_shot_str = f"""Here is a demo of making an onion cheese sandwich:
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
    memory_cfg = memory_cfg or {}
    environment_name = getattr(memory_bank, "environment_name", "") if memory_bank is not None else ""
    hooks = GoalVerifierRuntime(memory_cfg, log_dir, cur_time, task_name, environment_name=environment_name)
    hooks.on_root_start(task_name, init_obs, valid_actions)
    hooks.induce_goal_contract(
        task_name,
        init_obs,
        rule,
        valid_actions,
        model_name=model_name,
        api_config=api_config,
        context_token_limit=context_token_limit,
    )
    llm.usage_history = list(hooks.contract_usage_history) + llm.usage_history

    root_context = "\n".join(
        part
        for part in (
            hooks.format_goal_verifier_context(task_name),
            hooks.format_obligation_context(task_name, init_obs, valid_actions),
        )
        if part
    )
    prompt = prompt_obj.generate_init_prompt(
        task_name=task_name,
        init_obs=init_obs,
        rule=rule,
        system_prompt=system_prompt,
        memory_context=root_context,
    )

    root = Node(task_name=task_name, parent=None)
    node_ptr = root
    cur_obs = init_obs
    during_down = True
    invoke_cnt = 0
    need_call = True
    response = None
    json_parse_errors = 0
    max_json_parse_errors = int((api_config or {}).get("max_parse_errors", 3))
    outcome = "agent_finished"

    while node_ptr:
        invoke_cnt += 1
        if invoke_cnt % 10 == 0:
            rule_str = f"""Since we have gone through many rounds of dialogue, here is a reminder to prevent you from forgetting the operation rules. The rules are as follows:

{rule}

END OF RULE

"""
            prompt = rule_str + prompt
        if need_call:
            llm.truncated_chat_history = _sanitize_chat_history(llm.truncated_chat_history)
            response = llm.invoke(prompt)

        try:
            need_call = True
            response = json.loads(_strip_json_fence(response))
            response = _coerce_response_schema(response, hooks.max_think_chars, hooks.max_subtasks)
            json_parse_errors = 0
            hooks.on_llm_response(node_ptr, response, cur_obs, valid_actions, invoke_cnt)

            verifier_feedback = hooks.goal_completion_feedback(node_ptr, response, cur_obs, valid_actions)
            if verifier_feedback:
                prompt = verifier_feedback
                need_call = True
                continue

            node_ptr.set_info(response)
            node_ptr.set_obs(cur_obs)
            print(json.dumps(response, indent=4, ensure_ascii=False))

            if during_down and len(response["subtasks"]) == 1:
                action = response["subtasks"][0]
                if check_valid_action(action, valid_actions):
                    save_tree_to_json(root, log_tree_json_file_path)
                    llm.save_history_to_json(log_history_json_file_path)
                    llm.save_cost_to_json(log_cost_json_file_path)
                    obs_before = cur_obs
                    valid_actions_before = list(valid_actions)
                    feedback = yield action
                    cur_obs, valid_actions, episode_feedback = _unpack_env_feedback(feedback)
                    done_node = node_ptr
                    done_task_name = done_node.task_name
                    hooks.on_leaf_action_success(done_node, action, obs_before, cur_obs, valid_actions_before)
                    if episode_feedback.get("episode_terminal"):
                        outcome = "environment_success" if episode_feedback.get("done") else "environment_failure"
                        episode_steps = episode_feedback.get("steps") or invoke_cnt
                        hooks.on_episode_end(root, outcome, episode_steps, llm.usage_history)
                        return "ENVIRONMENT_DONE" if episode_feedback.get("done") else "ENVIRONMENT_STOPPED"

                    during_down = False
                    node_ptr = node_ptr.parent
                    hooks.on_subtask_return(done_node, node_ptr, cur_obs)
                    if not node_ptr:
                        break

                    if node_ptr.get_latest_info()["subtasks"][1:]:
                        prompt = prompt_obj.generate_leaf_up_prompt(
                            obs=cur_obs,
                            done_task_name=done_task_name,
                            previous_stage_task_name=node_ptr.task_name,
                            previous_stage_think=node_ptr.get_latest_info()["think"],
                            remaining_subtask=node_ptr.get_latest_info()["subtasks"][1:],
                        )
                    else:
                        prompt = prompt_obj.generate_leaf_judge_done_prompt(
                            obs=cur_obs,
                            done_task_name=done_task_name,
                            previous_stage_task_name=node_ptr.task_name,
                            previous_stage_think=node_ptr.get_latest_info()["think"],
                        )
                    prefix_context = "\n".join(
                        part
                        for part in (
                            hooks.format_goal_verifier_context(node_ptr.task_name if node_ptr else task_name),
                            hooks.format_obligation_context(node_ptr.task_name if node_ptr else task_name, cur_obs, valid_actions),
                        )
                        if part
                    )
                    if prefix_context:
                        prompt = f"{prefix_context}\n{prompt}"
                else:
                    hooks.on_invalid_action(node_ptr, action, valid_actions, cur_obs)
                    if node_ptr.parent:
                        node_ptr = node_ptr.parent
                    during_down = False
                    failure_context = "\n".join(
                        part
                        for part in (
                            hooks.format_goal_verifier_context(node_ptr.task_name if node_ptr else task_name),
                            hooks.format_obligation_context(node_ptr.task_name if node_ptr else task_name, cur_obs, valid_actions),
                        )
                        if part
                    )
                    prompt = prompt_obj.generate_leaf_up_fail_prompt(
                        obs=cur_obs,
                        fail_task_name=action,
                        previous_stage_task_name=node_ptr.task_name,
                        previous_stage_think=node_ptr.get_latest_info()["think"],
                        remaining_subtask=node_ptr.get_latest_info()["subtasks"],
                        memory_context=failure_context,
                    )
                    print("Fail to execute action:", action, "Valid actions:", valid_actions)

            elif not response["subtasks"]:
                if node_ptr.parent is None:
                    break
                during_down = False
                done_node = node_ptr
                done_task_name = done_node.task_name
                node_ptr = node_ptr.parent
                hooks.on_subtask_return(done_node, node_ptr, cur_obs)
                if not node_ptr:
                    break
                if node_ptr.get_latest_info()["subtasks"][1:]:
                    prompt = prompt_obj.generate_nonleaf_up_prompt(
                        done_task_name=done_task_name,
                        previous_stage_task_name=node_ptr.task_name,
                        previous_stage_think=node_ptr.get_latest_info()["think"],
                        remaining_subtask=node_ptr.get_latest_info()["subtasks"][1:],
                    )
                else:
                    prompt = prompt_obj.generate_nonleaf_judge_done_prompt(
                        done_task_name=done_task_name,
                        previous_stage_task_name=node_ptr.task_name,
                        previous_stage_think=node_ptr.get_latest_info()["think"],
                    )
                prefix_context = "\n".join(
                    part
                    for part in (
                        hooks.format_goal_verifier_context(node_ptr.task_name if node_ptr else task_name),
                        hooks.format_obligation_context(node_ptr.task_name if node_ptr else task_name, cur_obs, valid_actions),
                    )
                    if part
                )
                if prefix_context:
                    prompt = f"{prefix_context}\n{prompt}"
            else:
                child = Node(task_name=response["subtasks"][0], parent=node_ptr)
                node_ptr.add_child(child)
                hooks.on_subgoal_descend(node_ptr, child, cur_obs, valid_actions)
                node_ptr = child
                during_down = True
                prompt = prompt_obj.generate_down_prompt(
                    task_name=response["subtasks"][0],
                    memory_context=hooks.format_obligation_context(response["subtasks"][0], cur_obs, valid_actions),
                )
                if child.task_name in valid_actions:
                    need_call = False
                    msg = f"The task {child.task_name} is directly executable. I will call it directly."
                    print(msg)
                    response = json.dumps({"think": msg, "subtasks": [child.task_name]}, ensure_ascii=False)
                    llm.truncated_chat_history.append({"role": "user", "content": prompt})
                llm.truncated_chat_history.append({"role": "assistant", "content": response})

        except Exception as e:
            if isinstance(e, (json.JSONDecodeError, ValueError)):
                json_parse_errors += 1
                hooks.on_parse_error(node_ptr, response, e, cur_obs, valid_actions)
                if json_parse_errors >= max_json_parse_errors:
                    save_tree_to_json(root, log_tree_json_file_path)
                    llm.save_history_to_json(log_history_json_file_path)
                    llm.save_cost_to_json(log_cost_json_file_path)
                    outcome = "json_parse_error"
                    hooks.on_episode_end(root, outcome, invoke_cnt, llm.usage_history)
                    print(f"JSON parse error limit reached ({json_parse_errors}/{max_json_parse_errors}); ending episode.")
                    return "JSON_PARSE_ERROR"
                llm.truncated_chat_history.append({"role": "user", "content": "Error occurred in parsing json, please check the format of your response."})
            else:
                llm.truncated_chat_history.append({"role": "user", "content": f"An error occurred: {e}. Please retry."})
            print("Error: ", e)

    save_tree_to_json(root, log_tree_json_file_path)
    llm.save_history_to_json(log_history_json_file_path)
    llm.save_cost_to_json(log_cost_json_file_path)
    hooks.on_episode_end(root, outcome, invoke_cnt, llm.usage_history)
