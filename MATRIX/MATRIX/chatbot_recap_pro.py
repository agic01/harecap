"""ReCAP-Pro as contract-gated ReCAP.

The previous prototype injected a large task graph into almost every recursive
prompt.  That made the method explainable on paper but noisy in execution: the
LLM repeatedly re-read a graph instead of acting on the current observation.

This version keeps the useful idea and moves it to the right place.  The LLM
still plans with the original ReCAP recursive tree, while this module maintains
a compact, domain-agnostic execution contract outside the prompt.  Each step
receives only the few currently active unmet obligations, and the root Finish
decision is gated by grounded contract evidence.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, List

import openai

from .chatbot import (
    ChatGPTWithMemory,
    Node,
    Prompt,
    check_valid_action,
    remove_json_fence,
    save_tree_to_json,
)


MAX_GRAPH_ENTITIES = 48
MAX_GRAPH_OBLIGATIONS = 80
MAX_CONTEXT_OBLIGATIONS = 6
DEFAULT_MAX_COMPLETION_BLOCKS = 8
DEFAULT_MAX_ACTION_BLOCKS = 2
ACTION_REPAIR_MIN_SCORE = 0.72


def _strip_json_fence(text: str) -> str:
    text = remove_json_fence(str(text or "")).strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start:end + 1]
    return text


def _compact_text(text: object, max_chars: int = 420) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= max_chars:
        return value
    return value[: max_chars - 3].rstrip() + "..."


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


def _response_repair_prompt(raw_response: object, error: Exception) -> str:
    return f"""Your previous response could not be parsed as the required strict JSON object.

Parser error:
{_compact_text(error, 800)}

Previous response:
{_compact_text(raw_response, 5000)}

Return only one strict JSON object with exactly this shape:
{{"think": "short explanation", "subtasks": ["subtask or exact valid action"]}}

If you believe the current task is complete, use an empty list:
{{"think": "short explanation", "subtasks": []}}
"""


def _canonical_text(text: object) -> str:
    value = str(text or "").strip().lower()
    value = value.replace("_", " ").replace("-", " ")
    value = re.sub(r"\s+", " ", value)
    aliases = {
        "directly on top of": "on",
        "on top of": "on",
        "inside": "in",
        "within": "in",
        "heated": "hot",
        "cooled": "cold",
        "sliced": "cut",
        "fully cut": "cut",
        "cooked": "cooked",
        "fried": "fried",
        "boiling": "boiling",
        "boiled": "boiled",
        "turned on": "on",
        "turned off": "off",
    }
    return aliases.get(value, value)


def _tokens(text: object) -> set[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9]*", str(text or "").lower())
    stop = {
        "a",
        "an",
        "the",
        "to",
        "of",
        "on",
        "in",
        "at",
        "with",
        "and",
        "or",
        "for",
        "from",
        "some",
        "any",
        "task",
        "goal",
        "must",
        "need",
        "needs",
        "required",
        "final",
    }
    return {word for word in words if word not in stop and len(word) > 1}


ACTION_TOKEN_STOP = {
    "a",
    "an",
    "the",
    "to",
    "from",
    "on",
    "in",
    "into",
    "at",
    "with",
    "using",
    "of",
    "by",
    "and",
    "or",
    "up",
    "down",
    "robot",
    "agent",
    "player",
    "you",
}

ACTION_VERB_ALIASES = {
    "add": "place",
    "put": "place",
    "insert": "place",
    "drop": "place",
    "set": "place",
    "pickup": "pick",
    "take": "pick",
    "grab": "pick",
    "go": "move",
    "walk": "move",
    "wait": "do",
}


def _action_tokens(action: object) -> list[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9]*", str(action or "").lower())
    normalized = [ACTION_VERB_ALIASES.get(token, token) for token in tokens]
    return [
        token
        for token in normalized
        if token not in ACTION_TOKEN_STOP and not re.fullmatch(r"robot\d*|player\d*|agent\d*", token)
    ]


def _repair_action_by_valid_set(action: str, valid_actions: List[str]) -> str | None:
    if check_valid_action(action, valid_actions):
        return action
    action_text = str(action or "").strip()
    for valid in valid_actions or []:
        if action_text.lower() == str(valid).strip().lower():
            return str(valid)

    desired = set(_action_tokens(action_text))
    if not desired:
        return None

    best_action = None
    best_score = 0.0
    for valid in valid_actions or []:
        valid_terms = set(_action_tokens(valid))
        if not valid_terms:
            continue
        overlap = desired & valid_terms
        if not overlap:
            continue
        precision = len(overlap) / len(desired)
        recall = len(overlap) / len(valid_terms)
        score = (0.72 * precision) + (0.28 * recall)
        if score > best_score:
            best_action = str(valid)
            best_score = score

    if best_action and best_score >= ACTION_REPAIR_MIN_SCORE:
        return best_action
    return None


NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "single": 1,
    "two": 2,
    "pair": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def _coerce_count(value: object, default: int = 1) -> int:
    if isinstance(value, int):
        return max(1, value)
    text = str(value or "").strip().lower()
    if text.isdigit():
        return max(1, int(text))
    return max(1, NUMBER_WORDS.get(text, default))


def _count_terms(text: object) -> int:
    value = str(text or "").lower()
    numeric = [int(item) for item in re.findall(r"\b([2-9]|10)\b", value)]
    word_counts = [NUMBER_WORDS[word] for word in re.findall(r"[a-zA-Z]+", value) if NUMBER_WORDS.get(word, 0) > 1]
    return max([1, *numeric, *word_counts])


def _phrase_terms(*parts: object) -> set[str]:
    terms: set[str] = set()
    for part in parts:
        if isinstance(part, dict):
            terms |= _tokens(" ".join(str(v) for v in part.values()))
        elif isinstance(part, (list, tuple, set)):
            terms |= _tokens(" ".join(str(v) for v in part))
        else:
            terms |= _tokens(part)
    return terms


def _norm_id(value: object, prefix: str, index: int) -> str:
    raw = re.sub(r"[^a-zA-Z0-9_]+", "_", str(value or "")).strip("_").lower()
    if not raw:
        raw = f"{prefix}{index}"
    if not re.match(r"^[a-zA-Z]", raw):
        raw = f"{prefix}_{raw}"
    return raw[:48]


@dataclass
class TextFacts:
    raw: str = ""
    objects: dict[str, dict[str, str]] = field(default_factory=dict)
    states: set[tuple[str, str]] = field(default_factory=set)
    relations: set[tuple[str, str, str]] = field(default_factory=set)
    inventory: set[str] = field(default_factory=set)
    clauses: list[str] = field(default_factory=list)

    def add_object(self, name: str, entity_type: str = "", kind: str = "entity") -> None:
        name = str(name or "").strip()
        if not name:
            return
        entity_type = _canonical_text(entity_type or name)
        current = self.objects.setdefault(name, {"type": entity_type, "kind": kind})
        if current.get("type") in {"", _canonical_text(name)} and entity_type:
            current["type"] = entity_type
        if current.get("kind") == "entity" and kind != "entity":
            current["kind"] = kind

    def add_state(self, obj: str, state: str) -> None:
        obj = str(obj or "").strip()
        state = _canonical_text(state)
        if obj and state:
            self.states.add((obj, state))

    def add_relation(self, name: str, lhs: str, rhs: str) -> None:
        lhs = str(lhs or "").strip()
        rhs = str(rhs or "").strip()
        relation = _canonical_text(name)
        if lhs and rhs and relation:
            self.relations.add((relation, lhs, rhs))


STATE_WORDS = {
    "cut",
    "sliced",
    "cooked",
    "fried",
    "boiled",
    "boiling",
    "hot",
    "cold",
    "cool",
    "clean",
    "dirty",
    "open",
    "closed",
    "on",
    "off",
    "filled",
    "empty",
    "held",
    "carried",
    "clear",
    "lit",
    "examined",
    "washed",
    "heated",
    "cooled",
}


PROCESS_VERBS = {
    "cut",
    "slice",
    "cook",
    "fry",
    "boil",
    "heat",
    "cool",
    "clean",
    "open",
    "close",
    "turn",
    "wash",
    "fill",
    "wait",
    "move",
    "pick",
    "put",
    "place",
    "stack",
    "unstack",
    "take",
    "use",
    "examine",
    "look",
    "go",
}


def _entity_kind(entity_type: str, name: str = "") -> str:
    text = f"{entity_type} {name}".lower()
    if any(token in text for token in ("table", "counter", "shelf", "cabinet", "drawer", "fridge", "sink", "microwave", "lamp", "stove", "fryer", "room")):
        return "location"
    if any(token in text for token in ("bowl", "pot", "box", "mug", "cup", "plate", "container")):
        return "container"
    return "entity"


def _parse_observation_to_facts(obs: str) -> TextFacts:
    facts = TextFacts(raw=str(obs or ""))
    text = facts.raw
    low = text.lower()
    facts.clauses = [
        _compact_text(clause, 180)
        for clause in re.split(r"(?<=[.!?])\s+|\n+", text)
        if clause.strip()
    ][:160]

    # Structured observations such as Robotouille.
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        header = re.search(r"(?:^|\n)(Station|Item|Container)\s+([A-Za-z0-9_]+):", block)
        name = ""
        kind = "entity"
        if header:
            header_kind = header.group(1).lower()
            name = header.group(2)
            kind = "location" if header_kind == "station" else "container" if header_kind == "container" else "entity"
        else:
            generic_header = re.search(r"(?:^|\n)([A-Za-z0-9_]+):", block)
            if generic_header:
                name = generic_header.group(1)
        if name:
            type_match = re.search(rf"^{re.escape(name)} is (?:a|an) ([^\n]+)", block, re.MULTILINE)
            entity_type = type_match.group(1) if type_match else name
            facts.add_object(name, entity_type, kind or _entity_kind(entity_type, name))

        for match in re.finditer(r"^([A-Za-z0-9_]+) is (?:a|an) ([A-Za-z][A-Za-z ]+)$", block, re.MULTILINE):
            obj, entity_type = match.groups()
            facts.add_object(obj, entity_type, _entity_kind(entity_type, obj))

        for match in re.finditer(r"^([A-Za-z0-9_]+) is at ([A-Za-z0-9_]+)", block, re.MULTILINE):
            obj, target = match.groups()
            facts.add_object(obj)
            facts.add_object(target, kind="location")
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
            obj = match.group(1)
            facts.add_state(obj, "held")
            facts.inventory.add(obj)

        for match in re.finditer(
            r"^([A-Za-z0-9_]+) is (cooked|fully cut|cut|fried|boiling|boiled|open|closed|clean|dirty|hot|cold)\b",
            block,
            re.MULTILINE,
        ):
            obj, state_text = match.groups()
            facts.add_object(obj)
            facts.add_state(obj, state_text)

    # Generic household-style text observations such as ALFWorld.
    room_match = re.search(r"\byou are in (?:the |a |an )?([a-zA-Z0-9 _-]+?)(?:\.|,|\n|$)", low)
    if room_match:
        room = _canonical_text(room_match.group(1))
        facts.add_object(room, room, "location")
        facts.add_relation("at", "agent", room)

    for inv_match in re.finditer(r"\byou (?:are carrying|have|hold) (?:a |an |the )?([a-zA-Z0-9 _-]+?)(?:\.|,|\n|$)", low):
        item = _canonical_text(inv_match.group(1))
        if item and item not in {"nothing", "empty"}:
            facts.add_object(item)
            facts.inventory.add(item)
            facts.add_state(item, "held")

    for match in re.finditer(r"\b(?:you see|there is|there are) (.+?)(?:\.|\n|$)", low):
        phrase = match.group(1)
        for item in re.split(r",| and ", phrase):
            item = re.sub(r"\b(?:a|an|the|some)\b", " ", item).strip()
            item = re.sub(r"\bhere\b.*$", "", item).strip()
            if item:
                facts.add_object(_canonical_text(item), item, _entity_kind(item))

    for match in re.finditer(r"\b(?:on|in|inside|at) the ([a-zA-Z0-9 _-]+),? you see (.+?)(?:\.|\n|$)", low):
        location = _canonical_text(match.group(1))
        facts.add_object(location, location, "location")
        for item in re.split(r",| and ", match.group(2)):
            item = re.sub(r"\b(?:a|an|the|some)\b", " ", item).strip()
            if not item:
                continue
            obj = _canonical_text(item)
            facts.add_object(obj, item, _entity_kind(item))
            facts.add_relation("on", obj, location)

    for state in STATE_WORDS:
        for match in re.finditer(rf"\b(?:a|an|the)?\s*([a-zA-Z0-9 _-]+?)\s+is\s+{re.escape(state)}\b", low):
            obj = _canonical_text(match.group(1))
            facts.add_object(obj)
            facts.add_state(obj, state)

    return facts


def _facts_summary(facts: TextFacts, max_objects: int = 80, max_facts: int = 140) -> str:
    objects = [
        {"id": name, "type": info.get("type", ""), "kind": info.get("kind", "")}
        for name, info in sorted(facts.objects.items())
    ][:max_objects]
    relations = [{"name": rel, "args": [lhs, rhs]} for rel, lhs, rhs in sorted(facts.relations)][:max_facts]
    states = [{"object": obj, "state": state} for obj, state in sorted(facts.states)][:max_facts]
    return json.dumps(
        {
            "objects": objects,
            "relations": relations,
            "states": states,
            "inventory": sorted(facts.inventory)[:max_objects],
            "text_clauses": facts.clauses[:40],
        },
        ensure_ascii=False,
        indent=2,
    )


def _action_affordance_summary(valid_actions: Iterable[str], limit: int = 160) -> dict[str, Any]:
    actions = [str(action) for action in valid_actions or [] if str(action).strip()]
    verbs: dict[str, int] = {}
    objects: dict[str, int] = {}
    for action in actions:
        tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9]*", action.lower())
        if tokens:
            verbs[tokens[0]] = verbs.get(tokens[0], 0) + 1
        for token in tokens[1:]:
            if token in PROCESS_VERBS or token in {"from", "to", "on", "in", "with", "top", "of"}:
                continue
            objects[token] = objects.get(token, 0) + 1
    return {
        "sample_actions": actions[:limit],
        "verbs": sorted(verbs, key=lambda item: (-verbs[item], item))[:40],
        "object_terms": sorted(objects, key=lambda item: (-objects[item], item))[:80],
    }


GRAPH_COMPILER_SYSTEM_PROMPT = """You compile embodied tasks into one compact execution contract.

Use the same contract schema for every domain. Do NOT create a cooking-specific
schema, ALFWorld-specific schema, web-specific schema, or any domain-specific
fields.

Return one strict JSON object and no extra text.

Schema:
{
  "schema_version": "task_native_contract_v2",
  "domain_hypothesis": "short natural-language guess from task/observation",
  "entities": [
    {
      "id": "e1",
      "description": "object/artifact/location/resource mentioned or implied by the task",
      "type": "generic type",
      "count": 1,
      "role": "target|support|container|tool|location|resource|agent|unknown"
    }
  ],
  "obligations": [
    {
      "id": "o1",
      "kind": "existence|state|relation|location|possession|process|interaction|avoidance",
      "subject": "entity id or short description",
      "predicate": "state/relation/action/process name",
      "object": "optional entity id or description",
      "hard": true,
      "terminal": true,
      "acceptance": "what must be observable when this obligation is satisfied"
    }
  ],
  "dependencies": [
    {"before": "o1", "after": "o2", "reason": "why o2 depends on o1"}
  ],
  "negative_constraints": [
    {
      "id": "n1",
      "description": "side effects or extra changes that would violate the task",
      "scope": "optional"
    }
  ]
}

Rules:
- Represent the task as final-state obligations, not a plan and not a recipe.
- Include only contractually required end states, object ownership/count, locations,
  and ongoing processes that affect safe waiting.
- Every hard obligation is part of the completion contract. Use terminal=false
  only for transient process evidence, never to hide a required final state from
  the Finish gate.
- Use entities only when repeated targets or ownership matter.
- Use dependencies sparingly; omit them if uncertain.
- If the task text does not require an optional object/property, do not invent it.
- Use domain semantics only through the task, rules, observation, and valid actions.
- Keep the contract compact: usually 3-12 obligations, never a long checklist.
"""


GRAPH_COMPILER_USER_TEMPLATE = """Task:
{task_name}

Environment rules:
{rule}

Initial observation facts:
{facts}

Valid-action affordances:
{affordances}

Compile the task into the compact execution-contract schema.
"""


def _load_json_object(text: str) -> dict[str, Any]:
    value = json.loads(_strip_json_fence(text))
    if not isinstance(value, dict):
        raise ValueError("graph compiler did not return a JSON object")
    return value


def _normalize_graph(graph: dict[str, Any], task_name: str) -> dict[str, Any]:
    if not isinstance(graph, dict):
        graph = {}
    normalized: dict[str, Any] = {
        "schema_version": str(graph.get("schema_version") or "task_native_contract_v2"),
        "domain_hypothesis": _compact_text(graph.get("domain_hypothesis", ""), 180),
        "root_task": task_name,
        "entities": [],
        "obligations": [],
        "dependencies": [],
        "negative_constraints": [],
    }

    seen_entities: set[str] = set()
    for index, item in enumerate(graph.get("entities") or []):
        if not isinstance(item, dict):
            continue
        entity_id = _norm_id(item.get("id") or item.get("description"), "e", index + 1)
        if entity_id in seen_entities:
            entity_id = f"{entity_id}_{index + 1}"
        seen_entities.add(entity_id)
        normalized["entities"].append(
            {
                "id": entity_id,
                "description": _compact_text(item.get("description") or item.get("type") or entity_id, 140),
                "type": _compact_text(item.get("type") or item.get("description") or "", 80),
                "count": _coerce_count(item.get("count") or item.get("quantity") or 1),
                "role": _compact_text(item.get("role") or "unknown", 40),
            }
        )
        if len(normalized["entities"]) >= MAX_GRAPH_ENTITIES:
            break

    seen_obligations: set[str] = set()
    raw_obligations = graph.get("obligations") or graph.get("items") or graph.get("contract") or []
    for index, item in enumerate(raw_obligations):
        if not isinstance(item, dict):
            continue
        obligation_id = _norm_id(item.get("id") or item.get("predicate") or item.get("acceptance"), "o", index + 1)
        if obligation_id in seen_obligations:
            obligation_id = f"{obligation_id}_{index + 1}"
        seen_obligations.add(obligation_id)
        normalized["obligations"].append(
            {
                "id": obligation_id,
                "kind": _compact_text(item.get("kind") or "interaction", 40),
                "subject": _compact_text(item.get("subject") or "", 100),
                "predicate": _compact_text(item.get("predicate") or "", 80),
                "object": _compact_text(item.get("object") or "", 100),
                "hard": bool(item.get("hard", True)),
                "terminal": bool(item.get("terminal", True)),
                "acceptance": _compact_text(item.get("acceptance") or "", 220),
            }
        )
        if len(normalized["obligations"]) >= MAX_GRAPH_OBLIGATIONS:
            break

    valid_obligations = {item["id"] for item in normalized["obligations"]}
    for item in graph.get("dependencies") or []:
        if not isinstance(item, dict):
            continue
        before = _norm_id(item.get("before"), "o", 0)
        after = _norm_id(item.get("after"), "o", 0)
        if before in valid_obligations and after in valid_obligations and before != after:
            normalized["dependencies"].append(
                {"before": before, "after": after, "reason": _compact_text(item.get("reason") or "", 120)}
            )

    for index, item in enumerate(graph.get("negative_constraints") or []):
        if isinstance(item, dict):
            normalized["negative_constraints"].append(
                {
                    "id": _norm_id(item.get("id") or f"n{index + 1}", "n", index + 1),
                    "description": _compact_text(item.get("description") or "", 180),
                    "scope": _compact_text(item.get("scope") or "", 80),
                }
            )
        elif str(item).strip():
            normalized["negative_constraints"].append(
                {"id": f"n{index + 1}", "description": _compact_text(item, 180), "scope": ""}
            )

    if not normalized["obligations"]:
        normalized["obligations"].append(
            {
                "id": "o_root",
                "kind": "interaction",
                "subject": "root task",
                "predicate": "achieve",
                "object": task_name,
                "hard": True,
                "terminal": True,
                "acceptance": "The environment observation or success signal indicates that the root task is complete.",
            }
        )

    return normalized


def _fallback_graph(task_name: str) -> dict[str, Any]:
    return _normalize_graph(
        {
            "schema_version": "task_native_contract_v2",
            "domain_hypothesis": "unknown",
            "entities": [{"id": "e_root", "description": task_name, "type": "root goal", "role": "target"}],
            "obligations": [
                {
                    "id": "o_root",
                    "kind": "interaction",
                    "subject": "root task",
                    "predicate": "achieve",
                    "object": task_name,
                    "hard": True,
                    "terminal": True,
                    "acceptance": "The current environment must satisfy the task description.",
                }
            ],
        },
        task_name,
    )


def _entity_lookup(graph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item.get("id")): item for item in graph.get("entities", []) if isinstance(item, dict)}


def _resolve_entity_text(ref: object, graph: dict[str, Any]) -> str:
    if isinstance(ref, dict):
        ref = " ".join(str(v) for v in ref.values())
    ref_text = str(ref or "").strip()
    entities = _entity_lookup(graph)
    if ref_text in entities:
        entity = entities[ref_text]
        return " ".join(
            str(entity.get(key, ""))
            for key in ("id", "description", "type", "role")
            if entity.get(key)
        )
    return ref_text


def _text_has_terms(raw: str, terms: set[str], min_overlap: int = 1) -> bool:
    if not terms:
        return False
    raw_terms = _tokens(raw)
    return len(raw_terms & terms) >= min_overlap


def _nearby_terms(clauses: Iterable[str], left: set[str], right: set[str]) -> bool:
    if not left or not right:
        return False
    for clause in clauses:
        terms = _tokens(clause)
        if terms & left and terms & right:
            return True
    return False


def _object_terms_match(obj_name: str, obj_info: dict[str, str], wanted_terms: set[str]) -> bool:
    object_terms = _tokens(f"{obj_name} {obj_info.get('type', '')} {obj_info.get('kind', '')}")
    return bool(object_terms & wanted_terms)


def _is_abstract_target_entity(entity: dict[str, Any]) -> bool:
    text = " ".join(str(entity.get(key, "")) for key in ("description", "type", "role")).lower()
    return any(
        marker in text
        for marker in (
            "assembled",
            "final",
            "complete",
            "completed",
            "meal",
            "dish",
            "artifact",
            "target",
        )
    )


def _concrete_contract_terms(graph: dict[str, Any], exclude_ref: object = "") -> set[str]:
    exclude = str(exclude_ref or "").strip()
    terms: set[str] = set()
    for entity in _entity_lookup(graph).values():
        if exclude and str(entity.get("id")) == exclude:
            continue
        if _is_abstract_target_entity(entity):
            continue
        role = _canonical_text(entity.get("role"))
        if role in {"location", "agent", "tool", "resource", "unknown"}:
            continue
        terms |= _phrase_terms(entity.get("description"), entity.get("type"))
    return terms


def _required_count_for(ref: object, text_parts: Iterable[object], graph: dict[str, Any]) -> int:
    ref_text = str(ref or "").strip()
    entities = _entity_lookup(graph)
    if ref_text in entities:
        return _coerce_count(entities[ref_text].get("count"), default=1)
    for entity in entities.values():
        entity_text = " ".join(str(entity.get(key, "")) for key in ("description", "type", "role"))
        if ref_text and _tokens(ref_text) & _tokens(entity_text):
            return _coerce_count(entity.get("count"), default=1)
    return max(_count_terms(part) for part in text_parts)


def _matching_objects(subject_terms: set[str], facts: TextFacts) -> list[str]:
    if not subject_terms:
        return []
    return [
        obj
        for obj, info in facts.objects.items()
        if _object_terms_match(obj, info, subject_terms)
    ]


def _state_satisfied(subject_terms: set[str], state_terms: set[str], facts: TextFacts, required_count: int = 1) -> bool:
    if not subject_terms or not state_terms:
        return False
    matched: set[str] = set()
    for obj, state in facts.states:
        info = facts.objects.get(obj, {})
        if _object_terms_match(obj, info, subject_terms) and (_tokens(state) & state_terms):
            matched.add(obj)
    if len(matched) >= required_count:
        return True
    # Free-form observations often do not expose object ids.  Use clause-level
    # evidence only for singleton obligations, otherwise keep the count open.
    return required_count <= 1 and _nearby_terms(facts.clauses, subject_terms, state_terms)


def _relation_satisfied(
    subject_terms: set[str],
    relation_terms: set[str],
    object_terms: set[str],
    facts: TextFacts,
    required_count: int = 1,
) -> bool:
    if not subject_terms:
        return False
    relation_terms = relation_terms or {"at", "on", "in", "inside", "with"}
    matched: set[str] = set()
    for relation, lhs, rhs in facts.relations:
        lhs_info = facts.objects.get(lhs, {})
        rhs_info = facts.objects.get(rhs, {})
        lhs_ok = _object_terms_match(lhs, lhs_info, subject_terms)
        rhs_ok = not object_terms or _object_terms_match(rhs, rhs_info, object_terms)
        relation_ok = bool(_tokens(relation) & relation_terms) or relation in {"at", "on", "in"}
        if lhs_ok and rhs_ok and relation_ok:
            matched.add(lhs)
    if len(matched) >= required_count:
        return True
    if object_terms:
        return required_count <= 1 and _nearby_terms(facts.clauses, subject_terms, object_terms)
    return False


def _abstract_location_proxy_satisfied(
    obligation: dict[str, Any],
    graph: dict[str, Any],
    facts: TextFacts,
    satisfied_ids: set[str],
    current_id: str,
) -> bool:
    kind = _canonical_text(obligation.get("kind"))
    if kind != "location":
        return False

    subject_ref = str(obligation.get("subject") or "").strip()
    entity = _entity_lookup(graph).get(subject_ref)
    if not entity or not _is_abstract_target_entity(entity):
        return False

    # Only use a component as a proxy for an abstract final artifact after the
    # remaining hard composition obligations are already grounded.
    for other in graph.get("obligations", []) or []:
        if not isinstance(other, dict):
            continue
        other_id = str(other.get("id") or "")
        if other_id == current_id or not other.get("hard", True):
            continue
        other_kind = _canonical_text(other.get("kind"))
        if other_kind in {"avoidance", "location"}:
            continue
        if other_id not in satisfied_ids:
            return False

    object_text = _resolve_entity_text(obligation.get("object"), graph)
    location_terms = _phrase_terms(object_text, obligation.get("acceptance"))
    component_terms = _concrete_contract_terms(graph, exclude_ref=subject_ref)
    if not component_terms or not location_terms:
        return False

    for relation, lhs, rhs in facts.relations:
        if relation not in {"at", "on", "in"}:
            continue
        lhs_info = facts.objects.get(lhs, {})
        rhs_info = facts.objects.get(rhs, {})
        if _object_terms_match(lhs, lhs_info, component_terms) and _object_terms_match(rhs, rhs_info, location_terms):
            return True
    return False


def _obligation_status(obligation: dict[str, Any], graph: dict[str, Any], facts: TextFacts) -> tuple[str, str]:
    kind = _canonical_text(obligation.get("kind"))
    predicate = _canonical_text(obligation.get("predicate"))
    subject_text = _resolve_entity_text(obligation.get("subject"), graph)
    object_text = _resolve_entity_text(obligation.get("object"), graph)
    acceptance = obligation.get("acceptance", "")

    subject_terms = _phrase_terms(subject_text)
    object_terms = _phrase_terms(object_text)
    predicate_terms = _phrase_terms(predicate)
    acceptance_terms = _phrase_terms(acceptance)
    raw = facts.raw.lower()
    required_count = _required_count_for(
        obligation.get("subject"),
        (subject_text, object_text, predicate, acceptance),
        graph,
    )

    if kind == "avoidance":
        # Avoidance constraints are shown to the LLM but are not treated as
        # satisfied-by-default evidence for root completion.
        return "not_violated", "avoidance constraints require planner discipline"

    if kind == "existence":
        matching = _matching_objects(subject_terms | object_terms, facts)
        if len(matching) >= required_count:
            return "satisfied", "matching entity is visible in observation"
        if required_count <= 1 and _text_has_terms(raw, subject_terms | object_terms):
            return "satisfied", "matching entity is mentioned in observation"
        return "missing", f"required entity count is not grounded ({len(matching)}/{required_count})"

    if kind in {"state", "process"}:
        state_terms = predicate_terms | (acceptance_terms & STATE_WORDS)
        if _state_satisfied(subject_terms, state_terms, facts, required_count=required_count):
            return "satisfied", "required state is grounded in observation"
        progressive = {f"{term}ing" for term in state_terms} | {"pending", "waiting", "processing"}
        if _nearby_terms(facts.clauses, subject_terms, progressive):
            return "pending", "state-changing process appears in progress"
        return "missing", f"required state is not yet grounded ({required_count} needed)"

    if kind in {"relation", "location"}:
        relation_terms = predicate_terms or {"at", "on", "in"}
        relation_object_terms = object_terms or (acceptance_terms - subject_terms - predicate_terms)
        if _relation_satisfied(
            subject_terms,
            relation_terms,
            relation_object_terms,
            facts,
            required_count=required_count,
        ):
            return "satisfied", "required relation/location is grounded"
        return "missing", f"required relation/location is not grounded ({required_count} needed)"

    if kind == "possession":
        inventory_terms = _tokens(" ".join(facts.inventory))
        if subject_terms & inventory_terms or object_terms & inventory_terms:
            return "satisfied", "required object appears in inventory/held state"
        if _state_satisfied(subject_terms | object_terms, {"held", "carried"}, facts, required_count=required_count):
            return "satisfied", "required object is held"
        return "missing", "required possession is not grounded"

    if kind == "interaction":
        # Generic interaction nodes are often intermediate.  Consider them
        # satisfied only when their acceptance condition is visible.
        terms = subject_terms | object_terms | predicate_terms
        if acceptance_terms and _nearby_terms(facts.clauses, terms or acceptance_terms, acceptance_terms):
            return "satisfied", "acceptance condition appears in observation"
        if terms and _text_has_terms(raw, terms, min_overlap=min(2, len(terms))):
            return "unknown", "related terms are visible but completion is not proven"
        return "missing", "interaction effect is not grounded"

    terms = subject_terms | object_terms | predicate_terms | acceptance_terms
    if terms and _text_has_terms(raw, terms, min_overlap=min(2, len(terms))):
        return "unknown", "terms are present but obligation kind is not directly checkable"
    return "missing", "obligation is not grounded"


def _dependency_map(graph: dict[str, Any]) -> dict[str, set[str]]:
    deps: dict[str, set[str]] = {}
    for edge in graph.get("dependencies", []) or []:
        if not isinstance(edge, dict):
            continue
        before = str(edge.get("before") or "")
        after = str(edge.get("after") or "")
        if before and after:
            deps.setdefault(after, set()).add(before)
    return deps


def _graph_status(graph: dict[str, Any], obs: str) -> dict[str, Any]:
    facts = _parse_observation_to_facts(obs)
    statuses: dict[str, dict[str, str]] = {}
    for obligation in graph.get("obligations", []) or []:
        if not isinstance(obligation, dict):
            continue
        status, evidence = _obligation_status(obligation, graph, facts)
        statuses[str(obligation.get("id"))] = {"status": status, "evidence": evidence}

    initially_satisfied_ids = {
        oid for oid, item in statuses.items() if item.get("status") in {"satisfied", "not_violated"}
    }
    for obligation in graph.get("obligations", []) or []:
        if not isinstance(obligation, dict):
            continue
        oid = str(obligation.get("id") or "")
        if statuses.get(oid, {}).get("status") in {"satisfied", "not_violated"}:
            continue
        if _abstract_location_proxy_satisfied(obligation, graph, facts, initially_satisfied_ids, oid):
            statuses[oid] = {
                "status": "satisfied",
                "evidence": "abstract final artifact location is grounded through a concrete component proxy",
            }

    deps = _dependency_map(graph)
    satisfied_ids = {oid for oid, item in statuses.items() if item.get("status") in {"satisfied", "not_violated"}}
    ready: list[str] = []
    blocked: list[str] = []
    pending: list[str] = []
    missing: list[str] = []

    for obligation in graph.get("obligations", []) or []:
        oid = str(obligation.get("id") or "")
        status = statuses.get(oid, {}).get("status", "missing")
        if status in {"satisfied", "not_violated"}:
            continue
        if status == "pending":
            pending.append(oid)
            continue
        unmet = deps.get(oid, set()) - satisfied_ids
        if unmet:
            blocked.append(oid)
        else:
            ready.append(oid)
        missing.append(oid)

    hard_required = [
        item
        for item in graph.get("obligations", []) or []
        if isinstance(item, dict) and item.get("hard", True)
    ]
    root_done = bool(hard_required) and all(
        statuses.get(str(item.get("id")), {}).get("status") in {"satisfied", "not_violated"}
        for item in hard_required
    )

    hard_terminal = [
        item
        for item in graph.get("obligations", []) or []
        if isinstance(item, dict) and item.get("hard", True) and item.get("terminal", True)
    ]
    terminal_done = bool(hard_terminal) and all(
        statuses.get(str(item.get("id")), {}).get("status") in {"satisfied", "not_violated"}
        for item in hard_terminal
    )

    return {
        "facts": facts,
        "statuses": statuses,
        "ready": ready,
        "blocked": blocked,
        "pending": pending,
        "missing": missing,
        "root_done": root_done,
        "terminal_done": terminal_done,
    }


class TaskGraphRuntime:
    def __init__(self, cfg: dict[str, Any], log_dir: str, cur_time: str, root_task: str):
        self.cfg = cfg or {}
        self.log_dir = log_dir
        self.cur_time = cur_time
        self.root_task = root_task
        self.graph: dict[str, Any] = _fallback_graph(root_task)
        self.graph_errors: list[str] = []
        self.usage_history: list[dict[str, Any]] = []
        self.completion_blocks = 0
        self.action_blocks = 0
        self.finish_gate_exhausted = False
        self.max_completion_blocks = int(
            self.cfg.get("graph_completion_max_blocks")
            or self.cfg.get("max_goal_verifier_blocks")
            or DEFAULT_MAX_COMPLETION_BLOCKS
        )
        self.max_action_blocks = int(self.cfg.get("contract_action_max_blocks") or DEFAULT_MAX_ACTION_BLOCKS)
        self.max_think_chars = int(self.cfg.get("max_think_chars") or 900)
        self.max_subtasks = int(self.cfg.get("max_subtasks") or 0)
        self.events_path = os.path.join(log_dir, f"recap_pro_events_{cur_time}.jsonl")
        self.summary_path = os.path.join(log_dir, f"recap_pro_summary_{cur_time}.json")
        self.counters = {
            "graph_compile_success": 0,
            "graph_compile_failure": 0,
            "graph_context_injections": 0,
            "graph_completion_check_count": 0,
            "graph_completion_block_count": 0,
            "graph_completion_pass_count": 0,
            "graph_completion_unresolved_count": 0,
            "contract_action_block_count": 0,
            "action_repair_success_count": 0,
            "invalid_action_count": 0,
            "parse_error_count": 0,
            "api_error_count": 0,
        }

    def _log_event(self, event_type: str, **payload: Any) -> None:
        item = {"timestamp": time.time(), "event_type": event_type, **payload}
        with open(self.events_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    def induce_graph(
        self,
        task_name: str,
        init_obs: str,
        rule: str,
        valid_actions: List[str],
        model_name=None,
        api_config=None,
        context_token_limit=None,
    ) -> None:
        facts = _parse_observation_to_facts(init_obs)
        affordances = _action_affordance_summary(valid_actions, limit=80)
        user_prompt = GRAPH_COMPILER_USER_TEMPLATE.format(
            task_name=task_name,
            rule=_compact_text(rule, 2800),
            facts=_facts_summary(facts, max_objects=45, max_facts=70),
            affordances=json.dumps(affordances, ensure_ascii=False, indent=2),
        )
        try:
            compiler = ChatGPTWithMemory(
                fixed_prompt={"role": "system", "content": GRAPH_COMPILER_SYSTEM_PROMPT},
                ctx_len=8,
                model_name=model_name,
                temperature=0.0,
                api_config=api_config,
                context_token_limit=context_token_limit,
            )
            response = compiler.invoke(user_prompt)
            self.usage_history.extend(compiler.usage_history)
            self.graph = _normalize_graph(_load_json_object(response), task_name)
            self.counters["graph_compile_success"] += 1
            self._log_event("graph_compiled", graph=self.graph)
        except Exception as exc:
            self.graph = _fallback_graph(task_name)
            self.graph_errors.append(str(exc))
            self.counters["graph_compile_failure"] += 1
            self._log_event("graph_compile_failed", error=str(exc), graph=self.graph)

    def _obligation_by_id(self, obligation_id: str) -> dict[str, Any]:
        for item in self.graph.get("obligations", []) or []:
            if isinstance(item, dict) and str(item.get("id")) == obligation_id:
                return item
        return {"id": obligation_id}

    def _format_obligations(self, ids: list[str], status: dict[str, Any], limit: int = 12) -> str:
        lines = []
        for obligation_id in ids[:limit]:
            obligation = self._obligation_by_id(obligation_id)
            status_item = status["statuses"].get(obligation_id, {})
            lines.append(
                "- {id} [{state}]: {kind} {subject} {predicate} {object}; acceptance={acceptance}; evidence={evidence}".format(
                    id=obligation_id,
                    state=status_item.get("status", "missing"),
                    kind=obligation.get("kind", ""),
                    subject=obligation.get("subject", ""),
                    predicate=obligation.get("predicate", ""),
                    object=obligation.get("object", ""),
                    acceptance=_compact_text(obligation.get("acceptance", ""), 120),
                    evidence=status_item.get("evidence", ""),
                )
            )
        return "\n".join(lines) if lines else "- none"

    def format_graph_context(self, task_name: str, obs: str, valid_actions: List[str]) -> str:
        status = _graph_status(self.graph, obs)
        active_ids = []
        active_ids.extend(status["pending"][:2])
        active_ids.extend(status["ready"][:MAX_CONTEXT_OBLIGATIONS])
        active_ids = active_ids[:MAX_CONTEXT_OBLIGATIONS]
        self.counters["graph_context_injections"] += 1
        return f"""CONTRACT HINT
Root task: {self.root_task}
Current recursive task: {task_name}

Use this only as an external verifier for ReCAP's recursive decomposition:
- choose concrete subtasks from the current observation and exact valid actions;
- do not treat contract items as a step-by-step plan;
- keep required count/ownership/location constraints in mind;
- return an empty subtasks list only when all hard contract obligations are grounded.

Active unmet contract items:
{self._format_obligations(active_ids, status, limit=MAX_CONTEXT_OBLIGATIONS)}

Root Finish gate currently satisfied: {status["root_done"]}
END CONTRACT HINT
"""

    def _process_terms(self) -> set[str]:
        terms = {"pending", "processing", "waiting", "ready"}
        for obligation in self.graph.get("obligations", []) or []:
            if not isinstance(obligation, dict):
                continue
            kind = _canonical_text(obligation.get("kind"))
            if kind not in {"process", "state"}:
                continue
            base_terms = _phrase_terms(
                obligation.get("predicate"),
                obligation.get("acceptance"),
            )
            terms |= {term for term in base_terms if term.endswith("ing")}
            terms |= {f"{term}ing" for term in base_terms if not term.endswith("ing")}
        return {term for term in terms if len(term) > 2}

    def _candidate_actions_for_obligations(
        self,
        status: dict[str, Any],
        valid_actions: List[str],
        limit: int = 12,
    ) -> list[str]:
        active_ids = (status.get("pending") or []) + (status.get("ready") or [])
        candidates: list[str] = []
        seen: set[str] = set()
        for obligation_id in active_ids[:16]:
            obligation = self._obligation_by_id(obligation_id)
            obligation_terms = _phrase_terms(
                _resolve_entity_text(obligation.get("subject"), self.graph),
                obligation.get("predicate"),
                _resolve_entity_text(obligation.get("object"), self.graph),
                obligation.get("acceptance"),
            )
            if not obligation_terms:
                continue
            for action in valid_actions or []:
                action_text = str(action)
                if action_text.lower() in {"do nothing", "wait"}:
                    continue
                action_terms = set(_action_tokens(action_text))
                if len(action_terms & obligation_terms) >= min(2, len(obligation_terms)):
                    if action_text not in seen:
                        seen.add(action_text)
                        candidates.append(action_text)
                    if len(candidates) >= limit:
                        return candidates
        return candidates

    def root_completion_feedback(self, response: dict[str, Any], obs: str, valid_actions: List[str]) -> str:
        if response.get("subtasks"):
            return ""
        self.counters["graph_completion_check_count"] += 1
        status = _graph_status(self.graph, obs)
        if status["root_done"]:
            self.counters["graph_completion_pass_count"] += 1
            self._log_event("completion_pass", status={k: v for k, v in status.items() if k != "facts"})
            return ""
        if self.completion_blocks >= self.max_completion_blocks:
            self.finish_gate_exhausted = True
            self.counters["graph_completion_unresolved_count"] += 1
            self._log_event(
                "completion_unresolved_after_limit",
                blocks=self.completion_blocks,
                status={k: v for k, v in status.items() if k != "facts"},
            )
            return ""
        self.completion_blocks += 1
        self.counters["graph_completion_block_count"] += 1
        valid_actions_str = "\n".join(str(action) for action in valid_actions[:180])
        self._log_event(
            "completion_blocked",
            block_count=self.completion_blocks,
            status={k: v for k, v in status.items() if k != "facts"},
        )
        return f"""The root Finish gate is not satisfied by grounded contract evidence.
Returning an empty subtasks list now would end the episode prematurely.

Root task:
{self.root_task}

Your previous think:
{response.get("think", "")}

Active unmet contract items:
{self._format_obligations((status["pending"] + status["ready"])[:16], status, limit=16)}

Blocked contract items:
{self._format_obligations(status["blocked"], status, limit=8)}

Current observation:
{_compact_text(obs, 5000)}

Valid actions:
{valid_actions_str}

This is Finish-gate block #{self.completion_blocks}/{self.max_completion_blocks}.
Continue normal ReCAP decomposition from the current observation.
Prefer one exact valid action when the next move is clear.
Do not return an empty subtasks list unless all hard contract obligations are grounded in observation.
"""

    def repair_action(self, action: str, valid_actions: List[str]) -> str | None:
        repaired = _repair_action_by_valid_set(action, valid_actions)
        if repaired and repaired != action:
            self.counters["action_repair_success_count"] += 1
            self._log_event("action_repaired", action=action, repaired_action=repaired)
        return repaired

    def action_guard_feedback(self, action: str, obs: str, valid_actions: List[str]) -> str:
        action_text = str(action or "").strip().lower()
        if action_text not in {"do nothing", "wait"}:
            return ""
        if self.action_blocks >= self.max_action_blocks:
            return ""
        status = _graph_status(self.graph, obs)
        raw = str(obs or "").lower()
        process_terms = self._process_terms()
        process_evidence = bool(status["pending"]) or any(term in raw for term in process_terms) or any(
            phrase in raw for phrase in ("in progress", "not ready", "will be ready")
        )
        candidate_actions = self._candidate_actions_for_obligations(status, valid_actions, limit=12)
        if process_evidence or status["root_done"] or not candidate_actions:
            return ""
        self.action_blocks += 1
        self.counters["contract_action_block_count"] += 1
        valid_actions_str = "\n".join(str(item) for item in valid_actions[:120])
        candidate_actions_str = "\n".join(candidate_actions)
        self._log_event(
            "action_guard_blocked",
            action=action,
            candidate_actions=candidate_actions,
            status={k: v for k, v in status.items() if k != "facts"},
        )
        return f"""CONTRACT ACTION GUARD
The proposed action `{action}` is a waiting/no-op action, but there are concrete valid actions that appear to advance unmet contract evidence.

Root task:
{self.root_task}

Active unmet contract items:
{self._format_obligations((status["pending"] + status["ready"])[:10], status, limit=10)}

Current observation:
{_compact_text(obs, 3600)}

Concrete valid actions that match unmet obligations:
{candidate_actions_str}

Valid actions:
{valid_actions_str}

Choose a concrete remaining subtask or one exact valid action copied from the list.
Only wait when no concrete valid action can currently advance an unmet obligation, or when the observation shows a process is actually in progress.
"""

    def on_invalid_action(self, action: str, valid_actions: List[str], obs: str) -> None:
        self.counters["invalid_action_count"] += 1
        self._log_event("invalid_action", action=action, valid_actions=valid_actions[:80], obs=_compact_text(obs, 2000))

    def on_parse_error(self, response: object, error: Exception) -> None:
        self.counters["parse_error_count"] += 1
        self._log_event("parse_error", response=_compact_text(response, 2000), error=str(error))

    def on_api_error(self, error: Exception) -> None:
        self.counters["api_error_count"] += 1
        self._log_event("api_error", error_type=type(error).__name__, error=str(error))

    def on_episode_end(self, root: Node | None, outcome: str, steps: int, usage_history: list[dict[str, Any]]) -> None:
        total_prompt = sum((item.get("prompt_tokens") or 0) for item in usage_history if isinstance(item, dict))
        total_completion = sum((item.get("completion_tokens") or 0) for item in usage_history if isinstance(item, dict))
        total_tokens = sum((item.get("total_tokens") or 0) for item in usage_history if isinstance(item, dict))
        summary = {
            "timestamp": time.time(),
            "method": "recap_pro",
            "root_task": root.task_name if root else self.root_task,
            "outcome": outcome,
            "steps": steps,
            "graph_schema": self.graph.get("schema_version", ""),
            "graph_domain_hypothesis": self.graph.get("domain_hypothesis", ""),
            "graph_entity_count": len(self.graph.get("entities", []) or []),
            "graph_obligation_count": len(self.graph.get("obligations", []) or []),
            "graph_dependency_count": len(self.graph.get("dependencies", []) or []),
            "graph_errors": self.graph_errors[:6],
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "total_tokens": total_tokens,
            **self.counters,
        }
        with open(self.summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        self._log_event("episode_end", **summary)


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
    del memory_bank, root_memories  # ReCAP-Pro does not use cross-episode memory.

    cur_time = time.strftime("%Y%m%d_%H%M%S")
    matrix_log_root = os.getenv("RECAP_MATRIX_LOG_DIR")
    log_dir_name = f"logs_recap_pro_ctx_{ctx_len}"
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
    runtime = TaskGraphRuntime(memory_cfg or {}, log_dir, cur_time, task_name)
    runtime.induce_graph(
        task_name,
        init_obs,
        rule,
        valid_actions,
        model_name=model_name,
        api_config=api_config,
        context_token_limit=context_token_limit,
    )
    llm.usage_history = list(runtime.usage_history) + llm.usage_history

    def with_contract_context(base_prompt: str, current_task: str) -> str:
        context = runtime.format_graph_context(current_task, cur_obs, valid_actions)
        return f"{context}\n{base_prompt}" if context else base_prompt

    prompt = prompt_obj.generate_init_prompt(
        task_name=task_name,
        init_obs=init_obs,
        rule=rule,
        system_prompt=system_prompt,
        memory_context=runtime.format_graph_context(task_name, init_obs, valid_actions),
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
    api_errors = 0
    max_api_errors = int((api_config or {}).get("max_episode_api_errors", 5))
    outcome = "agent_finished"

    while node_ptr:
        try:
            invoke_cnt += 1
            if invoke_cnt % 10 == 0:
                rule_str = f"""Since we have gone through many rounds of dialogue, here is a reminder of the environment rules:

{rule}

END OF RULE

"""
                prompt = rule_str + prompt
            if need_call:
                llm.truncated_chat_history = _sanitize_chat_history(llm.truncated_chat_history)
                response = llm.invoke(prompt)
            api_errors = 0
            need_call = True
            response = json.loads(_strip_json_fence(response))
            response = _coerce_response_schema(response, runtime.max_think_chars, runtime.max_subtasks)
            json_parse_errors = 0

            if node_ptr.parent is None and not response["subtasks"]:
                feedback_prompt = runtime.root_completion_feedback(response, cur_obs, valid_actions)
                if runtime.finish_gate_exhausted:
                    save_tree_to_json(root, log_tree_json_file_path)
                    llm.save_history_to_json(log_history_json_file_path)
                    llm.save_cost_to_json(log_cost_json_file_path)
                    outcome = "contract_unresolved"
                    runtime.on_episode_end(root, outcome, invoke_cnt, llm.usage_history)
                    print("Contract finish gate remained unresolved after the retry limit; ending episode.")
                    return "CONTRACT_UNRESOLVED"
                if feedback_prompt:
                    prompt = feedback_prompt
                    continue

            node_ptr.set_info(response)
            node_ptr.set_obs(cur_obs)
            print(json.dumps(response, indent=4, ensure_ascii=False))

            if during_down and len(response["subtasks"]) == 1:
                action = response["subtasks"][0]
                repaired_action = runtime.repair_action(action, valid_actions)
                if repaired_action:
                    action = repaired_action
                    response["subtasks"][0] = repaired_action
                if check_valid_action(action, valid_actions):
                    guarded_prompt = runtime.action_guard_feedback(action, cur_obs, valid_actions)
                    if guarded_prompt:
                        prompt = guarded_prompt
                        continue
                    save_tree_to_json(root, log_tree_json_file_path)
                    llm.save_history_to_json(log_history_json_file_path)
                    llm.save_cost_to_json(log_cost_json_file_path)
                    feedback = yield action
                    cur_obs, valid_actions, episode_feedback = _unpack_env_feedback(feedback)
                    done_node = node_ptr
                    done_task_name = done_node.task_name
                    if episode_feedback.get("episode_terminal"):
                        outcome = "environment_success" if episode_feedback.get("done") else "environment_failure"
                        episode_steps = episode_feedback.get("steps") or invoke_cnt
                        runtime.on_episode_end(root, outcome, episode_steps, llm.usage_history)
                        return "ENVIRONMENT_DONE" if episode_feedback.get("done") else "ENVIRONMENT_STOPPED"

                    during_down = False
                    node_ptr = node_ptr.parent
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
                    prompt = with_contract_context(prompt, node_ptr.task_name)
                else:
                    runtime.on_invalid_action(action, valid_actions, cur_obs)
                    if node_ptr.parent:
                        node_ptr = node_ptr.parent
                    during_down = False
                    valid_actions_str = "\n".join(str(item) for item in valid_actions[:180])
                    prompt = prompt_obj.generate_leaf_up_fail_prompt(
                        obs=cur_obs,
                        fail_task_name=action,
                        previous_stage_task_name=node_ptr.task_name,
                        previous_stage_think=node_ptr.get_latest_info()["think"],
                        remaining_subtask=node_ptr.get_latest_info()["subtasks"],
                        memory_context=runtime.format_graph_context(node_ptr.task_name, cur_obs, valid_actions),
                    )
                    prompt += f"""

Exact valid actions now:
{valid_actions_str}

Your next executable leaf action, if any, must be copied exactly from this valid-action list.
If no listed action directly achieves the failed subtask, return higher-level subtasks that first make one listed action possible.
"""
                    print("Fail to execute action:", action, "Valid actions:", valid_actions)

            elif not response["subtasks"]:
                if node_ptr.parent is None:
                    break
                during_down = False
                done_node = node_ptr
                done_task_name = done_node.task_name
                node_ptr = node_ptr.parent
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
                prompt = with_contract_context(prompt, node_ptr.task_name)
            else:
                child = Node(task_name=response["subtasks"][0], parent=node_ptr)
                node_ptr.add_child(child)
                node_ptr = child
                during_down = True
                prompt = prompt_obj.generate_down_prompt(
                    task_name=response["subtasks"][0],
                    memory_context=runtime.format_graph_context(response["subtasks"][0], cur_obs, valid_actions),
                )
                direct_action = runtime.repair_action(child.task_name, valid_actions)
                if direct_action and check_valid_action(direct_action, valid_actions):
                    child.task_name = direct_action
                    need_call = False
                    msg = f"The task {direct_action} is directly executable. I will call it directly."
                    print(msg)
                    response = json.dumps({"think": msg, "subtasks": [direct_action]}, ensure_ascii=False)
                    llm.truncated_chat_history.append({"role": "user", "content": prompt})
                llm.truncated_chat_history.append({"role": "assistant", "content": response})

        except Exception as exc:
            if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
                api_errors += 1
                runtime.on_api_error(exc)
                if api_errors >= max_api_errors:
                    save_tree_to_json(root, log_tree_json_file_path)
                    llm.save_history_to_json(log_history_json_file_path)
                    llm.save_cost_to_json(log_cost_json_file_path)
                    outcome = "api_error"
                    runtime.on_episode_end(root, outcome, invoke_cnt, llm.usage_history)
                    print(f"API error limit reached ({api_errors}/{max_api_errors}); ending episode.")
                    return "API_ERROR"
                prompt = f"""The previous LLM call failed with a transient API error: {exc}

Retry the current recursive task using the same JSON schema.
Current task: {node_ptr.task_name}
Current observation:
{_compact_text(cur_obs, 3600)}
"""
                need_call = True
            elif isinstance(exc, (json.JSONDecodeError, ValueError)):
                json_parse_errors += 1
                runtime.on_parse_error(response, exc)
                if json_parse_errors >= max_json_parse_errors:
                    save_tree_to_json(root, log_tree_json_file_path)
                    llm.save_history_to_json(log_history_json_file_path)
                    llm.save_cost_to_json(log_cost_json_file_path)
                    outcome = "json_parse_error"
                    runtime.on_episode_end(root, outcome, invoke_cnt, llm.usage_history)
                    print(f"JSON parse error limit reached ({json_parse_errors}/{max_json_parse_errors}); ending episode.")
                    return "JSON_PARSE_ERROR"
                prompt = _response_repair_prompt(response, exc)
                need_call = True
            else:
                llm.truncated_chat_history.append({"role": "user", "content": f"An error occurred: {exc}. Please retry."})
            print("Error:", exc)

    save_tree_to_json(root, log_tree_json_file_path)
    llm.save_history_to_json(log_history_json_file_path)
    llm.save_cost_to_json(log_cost_json_file_path)
    runtime.on_episode_end(root, outcome, invoke_cnt, llm.usage_history)
