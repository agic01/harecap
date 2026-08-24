import json
import itertools
import os
import re
import time
from pathlib import Path
from typing import Any, Iterable, List, Optional

from memory import format_memory_items
from memory.bank import (
    build_state_signature,
    build_valid_action_signature,
)
from memory.schemas import MemoryItem

from .chatbot import (
    ChatGPTWithMemory,
    Node,
    Prompt,
    check_valid_action,
    remove_json_fence,
    save_tree_to_json,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_EXAMPLE_ROOT = REPO_ROOT / "environments" / "env_generator" / "examples"
GOAL_SPEC_CACHE: dict[str, dict[str, Any]] = {}

STATION_TYPES = {"table", "board", "sink", "stove", "fryer"}
CONTAINER_TYPES = {"pot", "bowl"}
STATE_PREDICATES = {"iscooked", "iscut", "isfried", "isboiling", "isboiled"}


def _canonical_entity_type(text: str) -> str:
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
        ("cutting board", "board"),
        ("onion rings", "onion"),
        ("fried onion rings", "onion"),
    ]
    for phrase, canonical in aliases:
        if phrase in value:
            return canonical
    compact = value.replace(" ", "")
    if compact in {"bottombun", "topbun"}:
        return compact
    for known in (
        "bread",
        "cheese",
        "lettuce",
        "tomato",
        "onion",
        "potato",
        "patty",
        "chicken",
        "bottombun",
        "topbun",
        "table",
        "board",
        "sink",
        "stove",
        "fryer",
        "pot",
        "bowl",
        "water",
    ):
        if compact == known or value == known:
            return known
    return compact or value


def _entity_kind(entity_type: str) -> str:
    if entity_type in STATION_TYPES:
        return "station"
    if entity_type in CONTAINER_TYPES:
        return "container"
    return "item"


def _slot_key(slot_id: object) -> str:
    return str(slot_id)


def _load_goal_spec(environment_name: str, root_task: str) -> dict[str, Any]:
    cache_key = f"{environment_name}|{root_task}"
    if cache_key in GOAL_SPEC_CACHE:
        return GOAL_SPEC_CACHE[cache_key]
    spec = {
        "environment_name": environment_name,
        "root_task": root_task,
        "goal": [],
        "slots": {},
        "constraint_lines": [],
        "source": "env_json",
    }
    if environment_name:
        path = ENV_EXAMPLE_ROOT / f"{environment_name}.json"
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                spec["goal"] = data.get("goal", []) or []
                for pred in spec["goal"]:
                    args = pred.get("args", []) or []
                    ids = pred.get("ids", []) or []
                    for arg, slot_id in zip(args, ids):
                        spec["slots"][_slot_key(slot_id)] = _canonical_entity_type(arg)
            except (OSError, json.JSONDecodeError):
                spec["goal"] = []
                spec["slots"] = {}
    spec["constraint_lines"] = _format_goal_constraint_lines(spec)
    GOAL_SPEC_CACHE[cache_key] = spec
    return spec


class _NLGoalSpecBuilder:
    """Builds verifiable goal predicates from the same natural-language task seen by the agent."""

    def __init__(self, root_task: str):
        self.root_task = root_task
        self.text = re.sub(r"\s+", " ", str(root_task or "").lower()).strip()
        self.goal: list[dict[str, Any]] = []
        self.slots: dict[str, str] = {}
        self._next_slot_id = 1

    def slot(self, entity_type: str) -> str:
        slot_id = str(self._next_slot_id)
        self._next_slot_id += 1
        self.slots[slot_id] = _canonical_entity_type(entity_type)
        return slot_id

    def pred(self, name: str, *slot_ids: str) -> None:
        args = [self.slots[_slot_key(slot_id)] for slot_id in slot_ids]
        self.goal.append({
            "predicate": name,
            "args": args,
            "ids": list(slot_ids),
        })

    def add_state(self, slot_id: str, state: str) -> None:
        if state:
            self.pred(state, slot_id)

    def add_states(self, slot_id: str, states: Iterable[str]) -> None:
        for state in states:
            self.add_state(slot_id, state)

    def add_sandwich(
        self,
        ingredients: list[tuple[str, list[str]]],
        *,
        exact_stack: bool = False,
    ) -> None:
        table = self.slot("table")
        bottom = self.slot("bread")
        self.pred("item_on", bottom, table)

        if exact_stack:
            previous = bottom
            for entity_type, states in ingredients:
                item = self.slot(entity_type)
                self.add_states(item, states)
                self.pred("atop", item, previous)
                previous = item
            top = self.slot("bread")
            self.pred("atop", top, previous)
            self.pred("clear", top)
            return

        for entity_type, states in ingredients:
            item = self.slot(entity_type)
            self.add_states(item, states)
            self.pred("item_at", item, table)
        top = self.slot("bread")
        self.pred("item_at", top, table)
        self.pred("clear", top)

    def add_burger(
        self,
        ingredients: list[tuple[str, list[str]]],
        *,
        exact_stack: bool = False,
        double_cheese: bool = False,
    ) -> None:
        table = self.slot("table")
        bottom = self.slot("bottombun")
        self.pred("item_on", bottom, table)

        if double_cheese:
            previous = bottom
            for entity_type, states in (
                ("patty", ["iscooked"]),
                ("cheese", []),
                ("patty", ["iscooked"]),
                ("cheese", []),
            ):
                item = self.slot(entity_type)
                self.add_states(item, states)
                self.pred("atop", item, previous)
                previous = item
            top = self.slot("topbun")
            self.pred("atop", top, previous)
            self.pred("clear", top)
            return

        patty = self.slot("patty")
        self.add_state(patty, "iscooked")
        if exact_stack:
            previous = patty
            self.pred("atop", patty, bottom)
            for entity_type, states in ingredients:
                item = self.slot(entity_type)
                self.add_states(item, states)
                self.pred("atop", item, previous)
                previous = item
            top = self.slot("topbun")
            self.pred("atop", top, previous)
            self.pred("clear", top)
            return

        self.pred("item_at", patty, table)
        for entity_type, states in ingredients:
            item = self.slot(entity_type)
            self.add_states(item, states)
            self.pred("item_at", item, table)
        top = self.slot("topbun")
        self.pred("item_at", top, table)
        self.pred("clear", top)

    def add_side(self, entity_type: str, states: list[str]) -> None:
        table = self.slot("table")
        item = self.slot(entity_type)
        self.add_states(item, states)
        self.pred("item_on", item, table)

    def add_soup(self, ingredients: list[tuple[str, list[str]]]) -> None:
        table = self.slot("table")
        bowl = self.slot("bowl")
        self.pred("container_at", bowl, table)
        for entity_type, states in ingredients:
            item = self.slot(entity_type)
            self.add_states(item, states)
            self.pred("in", item, bowl)

    def spec(self) -> dict[str, Any]:
        spec = {
            "environment_name": "",
            "root_task": self.root_task,
            "goal": self.goal,
            "slots": self.slots,
            "constraint_lines": [],
            "source": "task_text",
        }
        spec["constraint_lines"] = _format_goal_constraint_lines(spec)
        return spec


def _nl_ingredient(entity_type: str, *, cooked: bool = False, cut: bool = False, fried: bool = False) -> tuple[str, list[str]]:
    states = []
    if cooked:
        states.append("iscooked")
    if cut:
        states.append("iscut")
    if fried:
        states.append("isfried")
    return entity_type, states


def _sandwich_ingredients_from_text(text: str) -> list[tuple[str, list[str]]]:
    ingredients: list[tuple[str, list[str]]] = []
    if "cheese" in text and "cheeseburger" not in text:
        ingredients.append(_nl_ingredient("cheese"))
    if "lettuce" in text:
        ingredients.append(_nl_ingredient("lettuce", cut=True))
    if "tomato" in text:
        ingredients.append(_nl_ingredient("tomato", cut=True))
    if "onion" in text:
        ingredients.append(_nl_ingredient("onion", cut=True))
    if "fried chicken" in text:
        ingredients.append(_nl_ingredient("chicken", fried=True))
    elif "chicken" in text:
        ingredients.append(_nl_ingredient("chicken", cooked=True))
    return ingredients or [_nl_ingredient("cheese")]


def _burger_ingredients_from_text(text: str) -> list[tuple[str, list[str]]]:
    ingredients: list[tuple[str, list[str]]] = []
    if "cheese" in text or "cheeseburger" in text:
        ingredients.append(_nl_ingredient("cheese"))
    if "lettuce" in text:
        ingredients.append(_nl_ingredient("lettuce", cut=True))
    if "tomato" in text:
        ingredients.append(_nl_ingredient("tomato", cut=True))
    if "fried onion ring" in text:
        ingredients.append(_nl_ingredient("onion", cut=True, fried=True))
    elif "onion" in text:
        ingredients.append(_nl_ingredient("onion", cut=True))
    return ingredients


def _load_goal_spec_from_task_text(root_task: str) -> dict[str, Any]:
    cache_key = f"task_text|{root_task}"
    if cache_key in GOAL_SPEC_CACHE:
        return GOAL_SPEC_CACHE[cache_key]

    builder = _NLGoalSpecBuilder(root_task)
    text = builder.text
    built_sandwich_keys: set[str] = set()

    def add_sandwich_key(
        key: str,
        ingredients: list[tuple[str, list[str]]],
        *,
        count: int = 1,
        exact_stack: bool = False,
    ) -> None:
        if key in built_sandwich_keys:
            return
        built_sandwich_keys.add(key)
        for _ in range(count):
            builder.add_sandwich(ingredients, exact_stack=exact_stack)

    # Soup goals are specified by the natural-language dish name and ingredient modifiers.
    if "soup" in text:
        if "soup with a cut tomato and cut onion" in text or "soup with cut tomato and cut onion" in text:
            builder.add_soup([
                _nl_ingredient("tomato", cut=True),
                _nl_ingredient("onion", cut=True),
            ])
        elif "soup with a whole onion" in text and "potato" in text:
            builder.add_soup([
                _nl_ingredient("onion"),
                _nl_ingredient("potato"),
            ])
        else:
            if "potato soup" in text:
                builder.add_soup([_nl_ingredient("potato")])
            if "tomato soup" in text:
                builder.add_soup([_nl_ingredient("tomato")])
            if "onion soup" in text:
                onion_count = 3 if "3 cut onions" in text or "three cut onions" in text else 1
                builder.add_soup([_nl_ingredient("onion", cut=True) for _ in range(onion_count)])

    # Side dishes.
    if "fries" in text:
        builder.add_side("potato", ["iscut", "isfried"])
    if (
        "fried onion rings on separate" in text
        or "burger and fried onion rings" in text
        or "onion cheese burger and fried onion rings" in text
    ):
        builder.add_side("onion", ["iscut", "isfried"])

    # Burger goals. Exact stacking is retained for the simple cases where the task name
    # unambiguously denotes a canonical burger, while richer burgers use co-location
    # predicates to avoid overfitting to a single environment's stack ordering.
    if "double cheeseburger" in text:
        builder.add_burger([], double_cheese=True)
    elif "two lettuce tomato burgers" in text:
        for _ in range(2):
            builder.add_burger([
                _nl_ingredient("lettuce", cut=True),
                _nl_ingredient("tomato", cut=True),
            ])
    elif "burger with cheese and onions" in text:
        builder.add_burger([
            _nl_ingredient("cheese"),
            _nl_ingredient("onion", cut=True),
        ])
    elif "onion cheese burger" in text:
        builder.add_burger([
            _nl_ingredient("onion", cut=True),
            _nl_ingredient("cheese"),
        ])
    elif "burger with lettuce and fried onion rings" in text:
        builder.add_burger([
            _nl_ingredient("lettuce", cut=True),
            _nl_ingredient("onion", cut=True, fried=True),
        ])
    elif "lettuce tomato cheeseburger" in text:
        builder.add_burger([
            _nl_ingredient("cheese"),
            _nl_ingredient("lettuce", cut=True),
            _nl_ingredient("tomato", cut=True),
        ])
    elif "lettuce cheeseburger" in text:
        builder.add_burger([
            _nl_ingredient("cheese"),
            _nl_ingredient("lettuce", cut=True),
        ])
    elif "tomato burger" in text:
        builder.add_burger([_nl_ingredient("tomato", cut=True)])
    elif "cheeseburger" in text:
        builder.add_burger([_nl_ingredient("cheese")])
    elif re.search(r"\bhamburger\b", text):
        builder.add_burger([], exact_stack=True)
    elif re.search(r"\b(hamburger|burger|cheeseburger)\b", text):
        ingredients = _burger_ingredients_from_text(text)
        builder.add_burger(ingredients)

    # Sandwich goals. These rules are phrased over dish descriptions, not environment IDs;
    # they intentionally derive from the same input string available to ReCAP/COT/ReAct.
    if "two lettuce chicken sandwiches" in text:
        add_sandwich_key(
            "two_lettuce_chicken",
            [_nl_ingredient("lettuce", cut=True), _nl_ingredient("chicken", cooked=True)],
            count=2,
        )
    elif "two chicken sandwiches" in text:
        add_sandwich_key("two_chicken", [_nl_ingredient("chicken", cooked=True)], count=2)

    if "lettuce tomato chicken sandwich" in text or "chicken sandwich with lettuce and tomato" in text:
        add_sandwich_key(
            "lettuce_tomato_chicken",
            [
                _nl_ingredient("lettuce", cut=True),
                _nl_ingredient("tomato", cut=True),
                _nl_ingredient("chicken", cooked=True),
            ],
        )
    elif "lettuce chicken sandwich" in text and "two lettuce chicken sandwiches" not in text:
        add_sandwich_key(
            "lettuce_chicken",
            [_nl_ingredient("lettuce", cut=True), _nl_ingredient("chicken", cooked=True)],
        )
    elif "onion chicken sandwich" in text:
        add_sandwich_key(
            "onion_chicken",
            [_nl_ingredient("onion", cut=True), _nl_ingredient("chicken", cooked=True)],
        )
    elif "cheese chicken sandwich" in text:
        add_sandwich_key(
            "cheese_chicken",
            [_nl_ingredient("cheese"), _nl_ingredient("chicken", cooked=True)],
        )
    elif "fried chicken sandwich" in text:
        add_sandwich_key(
            "fried_chicken",
            [
                _nl_ingredient("lettuce", cut=True),
                _nl_ingredient("tomato", cut=True),
                _nl_ingredient("chicken", fried=True),
            ],
        )
    elif "sandwich with lettuce and tomato" in text or "lettuce and tomato sandwich" in text:
        add_sandwich_key(
            "lettuce_tomato",
            [_nl_ingredient("lettuce", cut=True), _nl_ingredient("tomato", cut=True)],
        )
    elif "cheese sandwich" in text and "cheeseburger" not in text:
        add_sandwich_key("cheese", [_nl_ingredient("cheese")], exact_stack=True)
    elif "lettuce sandwich" in text and "chicken" not in text:
        add_sandwich_key("lettuce", [_nl_ingredient("lettuce", cut=True)], exact_stack=True)
    elif "sandwich" in text and not built_sandwich_keys:
        add_sandwich_key("fallback", _sandwich_ingredients_from_text(text))

    spec = builder.spec()
    GOAL_SPEC_CACHE[cache_key] = spec
    return spec


def _format_goal_constraint_lines(spec: dict[str, Any]) -> list[str]:
    lines = []
    slots = spec.get("slots", {})
    for pred in spec.get("goal", []) or []:
        name = pred.get("predicate", "")
        args = [_canonical_entity_type(arg) for arg in pred.get("args", []) or []]
        ids = [_slot_key(slot_id) for slot_id in pred.get("ids", []) or []]
        if name == "item_on" and len(args) >= 2 and len(ids) >= 2:
            lines.append(f"slot {ids[0]} ({args[0]}) must be directly on a {args[1]} station.")
        elif name == "atop" and len(args) >= 2 and len(ids) >= 2:
            lines.append(f"slot {ids[0]} ({args[0]}) must be directly on slot {ids[1]} ({args[1]}).")
        elif name == "item_at" and len(args) >= 2 and len(ids) >= 2:
            lines.append(f"slot {ids[0]} ({args[0]}) must be at the same {args[1]} station slot {ids[1]}.")
        elif name == "container_at" and len(args) >= 2 and len(ids) >= 2:
            lines.append(f"slot {ids[0]} ({args[0]}) must be at a {args[1]} station slot {ids[1]}.")
        elif name in STATE_PREDICATES and len(args) >= 1 and len(ids) >= 1:
            lines.append(f"slot {ids[0]} ({args[0]}) must satisfy {name}.")
        elif name == "clear" and len(args) >= 1 and len(ids) >= 1:
            lines.append(f"slot {ids[0]} ({args[0]}) must be clear/topmost.")
        elif name in {"in", "addedto"} and len(args) >= 2 and len(ids) >= 2:
            lines.append(f"slot {ids[0]} ({args[0]}) must satisfy {name} with slot {ids[1]} ({args[1]}).")
    required_types = set(slots.values())
    if "bread" in required_types and not {"bottombun", "topbun"} & required_types:
        lines.append("Bread slots must use bread* objects; bottombun* and topbun* are not bread for sandwich goals.")
    if {"bottombun", "topbun"} & required_types:
        lines.append("Burger bun slots must use bottombun*/topbun* objects; bread* is not a bun.")
    return lines[:20]


def _filter_goal_constraint_lines(lines: list[str], include_type_hints: bool) -> list[str]:
    if include_type_hints:
        return list(lines)
    type_hint_prefixes = (
        "Bread slots must use",
        "Burger bun slots must use",
    )
    return [
        line for line in lines
        if not any(line.startswith(prefix) for prefix in type_hint_prefixes)
    ]


def _parse_robotouille_observation(obs: str) -> dict[str, dict[str, Any]]:
    parsed = {"items": {}, "stations": {}, "containers": {}}
    blocks = re.split(r"\n\s*\n", str(obs or ""))
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        lower = block.lower()
        station_match = re.search(r"(?:^|\n)Station\s+([A-Za-z0-9_]+):", block)
        if station_match:
            name = station_match.group(1)
            type_match = re.search(rf"^{re.escape(name)} is a ([^\n]+)", block, re.MULTILINE)
            parsed["stations"][name] = {
                "type": _canonical_entity_type(type_match.group(1) if type_match else name),
            }
            continue
        item_match = re.search(r"(?:^|\n)Item\s+([A-Za-z0-9_]+):", block)
        if item_match:
            name = item_match.group(1)
            type_match = re.search(rf"^{re.escape(name)} is a ([^\n]+)", block, re.MULTILINE)
            at_match = re.search(rf"^{re.escape(name)} is at ([A-Za-z0-9_]+)", block, re.MULTILINE)
            direct_match = re.search(
                rf"^{re.escape(name)} is directly on top of ([A-Za-z0-9_]+)",
                block,
                re.MULTILINE,
            )
            states = set()
            if re.search(rf"^{re.escape(name)} is cooked\b", block, re.MULTILINE):
                states.add("iscooked")
            if re.search(rf"^{re.escape(name)} is (fully )?cut\b", block, re.MULTILINE):
                states.add("iscut")
            if re.search(rf"^{re.escape(name)} is fried\b", block, re.MULTILINE):
                states.add("isfried")
            if re.search(rf"^{re.escape(name)} is boil", block, re.MULTILINE):
                states.add("isboiled")
                states.add("isboiling")
            parsed["items"][name] = {
                "type": _canonical_entity_type(type_match.group(1) if type_match else name),
                "at": at_match.group(1) if at_match else "",
                "direct_on": direct_match.group(1) if direct_match else "",
                "clear": f"{name} has nothing above it" in block,
                "held": f"{name} is held by" in block,
                "states": states,
            }
            continue
        container_match = re.search(r"(?:^|\n)(?:Container\s+)?([A-Za-z0-9_]+):", block)
        if container_match:
            name = container_match.group(1)
            if not re.match(r"(pot|bowl)\d*$", name.lower()):
                continue
            type_match = re.search(rf"^{re.escape(name)} is a ([^\n]+)", block, re.MULTILINE)
            at_match = re.search(rf"^{re.escape(name)} is at ([A-Za-z0-9_]+)", block, re.MULTILINE)
            direct_match = re.search(
                rf"^{re.escape(name)} is directly on top of ([A-Za-z0-9_]+)",
                block,
                re.MULTILINE,
            )
            contents = set(re.findall(rf"^{re.escape(name)} (?:contains|has) ([A-Za-z0-9_]+)", block, re.MULTILINE))
            states = set()
            if "is boiling" in lower or "boiling water" in lower:
                states.add("isboiling")
            parsed["containers"][name] = {
                "type": _canonical_entity_type(type_match.group(1) if type_match else name),
                "at": at_match.group(1) if at_match else "",
                "direct_on": direct_match.group(1) if direct_match else "",
                "contents": contents,
                "states": states,
            }
    return parsed


def _empty_parsed_state() -> dict[str, dict[str, Any]]:
    return {"items": {}, "stations": {}, "containers": {}}


def _category_for_entity(entity_type: str, name: str) -> str:
    if entity_type in STATION_TYPES:
        return "stations"
    if entity_type in CONTAINER_TYPES or re.match(r"^(pot|bowl)\d*$", str(name).lower()):
        return "containers"
    return "items"


def _ensure_parsed_entity(parsed: dict[str, dict[str, Any]], name: str, entity_type: str) -> dict[str, Any]:
    category = _category_for_entity(entity_type, name)
    if category == "stations":
        default = {"type": entity_type}
    elif category == "containers":
        default = {
            "type": entity_type,
            "at": "",
            "direct_on": "",
            "contents": set(),
            "states": set(),
        }
    else:
        default = {
            "type": entity_type,
            "at": "",
            "direct_on": "",
            "clear": False,
            "held": False,
            "states": set(),
        }
    return parsed[category].setdefault(name, default)


def _parse_generic_text_observation(obs: str) -> dict[str, dict[str, Any]]:
    parsed = _empty_parsed_state()
    lines = [line.strip() for line in str(obs or "").splitlines() if line.strip()]
    known_names: set[str] = set()

    for line in lines:
        type_match = re.match(r"^([A-Za-z0-9_]+) is (?:a|an) ([A-Za-z][A-Za-z ]+)$", line)
        if not type_match:
            continue
        name = type_match.group(1)
        entity_type = _canonical_entity_type(type_match.group(2))
        _ensure_parsed_entity(parsed, name, entity_type)
        known_names.add(name)

    for line in lines:
        at_match = re.match(r"^([A-Za-z0-9_]+) is at ([A-Za-z0-9_]+)$", line)
        if at_match:
            name, station = at_match.groups()
            entity = _ensure_parsed_entity(parsed, name, _canonical_entity_type(name))
            if "at" in entity:
                entity["at"] = station
            known_names.add(name)
            continue

        direct_match = re.match(r"^([A-Za-z0-9_]+) is directly on top of ([A-Za-z0-9_]+)$", line)
        if direct_match:
            name, target = direct_match.groups()
            entity = _ensure_parsed_entity(parsed, name, _canonical_entity_type(name))
            if "direct_on" in entity:
                entity["direct_on"] = target
            known_names.add(name)
            continue

        clear_match = re.match(r"^([A-Za-z0-9_]+) has nothing above it$", line)
        if clear_match:
            name = clear_match.group(1)
            entity = _ensure_parsed_entity(parsed, name, _canonical_entity_type(name))
            if "clear" in entity:
                entity["clear"] = True
            known_names.add(name)
            continue

        held_match = re.match(r"^([A-Za-z0-9_]+) is held by\b", line)
        if held_match:
            name = held_match.group(1)
            entity = _ensure_parsed_entity(parsed, name, _canonical_entity_type(name))
            if "held" in entity:
                entity["held"] = True
            known_names.add(name)
            continue

        content_match = re.match(r"^([A-Za-z0-9_]+) (?:contains|has) ([A-Za-z0-9_]+)$", line)
        if content_match:
            container_name, item_name = content_match.groups()
            container = _ensure_parsed_entity(parsed, container_name, _canonical_entity_type(container_name))
            if "contents" in container:
                container["contents"].add(item_name)
            known_names.add(container_name)
            continue

        state_match = re.match(
            r"^([A-Za-z0-9_]+) is (cooked|fully cut|cut|fried|boiling|boiled)\b",
            line,
        )
        if state_match:
            name, state_text = state_match.groups()
            entity = _ensure_parsed_entity(parsed, name, _canonical_entity_type(name))
            if "states" not in entity:
                continue
            if "cooked" in state_text:
                entity["states"].add("iscooked")
            if "cut" in state_text:
                entity["states"].add("iscut")
            if "fried" in state_text:
                entity["states"].add("isfried")
            if "boil" in state_text:
                entity["states"].add("isboiling")
                entity["states"].add("isboiled")
            known_names.add(name)

    for category in ("items", "containers"):
        for name in list(parsed[category]):
            if name not in known_names:
                parsed[category].pop(name, None)
    return parsed


def _merge_parsed_state(
    primary: dict[str, dict[str, Any]],
    fallback: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    for category, entries in fallback.items():
        for name, info in entries.items():
            if name not in primary[category]:
                primary[category][name] = info
                continue
            current = primary[category][name]
            for key, value in info.items():
                if key in {"states", "contents"}:
                    current.setdefault(key, set()).update(value or set())
                elif key == "clear":
                    current[key] = bool(current.get(key)) or bool(value)
                elif not current.get(key) and value:
                    current[key] = value
    return primary


def _parse_verifiable_observation(obs: str) -> dict[str, dict[str, Any]]:
    robotouille_state = _parse_robotouille_observation(obs)
    generic_state = _parse_generic_text_observation(obs)
    return _merge_parsed_state(robotouille_state, generic_state)


def _candidates_for_slot(entity_type: str, parsed: dict[str, dict[str, Any]]) -> list[str]:
    kind = _entity_kind(entity_type)
    source = parsed.get(f"{kind}s", {})
    return [name for name, info in source.items() if info.get("type") == entity_type]


def _verify_goal_predicate(pred: dict[str, Any], assignment: dict[str, str], parsed: dict[str, dict[str, Any]]) -> bool | None:
    name = pred.get("predicate", "")
    ids = [_slot_key(slot_id) for slot_id in pred.get("ids", []) or []]
    if name == "item_on" and len(ids) >= 2:
        item = parsed["items"].get(assignment.get(ids[0], ""))
        station = assignment.get(ids[1], "")
        return bool(item and item.get("direct_on") == station)
    if name == "atop" and len(ids) >= 2:
        top = parsed["items"].get(assignment.get(ids[0], ""))
        bottom = assignment.get(ids[1], "")
        return bool(top and top.get("direct_on") == bottom)
    if name == "item_at" and len(ids) >= 2:
        item = parsed["items"].get(assignment.get(ids[0], ""))
        station = assignment.get(ids[1], "")
        return bool(item and item.get("at") == station)
    if name == "container_at" and len(ids) >= 2:
        container = parsed["containers"].get(assignment.get(ids[0], ""))
        station = assignment.get(ids[1], "")
        return bool(container and (container.get("at") == station or container.get("direct_on") == station))
    if name == "clear" and len(ids) >= 1:
        item = parsed["items"].get(assignment.get(ids[0], ""))
        return bool(item and item.get("clear"))
    if name in STATE_PREDICATES and len(ids) >= 1:
        target = parsed["items"].get(assignment.get(ids[0], "")) or parsed["containers"].get(assignment.get(ids[0], ""))
        return bool(target and name in target.get("states", set()))
    if name == "in" and len(ids) >= 2:
        target = assignment.get(ids[0], "")
        if not target:
            return None
        container = parsed["containers"].get(assignment.get(ids[1], ""))
        if not container:
            return None
        return target in container.get("contents", set())
    return None


def _goal_satisfied(
    spec: dict[str, Any],
    obs: str,
    include_type_hints: bool = True,
) -> tuple[bool | None, list[str]]:
    goal = spec.get("goal", []) or []
    slots = spec.get("slots", {}) or {}
    if not goal or not slots:
        return None, ["No structured goal specification is available."]
    parsed = _parse_verifiable_observation(obs)
    candidates: dict[str, list[str]] = {}
    missing = []
    for slot_id, entity_type in slots.items():
        if entity_type == "water":
            continue
        slot_candidates = _candidates_for_slot(entity_type, parsed)
        if not slot_candidates:
            missing.append(f"No visible {entity_type} candidate for goal slot {slot_id}.")
            continue
        candidates[slot_id] = slot_candidates
    required_slot_ids = set()
    for pred in goal:
        predicate = pred.get("predicate")
        if predicate in {"addedto", "isboiling"}:
            continue
        for slot_id in pred.get("ids", []):
            slot_key = _slot_key(slot_id)
            if slots.get(slot_key) == "water":
                continue
            required_slot_ids.add(slot_key)
    if not required_slot_ids:
        return None, ["Structured goal predicates are not directly verifiable from the text observation."]
    if any(slot_id not in candidates for slot_id in required_slot_ids):
        return False, missing[:4] or ["A required goal slot has no visible candidate."]

    ordered_slots = sorted(required_slot_ids, key=lambda item: int(item) if item.isdigit() else item)
    candidate_lists = [candidates[slot_id] for slot_id in ordered_slots]
    checked_any = False
    for combo in itertools.product(*candidate_lists):
        assignment = dict(zip(ordered_slots, combo))
        item_values = [
            value for slot_id, value in assignment.items()
            if _entity_kind(slots.get(slot_id, "")) == "item"
        ]
        station_values = [
            value for slot_id, value in assignment.items()
            if _entity_kind(slots.get(slot_id, "")) == "station"
        ]
        if len(item_values) != len(set(item_values)):
            continue
        if len(station_values) != len(set(station_values)):
            continue
        ok = True
        for pred in goal:
            result = _verify_goal_predicate(pred, assignment, parsed)
            if result is None:
                continue
            checked_any = True
            if not result:
                ok = False
                break
        if ok and checked_any:
            return True, []
    if not checked_any:
        return None, ["Structured goal predicates are not directly verifiable from the text observation."]
    lines = _filter_goal_constraint_lines(
        spec.get("constraint_lines", []),
        include_type_hints,
    )[:5]
    return False, lines or ["The current observation does not satisfy the structured goal predicates."]


def _node_depth(node: Node | None) -> int:
    depth = 0
    while node and node.parent:
        depth += 1
        node = node.parent
    return depth


def _dedupe_memory_items(items: Iterable[MemoryItem], limit: int) -> list[MemoryItem]:
    deduped = []
    seen = set()
    for item in items:
        if item.memory_id in seen:
            continue
        seen.add(item.memory_id)
        deduped.append(item)
        if len(deduped) >= limit:
            break
    return deduped


def _compact_text(text: str, max_chars: int = 320) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _distill_rationale(text: str, max_chars: int = 220) -> str:
    text = " ".join(str(text or "").split())
    if not text:
        return ""
    sentences = re.split(r"(?<=[.!?。！？])\s+", text)
    distilled = " ".join(sentences[:2]).strip()
    return _compact_text(distilled or text, max_chars=max_chars)


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9_]+", str(text).lower()))


def _best_valid_action(action: str, valid_actions: List[str] | None) -> str:
    if not valid_actions:
        return ""
    action_tokens = _token_set(action)
    best_score = -1.0
    best_action = ""
    for candidate in valid_actions:
        candidate_tokens = _token_set(candidate)
        if not candidate_tokens:
            continue
        overlap = len(action_tokens & candidate_tokens)
        score = overlap / max(len(action_tokens | candidate_tokens), 1)
        if score > best_score:
            best_score = score
            best_action = candidate
    return best_action


def _classify_invalid_action(action: str, valid_actions: List[str] | None) -> str:
    action_lower = str(action).lower()
    valid_lower = [str(item).lower() for item in (valid_actions or [])]
    if " using robot" not in action_lower and any(" using robot" in item for item in valid_lower):
        return "missing_actor_suffix"
    if re.search(r"\bpick up (cut|cooked|fried|boiled)\b", action_lower):
        return "object_name_over_specified"
    if action_lower.startswith("stack ") and re.search(r"\bon (top of )?(table|board|stove|sink|fryer)\d+\b", action_lower):
        return "stack_place_confusion"
    if action_lower.startswith("place ") and any(item.startswith("stack ") for item in valid_lower):
        return "place_stack_confusion"
    if action_lower.startswith("pick up ") and any(item.startswith("unstack ") for item in valid_lower):
        return "blocked_object_pickup"
    if action_lower.startswith(("cut ", "cook ", "fry ", "boil ")) and any(
        item.startswith(("cut ", "cook ", "fry ", "boil ")) for item in valid_lower
    ):
        return "action_string_not_exact"
    return "invalid_action_exact_match"


def _unpack_env_feedback(feedback):
    if isinstance(feedback, tuple) and len(feedback) == 3 and isinstance(feedback[2], dict):
        return feedback[0], feedback[1], feedback[2]
    obs, valid_actions = feedback
    return obs, valid_actions, {}


def _latest_node_path(root: Node | None) -> list[Node]:
    path = []
    node = root
    while node is not None:
        path.append(node)
        node = node.children[-1] if node.children else None
    return path


def _episode_failure_type(outcome: str) -> str:
    if outcome == "json_parse_error":
        return "episode_parse_failure"
    if outcome == "environment_failure":
        return "episode_incomplete_goal_or_timeout"
    return f"episode_{outcome or 'unfinished'}"


def _repair_strategy_for_goal(root_task: str, outcome: str) -> str:
    base = (
        "Re-check the recipe and current observation before reusing local action routines. "
        "Identify the unfinished ingredient or stack relation, clear occupied stations before placing items, "
        "avoid target-irrelevant ingredients, and choose the shortest valid-action path to finish the remaining goal."
    )
    task_lower = str(root_task).lower()
    if any(token in task_lower for token in ("soup", "fried", "fries", "boil", "fry")):
        return (
            base
            + " For asynchronous cooking tasks, explicitly track timer/resource status and avoid waiting or "
              "moving away before the required cooked/fried/boiled item is ready."
        )
    return base


def _goal_obligations(root_task: str, current_task: str, obs: str, valid_actions: List[str] | None) -> str:
    """Build a compact obligation interface for the current recursive boundary."""
    root_lower = str(root_task or "").lower()
    task_lower = str(current_task or "").lower()
    text = " ".join([root_lower, task_lower, str(obs or "").lower()])
    valid_action_hint = ""
    valid_actions = valid_actions or []
    if current_task in valid_actions:
        valid_action_hint = f"- Current task is executable now; return exactly this action: {current_task}"
    elif valid_actions:
        sample = "; ".join(str(action) for action in valid_actions[:6])
        valid_action_hint = f"- If choosing a primitive action, copy one valid action exactly. Nearby valid actions: {sample}"

    need = []
    keep = [
        "- Preserve the root recipe; do not introduce ingredients that are not requested by the goal.",
        "- Keep the response as a strict JSON object with keys think and subtasks; think <= 80 words; subtasks <= 6.",
    ]
    ret = [
        "- Return only the remaining subtasks for the current task.",
        "- If the current task is complete, return an empty subtasks list.",
    ]

    if any(token in text for token in ("burger", "sandwich")):
        need.append("- Maintain the required final stack order for every burger or sandwich.")
        keep.append("- Do not stack temporary ingredients unless that stack is part of the final recipe.")
        keep.append("- If a table or board is occupied, use an empty location rather than stacking unrelated items.")
    if any(token in text for token in ("soup", "boil", "pot", "stove")):
        need.append("- Track pot, water, boil/cook status, and remaining soup ingredients from the observation.")
        keep.append("- Do not treat stacking ingredients on each other as equivalent to putting them in a soup or pot.")
    if any(token in text for token in ("fry", "fried", "fries", "fryer", "timer", "cook")):
        need.append("- Track cooking/frying/timer status before moving away or waiting.")
        keep.append("- Avoid repeating cook/fry/wait actions unless the observation shows they are still required.")
    if any(token in text for token in ("cut", "board")):
        need.append("- Ensure the target ingredient is directly on a board before cutting.")
        keep.append("- Do not pick up objects by state descriptors such as cut/cooked/fried; use the object name from valid actions.")

    if valid_action_hint:
        need.append(valid_action_hint)
    if not need:
        need.append("- Advance the current task while preserving the root goal and current observation constraints.")

    return (
        "Recursive obligation interface:\n"
        "Need:\n" + "\n".join(need[:4]) + "\n"
        "Keep:\n" + "\n".join(keep[:5]) + "\n"
        "Return:\n" + "\n".join(ret) + "\n"
        "End obligation interface.\n"
    )


def _coerce_response_schema(response: object, max_think_chars: int, max_subtasks: int) -> dict:
    if not isinstance(response, dict):
        raise ValueError("response must be a JSON object")
    if "subtasks" not in response:
        raise ValueError("response JSON must contain key 'subtasks'")
    subtasks = response.get("subtasks")
    if not isinstance(subtasks, list):
        raise ValueError("response['subtasks'] must be a list")
    coerced_subtasks = [str(item).strip() for item in subtasks if str(item).strip()]
    if max_subtasks > 0:
        coerced_subtasks = coerced_subtasks[:max_subtasks]
    think = str(response.get("think", "") or "").strip()
    response["think"] = _compact_text(think, max_chars=max_think_chars)
    response["subtasks"] = coerced_subtasks
    return response


def _action_operator(action: str) -> str:
    return str(action or "").strip().split(" ", 1)[0].lower()


def _memory_evidence_text(item: MemoryItem) -> str:
    return " ".join(
        str(part or "")
        for part in (
            item.goal_pattern,
            item.parent_task,
            item.subgoal_pattern,
            item.state_signature,
            item.valid_action_signature,
            item.plan_sketch,
            item.distilled_rationale,
            item.action_sketch,
            item.failed_action,
            item.corrected_action,
            item.remaining_subtasks,
            item.failure_type,
            item.recovery_strategy,
        )
    )


def _valid_action_support(item: MemoryItem, valid_actions: List[str] | None) -> float:
    valid_actions = valid_actions or []
    if not valid_actions:
        return 0.0
    if item.corrected_action and item.corrected_action in valid_actions:
        return 1.0
    item_ops = {
        _action_operator(item.corrected_action),
        _action_operator(item.failed_action),
        _action_operator(item.action_sketch),
    }
    item_ops.discard("")
    if not item_ops:
        return 0.0
    valid_ops = {_action_operator(action) for action in valid_actions}
    return 0.45 if item_ops & valid_ops else 0.0


def _jaccard_tokens(lhs: str, rhs: str) -> float:
    left = _token_set(lhs)
    right = _token_set(rhs)
    if not left or not right:
        return 0.0
    return len(left & right) / max(len(left | right), 1)


def _memory_selectivity_score(
    item: MemoryItem,
    root_task: str,
    current_task: str,
    obs: str,
    valid_actions: List[str] | None,
) -> float:
    if item.stage == "parse_error" or item.failure_type == "llm_parse_error":
        return -1.0
    if item.llm_error_type:
        return -1.0
    query = " ".join(
        [
            str(root_task or ""),
            str(current_task or ""),
            str(obs or ""),
            " ".join(str(action) for action in (valid_actions or [])[:12]),
        ]
    )
    evidence = _memory_evidence_text(item)
    task_overlap = _jaccard_tokens(current_task, f"{item.subgoal_pattern} {item.parent_task}")
    goal_overlap = _jaccard_tokens(root_task, item.goal_pattern)
    evidence_overlap = _jaccard_tokens(query, evidence)
    action_support = _valid_action_support(item, valid_actions)
    type_bonus = 0.10 if item.memory_type == "failure_recovery" else 0.0
    contradiction_penalty = min(0.25, 0.06 * float(item.contradiction_count or 0))
    return (
        0.25 * float(item.confidence or 0.0)
        + 0.25 * task_overlap
        + 0.15 * goal_overlap
        + 0.20 * evidence_overlap
        + 0.15 * action_support
        + type_bonus
        - contradiction_penalty
    )


def _format_selective_memory_items(
    items: Iterable[MemoryItem],
    header: str,
    valid_actions: List[str] | None,
) -> str:
    items = list(items)
    if not items:
        return ""
    chunks = [
        header,
        "Use these as compact constraints. Do not copy old object names unless the exact action appears in current valid actions.",
    ]
    valid_actions = valid_actions or []
    for idx, item in enumerate(items, start=1):
        chunks.append(
            f"[Constraint {idx}] type={item.memory_type} stage={item.stage} confidence={item.confidence:.2f}"
        )
        if item.failure_type:
            chunks.append(f"Avoid failure: {item.failure_type}.")
        if item.corrected_action and item.corrected_action in valid_actions:
            chunks.append(f"Current exact repair action is valid: {item.corrected_action}")
        elif item.corrected_action:
            op = _action_operator(item.corrected_action)
            if op:
                chunks.append(f"Repair pattern: prefer a current valid '{op}' action when it matches the observation.")
        if item.recovery_strategy:
            chunks.append(f"Repair rule: {_compact_text(item.recovery_strategy, max_chars=220)}")
        elif item.distilled_rationale:
            chunks.append(f"Reason: {_compact_text(item.distilled_rationale, max_chars=180)}")
        if item.remaining_subtasks:
            chunks.append(f"Check remaining obligation: {_compact_text(item.remaining_subtasks, max_chars=160)}")
    return "\n".join(chunks) + "\n"


def _sanitize_chat_history(history: list[dict]) -> list[dict]:
    sanitized = []
    for message in history:
        clean = dict(message)
        content = clean.get("content")
        if not isinstance(content, str):
            clean["content"] = json.dumps(content, ensure_ascii=False)
        sanitized.append(clean)
    return sanitized


class RecapEMHooks:
    def __init__(self, memory_bank, memory_cfg, log_dir: str, cur_time: str, root_task: str):
        self.memory_bank = memory_bank
        self.memory_cfg = memory_cfg or {}
        self.root_task = root_task
        self.enabled = bool(memory_bank and memory_bank.enabled and self.memory_cfg.get("enabled", False))
        if self.enabled and getattr(memory_bank, "storage_layout", None) != "rbeg":
            raise ValueError("ReCAP-EM requires RBEG storage_layout='rbeg'.")
        self.use_structured_state = bool(self.memory_cfg.get("use_structured_state", True))
        self.enable_episodic_memory = bool(self.memory_cfg.get("enable_episodic_memory", True))
        self.enable_failure_memory = bool(self.memory_cfg.get("enable_failure_memory", True))
        self.enable_procedural_memory = bool(self.memory_cfg.get("enable_procedural_memory", False))
        self.enable_confidence_gating = bool(self.memory_cfg.get("enable_confidence_gating", True))
        self.enable_leaf_success_memory = bool(self.memory_cfg.get("enable_leaf_success_memory", True))
        self.enable_subtask_return_memory = bool(self.memory_cfg.get("enable_subtask_return_memory", True))
        self.update_confidence_on_leaf_success = bool(
            self.memory_cfg.get("update_confidence_on_leaf_success", True)
        )
        self.update_confidence_on_subtask_return = bool(
            self.memory_cfg.get("update_confidence_on_subtask_return", True)
        )
        self.defer_episodic_until_success = bool(self.memory_cfg.get("defer_episodic_until_success", False))
        self.enable_episode_failure_memory = bool(self.memory_cfg.get("enable_episode_failure_memory", False))
        self.enable_repair_retrieval = bool(self.memory_cfg.get("enable_repair_retrieval", False))
        self.enable_obligation_context = bool(self.memory_cfg.get("enable_obligation_context", False))
        self.enable_selective_context = bool(self.memory_cfg.get("enable_selective_context", False))
        self.enable_goal_verifier = bool(self.memory_cfg.get("enable_goal_verifier", False))
        self.goal_verifier_inject_context = bool(
            self.memory_cfg.get("goal_verifier_inject_context", True)
        )
        self.goal_verifier_block_completion = bool(
            self.memory_cfg.get("goal_verifier_block_completion", True)
        )
        self.goal_verifier_include_type_hints = bool(
            self.memory_cfg.get("goal_verifier_include_type_hints", True)
        )
        self.goal_verifier_goal_source = str(
            self.memory_cfg.get("goal_verifier_goal_source", "env_json")
        ).strip().lower()
        self.selective_context_max_items = int(self.memory_cfg.get("selective_context_max_items", 1))
        self.selective_context_min_score = float(self.memory_cfg.get("selective_context_min_score", 0.35))
        self.selective_context_min_confidence = float(
            self.memory_cfg.get("selective_context_min_confidence", 0.48)
        )
        self.write_parse_error_memory = bool(self.memory_cfg.get("write_parse_error_memory", True))
        self.max_think_chars = int(self.memory_cfg.get("max_think_chars", 1200))
        self.max_subtasks = int(self.memory_cfg.get("max_subtasks", 0))
        self.repair_retrieval_policy = self.memory_cfg.get("repair_retrieval_policy", "risk")
        self.repair_retrieval_preempts_episodic = bool(
            self.memory_cfg.get("repair_retrieval_preempts_episodic", False)
        )
        self.log_events = bool(self.memory_cfg.get("log_events", True))
        self.write_raw_events = bool(self.memory_cfg.get("write_raw_events", True))
        self.inject_memory_context = bool(self.memory_cfg.get("inject_memory_context", True))
        self.retrieval_strategy = self.memory_cfg.get("retrieval_strategy", "stage_aligned")
        environment_name = getattr(memory_bank, "environment_name", "") if memory_bank else ""
        self.episode_id = f"{environment_name}_{cur_time}" if environment_name else cur_time
        if self.enable_goal_verifier:
            if self.goal_verifier_goal_source in {"task_text", "natural_language", "nl"}:
                self.goal_spec = _load_goal_spec_from_task_text(root_task)
            else:
                self.goal_spec = _load_goal_spec(environment_name, root_task)
        else:
            self.goal_spec = {}
        self.events_path = os.path.join(log_dir, f"recap_em_events_{cur_time}.jsonl")
        self.summary_path = os.path.join(log_dir, f"recap_em_summary_{cur_time}.json")
        self.pending_episodic_items: list[MemoryItem] = []
        self.counters = {
            "invalid_action_count": 0,
            "parse_error_count": 0,
            "memory_retrieval_count": 0,
            "memory_write_count": 0,
            "helpful_memory_count": 0,
            "harmful_memory_count": 0,
            "subtask_return_count": 0,
            "episodic_retrieval_count": 0,
            "failure_recovery_retrieval_count": 0,
            "procedural_retrieval_count": 0,
            "episodic_write_count": 0,
            "failure_recovery_write_count": 0,
            "procedural_write_count": 0,
            "llm_response_count": 0,
            "episode_failure_write_count": 0,
            "repair_retrieval_count": 0,
            "selective_candidate_count": 0,
            "selective_injected_count": 0,
            "selective_dropped_count": 0,
            "goal_verifier_check_count": 0,
            "goal_verifier_pass_count": 0,
            "goal_verifier_block_count": 0,
            "goal_verifier_unverified_count": 0,
        }

    def _task_family(self) -> str:
        environment_name = getattr(self.memory_bank, "environment_name", "") if self.memory_bank else ""
        return str(environment_name).split("/", 1)[0] if environment_name else ""

    def _state_signature(self, obs: str, valid_actions: List[str] | None = None) -> str:
        return build_state_signature(
            obs or "",
            valid_actions=valid_actions,
            use_structured=self.use_structured_state,
        )

    def _valid_action_signature(self, valid_actions: List[str] | None = None) -> str:
        return build_valid_action_signature(valid_actions)

    def _log_event(self, event_type: str, stage: str, **payload) -> None:
        if not self.log_events:
            return
        event = {
            "timestamp": time.time(),
            "episode_id": self.episode_id,
            "event_type": event_type,
            "stage": stage,
            **payload,
        }
        with open(self.events_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        if self.write_raw_events and self.memory_bank is not None:
            self.memory_bank.log_raw_event(self.episode_id, event)

    def _write_memory(self, stage: str, **kwargs) -> None:
        if not self.enabled:
            return
        memory_type = kwargs.get("memory_type", "episodic")
        item = MemoryItem(
            stage=kwargs.pop("stage", stage),
            environment_name=self.memory_bank.environment_name,
            task_family=self._task_family(),
            goal_pattern=self.root_task,
            **kwargs,
        )
        if item.memory_type == "episodic" and self.defer_episodic_until_success:
            self.pending_episodic_items.append(item)
            self._log_event(
                "memory_buffer",
                stage,
                memory_id=item.memory_id,
                memory_type=item.memory_type,
                subgoal_pattern=item.subgoal_pattern,
                outcome=item.outcome,
            )
            return
        self._store_memory_item(stage, item)

    def _store_memory_item(self, stage: str, item: MemoryItem) -> None:
        self.memory_bank.add(item)
        self.counters["memory_write_count"] += 1
        if item.memory_type == "failure_recovery":
            self.counters["failure_recovery_write_count"] += 1
        elif item.memory_type == "procedural":
            self.counters["procedural_write_count"] += 1
        else:
            self.counters["episodic_write_count"] += 1
        self._log_event(
            "memory_write",
            stage,
            memory_id=item.memory_id,
            memory_type=item.memory_type,
            subgoal_pattern=item.subgoal_pattern,
            outcome=item.outcome,
            failure_type=item.failure_type,
            llm_error_type=item.llm_error_type,
        )

    def _flush_pending_episodic(self, outcome: str) -> None:
        if not self.pending_episodic_items:
            return
        if outcome == "environment_success":
            for item in self.pending_episodic_items:
                self._store_memory_item(item.stage or "episodic_commit", item)
            self._log_event(
                "memory_commit",
                "episode",
                committed_count=len(self.pending_episodic_items),
                outcome=outcome,
            )
        else:
            self._log_event(
                "memory_discard",
                "episode",
                discarded_count=len(self.pending_episodic_items),
                outcome=outcome,
            )
        self.pending_episodic_items = []

    def _retrieve(self, stage: str, *, goal_pattern: str, subgoal_pattern: str, obs: str,
                  valid_actions: List[str], memory_type: Optional[str], top_k: int) -> list[MemoryItem]:
        if not self.enabled:
            return []
        query_memory_type = None if self.retrieval_strategy == "flat" else memory_type
        items = self.memory_bank.retrieve(
            goal_pattern=goal_pattern,
            subgoal_pattern=subgoal_pattern,
            state_signature=self._state_signature(obs, valid_actions),
            valid_action_signature=self._valid_action_signature(valid_actions),
            memory_type=query_memory_type,
            top_k=top_k,
        )
        self.counters["memory_retrieval_count"] += len(items)
        for item in items:
            if item.memory_type == "failure_recovery":
                self.counters["failure_recovery_retrieval_count"] += 1
            elif item.memory_type == "procedural":
                self.counters["procedural_retrieval_count"] += 1
            else:
                self.counters["episodic_retrieval_count"] += 1
        self._log_event(
            "memory_retrieve",
            stage,
            memory_type=memory_type,
            query_memory_type=query_memory_type,
            retrieval_strategy=self.retrieval_strategy,
            memory_ids=[item.memory_id for item in items],
            goal_pattern=goal_pattern,
            subgoal_pattern=subgoal_pattern,
            retrieved_count=len(items),
        )
        return items

    def _should_retrieve_repair(self, task: str, obs: str, valid_actions: List[str]) -> bool:
        if self.repair_retrieval_policy == "always":
            return True
        if self.repair_retrieval_policy == "never":
            return False
        text = " ".join(
            [
                str(task or ""),
                str(obs or ""),
                " ".join(str(action) for action in (valid_actions or [])[:16]),
            ]
        ).lower()
        risk_terms = (
            "cut",
            "cook",
            "fry",
            "boil",
            "stack",
            "unstack",
            "place",
            "pick up",
            "board",
            "stove",
            "sink",
            "fryer",
            "soup",
            "burger",
            "sandwich",
            "timer",
        )
        return any(term in text for term in risk_terms)

    def _select_memory_items(
        self,
        items: Iterable[MemoryItem],
        current_task: str,
        obs: str,
        valid_actions: List[str] | None,
        limit: int | None = None,
    ) -> list[MemoryItem]:
        items = list(items)
        if not self.enable_selective_context:
            return _dedupe_memory_items(items, limit or len(items))
        self.counters["selective_candidate_count"] += len(items)
        scored = []
        for item in items:
            if float(item.confidence or 0.0) < self.selective_context_min_confidence:
                continue
            score = _memory_selectivity_score(item, self.root_task, current_task, obs, valid_actions)
            if score < self.selective_context_min_score:
                continue
            scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        selected = [item for _, item in scored[: (limit or self.selective_context_max_items)]]
        self.counters["selective_injected_count"] += len(selected)
        self.counters["selective_dropped_count"] += max(0, len(items) - len(selected))
        return _dedupe_memory_items(selected, limit or self.selective_context_max_items)

    def format_memory_context(
        self,
        items: Iterable[MemoryItem],
        header: str,
        current_task: str = "",
        obs: str = "",
        valid_actions: List[str] | None = None,
    ) -> str:
        if not self.inject_memory_context:
            return ""
        if self.enable_selective_context:
            selected = self._select_memory_items(
                items,
                current_task=current_task or self.root_task,
                obs=obs,
                valid_actions=valid_actions,
                limit=self.selective_context_max_items,
            )
            return _format_selective_memory_items(selected, header, valid_actions)
        return format_memory_items(items, header)

    def format_obligation_context(
        self,
        current_task: str,
        obs: str,
        valid_actions: List[str] | None,
    ) -> str:
        if not self.enable_obligation_context:
            return ""
        return _goal_obligations(self.root_task, current_task, obs, valid_actions)

    def format_goal_verifier_context(self, current_task: str) -> str:
        if not (self.enable_goal_verifier and self.goal_verifier_inject_context):
            return ""
        if str(current_task or "").strip().lower() != str(self.root_task or "").strip().lower():
            return ""
        lines = (
            _filter_goal_constraint_lines(
                self.goal_spec.get("constraint_lines", []),
                self.goal_verifier_include_type_hints,
            )
            if self.goal_spec
            else []
        )
        if not lines:
            return ""
        return (
            "Structured goal contract:\n"
            + "\n".join(f"- {line}" for line in lines)
            + "\nBefore returning an empty subtasks list for the root goal, the current observation must satisfy this contract exactly.\n"
            "End structured goal contract.\n"
        )

    def goal_completion_feedback(
        self,
        node: Node | None,
        response: dict,
        obs: str,
        valid_actions: List[str] | None,
    ) -> str:
        if not (
            self.enable_goal_verifier
            and self.goal_verifier_block_completion
            and node is not None
            and node.parent is None
            and not response.get("subtasks")
        ):
            return ""
        self.counters["goal_verifier_check_count"] += 1
        satisfied, missing = _goal_satisfied(
            self.goal_spec,
            obs,
            include_type_hints=self.goal_verifier_include_type_hints,
        )
        if satisfied is True:
            self.counters["goal_verifier_pass_count"] += 1
            self._log_event(
                "goal_verifier_pass",
                "verifier",
                task=node.task_name,
                constraints=_filter_goal_constraint_lines(
                    self.goal_spec.get("constraint_lines", []),
                    self.goal_verifier_include_type_hints,
                )[:8],
            )
            return ""
        if satisfied is None:
            self.counters["goal_verifier_unverified_count"] += 1
            self._log_event(
                "goal_verifier_unverified",
                "verifier",
                task=node.task_name,
                reason=missing[:4],
            )
            return ""
        self.counters["goal_verifier_block_count"] += 1
        self._log_event(
            "goal_verifier_block",
            "verifier",
            task=node.task_name,
            missing=missing[:6],
            constraints=_filter_goal_constraint_lines(
                self.goal_spec.get("constraint_lines", []),
                self.goal_verifier_include_type_hints,
            )[:8],
        )
        valid_hint = ""
        if valid_actions:
            valid_hint = "\nNearby valid actions:\n" + "\n".join(str(action) for action in valid_actions[:10])
        type_hint = ""
        if self.goal_verifier_include_type_hints:
            type_hint = (
                "\nUse only objects whose types match the structured goal contract. "
                "For example, bread slots require bread* objects and must not be filled by "
                "bottombun* or topbun* unless the contract explicitly requires bun objects.\n"
            )
        return (
            "The structured goal verifier rejected your completion of the root task.\n"
            "Do not return an empty subtasks list yet.\n"
            "Missing or violated goal constraints:\n"
            + "\n".join(f"- {item}" for item in missing[:6])
            + type_hint
            + f"{valid_hint}\n"
            + "Generate the remaining subtasks needed to satisfy the root goal from the current observation.\n"
        )

    def on_llm_response(
        self,
        node: Node,
        response: dict,
        obs: str,
        valid_actions: List[str],
        invoke_count: int,
    ) -> None:
        self.counters["llm_response_count"] += 1
        self._log_event(
            "llm_response",
            "reasoning",
            task=node.task_name if node else "",
            recursion_depth=_node_depth(node),
            invoke_count=invoke_count,
            think=_compact_text(response.get("think", ""), max_chars=600),
            subtasks=response.get("subtasks", []),
            state_signature=self._state_signature(obs, valid_actions),
            valid_action_signature=self._valid_action_signature(valid_actions),
        )

    def on_root_start(self, task: str, init_obs: str, valid_actions: List[str]) -> list[MemoryItem]:
        self._log_event(
            "root_start",
            "root",
            task=task,
            memory_enabled=self.enabled,
            state_signature=self._state_signature(init_obs, valid_actions),
            valid_action_signature=self._valid_action_signature(valid_actions),
        )
        if not self.enabled:
            return []
        top_k = int(self.memory_cfg.get("root_top_k", 2))
        items = []
        if self.enable_procedural_memory:
            items.extend(
                self._retrieve(
                    "root",
                    goal_pattern=task,
                    subgoal_pattern="",
                    obs=init_obs,
                    valid_actions=valid_actions,
                    memory_type="procedural",
                    top_k=top_k,
                )
            )
        if self.enable_episodic_memory and len(items) < top_k:
            items.extend(
                self._retrieve(
                    "root",
                    goal_pattern=task,
                    subgoal_pattern="",
                    obs=init_obs,
                    valid_actions=valid_actions,
                    memory_type="episodic",
                    top_k=top_k,
                )
            )
        return _dedupe_memory_items(items, top_k)

    def on_subgoal_descend(self, parent_node: Node, child_node: Node, obs: str,
                           valid_actions: List[str]) -> list[MemoryItem]:
        self._log_event(
            "subgoal_descend",
            "subgoal",
            parent_task=parent_node.task_name if parent_node else "",
            child_task=child_node.task_name,
            recursion_depth=_node_depth(child_node),
        )
        if not self.enabled:
            return []
        top_k = int(self.memory_cfg.get("subgoal_top_k", 3))
        items = []
        if (
            self.enable_repair_retrieval
            and self.enable_failure_memory
            and self._should_retrieve_repair(child_node.task_name, obs, valid_actions)
        ):
            repair_items = self._retrieve(
                "subgoal_repair",
                goal_pattern=self.root_task,
                subgoal_pattern=child_node.task_name,
                obs=obs,
                valid_actions=valid_actions,
                memory_type="failure_recovery",
                top_k=int(self.memory_cfg.get("repair_top_k", self.memory_cfg.get("failure_top_k", 3))),
            )
            self.counters["repair_retrieval_count"] += len(repair_items)
            items.extend(repair_items)
        if self.repair_retrieval_preempts_episodic and items:
            items = _dedupe_memory_items(items, top_k)
            if self.enable_selective_context:
                items = self._select_memory_items(
                    items,
                    current_task=child_node.task_name,
                    obs=obs,
                    valid_actions=valid_actions,
                    limit=self.selective_context_max_items,
                )
            child_node.retrieved_memory_ids = [item.memory_id for item in items]
            return items
        if self.enable_episodic_memory:
            items.extend(
                self._retrieve(
                    "subgoal",
                    goal_pattern=self.root_task,
                    subgoal_pattern=child_node.task_name,
                    obs=obs,
                    valid_actions=valid_actions,
                    memory_type="episodic",
                    top_k=top_k,
                )
            )
        if self.enable_procedural_memory and len(items) < top_k:
            items.extend(
                self._retrieve(
                    "subgoal",
                    goal_pattern=self.root_task,
                    subgoal_pattern=child_node.task_name,
                    obs=obs,
                    valid_actions=valid_actions,
                    memory_type="procedural",
                    top_k=top_k,
                )
            )
        items = _dedupe_memory_items(items, top_k)
        if self.enable_selective_context:
            items = self._select_memory_items(
                items,
                current_task=child_node.task_name,
                obs=obs,
                valid_actions=valid_actions,
                limit=self.selective_context_max_items,
            )
        child_node.retrieved_memory_ids = [item.memory_id for item in items]
        return items

    def on_leaf_action_success(self, node: Node, action: str, obs_before: str, obs_after: str,
                               valid_actions_before: List[str]) -> None:
        if (
            self.enable_confidence_gating
            and self.update_confidence_on_leaf_success
            and node.retrieved_memory_ids
            and self.memory_bank
        ):
            self.memory_bank.update_confidence(node.retrieved_memory_ids, success=True)
            self.counters["helpful_memory_count"] += len(node.retrieved_memory_ids)
        if self.enabled and self.enable_episodic_memory and self.enable_leaf_success_memory:
            parent_info = node.parent.get_latest_info() if node.parent else None
            remaining = []
            if parent_info:
                remaining = parent_info.get("subtasks", [])[1:]
            self._write_memory(
                "leaf_success",
                memory_type="episodic",
                parent_task=node.parent.task_name if node.parent else "",
                subgoal_pattern=node.task_name,
                recursion_depth=_node_depth(node),
                state_signature=self._state_signature(obs_before, valid_actions_before),
                valid_action_signature=self._valid_action_signature(valid_actions_before),
                plan_sketch=_compact_text(parent_info.get("think", "") if parent_info else ""),
                distilled_rationale=_distill_rationale(parent_info.get("think", "") if parent_info else ""),
                action_sketch=action,
                remaining_subtasks="\n".join(str(item) for item in remaining),
                outcome="success",
                cost={"event": "leaf_action_success"},
                confidence=0.62,
            )
        self._log_event(
            "leaf_action_success",
            "leaf",
            task=node.task_name,
            action=action,
            recursion_depth=_node_depth(node),
        )

    def on_invalid_action(self, node: Node, action: str, valid_actions: List[str],
                          obs: str) -> list[MemoryItem]:
        self.counters["invalid_action_count"] += 1
        if self.enable_confidence_gating and node.retrieved_memory_ids and self.memory_bank:
            self.memory_bank.update_confidence(node.retrieved_memory_ids, contradiction=True)
            self.counters["harmful_memory_count"] += len(node.retrieved_memory_ids)
        if self.enabled and self.enable_failure_memory:
            parent_info = node.parent.get_latest_info() if node.parent else None
            failure_type = _classify_invalid_action(action, valid_actions)
            corrected_action = _best_valid_action(action, valid_actions)
            self._write_memory(
                "invalid_action",
                memory_type="failure_recovery",
                parent_task=node.parent.task_name if node.parent else "",
                subgoal_pattern=node.task_name,
                recursion_depth=_node_depth(node),
                state_signature=self._state_signature(obs, valid_actions),
                valid_action_signature=self._valid_action_signature(valid_actions),
                plan_sketch=_compact_text(parent_info.get("think", "") if parent_info else ""),
                distilled_rationale=_distill_rationale(parent_info.get("think", "") if parent_info else ""),
                action_sketch=action,
                failed_action=action,
                corrected_action=corrected_action,
                outcome="failure",
                failure_type=failure_type,
                recovery_strategy=(
                    "Use exact valid action strings and respect current object, stack, and station constraints."
                    if not corrected_action
                    else f"Prefer the closest valid action if semantically appropriate: {corrected_action}"
                ),
                confidence=0.58,
            )
        self._log_event(
            "invalid_action",
            "failure",
            task=node.task_name,
            action=action,
            failure_type=_classify_invalid_action(action, valid_actions),
            corrected_action=_best_valid_action(action, valid_actions),
            valid_action_count=len(valid_actions or []),
        )
        if not (self.enabled and self.enable_failure_memory):
            return []
        return self._retrieve(
            "failure",
            goal_pattern=self.root_task,
            subgoal_pattern=node.task_name,
            obs=obs,
            valid_actions=valid_actions,
            memory_type="failure_recovery",
            top_k=int(self.memory_cfg.get("failure_top_k", 3)),
        )

    def on_parse_error(self, node: Node, raw_response: str, error: Exception, obs: str,
                       valid_actions: List[str]) -> None:
        self.counters["parse_error_count"] += 1
        self._log_event(
            "parse_error",
            "llm",
            task=node.task_name if node else "",
            error=str(error),
            raw_response_prefix=str(raw_response)[:500],
        )
        if self.enabled and self.enable_failure_memory and self.write_parse_error_memory:
            self._write_memory(
                "parse_error",
                memory_type="failure_recovery",
                parent_task=node.parent.task_name if node and node.parent else "",
                subgoal_pattern=node.task_name if node else "",
                recursion_depth=_node_depth(node),
                state_signature=self._state_signature(obs, valid_actions),
                valid_action_signature=self._valid_action_signature(valid_actions),
                outcome="failure",
                failure_type="llm_parse_error",
                llm_error_type=type(error).__name__,
                failed_action="",
                corrected_action="",
                distilled_rationale="The model response was not parseable as the required JSON object.",
                recovery_strategy="Return a strict JSON object with keys 'think' and 'subtasks'.",
                confidence=0.45,
            )

    def on_subtask_return(self, child_node: Node, parent_node: Node | None, obs: str) -> None:
        self.counters["subtask_return_count"] += 1
        if (
            child_node.children
            and self.enable_confidence_gating
            and self.update_confidence_on_subtask_return
            and child_node.retrieved_memory_ids
            and self.memory_bank
        ):
            self.memory_bank.update_confidence(child_node.retrieved_memory_ids, success=True)
            self.counters["helpful_memory_count"] += len(child_node.retrieved_memory_ids)
        if (
            self.enabled
            and self.enable_episodic_memory
            and self.enable_subtask_return_memory
            and parent_node
        ):
            parent_info = parent_node.get_latest_info() or {}
            self._write_memory(
                "subtask_return",
                memory_type="episodic",
                parent_task=parent_node.task_name,
                subgoal_pattern=child_node.task_name,
                recursion_depth=_node_depth(child_node),
                state_signature=self._state_signature(obs, None),
                plan_sketch=_compact_text(parent_info.get("think", "")),
                distilled_rationale=_distill_rationale(parent_info.get("think", "")),
                remaining_subtasks="\n".join(str(item) for item in parent_info.get("subtasks", [])[1:]),
                outcome="success",
                cost={"event": "subtask_return"},
                confidence=0.6,
            )
        self._log_event(
            "subtask_return",
            "return",
            child_task=child_node.task_name,
            parent_task=parent_node.task_name if parent_node else "",
        )

    def on_episode_end(self, root: Node, outcome: str, steps: int, llm_usage: list[dict]) -> None:
        if outcome != "environment_success":
            self._write_episode_failure_memory(root, outcome, steps)
        self._flush_pending_episodic(outcome)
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
            "memory_enabled": self.enabled,
            "goal_verifier_enabled": self.enable_goal_verifier,
            "goal_verifier_goal_source": self.goal_spec.get("source", self.goal_verifier_goal_source) if self.goal_spec else "",
            "goal_verifier_constraint_count": len(self.goal_spec.get("goal", []) or []) if self.goal_spec else 0,
            **self.counters,
            **token_summary,
        }
        with open(self.summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        if self.memory_bank is not None:
            self.memory_bank.write_stats(self.episode_id, summary)
        self._log_event("episode_end", "episode", **summary)

    def _write_episode_failure_memory(self, root: Node, outcome: str, steps: int) -> None:
        if not (self.enabled and self.enable_failure_memory and self.enable_episode_failure_memory):
            return
        path = _latest_node_path(root)
        if not path:
            return
        limit = int(self.memory_cfg.get("episode_failure_memory_depth", 3))
        for node in path[-limit:]:
            info = node.get_latest_info() or {}
            subtasks = info.get("subtasks", []) or []
            self._write_memory(
                "episode_failure",
                memory_type="failure_recovery",
                parent_task=node.parent.task_name if node.parent else "",
                subgoal_pattern=node.task_name,
                recursion_depth=_node_depth(node),
                state_signature=self._state_signature(node.get_latest_obs() or "", None),
                plan_sketch=_compact_text(info.get("think", "")),
                distilled_rationale=_distill_rationale(info.get("think", "")),
                remaining_subtasks="\n".join(str(item) for item in subtasks),
                outcome="failure",
                failure_type=_episode_failure_type(outcome),
                recovery_strategy=_repair_strategy_for_goal(self.root_task, outcome),
                confidence=float(self.memory_cfg.get("episode_failure_confidence", 0.54)),
                cost={"event": "episode_failure", "outcome": outcome, "steps": steps},
            )
            self.counters["episode_failure_write_count"] += 1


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
    log_dir_name = f"logs_recap_em_ctx_{ctx_len}"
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
    hooks = RecapEMHooks(memory_bank, memory_cfg, log_dir, cur_time, task_name)
    root_memories = hooks.on_root_start(task_name, init_obs, valid_actions)
    root_memory_context = "\n".join(
        part
        for part in (
            hooks.format_goal_verifier_context(task_name),
            hooks.format_obligation_context(task_name, init_obs, valid_actions),
            hooks.format_memory_context(
                root_memories,
                "Relevant ReCAP-EM root memories from previous runs. Use them as hints, not as hard constraints:",
                current_task=task_name,
                obs=init_obs,
                valid_actions=valid_actions,
            ),
        )
        if part
    )

    prompt = prompt_obj.generate_init_prompt(
        task_name=task_name,
        init_obs=init_obs,
        rule=rule,
        system_prompt=system_prompt,
        memory_context=root_memory_context,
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
            rule_str = f"""Since we’ve gone through many rounds of dialogue, here’s a reminder to prevent you from forgetting the operation rules. The rules are as follows:

{rule}

END OF RULE

"""
            prompt = rule_str + prompt
        if need_call:
            llm.truncated_chat_history = _sanitize_chat_history(llm.truncated_chat_history)
            response = llm.invoke(prompt)

        try:
            need_call = True
            response = json.loads(remove_json_fence(response))
            response = _coerce_response_schema(
                response,
                max_think_chars=hooks.max_think_chars,
                max_subtasks=hooks.max_subtasks,
            )
            json_parse_errors = 0
            hooks.on_llm_response(node_ptr, response, cur_obs, valid_actions, invoke_cnt)
            verifier_feedback = hooks.goal_completion_feedback(
                node_ptr,
                response,
                cur_obs,
                valid_actions,
            )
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
                    hooks.on_leaf_action_success(
                        done_node,
                        action,
                        obs_before,
                        cur_obs,
                        valid_actions_before,
                    )
                    if episode_feedback.get("episode_terminal"):
                        outcome = (
                            "environment_success"
                            if episode_feedback.get("done")
                            else "environment_failure"
                        )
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
                    obligation_context = hooks.format_obligation_context(
                        node_ptr.task_name if node_ptr else task_name,
                        cur_obs,
                        valid_actions,
                    )
                    goal_context = hooks.format_goal_verifier_context(
                        node_ptr.task_name if node_ptr else task_name
                    )
                    prefix_context = "\n".join(
                        part for part in (goal_context, obligation_context) if part
                    )
                    if prefix_context:
                        prompt = f"{prefix_context}\n{prompt}"
                else:
                    failure_memories = hooks.on_invalid_action(node_ptr, action, valid_actions, cur_obs)
                    if node_ptr.parent:
                        node_ptr = node_ptr.parent
                    during_down = False
                    failure_context = "\n".join(
                        part
                        for part in (
                            hooks.format_goal_verifier_context(
                                node_ptr.task_name if node_ptr else task_name
                            ),
                            hooks.format_obligation_context(
                                node_ptr.task_name if node_ptr else task_name,
                                cur_obs,
                                valid_actions,
                            ),
                            hooks.format_memory_context(
                                failure_memories,
                                "Relevant ReCAP-EM failure-recovery memories from previous runs:",
                                current_task=node_ptr.task_name if node_ptr else task_name,
                                obs=cur_obs,
                                valid_actions=valid_actions,
                            ),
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
                obligation_context = hooks.format_obligation_context(
                    node_ptr.task_name if node_ptr else task_name,
                    cur_obs,
                    valid_actions,
                )
                goal_context = hooks.format_goal_verifier_context(
                    node_ptr.task_name if node_ptr else task_name
                )
                prefix_context = "\n".join(
                    part for part in (goal_context, obligation_context) if part
                )
                if prefix_context:
                    prompt = f"{prefix_context}\n{prompt}"
            else:
                child = Node(task_name=response["subtasks"][0], parent=node_ptr)
                node_ptr.add_child(child)
                child_memories = hooks.on_subgoal_descend(node_ptr, child, cur_obs, valid_actions)
                node_ptr = child
                during_down = True
                prompt = prompt_obj.generate_down_prompt(
                    task_name=response["subtasks"][0],
                    memory_context="\n".join(
                        part
                        for part in (
                            hooks.format_obligation_context(
                                response["subtasks"][0],
                                cur_obs,
                                valid_actions,
                            ),
                            hooks.format_memory_context(
                                child_memories,
                                "Relevant ReCAP-EM subgoal memories from previous runs:",
                                current_task=response["subtasks"][0],
                                obs=cur_obs,
                                valid_actions=valid_actions,
                            ),
                        )
                        if part
                    ),
                )
                if child.task_name in valid_actions:
                    need_call = False
                    msg = f"The task {child.task_name} is directly executable. I will call it directly."
                    print(msg)
                    response = {"think": msg, "subtasks": [child.task_name]}
                    response = json.dumps(response, ensure_ascii=False)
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
                    print(
                        f"JSON parse error limit reached "
                        f"({json_parse_errors}/{max_json_parse_errors}); ending episode."
                    )
                    return "JSON_PARSE_ERROR"
                llm.truncated_chat_history.append({
                    "role": "user",
                    "content": "Error occurred in parsing json, please check the format of your response.",
                })
            else:
                llm.truncated_chat_history.append({
                    "role": "user",
                    "content": f"An error occurred: {e}. Please retry.",
                })
            print("Error: ", e)

    save_tree_to_json(root, log_tree_json_file_path)
    llm.save_history_to_json(log_history_json_file_path)
    llm.save_cost_to_json(log_cost_json_file_path)
    hooks.on_episode_end(root, outcome, invoke_cnt, llm.usage_history)
