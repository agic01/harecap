from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
ROBOT_LIBRARY = ROOT / "data/frozen_libraries/robotouille/frozen_leaf_reflex_library.json"
ALF_LIBRARY = ROOT / "data/frozen_libraries/alfworld/frozen_habitual_action_library.json"


def import_robotouille_module():
    openai_stub = types.ModuleType("openai")
    provider_stub = types.ModuleType("utils.llm_provider")
    provider_stub.create_openai_client = lambda *_args, **_kwargs: None
    provider_stub.get_default_llm_model = lambda model=None: model or "test-model"
    provider_stub.load_local_env = lambda: None
    base_stub = types.ModuleType("MATRIX.MATRIX.chatbot")
    base_stub.call_llm = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("LLM must not be called"))
    with patch.dict(
        sys.modules,
        {
            "openai": openai_stub,
            "utils.llm_provider": provider_stub,
            "MATRIX.MATRIX.chatbot": base_stub,
        },
    ):
        sys.modules.pop("MATRIX.MATRIX.chatbot_recap_skill", None)
        return importlib.import_module("MATRIX.MATRIX.chatbot_recap_skill")


def import_alfworld_module():
    openai_stub = types.ModuleType("openai")
    tiktoken_stub = types.ModuleType("tiktoken")
    tiktoken_stub.encoding_for_model = lambda _model: None
    tiktoken_stub.get_encoding = lambda _name: None
    llm_stub = types.ModuleType("alfworld_llm")
    llm_stub.build_completion_kwargs = lambda *args, **kwargs: {}
    llm_stub.create_openai_client = lambda *args, **kwargs: None
    llm_stub.get_context_token_limit = lambda: 32000
    llm_stub.get_model = lambda: "test-model"
    llm_stub.load_local_env = lambda: None
    llm_stub.trim_history_to_token_budget = lambda history, *_args, **_kwargs: history
    module_path = ROOT / "alfworld-recap/MATRIX/MATRIX/chatbot.py"
    spec = importlib.util.spec_from_file_location("harecap_alfworld_chatbot_test", module_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"openai": openai_stub, "tiktoken": tiktoken_stub, "alfworld_llm": llm_stub}):
        spec.loader.exec_module(module)
    return module


class RobotouilleLeafReflexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT))
        cls.module = import_robotouille_module()
        cls.payload = json.loads(ROBOT_LIBRARY.read_text(encoding="utf-8"))
        cls.skill = next(item for item in cls.payload["skills"] if int(item.get("support", 0)) >= 2 and item.get("examples"))
        cls.example = cls.skill["examples"][0]

    def library(self, support: int = 2):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        return self.module.SkillLibrary(
            {
                "skill_enabled": True,
                "skill_library_path": str(ROBOT_LIBRARY),
                "skill_library_frozen": True,
                "skill_min_support": 1,
                "skill_min_execute_support": support,
                "skill_min_confidence": 0.0,
            },
            temp_dir.name,
        )

    def test_unique_exact_action_triggers(self):
        result = self.library().retrieve(self.example["task"], [self.example["action"]])
        self.assertIsNotNone(result)
        self.assertEqual(result[1], self.example["action"])

    def test_ambiguous_action_abstains(self):
        whitespace_variant = self.example["action"].replace(" ", "  ", 1)
        actions = [self.example["action"], whitespace_variant]
        self.assertIsNone(self.library().retrieve(self.example["task"], actions))

    def test_support_gate_abstains(self):
        threshold = int(self.skill["support"]) + 1
        self.assertIsNone(self.library(threshold).retrieve(self.example["task"], [self.example["action"]]))

    def test_object_mismatch_abstains(self):
        mismatched_task = self.example["task"].replace("1", "999")
        self.assertIsNone(self.library().retrieve(mismatched_task, [self.example["action"]]))


class AlfworldHabitualActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = import_alfworld_module()
        cls.payload = json.loads(ALF_LIBRARY.read_text(encoding="utf-8"))
        cls.skill = next(item for item in cls.payload["skills"] if int(item.get("support", 0)) >= 2 and item.get("examples"))
        cls.action = cls.skill["examples"][0]

    def runtime(self, support: int = 2):
        with patch.dict(
            os.environ,
            {
                "HARECAP_ENABLED": "1",
                "HARECAP_SKILL_LIBRARY": str(ALF_LIBRARY),
                "HARECAP_MIN_SUPPORT": str(support),
            },
            clear=False,
        ):
            return self.module.HabitualActionRuntime()

    def test_unique_action_triggers(self):
        self.assertEqual(self.runtime().try_match(self.action, [self.action]), self.action)

    def test_ambiguous_action_abstains(self):
        self.assertIsNone(self.runtime().try_match(self.action, [self.action, self.action.upper()]))

    def test_support_gate_abstains(self):
        threshold = int(self.skill["support"]) + 1
        self.assertIsNone(self.runtime(threshold).try_match(self.action, [self.action]))


if __name__ == "__main__":
    unittest.main()
