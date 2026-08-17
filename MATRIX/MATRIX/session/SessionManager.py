import networkx as nx
import matplotlib.pyplot as plt
from io import BytesIO
import base64
import re

import os

from rich.console import Console

import toml
from pathlib import Path

from utils.llm_provider import (
    get_chat_completion_response_format,
    get_default_llm_model,
    get_langchain_openai_kwargs,
    load_local_env,
)
from memory import HierarchicalMemoryBank

config_path = Path(__file__).parent.parent / "task_description.toml"
conf = toml.load(config_path.resolve())
expected_final_states = conf['original_task_description']
load_local_env()


def create_llm(model_name=None, temperature: float = 0.5, is_json: bool = False, api_config=None):
    from langchain_openai import ChatOpenAI

    model_name = get_default_llm_model(model_name)
    openai_kwargs = get_langchain_openai_kwargs(api_config)
    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        streaming=False,  # set True if you want real‐time tokens，
        **openai_kwargs,
        # format='json' if is_json else None,
    )
    if is_json:
        response_format = get_chat_completion_response_format(api_config)
        if response_format:
            return llm.bind(response_format=response_format)
    return llm

def build_tree_graph(node, graph=None, parent=None, parent_name=None):
    if graph is None:
        graph = nx.DiGraph()
    name = f"id:{node.id}: {node.name}"
    graph.add_node(name)
    if parent:
        graph.add_edge(parent_name, name)
    for child in node.children:
        build_tree_graph(child, graph, node, parent_name=name)
    return graph

def draw_tree_image(root_node):
    graph = build_tree_graph(root_node)
    pos = nx.spring_layout(graph)    
    plt.figure(figsize=(10, 5))
    nx.draw(graph, pos, with_labels=True, node_size=2000, node_color="lightblue", font_size=10, font_weight="bold")
    buf = BytesIO()
    plt.savefig(buf, format="png")
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


class SessionManager:
    def __init__(
        self,
        system_description=None,
        rule_description=None,
        environment_name=None,
        ablation="original",
        ctx_len=64,
        model_name=None,
        temperature=0.5,
        api_config=None,
        memory_cfg=None,
        context_token_limit=None,
    ):

        self.reset_session()
        self.system_description = system_description
        self.rule_description = rule_description
        print("Rule Description: ", self.rule_description)
        self.expected_final_state = expected_final_states[environment_name]
        self.memory_cfg = memory_cfg or {}
        self.context_token_limit = context_token_limit
        self.memory_mode = self.memory_cfg.get("mode", "none")
        self.use_recap_em = ablation == "recap_em" or self.memory_mode == "recap_em"
        self.use_recap_gv = ablation == "recap_gv" or self.memory_mode == "recap_gv"
        self.use_recap_pro = ablation == "recap_pro" or self.memory_mode == "recap_pro"
        self.use_recap_skill = ablation == "recap_skill" or self.memory_mode == "recap_skill"
        self.use_recap_exact_cache = (
            ablation == "exact_cache_recap" or self.memory_mode == "exact_cache_recap"
        )
        self.use_recap_skill_compact = (
            ablation == "recap_skill_compact" or self.memory_mode == "recap_skill_compact"
        )
        if self.use_recap_em:
            self.memory_cfg = {**self.memory_cfg, "mode": "recap_em", "storage_layout": "rbeg"}
            self.memory_mode = "recap_em"
        elif self.use_recap_gv:
            self.memory_cfg = {**self.memory_cfg, "mode": "recap_gv"}
            self.memory_mode = "recap_gv"
        elif self.use_recap_pro:
            self.memory_cfg = {**self.memory_cfg, "mode": "recap_pro"}
            self.memory_mode = "recap_pro"
        elif self.use_recap_skill:
            self.memory_cfg = {**self.memory_cfg, "mode": "recap_skill"}
            self.memory_mode = "recap_skill"
        elif self.use_recap_exact_cache:
            self.memory_cfg = {**self.memory_cfg, "mode": "exact_cache_recap"}
            self.memory_mode = "exact_cache_recap"
        elif self.use_recap_skill_compact:
            self.memory_cfg = {
                **self.memory_cfg,
                "mode": "recap_skill_compact",
                "skill_writeback_include_observation": False,
            }
            self.memory_mode = "recap_skill_compact"
        self.enable_memory = bool(self.memory_cfg.get("enabled", False)) and (
            self.use_recap_em or self.memory_mode == "original"
        )
        self.memory_bank = HierarchicalMemoryBank(
            root_dir=self.memory_cfg.get("directory", "memory_bank"),
            enabled=self.enable_memory,
            environment_name=environment_name,
            top_k=self.memory_cfg.get("subgoal_top_k", 3),
            min_score=self.memory_cfg.get("min_score", 0.18),
            storage_layout=self.memory_cfg.get("storage_layout", "legacy"),
            raw_event_run_id=self.memory_cfg.get("raw_event_run_id", "online"),
        )
        if (
            self.use_recap_em
            or self.use_recap_gv
            or self.use_recap_pro
            or self.use_recap_skill
            or self.use_recap_exact_cache
            or self.use_recap_skill_compact
        ):
            self.root_memories = []
        else:
            self.root_memories = self.memory_bank.retrieve_root(
                self.expected_final_state,
                top_k=self.memory_cfg.get("root_top_k", 2),
            )

        if self.use_recap_em:
            from ..chatbot_recap_em import chatbot
            from ..prompts import get_few_shot
            self.few_shot_list = get_few_shot()
        elif self.use_recap_gv:
            from ..chatbot_recap_gv import chatbot
            from ..prompts import get_few_shot
            self.few_shot_list = get_few_shot()
        elif self.use_recap_pro:
            from ..chatbot_recap_pro import chatbot
            from ..prompts import get_few_shot
            self.few_shot_list = get_few_shot()
        elif self.use_recap_skill:
            from ..chatbot_recap_skill import chatbot
            from ..prompts import get_few_shot
            self.few_shot_list = get_few_shot()
        elif self.use_recap_exact_cache:
            from ..chatbot_recap_exact_cache import chatbot
            from ..prompts import get_few_shot
            self.few_shot_list = get_few_shot()
        elif self.use_recap_skill_compact:
            from ..chatbot_recap_skill_compact import chatbot
            from ..prompts import get_few_shot
            self.few_shot_list = get_few_shot()
        elif self.memory_mode == "original":
            from ..chatbot_recap import chatbot
            from ..prompts import get_few_shot
            self.few_shot_list = get_few_shot()
        elif ablation == "nothink":
            from ..chatbot_no_think import chatbot
            from ..prompts import get_few_shot_no_think
            self.few_shot_list = get_few_shot_no_think()
        elif ablation == "nameonly":
            from ..chatbot_name_only import chatbot
            from ..prompts import get_few_shot_name_only
            self.few_shot_list = get_few_shot_name_only()
        elif ablation == "thinkmany":
            from ..chatbot_think_many import chatbot
            from ..prompts import get_few_shot
            self.few_shot_list = get_few_shot()
        elif ablation == "level2":
            from ..chatbot_level_2 import chatbot
            from ..prompts import get_few_shot
            self.few_shot_list = get_few_shot()
        elif ablation == "level3":
            from ..chatbot_level_3 import chatbot
            from ..prompts import get_few_shot
            self.few_shot_list = get_few_shot()
        elif ablation == "level4":
            from ..chatbot_level_4 import chatbot
            from ..prompts import get_few_shot
            self.few_shot_list = get_few_shot()
        elif ablation == "level5":
            from ..chatbot_level_5 import chatbot
            from ..prompts import get_few_shot
            self.few_shot_list = get_few_shot()
        else:
            from ..chatbot import chatbot
            from ..prompts import get_few_shot
            self.few_shot_list = get_few_shot()

        self.chatbot = chatbot
        self.ctx_len = ctx_len
        self.model_name = get_default_llm_model(model_name)
        self.temperature = temperature
        self.api_config = api_config or {}

    def reset_session(self):
        self.context = None
        self.task = None
        self.generator = None
        self.last_action = None
        self.run_cnt = 0
        self.ended = False
        self.action_list = []

    def step_with_obs(self, obs, str_valid_actions):
        if self.ended:
            return None
        try:

            if self.run_cnt == 0:
                self.generator = self.chatbot(
                    system_prompt=self.system_description,
                    few_shot_list=self.few_shot_list,
                    task_name=self.expected_final_state,
                    init_obs=obs,
                    rule=self.rule_description,
                    valid_actions = str_valid_actions,
                    ctx_len=self.ctx_len,
                    model_name=self.model_name,
                    temperature=self.temperature,
                    api_config=self.api_config,
                    memory_bank=self.memory_bank if self.enable_memory else None,
                    memory_cfg=self.memory_cfg,
                    root_memories=self.root_memories,
                    context_token_limit=self.context_token_limit,
                )

                action = next(self.generator)
                self.last_action = action
                self.action_list.append(action)
            else:
                action = self.generator.send((obs, str_valid_actions))
                self.last_action = action
                self.action_list.append(action)
        except StopIteration as e:
            try:
                self.last_action = f"{e.value}"
                self.action_list.append(self.last_action)
                self.ended = True
                print(f"ALL Actions: {self.action_list}")
            except:
                pass
        self.run_cnt += 1
        console = Console()
        console.print(f'[yellow]Action: {self.last_action}[/yellow]')
        return self.last_action

    def finalize_episode(self, done: bool, obs: str = "", valid_actions=None, steps=None, max_steps=None):
        if not (
            self.use_recap_em
            or self.use_recap_gv
            or self.use_recap_pro
            or self.use_recap_skill
            or self.use_recap_exact_cache
            or self.use_recap_skill_compact
        ) or self.generator is None or self.ended:
            return
        payload = {
            "episode_terminal": True,
            "done": bool(done),
            "steps": steps,
            "max_steps": max_steps,
        }
        try:
            self.generator.send((obs, valid_actions or [], payload))
        except StopIteration as e:
            self.last_action = f"{e.value}"
            self.action_list.append(self.last_action)
            self.ended = True
            print(f"ALL Actions: {self.action_list}")
        except Exception as exc:
            print(f"Episode finalization failed: {exc}")

    def get_context_image(self):
        if self.context.root is None:
            return ""
        return draw_tree_image(self.context.root)
    
    def is_ended(self):
        return self.ended
