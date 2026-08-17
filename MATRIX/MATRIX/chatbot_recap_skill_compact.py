"""Compact-writeback variant of canonical ReCAP skill grounding."""

from __future__ import annotations

from typing import List

from .chatbot_recap_skill import chatbot as _base_chatbot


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
    """Run HaReCAP with compact skill writeback.

    It uses the same frozen skill library and grounding policy as
    ``chatbot_recap_skill``.  The only difference is that the history writeback
    records the executed cached action without repeating the latest observation.
    The normal ReCAP backtracking prompt already carries that observation.
    """

    cfg = dict(memory_cfg or {})
    cfg["mode"] = "recap_skill_compact"
    cfg["skill_writeback_include_observation"] = False
    return _base_chatbot(
        system_prompt=system_prompt,
        few_shot_list=few_shot_list,
        task_name=task_name,
        init_obs=init_obs,
        rule=rule,
        valid_actions=valid_actions,
        ctx_len=ctx_len,
        model_name=model_name,
        temperature=temperature,
        api_config=api_config,
        memory_bank=memory_bank,
        memory_cfg=cfg,
        root_memories=root_memories,
        context_token_limit=context_token_limit,
    )
