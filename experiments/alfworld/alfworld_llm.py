from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import openai
import tiktoken


_ENV_LOADED = False
DEFAULT_CONTEXT_TOKEN_LIMIT = 32000
DEFAULT_CONTEXT_RESERVE_TOKENS = 2048


def _manual_load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_local_env() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    candidates = [
        Path.cwd() / ".env",
        Path.cwd().parent / ".env",
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parents[1] / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    for path in candidates:
        _manual_load_dotenv(path)
    _ENV_LOADED = True


def get_model(default: str = "gpt-4o") -> str:
    load_local_env()
    return os.getenv("LLM_MODEL") or default


def get_context_token_limit(default: int = DEFAULT_CONTEXT_TOKEN_LIMIT) -> int:
    load_local_env()
    return int(os.getenv("LLM_CONTEXT_TOKEN_LIMIT", default))


def get_context_reserve_tokens(default: int = DEFAULT_CONTEXT_RESERVE_TOKENS) -> int:
    load_local_env()
    return int(os.getenv("LLM_CONTEXT_RESERVE_TOKENS", default))


def count_chat_tokens(messages: list[dict[str, str]], model: str) -> int:
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    tokens_per_message = 3
    tokens_per_name = 1
    total = 0
    for msg in messages:
        total += tokens_per_message
        for key, value in msg.items():
            total += len(enc.encode(str(value)))
            if key == "name":
                total += tokens_per_name
    return total + 3


def trim_history_to_token_budget(
    messages: list[dict[str, str]],
    model: str,
    budget: int | None = None,
    reserve_tokens: int | None = None,
) -> list[dict[str, str]]:
    budget = get_context_token_limit() if budget is None else int(budget)
    reserve_tokens = (
        get_context_reserve_tokens() if reserve_tokens is None else int(reserve_tokens)
    )
    if budget <= 0:
        return messages
    trimmed = list(messages)
    while len(trimmed) > 3:
        try:
            current_tokens = count_chat_tokens(trimmed, model)
        except Exception:
            break
        if current_tokens + reserve_tokens <= budget:
            break
        del trimmed[1:3]
        print("Trimmed history to fit within token budget.")
    return trimmed


def create_openai_client(api_config: dict[str, Any] | None = None) -> openai.OpenAI:
    load_local_env()
    api_config = api_config or {}
    kwargs: dict[str, Any] = {
        "api_key": os.getenv("OPENAI_API_KEY") or "EMPTY",
        "timeout": float(api_config.get("timeout", os.getenv("LLM_TIMEOUT", 300))),
        "max_retries": int(api_config.get("max_retries", os.getenv("LLM_MAX_RETRIES", 2))),
    }
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    return openai.OpenAI(**kwargs)


def build_completion_kwargs(
    messages: list[dict[str, str]],
    model: str | None = None,
    response_format: dict[str, str] | None = None,
    stop: list[str] | None = None,
) -> dict[str, Any]:
    load_local_env()
    model = model or get_model()
    max_tokens = int(os.getenv("LLM_MAX_TOKENS", 2048))
    try:
        prompt_tokens = count_chat_tokens(messages, model)
        max_tokens = min(max_tokens, max(1, get_context_token_limit() - prompt_tokens))
    except Exception:
        pass

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(os.getenv("LLM_TEMPERATURE", 0.7)),
        "top_p": float(os.getenv("LLM_TOP_P", 0.8)),
        "presence_penalty": float(os.getenv("LLM_PRESENCE_PENALTY", 1.5)),
        "max_tokens": max_tokens,
    }
    if stop is not None:
        kwargs["stop"] = stop
    if response_format is not None:
        kwargs["response_format"] = response_format

    if "qwen" in model.lower():
        kwargs["extra_body"] = {
            "top_k": int(os.getenv("LLM_TOP_K", 20)),
            "chat_template_kwargs": {"enable_thinking": False},
        }
    return kwargs
