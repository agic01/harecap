import os
from pathlib import Path
from typing import Any, Optional
import openai

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


_ENV_LOADED = False
_DEFAULT_LLM_MODEL = "gpt-4o"
_DEEPSEEK_BASE_URL_MARKER = "api.deepseek.com"


def _manual_load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def load_local_env() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return

    repo_dotenv = Path(__file__).resolve().parents[3] / ".env"
    dotenv_path = Path.cwd() / ".env"
    if not dotenv_path.exists() and repo_dotenv.exists():
        dotenv_path = repo_dotenv
    if load_dotenv is not None:
        load_dotenv(dotenv_path=dotenv_path, override=False)
    else:
        _manual_load_dotenv(dotenv_path)
    _ENV_LOADED = True


def get_openai_api_key() -> Optional[str]:
    load_local_env()
    return os.getenv("OPENAI_API_KEY")


def get_openai_base_url() -> Optional[str]:
    load_local_env()
    return os.getenv("OPENAI_BASE_URL")


def get_default_llm_model(model_name: Optional[str] = None) -> str:
    load_local_env()
    configured_model = os.getenv("LLM_MODEL")
    if model_name and not (model_name == _DEFAULT_LLM_MODEL and configured_model):
        return model_name
    return configured_model or model_name or _DEFAULT_LLM_MODEL


def using_deepseek_official() -> bool:
    base_url = get_openai_base_url() or ""
    return _DEEPSEEK_BASE_URL_MARKER in base_url


def _get_deepseek_api_config(api_config: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not api_config:
        return {}
    if "deepseek" in api_config:
        return api_config.get("deepseek") or {}
    return api_config


def _get_provider_name(model_name: Optional[str], api_config: Optional[dict[str, Any]]) -> str:
    api_config = api_config or {}
    provider = str(api_config.get("provider", "auto")).lower()
    if provider != "auto":
        return provider
    model = get_default_llm_model(model_name).lower()
    if "qwen" in model:
        return "qwen"
    if using_deepseek_official() and model.startswith("deepseek-"):
        return "deepseek"
    return "openai"


def _get_qwen_api_config(api_config: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not api_config:
        return {}
    return api_config.get("qwen") or {}


def get_chat_completion_extra_body(
    model_name: Optional[str] = None,
    api_config: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Provider-specific OpenAI-compatible request extensions."""
    model = get_default_llm_model(model_name)
    provider = _get_provider_name(model, api_config)
    if provider == "deepseek" and using_deepseek_official() and model.startswith("deepseek-"):
        deepseek_config = _get_deepseek_api_config(api_config)
        thinking = deepseek_config.get("thinking")
        if thinking in (None, "default", "auto"):
            return None
        if isinstance(thinking, bool):
            thinking = "enabled" if thinking else "disabled"
        if isinstance(thinking, str):
            return {"thinking": {"type": thinking}}
        if isinstance(thinking, dict):
            return {"thinking": thinking}
    if provider == "qwen":
        qwen_config = _get_qwen_api_config(api_config)
        extra_body = {}
        if qwen_config.get("top_k") is not None:
            extra_body["top_k"] = int(qwen_config["top_k"])
        chat_template_kwargs = qwen_config.get("chat_template_kwargs")
        if chat_template_kwargs:
            extra_body["chat_template_kwargs"] = dict(chat_template_kwargs)
        elif qwen_config.get("enable_thinking") is not None:
            extra_body["chat_template_kwargs"] = {
                "enable_thinking": bool(qwen_config["enable_thinking"])
            }
        return extra_body or None
    return None


def get_chat_completion_response_format(
    api_config: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    if not api_config:
        return None
    response_format = api_config.get("response_format")
    if response_format in (None, "none", "default"):
        return None
    if isinstance(response_format, str):
        return {"type": response_format}
    if isinstance(response_format, dict):
        return response_format
    return None


def create_openai_client(api_config: Optional[dict[str, Any]] = None) -> openai.OpenAI:
    kwargs = {}
    api_config = api_config or {}
    api_key = get_openai_api_key()
    base_url = get_openai_base_url()
    timeout = api_config.get("timeout", 60)
    max_retries = api_config.get("max_retries", 2)

    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    kwargs["timeout"] = float(timeout)
    kwargs["max_retries"] = int(max_retries)

    return openai.OpenAI(**kwargs)


def get_langchain_openai_kwargs(api_config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    kwargs = {}
    api_config = api_config or {}
    api_key = get_openai_api_key()
    base_url = get_openai_base_url()
    timeout = api_config.get("timeout")
    max_retries = api_config.get("max_retries")

    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    if timeout is not None:
        kwargs["timeout"] = float(timeout)
    if max_retries is not None:
        kwargs["max_retries"] = int(max_retries)
    return kwargs
