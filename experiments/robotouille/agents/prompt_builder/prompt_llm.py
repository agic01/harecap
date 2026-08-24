"""
This module acts as a wrapper for LLMs including
- OpenAI GPTs
- Google Gemini
- Anthropic Claude
- HuggingFace's transformers pipeline for Open LLMs
"""
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import json

import openai
from openai.types.chat.chat_completion import ChatCompletion
OPENAI_MODELS = []

import google.generativeai as genai

import anthropic # API key automatically retrieved from ANTHROPIC_API_KEY
ANTHROPIC_MODELS = [
        "claude-3-5-sonnet-20240620",
        "claude-3-opus-20240229",
        "claude-3-sonnet-20240229",
        "claude-3-haiku-20240307"
    ]

from utils.llm_provider import (
    create_openai_client,
    get_chat_completion_extra_body,
    get_default_llm_model,
    get_openai_api_key,
    load_local_env,
)

load_local_env()
openai.api_key = get_openai_api_key()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

GPT_COST_ESTIMATOR_PATH = Path(__file__).resolve().parent / "gpt-cost-estimator"
if str(GPT_COST_ESTIMATOR_PATH) not in sys.path:
    sys.path.insert(0, str(GPT_COST_ESTIMATOR_PATH))

from gpt_cost_estimator import CostEstimator

import transformers
import torch

import logging
logger = logging.getLogger(__name__)

LOADED_PIPELINES = {}

TOKENIZER_PATH_ENV_KEYS = (
    "LLM_TOKENIZER_PATH",
    "QWEN_TOKENIZER_PATH",
    "HF_TOKENIZER_PATH",
    "TOKENIZER_PATH",
)

# Tokenizer paths are deployment-specific. Configure one of
# TOKENIZER_PATH_ENV_KEYS instead of committing an absolute model path.
HF_TOKENIZER_ALIASES = {}


def _model_key(model):
    value = str(model or "").strip().split("/")[-1].lower()
    return value.replace("_", "-")


def _is_qwen_model(model):
    return "qwen" in str(model or "").lower()


def _message_content_to_text(content):
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, sort_keys=True)


def _normalize_messages_for_tokenizer(messages):
    normalized = []
    for msg in messages:
        normalized.append(
            {
                "role": str(msg.get("role", "user")),
                "content": _message_content_to_text(msg.get("content", "")),
            }
        )
    return normalized


def _candidate_hf_tokenizers(model):
    for env_key in TOKENIZER_PATH_ENV_KEYS:
        env_value = os.getenv(env_key)
        if env_value:
            yield env_value
    alias = HF_TOKENIZER_ALIASES.get(_model_key(model))
    if alias:
        yield alias
    if model:
        yield str(model)


@lru_cache(maxsize=16)
def _load_hf_tokenizer(model):
    for candidate in _candidate_hf_tokenizers(model):
        candidate_path = Path(candidate)
        if candidate_path.is_absolute() and not candidate_path.exists():
            continue
        try:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(
                candidate,
                trust_remote_code=True,
                local_files_only=True,
            )
        except Exception:
            continue
    return None


def _rough_chat_token_count(messages):
    total = 8
    for msg in messages:
        content = _message_content_to_text(msg.get("content", ""))
        role = str(msg.get("role", "user"))
        total += max(1, (len(role) + len(content) + 1) // 2) + 12
    return total


def count_chat_tokens(messages, model):
    """Count chat-template tokens for local OpenAI-compatible chat models."""
    normalized_messages = _normalize_messages_for_tokenizer(messages)
    hf_tokenizer = _load_hf_tokenizer(model)
    if hf_tokenizer is not None:
        try:
            return len(
                hf_tokenizer.apply_chat_template(
                    normalized_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
        except Exception:
            total = 8
            for msg in normalized_messages:
                total += len(hf_tokenizer.encode(msg["role"], add_special_tokens=False))
                total += len(hf_tokenizer.encode(msg["content"], add_special_tokens=False))
                total += 12
            return total

    if _is_qwen_model(model):
        return _rough_chat_token_count(normalized_messages)
    return _rough_chat_token_count(normalized_messages)


def _coerce_int(value, default=None):
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def trim_messages_to_token_budget(messages, model, budget, reserve_tokens=2048):
    if not budget:
        return messages
    budget = int(budget)
    reserve_tokens = int(reserve_tokens or 0)
    trimmed = list(messages)
    while len(trimmed) > 2:
        current_tokens = count_chat_tokens(trimmed, model)
        if current_tokens + reserve_tokens <= budget:
            break
        # Preserve the leading instruction/example context and the latest user
        # turn; drop older dialogue/example pairs first.
        if len(trimmed) > 3:
            del trimmed[2 : min(len(trimmed) - 1, 4)]
        else:
            del trimmed[1:2]
        print(
            "Trimmed messages to fit within token budget "
            f"({current_tokens}+{reserve_tokens}>{budget})."
        )
    return trimmed


def is_context_overflow_error(error):
    message = str(error).lower()
    return (
        getattr(error, "code", None) == "context_length_exceeded"
        or "maximum context length" in message
        or "maximum model length" in message
        or "context length" in message
        or "token indices sequence length" in message
    )

def get_openai_llms():
    """Returns the available OpenAI-compatible models for the Chat API.

    Returns:
        openai_llm_names (List[str])
            The available OpenAI-compatible LLMs for the Chat API.
    """
    global OPENAI_MODELS
    if len(OPENAI_MODELS) == 0:
        try:
            client = create_openai_client()
            openai_models = client.models.list()
            OPENAI_MODELS = [model.id for model in openai_models]
        except Exception:
            OPENAI_MODELS = []
    return OPENAI_MODELS

def convert_to_google_message(messages):
    """Converts the messages to the Google format.

    Parameters:
        messages (List[Dict[str, str]])
            The messages to convert to the Google format.
    
    Returns:
        google_messages (List[Dict[str, str]])
            The messages in the Google format.
    """
    system_msg = messages[0]
    google_messages = [
        {
            "role": "user", 
            "parts": f"{system_msg['content']}\n{messages[1]['content']}"
        }
    ]
    for message in messages[2:]:
        role = "model" if message["role"] == "assistant" else "user"
        google_messages.append({"role": role, "parts": message["content"]})
    return google_messages

def convert_to_alternating_role_messages(messages):
    """Converts the messages to alternating role messages.

    Enforces that messages are in alternating user-assistant roles. This is
    used for Anthropic's chat API and open-source LLMs like LLama2.

    Parameters:
        messages (List[Dict[str, str]])
            The messages to convert to alternating role messages.
    
    Returns:
        alternating_role_messages (List[Dict[str, str]])
            The messages in alternating role messages.
    """
    new_messages = [messages[0]]
    last_role = messages[0]["role"]
    for message in messages[1:]:
        if last_role == message["role"]:
            new_messages[-1]["content"] += f"\n{message['content']}"
        else:
            new_messages.append(message)
        last_role = message["role"]
    return new_messages

@CostEstimator()
def call_openai_chat(messages=None, model=None, temperature=0.0, max_attempts=10, sleep_time=5, **kwargs):
    """Sends chat messages to OpenAI's chat API and returns a response if successful.

    This function will raise BadRequestError if the request to the OpenAI API is invalid to handle
    the error in the policy.

    Parameters:
        messages (list)
            A list of dictionaries containing the messages to query the LLM with
        model (str)
            The LLM model to use. Defaults to the model configured in `.env`.
        temperature (float)
            The LLM temperature to use. Defaults to 0. Note that a temperature of 0 does not 
            guarantee the same response (https://community.openai.com/t/why-the-api-output-is-inconsistent-even-after-the-temperature-is-set-to-0/329541/9).
        max_attempts (int)
            The number of attempts to query the LLM before giving up
        sleep_time (int)
            The number of seconds to sleep after a failed query before requerying

    Returns:
        response (Optional[dict])
            The response from OpenAI's chat API, if any.
    
    Raises:
        AssertionError
            If the OpenAI API key is invalid
        openai.BadRequestError
            If the request to the OpenAI API is invalid
    """
    api_config = kwargs.get("api") or kwargs.get("deepseek")
    context_token_limit = _coerce_int(kwargs.get("context_token_limit"))
    client = create_openai_client(api_config)
    if messages is None:
        messages = []
    messages = list(messages)
    model = get_default_llm_model(model)
    configured_max_tokens = _coerce_int((api_config or {}).get("max_tokens"))
    reserve_tokens = configured_max_tokens or _coerce_int(kwargs.get("completion_tokens"), 2048)
    messages = trim_messages_to_token_budget(
        messages,
        model,
        context_token_limit,
        reserve_tokens=reserve_tokens,
    )

    num_attempts = 0
    response = None
    while response is None and num_attempts < max_attempts:
        try:
            completion_kwargs = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
            }
            if api_config:
                if configured_max_tokens is not None:
                    max_tokens = configured_max_tokens
                    if context_token_limit:
                        prompt_tokens_for_cap = count_chat_tokens(messages, model)
                        max_tokens = min(
                            max_tokens,
                            max(1, context_token_limit - prompt_tokens_for_cap),
                        )
                    completion_kwargs["max_tokens"] = max_tokens
                if api_config.get("top_p") is not None:
                    completion_kwargs["top_p"] = float(api_config["top_p"])
                if api_config.get("presence_penalty") is not None:
                    completion_kwargs["presence_penalty"] = float(api_config["presence_penalty"])
            extra_body = get_chat_completion_extra_body(model, api_config)
            if extra_body:
                completion_kwargs["extra_body"] = extra_body
            response = client.chat.completions.create(**completion_kwargs)
        except openai.BadRequestError as e:
            if is_context_overflow_error(e) and context_token_limit and len(messages) > 2:
                if len(messages) > 4:
                    del messages[2:4]
                else:
                    del messages[1:2]
                num_attempts += 1
                continue
            raise e # Reraise the error for the policy to handle
        except openai.OpenAIError as e:
            assert not isinstance(e, openai.AuthenticationError), "Invalid OpenAI-compatible API key"
            print(e)
            print(f"API Error #{num_attempts+1}: Sleeping...")
            time.sleep(sleep_time)
            num_attempts += 1
    return response

def combine_successive_role_messages(messages):
    """Combines successive role messages into a single message.

    LLM models like Llama-2 only allow user/assistant/user/assistant/... message order. This
    function formats the messages to comply with this requirement.

    Parameters:
        messages (List[Dict[str, str]])
            The messages to combine.

    Returns:
        new_messages (List[Dict[str, str]])
            The messages with successive role messages combined.
    """
    new_messages = [messages[0]]
    last_role = None
    for message in messages[1:]:
        if last_role == message["role"]:
            new_messages[-1]["content"] += f"\n{message['content']}"
        else:
            new_messages.append(message)
        last_role = message["role"]
    return new_messages

def reset_accumulated_cost():
    """Resets the accumulated cost of the OpenAI API calls.
    
    Side Effects:
        - The accumulated cost of the OpenAI API calls is reset.
    """
    CostEstimator.reset()

def get_accumulated_cost():
    """Returns the accumulated cost of the OpenAI API calls.

    Returns:
        accumulated_cost (float)
            The accumulated cost of the OpenAI API calls.
    """
    return CostEstimator().get_total_cost()

def prompt_llm(user_prompt, messages, model, temperature, history=[], **kwargs):
    """Prompt an LLM with the given prompt and return the response.

    Parameters:
        user_prompt (str)
            The user prompt to parse.
        messages (List[Dict[str, str]])
            The messages to query the LLM with.
        model (str)
            The LLM model to use.
        temperature (float)
            The LLM temperature to use.
        history (List[Dict[str, str]])
            The history of alternating user-assistant messages to query the LLM with.
        kwargs (Dict[str, any])
            Optional parameters for LLM querying such as:
                max_attempts (int)
                    The number of attempts to query the LLM before giving up
                sleep_time (int)
                    The number of seconds to sleep after a failed query before requerying
                debug (bool)
                    Whether or not to mock an LLM response
                mock (bool)
                    Whether or not to send a mock respones with gpt_cost_estimator
                completion_tokens (int)
                    The number of completion tokens to mock query the LLM with.

    Returns:
        response (Optional[dict])
            The response from OpenAI's chat API, if any.
    
    Raises:
        AssertionError
            If the prompt YAML is invalid.
        NotImplementedError
            - If the prompt parsing version is not supported.
            - If the data tag is not implemented.
    """
    debug = kwargs.get('debug', False)
    if debug:
        response = input("Please input the mocked LLM response: ")
    elif get_openai_api_key() or model in get_openai_llms():
        messages = messages.copy()
        if history:
            assert len(history) % 2 == 0, "History must have an even number of messages"
            for i, message in enumerate(history):
                role = "user" if i % 2 == 0 else "assistant"
                messages.append({"role": role, "content": message})
        messages.append({"role": "user", "content": user_prompt})
        api_config = kwargs.get("api") or kwargs.get("deepseek")
        configured_max_tokens = _coerce_int((api_config or {}).get("max_tokens"))
        reserve_tokens = configured_max_tokens or _coerce_int(kwargs.get("completion_tokens"), 2048)
        messages = trim_messages_to_token_budget(
            messages,
            get_default_llm_model(model),
            _coerce_int(kwargs.get("context_token_limit")),
            reserve_tokens=reserve_tokens,
        )
        
        
        # ADD
        with open("./chat_messages_log.json", "w") as f:
            f.write(json.dumps(messages) + "\n")
        
        
        response = call_openai_chat(
            messages=messages,
            model=model,
            temperature=temperature,
            **kwargs
        )
        logger.info(f"LLM Accumulated Cost: ${get_accumulated_cost()}")
        if isinstance(response, ChatCompletion):
            prompt_tokens = response.usage.prompt_tokens
            logger.info(f"Prompt Tokens: {prompt_tokens}")
            completion_tokens = response.usage.completion_tokens
            logger.info(f"Completion Tokens: {completion_tokens}")
            response = response.choices[0].message.content
        elif isinstance(response, dict):
            # Mocked response
            response = response['choices'][0]['message']['content']
    elif f"models/{model}" in [m.name for m in genai.list_models()]:
        google_model = genai.GenerativeModel(model)
        google_messages = convert_to_google_message(messages)
        chat = google_model.start_chat(history=google_messages)
        response = chat.send_message(user_prompt)
        response = response.text
    elif model in ANTHROPIC_MODELS:
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        system_msg = messages[0]["content"]
        anthropic_messages = convert_to_alternating_role_messages(messages[1:])
        anthropic_messages.append({"role": "user", "content": user_prompt})
        response = client.messages.create(
            model=model,
            max_tokens=2048,
            system=system_msg,
            messages=anthropic_messages
        )
        response = response.content[0].text
    else:
        # Open LLM
        client = openai.Client(base_url="http://127.0.0.1:30000/v1", api_key="None") # SGLang
        
        if "Llama-2" in model or "Llama-3.1" in model:
            # Alternating conversation roles
            messages = combine_successive_role_messages(messages)
        elif "google" in model:
            # Alternating conversation roles
            messages = combine_successive_role_messages(messages)
            # Combine system message into first user message
            combined_system_msg = f"{messages[0]['content']}\n{messages[1]['content']}"
            messages = [{"role": "user", "content": combined_system_msg}] + messages[2:]
        messages.append({"role": "user", "content": user_prompt})

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature
        )
        response = response.choices[0].message.content
    return response
