from __future__ import annotations

import asyncio
import json
import os
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# app.common loads runtime.env at import time.
from app.common import ServiceHTTP, env_bool, env_float, env_int, env_value, log

LOCAL_LLM_PROVIDERS = {"ollama", "local"}
ONLINE_LLM_PROVIDERS = {"online"}
ONLINE_LLM_PROVIDER_OPENAI = "openai"
ONLINE_LLM_PROVIDER_ANTHROPIC = "anthropic"
SUPPORTED_ONLINE_LLM_PROVIDERS = {
    ONLINE_LLM_PROVIDER_OPENAI,
    ONLINE_LLM_PROVIDER_ANTHROPIC,
}
CHAT_COMPLETIONS_PATH = "/chat/completions"
RESPONSES_PATH = "/responses"
MESSAGES_PATH = "/messages"
MODELS_PATH = "/models"
ANTHROPIC_VERSION = "2023-06-01"


def normalize_provider(value: str) -> str:
    return value.strip().lower().replace("-", "_")


def provider_display_name(value: str) -> str:
    return value.replace("_", "-")


LLM_ENGINE = normalize_provider(env_value("LLM_ENGINE"))
LLM_ONLINE_PROVIDER = normalize_provider(
    env_value("LLM_ONLINE_PROVIDER", allow_empty=True, default="openai") or "openai"
)
LLM_ONLINE_PROVIDER_DISPLAY = provider_display_name(LLM_ONLINE_PROVIDER)
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = env_value("OLLAMA_MODEL", allow_empty=True)
OLLAMA_VLM_MODEL = env_value("OLLAMA_VLM_MODEL", allow_empty=True, default="")
LLM_MODEL = env_value("LLM_MODEL", allow_empty=True)
LLM_VLM_MODEL = env_value("LLM_VLM_MODEL", allow_empty=True, default="")
LLM_REASONING_EFFORT = env_value("LLM_REASONING_EFFORT", allow_empty=True, default="")
LLM_RESPONSES_DIALOGUE = env_bool("LLM_RESPONSES_DIALOGUE", False)
LLM_ONLINE_WEB_SEARCH = env_bool("LLM_ONLINE_WEB_SEARCH", False)
LLM_ONLINE_TIMEOUT_SECONDS = env_float("LLM_ONLINE_TIMEOUT_SECONDS", 15)
LLM_ONLINE_VLM_TIMEOUT_SECONDS = env_float("LLM_ONLINE_VLM_TIMEOUT_SECONDS", max(LLM_ONLINE_TIMEOUT_SECONDS, 30.0))
LLM_BASE_URL = env_value("LLM_BASE_URL", allow_empty=True).rstrip("/")
LLM_TEMPERATURE = env_float("LLM_TEMPERATURE")
LLM_TOP_P = env_float("LLM_TOP_P")
LLM_MAX_TOKENS = env_int("LLM_MAX_TOKENS")
LLM_MAX_TOKENS_FIELD = env_value("LLM_MAX_TOKENS_FIELD", allow_empty=True)
LLM_CONNECT_TIMEOUT_SECONDS = env_float("LLM_CONNECT_TIMEOUT_SECONDS")
LLM_TIMEOUT_SECONDS = env_float("LLM_TIMEOUT_SECONDS")
LLM_REACHABILITY_INTERVAL_SECONDS = 60.0
LLM_REACHABILITY_TIMEOUT_SECONDS = 5.0
OLLAMA_NUM_CTX = env_int("OLLAMA_NUM_CTX")
OLLAMA_NUM_THREAD = env_int("OLLAMA_NUM_THREAD")
OLLAMA_KEEP_ALIVE = env_value("OLLAMA_KEEP_ALIVE", allow_empty=True, default="30m")
INTENT_MODEL = env_value("INTENT_MODEL", allow_empty=True, default="")
INTENT_MAX_TOKENS = env_int("INTENT_MAX_TOKENS", default=48)
INTENT_NUM_CTX = env_int("INTENT_NUM_CTX", default=2048)
INTENT_TEMPERATURE = env_float("INTENT_TEMPERATURE", default=0)
INTENT_TIMEOUT_SECONDS = env_float("INTENT_TIMEOUT_SECONDS", default=15)
EMPTY_ANSWER_RESPONSE = env_value("EMPTY_ANSWER_RESPONSE")
SYSTEM_PROMPT = os.getenv("LLM_SYSTEM_PROMPT", "").strip()


HTTP = ServiceHTTP()


class Turn(BaseModel):
    question: str = Field(max_length=180)
    answer: str = Field(max_length=400)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    system_prompt: str | None = None
    images: list[str] = Field(default_factory=list, max_length=4)
    history: list[Turn] = Field(default_factory=list, max_length=8)


class IntentRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    system_prompt: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    answer: str
    route: str
    model: str | None = None
    latency_ms: int
    fallback: bool = False
    online_status: str | None = None


class HealthResponse(BaseModel):
    status: str
    provider: str
    model: str | None
    llm: str
    ollama: str
    online: bool
    online_status: str


class ReachabilityResponse(BaseModel):
    online: bool
    provider: str
    model: str | None
    status: str
    checked_at: float | None = None


class IntentResponse(BaseModel):
    fallback: bool = False
    online_status: str | None = None
    content: str
    route: str
    model: str
    latency_ms: int


INTENT_RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["blocked", "fixed_qa", "direction", "session_end", "invalid_input", "chat"]},
        "fixed_qa_id": {"type": ["string", "null"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["intent", "fixed_qa_id", "confidence"],
    "additionalProperties": False,
}


class LLMConfigError(Exception):
    pass


class LLMResponseError(Exception):
    def __init__(self, message: str, *, reason: str = "invalid_response") -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class LLMResult:
    answer: str
    route: str
    model: str | None
    fallback: bool = False
    online_status: str | None = None


@dataclass(frozen=True)
class LLMReachability:
    online: bool
    status: str
    checked_at: float | None = None


ONLINE_REACHABILITY = LLMReachability(online=False, status="not_checked")
ONLINE_REACHABILITY_TASK: asyncio.Task[None] | None = None


def anthropic_image_block(image: str) -> dict[str, Any]:
    if image.startswith("data:"):
        header, separator, data = image.partition(",")
        if separator and data:
            media_type = header[5:].split(";", 1)[0] or "image/jpeg"
            return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image}}


def anthropic_messages(
    message: str,
    *,
    images: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {"role": turn["role"], "content": turn["content"]}
        for turn in (history or [])
        if turn.get("role") in {"user", "assistant"} and isinstance(turn.get("content"), str)
    ]
    clean_images = [img.strip() for img in (images or []) if isinstance(img, str) and img.strip()]
    if clean_images:
        content: list[dict[str, Any]] = [{"type": "text", "text": message}]
        content.extend(anthropic_image_block(img) for img in clean_images)
        messages.append({"role": "user", "content": content})
    else:
        messages.append({"role": "user", "content": message})
    return messages


def anthropic_system_prompt(system_prompt: str | None, schema: dict[str, Any] | None) -> str:
    prompt = (system_prompt or SYSTEM_PROMPT).strip()
    if schema:
        schema_text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        instruction = (
            "只返回一个符合以下 JSON Schema 的 JSON 对象，不要输出 Markdown 代码块或任何额外文字：\n"
            + schema_text
        )
        prompt = f"{prompt}\n\n{instruction}" if prompt else instruction
    return prompt


def chat_messages(
    message: str,
    system_prompt: str | None = None,
    *,
    images: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
    format_style: str = "ollama",
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    prompt = (system_prompt or SYSTEM_PROMPT).strip()
    if prompt:
        messages.append({"role": "system", "content": prompt})
    if history:
        messages.extend(history)
    clean_images = [img.strip() for img in (images or []) if isinstance(img, str) and img.strip()]
    if clean_images and format_style == "openai":
        content: list[dict[str, Any]] = [{"type": "text", "text": message}]
        for img in clean_images:
            url = img if img.startswith("data:") else f"data:image/jpeg;base64,{img}"
            content.append({"type": "image_url", "image_url": {"url": url}})
        messages.append({"role": "user", "content": content})
    elif clean_images:
        raw_images = [img.split(",", 1)[1] if img.startswith("data:") and "," in img else img for img in clean_images]
        messages.append({"role": "user", "content": message, "images": raw_images})
    else:
        messages.append({"role": "user", "content": message})
    return messages


def provider_is_anthropic() -> bool:
    return LLM_ONLINE_PROVIDER == ONLINE_LLM_PROVIDER_ANTHROPIC


def online_base_url() -> str:
    base_url = LLM_BASE_URL
    for suffix in (CHAT_COMPLETIONS_PATH, RESPONSES_PATH, MESSAGES_PATH):
        if base_url.endswith(suffix):
            base_url = base_url[: -len(suffix)]
            break
    return base_url


def online_completion_url() -> str:
    if provider_is_anthropic():
        if LLM_BASE_URL.endswith(MESSAGES_PATH):
            return LLM_BASE_URL
        base_url = online_base_url()
        if not urlsplit(base_url).path.strip("/"):
            return f"{base_url}/v1{MESSAGES_PATH}"
        return f"{base_url}{MESSAGES_PATH}"
    if LLM_BASE_URL.endswith((CHAT_COMPLETIONS_PATH, RESPONSES_PATH)):
        return LLM_BASE_URL
    return f"{online_base_url()}{CHAT_COMPLETIONS_PATH}"


def online_api_key() -> str:
    return env_value("LLM_API_KEY", allow_empty=True)


def online_headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    api_key = online_api_key()
    if provider_is_anthropic():
        headers["anthropic-version"] = ANTHROPIC_VERSION
        if api_key:
            headers["x-api-key"] = api_key
    elif api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def provider_is_local() -> bool:
    return LLM_ENGINE in LOCAL_LLM_PROVIDERS


def provider_is_online() -> bool:
    return LLM_ENGINE in ONLINE_LLM_PROVIDERS


def require_online_config() -> str:
    if LLM_ONLINE_PROVIDER not in SUPPORTED_ONLINE_LLM_PROVIDERS:
        raise LLMConfigError("在线大模型只支持 LLM_ONLINE_PROVIDER=openai 或 anthropic。")
    if not LLM_MODEL:
        raise LLMConfigError("在线大模型未配置 LLM_MODEL。")
    base_url = online_base_url()
    if not base_url:
        raise LLMConfigError("在线大模型未配置 LLM_BASE_URL。")
    return base_url


def require_local_model(*, has_images: bool = False) -> str:
    if has_images and OLLAMA_VLM_MODEL:
        return OLLAMA_VLM_MODEL
    if not OLLAMA_MODEL:
        raise LLMConfigError("本地大模型未配置 OLLAMA_MODEL。")
    return OLLAMA_MODEL


def online_model(*, has_images: bool = False) -> str:
    return (LLM_VLM_MODEL or LLM_MODEL) if has_images else LLM_MODEL


def intent_model() -> str:
    return INTENT_MODEL or require_local_model()


def online_uses_responses_api() -> bool:
    return not provider_is_anthropic() and LLM_BASE_URL.endswith(RESPONSES_PATH)


def online_supports_structured_dialogue() -> bool:
    return online_uses_responses_api() or provider_is_anthropic()


def online_supports_web_search() -> bool:
    return online_uses_responses_api() or provider_is_anthropic()


def text_parts(items: list[Any]) -> list[str]:
    parts: list[str] = []
    for item in items:
        if isinstance(item, dict):
            text = item.get("text") or item.get("content")
            if isinstance(text, str):
                parts.append(text)
    return parts


def extract_online_answer(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if choices:
        message_data = choices[0].get("message") or {}
        content = message_data.get("content") or ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(text_parts(content))
        return str(content)

    anthropic_content = data.get("content")
    if isinstance(anthropic_content, list):
        text = "\n".join(
            block["text"]
            for block in anthropic_content
            if isinstance(block, dict)
            and block.get("type", "text") == "text"
            and isinstance(block.get("text"), str)
        )
        if text:
            return text

    output_text = data.get("output_text")
    if isinstance(output_text, str):
        return output_text

    parts: list[str] = []
    for item in data.get("output") or []:
        if not isinstance(item, dict) or item.get("type", "message") != "message":
            continue
        content = item.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(text_parts(content))
    return "\n".join(parts)


def response_json(response: httpx.Response) -> dict[str, Any]:
    # A Responses stream starts with metadata, not an answer. Only release
    # final text after successful completion, never partial or reasoning data.
    try:
        data = response.json()
    except ValueError:
        data = None
        deltas = []
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                event = json.loads(payload)
            except ValueError:
                raise LLMResponseError("Malformed response stream", reason="malformed_stream") from None
            if not isinstance(event, dict):
                raise LLMResponseError("Invalid response event", reason="invalid_event")
            kind = event.get("type")
            if kind in {"error", "response.failed", "response.incomplete"}:
                raise LLMResponseError("Online generation failed", reason="stream_failed")
            if kind == "response.output_text.delta" and isinstance(event.get("delta"), str):
                deltas.append(event["delta"])
            if kind == "response.completed":
                data = event.get("response")
                if isinstance(data, dict) and not data.get("output") and deltas:
                    data.setdefault("output_text", "".join(deltas))
                break
        if data is None:
            raise LLMResponseError("Incomplete response stream", reason="incomplete_stream")
    if (not isinstance(data, dict) or data.get("error") or data.get("type") == "error"
            or data.get("status") in {"failed", "incomplete"}):
        raise LLMResponseError("Invalid response", reason="api_error")
    return data


def strip_thinking(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


async def call_ollama_with_options(
    message: str,
    model: str,
    system_prompt: str | None = None,
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    num_ctx: int,
    timeout_seconds: float,
    response_format: dict[str, Any] | None = None,
    images: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
) -> str:
    payload = {
        "model": model,
        "messages": chat_messages(message, system_prompt, images=images, history=history, format_style="ollama"),
        "stream": False,
        "think": False,
        "options": {
            "num_ctx": num_ctx,
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": max_tokens,
            "num_thread": OLLAMA_NUM_THREAD,
        },
    }
    if response_format is not None:
        payload["format"] = response_format
    if OLLAMA_KEEP_ALIVE:
        payload["keep_alive"] = OLLAMA_KEEP_ALIVE
    timeout = httpx.Timeout(connect=LLM_CONNECT_TIMEOUT_SECONDS, read=timeout_seconds, write=10.0, pool=5.0)
    response = await HTTP.request("POST", f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=timeout)
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError:
        log(f"local Ollama request failed: model={model} status=http_{response.status_code}", level="warning")
        raise
    data = response.json()
    message_data = data.get("message") or {}
    answer = message_data.get("content") or data.get("response") or ""
    return strip_thinking(str(answer))


async def call_ollama(
    message: str,
    model: str,
    system_prompt: str | None = None,
    *,
    images: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
) -> str:
    return await call_ollama_with_options(
        message,
        model,
        system_prompt,
        temperature=LLM_TEMPERATURE,
        top_p=LLM_TOP_P,
        max_tokens=LLM_MAX_TOKENS,
        num_ctx=OLLAMA_NUM_CTX,
        timeout_seconds=LLM_TIMEOUT_SECONDS,
        images=images,
        history=history,
    )


async def call_intent_classifier(message: str, system_prompt: str) -> tuple[str, str]:
    model = intent_model()
    content = await call_ollama_with_options(
        message,
        model,
        system_prompt,
        temperature=INTENT_TEMPERATURE,
        top_p=1.0,
        max_tokens=INTENT_MAX_TOKENS,
        num_ctx=INTENT_NUM_CTX,
        timeout_seconds=INTENT_TIMEOUT_SECONDS,
        response_format=INTENT_RESULT_SCHEMA,
    )
    return content, model


async def call_online_llm(
    message: str, system_prompt: str | None = None, *,
    history: list[dict[str, str]] | None = None, schema: dict[str, Any] | None = None,
    images: list[str] | None = None,
) -> str:
    require_online_config()
    clean_images = [img.strip() for img in (images or []) if isinstance(img, str) and img.strip()]
    selected_model = online_model(has_images=bool(clean_images))
    if provider_is_anthropic():
        payload: dict[str, Any] = {
            "model": selected_model,
            "max_tokens": LLM_MAX_TOKENS,
            "messages": anthropic_messages(message, images=clean_images, history=history),
            "temperature": LLM_TEMPERATURE,
            "stream": False,
        }
        if LLM_ONLINE_WEB_SEARCH:
            payload["tools"] = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}]
        prompt = anthropic_system_prompt(system_prompt, schema)
        if prompt:
            payload["system"] = prompt
    elif online_uses_responses_api():
        turns: list[dict[str, Any]] = list(history or [])
        if clean_images:
            user_content: Any = [{"type": "input_text", "text": message}]
            for img in clean_images:
                url = img if img.startswith("data:") else f"data:image/jpeg;base64,{img}"
                user_content.append({"type": "input_image", "image_url": url})
            turns.append({"role": "user", "content": user_content})
        else:
            turns.append({"role": "user", "content": message})
        payload = {
            "model": selected_model, "input": turns, "stream": True, "store": False,
        }
        if LLM_ONLINE_WEB_SEARCH:
            payload["tools"] = [{"type": "web_search"}]
        if LLM_REASONING_EFFORT:
            payload["reasoning"] = {"effort": LLM_REASONING_EFFORT}
        prompt = (system_prompt or SYSTEM_PROMPT).strip()
        if prompt:
            payload["instructions"] = prompt
        if schema:
            payload["text"] = {"format": {
                "type": "json_schema", "name": "voice_reply", "strict": True, "schema": schema,
            }}
        if LLM_MAX_TOKENS_FIELD == "max_output_tokens":
            payload["max_output_tokens"] = LLM_MAX_TOKENS
    else:
        payload = {
            "model": selected_model,
            "messages": chat_messages(message, system_prompt, images=clean_images, history=history, format_style="openai"),
            "stream": False, "temperature": LLM_TEMPERATURE, "top_p": LLM_TOP_P,
        }
        if LLM_MAX_TOKENS_FIELD:
            payload[LLM_MAX_TOKENS_FIELD] = LLM_MAX_TOKENS
    base_timeout = LLM_ONLINE_VLM_TIMEOUT_SECONDS if clean_images else LLM_ONLINE_TIMEOUT_SECONDS
    read_timeout = max(base_timeout, 25.0) if (LLM_ONLINE_WEB_SEARCH and online_supports_web_search()) else base_timeout
    timeout = httpx.Timeout(connect=LLM_CONNECT_TIMEOUT_SECONDS, read=read_timeout,
                            write=15.0 if clean_images else 10.0, pool=5.0)
    response = await asyncio.wait_for(
        HTTP.request("POST", online_completion_url(), headers=online_headers(), json=payload, timeout=timeout),
        timeout=read_timeout,
    )
    response.raise_for_status()
    try:
        answer = strip_thinking(extract_online_answer(response_json(response)))
    except (ValueError, AttributeError, TypeError, IndexError, KeyError):
        raise LLMResponseError("Invalid online answer", reason="extract_failed") from None
    private = (online_api_key(), urlsplit(LLM_BASE_URL).hostname)
    if not answer:
        raise LLMResponseError("Unusable online answer", reason="empty_answer")
    if any(value and value.casefold() in answer.casefold() for value in private):
        raise LLMResponseError("Unusable online answer", reason="private_leak")
    return answer


ONLINE_FAILURES = (httpx.HTTPError, asyncio.TimeoutError, LLMConfigError, LLMResponseError)


def fallback_status(exc: Exception) -> str:
    # Exception strings, headers and error bodies may expose private connection details.
    if isinstance(exc, httpx.HTTPStatusError):
        return f"http_{exc.response.status_code}"
    if isinstance(exc, (httpx.TimeoutException, asyncio.TimeoutError)):
        return "timeout"
    if isinstance(exc, LLMResponseError):
        return "invalid_response"
    return "request_failed"


def fallback_log_label(exc: Exception, status: str) -> str:
    if isinstance(exc, LLMResponseError) and exc.reason and exc.reason != status:
        return f"{status}:{exc.reason}"
    return status


async def call_local_result(
    message: str,
    *,
    system_prompt: str | None = None,
    fallback: bool = False,
    online_status: str | None = None,
    images: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
) -> LLMResult:
    model = require_local_model(has_images=bool(images))
    answer = await call_ollama(message, model, system_prompt, images=images, history=history)
    return LLMResult(answer=answer, route="local", model=model, fallback=fallback, online_status=online_status)


async def call_online_result(
    message: str,
    system_prompt: str | None = None,
    *,
    images: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
) -> LLMResult:
    answer = await call_online_llm(message, system_prompt, images=images, history=history)
    return LLMResult(
        answer=answer,
        route="online",
        model=online_model(has_images=bool(images)),
        online_status="ok",
    )


async def call_llm(
    message: str,
    system_prompt: str | None = None,
    *,
    images: list[str] | None = None,
    history: list[dict[str, str]] | None = None,
) -> LLMResult:
    if provider_is_local():
        return await call_local_result(message, system_prompt=system_prompt, images=images, history=history)
    if provider_is_online():
        try:
            return await call_online_result(message, system_prompt, images=images, history=history)
        except ONLINE_FAILURES as exc:
            status = fallback_status(exc)
            log(f"online LLM unavailable ({fallback_log_label(exc, status)}), using local model", level="warning")
            return await call_local_result(
                message,
                system_prompt=system_prompt,
                fallback=True,
                online_status=status,
                images=images,
                history=history,
            )
    raise LLMConfigError("未配置 LLM_ENGINE。")


async def check_ollama_health() -> str:
    try:
        response = await HTTP.request("GET", f"{OLLAMA_BASE_URL}/api/tags", timeout=3.0)
        return "ok" if response.is_success else f"http_{response.status_code}"
    except httpx.HTTPError:
        return "unreachable"


async def probe_online_health() -> LLMReachability:
    try:
        base_url = require_online_config()
    except LLMConfigError as exc:
        return LLMReachability(online=False, status=f"config_error:{exc}", checked_at=time.time())

    try:
        response = await HTTP.request("GET", f"{base_url}{MODELS_PATH}", headers=online_headers(), timeout=LLM_REACHABILITY_TIMEOUT_SECONDS)
        status = "ok" if response.is_success else f"http_{response.status_code}"
        return LLMReachability(online=response.is_success, status=status, checked_at=time.time())
    except httpx.HTTPError:
        return LLMReachability(online=False, status="unreachable", checked_at=time.time())


async def online_reachability_loop() -> None:
    global ONLINE_REACHABILITY

    interval = max(0.5, LLM_REACHABILITY_INTERVAL_SECONDS)
    while True:
        await asyncio.sleep(interval)
        ONLINE_REACHABILITY = await probe_online_health()


async def start_online_reachability_loop() -> None:
    global ONLINE_REACHABILITY_TASK, ONLINE_REACHABILITY
    log(
        f"llm service ready: engine={LLM_ENGINE} "
        f"online_provider={LLM_ONLINE_PROVIDER_DISPLAY} local_model={OLLAMA_MODEL or 'unset'}"
    )
    if provider_is_online():
        ONLINE_REACHABILITY = await probe_online_health()
        ONLINE_REACHABILITY_TASK = asyncio.create_task(online_reachability_loop())


async def stop_online_reachability_loop() -> None:
    if ONLINE_REACHABILITY_TASK is None:
        return
    ONLINE_REACHABILITY_TASK.cancel()
    try:
        await ONLINE_REACHABILITY_TASK
    except asyncio.CancelledError:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with HTTP:
        await start_online_reachability_loop()
        try:
            yield
        finally:
            await stop_online_reachability_loop()


app = FastAPI(title="Chat2Me LLM", version=os.getenv("APP_VERSION", "dev"), lifespan=lifespan)


@app.get("/llm/reachability", response_model=ReachabilityResponse)
async def llm_reachability() -> ReachabilityResponse:
    if not provider_is_online():
        return ReachabilityResponse(
            online=False,
            provider=LLM_ENGINE or "unconfigured",
            model=LLM_MODEL or None,
            status="online_provider_disabled",
        )

    reachability = ONLINE_REACHABILITY
    return ReachabilityResponse(
        online=reachability.online,
        provider=LLM_ONLINE_PROVIDER_DISPLAY,
        model=LLM_MODEL or None,
        status=reachability.status,
        checked_at=reachability.checked_at,
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    ollama_status = await check_ollama_health()
    reachability = ONLINE_REACHABILITY
    if provider_is_online():
        status = "ok" if reachability.online or ollama_status == "ok" else "degraded"
        return HealthResponse(
            status=status,
            provider=LLM_ONLINE_PROVIDER_DISPLAY,
            model=LLM_MODEL or None,
            llm=reachability.status,
            ollama=ollama_status,
            online=reachability.online,
            online_status=reachability.status,
        )

    status = "ok" if ollama_status == "ok" else "degraded"
    return HealthResponse(
        status=status,
        provider=LLM_ENGINE,
        model=OLLAMA_MODEL or None,
        llm=ollama_status,
        ollama=ollama_status,
        online=False,
        online_status="online_provider_disabled",
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    started_at = time.perf_counter()
    history = [
        entry
        for turn in request.history
        for entry in (
            {"role": "user", "content": turn.question},
            {"role": "assistant", "content": turn.answer},
        )
    ] or None
    try:
        result = await call_llm(
            request.message.strip(),
            request.system_prompt,
            images=request.images or None,
            history=history,
        )
    except LLMConfigError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except LLMResponseError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail="模型生成失败。") from exc
    except httpx.ReadTimeout as exc:
        raise HTTPException(status_code=504, detail="大模型生成超时。") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="大模型服务不可用。") from exc

    return ChatResponse(
        answer=result.answer or EMPTY_ANSWER_RESPONSE,
        route=result.route,
        model=result.model,
        latency_ms=int((time.perf_counter() - started_at) * 1000),
        fallback=result.fallback,
        online_status=result.online_status,
    )


class DialogueRequest(IntentRequest):
    history: list[Turn] = Field(default_factory=list, max_length=8)
    choices: list[str] = Field(max_length=128)
    vision_enabled: bool = False


def strip_json_fence(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def extract_json_dict(text: str) -> tuple[dict[str, Any] | None, str, bool]:
    cleaned = strip_json_fence(text)
    if not cleaned:
        return None, "", False
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data, cleaned, True
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            data, _ = decoder.raw_decode(cleaned, index)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data, cleaned, False
    return None, cleaned, False


@app.post("/dialogue", response_model=IntentResponse)
async def dialogue(request: DialogueRequest) -> IntentResponse:
    online = provider_is_online() and LLM_RESPONSES_DIALOGUE and online_supports_structured_dialogue()
    if not provider_is_local() and not online:
        raise HTTPException(status_code=409, detail="Structured dialogue disabled")
    started = time.perf_counter()
    model = require_local_model()
    route_enum = ["chat", "direction", "session_end", "blocked"]
    if request.vision_enabled:
        route_enum.append("vision")
    route_enum.extend(request.choices)
    schema = {
        "type": "object",
        "properties": {
            "route": {"type": "string", "enum": route_enum},
            "tone": {"type": "string", "enum": ["neutral", "happy", "curious", "gentle", "surprised", "confused", "celebrate"]},
            "answer": {"type": "string"},
        },
        "required": ["route", "tone", "answer"],
        "additionalProperties": False,
    }
    status = None
    if online:
        history = [entry for turn in request.history for entry in (
            {"role": "user", "content": turn.question},
            {"role": "assistant", "content": turn.answer},
        )]
        try:
            raw_content = await call_online_llm(request.message, request.system_prompt, history=history, schema=schema)
            data, cleaned, exact_json = extract_json_dict(raw_content)
            if data is None:
                raise LLMResponseError("Invalid dialogue", reason="invalid_json")
            route = data.get("route")
            if route not in schema["properties"]["route"]["enum"]:
                raise LLMResponseError("Invalid dialogue", reason="invalid_route")
            raw_tone = data.get("tone")
            tone_valid = raw_tone in schema["properties"]["tone"]["enum"]
            tone = raw_tone if tone_valid else "neutral"
            raw_answer = data.get("answer")
            answer_normalized = False
            if raw_answer is None and route != "chat":
                raw_answer = ""
                answer_normalized = True
            if not isinstance(raw_answer, str) or (route == "chat" and not raw_answer.strip()):
                raise LLMResponseError("Invalid dialogue", reason="empty_chat_answer")
            if exact_json and tone_valid and not answer_normalized:
                content = cleaned
            else:
                content = json.dumps(
                    {"route": route, "tone": tone, "answer": raw_answer},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            return IntentResponse(content=content, route="online", model=LLM_MODEL, online_status="ok",
                                  latency_ms=int((time.perf_counter() - started) * 1000))
        except ONLINE_FAILURES as exc:
            status = fallback_status(exc)
            log(f"online dialogue unavailable ({fallback_log_label(exc, status)}), using local model", level="warning")
    message = request.message
    if request.history:
        prior = request.history[-1]
        message = ("上一轮记录（仅供理解指代）：" + json.dumps(prior.model_dump(), ensure_ascii=False)
                   + "\n本轮问题：" + message)
    try:
        content = await call_ollama_with_options(
            message, model, request.system_prompt, temperature=LLM_TEMPERATURE,
            top_p=LLM_TOP_P, max_tokens=LLM_MAX_TOKENS, num_ctx=OLLAMA_NUM_CTX,
            timeout_seconds=LLM_TIMEOUT_SECONDS, response_format=schema,
        )
    except (httpx.HTTPError, LLMResponseError) as exc:
        raise HTTPException(status_code=502, detail="Local dialogue failed") from exc
    return IntentResponse(content=content, route="local", model=model, fallback=online, online_status=status,
                          latency_ms=int((time.perf_counter() - started) * 1000))


@app.post("/intent", response_model=IntentResponse)
async def intent(request: IntentRequest) -> IntentResponse:
    started_at = time.perf_counter()
    try:
        content, model = await call_intent_classifier(request.message.strip(), request.system_prompt)
    except LLMConfigError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail="模型生成失败。") from exc
    except httpx.ReadTimeout as exc:
        raise HTTPException(status_code=504, detail="意图理解超时。") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="本地意图模型不可用。") from exc

    return IntentResponse(
        content=content,
        route="local_intent",
        model=model,
        latency_ms=int((time.perf_counter() - started_at) * 1000),
    )
