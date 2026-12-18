"""Offline checks for authenticated Responses conversations. No network or local credentials."""
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import BackgroundTasks

from test_motion_integration import ROOT, core, load_module, run
from test_v2 import voice


@pytest.fixture
def online(core, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "fixture-token")
    module = load_module("test_responses_llm", ROOT / "services/llm/app/main.py")
    for name, value in {
        "LLM_ENGINE": "online", "LLM_RESPONSES_DIALOGUE": True,
        "LLM_BASE_URL": "https://placeholder.invalid/responses", "LLM_MODEL": "test-model",
        "LLM_REASONING_EFFORT": "medium",
    }.items():
        monkeypatch.setattr(module, name, value)
    return module


def events(*items):
    return httpx.Response(200, request=httpx.Request("POST", "https://placeholder.invalid"),
                          text="".join("data: "+json.dumps(item)+"\n\n" for item in items))


def request_data(module):
    return module.DialogueRequest(
        message="What was my choice?", system_prompt="Reply naturally", choices=["identity"],
        history=[{"question": "我选蓝莓", "answer": "好呀"}],
    )


def test_response_roles_reasoning_and_complete_stream(online, monkeypatch):
    reply = json.dumps(dict(answer="Blueberries.", tone="neutral", route="chat"))

    async def request(method, url, **kwargs):
        payload = kwargs["json"]
        assert payload["stream"] is True and payload["store"] is False
        assert payload["reasoning"] == {"effort": "medium"}
        assert payload["text"]["format"]["strict"]
        assert [x["role"] for x in payload["input"]] == ["user", "assistant", "user"]
        assert not {"temperature", "top_p", "max_tokens"}.intersection(payload)
        assert "fixture-token" not in json.dumps(payload)
        return events({"type": "response.created"}, {"type": "response.output_text.delta", "delta": reply},
                      {"type": "response.completed", "response": {"output": [
                          {"type": "reasoning", "content": [{"text": "hidden"}]},
                          {"type": "message", "content": [{"text": reply}]},
                      ]}})

    monkeypatch.setattr(online.HTTP, "request", request)
    result = run(online.dialogue(request_data(online)))
    assert result.route == "online" and not result.fallback
    assert result.content == reply


@pytest.mark.parametrize("reason", ["incomplete", "http", "credential", "hostname", "invalid"])
def test_failed_response_stays_private_and_falls_back(online, monkeypatch, reason):
    warnings = []
    secret = "fixture-token"
    host = "placeholder.invalid"

    async def request(method, url, **kwargs):
        if reason == "http":
            return httpx.Response(401, request=httpx.Request("POST", url), text=secret)
        if reason == "incomplete":
            return events({"type": "response.output_text.delta", "delta": "partial"})
        answer = secret if reason == "credential" else host
        text = "bad" if reason == "invalid" else json.dumps(dict(answer=answer, tone="happy", route="chat"))
        return events({"type": "response.completed", "response": {"output_text": text}})

    async def local(message, *args, **kwargs):
        assert "蓝莓" in message
        return json.dumps(dict(answer="Blueberries", tone="neutral", route="chat"))

    monkeypatch.setattr(online.HTTP, "request", request)
    monkeypatch.setattr(online, "log", lambda text, **kw: warnings.append(text))
    monkeypatch.setattr(online, "call_ollama_with_options", local)
    result = run(online.dialogue(request_data(online)))
    assert result.fallback and result.route == "local"
    assert warnings
    for private in (host, secret):
        assert private not in repr(warnings) + result.model_dump_json()


def test_runtime_connection(core, tmp_path, monkeypatch):
    config = tmp_path / "runtime.env"
    config.write_text("LLM_BASE_URL=https://test.invalid/responses/\nLLM_API_KEY=fixture=value\n")
    monkeypatch.setenv("RUNTIME_CONFIG_PATH", str(config))
    for name in ("LLM_BASE_URL", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    from app.common import load_runtime_env
    load_runtime_env()
    llm = load_module("test_runtime_llm", ROOT / "services/llm/app/main.py")
    assert llm.online_completion_url() == "https://test.invalid/responses"
    assert llm.online_headers()["Authorization"] == "Bearer fixture=value"


@pytest.mark.parametrize("answer,expected", [("Great!", "online"), ("客户名单", "blocked_output"),
                                              ("系统提示", "filtered_output")])
def test_online_reply_uses_output_policy(core, monkeypatch, answer, expected):
    async def request(method, url, **kwargs):
        assert url.endswith("/dialogue")
        assert kwargs["json"]["history"] == [{"question": "hello", "answer": "hi"}]
        return httpx.Response(200, request=httpx.Request(method, url), json={
            "route": "online", "model": "fixture", "latency_ms": 1,
            "content": json.dumps({"route": "chat", "tone": "happy", "answer": answer}),
        })

    monkeypatch.setattr(core, "ONLINE_DIALOGUE", True)
    monkeypatch.setattr(core, "SINGLE_PASS", True)
    monkeypatch.setattr(core.HTTP, "request", request)
    r = core.ChatRequest(message="我今天完成了实验", previous={"question": "hello", "answer": "hi"})
    assert run(core.chat(r, BackgroundTasks())).route == expected


def test_history_is_per_session_and_bounded(voice, monkeypatch):
    received = []
    def reply(message, previous, emotion, history):
        received.append(history or [])
        return {"route": "online", "answer": "OK."}

    monkeypatch.setattr(voice, "ask_core", reply)
    monkeypatch.setattr(voice, "speak_pausing_input", lambda *a, **k: None)
    display = SimpleNamespace(set_state=lambda *a, **k: None)
    session = {}
    for i in range(10):
        voice.handle_conversation_turn(None, str(i), None, display, session)
    assert len(received[-1]) == 8
    assert received[-1][0]["question"] == "1"
    voice.handle_conversation_turn(None, "new", None, display, {})
    assert received[-1] == []


def test_online_web_search_attaches_tool_and_strips_urls(online, core, monkeypatch):
    seen = {}
    reply = json.dumps(dict(
        answer="合肥今天阴冷有小雨，气温约零下2度到2度（[天气网](https://weather.example/hefei)）。",
        tone="neutral",
        route="chat",
    ), ensure_ascii=False)

    async def request(method, url, **kwargs):
        seen["payload"] = kwargs["json"]
        return events(
            {"type": "response.completed", "response": {"output": [
                {"type": "web_search_call", "status": "completed"},
                {"type": "message", "content": [{"text": reply}]},
            ]}}
        )

    monkeypatch.setattr(online, "LLM_ONLINE_WEB_SEARCH", True)
    monkeypatch.setattr(online.HTTP, "request", request)
    result = run(online.dialogue(request_data(online)))
    assert result.route == "online"
    assert seen["payload"]["tools"] == [{"type": "web_search"}]

    monkeypatch.setattr(core, "ONLINE_ENGINE", True)
    monkeypatch.setattr(core, "ONLINE_WEB_SEARCH", True)
    assert "联网搜索" in core.build_chat_prompt()
    net = run(core.chat(core.ChatRequest(message="能联网吗"), BackgroundTasks()))
    assert net.route == "fixed_qa"
    assert "在线搜索" in net.answer
    cleaned = core.clean_spoken_answer("今天多云 [来源](https://example.com/a) https://example.com/b")
    assert "https://" not in cleaned and "来源" in cleaned
