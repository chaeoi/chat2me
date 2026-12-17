"""Offline checks for Chat2Me Vision (VQA) UDS bridge and multimodal LLM routing."""
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import httpx
import pytest
from fastapi import BackgroundTasks

from test_motion_integration import ROOT, core, load_module, run

SAMPLE_JPEG_B64 = base64.b64encode(b"\xff\xd8\xff\xe0test-jpeg\xff\xd9").decode("ascii")


def vision_ok_handler(request):
    if request.url.path == "/health":
        return httpx.Response(200, json={
            "ok": True,
            "ready": True,
            "color_topic": "/camera/camera/color/image_raw",
            "depth_topic": "/camera/camera/aligned_depth_to_color/image_raw",
            "width": 640,
            "height": 480,
            "frame_age_ms": 25,
            "depth_ready": True,
            "center_distance_m": 1.15,
        })
    if request.url.path == "/snapshot":
        return httpx.Response(200, json={
            "ok": True,
            "mime_type": "image/jpeg",
            "width": 640,
            "height": 480,
            "frame_age_ms": 30,
            "center_distance_m": 1.15,
            "image_base64": SAMPLE_JPEG_B64,
        })
    return httpx.Response(404, json={"ok": False, "error": "not found"})


def mock_vision(core_mod, monkeypatch, handler=vision_ok_handler):
    monkeypatch.setattr(core_mod.httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(handler))


@pytest.mark.parametrize("text", [
    "看看我手里拿的是什么",
    "我手里拿着什么东西",
    "你前面有什么",
    "帮我看看这上面写着什么",
    "你现在看到了什么",
    "我今天穿得怎么样",
    "What am I holding?",
    "What do you see?",
])
def test_explicit_vision_phrases_match(core, text):
    assert core.is_explicit_vision_request(text) is True


@pytest.mark.parametrize("text", [
    "不要看我手里是什么",
    "别看前面",
    "看我",
    "看看我",
    "点头",
    "今天天气怎么样",
    "介绍一下江淮实验室",
])
def test_negations_actions_and_plain_chat_do_not_match_vision(core, text):
    assert core.is_explicit_vision_request(text) is False


def test_look_at_action_still_takes_precedence_over_vision(core, monkeypatch):
    monkeypatch.setattr(core, "VISION_ENABLED", True)
    monkeypatch.setattr(core, "MOTION_ENABLED", False)
    result = run(core.chat(core.ChatRequest(message="看看我"), BackgroundTasks()))
    assert result.route == "fixed_qa"
    assert result.action == "look_at"


def test_explicit_vqa_fetches_snapshot_and_calls_multimodal_llm(core, monkeypatch):
    mock_vision(core, monkeypatch)
    monkeypatch.setattr(core, "VISION_ENABLED", True)
    monkeypatch.setattr(core, "VISION_SOCKET", "/tmp/mock-vision.sock")

    captured = {}

    async def fake_llm(method, url, **kwargs):
        captured["url"] = url
        captured["payload"] = kwargs["json"]
        return httpx.Response(200, request=httpx.Request(method, url), json={
            "answer": "你手里拿的是一瓶矿泉水。",
            "route": "online",
            "model": "gpt-4o",
            "latency_ms": 120,
            "fallback": False,
            "online_status": "ok",
        })

    monkeypatch.setattr(core.HTTP, "request", fake_llm)
    resp = run(core.chat(core.ChatRequest(message="看看我手里拿的是什么"), BackgroundTasks()))
    assert resp.route == "vision_online"
    assert resp.answer == "你手里拿的是一瓶矿泉水。"
    assert captured["url"].endswith("/chat")
    assert captured["payload"]["images"] == [SAMPLE_JPEG_B64]
    assert "1.1 米" in captured["payload"]["system_prompt"] or "1.2 米" in captured["payload"]["system_prompt"]


def test_vqa_returns_polite_fallback_when_camera_unavailable(core, monkeypatch):
    mock_vision(core, monkeypatch, lambda req: httpx.Response(503, json={"ok": False, "error": "stale"}))
    monkeypatch.setattr(core, "VISION_ENABLED", True)
    monkeypatch.setattr(core, "VISION_SOCKET", "/tmp/mock-vision.sock")

    resp = run(core.chat(core.ChatRequest(message="你前面有什么"), BackgroundTasks()))
    assert resp.route == "vision_unavailable"
    assert resp.expression == "confused"
    assert "摄像头" in resp.answer


def test_single_pass_dialogue_can_route_ambiguous_question_to_vision(core, monkeypatch):
    mock_vision(core, monkeypatch)
    monkeypatch.setattr(core, "VISION_ENABLED", True)
    monkeypatch.setattr(core, "VISION_SOCKET", "/tmp/mock-vision.sock")
    monkeypatch.setattr(core, "SINGLE_PASS", True)
    monkeypatch.setattr(core, "ONLINE_DIALOGUE", True)

    calls = []

    async def fake_llm(method, url, **kwargs):
        calls.append((url, kwargs["json"]))
        if url.endswith("/dialogue"):
            assert kwargs["json"].get("vision_enabled") is True
            return httpx.Response(200, request=httpx.Request(method, url), json={
                "route": "online",
                "model": "router-model",
                "latency_ms": 50,
                "content": json.dumps({"route": "vision", "tone": "curious", "answer": ""}),
            })
        return httpx.Response(200, request=httpx.Request(method, url), json={
            "answer": "这是一个白色的马克杯。",
            "route": "local",
            "model": "qwen2.5vl:7b",
            "latency_ms": 200,
            "fallback": True,
            "online_status": "timeout",
        })

    monkeypatch.setattr(core.HTTP, "request", fake_llm)
    resp = run(core.chat(core.ChatRequest(message="帮我认一下这个是什么"), BackgroundTasks()))
    assert len(calls) == 2
    assert calls[0][0].endswith("/dialogue")
    assert calls[1][0].endswith("/chat")
    assert calls[1][1]["images"] == [SAMPLE_JPEG_B64]
    assert resp.route == "vision_local"
    assert resp.answer == "这是一个白色的马克杯。"


def test_llm_multimodal_online_responses_and_ollama_fallback(core, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "fixture-token")
    llm = load_module("test_vlm_llm", ROOT / "services/llm/app/main.py")
    for name, value in {
        "LLM_ENGINE": "online",
        "LLM_BASE_URL": "https://placeholder.invalid/responses",
        "LLM_MODEL": "text-model",
        "LLM_VLM_MODEL": "vision-model",
        "OLLAMA_MODEL": "qwen3:4b-instruct",
        "OLLAMA_VLM_MODEL": "qwen2.5vl:7b",
    }.items():
        monkeypatch.setattr(llm, name, value)

    seen_online = {}

    async def online_ok(method, url, **kwargs):
        seen_online["payload"] = kwargs["json"]
        body = "data: " + json.dumps({
            "type": "response.completed",
            "response": {"output_text": "是一只蓝色水杯。"},
        }) + "\n\n"
        return httpx.Response(200, request=httpx.Request(method, url), text=body)

    monkeypatch.setattr(llm.HTTP, "request", online_ok)
    res = run(llm.chat(llm.ChatRequest(message="这是什么", images=[SAMPLE_JPEG_B64])))
    assert res.route == "online"
    assert res.model == "vision-model"
    assert res.answer == "是一只蓝色水杯。"
    user_turn = seen_online["payload"]["input"][-1]
    assert user_turn["content"][0] == {"type": "input_text", "text": "这是什么"}
    assert user_turn["content"][1]["type"] == "input_image"
    assert user_turn["content"][1]["image_url"].startswith("data:image/jpeg;base64,")

    # Now fail online and verify local Ollama VLM fallback receives native images field
    seen_ollama = {}

    async def online_fail_local_ok(method, url, **kwargs):
        if "placeholder.invalid" in url:
            return httpx.Response(503, request=httpx.Request(method, url), text="down")
        seen_ollama["payload"] = kwargs["json"]
        return httpx.Response(200, request=httpx.Request(method, url), json={
            "message": {"content": "本地识别：蓝色水杯。"},
        })

    monkeypatch.setattr(llm.HTTP, "request", online_fail_local_ok)
    res_fb = run(llm.chat(llm.ChatRequest(message="这是什么", images=[SAMPLE_JPEG_B64])))
    assert res_fb.fallback is True
    assert res_fb.route == "local"
    assert res_fb.model == "qwen2.5vl:7b"
    assert seen_ollama["payload"]["model"] == "qwen2.5vl:7b"
    assert seen_ollama["payload"]["messages"][-1]["images"] == [SAMPLE_JPEG_B64]


def test_llm_multimodal_anthropic_provider_chat_and_dialogue(core, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "fixture-anthropic-key")
    llm = load_module("test_anthropic_vlm_llm", ROOT / "services/llm/app/main.py")
    for name, value in {
        "LLM_ENGINE": "online",
        "LLM_ONLINE_PROVIDER": "anthropic",
        "LLM_RESPONSES_DIALOGUE": True,
        "LLM_BASE_URL": "https://placeholder.invalid/v1/responses",
        "LLM_MODEL": "claude-sonnet-4-5",
        "LLM_VLM_MODEL": "",
        "OLLAMA_MODEL": "qwen3:4b-instruct",
        "OLLAMA_VLM_MODEL": "qwen2.5vl:7b",
    }.items():
        monkeypatch.setattr(llm, name, value)

    assert llm.online_completion_url() == "https://placeholder.invalid/v1/messages"
    headers = llm.online_headers()
    assert headers["x-api-key"] == "fixture-anthropic-key"
    assert headers["anthropic-version"] == "2023-06-01"
    assert "Authorization" not in headers

    seen = {}

    async def fake_anthropic(method, url, **kwargs):
        seen["url"] = url
        seen["payload"] = kwargs["json"]
        if "JSON Schema" in kwargs["json"].get("system", ""):
            reply = '```json\n{"route":"vision","tone":"curious","answer":""}\n```'
        else:
            reply = "桌上有一台笔记本电脑。"
        return httpx.Response(200, request=httpx.Request(method, url), json={
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": reply}],
        })

    monkeypatch.setattr(llm.HTTP, "request", fake_anthropic)

    dlg = run(llm.dialogue(llm.DialogueRequest(
        message="这是什么",
        system_prompt="路由判断",
        choices=["robot_name"],
        vision_enabled=True,
    )))
    assert dlg.route == "online"
    assert json.loads(dlg.content)["route"] == "vision"

    vqa = run(llm.chat(llm.ChatRequest(message="看看前面有什么", images=[SAMPLE_JPEG_B64])))
    assert vqa.route == "online"
    assert vqa.answer == "桌上有一台笔记本电脑。"
    assert seen["url"] == "https://placeholder.invalid/v1/messages"
    user_content = seen["payload"]["messages"][-1]["content"]
    assert user_content[0] == {"type": "text", "text": "看看前面有什么"}
    assert user_content[1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": SAMPLE_JPEG_B64},
    }


def test_vqa_returns_polite_fallback_when_vlm_fails(core, monkeypatch):
    mock_vision(core, monkeypatch)
    monkeypatch.setattr(core, "VISION_ENABLED", True)
    monkeypatch.setattr(core, "VISION_SOCKET", "/tmp/mock-vision.sock")

    async def fake_llm_502(method, url, **kwargs):
        return httpx.Response(502, request=httpx.Request(method, url), text="bad gateway")

    monkeypatch.setattr(core.HTTP, "request", fake_llm_502)
    resp = run(core.chat(core.ChatRequest(message="看看我手里拿的是什么"), BackgroundTasks()))
    assert resp.route == "vision_error"
    assert resp.expression == "confused"
    assert "没看清楚" in resp.answer


def test_compose_mounts_vision_socket_directory(tmp_path):
    if not shutil.which("docker"):
        pytest.skip("Docker Compose CLI is required for configuration validation")
    env_file = tmp_path / "empty.env"
    env_file.write_text("")
    result = subprocess.run(
        ["docker", "compose", "--env-file", str(env_file), "-f", str(ROOT / "docker-compose.yml"), "config", "--format", "json"],
        text=True, capture_output=True, check=True,
    )
    core_config = json.loads(result.stdout)["services"]["chat2me-core"]
    assert any(volume["source"] == volume["target"] == "/opt/chat2me/vision" for volume in core_config["volumes"])


def test_core_talks_to_real_cpp_vision_offline_server(core, tmp_path, monkeypatch):
    binary = ROOT.parent / "chat2me-vision" / "build" / "vision_offline_server"
    if not binary.exists():
        pytest.skip("chat2me-vision offline_server binary not built alongside repo")
    sock = str(tmp_path / "vision.sock")
    proc = subprocess.Popen([str(binary), "--socket", sock])
    try:
        for _ in range(40):
            if os.path.exists(sock):
                break
            time.sleep(0.05)
        monkeypatch.setattr(core, "VISION_ENABLED", True)
        monkeypatch.setattr(core, "VISION_SOCKET", sock)
        health = run(core.fetch_vision_health())
        assert health.ok is True and health.ready is True
        assert abs(health.center_distance_m - 1.2) < 0.05
        snap = run(core.fetch_vision_snapshot())
        assert snap is not None
        raw = base64.b64decode(snap.image_base64)
        assert raw[:2] == b"\xff\xd8" and raw[-2:] == b"\xff\xd9"
    finally:
        proc.terminate()
        proc.wait(timeout=5)
