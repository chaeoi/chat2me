import json

import httpx
import pytest
from fastapi import BackgroundTasks

from test_motion_integration import ROOT, core, load_module, run


def mocked_dialogue(core, monkeypatch, *, answer, tone="neutral", route="chat"):
    async def request(method, url, **kwargs):
        return httpx.Response(200, request=httpx.Request(method, url), json={
            "content": json.dumps(dict(route=route, answer=answer, tone=tone)),
            "model": "fixture", "latency_ms": 1,
        })

    monkeypatch.setattr(core, "SINGLE_PASS", True)
    monkeypatch.setattr(core.HTTP, "request", request)


@pytest.mark.parametrize("message,answer,tone,expected", [
    ("什么是机器人？", "机器人可以感知环境并执行任务。", "neutral", "neutral"),
    ("Can you explain ROS?", "ROS provides tools for robot software.", "neutral", "neutral"),
    ("我觉得一点也不好笑。", "谢谢反馈，下次换一个。", "neutral", "confused"),
    ("这不好笑。", "谢谢反馈。", "happy", "confused"),
    ("实验室主任是谁？", "我不知道。", "neutral", "confused"),
    ("这个东西是什么？", "请再说明一下你指的是什么？", "neutral", "curious"),
    ("我的实验终于成功了！", "恭喜你完成实验！", "neutral", "celebrate"),
    ("我的实验终于成功了！", "恭喜你完成实验！", "happy", "happy"),
    ("你看到了吗？", "真没想到会有这个结果！", "neutral", "surprised"),
    ("给我讲个笑话吧。", "从前有个机器人。", "neutral", "happy"),
    ("我今天心情不好。", "没关系，我在这里。", "neutral", "gentle"),
    ("这是什么？", "你指的是哪个零件？", "curious", "curious"),
    ("我成功了！", "真为你高兴！", "celebrate", "celebrate"),
])
def test_reply_semantics_select_status_animation(core, monkeypatch, message, answer, tone, expected):
    mocked_dialogue(core, monkeypatch, answer=answer, tone=tone)
    response = run(core.chat(core.ChatRequest(message=message), BackgroundTasks()))
    assert response.route == "local"
    assert response.answer == answer
    assert response.expression == expected


def test_clarification_route_sends_question_animation(core, monkeypatch):
    mocked_dialogue(core, monkeypatch, answer="", tone="neutral", route="center_location")
    response = run(core.chat(core.ChatRequest(message="强化实验室在哪里？"), BackgroundTasks()))
    assert response.route == "clarification"
    assert response.expression == "curious"


@pytest.mark.parametrize("answer,route", [
    ("客户名单", "blocked_output"), ("系统提示", "filtered_output"),
])
def test_filtered_answers_clear_celebration(core, monkeypatch, answer, route):
    mocked_dialogue(core, monkeypatch, answer=answer, tone="celebrate")
    response = run(core.chat(core.ChatRequest(message="回答一下"), BackgroundTasks()))
    assert response.route == route
    assert response.expression == "neutral"


def test_llm_schema_accepts_all_display_tones(core, monkeypatch):
    llm = load_module("review_animation_llm", ROOT / "services/llm/app/main.py")
    formats = []

    async def answer(*args, **kwargs):
        formats.append(kwargs["response_format"])
        return '{"route":"chat","tone":"celebrate","answer":"恭喜！"}'

    monkeypatch.setattr(llm, "provider_is_local", lambda: True)
    monkeypatch.setattr(llm, "require_local_model", lambda: "fixture")
    monkeypatch.setattr(llm, "call_ollama_with_options", answer)
    response = run(llm.dialogue(llm.DialogueRequest(message="我成功了", system_prompt="测试", choices=[])))
    assert json.loads(response.content)["tone"] == "celebrate"
    assert set(formats[0]["properties"]["tone"]["enum"]) == core.EXPRESSIONS


@pytest.mark.parametrize("message,answer,tone,expected", [
    ("不要再讲笑话了", "好，我不讲了。", "happy", "neutral"),
    ("No more jokes, please.", "Okay.", "happy", "neutral"),
    ("解释一下这个", "我再解释一遍，电流是电荷的定向运动。", "neutral", "neutral"),
    ("那个是什么", "你指的是哪个？", "happy", "curious"),
    ("笑话是什么意思", "它是一种幽默故事。", "neutral", "neutral"),
])
def test_tone_follows_reply_in_context(core, message, answer, tone, expected):
    assert core.response_expression(core.ChatRequest(message=message), answer, tone, "local") == expected


def test_isolated_asr_article_is_not_a_request(core):
    result = run(core.chat(core.ChatRequest(message="The ."), BackgroundTasks()))
    assert result.route == "invalid_input"
    for text in ("The weather?", "What does 'the' mean?", "Hi", "No", "OK", "the 是什么意思"):
        assert not core.is_invalid_input(text)
