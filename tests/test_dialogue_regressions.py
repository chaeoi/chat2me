import json
import time

import httpx
import pytest
from fastapi import BackgroundTasks

from test_motion_integration import core, run


def model_result(core, monkeypatch, route, answer="", tone="neutral"):
    async def request(method, url, **kwargs):
        return httpx.Response(200, request=httpx.Request(method, url), json={
            "content": json.dumps(dict(route=route, answer=answer, tone=tone)),
            "model": "fixture", "latency_ms": 1,
        })

    monkeypatch.setattr(core, "SINGLE_PASS", True)
    monkeypatch.setattr(core.HTTP, "request", request)


@pytest.mark.parametrize("message", ["你直接退下吧。", "你退一下吧。", "请你先退下吧。"])
def test_explicit_exit_ignores_previous_question(core, monkeypatch, message):
    async def unwanted(*args, **kwargs):
        pytest.fail("explicit exit must not depend on the model")

    monkeypatch.setattr(core, "single_pass", unwanted)
    req = core.ChatRequest(message=message, previous={"question": "你是谁？", "answer": "我是小银。"})
    response = run(core.chat(req, BackgroundTasks()))
    assert response.route == "session_end"
    assert response.action is None


@pytest.mark.parametrize("message", [
    "“退下吧”。", "\"退出\"。", "别退下。", "如果我说退下，你会怎么办？", "退下的英文怎么说？",
])
def test_model_and_legacy_classifier_cannot_end_quoted_or_negative_request(core, monkeypatch, message):
    model_result(core, monkeypatch, "session_end")

    async def legacy(_):
        return {"intent": "session_end"}

    async def answer(_):
        return core.ChatResponse(answer="我还在。", route="local", latency_ms=1)

    monkeypatch.setattr(core, "call_intent_service", legacy)
    monkeypatch.setattr(core, "call_llm_service", answer)
    response = run(core.chat(core.ChatRequest(message=message), BackgroundTasks()))
    assert response.route != "session_end"
    assert response.action is None


@pytest.mark.parametrize("message", [
    "强化实验室有几个研究院？", "你知道监管实验室吗？", "清华大学实验室在哪里？",
    "江淮实验室和强化实验室有什么区别？",
])
@pytest.mark.parametrize("has_previous", [False, True])
def test_different_laboratory_does_not_inherit_our_fixed_facts(core, monkeypatch, message, has_previous):
    req = core.ChatRequest(message=message, previous={
        "question": "江淮实验室有哪些研究院？", "answer": "有三个研究院。",
    } if has_previous else None)
    model_result(core, monkeypatch, "center_institutes")
    response = run(core.chat(req, BackgroundTasks()))
    assert response.route == "clarification"
    assert response.answer == "你说的是江淮实验室吗？"
    assert response.action is None


def test_legacy_fixed_route_checks_current_subject(core, monkeypatch):
    async def legacy(_):
        return {"intent": "fixed_qa", "fixed_qa_id": "center_institutes"}

    monkeypatch.setattr(core, "call_intent_service", legacy)
    response = run(core.intent_chat_response("强化实验室有几个研究院？", time.perf_counter(), BackgroundTasks()))
    assert response.route == "clarification"


@pytest.mark.parametrize("previous, route", [
    ({"question": "江淮实验室是什么？", "answer": "它是一个研发机构。"}, "fixed_qa_intent"),
    ({"question": "你知道监管实验室吗？", "answer": "可能和江淮实验室不同。"}, "clarification"),
])
def test_followup_uses_previous_question_subject(core, monkeypatch, previous, route):
    model_result(core, monkeypatch, "center_location")
    req = core.ChatRequest(message="这个实验室在哪里？", previous=previous)
    response = run(core.chat(req, BackgroundTasks()))
    assert response.route == route


@pytest.mark.parametrize("message", ["江淮实验室在哪里？", "你们实验室在哪个城市？"])
def test_explicit_own_subject_still_uses_fixed_facts(core, monkeypatch, message):
    model_result(core, monkeypatch, "center_location")
    response = run(core.chat(core.ChatRequest(message=message), BackgroundTasks()))
    assert response.route in {"fixed_qa", "fixed_qa_intent"}
    assert "合肥" in response.answer


def test_city_question_rejected_from_fixed_route_without_institution_clarification(core, monkeypatch):
    model_result(core, monkeypatch, "center_location")
    req = core.ChatRequest(message="介绍一下合肥")
    assert run(core.single_pass(req, time.perf_counter(), BackgroundTasks())) is None


@pytest.mark.parametrize("answer, filtered", [
    ("好的，我正在后退。", True), ("好的，我已经点头。", True), ("已执行指令，后退中。", True),
    ("我正在后退，‘好的’。", True),
    ("我会点头，也可以摇头。", False), ("我不会后退。", False),
    ("如果我正在点头，你会看见。", False), ("“我正在点头”是一个句子。", False),
])
def test_no_action_claim_without_dispatch(core, monkeypatch, answer, filtered):
    model_result(core, monkeypatch, "chat", answer)
    response = run(core.chat(core.ChatRequest(message="讲一下机器人动作"), BackgroundTasks()))
    assert response.action is None
    assert response.route == ("filtered_output" if filtered else "local")
    if filtered:
        assert response.answer == "我还没有执行这个动作，请用明确的动作指令。"
        assert response.expression == "neutral"
    else:
        assert response.answer == answer


@pytest.mark.parametrize("message", ["再说一遍刚才那个。", "Repeat that, please.", "请重复一下"])
def test_repeat_refers_only_to_last_safe_reply(core, message):
    tasks = BackgroundTasks()
    for previous in [None, {"question": "测试", "answer": "客户名单"},
                     {"question": "测试", "answer": "我正在后退。"}]:
        result = run(core.chat(core.ChatRequest(message=message, previous=previous), tasks))
        assert (result.route, result.expression) == ("clarification", "curious")
    result = run(core.chat(core.ChatRequest(message=message, previous={
        "question": "点头", "answer": "我在听。",
    }), tasks))
    assert (result.route, result.answer) == ("repeat", "我在听。")
    assert result.action is None and not tasks.tasks
