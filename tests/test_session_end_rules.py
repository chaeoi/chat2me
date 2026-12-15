import pytest

from test_motion_integration import ROOT, load_module


@pytest.fixture
def common(monkeypatch):
    monkeypatch.setenv("RUNTIME_CONFIG_PATH", str(ROOT / "config/runtime.env"))
    return load_module("review_session_common", ROOT / "runtime/shared/common.py")


@pytest.mark.parametrize("text", [
    "退下吧。", "你退下吧", "你直接退下吧。", "您现在退下吧。", "你退一下吧。",
    "请你直接退出", "请您现在退出吧", "先到这里再见吧", "现在先退出", "那就结束吧",
    "不用了", "GOODBYE!", "bye bye", "Bye-bye!", "exit",
])
def test_positive_exit_commands(common, text):
    assert common.matches_session_end(text, ["退下", "退出", "结束", "再见", "不用了"])


@pytest.mark.parametrize("text", [
    "别退出", "你别退下", "请不要退出", "我不想让你退下", "我不是让你退下",
    "你不能退出", "如何退出", "你知道怎么退出吗", "退下是什么意思",
    "退下英文怎么说", "他说退下吧", "如果我说退出", "我是说退下吧这句话",
    "“退下吧”。", "\"退下\"", "‘退出’", "「退下」", "'goodbye'", "don't exit",
    "向后退一步", "你向后退一步吧", "你好", "",
])
def test_mentions_negations_and_movements_keep_session(common, text):
    assert not common.matches_session_end(text, ["退下", "退出", "结束", "再见", "不用了"])


def test_configured_phrase_extension(common):
    assert common.matches_session_end("请您现在结束服务吧。", ["结束服务"])
    assert not common.matches_session_end("结束服务是什么意思？", ["结束服务"])
    assert not common.matches_session_end("请您现在退出吧。", ["结束服务"])
    assert not common.matches_session_end("你退一下吧。", ["结束服务"])
    assert not common.matches_session_end("你直接", ["。", " "])
    assert not common.matches_session_end("", ["。", " "])
