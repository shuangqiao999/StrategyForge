"""pre_goal 问句→结果目标归一化回归测试。

背景：「维东国之变」种子 + 目标「谁会掌权？」——问句是开放性问题而非
可收敛的结果目标：推演引擎将其作为不可变目标注入智能体并回退用作胜利
条件（win_condition），但问句无法被裁决为"已达成"，推演漂浮 8 轮后以
「无实体达标」收场。归一化后「明确谁会掌权」成为可裁决的结果目标。

覆盖：
1. normalize_pre_goal / is_question_form / normalize_pre_goals 边界
2. engine.create_session：config.pre_goals 入口归一化（覆盖集成推演
   run_ensemble 复用 create_session 的创建路径）
3. POST /pre-goal 端点：问句归一化后落库
4. POST /intervene scope=pre：同样归一化
5. 陈述式目标原样保留（不过度改写）

全离线可跑（不触 LLM/嵌入服务）。
"""
import os
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from strategy_forge.core.goal_utils import (
    is_question_form,
    normalize_pre_goal,
    normalize_pre_goals,
)

# ── 1. 纯函数边界 ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,expected", [
    ("谁会掌权？", "明确谁会掌权"),            # 用户实测案例
    ("谁会掌权", "明确谁会掌权"),              # 无问号、疑问词开头
    ("是否修宪？", "明确是否修宪"),
    ("为什么发生政变？", "明确为什么发生政变"),
    ("政府会倒台吗", "明确：政府会倒台"),       # 句末语气词、非疑问词开头
    ("经济如何复苏？", "明确：经济如何复苏"),   # 非疑问词开头 → "明确："前缀
    ("恢复经济、稳定民生", "恢复经济、稳定民生"),  # 陈述式 → 原样
    ("", ""),
    ("   ", ""),
    ("？？？", "？？？"),                      # 无实义文本 → 原样，不产出空目标
])
def test_normalize_pre_goal(text, expected):
    assert normalize_pre_goal(text) == expected


def test_is_question_form():
    assert is_question_form("谁会掌权？")
    assert is_question_form("谁会掌权")
    assert is_question_form("政府会倒台吗")
    assert not is_question_form("恢复经济")
    assert not is_question_form("")


def test_normalize_pre_goals_batch():
    assert normalize_pre_goals(["谁会掌权？", "恢复经济", "  "]) == [
        "明确谁会掌权", "恢复经济"]
    assert normalize_pre_goals(None) == []
    # 去重（归一化后相同视为同一条）
    assert normalize_pre_goals(["谁会掌权？", "谁会掌权"]) == ["明确谁会掌权"]


# ── 2. API 集成 ─────────────────────────────────────────────────────────────

@pytest.fixture
def env(monkeypatch, tmp_path):
    """临时数据目录 + 带引擎的测试 app（同 test_session_detail 的隔离模式）。"""
    from strategy_forge.core.config import config
    monkeypatch.setattr(config, "deduction_data_dir", tmp_path / "data")

    from strategy_forge.api.routes import router as forge_router
    from strategy_forge.engine.engine import DeductionEngine
    engine = DeductionEngine(tmp_path)
    app = FastAPI()
    app.include_router(forge_router)
    app.state.forge_engine = engine
    yield app, engine
    engine.close()


def test_engine_create_session_normalizes(env):
    """engine 入口归一化——集成推演（run_ensemble 复用 create_session）同覆盖。"""
    _app, engine = env
    s = engine.create_session("维东国之变", "种子材料正文",
                              {"pre_goals": ["谁会掌权？", "恢复经济"]})
    row = engine.session_store.get(s.id)
    assert row["config_json"]["pre_goals"] == ["明确谁会掌权", "恢复经济"]


def test_create_session_endpoint_normalizes(env):
    app, _engine = env
    with TestClient(app) as c:
        r = c.post("/api/forge/session", json={
            "title": "维东国之变", "source_material": "种子材料正文",
            "config": {"domain": "politics", "total_rounds": 10,
                       "pre_goals": ["谁会掌权？"]},
        })
        assert r.status_code == 200
        d = c.get(f"/api/forge/session/{r.json()['id']}").json()
        assert d["pre_goals"] == ["明确谁会掌权"]


def test_pre_goal_endpoint_normalizes(env):
    app, _engine = env
    with TestClient(app) as c:
        sid = c.post("/api/forge/session", json={
            "title": "t", "source_material": "m", "config": {}}).json()["id"]
        assert c.post(f"/api/forge/session/{sid}/pre-goal",
                      json={"content": "谁会掌权？"}).status_code == 200
        d = c.get(f"/api/forge/session/{sid}").json()
        assert d["pre_goals"] == ["明确谁会掌权"]


def test_intervene_pre_scope_normalizes(env):
    app, _engine = env
    with TestClient(app) as c:
        sid = c.post("/api/forge/session", json={
            "title": "t", "source_material": "m", "config": {}}).json()["id"]
        r = c.post(f"/api/forge/session/{sid}/intervene",
                   json={"content": "是否修宪？", "scope": "pre"})
        assert r.status_code == 200
        d = c.get(f"/api/forge/session/{sid}").json()
        assert d["pre_goals"] == ["明确是否修宪"]


def test_statement_goal_unchanged_end_to_end(env):
    """陈述式目标原样保留——归一化不过度改写。"""
    app, _engine = env
    with TestClient(app) as c:
        sid = c.post("/api/forge/session", json={
            "title": "t", "source_material": "m", "config": {}}).json()["id"]
        c.post(f"/api/forge/session/{sid}/pre-goal",
               json={"content": "恢复经济、稳定民生"})
        d = c.get(f"/api/forge/session/{sid}").json()
        assert d["pre_goals"] == ["恢复经济、稳定民生"]
