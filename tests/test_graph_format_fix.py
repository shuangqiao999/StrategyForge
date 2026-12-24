"""Verify Template migration: alias_map JSON with { } passes through safely.

回归（P0-6）：旧版本文件是模块级脚本且只填 5 个占位键；_EXTRACT_PROMPT
新增 text_overview / entity_constraint 后，模块导入即 KeyError，导致整个
pytest 收集中断（INTERNALERROR 级）。现改为正规 pytest 用例，并加占位符
键集合一致性测试，防止模板与测试再次漂移。
"""
import re
from string import Template

from strategy_forge.engine.graph_builder import _EXTRACT_PROMPT

_ALL_KEYS = {
    "text", "entity_types", "relation_types", "candidate_entities",
    "alias_map", "text_overview", "entity_constraint",
}


def _render(**overrides) -> str:
    values = {
        "text": "__TEXT__",
        "entity_types": "Person, Organization",
        "relation_types": "ally, oppose",
        "candidate_entities": "美国, 苏联",
        "alias_map": '{"美国": ["USA"], "苏联": ["USSR"]}',
        "text_overview": "__(OVERVIEW)__",
        "entity_constraint": "__(CONSTRAINT)__",
    }
    values.update(overrides)
    assert set(values) == _ALL_KEYS, "测试键与 _EXTRACT_PROMPT 占位符不同步"
    return Template(_EXTRACT_PROMPT).substitute(**values)


def test_prompt_placeholders_match_test_keys():
    """模板占位符集合必须与本测试的键集合一致（防漂移哨兵）。"""
    keys = set(re.findall(r"\$(\w+)", _EXTRACT_PROMPT))
    assert keys == _ALL_KEYS, f"占位符漂移: 模板={sorted(keys)} 测试={sorted(_ALL_KEYS)}"


def test_json_braces_pass_through():
    """alias_map 中的 JSON 花括号不被 Template 误解为占位符。"""
    base = _render()
    assert "美国" in base
    assert "__TEXT__" in base
    result = base.replace("__TEXT__", "特朗普访问北京后")
    assert "特朗普" in result
    assert "__TEXT__" not in result


def test_render_with_real_values():
    """全真实值渲染成功且内容落入模板。"""
    out = _render(
        text="特朗普访问北京后",
        text_overview="两段材料概述",
        entity_constraint="只提取国家与组织",
    )
    assert "特朗普访问北京后" in out
    assert "只提取国家与组织" in out
