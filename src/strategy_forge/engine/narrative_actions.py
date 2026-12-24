"""叙事模式角色感知动作目录 — 根据实体类型提供不同的可选动作集合。

与量化模式不同，叙事模式中智能体的动作应该反映其在社会结构中的身份。
国家领导人做"外交声明"，企业 CEO 做"危机公关"，工会领袖做"罢工投票"。
"""
from __future__ import annotations

_NARRATIVE_ACTION_CATALOG: dict[str, list[str]] = {
    "国家": [
        "外交声明", "军事动员", "经济制裁", "秘密会谈",
        "公开威胁", "撤侨行动", "情报渗透", "经济援助",
        "代理人干预", "战略收缩",
    ],
    "政府机构": [
        "政策发布", "调查启动", "听证会", "内部清洗",
        "新闻发布会", "行政令签发", "内部审计",
    ],
    "企业": [
        "收购报价", "裁员通知", "新品发布", "供应链转移",
        "游说政府", "内部会议", "危机公关", "法律诉讼",
        "媒体投放", "退出计划",
    ],
    "国际组织": [
        "决议投票", "派遣观察团", "制裁名单", "人道救援",
        "斡旋调停", "内部调解", "公开谴责",
    ],
    "人物": [
        "公开演讲", "私下会面", "情报交易", "辞职威胁",
        "秘密录音", "逃亡计划", "背叛同盟", "公开指控",
        "寻求庇护", "沉默观望",
    ],
    "军事单位": [
        "突袭行动", "撤退命令", "战报发布", "停火谈判",
        "换俘提议", "侦察部署", "火力威慑",
    ],
    "政党": [
        "党内会议", "公开声明", "联合提案", "分裂威胁",
        "竞选筹备", "内部投票", "路线辩论",
    ],
    "媒体机构": [
        "独家报道", "调查刊发", "官方回应", "内部核查",
        "立场声明", "舆论引导", "线人保护",
    ],
    "工会": [
        "罢工投票", "公开声明", "谈判申请", "内部动员",
        "舆论呼吁", "抗议升级", "联合行动",
    ],
    "地方政府": [
        "行政令", "公开声明", "预算调整", "紧急响应",
        "离任辞职", "议会协调",
    ],
}

_FALLBACK_ACTIONS = [
    "公开声明", "私下会面", "调查行动", "寻求结盟", "观察等待",
]


def get_narrative_actions(entity_type: str) -> list[str]:
    """根据实体类型返回可用动作列表。类型不匹配时返回通用回退目录。"""
    t = (entity_type or "").strip()
    if not t:
        return list(_FALLBACK_ACTIONS)
    for key in _NARRATIVE_ACTION_CATALOG:
        if key in t or t in key:
            return list(_NARRATIVE_ACTION_CATALOG[key])
    return list(_FALLBACK_ACTIONS)


# ── 事件可见性：私密行动只有参与者可见，信息差成为博弈资源 ──
_SECRET_ACTION_KW = (
    "秘密", "私下", "暗中", "潜入", "密谈", "密会", "窃听", "卧底",
    "间谍", "情报交易", "情报渗透", "秘密录音", "线人", "匿名",
    "内部清洗", "逃亡计划",
)


def is_secret_action(action_type: str, content: str = "") -> bool:
    """判定行动是否私密（不进入其他角色的可见事件流）。

    以 action_type 为主判据，content 前 40 字为辅（覆盖 action_type 是
    通用枚举如 collaborate 但内容实为密会的情况）。

    注意：关键词判定是词元级兜底——依赖 LLM 恰好用了这些词。语义级判定
    应走决策输出的显式 visibility 声明（resolve_visibility）。
    """
    text = f"{action_type or ''} {(content or '')[:40]}"
    return any(kw in text for kw in _SECRET_ACTION_KW)


# 决策 LLM 显式声明的合法值（其余一律视为未声明，回退关键词判定）
_DECLARED_VISIBILITY = {"public", "private"}


def resolve_visibility(action_type: str, content: str = "",
                       declared: object = None) -> str:
    """解析事件可见性：显式声明优先，关键词判定兜底。返回 "public"/"private"。

    declared 是决策 LLM 对行动性质的语义级声明（它理解行动意图，比词元
    匹配可靠）：显式 public/private 直接采信；未声明或非法值时回退
    is_secret_action 关键词判定。
    """
    d = str(declared or "").strip().lower()
    if d in _DECLARED_VISIBILITY:
        return d
    return "private" if is_secret_action(action_type, content) else "public"
