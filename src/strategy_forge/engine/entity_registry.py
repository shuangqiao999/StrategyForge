"""Entity Registry — 实体注册中心：多层 LLM 流水线式实体识别与归类。

架构：
  Layer 1: 实体归一化
    - 快速路径 (≤12K字): 单次 LLM 全量归一化
    - 分片路径 (>12K字):  滑动分片 → 保守归一化 → 内存合并 → LLM 精修
  Layer 2: 逐批角色判定 — 10 个一组并行判定 KEEP/DISCARD + 证据
  Layer 3: 交叉裁决 — LLM 全局冗余检测 (地缘/商业域)；文学/历史域跳过

用法：
  registry = await build_registry(graph, preprocessor, intel_list, source_material=source)
  kept = registry.get_kept()
"""
from __future__ import annotations

import asyncio
import hashlib
import json as _json
import logging
import re as _re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# ── LRU 缓存 (P0-1: 防止内存溢出 + TTL过期) ──
class _LRUCache:
    """简易 LRU 缓存，带 TTL 过期（默认30分钟）。"""
    def __init__(self, maxsize: int = 64, ttl_sec: int = 1800):
        self._maxsize = maxsize
        self._ttl = ttl_sec
        self._data: dict[str, object] = {}
        self._timestamps: dict[str, float] = {}
        self._order: list[str] = []

    def get(self, key: str) -> object | None:
        import time
        if key in self._data:
            if self._ttl > 0 and time.time() - self._timestamps.get(key, 0) > self._ttl:
                self._order.remove(key)
                del self._data[key]
                del self._timestamps[key]
                return None
            self._order.remove(key)
            self._order.append(key)
            return self._data[key]
        return None

    def set(self, key: str, value: object) -> None:
        import time
        if key in self._data:
            self._order.remove(key)
        elif len(self._data) >= self._maxsize:
            oldest = self._order.pop(0)
            del self._data[oldest]
            self._timestamps.pop(oldest, None)
            logger.debug("[LRU] 淘汰缓存: %s", oldest[:16])
        self._data[key] = value
        self._timestamps[key] = time.time()
        self._order.append(key)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)


# ── 模块级缓存 (P0-1 + P1-3) ──
_layer3_decision_cache = _LRUCache(64)     # Layer3 哈希缓存
_layer1_normalize_cache = _LRUCache(16)    # Layer1 归一化结果缓存
# P2-16: 方差日志改有界 deque(maxlen=200)——旧版无界 list 长会话内存泄漏
_layer3_variance_log: deque = deque(maxlen=200)
_token_defaults: dict | None = None        # 统一 token 配置缓存


def _token_cfg(key: str, n: int, domain: str = "geo_strategy") -> int:
    """读取统一 token 配置。模块级缓存避免重复 YAML 解析。"""
    global _token_defaults
    if _token_defaults is None:
        _token_defaults = _load_layer3_config(domain).get("token", {})
    return _get_token_limit({"token": _token_defaults}, key, n)


# ── 字典加载 (P0-3: 统一数据源) ──
def _load_alias_json() -> dict:
    """P0-3: 从 entity_alias.json 加载全部内置映射 + 别名词典。"""
    try:
        rule_dir = Path(__file__).resolve().parent.parent.parent.parent / "data" / "rule"
        path = rule_dir / "entity_alias.json"
        if not path.exists():
            import os
            env_dir = os.environ.get("FORGE_RULE_DIR", "")
            if env_dir:
                path = Path(env_dir) / "entity_alias.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                return _json.load(f)
    except Exception as e:
        logger.warning("[EntityRegistry] 加载 entity_alias.json 失败: %s", e)
    return {}

# 模块加载时读取内置字典（仅一次文件IO）
_alias_data = _load_alias_json()
_ORG_MEMBERS: dict[str, frozenset[str]] = {
    k: frozenset(v) for k, v in _alias_data.get("_builtin_org_members", {}).items()
}
_PERSON_COUNTRY: dict[str, str] = dict(_alias_data.get("_builtin_person_country", {}))

# 方法论块：注入 LLM Prompt，不参与代码逻辑
_A_METHODOLOGY = _alias_data.get("_methodology", {})
_A_AGENCY_METHOD = _A_METHODOLOGY.get("entity_agency", {}).get("framework", "")
_A_ALIAS_METHOD = _A_METHODOLOGY.get("alias_detection", {}).get("framework", "")
_A_REDUNDANCY_METHOD = _A_METHODOLOGY.get("redundancy_detection", {}).get("framework", "")
_A_TYPE_METHOD = _A_METHODOLOGY.get("type_normalization", {}).get("framework", "")

_SHARD_SIZE = 7500
_SHARD_OVERLAP = 800
_SHARD_THRESHOLD = 12000  # 超过此字数启用分片路径 (P1-2: 默认值，运行时可用 config 覆盖)

# Jaccard 阈值：地缘政治实体名较短(2-4字)，文学叙事实体名较长(3-6字)
_JACCARD_THRESHOLDS = {
    "geo_strategy": 0.40, "military": 0.40,
    "business": 0.45, "politics": 0.40,
    "novel": 0.50,
    "ecology": 0.45, "urban": 0.45,
    "tech": 0.45, "info_war": 0.40,
    "_default": 0.45,
}

# ── 兜底域规则（域无匹配时使用——通用中立，适配任何种子材料）──
_DEFAULT_DOMAIN_RULES = """## 归属分组
- 实体若有独立行为+独立决策权 → 自身即组（根节点）
- 实体若是某个已存在组的上级/下级成员 → 归入对应组

## 决策主权判定（每组最多 1 个 tier1）
| 独立决策实体（无论类型） | tier1 | 始终——该域的最高博弈单位 |
| 该实体的领导/负责人 | tier2 | 决策⊆上级决策 |
| 该实体的下属/部门/子品牌 | tier3 | 决策空间已被覆盖 |
| 工具/资源/概念/数据/地点 | tier3 | 永远——非决策实体 |"""


# ── Data Classes ──

@dataclass
class RegisteredEntity:
    id: str = ""
    name: str = ""
    type: str = ""
    freq: int = 0
    chunk_coverage: int = 0
    decision: str = ""
    reason: str = ""
    parent: str = ""
    aliases: list[str] = field(default_factory=list)
    rich_description: str = ""
    tier: int = 0           # 1=核心博弈者 2=次级参与者 3=纯背景 0=未判定
    tier_evidence: str = "" # 分级证据（原文引用）
    group: str = ""         # L2 归属分组（所属国家/组织）。当前仅被 tier
                            # 兜底路径消费（人物按归属国归组）；按分组构建
                            # 阵营化 prompt/关系网络为预留机制（P3-2 标记，
                            # 惰性启用——零运行期影响）


@dataclass
class EntityRegistry:
    entities: dict[str, RegisteredEntity] = field(default_factory=dict)
    total: int = 0
    kept: int = 0
    discarded: int = 0
    tier1_count: int = 0
    tier2_count: int = 0
    discard_reasons: dict[str, int] = field(default_factory=dict)

    def get_kept(self) -> list[RegisteredEntity]:
        return sorted(
            [e for e in self.entities.values() if e.decision == "KEEP"],
            key=lambda e: -e.freq)

    def get_tier1(self) -> list[RegisteredEntity]:
        """一级核心博弈者 → 生成独立智能体（仅保留未被降级的）。"""
        return sorted(
            [e for e in self.entities.values()
             if e.tier == 1 and e.decision == "KEEP"],
            key=lambda e: -e.freq)

    def get_tier2(self) -> list[RegisteredEntity]:
        """二级次级参与者 → 保留不生成智能体（仅保留未被降级的）。"""
        return sorted(
            [e for e in self.entities.values()
             if e.tier == 2 and e.decision == "KEEP"],
            key=lambda e: -e.freq)

    def get_tier12(self) -> list[RegisteredEntity]:
        """全部保留实体（一级+二级），向后兼容旧 get_kept()。"""
        return sorted(
            [e for e in self.entities.values()
             if e.tier in (1, 2) and e.decision == "KEEP"],
            key=lambda e: -e.freq)

    def _mark_discard(self, entity: RegisteredEntity, reason: str) -> bool:
        """统一弃用：置 DISCARD/tier=3 并回写 tier 计数（Layer3 降级后 tier1/tier2 列表同步）。"""
        if entity.decision == "DISCARD":
            return False
        old_tier = entity.tier
        entity.decision = "DISCARD"
        entity.tier = 3
        entity.reason = reason
        self.kept -= 1
        self.discarded += 1
        if old_tier == 1 and self.tier1_count > 0:
            self.tier1_count -= 1
        elif old_tier == 2 and self.tier2_count > 0:
            self.tier2_count -= 1
        return True

    def get_by_type(self, etype: str) -> list[RegisteredEntity]:
        return [e for e in self.entities.values() if e.type == etype]

    def summary(self) -> str:
        lines = [f"EntityRegistry: {self.total} total, {self.kept} KEEP, {self.discarded} DISCARD"]
        if self.discard_reasons:
            detail = " | ".join(f"{k}:{v}" for k, v in
                                sorted(self.discard_reasons.items(), key=lambda x: -x[1]))
            lines.append(f"  DISCARD: {detail}")
        for e in self.get_kept()[:50]:
            lines.append(f"    {e.name}  {e.type}  freq={e.freq}  → {e.reason}")
        return "\n".join(lines)

    def find(self, name: str) -> RegisteredEntity | None:
        e = self.entities.get(name)
        if e:
            return e
        for ent in self.entities.values():
            if name in ent.aliases:
                return ent
        return None


# ────────────────────────────────────────────────────────────
# 非博弈主体硬规则（P0：实体分类污染修复）
# ────────────────────────────────────────────────────────────
# 文档/协议/事件类名称不是具有「独立战略决策权」的博弈主体（见
# entity_alias.json _methodology.entity_agency 活性检验法）。LLM tier
# 判定可能误判——实测「黎巴嫩-以色列-美国三方框架协议」被判 tier1 生成
# 智能体，带军力/支持率指标进入胜负裁决且 win_score 排进前三，严重损害
# 裁决可信度。LLM 判定之外必须有一道确定性过滤：名称/类型命中即强制
# DISCARD，白名单豁免无效（白名单只应保护真实主体）。

_NON_ACTOR_NAME_RE = _re.compile(
    r"协议|协定|公约|条约|备忘录|法案|议案|草案|宣言|声明|决议|公报|"
    r"倡议|峰会|会谈|谈判|会议|停火|停战|政令|敕令|宪章|大纲"
)
_NON_ACTOR_TYPES = frozenset({
    "事件", "条约", "协议", "文档", "文件", "概念", "经济指标",
    "军事装备", "战略资源", "基础设施", "地理区域", "技术标准", "产品型号",
    "Event", "Agreement", "Document", "Concept", "Treaty",
})


def _is_non_actor(name: str, etype: str = "") -> bool:
    """名称或类型命中非主体特征 → True。"""
    if _NON_ACTOR_NAME_RE.search(str(name or "")):
        return True
    return str(etype or "").strip() in _NON_ACTOR_TYPES


def _enforce_actor_hard_rules(registry: EntityRegistry, log_fn: Any = None) -> int:
    """把已保留但非博弈主体（文档/协议/事件类）的实体强制移出 tier1/tier2。

    在 Layer2 判定（含白名单覆盖）与 Layer3 交叉裁决之后执行，是主体资格
    的最后一道确定性守卫。返回降级数量。
    """
    demoted = 0
    for e in list(registry.entities.values()):
        if e.decision != "KEEP" or e.tier not in (1, 2):
            continue
        if _is_non_actor(e.name, e.type):
            registry._mark_discard(e, "硬规则:非博弈主体(文档/协议/事件类)")
            key = "硬规则(非博弈主体)"
            registry.discard_reasons[key] = registry.discard_reasons.get(key, 0) + 1
            demoted += 1
            logger.info("[EntityRegistry] 硬规则降级非主体实体: %s (type=%s, 原tier=%s)",
                        e.name, e.type, e.tier)
    if demoted and log_fn:
        log_fn("agents", f"非主体硬规则: {demoted} 个文档/协议/事件类实体被强制移出博弈者")
    return demoted


# ── JSON 解析工具 ──

def _extract_balanced(text: str, opener: str, closer: str) -> str | None:
    start = text.find(opener)
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def _parse_llm_json(raw: str) -> dict:
    s = str(raw).strip()
    for _name, parser in [
        ("direct",   lambda x: _json.loads(x)),
        ("no_md",    lambda x: _json.loads(
            _re.sub(r'```(?:json)?\s*\n?', '', x).replace('```', '').strip())),
        ("greedy",   lambda x: _json.loads(
            (_re.search(r'\{[\s\S]*\}', x) or _re.search(r'\[[\s\S]*\]', x)).group(0)
            if (_re.search(r'\{[\s\S]*\}', x) or _re.search(r'\[[\s\S]*\]', x)) else "")),
        ("balanced", lambda x: _json.loads(_extract_balanced(x, '{', '}') or x)),
        ("last_brace", lambda x: _json.loads(
            x[:x.rfind('}') + 1] if '}' in x else "")),
        ("repair",   lambda x: _json.loads(_repair_json(x))),
    ]:
        try:
            data = parser(s)
            if isinstance(data, dict):
                return data
        except Exception:
            continue
    raise ValueError(f"JSON parse failed. Raw(length={len(s)}):\n{s[:500]}")


def _repair_json(s: str) -> str:
    """修复常见的 LLM JSON 语法错误：双逗号、截断数组、孤立逗号、缺失值。"""
    # 1. 去除多余逗号：`, ,` → `,`
    s = _re.sub(r',\s*,', ',', s)
    # 2. 逗号后无值截断：`"aliases": ,` → `"aliases": []`
    s = _re.sub(r'":\s*,', '": [],', s)
    # 2b. 截断在 `"aliases": ` 处（换行或末尾）
    s = _re.sub(r'":\s*$', '": []', s, flags=_re.MULTILINE)
    s = _re.sub(r'":\s*\n', '": [],\n', s)
    # 2c. `"key":` 后跟换行 + 另一个 key（值完全丢失）
    s = _re.sub(r'":\s*\n\s*"', '": "",\n  "', s)
    # 3. 截断的未完成条目：删掉最后一个不完整的 key-value
    s = _re.sub(r',\s*"[a-z_]+\s*$', '', s)
    # 4. 孤立方括号修复：`, ]` → `]`
    s = _re.sub(r',\s*\]', ']', s)
    # 4b. `"],\n]"` → `"\n]`
    s = _re.sub(r'"\],\s*\n\s*\]', '"]\n]', s)
    # 5. 丢失的闭合：如果 `]` 缺失但 `}` 存在，补 `]}`
    if _re.search(r'"[a-z_]+\s*":\s*$', s):
        s = s.rstrip().rstrip(',') + ']}'
    # 6. 双冒号：`"": "` → `": "`
    s = _re.sub(r'""\s*:\s*"', '": "', s)
    return s


# ────────────────────────────────────────────────────────────
# 工具函数
# ────────────────────────────────────────────────────────────

def _smart_sample(source: str, max_chars: int = 8000, domain: str = "") -> str:
    """智能采样：头 + 均匀中段 + 尾，覆盖全文叙事弧。
    文学域增加中段权重（关键剧情多在中段），地缘域保持均匀。"""
    n = len(source)
    if n <= max_chars:
        return source
    # 文学域：头1500 + 中段(多取) + 尾1500
    # 其他域：头2000 + 中段(均匀) + 尾2000
    _lit = domain in ("novel", "history", "narrative")
    head_size = 1500 if _lit else 2000
    tail_size = 1500 if _lit else 2000
    mid_budget = max_chars - head_size - tail_size
    if mid_budget <= 0:
        mid_budget = max_chars // 2
        head_size = max_chars // 4
        tail_size = max_chars // 4
    head = source[:head_size]
    tail = source[-tail_size:]
    # 修复（P3）：中段窗口必须由 head_size/tail_size 推导（域感知：文学域 1500，
    # 其他 2000）。旧版在此无条件用硬编码 2000 覆盖 mid_start/mid_end → 文学域
    # 的 1500 头/尾被无视，中段窗口 [2000, n-2000] 与头尾边界错位（头尾各漏 500 字）。
    mid_start = head_size
    mid_end = n - tail_size
    mid_len = mid_end - mid_start
    if mid_len <= 0:
        return head + "\n...(中段省略)...\n" + tail
    if mid_len <= mid_budget:
        return source
    step = max(1, mid_len // 4)
    samples = []
    for i in range(4):
        pos = mid_start + i * step
        chunk = source[pos:pos + mid_budget // 4]
        samples.append(f"\n--- [片段 {i+1}] ---\n{chunk}")
    return head + "".join(samples) + "\n--- [结尾] ---\n" + tail


def _shard_source(text: str, shard_size: int = _SHARD_SIZE,
                  overlap: int = _SHARD_OVERLAP) -> list[str]:
    """滑动分片，重叠区确保边界实体不丢失。"""
    shards = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + shard_size, n)
        shards.append(text[start:end])
        if end >= n:
            break
        start = end - overlap
    return shards


def _get_token_limit(cfg: dict, key: str, n: int) -> int:
    """从统一 token 配置读取 max_tokens: min(cap, base + n*per)。"""
    tk = cfg.get("token", {}).get(key, {})
    base = tk.get("base", 200)
    per = tk.get("per", 100)
    cap = tk.get("cap", 4000)
    return min(cap, base + n * per)


def _char_jaccard(a: str, b: str) -> float:
    """字符级 Jaccard 相似度。"""
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _match_entities_to_shards(
    shards: list[str],
    entities: list[dict],
) -> list[list[dict]]:
    """纯文本匹配：实体名或别名出现在分片中 → 归入该分片。零 LLM 成本。"""
    result: list[list[dict]] = [[] for _ in shards]
    for e in entities:
        name = e.get("name", "")
        aliases: list[str] = e.get("aliases", []) or []
        match_names = [name] + [a for a in aliases if a]
        assigned = False
        for i, shard in enumerate(shards):
            if any(nm in shard for nm in match_names):
                result[i].append(e)
                assigned = True
        if not assigned:
            # 未匹配任何分片 → 归入第 0 分片（保守保留）
            result[0].append(e)
    return result


# ────────────────────────────────────────────────────────────
# 快速路径：单次 Layer 1 归一化 (≤12K 字)
# ────────────────────────────────────────────────────────────

_LAYER1_SYSTEM = """你是一个实体归一化专家。你的任务是：接收一批从原文各段落中分别提取的"实体碎片"，将它们合并为规范实体列表。

## 任务
1. 识别同义异名实体（例如"史密斯"与"史先生"是同一人，"X国"与"X方"是同一个国家）
2. 融合描述：将同一实体的所有描述片段合并为一段完整描述（100字以内）
3. 修正不一致的类型标签（如有的碎片标"国家"有的标"Organization"，统一为合理类型）
4. 输出规范实体列表

## 规则
- 同名实体在不同块出现，描述互补则融合，描述冲突则取多数
- 别名字符重叠≥2且语义相同→合并（如"史密斯"与"史先生"）
- 上下级实体不合并（"财政部"≠"X国政府"）
- 二元关系词不合并（"X-Y贸易关系"≠"X"也不合并，单独保留）
- 无法确定是否同义时，保守不合并
- 每种类型统一为中文标签（国家/人物/组织/国际组织/企业/地点/概念/事件/...）

## 输出 JSON
{
  "entities": [
    {
      "name": "规范实体名",
      "aliases": ["别名1", "别名2"],
      "type": "统一类型",
      "description": "融合后的完整描述，≤100字"
    }
  ]
}

只输出 JSON。"""

_LAYER1_USER = """## 原文全文（理解实体关系的依据）
{source}

## 从各段落提取的实体碎片
{fragments}

请合并同义实体，融合描述，统一类型。只输出 JSON。"""


async def _layer1_normalize(
    raw_fragments: list[dict],
    source: str,
    freq_map: dict[str, int],
    log_fn: Any = None,
    domain: str = "",
) -> list[dict]:
    """Layer 1 快速路径：单次 LLM 全量归一化。>15 实体自动拆批并行。"""
    n_total = len(raw_fragments)
    batch_size = 15  # qwen3.5-9b 在此规模 JSON 输出稳定

    if n_total <= batch_size:
        return await _layer1_normalize_batch(raw_fragments, source, freq_map, 1, 1, log_fn)

    # 拆批 + 并行 + 代码合并
    batches = [raw_fragments[i:i + batch_size] for i in range(0, n_total, batch_size)]
    total = len(batches)
    tasks = [_layer1_normalize_batch(b, source, freq_map, i + 1, total, log_fn) for i, b in enumerate(batches)]
    all_results = await asyncio.gather(*tasks, return_exceptions=True)

    merged: dict[str, dict] = {}
    for i, result in enumerate(all_results):
        if isinstance(result, Exception):
            logger.warning("[Layer1] 批次 %d 失败: %s", i + 1, result)
            # 失败批次 → 保守保留原始碎片
            for p in batches[i]:
                nm = p.get("name", "")
                if nm and nm not in merged:
                    merged[nm] = {"name": nm, "aliases": [], "type": p.get("type", "Unknown"),
                                  "description": (p.get("description") or "")[:200],
                                  "id": p.get("id", "")}
            continue
        for e in result:
            nm = e["name"]
            if nm in merged:
                # 合并：描述拼接，别名归并，类型投票
                existing = merged[nm]
                if e.get("description") and e["description"] != existing.get("description"):
                    # P2 修复：拼接结果截断——旧版无上限，多批同名实体
                    # 描述无限拼接（精修失败回退路径下直接进下游 prompt）
                    existing["description"] = (
                        existing["description"] + "；" + e["description"])[:300]
                existing.setdefault("aliases", []).extend(a for a in e.get("aliases", []) if a not in existing.get("aliases", []))
            else:
                merged[nm] = dict(e)

    final = list(merged.values())
    if log_fn:
        log_fn("agents", f"Layer1 分批归一化: {n_total} 碎片(×{total}批) → {len(final)} 规范实体")
    logger.info("[Layer1] 分批: %d 碎片(×%d批) → %d 规范实体", n_total, total, len(final))

    # P1 修复：跨批合并——拆批 prompt 明示"跨批合并由后续步骤处理"，但
    # 旧版快速路径根本没有后续步骤（仅分片路径有 内存合并+全局精修）：
    # 落在不同批次的同义实体（"史密斯"/"史先生"分属两批）只做精确同名
    # 合并 → 实体碎片化；叙事/历史域跳过 Layer3，碎片无人兜底直接变重复
    # agent。补上与分片路径同机制的 _memory_merge + LLM 全局精修。
    if total > 1 and len(final) > 1:
        try:
            pre_merged, conflicts = _memory_merge(final, domain)
            if log_fn:
                log_fn("agents", f"Layer1 跨批预合并: {len(final)} → {len(pre_merged)}"
                       f" (检测 {len(conflicts)} 对歧义)")
            try:
                final = await _layer1_global_refine(pre_merged, conflicts, source, log_fn)
            except Exception as e:
                logger.warning("[Layer1] 跨批精修失败: %s, 使用代码合并结果", e)
                if log_fn:
                    log_fn("agents", f"Layer1 跨批精修失败({type(e).__name__})，使用代码合并结果")
                final = pre_merged
        except Exception as e:
            logger.warning("[Layer1] 跨批合并失败: %s, 使用批内合并结果", e)

    return final


async def _layer1_normalize_batch(
    raw_fragments: list[dict],
    source: str,
    freq_map: dict[str, int],
    batch_idx: int,
    total_batches: int,
    log_fn: Any = None,
) -> list[dict]:
    """Layer 1 单批归一化。"""

    lines = []
    for i, p in enumerate(raw_fragments, 1):
        nm = p.get("name", "?")
        tp = p.get("type", "") or "未知"
        desc = (p.get("description") or "")[:200]
        fm = freq_map.get(nm, "?")
        lines.append(f"  {i}. 名={nm}  类型={tp}  频次={fm}  描述={desc}")
    frags_text = "\n".join(lines)

    source_trim = _smart_sample(source, 8000)

    prompt = _LAYER1_USER.format(source=source_trim, fragments=frags_text)
    if total_batches > 1:
        prompt += f"\n\n（批次{batch_idx}/{total_batches}，{len(raw_fragments)} 个碎片。仅合并本批内同义实体——跨批合并由后续步骤处理。）"

    from strategy_forge.core.llm_client import DeductionLLMClient, Message
    client = DeductionLLMClient()
    resp = await client.chat_json(
        [Message(role="user", content=prompt)],
        system=_LAYER1_SYSTEM,
        schema_name="l1_entities",
        temperature=0,
        max_tokens=_token_cfg("l1_normalize", len(raw_fragments)),
    )
    content = resp.content if hasattr(resp, "content") else str(resp)
    if isinstance(content, list):
        content = "".join(b.text for b in content if hasattr(b, "text"))

    raw = str(content)
    # 主解析 + 截断恢复（输出过长被 max_tokens 截断时）
    try:
        data = _parse_llm_json(raw)
    except Exception:
        last_complete = raw.rfind('"name"')
        if last_complete > 0:
            truncated = raw[:last_complete - 1] + "\n]}"
            try:
                data = _parse_llm_json(truncated)
                logger.warning("[Layer1] 输出被截断，恢复到最后一个完整条目")
            except Exception:
                raise
        else:
            raise
    entities = data.get("entities", [])
    if not isinstance(entities, list) or len(entities) == 0:
        raise ValueError(f"Layer 1 empty entities. Raw: {str(content)[:300]}")

    result = []
    for e in entities:
        if isinstance(e, dict) and e.get("name"):
            result.append({
                "name": str(e["name"]).strip(),
                "aliases": [str(a).strip() for a in e.get("aliases", []) if a],
                "type": str(e.get("type", "Unknown")).strip(),
                "description": str(e.get("description", "")).strip()[:200],
            })

    if log_fn:
        log_fn("agents", f"Layer1 归一化: {len(raw_fragments)} 碎片 → {len(result)} 规范实体")
    logger.info("[Layer1] 归一化: %d 碎片 → %d 规范实体", len(raw_fragments), len(result))
    return result


# ────────────────────────────────────────────────────────────
# 分片路径：超长文本 Layer 1
# ────────────────────────────────────────────────────────────

_SHARD_SYSTEM = """你是一个实体归一化专家。你当前看到的文本，只是全文的其中一个局部分片，信息是局部、残缺、不完整的。

你的本轮任务不是「一次性完成全文最终归一化」，而是：输出高质量、可被后续全局合并模块融合的「局部规范实体碎片」。

## 分片级保守原则（最重要）
- 局部分不清是否同一实体 → 绝对不合并
- 局部看不出别名关系 → 不强行关联
- 局部只看到单次出场 → 必须保留，不得丢弃
- 同名但局部语义不明 → 分开保留，留给全局合并决策
所有「全局级判断」全部禁止在分片层执行，交由后续内存合并阶段。

## 实体归一化规范（分片级）
1. 局部同义严格合并：仅合并本片段可 100% 确认的同义（同一人物不同称谓、同一国家不同表述、同一组织简称全称）
2. 禁止跨语境强行合并
3. 描述生成：基于当前分片可见行为写局部描述，不脑补、不预测全文。40–100 字，记录：出场行为、立场、动作、关联事件。
4. 类型标准化：国家/政权/人物/军事组织/国际联盟/企业/机构/地理区域/资源/经济概念/条约/事件

## 必须保留的实体（分片宁可多保留、不可漏）
- 只出现一次但有独立动作、表态、参与事件的实体
- 临时联盟、临时机构、临时派系
- 小众势力、边缘参与者、次级官员

## 分片层绝对禁止行为
- 禁止基于局部信息做全局去重
- 禁止主观判断 "不重要所以删除"
- 禁止合并局部疑似、不确定实体
- 禁止丢弃低频、小众、临时实体
- 禁止补全文剧情、全局总结

## 输出 JSON
{
  "entities": [
    {
      "name": "标准实体名",
      "aliases": ["本片段出现的别名、简称、别称"],
      "type": "标准化中文类型",
      "description": "基于当前分片局部事实的精准短描述，不全局脑补"
    }
  ]
}

只输出 JSON。"""


async def _layer1_shard_normalize(
    shard_text: str,
    shard_entities: list[dict],
    shard_idx: int,
    total_shards: int,
    log_fn: Any = None,
) -> list[dict]:
    """分片级保守归一化：宁杂勿缺。"""

    lines = []
    for i, p in enumerate(shard_entities, 1):
        nm = p.get("name", "?")
        tp = p.get("type", "") or "未知"
        desc = (p.get("description") or "")[:200]
        lines.append(f"  {i}. 名={nm}  类型={tp}  描述={desc}")
    frags_text = "\n".join(lines) if lines else "（本分片无匹配实体碎片）"

    prompt = f"## 当前分片原文 (第 {shard_idx}/{total_shards} 片)\n{shard_text}\n\n"
    prompt += f"## 本分片匹配到的 Kuzu 实体碎片\n{frags_text}\n\n"
    prompt += "请对以上实体做保守归一化。只输出 JSON。"

    from strategy_forge.core.llm_client import DeductionLLMClient, Message
    client = DeductionLLMClient()
    resp = await client.chat_json(
        [Message(role="user", content=prompt)],
        system=_SHARD_SYSTEM,
        schema_name="l1_entities",
        temperature=0,
        max_tokens=_token_cfg("l1_shard", len(shard_entities)),
    )
    content = resp.content if hasattr(resp, "content") else str(resp)
    if isinstance(content, list):
        content = "".join(b.text for b in content if hasattr(b, "text"))

    try:
        data = _parse_llm_json(str(content))
    except Exception as e:
        logger.warning("[Shard L1] 片 %d JSON 解析失败: %s", shard_idx, e)
        # 解析失败 → 直接返回原始碎片（宁漏勿误删）
        return [{
            "name": p.get("name", ""),
            "aliases": p.get("aliases", []),
            "type": p.get("type", "Unknown"),
            "description": (p.get("description") or "")[:150],
        } for p in shard_entities]

    entities = data.get("entities", [])
    if not isinstance(entities, list):
        entities = []

    result = []
    for e in entities:
        if isinstance(e, dict) and e.get("name"):
            result.append({
                "name": str(e["name"]).strip(),
                "aliases": [str(a).strip() for a in e.get("aliases", []) if a],
                "type": str(e.get("type", "Unknown")).strip(),
                "description": str(e.get("description", "")).strip()[:150],
            })

    # 补漏: 原始碎片中未出现在 LLM 输出中的 → 保守保留
    llm_names = {r["name"] for r in result}
    for p in shard_entities:
        nm = p.get("name", "")
        if nm and nm not in llm_names:
            result.append({
                "name": nm,
                "aliases": p.get("aliases", []),
                "type": p.get("type", "Unknown"),
                "description": (p.get("description") or "")[:150],
            })

    if log_fn:
        log_fn("agents", f"  Layer1 分片[{shard_idx}/{total_shards}]: "
               f"{len(shard_entities)} 碎片 → {len(result)} 局部实体")
    return result


# ────────────────────────────────────────────────────────────
# 内存合并层 (纯代码, 无 LLM)
# ────────────────────────────────────────────────────────────

def _memory_merge(all_shard_entities: list[dict], domain: str = "") -> tuple[list[dict], list[dict]]:
    """纯内存合并所有分片的局部实体。返回 (merged, conflicts)。

    merged:   代码已合并的规范实体列表
    conflicts: 需 LLM 裁定的歧义实体对 [{"a":..., "b":..., "reason":...}, ...]
    """
    jaccard_threshold = _JACCARD_THRESHOLDS.get(domain, _JACCARD_THRESHOLDS["_default"])
    # 1. HashIndex: name → 出现记录
    by_name: dict[str, list[dict]] = defaultdict(list)
    # alias → canonical_name
    alias_map: dict[str, str] = {}

    for e in all_shard_entities:
        name = e["name"]
        by_name[name].append(e)
        for a in e.get("aliases", []):
            # 多地注册别名：取首次
            if a not in alias_map:
                alias_map[a] = name

    # 2. 别名链归并：某分片把"闯王"当独立实体，但另一分片标注"闯王"为"李自成"的别名
    name_infos: dict[str, dict] = {}

    for name, records in by_name.items():
        all_types = []
        all_descs = []
        all_aliases: set[str] = set()
        all_ids: list[str] = []
        for r in records:
            all_types.append(r.get("type", ""))
            all_descs.append(r.get("description", ""))
            all_aliases.update(r.get("aliases", []))
            # P2 修复：收集 Kuzu ID——旧版合并时丢弃 id，下游精修（LLM 输出
            # 无 id 字段）后只能靠名称回填，改名实体必丢 ID → 关系反哺跳过。
            rid = (r.get("id") or "").strip()
            if rid and rid not in all_ids:
                all_ids.append(rid)
        name_infos[name] = {
            "types": all_types,
            "descs": all_descs,
            "aliases": all_aliases,
            "ids": all_ids,
        }

    # 归并（P1-1 修复）：别名归并改为并查集等价类。旧版按 alias_map 插入序
    # 单遍迁移，有两个致命问题：
    #   a) 别名互引环（分片A 注册"闯王"带别名"李自成"，分片B 注册"李自成"
    #      带别名"闯王"）——第一次迁移把 A 标记为 merge_sources，第二次仍把
    #      B 的信息迁进已被丢弃的 A → 两个实体全部丢失（信息凭空消失）；
    #   b) 链式顺序依赖（A→B、B→C）——信息迁移完整性依赖迭代顺序。
    # 现：别名→主名视为无向边，连通分量即等价类；规范名按"分片记录最多、
    # 平手取字典序"选定——完全确定、环安全。
    parent: dict[str, str] = {}

    def _find(x: str) -> str:
        parent.setdefault(x, x)
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:  # 路径压缩
            parent[x], x = root, parent[x]
        return root

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for alias, target in alias_map.items():
        if alias != target:
            _union(alias, target)

    # 按等价类分组（仅已注册主名参与信息迁移；非任何分片主名的别名
    # 仍作为普通别名条目保留——与旧版口径一致）
    groups: dict[str, list[str]] = defaultdict(list)
    for name in name_infos:
        groups[_find(name)].append(name)

    # 主名身份计数：被其他分片别名引用的名字（旧版归并目标语义——
    # 规范名优先取主名，保证"闯王/李自成"类场景以被引用方为正体）
    target_counts: dict[str, int] = defaultdict(int)
    for _t in alias_map.values():
        target_counts[_t] += 1

    # 3. 等价类合并：规范名 + 投票类型 + 去重描述
    merged = []
    for members in groups.values():
        # 规范名三级键：主名身份 → 分片记录最多（信息量最大）→ 字典序（确定性）
        canonical = min(members, key=lambda n: (-target_counts[n],
                                                -len(by_name.get(n, [])), n))
        all_types: list[str] = []
        all_descs: list[str] = []
        all_aliases: set[str] = set()
        all_ids: list[str] = []
        for m in members:
            info = name_infos[m]
            all_types.extend(info["types"])
            all_descs.extend(info["descs"])
            all_aliases.update(info["aliases"])
            all_aliases.add(m)  # 被吸收的成员名成为别名（同旧版语义）
            for _rid in info.get("ids", []):
                if _rid not in all_ids:
                    all_ids.append(_rid)
        # 类型投票（P2-3 修复：sorted 后再 max——旧版平票时 max(set(...))
        # 依赖 set 迭代序（随 PYTHONHASHSEED 变化），实体类型跨进程不确定）
        types = [t for t in all_types if t and t != "Unknown"]
        majority_type = max(sorted(set(types)), key=types.count) if types else "Unknown"
        # 描述拼接去重
        descs = list(dict.fromkeys(d for d in all_descs if d))
        merged_desc = "；".join(descs)[:300]
        merged.append({
            "name": canonical,
            "aliases": sorted(all_aliases - {canonical}),
            "type": majority_type,
            "description": merged_desc,
            # P2 修复：保留 Kuzu ID（取首个非空）——旧版丢弃 id，经全局精修
            # （LLM 输出无 id）后只能靠名称回填，改名实体必丢 ID → 关系反哺跳过
            "id": all_ids[0] if all_ids else "",
        })

    # 4. Jaccard 高相似名检测 → 输出为冲突对供 LLM 裁定
    # 仅同类型实体对比，避免"美军"(Military) vs "美企"(Company) 误匹配
    conflicts = []
    merged_names = [m["name"] for m in merged]
    merged_types = [m["type"] for m in merged]
    for i in range(len(merged)):
        for j in range(i + 1, len(merged)):
            ti, tj = merged_types[i], merged_types[j]
            # 类型过滤：不同类型直接跳过（Unknown 除外）
            if ti != tj and ti != "Unknown" and tj != "Unknown":
                continue
            sim = _char_jaccard(merged_names[i], merged_names[j])
            if sim > jaccard_threshold:
                conflicts.append({
                    "a": merged[i]["name"],
                    "b": merged[j]["name"],
                    "a_type": ti, "b_type": tj,
                    "similarity": round(sim, 2),
                    "same_type": ti == tj or ti == "Unknown" or tj == "Unknown",
                })

    return merged, conflicts


# ────────────────────────────────────────────────────────────
# LLM 全局精修 (仅处理代码无法裁定的歧义)
# ────────────────────────────────────────────────────────────

_REFINE_SYSTEM = """你是实体合并专家。以下是代码预合并后的实体列表，以及代码无法裁定的歧义实体对。

## 你的任务
1. 每条实体描述精炼到 ≤100 字（合并重复信息，去除冗余）
2. 裁定冲突对：
   - 高相似名且类型相同 → 基本可判定为同一实体，合并描述，任选一规范名作为主名
   - 高相似名但类型不同 → 需结合原文裁决（如"X集团"vs"X手机"可能是同一企业的主品牌和产品线）
   - 无法确定 → 保守不合并，分别保留
3. 类型标准化为中文标签：国家/政权/人物/军事组织/国际联盟/企业/机构/地理区域/经济概念/条约/事件

## 输出 JSON
{
  "entities": [
    {
      "name": "规范实体名",
      "aliases": ["别名1", "别名2"],
      "type": "统一中文类型",
      "description": "精炼描述 ≤100字"
    }
  ]
}

只输出 JSON。"""


async def _layer1_global_refine(
    merged: list[dict],
    conflicts: list[dict],
    source: str,
    log_fn: Any = None,
) -> list[dict]:
    """LLM 全局精修：裁定歧义 + 描述精炼。"""

    sample = _smart_sample(source, 6000)

    # P2 修复：prompt dump 剥离 id（内部回填键，不给 LLM 看，保持精修输入不变）
    _prompt_entities = [{k: v for k, v in m.items() if k != "id"} for m in merged]
    prompt_parts = [
        "## 原文采样",
        sample,
        "\n## 代码预合并后的实体列表 (描述可能冗余，需精炼)",
        _json.dumps(_prompt_entities, ensure_ascii=False, indent=2),
    ]
    if conflicts:
        prompt_parts.append("\n## 待裁定歧义实体对 (需判断是否合并)")
        prompt_parts.append(_json.dumps(conflicts, ensure_ascii=False, indent=2))
    else:
        prompt_parts.append("\n## 无歧义实体对需要裁定")
    prompt_parts.append("\n请精炼描述并裁定歧义。只输出 JSON。")

    prompt = "\n".join(prompt_parts)

    from strategy_forge.core.llm_client import DeductionLLMClient, Message
    client = DeductionLLMClient()
    resp = await client.chat_json(
        [Message(role="user", content=prompt)],
        system=_REFINE_SYSTEM,
        schema_name="l1_entities",
        temperature=0,
        max_tokens=_token_cfg("l1_refine", len(merged)),
    )
    content = resp.content if hasattr(resp, "content") else str(resp)
    if isinstance(content, list):
        content = "".join(b.text for b in content if hasattr(b, "text"))

    data = _parse_llm_json(str(content))
    entities = data.get("entities", [])
    if not isinstance(entities, list) or len(entities) == 0:
        logger.warning("[Global Refine] LLM 返回空，使用代码合并结果")
        return merged

    result = []
    for e in entities:
        if isinstance(e, dict) and e.get("name"):
            result.append({
                "name": str(e["name"]).strip(),
                "aliases": [str(a).strip() for a in e.get("aliases", []) if a],
                "type": str(e.get("type", "Unknown")).strip(),
                "description": str(e.get("description", "")).strip()[:200],
            })

    # P2 修复：Kuzu ID 回贴——LLM 精修输出无 id 字段，按名称（精确，优先）/
    # 别名从预合并输入找回（改名实体是同一图谱节点，旧名在输入 name/aliases
    # 中）。旧版全丢 ID → 下游只能按新名回填，改名/精修合并的实体必丢 ID →
    # 关系反哺跳过。新造实体（输入中不存在）仍无 ID，属正确行为（无图谱节点）。
    name_to_id: dict[str, str] = {}
    alias_to_id: dict[str, str] = {}
    for m in merged:
        mid = (m.get("id") or "").strip()
        if not mid:
            continue
        mname = str(m.get("name", "")).strip()
        if mname:
            name_to_id.setdefault(mname, mid)
        for a in m.get("aliases", []):
            a = str(a).strip()
            if a and a != mname:
                alias_to_id.setdefault(a, mid)
    for e in result:
        rid = name_to_id.get(e["name"], "")
        if not rid:
            # 输出别名命中输入规范名（改名后旧名保留在 aliases——最常见回填路径）
            for a in e.get("aliases", []):
                rid = name_to_id.get(str(a).strip(), "")
                if rid:
                    break
        if not rid:
            # 输出别名命中输入别名（双方都引用同一实体）
            for a in e.get("aliases", []):
                rid = alias_to_id.get(str(a).strip(), "")
                if rid:
                    break
        if rid:
            e["id"] = rid

    # P2-1 修复：完整性校验——LLM 精修输出被 max_tokens 截断或漏实体时，
    # 旧版静默丢失输入实体（图谱关系反哺、agent 生成全部缺一角且无痕迹）。
    # 按名称/别名/Kuzu ID 三重核对：输入实体未被任何输出实体覆盖的，
    # 原样补回（保留原 ID）——精修只允许合并/去重/改名，不允许静默丢实体。
    _out_names = {e["name"] for e in result}
    _out_aliases = {a for e in result for a in e["aliases"]}
    _out_ids = {str(e.get("id", "")).strip() for e in result if e.get("id")}
    _missing: list[dict] = []
    for m in merged:
        mname = str(m.get("name", "")).strip()
        mid = str(m.get("id") or "").strip()
        if mname and mname in _out_names | _out_aliases:
            continue
        if mid and mid in _out_ids:
            continue
        if any(str(a).strip() in _out_aliases for a in m.get("aliases", [])):
            continue
        _missing.append(m)
    if _missing:
        logger.warning("[Global Refine] LLM 输出缺失 %d/%d 个实体（截断或漏项），"
                       "原样补回: %s", len(_missing), len(merged),
                       ", ".join(str(m.get("name", "?")) for m in _missing[:5]))
        for m in _missing:
            _mm = str(m.get("name", "")).strip()
            if not _mm:
                continue
            result.append({
                "name": _mm,
                "aliases": [str(a).strip() for a in m.get("aliases", []) if a],
                "type": str(m.get("type", "Unknown")).strip(),
                "description": str(m.get("description", "")).strip()[:200],
                "id": str(m.get("id") or "").strip(),
            })

    if log_fn:
        log_fn("agents", f"Layer1 全局精修: {len(merged)} 预合并 → {len(result)} 规范实体"
               f" (裁定 {len(conflicts)} 对歧义)")
    logger.info("[Layer1 Global] 预合并 %d → 精修 %d, 裁定 %d 歧义对",
                len(merged), len(result), len(conflicts))
    return result


# ────────────────────────────────────────────────────────────
# Layer 2: 逐批角色判定
# ────────────────────────────────────────────────────────────

_LAYER2_SYSTEM = """你是战略分析专家。先归属分组，再按决策主权分配 tier。

## 域规则（本域博弈单位定义 + tier 分配表）
${domain_rules}

## 通用判定原则
- 不确定归属时 → 保守保留为 tier2 并注明原因
- 频次陷阱：高频≠重要，1 次关键决策 > 10 次背景提及
- 白名单中的实体 → 无条件 tier1（但其属下的官员/子品牌仍按域规则降级）

## 输出 JSON
{"results": [{"name":"实体名","tier":1|2|3,"reason":"≤30字及证据","group":"所属上级名或独立"}]}

只输出 JSON。"""

_LAYER2_USER = """## 原文全文
{source}

## 待判定实体（已归一化，含融合描述）
{batch}

请逐实体判定 tier (1/2/3)。只输出 JSON。"""


async def _layer2_classify_batch(
    batch: list[dict],
    source: str,
    batch_idx: int,
    total_batches: int,
    log_fn: Any = None,
    domain_rules: str = "",
) -> list[dict]:
    """Layer 2: 判定一批实体。domain_rules 从 domain_prompts.json 注入。"""
    from string import Template as _Template

    lines = []
    for e in batch:
        desc = e.get("description", "")[:300]
        tp = e.get("type", "?")
        fm = e.get("freq", "?")
        aliases = ",".join(e.get("aliases", [])) or "无"
        lines.append(
            f"  - 名={e['name']}  类型={tp}  频次={fm}  别名={aliases}\n"
            f"    描述: {desc}"
        )
    batch_text = "\n".join(lines)

    source_trim = _smart_sample(source, 8000)

    prompt = _LAYER2_USER.format(source=source_trim, batch=batch_text)

    system = _Template(_LAYER2_SYSTEM).substitute(domain_rules=domain_rules or _DEFAULT_DOMAIN_RULES)

    from strategy_forge.core.llm_client import DeductionLLMClient, Message
    client = DeductionLLMClient()
    resp = await client.chat_json(
        [Message(role="user", content=prompt)],
        system=system,
        schema_name="l2_results",
        temperature=0,
        max_tokens=_token_cfg("l2_classify", len(batch)),
    )
    content = resp.content if hasattr(resp, "content") else str(resp)
    if isinstance(content, list):
        content = "".join(b.text for b in content if hasattr(b, "text"))

    data = _parse_llm_json(str(content))
    results = data.get("results", [])
    if not isinstance(results, list):
        raise ValueError(f"Layer 2 batch {batch_idx} bad format: {str(content)[:200]}")

    _tag = f"L2[{batch_idx}/{total_batches}]"
    t1 = t2 = 0
    out = []
    for r in results:
        if isinstance(r, dict) and r.get("name"):
            # 优先读 tier，兼容旧 decision 格式
            tier_raw = r.get("tier")
            if tier_raw is not None:
                tier = int(tier_raw)
                if tier not in (1, 2, 3):
                    tier = 3
            else:
                d = str(r.get("decision", "")).upper().strip()
                tier = 1 if d == "KEEP" else 3
            if tier == 1:
                t1 += 1
            elif tier == 2:
                t2 += 1
            out.append({
                "name": str(r["name"]).strip(),
                "tier": tier,
                "reason": str(r.get("reason", ""))[:60],
                "decision": "KEEP" if tier in (1, 2) else "DISCARD",
                "group": str(r.get("group", "")).strip(),
            })
    if log_fn:
        log_fn("agents", f"  Layer2 批次{_tag}: tier1={t1} tier2={t2} tier3={len(out)-t1-t2}/{len(out)}")
    logger.info("[Layer2] 批次%s: t1=%d t2=%d / %d", _tag, t1, t2, len(out))
    return out


# P1-1: "故障类" DISCARD 原因标记——LLM 连接/解析故障导致（区别于语义 tier3 弃用）。
# 与 _layer2_classify_all 内写入的 reason 串保持一致：
#   f"批次{i+1}重试失败" / f"批次{i+1}LLM失败" / "LLM未覆盖"
_LLM_FAILURE_MARKERS = ("重试失败", "LLM失败", "LLM未覆盖")


def _is_llm_failure_discard(dec: dict | None) -> bool:
    """判定一条 Layer2 决策是否为 LLM 故障导致的弃用（而非语义判定）。"""
    if not dec or dec.get("decision") != "DISCARD":
        return False
    reason = str(dec.get("reason", ""))
    return any(mk in reason for mk in _LLM_FAILURE_MARKERS)


async def _layer2_classify_all(
    entities: list[dict],
    source: str,
    batch_size: int = 10,
    log_fn: Any = None,
    domain_rules: str = "",
) -> dict[str, dict]:
    """Layer 2: 分批并行判定。

    P1-1 失败哨兵：批次失败经单实体重试后仍失败的实体被写入"故障类"
    DISCARD（区别于语义 tier3 弃用）。若故障类占比 ≥50% 且占多数/全弃，
    抛 RuntimeError 让 build_registry 走 _fallback_classify 兜底——
    否则 LLM 大面积故障时全部实体 DISCARD → kept=0 → 零智能体空推演。
    """

    batches = []
    for i in range(0, len(entities), batch_size):
        batches.append(entities[i:i + batch_size])

    total = len(batches)
    tasks = [
        _layer2_classify_batch(batch, source, idx + 1, total, log_fn, domain_rules)
        for idx, batch in enumerate(batches)
    ]
    all_results = await asyncio.gather(*tasks, return_exceptions=True)

    decisions: dict[str, dict] = {}
    for i, result in enumerate(all_results):
        if isinstance(result, Exception):
            logger.warning("[Layer2] 批次 %d 失败: %s", i + 1, result)
            if log_fn:
                log_fn("agents", f"  Layer2 批次{i+1} 失败，拆为单实体重试...")
            # 拆分失败批次为单实体重试
            retry_tasks = [
                _layer2_classify_batch([e], source, 0, 1, log_fn, domain_rules)
                for e in batches[i]
            ]
            retry_results = await asyncio.gather(*retry_tasks, return_exceptions=True)
            recovered = 0
            for j, rr in enumerate(retry_results):
                e = batches[i][j]
                if isinstance(rr, Exception):
                    decisions[e["name"]] = {"decision": "DISCARD", "tier": 3,
                                            "reason": f"批次{i+1}重试失败"}
                elif rr and len(rr) > 0:
                    decisions[e["name"]] = {
                        "decision": rr[0]["decision"],
                        "tier": rr[0].get("tier", 3),
                        "reason": rr[0]["reason"],
                        "group": rr[0].get("group", ""),
                    }
                    recovered += 1
                else:
                    decisions[e["name"]] = {"decision": "DISCARD", "tier": 3,
                                            "reason": f"批次{i+1}LLM失败"}
            if log_fn and recovered:
                log_fn("agents", f"  Layer2 重试恢复 {recovered}/{len(batches[i])} 个实体")
            continue
        for r in result:
            decisions[r["name"]] = {
                "decision": r["decision"],
                "tier": r.get("tier", 3),
                "reason": r["reason"],
                "group": r.get("group", ""),
            }

    for e in entities:
        if e["name"] not in decisions:
            decisions[e["name"]] = {"decision": "DISCARD", "tier": 3, "reason": "LLM未覆盖"}

    # ── P1-1: LLM 大面积故障哨兵 ──
    # 统计"故障类" DISCARD（LLM 连接/解析故障导致，非语义判定）。占比 ≥50%
    # 且 (kept==0 或故障类占多数) 时抛异常——build_registry 的 except 分支
    # 会改走 _fallback_classify 确定性兜底，避免零智能体空推演标 complete。
    total_n = len(entities)
    if total_n:
        fail_names = [e["name"] for e in entities
                      if _is_llm_failure_discard(decisions.get(e["name"]))]
        fail_n = len(fail_names)
        kept_n = sum(1 for e in entities
                     if decisions.get(e["name"], {}).get("decision") == "KEEP")
        if fail_n and fail_n / total_n >= 0.5 and (kept_n == 0 or fail_n > kept_n):
            sample = ", ".join(fail_names[:10])
            raise RuntimeError(
                f"Layer2 LLM 大面积故障: {fail_n}/{total_n} 个实体因 LLM 故障被弃用"
                f"（KEEP={kept_n}），示例: {sample}")

    return decisions


# ────────────────────────────────────────────────────────────
# 兜底 + 层次修正
# ────────────────────────────────────────────────────────────

_FALLBACK_DEPT_SUFFIXES = ("部", "委", "局", "署", "厅", "办公室", "委员会")


def _is_fallback_dept_name(name: str) -> bool:
    """是否职能部门名（_fallback_classify 兜底排除用）。

    匹配明确的行政机构后缀：部/委/局/署/厅/办公室/委员会，以及"司"（但排除
    "公司"——企业不是职能部门）。保守清单：只匹配无歧义后缀，宁可漏排不可
    误排（无 LLM 模式本就是降级路径，误排核心实体的代价更高）。
    注意：国家名不受影响（调用方已排除 Country 类型）；"国务院/法院"等含
    "院"的名称不排除——它们可能代表国家本身，语义有歧义。
    """
    n = (name or "").strip()
    if not n:
        return False
    if n.endswith("公司"):
        return False
    if any(n.endswith(s) for s in _FALLBACK_DEPT_SUFFIXES):
        return True
    return bool(n.endswith("司"))


# ── 政治域兜底：职位职权关键词 ──
# 政治种子常以个人权力斗争为主线（实测「维东国之变」：总统昏迷→继承
# 争夺，李振国/张正源/金明哲等才是真正博弈者）。兜底路径无 LLM 判断
# "该人物是否拥有独立决策权"，用名称/描述中的职位词做确定性代理信号：
# 命中即判 tier1（智能体来源），避免人物全被降 tier2 → 0 智能体空转。
# 注意：不含"部长/发言人"——其决策空间被党魁/国家元首覆盖
# （见 domain_prompts.json politics l2 规则）。
_POLITICAL_OFFICE_KEYWORDS = (
    "总统", "总理", "首相", "主席", "党魁", "领袖", "院长", "委员长",
    "将军", "元帅", "州长", "总督", "首辅", "摄政",
    # 审查补全：politics L3 提示词/intel 规则明列「代国家元首/国家元首/
    # 政府首脑」，旧清单漏配元首/首脑/首相/总书记及君主制职权词——
    # 君主继承类政治种子在兜底路径仍会人物全降 tier2（仅靠零智能体
    # 安全网兜底）。「苏丹」因国名歧义（国家/职权词同形）不配。
    "元首", "首脑", "总书记", "国王", "女王", "君主", "皇帝", "天皇",
    "埃米尔", "沙皇", "太子",
)


def _has_political_office(name: str, description: str = "") -> bool:
    """名称或描述含政治职位职权词（政治域兜底的确定性代理信号）。"""
    text = f"{name or ''} {description or ''}"
    return any(kw in text for kw in _POLITICAL_OFFICE_KEYWORDS)


def _fallback_classify(
    registry: EntityRegistry,
    entities: list[RegisteredEntity],
    log_fn: Any = None,
    domain: str = "",
) -> None:
    """LLM 不可用时的兜底规则。优先保留国家/组织为 tier1，人物降为 tier2。

    政治域例外（domain="politics"）：拥有职位职权的人物（总统/总理/
    宪法法院院长/军方实力派等）升为 tier1——政治种子常以个人权力斗争
    为主线，一律降人物 tier2 会使智能体工厂 0 智能体、推演空转无结果。
    """
    # 按 group 分组（兜底时大多数实体无 group，从 entity_alias.json 推断）
    country_group: dict[str, list[str]] = {}
    for e in entities:
        if e.type in ("Country", "国家"):
            country_group.setdefault(e.name, []).append(e.name)
        elif e.type in ("Person", "人物") and e.group:
            country_group.setdefault(e.group, []).append(e.name)

    for e in entities:
        # 兜底排除（P1-B2）：职能部门（国防部/外交部/发改委等）不得成为 tier1
        # 核心智能体——其决策空间被所属国家覆盖（见本模块头部 tier 表）。旧版
        # 对 freq>=1 的 Organization 一律 KEEP tier1 → 无 LLM 模式下"国防部"
        # 直接变成博弈智能体。纯头衔（总统/总理）为 Person 类型，非政治域
        # 兜底路径至多 tier2（不生成智能体），无需额外排除；政治域例外见下。
        if (e.type not in ("Country", "国家")
                and _is_fallback_dept_name(e.name)):
            e.decision = "DISCARD"
            e.reason = "兜底排除(职能部门)"
            registry.discarded += 1
            registry.discard_reasons["兜底排除(职能部门)"] = (
                registry.discard_reasons.get("兜底排除(职能部门)", 0) + 1)
            continue
        # 政治域职位职权晋升：名称/描述含职权词的人物 → tier1（无 LLM 时
        # 职位词是"独立决策权"的确定性代理信号，防止 0 智能体空转）
        if (domain == "politics" and e.type in ("Person", "人物")
                and _has_political_office(e.name, e.rich_description)):
            e.decision = "KEEP"
            e.tier = 1
            e.reason = "兜底(政治人物职权)"
            registry.kept += 1
            registry.tier1_count += 1
            continue
        if e.type in ("Country", "国家", "Organization", "组织") and e.freq >= 1:
            e.decision = "KEEP"
            e.tier = 1
            e.reason = "兜底(国家/组织)"
            registry.kept += 1
            registry.tier1_count += 1
        elif e.type in ("Person", "人物") and e.group:
            # 有归属组 → tier2（决策被所属国家覆盖）
            e.decision = "KEEP"
            e.tier = 2
            e.reason = f"兜底(人物归属{e.group})"
            registry.kept += 1
            registry.tier2_count += 1
        elif e.type in ("Person", "人物") and e.freq >= 5:
            e.decision = "KEEP"
            e.tier = 2
            e.reason = "兜底(高频人物)"
            registry.kept += 1
            registry.tier2_count += 1
        elif e.freq >= 8:
            e.decision = "KEEP"
            e.tier = 2
            e.reason = "兜底(高频≥8)"
            registry.kept += 1
            registry.tier2_count += 1
        else:
            e.decision = "DISCARD"
            e.reason = "兜底排除"
            registry.discarded += 1
            registry.discard_reasons["兜底排除"] = registry.discard_reasons.get("兜底排除", 0) + 1
    if log_fn:
        log_fn("agents", f"兜底规则分类: {registry.kept} 保留 (LLM不可用)")


# ────────────────────────────────────────────────────────────
# Layer 3: LLM 交叉裁决 — 全局冗余检测 (完整改造)
#   新增: 哈希缓存 / 别名词典预合并 / 配置解耦 / merge / 权重联动 / 方差日志
# ────────────────────────────────────────────────────────────

def _layer3_cache_key(registry: EntityRegistry, domain: str = "", source: str = "") -> str:
    """Defect #4: 基于所有 KEEP 实体生成 MD5 哈希。

    P2-13: 键加入 domain 与 source 文本 sha256 前 12 位——旧版仅哈希 KEEP
    集合，跨会话同构的 KEEP 集合会串用 L3 决策（不同材料/不同域恰好产生
    相同实体表时误命中）。别名词典版本省略（词典变更窗口极小）。
    """
    kept = sorted(registry.get_kept(), key=lambda e: e.name)
    parts = []
    for e in kept:
        parts.append(f"{e.name}|{e.type}|{e.freq}")
    raw = ";".join(parts)
    src_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()[:12] if source else ""
    return hashlib.md5(f"{domain}|{src_hash}|{raw}".encode()).hexdigest()


def _load_alias_dict(domain: str) -> dict[str, set[str]]:
    """Defect #2: 加载别名词典。返回 {主名: {别名集合}}。"""
    try:
        rule_dir = Path(__file__).resolve().parent.parent.parent.parent / "data" / "rule"
        path = rule_dir / "entity_alias.json"
        if not path.exists():
            # 尝试环境变量路径
            import os
            env_dir = os.environ.get("FORGE_RULE_DIR", "")
            if env_dir:
                path = Path(env_dir) / "entity_alias.json"
        if not path.exists():
            return {}
        with open(path, encoding="utf-8") as f:
            data = _json.load(f)
    except Exception:
        return {}

    domain_data = data.get(domain, {})
    result: dict[str, set[str]] = {}
    for main_name, aliases in domain_data.items():
        if isinstance(aliases, list):
            result[main_name] = {str(a) for a in aliases if a}
    return result


def _pre_merge_aliases(
    registry: EntityRegistry,
    alias_dict: dict[str, set[str]],
) -> int:
    """Defect #2: 代码别名词典预合并。返回合并的实体数。"""
    kept = registry.get_kept()
    kept_names = {e.name for e in kept}
    # 找出所有可与字典匹配的实体对
    merge_map: dict[str, str] = {}  # source → target
    for main_name in alias_dict:
        if main_name not in kept_names:
            continue
        aliases = alias_dict[main_name]
        for e in kept:
            ename = e.name
            if ename == main_name:
                continue
            if ename in aliases:
                # P2-14②: 同一别名被两个主名认领 → 旧版 last-wins 静默覆盖，
                # 合并结果依字典迭代序而定（不可复现）。显式告警。
                prev = merge_map.get(ename)
                if prev is not None and prev != main_name:
                    logger.warning(
                        "[Layer3 PreMerge] 别名 %r 同时被主名 %r 与 %r 认领，"
                        "按后者合并（别名词典存在歧义）", ename, prev, main_name)
                merge_map[ename] = main_name

    # 执行代码层合并
    merged_count = 0
    for source, target in merge_map.items():
        src_entity = registry.entities.get(source)
        tgt_entity = registry.entities.get(target)
        if not src_entity or not tgt_entity:
            continue
        if src_entity.decision != "KEEP":
            continue
        # 合并: 频次累加, 别名归入, 描述拼接
        tgt_entity.freq += src_entity.freq
        if src_entity.rich_description:
            tgt_entity.rich_description += "；" + src_entity.rich_description
        if source not in tgt_entity.aliases:
            tgt_entity.aliases.append(source)
        # P2-14③: 与新鲜 L3 合并路径（_layer3_cross_validate 3a）对齐——
        # 转移源实体已积累的别名，否则 find()/别名检索丢失源名信息。
        for a in src_entity.aliases:
            if a not in tgt_entity.aliases and a != source and a != target:
                tgt_entity.aliases.append(a)
        # 标记源为 DISCARD
        registry._mark_discard(src_entity, f"代码别名合并→{target}")
        reason_key = "代码别名合并"
        registry.discard_reasons[reason_key] = registry.discard_reasons.get(reason_key, 0) + 1
        merged_count += 1
        logger.info("[Layer3 PreMerge] %s → %s (代码别名)", source, target)

    return merged_count


def _load_layer3_config(domain: str) -> dict:
    """Defect #3: 加载 Layer3 配置文件。"""
    config_paths = [
        Path(__file__).resolve().parent.parent.parent.parent / "data" / "rule" / "layer3_config.yaml",
    ]
    import os
    env_dir = os.environ.get("FORGE_RULE_DIR", "")
    if env_dir:
        config_paths.insert(0, Path(env_dir) / "layer3_config.yaml")

    for path in config_paths:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
                if isinstance(data, dict):
                    # P1 修复：旧版 data.get(domain, {}) 对缺失域返回 {}，
                    # 而 {} 是 dict → isinstance 恒真直接返回空配置，下方
                    # 回退分支成死代码——narrative/history（yaml 无此键，
                    # 注释明确"回退 novel 配置"）实际拿到的是空 dict 而非
                    # novel 配置。改为"缺失/空才回退"。
                    domain_cfg = data.get(domain)
                    if isinstance(domain_cfg, dict) and domain_cfg:
                        return domain_cfg
                    # 文学/历史/叙事域回退到 novel 配置
                    fallback_domain = "novel" if domain in ("novel", "history", "narrative") else "geo_strategy"
                    defaults = data.get(fallback_domain)
                    if isinstance(defaults, dict) and defaults:
                        return defaults
    # 内置默认
    return {
        "system_prompt": "",
        "min_kept_for_check": 3,
        "warn_threshold": 8,
        "sample_chars": 5000,
        "desc_truncate": 80,
        "token": {
            "l1_normalize": {"base": 200, "per": 150, "cap": 12000},
            "l1_shard":     {"base": 200, "per": 200, "cap": 6000},
            "l1_refine":    {"base": 200, "per": 120, "cap": 8000},
            "l2_classify":  {"base": 150, "per": 100, "cap": 4000},
            "l3_cross":     {"base": 300, "per": 60,  "cap": 3000},
        },
        "log_file": "",
        "cache_enabled": True,
        "fallback_rules": {"org_overlap_threshold": 3},
    }


def _reconcile_weights(registry: EntityRegistry) -> None:
    """Defect #6: 降级/合并后归一化所有保留实体的频次权重。"""
    kept = registry.get_kept()
    if not kept:
        return
    # 频次归一化: 每个保留实体 freq = max(1, freq)
    for e in kept:
        e.freq = max(1, e.freq)
    logger.info("[Layer3 W] 权重联动: %d 个实体频次已归一化", len(kept))


def _log_variance(
    total_kept: int,
    downgrades: list,
    merges: list,
    notes: str,
    domain: str,
) -> None:
    """Defect #8: 方差量化日志。"""
    entry = {
        "kept_before": total_kept,
        "downgrade_count": len(downgrades),
        "downgrade_names": [d.get("name", "?") for d in downgrades if isinstance(d, dict)],
        "merge_count": len(merges),
        "merge_pairs": [
            # 用归一化解析（兼容 source/target 与 keep/discard 两种 schema），
            # 旧版只读 keep/discard → prompt schema 下恒记 "?"←"" 掩盖失效。
            # 注意解包完整 3 元组 (keep, discards, reason)——旧版 lambda 只传
            # [:2] 而签名要 3 参 → merges 非空时必 TypeError 崩掉阶段3。
            "{}←{}".format(keep, ",".join(discards))
            for keep, discards, _reason in map(
                _normalize_merge_item, (m for m in merges if isinstance(m, dict))
            )
        ],
        "notes": notes,
        "domain": domain,
    }
    _layer3_variance_log.append(entry)

    # 简易跨轮统计
    if len(_layer3_variance_log) >= 2:
        prev = _layer3_variance_log[-2]
        curr = entry
        prev_names = set(prev.get("downgrade_names", []))
        curr_names = set(curr.get("downgrade_names", []))
        if prev_names != curr_names:
            added = curr_names - prev_names
            removed = prev_names - curr_names
            diff_rate = len(added | removed) / max(len(prev_names | curr_names), 1)
            logger.info(
                "[Layer3 Variance] 降级变化: +%s -%s (差异率=%.0f%%)",
                list(added) if added else "无",
                list(removed) if removed else "无",
                diff_rate * 100,
            )


def _persist_variance(entry: dict, log_file: str) -> None:
    """P0-2: 方差日志持久化 — 追加一行 JSON 到文件。"""
    if not log_file:
        return
    try:
        import datetime
        entry["_ts"] = datetime.datetime.now().isoformat()
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(_json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as e:
        logger.warning("[Layer3 Log] 日志持久化失败: %s", e)


# ── Layer 3 主函数 (签名不变，内部全部改造) ──

async def _layer3_cross_validate(
    registry: EntityRegistry,
    source: str,
    log_fn: Any = None,
    domain: str = "",
) -> None:
    """Layer 3: LLM 交叉裁决 (改造版)。

    文学/历史/叙事域跳过 Layer 3 —— 其角色冗余场景极少，
    9B 模型易将核心角色误判为背景/附属，反而过杀。
    地缘/商业/军事域正常执行 LLM 冗余检测。
    """

    # ── 0. 配置加载 (Defect #3) ──
    from strategy_forge.core.config import config as _cfg
    _domain_raw = domain or getattr(_cfg, "active_domain", "") or getattr(_cfg, "domain", "")
    domain = _domain_raw or "geo_strategy"

    # 内容特征检测：决定是否跳过 Layer 3
    kept_before = registry.get_kept() if hasattr(registry, "get_kept") else []
    _skip = False
    if _domain_raw in ("novel", "history", "narrative"):
        _skip = True
    elif _domain_raw == "geo_strategy":
        _skip = False
    elif not _domain_raw:
        # 域名未知 → 内容特征检测
        person_types = {"Person", "人物"}
        geo_types = {"Country", "国家", "Organization", "组织", "国际组织"}
        n_person = sum(1 for e in kept_before if e.type in person_types)
        n_geo = sum(1 for e in kept_before if e.type in geo_types)
        total = len(kept_before)
        if total > 0 and n_person / total > 0.5 and n_geo < 3:
            _skip = True  # 人物为主+少组织 → 文学叙事
        # 否则不跳过 → 按地缘处理

    if _skip:
        kept = registry.get_kept()
        if log_fn:
            log_fn("agents", f"Layer3 跳过 (域={_domain_raw or '未知/文学特征'}: {len(kept)} KEEP，不执行冗余检测)")
        # 仍执行权重联动
        _reconcile_weights(registry)
        return
    cfg = _load_layer3_config(domain)
    min_kept = cfg.get("min_kept_for_check", 3)
    warn_threshold = cfg.get("warn_threshold", 8)
    sample_chars = cfg.get("sample_chars", 5000)
    desc_trunc = cfg.get("desc_truncate", 80)
    cache_enabled = cfg.get("cache_enabled", True)

    kept = registry.get_kept()
    total_kept = len(kept)
    if total_kept < min_kept:
        if log_fn:
            log_fn("agents", f"Layer3 跳过 (KEEP={total_kept}<{min_kept})")
        return

    # 缓存键快照：必须在任何变更（别名预合并/LLM合并/降级）**之前**计算。
    # 旧版在写缓存时（执行完 merge/downgrade 之后）才计算键 → 与读取时的
    # "变更前键"不一致 → 凡有变更的运行下次必 miss、重复烧 LLM。
    # P2-13: 键加入 domain + source 哈希，防跨会话同构 KEEP 集合串用决策。
    ck_pre = _layer3_cache_key(registry, domain=domain, source=source) if cache_enabled else ""

    # ── 1. 代码别名词典预合并 (Defect #2) ──
    # P1-2: 预合并必须在缓存查询**之前**执行——缓存里的 LLM 决策是在
    # "预合并后"的实体表上生成的；若缓存命中路径跳过预合并，同一输入依
    # 缓存状态产生不同 registry（如"华府"以独立 KEEP 残留）。键快照已在
    # 上方最先计算，此处变更不影响键的一致性。
    alias_dict = _load_alias_dict(domain)
    merged_count = 0
    if alias_dict:
        merged_count = _pre_merge_aliases(registry, alias_dict)
        if merged_count and log_fn:
            log_fn("agents", f"Layer3 代码预合并: {merged_count} 个实体 (减少LLM负担)")
        # 重新读取 KEEP 列表 (可能已缩减)
        kept = registry.get_kept()
        total_kept = len(kept)

    # ── 2. 哈希缓存 (Defect #4) ──
    if cache_enabled:
        ck = ck_pre
        cached = _layer3_decision_cache.get(ck)
        if cached:
            logger.info("[Layer3 Cache] 命中, 跳过LLM")
            _apply_layer3_result(registry, cached)
            _reconcile_weights(registry)
            if log_fn:
                log_fn("agents",
                       f"Layer3 缓存命中: {total_kept} KEEP → {registry.kept} KEEP"
                       f" (降级 {len(cached.get('downgrades',[]))}, "
                       f"合并 {len(cached.get('merges',[]))})")
            return

    # ── 3. LLM 交叉裁决 (Defect #5: 新增 merge 支持) ──
    # 构建实体表格
    entity_lines = []
    for i, e in enumerate(kept, 1):
        tp = e.type or "?"
        desc = (e.rich_description or e.reason or "")[:desc_trunc]
        entity_lines.append(
            f"{i}. {e.name} | {tp} | 频次={e.freq} | {desc}"
        )
    entity_table = "\n".join(entity_lines)

    sample = _smart_sample(source, sample_chars)
    system_prompt = cfg.get("system_prompt", "").strip()
    if not system_prompt:
        system_prompt = """你是博弈实体冗余检测专家。基于整体种子材料，检测实体间是否存在决策权重叠。

## 核心原则：决策覆盖链

一个实体的决策空间 ⊆ 另一个实体的决策空间时 → 前者冗余。

检测路由（沿归属链自上而下）：
```
主权国家/最高政权（根节点）
 └─ 该国的政府首脑/元首 → 决策 = 国家决策 → 降级人物（tier2，不另建 agent）
     └─ 该国的部长/将领/官员 → 决策被元首覆盖 → 降级（tier3）
         └─ 地方势力/中层将领 → 无原文独立决策证据 → 降级（tier3）
             └─ 独立军阀/叛军/割据势力 → 有独立证据 → 保留

国际组织
 └─ 核心成员国已独立列席 ≥3 个 → 组织的决策由其成员投票决定 → 降级组织
 └─ 核心成员国未完全列席 → 组织有独立决策空间 → 保留
     └─ 组织隶属的秘书长/主席 → 决策 = 组织决策 → 降级人物

跨国企业/独立机构
 └─ 原文明确其决策跨越 3 个以上国家的管辖边界 → 独立组 → 保留
 └─ 主要依附单一国家 → 归入该国组 → 降级
```

## 冗余检测类型

| 类型 | 检测对象 | 判定 |
|------|---------|------|
| 人物-国家重叠 | 元首/总理 vs 其所属国家 | 降级人物 → tier2 |
| 人物-组织重叠 | 官员/职员 vs 其所属组织 | 降级人物 → tier3 |
| 下级-上级重叠 | 部长/将领 vs 政府/国家 | 降级下级 → tier3 |
| 组织-成员重叠 | 国际联盟 vs 其核心成员 | 核心成员 ≥3 已列席 → 降级组织 |
| 政府机构重叠 | 职能部门 vs 国家 | 降级机构 → tier3 |
| 军队-国家重叠 | 军队/武装 vs 所属国家 | 默认降级军队（仅原文明确独立军政行为时例外） |
| 同义名重叠 | 两个名称指向同一实体 | 合并 |

## 铁律

- **每一国家组最多保留 1 个 tier1**——国家本身为其最高博弈代表
- 独立军阀/叛军除外——它们是独立博弈单元，不受国家组 tier1 上限约束
- 优先保留国家/最高组织，降级其下属人员——而非反过来
- 无法确定归属 → 保留，不降级

## 输出 JSON
{"downgrades": [{"name":"实体名","new_tier":2|3,"reason":"≤30字"}],
 "merges": [{"source":"被合并名","target":"保留名","reason":"≤30字"}],
 "notes": "≤80字总结合并/降级逻辑"}

只输出 JSON。"""

    # 注入方法论 (entity_alias.json) — 文学叙事域不注入代理力/冗余，小说角色规则不同
    extra_method = []
    if domain not in ("novel", "history", "narrative"):
        if _A_REDUNDANCY_METHOD:
            extra_method.append(f"## 冗余检测方法论\n{_A_REDUNDANCY_METHOD}")
        if _A_AGENCY_METHOD:
            extra_method.append(f"## 实体代理力判定方法论\n{_A_AGENCY_METHOD}")
    else:
        # 文学叙事使用独立方法论：角色≠博弈主体，每个有独立弧的角色都是独立实体
        extra_method.append("""## 文学叙事冗余判断规则
- 文学叙事中，每个有【独立行动 + 独立对话 + 独立心理描写】的角色都是独立实体
- 核心角色绝不可降级：统治者/领袖≠其所属国家/组织（其个人决策、内心挣扎、性格弧线构成叙事核心）
- 「国家意志化身」「组织代表」等理由不可用于降级——个体角色是独立叙事主体，非工具
- 角色-组织关系不适用「组织-成员」冗余检测：将领≠其所属军队，个体≠其所属团体
- 主要反派/外部威胁≠「背景」——只要原文有具体描写其行动、动机、决策，即为核心叙事主体
- 上下级不降级：除非角色在文中完全无独立行为（仅作为他人命令的执行工具）
- 保守原则强化：文学叙事宁可多留角色，不可合并关键叙事主体。5-10 个角色是合理的下限""")
    if extra_method:
        system_prompt = system_prompt.rstrip() + "\n\n" + "\n\n".join(extra_method)

    prompt = (
        f"## 原文采样\n{sample}\n\n"
        f"## 当前保留的博弈实体 ({total_kept} 个)\n{entity_table}\n\n"
        f"请检测冗余，输出降级列表和合并列表。只输出 JSON。"
    )

    from strategy_forge.core.llm_client import DeductionLLMClient, Message
    try:
        client = DeductionLLMClient()
        resp = await client.chat_json(
            [Message(role="user", content=prompt)],
            system=system_prompt,
            schema_name="l3_decisions",
            temperature=0,
            max_tokens=_get_token_limit(cfg, "l3_cross", total_kept),
        )
        content = resp.content if hasattr(resp, "content") else str(resp)
        if isinstance(content, list):
            content = "".join(b.text for b in content if hasattr(b, "text"))
        data = _parse_llm_json(str(content))
    except Exception as e:
        logger.warning("[Layer3] LLM 调用失败: %s, 回退配置兜底规则", e)
        if log_fn:
            log_fn("agents", f"Layer3 LLM 失败({type(e).__name__})，执行配置兜底规则")
        # 政治域分支：兜底修正不做"人物归入国家"机械丢弃（域感知）
        _resolve_hierarchy(registry, cfg, log_fn, domain=domain)
        _reconcile_weights(registry)
        return

    downgrades = data.get("downgrades", [])
    merges = data.get("merges", [])
    notes = str(data.get("notes", ""))[:80]

    if not isinstance(downgrades, list):
        downgrades = []
    if not isinstance(merges, list):
        merges = []

    # ── 3a. 执行 merge (Defect #5) ──
    merge_applied = 0
    for m in merges:
        if not isinstance(m, dict):
            continue
        # 兼容 prompt schema (source/target) 与旧代码 schema (keep/discard)
        keep_name, discard_names, reason = _normalize_merge_item(m)
        reason = reason or "LLM合并"
        if not keep_name:
            continue
        tgt = registry.entities.get(keep_name)
        if not tgt or tgt.decision != "KEEP":
            continue
        for dn in discard_names:
            dn = str(dn).strip()
            src = registry.entities.get(dn)
            if not src or src.decision != "KEEP":
                continue
            # 合并频次 + 描述 + 别名
            tgt.freq += src.freq
            if src.rich_description:
                tgt.rich_description += "；" + src.rich_description
            if dn not in tgt.aliases:
                tgt.aliases.append(dn)
            for a in src.aliases:
                if a not in tgt.aliases and a != keep_name:
                    tgt.aliases.append(a)
            registry._mark_discard(src, f"L3合并→{keep_name}({reason})")
            reason_key = f"L3合并({reason[:30]})"
            registry.discard_reasons[reason_key] = registry.discard_reasons.get(reason_key, 0) + 1
            merge_applied += 1
            logger.info("[Layer3 Merge] %s → %s (%s)", dn, keep_name, reason)

    # ── 3b. 执行 downgrade ──
    downgrade_applied = 0
    for item in downgrades:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        reason = str(item.get("reason", "LLM冗余检测"))[:40]
        if not name:
            continue
        entity = registry.entities.get(name)
        if entity and entity.decision == "KEEP":
            registry._mark_discard(entity, f"L3({reason})")
            reason_key = f"L3({reason[:30]})"
            registry.discard_reasons[reason_key] = registry.discard_reasons.get(reason_key, 0) + 1
            downgrade_applied += 1
            logger.info("[Layer3 Downgrade] %s → %s", name, reason)

    # ── 4. 写缓存 (Defect #4) ──
    if cache_enabled:
        # 用变更前的快照键（与读取键一致），否则有变更的运行缓存永不命中
        _layer3_decision_cache.set(ck_pre, {
            "downgrades": downgrades,
            "merges": merges,
            "notes": notes,
        })

    # ── 5. 权重联动 (Defect #6) ──
    _reconcile_weights(registry)

    # ── 6. 方差日志 (Defect #8) ──
    _log_variance(total_kept, downgrades, merges, notes, domain)
    _persist_variance(entry=_layer3_variance_log[-1], log_file=cfg.get("log_file", ""))

    # ── 7. 日志 ──
    total_changes = merge_applied + downgrade_applied
    if total_changes > 0:
        parts = []
        if merge_applied:
            parts.append(f"合并 {merge_applied}")
        if downgrade_applied:
            parts.append(f"降级 {downgrade_applied}")
        log_msg = f"Layer3 交叉裁决: {total_kept} KEEP → {registry.kept} KEEP ({', '.join(parts)})"
        if notes:
            log_msg += f" [{notes}]"
        if log_fn:
            log_fn("agents", log_msg)
    else:
        if log_fn:
            log_fn("agents",
                   f"Layer3 交叉裁决: {total_kept} KEEP 无冗余"
                   f"{' — ' + notes if notes else ''}"
                   f"{' (≥' + str(warn_threshold) + '实体无冗余，建议人工复核)' if total_kept >= warn_threshold else ''}")
    logger.info(
        "[Layer3] 完成: %d KEEP → %d KEEP, 合并 %d, 降级 %d",
        total_kept, registry.kept, merge_applied, downgrade_applied,
    )


def _normalize_merge_item(m: dict) -> tuple[str, list[str], str]:
    """把 LLM 合并决策归一化为 (keep_name, discard_names, reason)。

    兼容两种 schema：
      - prompt 约定 schema：{"source": "被合并名", "target": "保留名", "reason": ...}
      - 旧代码 schema：    {"keep": "保留名", "discard": ["被合并名", ...], "reason": ...}

    修复（P1）：旧代码只读 keep/discard，而 L3 prompt 要求输出 source/target →
    keep_name 恒为空 → `if not keep_name: continue` 跳过一切合并 →
    LLM 合并功能从未生效过（方差日志恒记 0，掩盖了失效）。"""
    keep_name = str(m.get("keep") or m.get("target") or "").strip()
    raw_discard = m.get("discard", [])
    discard_names: list[str] = []
    if isinstance(raw_discard, list):
        discard_names = [str(x).strip() for x in raw_discard if str(x).strip()]
    src = str(m.get("source") or "").strip()
    if src and src != keep_name and src not in discard_names:
        discard_names.append(src)
    reason = str(m.get("reason", ""))[:40]
    return keep_name, discard_names, reason


def _apply_layer3_result(registry: EntityRegistry, result: dict) -> None:
    """Defect #4: 从缓存结果应用到 registry (纯代码, 无 LLM)。

    P2-15: 与新鲜路径（_layer3_cross_validate 3a/3b）对齐——
    ① 合并时转移 src.aliases；② 合并/降级均递增 discard_reasons
    （旧版缓存路径不递增 → orchestrator 排除明细漏报）。
    """
    downgrades = result.get("downgrades", [])
    merges = result.get("merges", [])

    # 执行 merge
    for m in merges:
        if not isinstance(m, dict):
            continue
        keep_name, discard_names, reason = _normalize_merge_item(m)
        if not keep_name or not discard_names:
            continue
        reason = reason or "缓存合并"
        tgt = registry.entities.get(keep_name)
        if not tgt or tgt.decision != "KEEP":
            continue
        for dn in discard_names:
            dn = str(dn).strip()
            src = registry.entities.get(dn)
            if not src or src.decision != "KEEP":
                continue
            tgt.freq += src.freq
            if src.rich_description:
                tgt.rich_description += "；" + src.rich_description
            if dn not in tgt.aliases:
                tgt.aliases.append(dn)
            # P2-15①: 转移源实体别名（与新鲜路径 L1585-1587 一致）
            for a in src.aliases:
                if a not in tgt.aliases and a != keep_name:
                    tgt.aliases.append(a)
            registry._mark_discard(src, f"L3合并→{keep_name}({reason})")
            # P2-15②: 递增排除明细计数（与新鲜路径一致）
            reason_key = f"L3合并({reason[:30]})"
            registry.discard_reasons[reason_key] = registry.discard_reasons.get(reason_key, 0) + 1

    # 执行 downgrade
    for item in downgrades:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        reason = str(item.get("reason", "缓存冗余"))[:40]
        entity = registry.entities.get(name)
        if entity and entity.decision == "KEEP":
            registry._mark_discard(entity, f"L3({reason})")
            # P2-15②: 递增排除明细计数（与新鲜路径一致）
            reason_key = f"L3({reason[:30]})"
            registry.discard_reasons[reason_key] = registry.discard_reasons.get(reason_key, 0) + 1


def _resolve_hierarchy(
    registry: EntityRegistry,
    cfg: dict | None = None,
    log_fn: Any = None,
    domain: str = "",
) -> None:
    """Defect #7: 配置驱动的兜底层级修正。

    cfg=None 时使用内置硬编码规则 (兼容旧调用)。

    政治域例外（domain="politics"）：跳过"人物归入国家"丢弃——政治域
    人物是独立博弈主体（权力来自法定职位/选民授权，而非国家附属），
    LLM 失败时机械套用地缘域"人物→国家"映射会把种子材料的核心人物
    （代总统/宪法法院院长等）全部误杀。
    """
    kept_entities = registry.get_kept()
    kept_names = {e.name for e in kept_entities}
    to_discard: list[tuple[RegisteredEntity, str]] = []

    # 读取配置的兜底规则（防御：cfg 非 dict 时视为无配置，而非崩溃）
    if not isinstance(cfg, dict):
        cfg = {}
    fallback = cfg.get("fallback_rules", {}) or {}
    org_threshold = fallback.get("org_overlap_threshold", 3)
    custom_org_map: dict = fallback.get("org_members_map", {})
    custom_person_map: dict = fallback.get("person_country_map", {})

    # 合并内置 + 配置
    org_map = {**_ORG_MEMBERS}
    if isinstance(custom_org_map, dict):
        for k, v in custom_org_map.items():
            org_map[str(k)] = frozenset(str(x) for x in (v if isinstance(v, list) else []))

    person_map = {**_PERSON_COUNTRY}
    if isinstance(custom_person_map, dict):
        for k, v in custom_person_map.items():
            person_map[str(k)] = str(v)

    for e in kept_entities:
        if e.name in org_map:
            core = org_map[e.name]
            overlap = core & kept_names
            if len(overlap) >= org_threshold:
                to_discard.append((e, f"组织(成员国重叠:{len(overlap)}国)"))
        elif e.name in person_map and domain != "politics":
            # 政治域例外：人物是独立博弈主体，不做"归入国家"机械丢弃
            country = person_map[e.name]
            if country in kept_names:
                to_discard.append((e, f"人物(归入{country})"))

    for e, reason in to_discard:
        registry._mark_discard(e, reason)

    if to_discard and log_fn:
        log_fn("agents", f"兜底层级修正: {len(to_discard)} 个重叠实体降级")
    if to_discard:
        logger.info("[EntityRegistry] 兜底修正: %d 个重叠实体降级", len(to_discard))


def _promote_if_no_tier1(registry: EntityRegistry, log_fn: Any = None) -> None:
    """零智能体安全网：全部判定后不存在任何 tier1 时，晋升最高频 tier2。

    tier1 为空 → 智能体工厂生成 0 个智能体 → 推演空转"无结果"。触发场景：
    LLM 把实体全部降级 / LLM 失败后兜底规则误判 / 硬规则清退全部 tier1。
    与其让推演空转，不如晋升唯一最核心候选并显式记日志供人工复核。
    判定以 get_tier1()/get_tier2() 实际列表为准（不信任可能漂移的计数器）。
    """
    if registry.get_tier1():
        return
    tier2 = registry.get_tier2()  # 已按 freq 降序
    if not tier2:
        return
    top = tier2[0]
    top.tier = 1
    top.reason = f"{top.reason};兜底晋升(无一级实体)".strip(";")
    if registry.tier2_count > 0:
        registry.tier2_count -= 1
    registry.tier1_count += 1
    msg = (f"兜底晋升: {top.name} (freq={top.freq}) —— 无 tier1 实体，"
           f"提升最高频 tier2 为核心博弈者以避免推演空转")
    if log_fn:
        log_fn("agents", msg)
    logger.warning("[EntityRegistry] %s", msg)


# ────────────────────────────────────────────────────────────
# 去重回退 (Layer 1 不可用时)
# ────────────────────────────────────────────────────────────

# 地理特征拒绝后缀：以此类词结尾的实体是非决策的地理概念，不参与
# 子串式强制合并/白名单提级（"朝鲜"⊂"朝鲜半岛"、"中国"⊂"中国地区"
# 等典型误配会把地理实体抬进决策层/吸走主权实体）
_GEO_DENY_SUFFIX = ("半岛", "地区", "区域", "山区", "海域", "方向",
                    "边境", "河流", "湖泊", "海洋")


def _dedup_fallback(
    raw: list[dict],
    alias_map: dict[str, str],
) -> list[dict]:
    seen: set[str] = set()
    deduped: list[dict] = []
    for p in raw:
        name = p.get("name", "")
        std_name = alias_map.get(name, name)
        if std_name in seen:
            continue
        seen.add(std_name)
        d = {"name": std_name, "type": p.get("type", "Unknown"),
             "description": p.get("description", ""), "aliases": [],
             "id": p.get("id", "")}
        if std_name != name:
            d.setdefault("aliases", []).append(name)
        deduped.append(d)

    if len(deduped) > 1:
        names = [d["name"] for d in deduped]
        name_to_d = {d["name"]: d for d in deduped}
        merged: dict[str, str] = {}
        for i, short in enumerate(names):
            if not short or short in merged:
                continue
            for j, long in enumerate(names):
                if i == j or not long or long in merged:
                    continue
                if len(long) - len(short) >= 2 and short in long and (
                        long.startswith(short) or long.endswith(short)) and (
                        # P2 修复：地理特征拒绝——"朝鲜"⊂"朝鲜半岛"类误配
                        # 会把主权实体吞进地理概念（回退路径无 LLM 兜底）
                        not long.endswith(_GEO_DENY_SUFFIX)):
                    merged[short] = long
                    if short in name_to_d and long in name_to_d:
                        sd = name_to_d[short]
                        ld = name_to_d[long]
                        if sd.get("description") and not ld.get("description"):
                            ld["description"] = sd["description"]
                        ld.setdefault("aliases", [])
                        if short not in ld["aliases"]:
                            ld["aliases"].append(short)
                    break
        if merged:
            def _resolve(n: str) -> str:
                while n in merged and merged[n] != n:
                    n = merged[n]
                return n
            # 修复：旧条件 `_resolve(n) not in {合并目标集合}` 会把合并目标的
            # **长名本身**也剔除（长名 resolve 后仍在集合中），导致被合并实体对
            # 双方全部消失。正确语义：仅剔除作为合并来源的短名，保留（解析后的）长名。
            deduped = [
                name_to_d[_resolve(n)] for n in names
                if n not in merged
            ]
            deduped = list({d.get("name", ""): d for d in deduped if d is not None}.values())

    return deduped


# ────────────────────────────────────────────────────────────
# 构建入口
# ────────────────────────────────────────────────────────────

async def build_registry(
    graph: Any,
    preprocessor: Any = None,
    intel_list: list[dict] | None = None,
    source_material: str = "",
    domain: str = "",
    log_fn: Any = None,
) -> EntityRegistry:
    """多层 LLM 流水线构建实体注册表。

    流程：
      ≤12K 字: Layer 1 (单次归一化) → Layer 2 (逐批判定)
      >12K 字: 分片归一化 → 内存合并 → LLM 精修 → Layer 2
    """

    # ── 1. 从 Kuzu 读取所有实体 ──
    # 修复（P3）：改用公开 query() API（含 _check_conn 连接守卫），不再穿透
    # graph._conn 私有属性——旧版绕过连接检查，图已关闭时会 AttributeError。
    rows = graph.query(
        f"MATCH (e:{graph.NODE_TABLE}) RETURN e.id, e.name, e.type, e.description"
    )
    raw_fragments: list[dict] = [
        {"id": r[0], "name": r[1], "type": r[2], "description": r[3]}
        for r in rows
    ]

    if not raw_fragments:
        return EntityRegistry()

    # ── 2. 频次数据 ──
    freq_map: dict[str, int] = {}
    if preprocessor and getattr(preprocessor, "result", None):
        # P2 修复：拷贝——旧版直接引用 preprocessor.result.entity_frequencies，
        # 下方别名频次回填会原位写穿共享的 PreprocessResult（污染下游
        # 实体质量预检/叙事排序器看到的频次统计）
        freq_map = dict(getattr(preprocessor.result, "entity_frequencies", {}) or {})

    # ── 3. 构建别名映射 ──
    alias_to_std: dict[str, str] = {}
    if preprocessor and getattr(preprocessor, "result", None):
        for std, aliases in preprocessor.result.entity_aliases.items():
            alias_to_std[std] = std
            for a in aliases:
                alias_to_std[a] = std
    for e in (intel_list or []):
        canon = (e.get("name") or "").strip()
        if canon:
            alias_to_std[canon] = canon
            for a in e.get("aliases", []):
                a = str(a).strip()
                if a:
                    alias_to_std[a] = canon

    for name, std in alias_to_std.items():
        if name != std and name in freq_map and std not in freq_map:
            freq_map[std] = max(freq_map.get(std, 0), freq_map[name])

    # ── 4. Layer 1 ──
    from strategy_forge.core.config import config as _cfg
    use_llm = bool(_cfg.deduction_llm_review and source_material)
    source_len = len(source_material) if source_material else 0

    # P1-2: 分片阈值从配置读取
    l3cfg = _load_layer3_config(domain)
    shard_threshold = int(l3cfg.get("shard_threshold", _SHARD_THRESHOLD))
    use_shard_path = source_len > shard_threshold

    normalized = None
    # P1-3: Layer1 结果缓存 (domain加入cache key防止跨域误复用)
    l1_cache_enabled = bool(l3cfg.get("l1_cache_enabled", True))
    if l1_cache_enabled and source_material:
        l1_key = hashlib.md5(f"{source_material}|{domain}".encode()).hexdigest()
        cached_l1 = _layer1_normalize_cache.get(l1_key)
        if cached_l1:
            normalized = list(cached_l1)  # type: list[dict]
            if log_fn:
                log_fn("agents", "Layer1 缓存命中: 跳过归一化")

    if use_llm and normalized is None:
        try:
            if use_shard_path:
                normalized = await _layer1_shard_pipeline(
                    raw_fragments, source_material, freq_map, log_fn, domain
                )
            else:
                normalized = await _layer1_normalize(
                    raw_fragments, source_material, freq_map, log_fn, domain
                )
            # 写 L1 缓存
            if l1_cache_enabled and source_material and normalized:
                l1_key = hashlib.md5(f"{source_material}|{domain}".encode()).hexdigest()
                _layer1_normalize_cache.set(l1_key, normalized)
        except Exception as e:
            logger.warning("[Layer1] 归一化失败: %s, 回退到去重", e)
            if log_fn:
                log_fn("agents", f"Layer1 失败({type(e).__name__})，回退去重")
            normalized = _dedup_fallback(raw_fragments, alias_to_std)
    elif normalized is None:
        normalized = _dedup_fallback(raw_fragments, alias_to_std)

    # ── 5. 附件频次 + intel 信息 ──
    intel_map: dict[str, dict] = {}
    if intel_list:
        for e in intel_list:
            nm = (e.get("name") or "").strip()
            if nm:
                intel_map[nm] = e
            for a in e.get("aliases", []):
                a = str(a).strip()
                if a and a not in intel_map:
                    intel_map[a] = e

    # ── 5.0 从 raw_fragments 构建 name→id 映射，回填 Layer1 丢失的 Kuzu 实体 ID ──
    name_to_kuzu_id: dict[str, str] = {}
    alias_to_kuzu_id: dict[str, str] = {}
    for frag in raw_fragments:
        fid = (frag.get("id") or "").strip()
        fname = (frag.get("name") or "").strip()
        if fid and fname:
            name_to_kuzu_id[fname] = fid
    # 从 intel_map 扩增别名映射（解决 Layer1 查重后名称变更的归位问题）
    for nm, info in intel_map.items():
        if nm in name_to_kuzu_id:
            for a in info.get("aliases", []):
                a = str(a).strip()
                if a and a not in alias_to_kuzu_id:
                    alias_to_kuzu_id[a] = name_to_kuzu_id[nm]
        for a in info.get("aliases", []):
            a = str(a).strip()
            if a in name_to_kuzu_id and nm not in name_to_kuzu_id:
                name_to_kuzu_id[nm] = name_to_kuzu_id[a]

    entity_list: list[dict] = []
    for ne in normalized:
        nm = ne["name"]
        fm = freq_map.get(nm, 0)
        # P2 修复：别名频次回填——Layer1 归一化改名后（如"史先生"→"史密斯"），
        # freq_map 只有原名条目；上方别名回填只覆盖预处理器/intel 已知别名，
        # LLM 新合并的别名不在其中 → 规范实体频次恒 0，下游频次加权/排序
        # 对合并实体全部失真
        if not fm:
            for _a in ne.get("aliases", []):
                _af = freq_map.get(str(_a), 0)
                if _af > fm:
                    fm = _af
        intel = intel_map.get(nm, {})
        aliases = list(ne.get("aliases", []))
        if not aliases and intel.get("aliases"):
            aliases = [str(a) for a in intel["aliases"] if a != nm]
        # 已保留的 ID（分片归一化合并时保留）
        raw_id = (ne.get("id") or "").strip()
        # 从 raw_fragments 回填（同名匹配 → 别名匹配 → 空）
        kuzu_id = raw_id or name_to_kuzu_id.get(nm) or ""
        if not kuzu_id:
            for a in [nm] + aliases:
                if a in name_to_kuzu_id:
                    kuzu_id = name_to_kuzu_id[a]
                    break
        if not kuzu_id:
            kuzu_id = alias_to_kuzu_id.get(nm) or ""
        entity_list.append({
            "name": nm,
            "type": ne.get("type", "Unknown"),
            "freq": fm,
            "aliases": aliases,
            "description": ne.get("description", ""),
            "parent": str(intel.get("parent") or ""),
            "id": kuzu_id,
        })

    # ── 5.1 描述富化层：从 Kuzu 原始碎片补全缺失的描述 ──
    # Layer1 JSON 解析失败回退 dedup 时描述会丢失——此步用 Kuzu 原始节点描述补救
    enriched = 0
    for e in entity_list:
        if e.get("description", "").strip():
            continue  # 已有富描述，跳过
        nm = e["name"]
        aliases = set(e.get("aliases", [])) | {nm}
        descs: list[str] = []
        # 修复（P3）：精确匹配优先；子串匹配仅在无精确命中时兜底，且双方须
        # >=3 字。旧版 `fname in nm or nm in fname` 只要 >=2 字就拼描述——
        # "美国"/"中国"/"政府" 等 2 字名与 "美国政府"/"中国美国商会" 等复合名
        # 大量误配，把无关碎片描述拼到实体上（比缺失描述更有害）。
        for frag in raw_fragments:
            fname = frag.get("name", "")
            if fname and fname in aliases:
                d = (frag.get("description") or "").strip()
                if d and d not in descs:
                    descs.append(d)
        if not descs:
            for frag in raw_fragments:
                fname = frag.get("name", "")
                if (fname and len(fname) >= 3 and len(nm) >= 3
                        and (fname in nm or nm in fname)):
                    d = (frag.get("description") or "").strip()
                    if d and d not in descs:
                        descs.append(d)
        if descs:
            e["description"] = "；".join(descs)[:300]
            enriched += 1
    if enriched and log_fn:
        log_fn("agents", f"描述富化: {enriched} 个实体补全了 Kuzu 原始描述")

    # ── 6. 构建 Registry 骨架 ──
    registry = EntityRegistry()
    registry.total = len(entity_list)

    if not use_llm:
        reg_entities = []
        for e in entity_list:
            reg_entities.append(RegisteredEntity(
                id=e.get("id", ""),
                name=e["name"], type=e["type"], freq=e["freq"],
                decision="PENDING", reason="",
                parent=e["parent"], aliases=e["aliases"],
                rich_description=e["description"],
            ))
        for re in reg_entities:
            registry.entities[re.name] = re
        _fallback_classify(registry, reg_entities, log_fn, domain=domain)
        # 修复：旧写法 `_resolve_hierarchy(registry, log_fn)` 把 log_fn 落入 cfg
        # 形参 → `(cfg or {}).get(...)` 对函数对象调 .get → AttributeError，
        # 无 LLM 兜底路径必崩。必须用关键字传参。
        _resolve_hierarchy(registry, log_fn=log_fn, domain=domain)
        _enforce_actor_hard_rules(registry, log_fn)  # P0: 非主体硬规则（兜底路径同样生效）
        _promote_if_no_tier1(registry, log_fn)  # 零智能体安全网（硬规则之后）
        return registry

    # ── 7. Layer 2 ──
    # 从 domain_prompts.json 读取域专属规则
    domain_rules = _DEFAULT_DOMAIN_RULES
    if domain:
        from strategy_forge.core.rule_templates import get_domain_prompt
        _l2_rules = get_domain_prompt(domain, "l2_entity_rules") or ""
        _l2_table = get_domain_prompt(domain, "l2_tier_table") or ""
        if _l2_rules or _l2_table:
            domain_rules = _l2_rules + "\n\n" + _l2_table
            if log_fn:
                log_fn("agents", f"域 {domain} L2 规则已加载")
    try:
        decisions = await _layer2_classify_all(entity_list, source_material, batch_size=10, log_fn=log_fn, domain_rules=domain_rules)
    except Exception as e:
        logger.warning("[Layer2] 判定失败: %s, 回退兜底", e)
        if log_fn:
            log_fn("agents", f"Layer2 失败({type(e).__name__})，回退兜底")
        reg_entities = []
        for e in entity_list:
            reg_entities.append(RegisteredEntity(
                id=e.get("id", ""),
                name=e["name"], type=e["type"], freq=e["freq"],
                decision="PENDING", reason="",
                parent=e["parent"], aliases=e["aliases"],
                rich_description=e["description"],
            ))
        for re in reg_entities:
            registry.entities[re.name] = re
        _fallback_classify(registry, reg_entities, log_fn, domain=domain)
        _resolve_hierarchy(registry, log_fn=log_fn, domain=domain)  # 关键字传参，见上方说明
        _enforce_actor_hard_rules(registry, log_fn)  # P0: 非主体硬规则（兜底路径同样生效）
        _promote_if_no_tier1(registry, log_fn)  # 零智能体安全网（硬规则之后）
        return registry

    # ── 8. 应用判定 ──
    # 白名单强制一级：_force_keep 中的实体无视 Layer 2 分类
    force_keep_list = _alias_data.get("_force_keep", {})
    force_base = set(force_keep_list.get("all", []))
    force_base.update(force_keep_list.get(domain, []))
    # 扩增：白名单条目 + 它们的别名 (从别名词典中获取)
    force_expanded: set[str] = set(force_base)
    alias_dict = _alias_data.get(domain, {})
    for fname in force_base:
        aliases = alias_dict.get(fname, [])
        force_expanded.update(str(a) for a in aliases if a)
    if force_expanded:
        overridden = 0
        ent_aliases: dict[str, set[str]] = {}
        for e in entity_list:
            nm = e["name"]
            aliases_set = set(e.get("aliases", []))
            ent_aliases[nm] = aliases_set
        for name in list(decisions.keys()):
            # 匹配 1: 精确匹配 expanded 集合
            matched = name in force_expanded
            # 匹配 2: 实体别名命中
            if not matched:
                for fa in ent_aliases.get(name, set()):
                    if fa in force_expanded:
                        matched = True
                        break
            # 匹配 3: 白名单条目是实体名的子串 (e.g. "中国" matches "中方")
            # P2 修复：地理特征拒绝后缀守卫——"朝鲜"⊂"朝鲜半岛"类误配
            # 会把非决策地理实体强制抬进 tier1 决策层
            if not matched:
                for fname in force_base:
                    if (len(fname) >= 2 and fname in name
                            and not name.endswith(_GEO_DENY_SUFFIX)):
                        matched = True
                        break
            # 匹配 4: 逆: 实体名是白名单条目的子串 (e.g. "美" matches "美国")
            if not matched:
                for fname in force_base:
                    if (len(name) >= 2 and name in fname
                            and not name.endswith(_GEO_DENY_SUFFIX)):
                        matched = True
                        break
            if matched and decisions[name].get("tier", 3) != 1:
                decisions[name] = {"decision": "KEEP", "tier": 1, "reason": "白名单强制一级"}
                overridden += 1
        if overridden and log_fn:
            log_fn("agents", f"白名单覆盖: {overridden} 个实体强制 tier=1")

    missing_ids: list[str] = []
    for e in entity_list:
        d = decisions.get(e["name"], {"decision": "DISCARD", "tier": 3, "reason": "未判定"})
        tier = int(d.get("tier", 3))
        if tier not in (1, 2, 3):
            tier = 3
        kuzu_id = e.get("id", "").strip()
        if not kuzu_id and tier in (1, 2):
            missing_ids.append(e["name"])
        re = RegisteredEntity(
            id=kuzu_id,
            name=e["name"], type=e["type"], freq=e["freq"],
            decision=d["decision"], reason=d["reason"],
            parent=e["parent"], aliases=e["aliases"],
            rich_description=e["description"],
            tier=tier, tier_evidence=d.get("reason", "")[:80],
            group=d.get("group", ""),
        )
        registry.entities[e["name"]] = re
        if tier in (1, 2):
            registry.kept += 1
            if tier == 1:
                registry.tier1_count += 1
            else:
                registry.tier2_count += 1
        else:
            registry.discarded += 1
            reason_key = f"L2({re.reason[:30]})"
            registry.discard_reasons[reason_key] = registry.discard_reasons.get(reason_key, 0) + 1

    if log_fn:
        log_fn("agents",
               f"注册中心: tier1={registry.tier1_count}核心 tier2={registry.tier2_count}次级 "
               f"tier3={registry.discarded}丢弃 / {registry.total}总计")
    logger.info("[EntityRegistry] tier1=%d tier2=%d tier3=%d",
                registry.tier1_count, registry.tier2_count, registry.discarded)
    if missing_ids:
        logger.warning("[EntityRegistry] %d tier1/2 entities missing Kuzu ID: %s",
                       len(missing_ids), ", ".join(missing_ids[:10]))
        if log_fn:
            log_fn("agents", f"⚠ 实体注册中 {len(missing_ids)} 个实体缺失 Kuzu ID (关系反哺将跳过): "
                   + ", ".join(missing_ids[:8]))

    # ── 9. Layer 3: 交叉裁决 ──
    await _layer3_cross_validate(registry, source_material, log_fn, domain)

    # ── 10. 非主体硬规则（P0）：LLM 分级/白名单/L3 之后的确定性守卫——
    # 文档/协议/事件类实体无论被谁判成什么 tier，一律不得成为博弈者 ──
    _enforce_actor_hard_rules(registry, log_fn)

    # ── 10b. 零智能体安全网：LLM 把实体全部降级/硬规则清退后若无任何
    # tier1，晋升最高频 tier2，避免智能体工厂 0 智能体、推演空转 ──
    _promote_if_no_tier1(registry, log_fn)

    if log_fn:
        log_fn("agents", f"EntityRegistry: {registry.total} total, "
               f"tier1={registry.tier1_count} tier2={registry.tier2_count} DISCARD={registry.discarded}")
    logger.info("[EntityRegistry] 完成: tier1=%d tier2=%d / %d",
                registry.tier1_count, registry.tier2_count, registry.total)
    return registry


# ────────────────────────────────────────────────────────────
# 分片流水线 (Layer 1 超长文本专用)
# ────────────────────────────────────────────────────────────

async def _layer1_shard_pipeline(
    raw_fragments: list[dict],
    source: str,
    freq_map: dict[str, int],
    log_fn: Any = None,
    domain: str = "",
) -> list[dict]:
    """超长文本分片路径：
    1. 滑动分片 7500+800
    2. 实体-分片文本匹配
    3. 每分片独立 LLM 保守归一化 (受控并发)
    4. 内存池合并 (代码, 毫秒级)
    5. LLM 全局精修 (仅裁定歧义)
    """

    shards = _shard_source(source)
    total = len(shards)
    if log_fn:
        log_fn("agents", f"Layer1 超长文本({len(source)}字) → {total} 分片 (每片{_SHARD_SIZE}字, 重叠{_SHARD_OVERLAP}字)")

    # 1. 实体-分片匹配
    shard_entities = _match_entities_to_shards(shards, raw_fragments)

    # 2. 并发控制：使用 FORGE_MAX_CONCURRENT 限制并行分片数
    from strategy_forge.core.providers import registry as _reg
    max_conc = max(1, _reg.max_concurrent)
    sem = asyncio.Semaphore(max_conc)
    if log_fn and max_conc < total:
        log_fn("agents", f"Layer1 分片并发控制: {total} 分片, 最大 {max_conc} 路并行")

    async def _run_shard(idx: int) -> list[dict]:
        async with sem:
            return await _layer1_shard_normalize(
                shards[idx], shard_entities[idx], idx + 1, total, log_fn
            )

    tasks = [_run_shard(i) for i in range(total)]
    all_batches = await asyncio.gather(*tasks, return_exceptions=True)

    # 3. 收集到内存池
    pool: list[dict] = []
    for i, batch in enumerate(all_batches):
        if isinstance(batch, Exception):
            logger.warning("[Shard L1] 分片 %d 异常: %s", i + 1, batch)
            # 异常分片 → 保守保留原始碎片
            for e in shard_entities[i]:
                pool.append({
                    "name": e.get("name", ""),
                    "aliases": e.get("aliases", []),
                    "type": e.get("type", "Unknown"),
                    "description": (e.get("description") or "")[:150],
                    "id": e.get("id", ""),
                })
            continue
        pool.extend(batch)

    if log_fn:
        log_fn("agents", f"Layer1 内存池: {len(pool)} 局部实体 (来自 {total} 个分片)")

    # 4. 内存代码合并
    merged, conflicts = _memory_merge(pool, domain)
    if log_fn:
        log_fn("agents", f"Layer1 内存合并: {len(pool)} 局部 → {len(merged)} 预合并"
               f" (检测 {len(conflicts)} 对歧义)")

    # 5. LLM 精修
    try:
        final = await _layer1_global_refine(merged, conflicts, source, log_fn)
    except Exception as e:
        logger.warning("[Global Refine] LLM 精修失败: %s, 使用代码合并结果", e)
        if log_fn:
            log_fn("agents", f"Layer1 精修失败({type(e).__name__})，使用代码合并结果")
        final = merged

    return final


# ── 调试入口 ──
if __name__ == "__main__":
    import asyncio
    import sys
    from pathlib import Path
    if len(sys.argv) < 2:
        print("用法: python -m strategy_forge.engine.entity_registry <session_db> <graph_dir>")
        sys.exit(1)
    db = Path(sys.argv[1])
    graph_dir = Path(sys.argv[2])
    from strategy_forge.storage.graph_store import DeductionGraphStore
    graph = DeductionGraphStore(str(graph_dir))
    async def preview():
        registry = await build_registry(graph)
        print(registry.summary())
    asyncio.run(preview())
    graph.close()
