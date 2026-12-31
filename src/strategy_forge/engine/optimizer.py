"""策略优化器 (Optimizer) — 蒙特卡洛多方案对比层。

在推演引擎之上增加一层：对同一种子材料，针对多个“策略指令(方案)”各运行 N 次
隔离的并行推演（每次微调温度/随机种子），用 LLM 依据统一“目标条件”评估每次结局，
统计胜率均值/置信区间/成功率/成本，并通过帕累托前沿筛选推荐方案。

设计要点：
- 自建基线：优化器自己跑一次 Phase1-3（本体→图谱→智能体），M 个方案共享该基线。
- 隔离：每次模拟使用 persist_events=False 的 SimulationEngine（纯内存，不写库），
  保证 M×N 次相互隔离、可并发、不污染主会话数据。
- 失败传播：基线构建失败或产出 0 智能体时抛出明确错误，绝不静默返回空统计。
- 统计仅用标准库 statistics，无第三方依赖。
"""
from __future__ import annotations

import asyncio
import contextlib
import copy
import logging
import math
import random
import statistics
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from string import Template
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class SimulationOutcome:
    success: bool
    win_score: float   # 0-1，达成目标条件的程度
    cost: float        # 0-1，付出的代价/风险（越高越差）
    rationale: str


@dataclass
class RunResult:
    scenario: str
    iteration: int
    seed: int
    temperature: float
    outcome: SimulationOutcome
    action_count: int
    # 场景索引（P2 修复：同名场景区分依据；-1 = 未知/旧结果，_analyze 按展示名回退分组）
    scenario_index: int = -1


_EVAL_PROMPT = """你是推演结果评估专家。请依据“目标条件”评估本次推演结局，并量化打分。

## 目标条件（唯一判定标准）
{win_condition}

## 本方案所采取的策略指令
{directive}

## 本次推演的关键动作（按时间顺序）
{events}

## 输出 JSON（仅输出 JSON，无任何解释/markdown）
{{"success": true 或 false, "win_score": 0.0到1.0之间的小数, "cost": 0.0到1.0之间的小数, "rationale": "30字以内的判定理由"}}
- success: 是否达成目标条件
- win_score: 达成目标条件的程度（越高越好）
- cost: 为达成所付出的代价/承担的风险（越高越差）

## 评分校准示例
场景：目标="市场份额达到50%"，最终份额48%，以持续价格战获得，品牌从35%跌至18%

正确评分：
{{"success": false, "win_score": 0.72, "cost": 0.68, "rationale": "接近目标但品牌代价过大"}}

错误评分（不推荐）：
{{"success": true, "win_score": 0.95, "cost": 0.1, "rationale": "几乎达成目标"}}

- win_score 仅反映距离目标的客观差距，不因\"努力了\"而加分
- cost 反映阈值约束指标的平均损耗比例，品牌腰斩对应高 cost
"""


def _match_ref_two_pass(ref: str, candidates: list[tuple[str, Any]]) -> Any:
    """两遍名称匹配：精确优先，其次子串模糊。_own_entity_id / _judge_quantified 共用。

    candidates 为 (name, payload) 列表。规则：
    - 第一遍全量精确匹配（nm == ref）；
    - 无精确命中才退回子串模糊匹配（ref 须 ≥2 字；空名候选跳过——
      `"" in ref` 恒真，旧版单遍 first-match 会让空名或排在前面的模糊命中
      抢走真正的目标）。
    返回第一个命中的 payload；未命中返回 None。
    """
    ref = (ref or "").strip()
    if not ref:
        return None
    # 第一遍：精确匹配优先
    for nm, payload in candidates:
        if nm == ref:
            return payload
    # 第二遍：子串模糊匹配（仅当无精确命中；空名跳过）
    if len(ref) >= 2:
        for nm, payload in candidates:
            if nm and (ref in nm or nm in ref):
                return payload
    return None


def _own_entity_id(agents: list[Any], sc: dict[str, Any]) -> str:
    """解析场景 win_target.entity_ref → agent entity_id（模块级，便于单元测试）。

    修复（P3）：旧版单遍 first-match——`ref in nm or nm in ref` 子串匹配会让
    排在前面的模糊命中抢走本该精确命中的实体（如 ref="美国" 先遇到"美国驻X
    代表"就返回它，真正的"美国"agent 在其后永不匹配）。现改两遍：先全量精确
    匹配（nm == ref），无精确命中才退回子串模糊匹配（ref 须 ≥2 字）。
    未指定/未命中返回空串。模糊遍跳过空名（与 _judge_quantified 口径统一）。
    """
    ref = ((sc.get("win_target") or {}).get("entity_ref") or "").strip()
    candidates = [(getattr(a, "name", "") or "", getattr(a, "entity_id", "")) for a in agents]
    return _match_ref_two_pass(ref, candidates) or ""


class StrategyOptimizer:
    def __init__(self, engine: Any) -> None:
        self.engine = engine

    async def run_monte_carlo(
        self,
        session_id: str,
        scenarios: list[dict[str, str]],
        win_condition: str,
        iterations: int = 20,
        objective: str = "balanced",
        max_concurrent: int | None = None,
        cancel_event: asyncio.Event | None = None,
        progress_cb: Callable[[int, int, str, SimulationOutcome], None] | None = None,
    ) -> dict[str, Any]:
        import json as _json

        from strategy_forge.core.llm_client import DeductionLLMClient as LLMClient
        from strategy_forge.core.providers import registry as _reg
        from strategy_forge.core.token_counter import _current_phase, _current_session
        from strategy_forge.engine.models import DeductionAgentProfile
        from strategy_forge.engine.simulator import SimulationEngine

        # 设置 token 统计上下文
        _current_session.set(session_id)
        _current_phase.set("optimizer")

        def olog(msg: str) -> None:
            self.engine.log(session_id, "optimize", msg)

        session = self.engine.get_session(session_id)
        if session is None:
            raise RuntimeError("会话不存在，无法启动优化器")
        source = session.source_material or ""
        if not source.strip():
            raise RuntimeError("种子材料为空，无法进行推演优化")
        # 探索预算与主推演自适应上限解耦：优化器跑 M 方案 × N 迭代 × 轮数，
        # 若继承主推演的自适应上限（100 轮）将变成 M×N×100 轮的 token 爆炸；
        # 改用引擎默认轮数作探索预算，钳 [1,50]（防御遗留 config 巨值）
        total_rounds = max(1, min(int(_reg.default_rounds or 10), 50))
        max_concurrent = max_concurrent or _reg.max_concurrent
        # 确定性种子基：同一 session 的蒙特卡洛种子可跨重启复现
        # （旧版用未播种的全局 random → 同方案两次优化胜率统计完全不同）
        base_seed = zlib.crc32(session_id.encode("utf-8")) % (2**31)

        # ── 1. 复用主会话基线（实体/图谱/智能体已由正常推演流程构建并经过 sorter 过滤）──
        olog("优化器启动：复用主会话基线...")
        graph = self.engine.get_graph(session_id)
        # 从 Kuzu 读取已持久化的 Agent 节点（经过 agent_factory + intel_list 过滤）
        stored_agents = []
        try:
            stored_agents = graph.get_agents()
        except Exception as e:
            logger.warning("[Optimizer] 读取已存智能体失败: %s", e)
            stored_agents = []
        if stored_agents:
            agents = []
            type_map: dict[str, str] = {}
            try:
                erows = graph.query(f"MATCH (e:{graph.NODE_TABLE}) RETURN e.id, e.type")
                type_map = {r[0]: r[1] for r in erows if r[0] and r[1]}
            except Exception:
                pass
            for a in stored_agents:
                try:
                    goals = _json.loads(a.get("goals") or "[]")
                except (ValueError, TypeError):
                    goals = []
                agents.append(DeductionAgentProfile(
                    entity_id=a.get("id", ""),
                    name=a.get("name", ""),
                    persona=a.get("persona", ""),
                    background=a.get("background", ""),
                    goals=goals if isinstance(goals, list) else [],
                    entity_type=type_map.get(a.get("id", ""), ""),
                ))
            olog(f"复用主会话基线: {len(agents)} 个智能体（已通过 sorter 过滤）")
        else:
            raise RuntimeError("主会话未完成智能体生成，请先完成一次推演再使用优化器")

        if not agents:
            raise RuntimeError("基线构建完成但未产生任何智能体，请检查种子材料是否包含人物(Person)实体")

        # 量化模式：确定规则包 + 建立基线初始状态（只建一次，各次模拟深拷贝隔离）
        rule_engine = None
        base_states: dict[str, Any] = {}
        enable_multi_action = False
        max_actions = 3
        opt_env: dict[str, str] | None = None
        try:
            data = self.engine.session_store.get(session_id)
            cfg = (data or {}).get("config_json", {}) or {}
            if isinstance(cfg, str):
                import json as _json
                cfg = _json.loads(cfg)
            enable_multi_action = bool(cfg.get("enable_multi_action", False))
            try:
                max_actions = int(cfg.get("max_actions", 3))
            except (TypeError, ValueError):
                max_actions = 3
            weather = str(cfg.get("weather", "") or "").strip()
            terrain = str(cfg.get("terrain", "") or "").strip()
            opt_env = {"weather": weather, "terrain": terrain} if (weather or terrain) else None
            domain = (cfg.get("domain") or "narrative").strip()
            if domain not in ("", "narrative"):
                from strategy_forge.engine.rule_engine import RuleEngine
                if domain == "custom" and cfg.get("custom_rules"):
                    rule_engine = RuleEngine.from_custom(cfg["custom_rules"])
                elif domain == "auto":
                    detected = await RuleEngine.detect_domain(source, LLMClient())
                    if detected != "narrative":
                        rule_engine = RuleEngine.from_domain(detected)
                else:
                    rule_engine = RuleEngine.from_domain(domain)
            if rule_engine is not None:
                # 复用主会话已提取的种子指标（orchestrator 写入 config_json.seed_metrics），
                # 使优化器基线与主推演起点一致——旧版用规则包默认值，初始优劣势
                # 与主会话脱节，方案对比在错误的起跑线上进行
                from .orchestrator import match_seed_metrics
                _seed_metrics = cfg.get("seed_metrics", {}) or {}
                _matched_seed, _unmatched, _missing = match_seed_metrics(
                    _seed_metrics, [a.name for a in agents])
                if _matched_seed:
                    olog(f"基线种子指标: {len(_matched_seed)}/{len(agents)} 个实体复用主会话提取结果")
                for a in agents:
                    st = rule_engine.init_state(a.entity_id, a.name)
                    for m, v in (_matched_seed.get(a.name, {}) or {}).items():
                        if m in st.metrics:
                            with contextlib.suppress(TypeError, ValueError):
                                st.metrics[m] = max(0.0, min(100.0, float(v)))
                    base_states[a.entity_id] = st
                olog(f"量化模式: 领域={rule_engine.domain}，{len(base_states)} 个量化实体，胜负由数值阈值判定")
        except Exception as e:
            logger.warning("[Optimizer] 量化初始化失败，回退 LLM 评估: %s", e)
            rule_engine = None

        total = len(scenarios) * iterations
        olog(f"基线就绪：{len(agents)} 个智能体；开始 {len(scenarios)} 个方案 × {iterations} 次蒙特卡洛（共 {total} 次推演）")

        # ── 2. M×N 隔离模拟 + LLM 评估 ──
        eval_client = LLMClient()
        sem = asyncio.Semaphore(max(1, max_concurrent))
        results: list[RunResult] = []
        done = 0
        best_win = 0.0

        async def one_run(sc_idx: int, sc: dict[str, str], i: int) -> RunResult | None:
            nonlocal done, best_win
            if cancel_event is not None and cancel_event.is_set():
                return None
            # 确定性种子：crc32(base_seed + 方案名 + directive 哈希 + 迭代号)——同
            # session 同方案的蒙特卡洛可跨重启复现；温度抖动保留（增加结局多样性）
            # 但由同一种子导出。
            # P2 修复：种子键加入 directive 哈希——旧版只含方案名+迭代号，两个
            # 同名不同 directive 的方案会得到完全相同的种子（全部 run 同结局），
            # 方案对比失去意义。
            directive = str(sc.get("directive", "") or "").strip()
            dhash = zlib.crc32(directive.encode("utf-8"))
            seed = zlib.crc32(f"{base_seed}:{sc.get('name', '')}:{dhash}:{i}".encode()) % (2**31)
            temp = round(random.Random(seed).uniform(0.3, 0.7), 2)
            async with sem:
                if cancel_event is not None and cancel_event.is_set():
                    return None
                # directive 注入范围：场景带 entity_ref（己方）时只注入己方实体——
                # 旧版经 pre_goals 全局注入，对手智能体也"知晓"策略，方案对比被污染
                own_eid = _own_entity_id(agents, sc)
                _ref_raw = str((sc.get("win_target") or {}).get("entity_ref") or "").strip()
                if directive and own_eid:
                    run_pre_goals: list[str] = []
                    run_goals_by = {own_eid: [directive]}
                elif directive and _ref_raw and not own_eid:
                    # P2-2 修复：entity_ref 显式指定但解析失败（名称失配）——
                    # 旧版落入 else 全局注入，对手智能体也"知晓"己方策略（正是
                    # 限定注入要防的污染，且无日志痕迹）。现告警 + 不注入
                    # directive（本 run 作基线），保持方案间可比性
                    logger.warning(
                        "[Optimizer] 场景 '%s' 的 entity_ref='%s' 未解析到任何智能体，"
                        "directive 不注入（按基线运行）",
                        sc.get("name", "方案"), _ref_raw)
                    run_pre_goals = []
                    run_goals_by = {}
                else:
                    run_pre_goals = [directive] if directive else []
                    run_goals_by = {}
                # agent 深拷贝隔离：反思/人格演化会改写 agent.system_prompt_extra，
                # 旧版 M×N 次并发模拟共享同一批 agent 对象 → 跨 run 策略污染
                agents_copy = copy.deepcopy(agents)
                if rule_engine is not None:
                    # 量化模式：深拷贝基线状态隔离 → 数值阈值客观判胜负
                    states_copy = {eid: copy.deepcopy(st) for eid, st in base_states.items()}
                    sim = SimulationEngine(
                        agents=agents_copy, graph=graph, total_rounds=total_rounds,
                        log_fn=lambda _p, _m: None, preprocessor=None,
                        pre_goals=run_pre_goals, per_agent_goals=run_goals_by,
                        seed=seed, temperature=temp, persist_events=False, max_concurrent=None,
                        rule_engine=rule_engine, states=states_copy, enable_narrate=False,
                        enable_multi_action=enable_multi_action, max_actions=max_actions,
                        env=opt_env,
                    )
                    actions: list[Any] = []
                    for rnd in range(1, total_rounds + 1):
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        # P3-8: 收集 actions——旧版量化分支不收集，RunResult
                        # .action_count 恒 0（统计"动作数"失真；叙事分支已有收集）
                        rd = await sim.run_round(rnd)
                        actions.extend(rd.actions)
                    outcome = self._judge_quantified(rule_engine, states_copy, sc)
                else:
                    sim = SimulationEngine(
                        agents=agents_copy, graph=graph, total_rounds=total_rounds,
                        log_fn=lambda _p, _m: None, preprocessor=None,
                        pre_goals=run_pre_goals, per_agent_goals=run_goals_by,
                        seed=seed, temperature=temp, persist_events=False, max_concurrent=None,
                    )
                    actions = []
                    for rnd in range(1, total_rounds + 1):
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        rd = await sim.run_round(rnd)
                        actions.extend(rd.actions)
                    outcome = await self._evaluate_outcome(
                        eval_client, win_condition, sc.get("directive", ""), actions,
                    )
            done += 1
            best_win = max(best_win, outcome.win_score)
            if progress_cb is not None:
                progress_cb(done, total, sc.get("name", "方案"), outcome)
            olog(
                f"[{done}/{total}] {sc.get('name','方案')} 第{i+1}次: "
                f"{'达成' if outcome.success else '未达成'} 胜分{outcome.win_score:.2f} "
                f"成本{outcome.cost:.2f}（当前最高胜分 {best_win:.2f}）"
            )
            return RunResult(
                scenario=sc.get("name", "方案"), iteration=i, seed=seed,
                temperature=temp, outcome=outcome, action_count=len(actions),
                scenario_index=sc_idx,
            )

        tasks = []
        for sc_idx, sc in enumerate(scenarios):
            for i in range(iterations):
                if cancel_event is not None and cancel_event.is_set():
                    break
                tasks.append(asyncio.create_task(one_run(sc_idx, sc, i)))

        gathered = await asyncio.gather(*tasks, return_exceptions=True)
        failed_runs = 0
        for g in gathered:
            if isinstance(g, RunResult):
                results.append(g)
            elif isinstance(g, Exception):
                failed_runs += 1  # 失败 run 显式计数（旧版静默剔除，幸存者偏差不可见）
                logger.warning("[Optimizer] run failed: %s", g)

        cancelled = bool(cancel_event is not None and cancel_event.is_set())

        # ── 3. 统计与帕累托分析 ──
        report = self._analyze(results, scenarios, objective, win_condition)
        report["cancelled"] = cancelled
        report["completed_runs"] = len(results)
        # P3-8: 按实际创建的任务数计——取消时创建循环 break，len(tasks) <
        # total；旧版报计划总数，"有效结果 30/100"看似 70 次失败（实际从未
        # 创建），失败率失真
        report["total_runs"] = len(tasks)
        report["iterations"] = iterations
        report["failed_runs"] = failed_runs
        _eval_failed = sum(1 for r in results if r.outcome.rationale == "评估失败，取中值")
        if _eval_failed:
            report["eval_failed_runs"] = _eval_failed  # LLM 评估失败取中值的 run 数（稀释统计显著性）
        olog(
            ("优化已取消，" if cancelled else "优化完成，")
            + f"有效结果 {len(results)}/{len(tasks)}"
            + (f"，失败 {failed_runs} 次（未计入胜率但已报告）" if failed_runs else "")
            + (f"，评估失败取中值 {_eval_failed} 次" if _eval_failed else "")
            + (f"，推荐方案：{report['recommended']['name']}" if report.get("recommended") else "")
        )

        # ── 4. 推荐方案"代表性 run"：persist=True 生成叙事报告 + 点亮时间线/因果页 ──
        if not cancelled and rule_engine is not None and base_states and report.get("recommended"):
            try:
                import json
                rec_name = report["recommended"]["name"]
                # 按场景索引定位（同名场景不混淆）；旧结果无索引时按名回退
                rec_idx = report["recommended"].get("index", -1)
                rec_sc = scenarios[rec_idx] if 0 <= rec_idx < len(scenarios) else \
                    next((s for s in scenarios if s.get("name") == rec_name), None)
                if rec_sc is not None:
                    olog(f"为推荐方案「{rec_name}」生成代表性推演报告（报告/时间线/因果页）...")
                    rep_states = {eid: copy.deepcopy(st) for eid, st in base_states.items()}
                    _rec_directive = str(rec_sc.get("directive", "") or "").strip()
                    _rec_own = _own_entity_id(agents, rec_sc)
                    _rec_ref = str((rec_sc.get("win_target") or {}).get("entity_ref") or "").strip()
                    # P2-2: 与 one_run 同口径——entity_ref 指定但解析失败时
                    # 不全局注入（告警 + 基线运行）
                    if _rec_directive and _rec_own:
                        _rec_pre_goals: list[str] = []
                        _rec_goals_by = {_rec_own: [_rec_directive]}
                    elif _rec_directive and _rec_ref:
                        logger.warning(
                            "[Optimizer] 推荐方案 '%s' 的 entity_ref='%s' 未解析到"
                            "任何智能体，代表性推演不注入 directive（基线运行）",
                            rec_name, _rec_ref)
                        _rec_pre_goals = []
                        _rec_goals_by = {}
                    else:
                        _rec_pre_goals = [_rec_directive] if _rec_directive else []
                        _rec_goals_by = {}
                    rep_sim = SimulationEngine(
                        agents=copy.deepcopy(agents), graph=graph, total_rounds=total_rounds,
                        log_fn=lambda _p, _m: None, preprocessor=None,
                        pre_goals=_rec_pre_goals,
                        per_agent_goals=_rec_goals_by,
                        seed=20240101, temperature=0.6, persist_events=True, max_concurrent=None,
                        rule_engine=rule_engine, states=rep_states, enable_narrate=False,
                        enable_multi_action=enable_multi_action, max_actions=max_actions,
                        env=opt_env,
                    )
                    rep_rounds = []
                    for rnd in range(1, total_rounds + 1):
                        rep_rounds.append(await rep_sim.run_round(rnd))
                    from strategy_forge.engine.reporter import (
                        compute_objective_verdict,
                        generate_report,
                    )
                    session.current_round = total_rounds
                    # 修复（E6）：代表性报告同样注入客观裁决，避免"方案评分用
                    # judge()、报告结论靠 LLM 自由发挥"的口径分裂
                    _rep_verdict = None
                    with contextlib.suppress(Exception):
                        _rep_verdict = compute_objective_verdict(rule_engine, rep_states)
                    # P2-1 修复：旧版缺 states/thresholds/rule_engine——
                    # generate_report 的 is_narrative 在 states=None 时恒真 →
                    # 报告必走叙事分支，而 verdict 只在量化分支注入（E6 修复
                    # 成死代码），量化摘要/阈值线/initial_metrics 也全缺。
                    # 现与主推演路径（orchestrator _phase5_report）口径对齐。
                    # pre_goals 传 directive 作报告"核心问题"语境（注入范围的
                    # 己方/全局限定是运行期机制，报告为事后分析文档）
                    rep = await generate_report(
                        session=session, graph=graph, rounds=rep_rounds,
                        log_fn=lambda _p, _m: None, preprocessor=None,
                        verdict=_rep_verdict,
                        states=rep_states,
                        thresholds=rule_engine.pack.get("thresholds", {}) if rule_engine else None,
                        rule_engine=rule_engine,
                        pre_goals=[_rec_directive] if _rec_directive else [])
                    payload = {
                        "summary": rep.summary,
                        "key_events": rep.key_events,
                        "risk_alerts": rep.risk_alerts,
                        "recommendations": rep.recommendations,
                        "quantified": True,
                        "domain": rule_engine.domain,
                        "optimized_scenario": rec_name,
                        "final_states": {
                            eid: {"name": st.name, "metrics": st.metrics,
                                  "history": st.history[-60:],
                                  "alive": rule_engine.is_alive(st)}
                            for eid, st in rep_states.items()
                        },
                    }
                    if _rep_verdict:
                        payload["verdict"] = _rep_verdict
                    self.engine.session_store.update(
                        session_id, report_json=json.dumps(payload, ensure_ascii=False))
                    olog("代表性推演报告已生成")
            except Exception as e:
                logger.warning("[Optimizer] 代表性报告生成失败: %s", e)

        return report

    def _judge_quantified(self, rule_engine: Any, states: dict[str, Any],
                          scenario: dict[str, Any]) -> SimulationOutcome:
        """量化模式：按结构化目标条件读最终 EntityState 数值客观判胜负。

        当指定 entity_ref 时，使用 rule_engine.judge() 的加权成本计算。
        未指定时，使用规则包 elimination.weights（若存在）做加权平均健康度，
        无 weights 时回退等权平均。
        """
        win_target = dict(scenario.get("win_target") or {})
        ref = (win_target.get("entity_ref") or "").strip()
        # 场景未定义目标指标时，回退规则包缺省 win_targets（否则 judge 退化为全指标平均）
        if ref and not win_target.get("metrics"):
            pack_wt = rule_engine.pack.get("win_targets") or {}
            if pack_wt.get("metrics"):
                win_target = dict(pack_wt)
        target_state = None
        if ref:
            # P2 修复：复用 _own_entity_id 的两遍匹配口径（精确优先、空名跳过）。
            # 旧版单遍 first-match 且 `nm in ref` 未防 nm=""——states 里任何空名
            # 实体会让 `"" in ref` 恒真，抢走所有模糊匹配。
            target_state = _match_ref_two_pass(
                ref, [(getattr(st, "name", "") or "", st) for st in states.values()])
        if target_state is not None:
            j = rule_engine.judge(target_state, win_target)
            detail = ", ".join(f"{k}={v:.0f}" for k, v in target_state.metrics.items())
            return SimulationOutcome(success=j["success"], win_score=j["win_score"],
                                     cost=j["cost"], rationale=f"{target_state.name}: {detail}")
        # 缺省（未指定我方实体）：用全体存活率 + 加权健康度作客观评分
        if not states:
            return SimulationOutcome(False, 0.0, 1.0, "无量化实体")
        alive = sum(1 for st in states.values() if rule_engine.is_alive(st))
        n = len(states)
        win_score = round(alive / n, 4)
        # 使用规则包 elimination.weights 做加权平均，无 weights 时回退等权
        weights = rule_engine.pack.get("elimination", {}).get("weights", {})
        metric_list = getattr(rule_engine, "_metrics", []) or rule_engine.metrics()
        if not weights:
            weights = {m: 1.0 / len(metric_list) for m in metric_list} if metric_list else {}
        total_weighted = 0.0
        total_weight = 0.0
        for st in states.values():
            for m, w in weights.items():
                val = st.metrics.get(m, 0.0)
                total_weighted += val * w
                total_weight += w
        # P2 修复：旧版 max(1, total_weight) 在权重和 <1 时把分母抬到 1 →
        # 加权健康度被系统性低估（如权重和 0.4 时分母虚大 2.5 倍，cost 虚高）。
        # total_weight > 0 已由三元守卫保证，直接除。
        avg_weighted = (total_weighted / total_weight) / 100.0 if total_weight > 0 else 0.0
        cost = round(1.0 - avg_weighted, 4)
        return SimulationOutcome(success=win_score >= 0.5, win_score=win_score,
                                 cost=cost, rationale=f"存活 {alive}/{n}，加权健康度 {avg_weighted:.0%}")

    async def _evaluate_outcome(
        self, client: Any, win_condition: str, directive: str, actions: list[Any],
    ) -> SimulationOutcome:
        from strategy_forge.core.llm_client import Message

        from ._utils import extract_json, extract_text

        events = "\n".join(
            f"- {getattr(a, 'agent_id', '')[:8]} {getattr(a, 'action_type', '')}: "
            f"{getattr(a, 'content', '')[:80]}"
            for a in actions[-30:]
        ) or "（本次推演未产生有效动作）"

        prompt = Template(_EVAL_PROMPT).substitute(
            win_condition=win_condition or "（未指定，默认评估对主要角色是否有利）",
            directive=directive or "（无特定策略指令，自主行动）",
            events=events,
        )
        try:
            resp = await client.chat_json(
                [Message(role="user", content=prompt)],
                system="你是推演结果评估专家，只输出 JSON。",
                schema_name="optimizer_eval", temperature=0.1,
            )
            data = extract_json(extract_text(resp))
            if isinstance(data, dict):
                return SimulationOutcome(
                    success=bool(data.get("success", False)),
                    win_score=_clamp(data.get("win_score", 0.5)),
                    cost=_clamp(data.get("cost", 0.5)),
                    rationale=str(data.get("rationale", ""))[:120],
                )
        except Exception as e:
            logger.warning("[Optimizer] 结局评估失败: %s", e)
        return SimulationOutcome(success=False, win_score=0.5, cost=0.5, rationale="评估失败，取中值")

    def _analyze(
        self, results: list[RunResult], scenarios: list[dict[str, str]],
        objective: str, win_condition: str,
    ) -> dict[str, Any]:
        # 按场景索引分组（P2 修复：展示名相同的多个方案旧版按名分组会合并统计，
        # directive_map 按名 last-wins 互相覆盖 → 同名方案的胜率/成本被搅成一个）。
        # 无索引的旧结果（scenario_index=-1）按展示名回退分组，保持向后兼容。
        grouped: dict[Any, list[RunResult]] = {}
        for r in results:
            key: Any = r.scenario_index if r.scenario_index >= 0 else ("name", r.scenario)
            grouped.setdefault(key, []).append(r)

        def _scenario_info(key: Any, runs: list[RunResult]) -> tuple[int, str, str, str]:
            """返回该组的 (索引, 展示名, directive, entity_ref)。"""
            if isinstance(key, int):
                sc = scenarios[key] if 0 <= key < len(scenarios) else {}
                name = sc.get("name") or runs[0].scenario
                directive = str(sc.get("directive", "") or "")
                ref = str(((sc.get("win_target") or {}).get("entity_ref", "")) or "")
                return key, name, directive, ref
            name = runs[0].scenario
            match = next((s for s in scenarios if s.get("name", "方案") == name), None) or {}
            directive = str(match.get("directive", "") or "")
            ref = str(((match.get("win_target") or {}).get("entity_ref", "")) or "")
            return -1, name, directive, ref

        stats_list: list[dict[str, Any]] = []
        for key, runs in grouped.items():
            idx, name, directive, ref = _scenario_info(key, runs)
            wins = [r.outcome.win_score for r in runs]
            costs = [r.outcome.cost for r in runs]
            n = len(runs)
            succ = sum(1 for r in runs if r.outcome.success)
            mean = statistics.mean(wins) if wins else 0.0
            # P3-5: pstdev→stdev——wins 是迭代抽样的样本，样本标准差（n-1）
            # 才是无偏估计；总体标准差系统性低估方差 → CI95 过窄、高估方案
            # 差异显著性
            sd = statistics.stdev(wins) if n > 1 else 0.0
            ci = 1.96 * sd / math.sqrt(n) if n > 0 else 0.0
            cost_mean = statistics.mean(costs) if costs else 0.0
            stats_list.append({
                "index": idx,
                "name": name,
                "directive": directive,
                "entity_ref": ref,
                "runs": n,
                "success_rate": round(succ / n, 4) if n else 0.0,
                "win_mean": round(mean, 4),
                "win_stdev": round(sd, 4),
                "win_ci95": [round(max(0.0, mean - ci), 4), round(min(1.0, mean + ci), 4)],
                "cost_mean": round(cost_mean, 4),
                "is_pareto": False,
                "samples": [r.outcome.rationale for r in runs[:3] if r.outcome.rationale],
            })

        # 帕累托前沿：高 win_mean + 低 cost_mean 为优；非被支配者入选
        for a in stats_list:
            dominated = False
            for b in stats_list:
                if b is a:
                    continue
                better_or_equal = b["win_mean"] >= a["win_mean"] and b["cost_mean"] <= a["cost_mean"]
                strictly_better = b["win_mean"] > a["win_mean"] or b["cost_mean"] < a["cost_mean"]
                if better_or_equal and strictly_better:
                    dominated = True
                    break
            a["is_pareto"] = not dominated

        recommended = None
        if stats_list:
            if objective == "max_win_rate":
                # P3-5: 目标名"最高胜率"（前端标签），旧版仅按 win_mean（平均
                # 达成度）排序、与名称不符。现以 success_rate（达成率）为主键、
                # win_mean 为 tie-break（达成率全 0 时仍保留区分度，不退化为
                # 首选项选择）
                best = max(stats_list, key=lambda x: (x["success_rate"], x["win_mean"]))
            elif objective == "min_cost":
                best = min(stats_list, key=lambda x: x["cost_mean"])
            else:  # balanced: 帕累托前沿上 (胜率-成本) 最大，同分取更稳定（CI更窄）
                front = [s for s in stats_list if s["is_pareto"]] or stats_list
                best = max(front, key=lambda x: (
                    x["win_mean"] - x["cost_mean"],
                    -(x["win_ci95"][1] - x["win_ci95"][0]),
                ))
            recommended = {
                "index": best["index"],
                "name": best["name"],
                "win_mean": best["win_mean"],
                "win_ci95": best["win_ci95"],
                "success_rate": best["success_rate"],
                "cost_mean": best["cost_mean"],
            }

        # 推荐理由（按索引定位推荐项/对照项，同名方案不混淆）
        rationale = ""
        if recommended and stats_list:
            rec_idx = recommended.get("index", -1)
            if rec_idx >= 0:
                rec = next((s for s in stats_list if s.get("index", -1) == rec_idx), None)
                others = [s for s in stats_list if s.get("index", -1) != rec_idx]
            else:
                rec = next((s for s in stats_list if s["name"] == recommended["name"]), None)
                others = [s for s in stats_list if s["name"] != recommended["name"]]
            if rec:
                rationale = f"推荐策略「{recommended['name']}」：{rec['runs']}次模拟中达成率{rec['success_rate']*100:.0f}%，平均达成度{rec['win_mean']*100:.0f}%，成本{rec['cost_mean']:.2f}。"
                if others:
                    second = max(others, key=lambda x: x["win_mean"] - x["cost_mean"])
                    win_gap = rec["win_mean"] - second["win_mean"]
                    cost_gap = rec["cost_mean"] - second["cost_mean"]
                    if win_gap > 0 and cost_gap < 0:
                        rationale += f"相比次优方案「{second['name']}」形成支配优势（胜率更高+成本更低）。"
                    elif win_gap > 0:
                        rationale += f"相比次优方案「{second['name']}」胜率高{abs(win_gap)*100:.1f}%，成本高{abs(cost_gap):.2f}，需权衡。"
                    else:
                        rationale += f"相比次优方案「{second['name']}」成本低{abs(cost_gap):.2f}，胜率低{abs(win_gap)*100:.1f}%。"

        return {
            "objective": objective,
            "win_condition": win_condition,
            "scenarios": sorted(stats_list, key=lambda x: x["win_mean"], reverse=True),
            "pareto_front": [s["name"] for s in stats_list if s["is_pareto"]],
            "recommended": recommended,
            "recommendation_rationale": rationale,
        }


def _clamp(v: Any) -> float:
    try:
        return max(0.0, min(1.0, float(v)))
    except (TypeError, ValueError):
        return 0.5
