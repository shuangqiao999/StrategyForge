"""Deduction Engine — main entry point.

Wires together: session store, Kuzu graph store, orchestrator.
Created once per Agent (like KnowledgeBaseManager).
"""
from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path
from typing import Any

from strategy_forge.core.config import config
from strategy_forge.storage.book_store import BookStore
from strategy_forge.storage.graph_store import DeductionGraphStore
from strategy_forge.storage.session_store import SessionStore

from .models import DeductionPhase, DeductionSession, SessionStatus
from .orchestrator import DeductionOrchestrator

logger = logging.getLogger(__name__)


class DeductionEngine:

    def __init__(self, workspace_root: str | Path) -> None:
        ws = Path(workspace_root)
        data_dir = config.deduction_data_dir
        if not data_dir.is_absolute():
            data_dir = ws / data_dir
        self._data_dir = data_dir
        self._data_dir.mkdir(parents=True, exist_ok=True)

        self.session_store = SessionStore(self._data_dir / "sessions.db")
        # P2: 书籍资产注册表（data/books/books.db；书籍实体数据在 data/books/<bid>/）
        self.book_store = BookStore(self._data_dir / "books" / "books.db")
        self.graph: DeductionGraphStore | None = None
        self._graph_sid: str | None = None
        self._graph_lock = threading.Lock()
        self._graph_cache: dict[str, DeductionGraphStore] = {}
        self._stream_events: dict[str, asyncio.Event] = {}
        self._round_data: dict[str, dict[str, int]] = {}
        # 用户强制动作 override（按会话 → {agent: {action_type,intensity,target,remaining}}），
        # 由 API 写入、运行中的 SimulationEngine 按引用逐轮消费。
        self._fsm_overrides: dict[str, dict[str, dict]] = {}

    _RUNNING_GRAPH_STATUSES = frozenset({
        "ontology_running", "graph_running", "agents_running",
        "simulating", "reporting", "optimizing",
    })

    def get_graph(self, session_id: str) -> DeductionGraphStore:
        with self._graph_lock:
            self._evict_stale_graphs_locked(session_id)
            if self.graph is not None and self._graph_sid == session_id:
                return self.graph
            # Check per-session cache
            cached = self._graph_cache.get(session_id)
            if cached is not None:
                self.graph = cached
                self._graph_sid = session_id
                return cached
            # Close current graph only if its session is no longer running
            if self.graph is not None and self._graph_sid is not None:
                existing = self.session_store.get(self._graph_sid)
                if existing and existing.get("status") not in self._RUNNING_GRAPH_STATUSES:
                    self._close_graph_locked()
            else:
                self._close_graph_locked()
            path = self._data_dir / "graphs" / session_id / "kuzu"
            self.graph = DeductionGraphStore(path)
            self._graph_sid = session_id
            self._graph_cache[session_id] = self.graph
            return self.graph

    def _evict_stale_graphs_locked(self, current_sid: str) -> None:
        """淘汰 _graph_cache 中非运行中会话的图句柄（调用方持有 _graph_lock）。

        P2 修复：已完成/失败/已删除会话的 Kuzu 句柄随历史会话数累积
        （文件锁 + 内存），仅 _close_graph_locked 弹出一个条目。这里顺带
        清理所有非运行中会话的缓存条目；当前请求的会话与 self.graph
        （可能正被其他运行中编排器引用）不受影响。
        """
        try:
            stale: list[str] = []
            for sid in self._graph_cache:
                if sid == current_sid:
                    continue
                row = self.session_store.get(sid)
                if row is None or row.get("status") not in self._RUNNING_GRAPH_STATUSES:
                    stale.append(sid)
            for sid in stale:
                g = self._graph_cache.pop(sid, None)
                if g is not None and g is not self.graph:
                    try:
                        g.close()
                    except Exception as _ce:
                        logger.debug("[Engine] 淘汰图句柄关闭失败 %s: %s", sid, _ce)
        except Exception as _e:
            logger.debug("[Engine] 图缓存淘汰失败（忽略）: %s", _e)

    def close_graph(self) -> None:
        with self._graph_lock:
            self._close_graph_locked()

    def _close_graph_locked(self) -> None:
        if self.graph is not None:
            sid = self._graph_sid
            if sid:
                self._graph_cache.pop(sid, None)
            self.graph.close()
            self.graph = None
        self._graph_sid = None

    @property
    def data_dir(self) -> Path:
        """运行期数据根目录（sessions.db / graphs / ensembles 均在其下）。"""
        return self._data_dir

    def create_session(self, title: str, source_material: str,
                       config: dict[str, Any] | None = None,
                       book_id: str = "") -> DeductionSession:
        import uuid
        sid = uuid.uuid4().hex[:12]
        # 问句目标归一化：pre_goals 被用作不可变目标注入与胜利条件回退，
        # 问句（「谁会掌权？」）无法收敛裁决 → 入口统一改写为结果目标
        # （覆盖 create_session 路由与集成推演 run_ensemble 两条创建路径）
        if isinstance(config, dict):
            goals = config.get("pre_goals")
            if isinstance(goals, list) and goals:
                from strategy_forge.core.goal_utils import normalize_pre_goals
                config = {**config, "pre_goals": normalize_pre_goals(goals)}
            # P3-5: total_rounds 钳制 [1,100]——API/ensemble 直传的 config
            # 无校验：0/负数致空轮循环（0 轮模拟被标记 complete）、巨值
            # 失控烧 token、非整数在编排器 int() 转换处抛 TypeError。
            # 非法值移除走默认（编排器 config.get("total_rounds", 10)）
            if "total_rounds" in config:
                try:
                    config = {**config,
                              "total_rounds": max(1, min(int(config["total_rounds"]), 100))}
                except (TypeError, ValueError):
                    config = {k: v for k, v in config.items()
                              if k != "total_rounds"}
        data = self.session_store.create(sid, title, source_material, config,
                                         book_id=book_id)
        return self._row_to_session(data)

    # ── P2: 书籍资产物化 ──

    @property
    def books_dir(self) -> Path:
        """书籍资产根目录（data/books/）。"""
        return self._data_dir / "books"

    def book_dir(self, book_id: str) -> Path:
        return self.books_dir / book_id

    def _materialize_book(self, session_id: str, book_id: str) -> None:
        """把书籍图谱资产（Kuzu 库 + 溯源 sidecar）复制进会话图谱目录。

        在 engine.start 打开会话图谱（get_graph）之前调用——Kuzu 库打开
        后不可被外部文件操作干扰，故物化必须先于开库。幂等：会话图谱
        目录已有内容（重跑/断点续推场景）则跳过复制，不覆盖推演产物。
        """
        import shutil
        src_graph = self.book_dir(book_id) / "graph" / "kuzu"
        if not src_graph.exists():
            raise FileNotFoundError(
                f"书籍图谱资产缺失（book_id={book_id}），请重新摄入该书籍")
        dst_root = self._data_dir / "graphs" / session_id
        dst_graph = dst_root / "kuzu"
        if not (dst_graph.exists() and any(dst_graph.iterdir())):
            dst_root.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src_graph, dst_graph)
        src_prov = self.book_dir(book_id) / "graph" / "provenance.json"
        dst_prov = dst_root / "provenance.json"
        if src_prov.exists() and not dst_prov.exists():
            shutil.copy2(src_prov, dst_prov)

    def get_session(self, session_id: str) -> DeductionSession | None:
        data = self.session_store.get(session_id)
        if data is None:
            return None
        return self._row_to_session(data)

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.session_store.list_all(limit=limit)

    def delete_session(self, session_id: str, force: bool = False) -> None:
        existing = self.session_store.get(session_id)
        if existing and existing.get("status") in (
            "ontology_running", "graph_running", "agents_running",
            "simulating", "reporting", "optimizing",
        ):
            if not force:
                raise ValueError("推演/优化进行中，无法删除该会话"
                                 "（如需强制删除请调用 DELETE /session/<id>/force）")
            logger.warning("[Engine] 强制删除进行中的会话: %s (status=%s)", session_id, existing.get("status"))
        # Only close graph if it belongs to the session being deleted
        if self.graph is not None and self._graph_sid == session_id:
            self.close_graph()
        else:
            # P2-2: 指针已切到其他会话（并发场景）——本会话句柄仍驻留在
            # _graph_cache。强删必须先关闭它：Windows 上打开的 Kuzu
            # 文件无法删除，rmtree(ignore_errors=True) 会静默留下孤儿
            # 目录（含活数据库）。重复关闭安全（close 有 _closed 幂等守卫）。
            _cached = self._graph_cache.pop(session_id, None)
            if _cached is not None:
                try:
                    _cached.close()
                except Exception as _ce:
                    logger.warning("[Engine] 关闭被删会话缓存图失败 %s: %s",
                                   session_id, _ce)
        # Always remove from per-session cache
        self._graph_cache.pop(session_id, None)
        self.session_store.delete(session_id)
        # 清理 LanceDB 向量表 (物理回收磁盘空间)
        try:
            from .preprocessor import DeductionPreprocessor
            pp = DeductionPreprocessor(self._data_dir.parent.parent, session_id)
            pp.drop_tables()
        except Exception as e:
            logger.warning("[Engine] Failed to clean LanceDB for %s: %s", session_id, e)
        # 清理 Kuzu 物理文件夹
        import shutil
        kuzu_path = self._data_dir / "graphs" / session_id
        if kuzu_path.exists():
            shutil.rmtree(kuzu_path, ignore_errors=True)
            logger.info("[Engine] Removed Kuzu graph dir: %s", kuzu_path)

    def log(self, session_id: str, phase: str, message: str) -> None:
        self.session_store.append_log(session_id, phase, message)
        ev = self._stream_events.get(session_id)
        if ev:
            ev.set()

    def get_logs(self, session_id: str, limit: int = 0,
                 after_id: int = 0) -> list[dict[str, Any]]:
        return self.session_store.get_logs(session_id, limit=limit, after_id=after_id)

    def _ensure_event(self, session_id: str) -> asyncio.Event:
        if session_id not in self._stream_events:
            self._stream_events[session_id] = asyncio.Event()
        return self._stream_events[session_id]

    def get_stream_event(self, session_id: str) -> asyncio.Event:
        return self._ensure_event(session_id)

    def signal_round_complete(self, session_id: str, round_num: int, total_rounds: int,
                              snapshot: dict | None = None) -> None:
        self._round_data[session_id] = {"round": round_num, "total": total_rounds}
        if snapshot:
            if not hasattr(self, '_round_snapshots'):
                self._round_snapshots = {}
            self._round_snapshots[session_id] = snapshot
        ev = self._stream_events.get(session_id)
        if ev:
            ev.set()

    def get_round_data(self, session_id: str) -> dict[str, int]:
        return self._round_data.get(session_id, {})

    def get_round_snapshot(self, session_id: str) -> dict | None:
        return getattr(self, '_round_snapshots', {}).get(session_id)

    def cleanup_events(self, session_id: str) -> None:
        self._stream_events.pop(session_id, None)
        self._round_data.pop(session_id, None)
        if hasattr(self, '_round_snapshots'):
            self._round_snapshots.pop(session_id, None)
        self._fsm_overrides.pop(session_id, None)

    # ── 用户强制动作 override ──
    def get_fsm_override_store(self, session_id: str) -> dict[str, dict]:
        """返回按会话的 override 字典（按引用共享给运行中的模拟引擎）。"""
        return self._fsm_overrides.setdefault(session_id, {})

    def set_fsm_override(self, session_id: str, agent: str, action_type: str,
                         intensity: float = 0.6, target: str = "", rounds: int = 1) -> None:
        store = self._fsm_overrides.setdefault(session_id, {})
        store[agent] = {
            "action_type": action_type,
            # P3-5: 引擎层二次钳制——API 层已有 pydantic 约束（ge/le），
            # 本方法同时服务内部代码路径，防御性兜底
            "intensity": max(0.0, min(1.0, float(intensity))),
            "target": target or "", "remaining": max(1, min(int(rounds), 100)),
        }

    async def start(self, session_id: str, cancel_event=None) -> DeductionSession:
        session = self.get_session(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} not found")
        if session.status in (SessionStatus.SIMULATING, SessionStatus.REPORTING):
            return session

        # P2: 书籍模式——先物化书籍图谱资产（必须在 get_graph 开库之前，
        # Kuzu 库打开后不可被外部文件操作干扰）
        if session.book_id:
            try:
                self._materialize_book(session_id, session.book_id)
            except FileNotFoundError as e:
                # P0 修复：旧版误写 self.store（本类只有 session_store）——
                # 错误处理器自身抛 AttributeError，会话状态永不置 FAILED，
                # 用户看到的是无意义的 AttributeError 而非"书籍图谱资产缺失"
                self.session_store.update(session_id,
                                          status=SessionStatus.FAILED.value,
                                          error=str(e)[:500])
                raise

        graph = self.get_graph(session_id)

        # 修复（第二轮审计）：failed 会话也允许断点恢复——推演中途的瞬时
        # 故障（LLM 断连）旧版只能从头重跑；异常处理器已保存进度快照，
        # 用户修复 LLM 服务后点「继续推演」即可从断点续推。
        is_resume = session.status in (SessionStatus.PAUSED, SessionStatus.FAILED)
        resume_start_round = 0
        if is_resume:
            resume_start_round = max(session.current_round, 0)
            _src = "失败" if session.status == SessionStatus.FAILED else "暂停"
            self.log(session_id, "orchestrator",
                     f"检测到{_src}记录 (第 {resume_start_round} 轮), 从断点继续推演")
        else:
            # P1 修复：fresh run（COMPLETE/CREATED 会话重跑）必须清除上一轮
            # 的 resume 锚点——否则重跑在 phase1-3 早期失败（未存快照：
            # _simulation_rounds/_states 均空）后，DB current_round 仍是
            # 旧值 N → 用户点「继续推演」→ is_resume=True、
            # resume_start_round=N → _can_resume=True 跳过 phase1-3 →
            # range(N+1, N+1) 为空 → 0 轮模拟 + 空报告被静默标记 COMPLETE
            # （错误终态）。重置后：重跑早期失败再 resume 会回退全量重跑
            # （图中无智能体）或从第 1 轮恢复模拟（图中有智能体，预期语义）。
            # 全新会话 current_round 本就为 0 且无快照，此处为幂等空转。
            if session.current_round:
                self.session_store.update(session_id, current_round=0)
                session.current_round = 0
            _row = self.session_store.get(session_id) or {}
            _cfg = _row.get("config_json") or {}
            if isinstance(_cfg, dict) and "state_snapshot" in _cfg:
                def _drop_stale_snapshot(cfg: dict) -> None:
                    cfg.pop("state_snapshot", None)
                self.session_store.mutate_config(session_id, _drop_stale_snapshot)

        orchestrator = DeductionOrchestrator(
            session=session,
            graph=graph,
            session_store=self.session_store,
            logger_fn=lambda phase, msg: self.log(session_id, phase, msg),
            cancel_event=cancel_event,
            round_callback=lambda rnd, total, snap=None: self.signal_round_complete(session_id, rnd, total, snap),
            resume_start_round=resume_start_round,
            fsm_override_store=self.get_fsm_override_store(session_id),
        )

        try:
            await orchestrator.run()
        finally:
            # P1 修复：仅当图指针仍属于本会话时才关闭——并发多会话时
            # self.graph/_graph_sid 可能已被 get_graph 切到会话 B，无条件
            # close_graph() 会关掉 B 的运行中句柄（B 下次图操作报
            # "Kuzu connection is None"，且 B 的溯源数据被提前落盘）。
            # 已完成会话的陈旧句柄由 _evict_stale_graphs_locked 后续清理，
            # 不关不泄漏。
            if self._graph_sid == session_id:
                self.close_graph()
            self.cleanup_events(session_id)

        # Persist token stats
        import json

        from strategy_forge.core.token_counter import accumulator, merge_persisted_stats
        stats = accumulator.get_session_stats(session_id)
        if stats:
            # P3-2 修复：后端重启后累加器为空，resume 后首次写入会以
            # "仅 resume 后"的统计覆写 DB 中暂停前累计值。与 DB 存量
            # 逐 key max 合并，保证计量只增不减。
            _old = (self.session_store.get(session_id) or {}).get("token_json")
            self.session_store.update(session_id,
                                      token_json=json.dumps(
                                          merge_persisted_stats(_old, stats),
                                          ensure_ascii=False))

        updated = self.get_session(session_id)
        if updated is None:
            raise RuntimeError("Session lost after pipeline")
        return updated

    @staticmethod
    def _row_to_session(data: dict[str, Any]) -> DeductionSession:
        config = data.get("config_json", {}) or {}
        # 修复（第二轮审计 P2-14）：phase 旧版不映射 → 详情端点 GET /session/{id}
        # 的 phase 恒为默认 ONTOLOGY，而 /sessions 列表（list_all 直读 DB 列）
        # 返回真实值——两端点对同一字段契约不一致。
        try:
            phase = DeductionPhase(data.get("phase", "ontology"))
        except ValueError:
            phase = DeductionPhase.ONTOLOGY
        return DeductionSession(
            id=data["id"],
            title=data.get("title", ""),
            source_material=data.get("source_material", ""),
            book_id=data.get("book_id", "") or "",
            status=SessionStatus(data.get("status", "created")),
            phase=phase,
            entity_count=data.get("entity_count", 0),
            relation_count=data.get("relation_count", 0),
            agent_count=data.get("agent_count", 0),
            current_round=data.get("current_round", 0),
            total_rounds=config.get("total_rounds", data.get("total_rounds", 10)),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            error=data.get("error", ""),
        )

    def close(self) -> None:
        self.close_graph()
        self.session_store.close()
        self.book_store.close()
