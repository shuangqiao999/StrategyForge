"""Session store — SQLite-backed deduction session persistence."""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class SessionStore:

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None
        self._init()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            # check_same_thread=False：与 BookStore 同理——请求处理线程
            # 可能与建连线程不同（测试 portal / 线程池）。WAL 短事务安全。
            self._conn = sqlite3.connect(str(self._db_path),
                                         check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA temp_store=MEMORY")
            # P2 修复：启用外键强制——schema 早已声明 deduction_logs 的
            # FK(session_id)，但 SQLite 默认不强制：会话行被删后运行中
            # 任务的孤儿日志 INSERT 静默累积（占空间、干扰排查）。强制后
            # 此类写入立即报错暴露问题（delete() 已先删子行，正常路径
            # 不受影响）。
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    def _init(self) -> None:
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS deduction_sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT DEFAULT '',
                    source_material TEXT DEFAULT '',
                    status TEXT DEFAULT 'created',
                    phase TEXT DEFAULT 'ontology',
                    config_json TEXT DEFAULT '{}',
                    entity_count INTEGER DEFAULT 0,
                    relation_count INTEGER DEFAULT 0,
                    agent_count INTEGER DEFAULT 0,
                    current_round INTEGER DEFAULT 0,
                    total_rounds INTEGER DEFAULT 10,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    error TEXT DEFAULT '',
                    report_json TEXT DEFAULT '{}',
                    optimization_report_json TEXT DEFAULT '{}'
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS deduction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    message TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES deduction_sessions(id)
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_deduction_logs_session "
                "ON deduction_logs(session_id, timestamp)"
            )
            # 高效索引: get_logs 按 (session_id ORDER BY id)、delete 按 session_id
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_deduction_logs_session_id "
                "ON deduction_logs(session_id, id)"
            )
            # 高效索引: list_all 按 created_at DESC 分页
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_deduction_sessions_created "
                "ON deduction_sessions(created_at DESC)"
            )
            # 旧库兼容: 补充优化器报告列
            cols = [r[1] for r in conn.execute("PRAGMA table_info(deduction_sessions)").fetchall()]
            if "optimization_report_json" not in cols:
                conn.execute(
                    "ALTER TABLE deduction_sessions "
                    "ADD COLUMN optimization_report_json TEXT DEFAULT '{}'"
                )
            if "token_json" not in cols:
                conn.execute(
                    "ALTER TABLE deduction_sessions "
                    "ADD COLUMN token_json TEXT DEFAULT '{}'"
                )
            # P2: 书籍资产引用（休眠 API）——非空即书籍模式会话，
            # 启动时物化书籍图谱而非重新摄入
            if "book_id" not in cols:
                conn.execute(
                    "ALTER TABLE deduction_sessions "
                    "ADD COLUMN book_id TEXT DEFAULT ''"
                )
            conn.commit()

    def create(self, session_id: str, title: str, source_material: str,
               config: dict[str, Any] | None = None, book_id: str = "") -> dict[str, Any]:
        now = datetime.now().isoformat()
        cfg = config or {}
        try:
            total_rounds = int(cfg.get("total_rounds", 10)) or 10
        except (TypeError, ValueError):
            total_rounds = 10
        with self._get_conn() as conn:
            conn.execute(
                "INSERT INTO deduction_sessions (id, title, source_material, config_json, "
                "total_rounds, book_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (session_id, title, source_material,
                 json.dumps(cfg, ensure_ascii=False), total_rounds, book_id or "", now, now),
            )
            conn.commit()
        return self.get(session_id)

    _ALLOWED_COLUMNS = frozenset({
        "title", "source_material", "status", "phase", "config_json",
        "entity_count", "relation_count", "agent_count",
        "current_round", "total_rounds", "error",
        "report_json", "optimization_report_json", "token_json", "book_id",
    })

    def update(self, session_id: str, **kwargs: Any) -> dict[str, Any] | None:
        if not kwargs:
            return self.get(session_id)
        invalid = set(kwargs) - self._ALLOWED_COLUMNS
        if invalid:
            raise ValueError(f"不允许的列: {', '.join(sorted(invalid))}。允许的列: {', '.join(sorted(self._ALLOWED_COLUMNS))}")
        now = datetime.now().isoformat()
        set_parts = [f"{k} = ?" for k in kwargs]
        set_parts.append("updated_at = ?")
        values = list(kwargs.values()) + [now, session_id]
        with self._get_conn() as conn:
            conn.execute(
                f"UPDATE deduction_sessions SET {', '.join(set_parts)} WHERE id = ?",
                values,
            )
            conn.commit()
        return self.get(session_id)

    @staticmethod
    def _safe_json(raw: Any, field: str, session_id: str) -> Any:
        """宽容解析 JSON 列：损坏数据降级为空结构而非让整行读取崩溃。

        P1 修复：get() 旧版对 4 个 JSON 列裸 json.loads——任一列损坏
        （写入中途崩溃/磁盘异常）即抛异常，该会话的所有读取端点
        （状态查询/恢复/日志）全部 500，会话永久不可用且无法诊断。
        """
        if not raw:
            return {}
        if isinstance(raw, (dict, list)):
            return raw
        try:
            return json.loads(raw)
        except (ValueError, TypeError):
            logger.warning("[SessionStore] 会话 %s 的 %s 列 JSON 损坏，按空结构处理",
                           session_id, field)
            return {}

    def get(self, session_id: str) -> dict[str, Any] | None:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM deduction_sessions WHERE id = ?", (session_id,)
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["config_json"] = self._safe_json(d.get("config_json"), "config_json", session_id)
        d["report_json"] = self._safe_json(d.get("report_json"), "report_json", session_id)
        d["optimization_report_json"] = self._safe_json(
            d.get("optimization_report_json"), "optimization_report_json", session_id)
        d["token_json"] = self._safe_json(d.get("token_json"), "token_json", session_id)
        return d

    def mutate_config(self, session_id: str, fn, **extra: Any) -> dict[str, Any] | None:
        """config_json 的原子读-改-写（同步执行，事件循环内不与其它协程交错）。

        修复（第二轮审计 P2-2）：/pre-goal、/settings 与暂停快照保存都对同一
        config_json 做"读→改→写回"，旧版在两次 await 之间可被交错 →
        丢失更新（最严重：暂停快照被旧版本覆盖删除，恢复时断点丢失）。
        本方法把读改写收敛为单次同步调用；fn(cfg) 返回新 config（或 None
        表示原地修改）。extra 为同时写入的其它列（如 status）。"""
        data = self.get(session_id)
        if data is None:
            return None
        cfg = data.get("config_json", {}) or {}
        result = fn(cfg)
        if result is not None:
            cfg = result
        fields = {"config_json": json.dumps(cfg, ensure_ascii=False)}
        fields.update(extra)
        return self.update(session_id, **fields)

    def list_all(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT id, title, status, phase, entity_count, relation_count, "
                "agent_count, current_round, total_rounds, config_json, error, "
                "book_id, created_at, updated_at "
                "FROM deduction_sessions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            # total_rounds 语义对齐 _row_to_session：config_json 优先，列值回退
            # （历史会话只写了 config_json，独立列停留在默认值 10）
            try:
                cfg = json.loads(d.get("config_json", "{}") or "{}")
                if cfg.get("total_rounds"):
                    d["total_rounds"] = int(cfg["total_rounds"])
            except (ValueError, TypeError, json.JSONDecodeError):
                pass
            d.pop("config_json", None)
            out.append(d)
        return out

    def append_log(self, session_id: str, phase: str, message: str) -> None:
        now = datetime.now().isoformat()
        with self._get_conn() as conn:
            conn.execute(
                "INSERT INTO deduction_logs (session_id, phase, message, timestamp) "
                "VALUES (?, ?, ?, ?)",
                (session_id, phase, message, now),
            )
            conn.commit()

    def get_logs(self, session_id: str, limit: int = -1,
                 after_id: int = 0) -> list[dict[str, Any]]:
        """取会话日志。after_id > 0 时只返回 id 更大的增量行。

        P2 修复：SSE 每 5s 轮询旧版全量拉取（limit=0）再客户端过滤——
        长会话数千行 × 多客户端时 DB 读取与序列化开销线性放大。
        """
        with self._get_conn() as conn:
            if limit <= 0:
                rows = conn.execute(
                    "SELECT id, phase, message, timestamp FROM deduction_logs "
                    "WHERE session_id = ? AND id > ? ORDER BY id ASC",
                    (session_id, after_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, phase, message, timestamp FROM deduction_logs "
                    "WHERE session_id = ? AND id > ? ORDER BY id ASC LIMIT ?",
                    (session_id, after_id, limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def prune_logs(self, session_id: str, keep: int = 500) -> int:
        """按会话仅保留最近 keep 条日志，删除更早的行以防止表无限增长。

        keep 需 >= SSE 补历史窗口(200)，避免刚连上的前端漏掉日志。返回删除行数。
        """
        keep = max(int(keep), 0)
        with self._get_conn() as conn:
            cur = conn.execute(
                "DELETE FROM deduction_logs WHERE session_id = ? AND id NOT IN "
                "(SELECT id FROM deduction_logs WHERE session_id = ? "
                " ORDER BY id DESC LIMIT ?)",
                (session_id, session_id, keep),
            )
            conn.commit()
            return cur.rowcount if cur.rowcount is not None else 0

    def delete(self, session_id: str) -> None:
        with self._get_conn() as conn:
            conn.execute("DELETE FROM deduction_logs WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM deduction_sessions WHERE id = ?", (session_id,))
            conn.commit()
