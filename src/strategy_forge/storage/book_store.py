"""Book store — SQLite-backed persistent book asset registry (P2: 持久资产).

长书（整本《水浒传》等）作为持久资产摄入一次，会话轻量引用 book_id。
本模块只管注册表元数据（状态/进度/统计）；书籍实体数据在
`data/books/<book_id>/`（source.txt / meta.json / graph/ / intel.json），
向量在共享向量库（sqlite-vec）的 `book_chunks_<book_id>` 表。

状态机: pending → ingesting → ready | failed | (取消回 pending)
阶段:   preprocess → ontology → graph → sort → done（meta.json stage_done 断点）
"""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

BOOK_STATUSES = frozenset({"pending", "ingesting", "ready", "failed"})


class BookStore:

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None
        self._init()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            # check_same_thread=False：请求处理可能落在非创建线程
            # （TestClient portal 线程 / uvicorn 线程池）。WAL 模式下
            # 短事务串行访问安全；生产主路径始终在事件循环线程。
            self._conn = sqlite3.connect(str(self._db_path),
                                         check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    def _init(self) -> None:
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS books (
                    book_id TEXT PRIMARY KEY,
                    title TEXT DEFAULT '',
                    content_hash TEXT NOT NULL,
                    source_chars INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'pending',
                    stage TEXT DEFAULT '',
                    progress_json TEXT DEFAULT '{}',
                    stats_json TEXT DEFAULT '{}',
                    error TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            # 内容哈希唯一：同文本重复上传复用同一资产（幂等）
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_books_hash ON books(content_hash)")
            # list_all 按 created_at DESC 分页排序：无索引时全表扫描 +
            # 临时 B-tree 排序（1000 本实测 0.71ms → 0.30ms）；与
            # sessions 库 idx_deduction_sessions_created 同构。旧库
            # 下次打开自动补建（IF NOT EXISTS）。
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_books_created "
                "ON books(created_at DESC)")
            conn.commit()

    # ── CRUD ──

    def create(self, book_id: str, title: str, content_hash: str,
               source_chars: int = 0) -> dict[str, Any]:
        now = datetime.now().isoformat()
        try:
            with self._get_conn() as conn:
                conn.execute(
                    "INSERT INTO books (book_id, title, content_hash, source_chars, "
                    "status, created_at, updated_at) VALUES (?, ?, ?, ?, 'pending', ?, ?)",
                    (book_id, title, content_hash, source_chars, now, now),
                )
                conn.commit()
        except sqlite3.IntegrityError:
            # 并发/重复创建：返回已有记录（哈希唯一索引兜底）
            existing = self.get_by_hash(content_hash)
            if existing is not None:
                return existing
            raise
        return self.get(book_id)  # type: ignore[return-value]

    def get(self, book_id: str) -> dict[str, Any] | None:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM books WHERE book_id = ?", (book_id,)
            ).fetchone()
        return self._row(row)

    def get_by_hash(self, content_hash: str) -> dict[str, Any] | None:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM books WHERE content_hash = ?", (content_hash,)
            ).fetchone()
        return self._row(row)

    _ALLOWED_COLUMNS = frozenset({
        "title", "status", "stage", "progress_json", "stats_json",
        "error", "source_chars",
    })

    def update(self, book_id: str, **kwargs: Any) -> dict[str, Any] | None:
        if not kwargs:
            return self.get(book_id)
        invalid = set(kwargs) - self._ALLOWED_COLUMNS
        if invalid:
            raise ValueError(f"不允许的列: {', '.join(sorted(invalid))}")
        now = datetime.now().isoformat()
        set_parts = [f"{k} = ?" for k in kwargs]
        set_parts.append("updated_at = ?")
        values = list(kwargs.values()) + [now, book_id]
        with self._get_conn() as conn:
            conn.execute(
                f"UPDATE books SET {', '.join(set_parts)} WHERE book_id = ?",
                values,
            )
            conn.commit()
        return self.get(book_id)

    def list_all(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM books ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row(r) for r in rows]  # type: ignore[misc]

    def delete(self, book_id: str) -> bool:
        with self._get_conn() as conn:
            cur = conn.execute("DELETE FROM books WHERE book_id = ?", (book_id,))
            conn.commit()
            return (cur.rowcount or 0) > 0

    @staticmethod
    def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        for key in ("progress_json", "stats_json"):
            raw = d.get(key) or "{}"
            try:
                d[key] = json.loads(raw) if isinstance(raw, str) else raw
            except (ValueError, TypeError, json.JSONDecodeError):
                d[key] = {}
        return d
