"""Book ingestion — 长书一次性后台摄入为持久资产（P2: 持久资产）。

整本《水浒传》级别的书走书籍资产管线：摄入一次、内容哈希寻址幂等复用、
会话以 book_id 轻量引用（避免每会话重复烧 token）：

    data/books/<book_id>/
    ├── source.txt        原文（内容哈希寻址，重复上传幂等复用）
    ├── meta.json         章节索引/实体别名/频次/本体/阶段断点（stage_done）
    ├── intel.json        故事角色分类（摄入时计算，全会话共享）
    ├── graph/kuzu/       Kuzu 图谱（实体/关系/溯源 sidecar 同目录）
    └── graph_ckpt.json   图谱抽取块级检查点（仅续传期间存在，完成后删除）

向量索引在共享向量库（sqlite-vec）的 `book_chunks_<book_id>` 表（摄入时建，会话挂载
只读检索）。

断点续传粒度：
  - 阶段级：meta.json stage_done（preprocess/ontology/graph/sort）
  - 块级：graph_ckpt.json 按块保存 kind="ok" 的抽取结果——摄入中断
    （崩溃/取消/重启）后重试，已完成块跳过 LLM 调用直接复用。

会话侧（orchestrator 书籍模式）跳过本体/图谱/情报阶段，直接物化：
复制图目录 + 挂载 chunk 表 + 重建 PreprocessResult + 加载 intel。
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from strategy_forge.storage.book_store import BookStore

logger = logging.getLogger(__name__)

_STAGES = ("preprocess", "ontology", "graph", "sort")


def content_hash(text: str) -> str:
    """内容哈希（sha256）：同文本 → 同哈希 → 复用同一书籍资产。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_book_id(text: str) -> str:
    """书籍 ID = 内容哈希前 16 位（确定性：重复上传同书同 ID）。"""
    return content_hash(text)[:16]


# ── meta.json / 检查点 读写 ──

def load_book_meta(book_dir: str | Path) -> dict[str, Any] | None:
    p = Path(book_dir) / "meta.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception as e:
        logger.warning("[Book] meta.json 读取失败（按全新处理）: %s", e)
        return None


def save_book_meta(book_dir: str | Path, meta: dict[str, Any]) -> None:
    from datetime import datetime
    meta["updated_at"] = datetime.now().isoformat()
    p = Path(book_dir) / "meta.json"
    tmp = str(p) + ".tmp"
    Path(tmp).write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)  # 原子写：崩溃不留半截 meta


def _load_ckpt(path: Path) -> dict[int, tuple[list, list]]:
    """块级检查点 → {chunk_index: (entities, relations)}（损坏按空）。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        out: dict[int, tuple[list, list]] = {}
        for k, v in (data.get("results") or {}).items():
            i = int(k)
            out[i] = (v.get("entities") or [], v.get("relations") or [])
        return out
    except Exception:
        return {}


def _save_ckpt(path: Path, ckpt: dict[int, tuple[list, list]]) -> None:
    data = {"results": {str(i): {"entities": e, "relations": r}
                        for i, (e, r) in sorted(ckpt.items())}}
    tmp = str(path) + ".tmp"
    Path(tmp).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _ontology_from_meta(raw: Any):
    """meta 持久化的本体 → Ontology 对象（损坏/缺失 → None 走默认类型）。"""
    if not raw:
        return None
    from .models import EntityTypeDef, Ontology, RelationTypeDef
    try:
        return Ontology(
            entities=[EntityTypeDef(name=e.get("name", ""),
                                    description=e.get("description", ""))
                      for e in raw.get("entities") or []],
            relations=[RelationTypeDef(name=r.get("name", ""),
                                       from_type=r.get("from_type", ""),
                                       to_type=r.get("to_type", ""))
                       for r in raw.get("relations") or []],
        )
    except Exception:
        return None


def _ontology_sample(text: str, chapters: list[dict]) -> str:
    """本体生成采样：开头 + 回目清单 + 结尾（全书太长，本体只需题材/角色概览）。"""
    parts: list[str] = [text[:5000]]
    if chapters:
        titles = [str(c.get("title", "")) for c in chapters[:130] if c.get("title")]
        if titles:
            parts.append("【回目清单】\n" + "\n".join(titles))
    if len(text) > 8000:
        parts.append(text[-1500:])
    return "\n\n".join(parts)


def _rechunk(text: str) -> list:
    """与 preprocessor.preprocess 同参数的确定性分块 + 章节标注。

    同一文本必然产出同一块序列（paragraph 策略无随机性），检查点按
    chunk_index 对齐才跨进程有效。
    """
    from strategy_forge.core.chapter_index import annotate_chunks, parse_chapters
    from strategy_forge.core.chunker import TextChunker
    from strategy_forge.core.providers import registry as _reg
    _cs = max(256, _reg.chunk_size)
    chunker = TextChunker(strategy="paragraph", max_chunk_size=_cs)
    chunks = chunker.chunk(text)
    chapters = parse_chapters(text)
    if chapters:
        annotate_chunks(chunks, chapters)
    return chunks


# ── 主流程 ──

async def ingest_book(
    *,
    book_dir: str | Path,
    store: BookStore,
    book_id: str,
    text: str,
    title: str = "",
    log_fn: Callable[[str, str], None] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: Any = None,
) -> dict[str, Any]:
    """摄入一本书（阶段化 + 断点续传）。返回统计 dict；取消时
    {"cancelled": True, ...}（状态回 pending，可重试续传）。

    异常向上抛（调用方置 failed）；已完成阶段不重跑。
    """
    log_fn = log_fn or (lambda p, m: None)
    book_dir = Path(book_dir)
    book_dir.mkdir(parents=True, exist_ok=True)
    store.update(book_id, status="ingesting", error="")

    # 原文落盘（幂等：内容哈希寻址，已存在即同文本）
    src_path = book_dir / "source.txt"
    if not src_path.exists():
        src_path.write_text(text, encoding="utf-8")

    meta = load_book_meta(book_dir)
    if meta is None:
        meta = {"book_id": book_id, "title": title, "content_hash": content_hash(text),
                "source_chars": len(text), "stage_done": {}, "chapters": [],
                "entity_aliases": {}, "entity_frequencies": {},
                "entity_chunk_coverage": {}, "total_chunks": 0, "ontology": None,
                "stats": {}}
    if title:
        meta["title"] = title
    done: dict[str, bool] = meta.setdefault("stage_done", {})

    def _progress(stage: str, **kw: Any) -> None:
        if progress_cb is None:
            return
        with contextlib.suppress(Exception):
            progress_cb({"stage": stage, **kw})

    def _cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    try:
        # ── 阶段 1/4: 预处理（分块 + 向量索引 + 实体别名） ──
        if not done.get("preprocess"):
            if _cancelled():
                return _finish_cancelled(store, book_id, meta, log_fn)
            store.update(book_id, stage="preprocess")
            log_fn("book", "书籍摄入 1/4: 语义分块 + 向量索引（sqlite-vec）")
            from strategy_forge.core.config import config

            from .preprocessor import DeductionPreprocessor

            table_name = f"book_chunks_{book_id}"
            meta["chunk_table"] = table_name
            pp = DeductionPreprocessor(workspace_root=config.project_root,
                                       session_id=book_id, table_name=table_name)
            try:
                # 续传保护：表存在但阶段未标完成 = 上次写入中途崩溃，
                # 丢弃重建（preprocess 整体重跑，杜绝重复行）
                pp.drop_table(table_name)
                presult = await pp.preprocess(text)
                indexed = pp.table_row_count(table_name) > 0
                # preprocess 顺带建的事件表对书籍无意义（事件是会话私有的）
                pp.drop_table(f"deduction_events_{book_id}")
            finally:
                pp.close()
            if not indexed:
                raise RuntimeError(
                    "向量索引未完成（嵌入服务不可用或返回空）——"
                    "修复嵌入服务后重试即可续传")
            meta["chapters"] = presult.chapters
            meta["entity_aliases"] = {k: sorted(v)
                                      for k, v in (presult.entity_aliases or {}).items()}
            meta["entity_frequencies"] = presult.entity_frequencies
            meta["entity_chunk_coverage"] = presult.entity_chunk_coverage
            meta["total_chunks"] = presult.total_chunks
            done["preprocess"] = True
            save_book_meta(book_dir, meta)
            log_fn("book", f"  {presult.total_chunks} 块, {len(presult.chapters)} 章节, "
                           f"{len(presult.entity_aliases or {})} 实体别名")
            _progress("preprocess", chunks_done=presult.total_chunks,
                      chunks_total=presult.total_chunks)

        # ── 阶段 2/4: 本体（采样生成，一次持久化） ──
        if not done.get("ontology"):
            if _cancelled():
                return _finish_cancelled(store, book_id, meta, log_fn)
            store.update(book_id, stage="ontology")
            log_fn("book", "书籍摄入 2/4: 本体生成（采样）")
            from .ontology import generate_ontology
            try:
                onto = await generate_ontology(
                    _ontology_sample(text, meta.get("chapters") or []))
                meta["ontology"] = {
                    "entities": [{"name": e.name, "description": e.description}
                                 for e in onto.entities],
                    "relations": [{"name": r.name, "from_type": r.from_type,
                                   "to_type": r.to_type} for r in onto.relations],
                }
            except Exception as e:
                log_fn("book", f"  ⚠️ 本体生成失败（回退默认类型空间）: {e}")
                meta["ontology"] = None
            done["ontology"] = True
            save_book_meta(book_dir, meta)

        # ── 阶段 3/4: 图谱构建（块级检查点续传） ──
        chunks = _rechunk(text)
        if not done.get("graph"):
            if _cancelled():
                return _finish_cancelled(store, book_id, meta, log_fn)
            store.update(book_id, stage="graph")
            log_fn("book", f"书籍摄入 3/4: 图谱构建（{len(chunks)} 块，支持断点续传）")
            from strategy_forge.core.llm_client import DeductionLLMClient
            from strategy_forge.storage.graph_store import DeductionGraphStore

            from .graph_builder import _extract_from_chunks, ontology_type_lists
            entity_types, relation_types = ontology_type_lists(
                _ontology_from_meta(meta.get("ontology")))

            graph = DeductionGraphStore(book_dir / "graph" / "kuzu")
            try:
                ckpt_path = book_dir / "graph_ckpt.json"
                ckpt = _load_ckpt(ckpt_path)
                if ckpt:
                    log_fn("book", f"  检查点续传: {len(ckpt)}/{len(chunks)} 块已抽取")
                aliases = {k: set(v) for k, v in (meta.get("entity_aliases") or {}).items()}

                total = len(chunks)
                _pending_ckpt = [0]  # 节流计数：每 10 块落盘一次

                def _on_result(i: int, r: tuple[list, list, str]) -> None:
                    ents, rels, kind = r
                    if kind != "ok":
                        return
                    ckpt[i] = (ents, rels)
                    _pending_ckpt[0] += 1
                    if _pending_ckpt[0] % 10 == 0:
                        _save_ckpt(ckpt_path, ckpt)
                        _progress("graph", chunks_done=len(ckpt), chunks_total=total)

                stats = await _extract_from_chunks(
                    client=DeductionLLMClient(), chunks=chunks, graph=graph,
                    log_fn=log_fn, entity_types=entity_types,
                    relation_types=relation_types,
                    entity_aliases=aliases or None,
                    resume_results=ckpt, on_result=_on_result,
                    cancel_event=cancel_event)
                _save_ckpt(ckpt_path, ckpt)  # 终保（不足 10 块的尾量）
                graph.save_provenance()
            finally:
                graph.close()
            if _cancelled():
                return _finish_cancelled(store, book_id, meta, log_fn)
            done["graph"] = True
            meta["stats"] = {**(meta.get("stats") or {}), **stats}
            save_book_meta(book_dir, meta)
            with contextlib.suppress(OSError):
                (book_dir / "graph_ckpt.json").unlink()  # 完成后检查点退役
            _progress("graph", chunks_done=total, chunks_total=total)

        # ── 阶段 4/4: 故事角色分类（intel，摄入一次全会话共享） ──
        if not done.get("sort"):
            if _cancelled():
                return _finish_cancelled(store, book_id, meta, log_fn)
            store.update(book_id, stage="sort")
            log_fn("book", "书籍摄入 4/4: 故事角色分类（intel）")
            from strategy_forge.core.llm_client import DeductionLLMClient
            from strategy_forge.storage.graph_store import DeductionGraphStore

            from .narrative_sorter import sort_narrative_entities
            graph = DeductionGraphStore(book_dir / "graph" / "kuzu")
            try:
                entity_names = graph.get_entity_names()
                entity_types_map: dict[str, str] = {}
                try:
                    rows = graph.query(
                        f"MATCH (e:{graph.NODE_TABLE}) RETURN e.name, e.type")
                    for r in rows:
                        if r[0] and r[1]:
                            entity_types_map[str(r[0])] = str(r[1])
                except Exception:
                    logger.warning("[Book] 实体类型查询失败（分类降级）")
                intel: list[dict] = []
                if entity_names:
                    try:
                        intel = await sort_narrative_entities(
                            text, entity_names, DeductionLLMClient(),
                            entity_frequencies=meta.get("entity_frequencies"),
                            entity_chunk_coverage=meta.get("entity_chunk_coverage"),
                            chunk_texts=[c.content for c in chunks] or None,
                            entity_types=entity_types_map)
                    except Exception as e:
                        log_fn("book", f"  ⚠️ 角色分类失败（降级：无 intel）: {e}")
                        intel = []
                # 别名合并写入书籍图谱——所有引用会话直接继承（不重复烧 token）
                merged = 0
                for e in intel:
                    al = e.get("aliases") or []
                    if al:
                        try:
                            merged += graph.merge_alias_nodes(e.get("name", ""), al)
                        except Exception:
                            logger.debug("[Book] 别名合并失败 %s", e.get("name"))
                if merged:
                    log_fn("book", f"  别名合并: 并入 {merged} 个别名节点")
                # P3-3: 原子写——旧版 write_text 崩溃/磁盘满会留半截
                # intel.json；角色分类是 LLM 产物（token 昂贵），半截文件
                # 使会话挂载时 json 解析失败、被迫整段重新分类
                _intel_tmp = book_dir / "intel.json.tmp"
                _intel_tmp.write_text(
                    json.dumps({"intel": intel}, ensure_ascii=False), encoding="utf-8")
                os.replace(_intel_tmp, book_dir / "intel.json")
            finally:
                graph.close()
            done["sort"] = True
            save_book_meta(book_dir, meta)

        # ── 完成 ──
        from strategy_forge.storage.graph_store import DeductionGraphStore
        graph = DeductionGraphStore(book_dir / "graph" / "kuzu")
        try:
            e_count = graph.count_entities()
            r_count = graph.count_relations()
        finally:
            graph.close()
        meta["stats"] = {
            "entities": e_count, "relations": r_count,
            "chunks": len(chunks),
            "chapters": len(meta.get("chapters") or []),
            "source_chars": len(text),
        }
        save_book_meta(book_dir, meta)
        store.update(
            book_id, status="ready", stage="done", error="",
            stats_json=json.dumps(meta["stats"], ensure_ascii=False),
            progress_json=json.dumps({"stage": "done", "chunks_done": len(chunks),
                                      "chunks_total": len(chunks)},
                                     ensure_ascii=False))
        log_fn("book", f"书籍资产就绪: {e_count} 实体, {r_count} 关系, "
                       f"{len(chunks)} 块, {meta['stats']['chapters']} 章节")
        return {"cancelled": False, **meta["stats"]}

    except Exception as e:
        # 取消（graph_builder 块间抛出）→ 回 pending 可续传；其余 → failed
        from .graph_builder import ChunkExtractionCancelledError
        if isinstance(e, ChunkExtractionCancelledError) or _cancelled():
            return _finish_cancelled(store, book_id, meta, log_fn)
        store.update(book_id, status="failed", error=str(e)[:500])
        log_fn("book", f"⚠️ 摄入失败（可重试续传）: {e}")
        raise


def _finish_cancelled(store: BookStore, book_id: str, meta: dict, log_fn) -> dict:
    """取消收尾：状态回 pending（阶段断点已持久化，重试即续传）。"""
    rec = store.get(book_id) or {}
    store.update(book_id, status="pending", stage=rec.get("stage", ""), error="")
    log_fn("book", "摄入已取消（进度已保存，点击重试可断点续传）")
    return {"cancelled": True}
