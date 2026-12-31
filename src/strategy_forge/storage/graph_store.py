"""Graph store adapter — Kuzu embedded graph database.

Thread-safe: each thread should use its own Connection.
Primary key required on all node tables.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class GraphProvenance:
    """图谱实体/关系的叙事时序溯源（JSON sidecar）。

    P1（叙事时序地基）：Kuzu 0.11 不支持对已建表 ADD COLUMN，溯源数据
    改存图谱目录旁的 `provenance.json`（旁路 sidecar，新旧库零迁移）：

      {
        "entities": {
          "<ent_id>": {
            "first_pos": 12345,          # 首现字符偏移
            "first_chapter": 42,         # 首现章节序号（-1=未知）
            "chapter_title": "第四十二回",
            "facets": [{"chapter": 42, "description": "..."}]   # 逐章描述切面
          }, ...
        },
        "relations": [
          {"source": id, "target": id, "relation": rel,
           "first_pos": 123, "chapter": 42}, ...
        ]
      }

    facets 是逐章描述切面：整本书摄入时描述来自全书，按章切面保留描述
    的叙事时序结构（哪一章建立的哪段描述），供实体溯源与审计查询。
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()
        self._entities: dict[str, dict[str, Any]] = {}
        self._relations: list[dict[str, Any]] = []
        self._dirty = False
        self._load()

    # ── 持久化 ──

    def _load(self) -> None:
        try:
            if self._path.exists():
                data = json.loads(self._path.read_text(encoding="utf-8"))
                self._entities = data.get("entities", {}) or {}
                self._relations = data.get("relations", []) or []
        except Exception as e:
            logger.warning("[Provenance] 溯源文件读取失败（按空处理）: %s", e)
            self._entities = {}
            self._relations = []

    def save(self) -> None:
        with self._lock:
            if not self._dirty:
                return
            data = {"entities": self._entities, "relations": self._relations}
            # P1 修复：原子写（临时文件 + os.replace）——旧版直接 write_text
            # 覆盖最终路径：写入中途崩溃/进程被杀留下半截 JSON，_load 按
            # "读取失败按空处理"静默丢弃全部溯源数据。replace 同目录内
            # 原子替换，读者要么看到旧版要么看到新版。
            tmp = self._path.with_suffix(self._path.suffix + ".tmp")
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_text(
                    json.dumps(data, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, self._path)
                self._dirty = False
            except Exception as e:
                logger.warning("[Provenance] 溯源文件写入失败: %s", e)
                with contextlib.suppress(OSError):
                    tmp.unlink(missing_ok=True)

    # ── 写入（图谱构建期） ──

    def record_entity(self, ent_id: str, *, chapter_index: int = -1,
                      chapter_title: str = "", first_pos: int = -1,
                      description: str = "") -> None:
        """记录实体在某 chunk 的溯源。首现坐标取最早；描述按章聚合为 facets。"""
        if not ent_id:
            return
        with self._lock:
            ent = self._entities.get(ent_id)
            if ent is None:
                ent = {"first_pos": first_pos, "first_chapter": chapter_index,
                       "chapter_title": chapter_title, "facets": []}
                self._entities[ent_id] = ent
            else:
                # 首现坐标单调收敛到最早
                if first_pos >= 0 and (ent.get("first_pos", -1) < 0
                                       or first_pos < ent["first_pos"]):
                    ent["first_pos"] = first_pos
                    ent["first_chapter"] = chapter_index
                    ent["chapter_title"] = chapter_title
            # facets：同章取最长描述（互补 facet 不丢信息），异章追加
            if description:
                facets: list[dict] = ent["facets"]
                for f in facets:
                    if f.get("chapter") == chapter_index:
                        if len(description) > len(f.get("description", "")):
                            f["description"] = description
                        break
                else:
                    facets.append({"chapter": chapter_index,
                                   "description": description})
            self._dirty = True

    def record_relation(self, source_id: str, target_id: str, relation: str,
                        *, chapter_index: int = -1, first_pos: int = -1) -> None:
        """记录关系溯源（同端点同关系去重，保留最早章节）。"""
        if not source_id or not target_id:
            return
        key = (source_id, target_id, relation)
        with self._lock:
            for r in self._relations:
                if (r.get("source"), r.get("target"), r.get("relation")) == key:
                    if chapter_index >= 0 and (r.get("chapter", -1) < 0
                                               or chapter_index < r["chapter"]):
                        r["chapter"] = chapter_index
                        r["first_pos"] = first_pos
                    self._dirty = True
                    return
            self._relations.append({
                "source": source_id, "target": target_id, "relation": relation,
                "chapter": chapter_index, "first_pos": first_pos,
            })
            self._dirty = True

    # ── 查询（叙事时序边界） ──

    def entity_chapter(self, ent_id: str) -> int:
        ent = self._entities.get(ent_id)
        return int(ent.get("first_chapter", -1)) if ent else -1

    def entities_up_to(self, boundary_pos: int) -> set[str]:
        """boundary_pos 之前已首现的实体 id 集合（无溯源记录的实体保守保留）。"""
        out: set[str] = set()
        for eid, ent in self._entities.items():
            fp = int(ent.get("first_pos", -1))
            if fp < 0 or fp <= boundary_pos:
                out.add(eid)
        return out

    def relations_up_to(self, boundary_pos: int) -> set[tuple[str, str, str]]:
        """boundary_pos 之前已确立的关系键集合（无溯源记录的关系保守保留）。"""
        out: set[tuple[str, str, str]] = set()
        for r in self._relations:
            fp = int(r.get("first_pos", -1))
            if fp < 0 or fp <= boundary_pos:
                out.add((r.get("source", ""), r.get("target", ""),
                         r.get("relation", "")))
        return out

    def entities_first_after(self, boundary_pos: int) -> set[str]:
        """boundary_pos 之后才首现的实体 id 集合（有溯源记录且 first_pos > boundary）。

        与 entities_up_to 互补且更保守：无溯源记录的实体不在本集合内
        （即调用方不会误删它们）。
        """
        out: set[str] = set()
        for eid, ent in self._entities.items():
            fp = int(ent.get("first_pos", -1))
            if fp >= 0 and fp > boundary_pos:
                out.add(eid)
        return out

    def relations_first_after(self, boundary_pos: int) -> set[tuple[str, str, str]]:
        """boundary_pos 之后才确立的关系键集合（source, target, relation）。

        无溯源记录（first_pos < 0）的关系不在本集合内——保守保留。
        """
        out: set[tuple[str, str, str]] = set()
        for r in self._relations:
            fp = int(r.get("first_pos", -1))
            if fp >= 0 and fp > boundary_pos:
                out.add((r.get("source", ""), r.get("target", ""),
                         r.get("relation", "")))
        return out

    def description_at(self, ent_id: str, boundary_chapter: int) -> str:
        """chapter ≤ boundary_chapter 的描述切面中最长者。

        无 facets（旧数据/无章节文本）回退首现描述或空串。
        """
        ent = self._entities.get(ent_id)
        if not ent:
            return ""
        best = ""
        for f in ent.get("facets", []) or []:
            ch = int(f.get("chapter", -1))
            if ch >= 0 and boundary_chapter >= 0 and ch > boundary_chapter:
                continue  # boundary 之后的切面
            desc = f.get("description", "") or ""
            if len(desc) > len(best):
                best = desc
        return best

    def stats(self) -> dict[str, int]:
        return {"entities": len(self._entities), "relations": len(self._relations)}


class DeductionGraphStore:

    NODE_TABLE = "Entity"
    AGENT_TABLE = "Agent"
    EVENT_TABLE = "Event"

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn: Any = None
        self._db: Any = None
        self._closed = False
        # P1: 叙事时序溯源 sidecar（与 kuzu 库同目录的 provenance.json，
        # 懒加载；Kuzu 0.11 无 ADD COLUMN，旁路 JSON 零迁移）
        self._prov: GraphProvenance | None = None
        self._init()

    @property
    def provenance(self) -> GraphProvenance:
        """溯源 sidecar（懒加载）。"""
        if self._prov is None:
            self._prov = GraphProvenance(self._db_path.parent / "provenance.json")
        return self._prov

    @property
    def db_dir(self) -> Path:
        """图库所在目录——provenance.json 等 sidecar
        均落此目录（P4：故事因果 sidecar 与 P1 溯源 sidecar 同址，零 schema 迁移）。"""
        return self._db_path.parent

    def record_entity_provenance(self, ent_id: str, **kwargs: Any) -> None:
        self.provenance.record_entity(ent_id, **kwargs)

    def record_relation_provenance(self, source_id: str, target_id: str,
                                   relation: str, **kwargs: Any) -> None:
        self.provenance.record_relation(source_id, target_id, relation, **kwargs)

    def save_provenance(self) -> None:
        if self._prov is not None:
            self._prov.save()

    def _init(self) -> None:
        import kuzu
        self._db = kuzu.Database(str(self._db_path))
        self._conn = kuzu.Connection(self._db)
        self._init_schema()
        logger.info("[DeductionGraph] Kuzu database initialized: %s", self._db_path)

    def _init_schema(self) -> None:
        # Kuzu 对每个 NODE TABLE 的 PRIMARY KEY(id) 自动维护 hash 索引，
        # upsert_entity/upsert_relation 等按 id 的 MERGE/MATCH 均为 O(1) 主键查找；
        # 每个会话使用独立的 Kuzu 库目录，无需额外二级索引。
        with self._lock:
            self._conn.execute(
                "CREATE NODE TABLE IF NOT EXISTS Entity("
                "id STRING, name STRING, type STRING, description STRING, "
                "PRIMARY KEY(id))"
            )
            self._conn.execute(
                "CREATE NODE TABLE IF NOT EXISTS Agent("
                "id STRING, name STRING, persona STRING, background STRING, "
                "goals STRING, PRIMARY KEY(id))"
            )
            self._conn.execute(
                "CREATE NODE TABLE IF NOT EXISTS Event("
                "id STRING, description STRING, event_type STRING, "
                "timestamp STRING, agent_id STRING, round INT64, target_id STRING, "
                "effect STRING, driver STRING, "
                "PRIMARY KEY(id))"
            )
            self._conn.execute(
                "CREATE REL TABLE IF NOT EXISTS RELATES("
                "FROM Entity TO Entity, relation STRING, weight DOUBLE, evidence STRING)"
            )
            self._conn.execute(
                "CREATE REL TABLE IF NOT EXISTS ACTED("
                "FROM Agent TO Event, action STRING, timestamp STRING)"
            )
            # 因果链(硬档)：对目标各指标的精确数值影响
            self._conn.execute(
                "CREATE REL TABLE IF NOT EXISTS CAUSED("
                "FROM Event TO Entity, metric STRING, amount DOUBLE)"
            )

    def _check_conn(self) -> None:
        if self._conn is None or self._closed:
            import traceback
            msg = f"[DeductionGraph] Kuzu connection is None (closed={self._closed})"
            logger.error(msg)
            traceback.print_stack()
            raise RuntimeError(msg)

    def upsert_entity(self, entity_id: str, name: str, etype: str,
                      description: str = "") -> None:
        self._check_conn()
        # 单条参数化 MERGE+SET（对新建/命中都赋值），一次事务；参数绑定天然防注入。
        # 注意：参数名避开 DESC 关键字，故用 $description 而非 $desc。
        # P2-5: 空值不覆盖已有属性——graph_builder 多块抽取时，某块返回的
        # 实体若缺 description/type，旧版无条件 SET 会把先前块积累的
        # description 冲成空串。coalesce(nullif($x,''), e.x) 语义：
        # 新值非空→用新值；新值为空→保留旧值（新建节点则为 NULL）。
        with self._lock:
            self._conn.execute(
                f"MERGE (e:{self.NODE_TABLE} {{id: $id}}) "
                "SET e.name = coalesce(nullif($name, ''), e.name), "
                "e.type = coalesce(nullif($type, ''), e.type), "
                "e.description = coalesce(nullif($description, ''), e.description)",
                {"id": entity_id, "name": name or "", "type": etype or "",
                 "description": description or ""},
            )

    def upsert_relation(self, source_id: str, target_id: str,
                        relation: str, weight: float = 1.0, evidence: str = "") -> bool:
        """写入/更新 RELATES 边。返回 True=已写入，False=端点缺失被跳过。

        P1-3: Kuzu 的参数化 MATCH 在端点不存在时静默 no-op（0 行匹配 →
        MERGE 不执行），建图阶段 LLM 抽出的悬空端点关系会无声丢失。现在
        先探测端点存在性，缺失时记 warning 并返回 False，调用方可统计
        丢失关系数。
        """
        self._check_conn()
        with self._lock:
            probe = self._conn.execute(
                f"MATCH (a:{self.NODE_TABLE} {{id: $sid}}), "
                f"(b:{self.NODE_TABLE} {{id: $tid}}) RETURN a.id LIMIT 1",
                {"sid": source_id, "tid": target_id},
            )
            if not probe.has_next():
                logger.warning(
                    "[GraphStore] upsert_relation 端点缺失，跳过关系 %r: %s -> %s",
                    relation, source_id, target_id)
                return False
            self._conn.execute(
                f"MATCH (a:{self.NODE_TABLE} {{id: $sid}}), (b:{self.NODE_TABLE} {{id: $tid}}) "
                "MERGE (a)-[r:RELATES {relation: $rel}]->(b) "
                "SET r.weight = $w, r.evidence = $ev",
                {"sid": source_id, "tid": target_id, "rel": relation,
                 "w": weight, "ev": evidence},
            )
            return True

    def upsert_agent_node(self, agent_id: str, name: str, persona: str,
                          background: str = "", goals: str = "[]") -> None:
        with self._lock:
            self._conn.execute(
                f"MERGE (a:{self.AGENT_TABLE} {{id: $id}}) "
                "SET a.name = $name, a.persona = $persona, a.background = $bg, a.goals = $goals",
                {"id": agent_id, "name": name, "persona": persona,
                 "bg": background, "goals": goals},
            )

    def get_agents(self) -> list[dict[str, Any]]:
        """读回已持久化的 Agent 节点（用于暂停恢复，免去重新调用 LLM 生成画像）。"""
        rows = self.query(
            f"MATCH (a:{self.AGENT_TABLE}) "
            "RETURN a.id, a.name, a.persona, a.background, a.goals"
        )
        return [{
            "id": r[0] or "", "name": r[1] or "", "persona": r[2] or "",
            "background": r[3] or "", "goals": r[4] or "[]",
        } for r in rows]

    def add_event(self, event_id: str, description: str, event_type: str,
                  timestamp: str, agent_id: str = "", round_number: int = 0,
                  target_id: str = "", effect: str = "", driver: str = "") -> None:
        self._check_conn()
        # String interpolation for CREATE: Kuzu event nodes use UUIDs (safe) and
        # LLM-generated content (trusted source). MERGE+SET pattern used elsewhere
        # is not compatible with CREATE semantics in Kuzu.
        # P2-4: 转义顺序修正——Cypher 单引号字符串中字面反斜杠也是转义字符，
        # 必须先 `\\` → `\\\\` 再 `'` → `\\'`。旧版只转义单引号，描述含
        # `C:\path` 或 `\\` 时产生非法转义序列（解析错误/内容截断）。
        def _esc(s: str) -> str:
            return (s or "").replace("\\", "\\\\").replace("'", "\\'")
        safe_id = _esc(event_id)
        safe_desc = _esc((description or "")[:500])
        safe_type = _esc(event_type)
        safe_ts = _esc(timestamp)
        safe_aid = _esc(agent_id)
        safe_tid = _esc(target_id or "")
        safe_eff = _esc((effect or "")[:200])
        safe_drv = _esc((driver or "")[:16])
        rnd = int(round_number)
        with self._lock:
            self._conn.execute(
                f"CREATE (ev:{self.EVENT_TABLE} {{id: '{safe_id}', "
                f"description: '{safe_desc}', event_type: '{safe_type}', "
                f"timestamp: '{safe_ts}', agent_id: '{safe_aid}', "
                f"round: {rnd}, target_id: '{safe_tid}', "
                f"effect: '{safe_eff}', driver: '{safe_drv}'}})"
            )

    def add_acted(self, agent_id: str, event_id: str, action: str, timestamp: str = "") -> bool:
        self._check_conn()
        with self._lock:
            probe = self._conn.execute(
                f"MATCH (a:{self.AGENT_TABLE} {{id: $aid}}), (ev:{self.EVENT_TABLE} {{id: $eid}}) "
                "RETURN a.id LIMIT 1",
                {"aid": agent_id, "eid": event_id},
            )
            if not probe.has_next():
                logger.warning("[GraphStore] add_acted 端点缺失，跳过 agent=%s event=%s", agent_id, event_id)
                return False
            self._conn.execute(
                f"MATCH (a:{self.AGENT_TABLE} {{id: $aid}}), (ev:{self.EVENT_TABLE} {{id: $eid}}) "
                "CREATE (a)-[:ACTED {action: $act, timestamp: $ts}]->(ev)",
                {"aid": agent_id, "eid": event_id, "act": action, "ts": timestamp},
            )
            return True

    def add_caused(self, event_id: str, target_id: str, metric: str, amount: float) -> bool:
        """事件对目标某指标造成的精确数值影响（因果链：造成什么后果）。

        P1-3 同类加固：Kuzu 参数化 MATCH 在端点缺失时静默 no-op（0 行匹配→
        CREATE 不执行），因果边会无声丢失。现探测端点，缺失记 warning 并
        返回 False，调用方可统计/告警。
        """
        self._check_conn()
        with self._lock:
            probe = self._conn.execute(
                f"MATCH (ev:{self.EVENT_TABLE} {{id: $eid}}), (e:{self.NODE_TABLE} {{id: $tid}}) "
                "RETURN ev.id LIMIT 1",
                {"eid": event_id, "tid": target_id},
            )
            if not probe.has_next():
                logger.warning("[GraphStore] add_caused 端点缺失，跳过因果边 event=%s -> %s", event_id, target_id)
                return False
            self._conn.execute(
                f"MATCH (ev:{self.EVENT_TABLE} {{id: $eid}}), (e:{self.NODE_TABLE} {{id: $tid}}) "
                "CREATE (ev)-[:CAUSED {metric: $m, amount: $a}]->(e)",
                {"eid": event_id, "tid": target_id, "m": metric, "a": float(amount)},
            )
            return True

    def find_event_by_agent_round(self, agent_id: str, round_no: int) -> str | None:
        """按 (agent_id, round) 定位事件节点 id——每 agent 每轮仅一个事件。

        供延迟效应到期归因回溯源事件（simulator._write_delay_causal）。
        """
        self._check_conn()
        with self._lock:
            result = self._conn.execute(
                f"MATCH (ev:{self.EVENT_TABLE} {{agent_id: $aid, round: $rnd}}) RETURN ev.id LIMIT 1",
                {"aid": agent_id, "rnd": int(round_no)},
            )
            if result.has_next():
                return result.get_next()[0]
            return None

    def clear_session_data(self) -> int:
        """清空本会话图的全部节点（Entity/Event/Agent）与关系，返回清空前节点数。

        阶段 2 重跑的幂等性保障：会话图库为会话私有（graphs/<sid>/kuzu），
        重跑（失败重试 / 早期取消后恢复重跑）时旧版 MERGE 只增不删——未再
        被抽取出的实体残留为僵尸节点（可被 Layer2 判 tier1 生成幽灵智能体），
        旧事件/关系同样污染检索。首次构建为空操作。清空失败返回 -1。

        P3-7: Agent 表一并清空——重跑后阶段 3 从新实体抽取重建智能体，
        残留的旧 Agent 节点（LLM 非确定性下可能不再被抽取到）同样成为
        幽灵智能体来源。断点恢复路径不调用本方法（仅 graph_builder
        重建路径调用），不受影响。
        """
        self._check_conn()
        with self._lock:
            n = 0
            try:
                cnt = self._conn.execute(
                    f"MATCH (e:{self.NODE_TABLE}) RETURN count(e)")
                if cnt.has_next():
                    n = int(cnt.get_next()[0])
            except Exception:
                n = 0
            for table in (self.NODE_TABLE, getattr(self, "EVENT_TABLE", ""),
                          getattr(self, "AGENT_TABLE", "")):
                if not table:
                    continue
                try:
                    self._conn.execute(f"MATCH (n:{table}) DETACH DELETE n")
                except Exception as e:
                    logger.warning("[GraphStore] 重跑清空 %s 表失败: %s", table, e)
                    return -1
            return n

    # ── Query helpers ──

    def query(self, cypher: str, params: dict | None = None) -> list[list[Any]]:
        self._check_conn()
        result = self._conn.execute(cypher, params or {})
        rows: list[list[Any]] = []
        while result.has_next():
            rows.append(result.get_next())
        return rows

    def count_entities(self) -> int:
        self._check_conn()
        result = self._conn.execute(f"MATCH (e:{self.NODE_TABLE}) RETURN count(e)")
        row = result.get_next()
        return row[0] if row else 0

    def count_relations(self) -> int:
        self._check_conn()
        result = self._conn.execute("MATCH ()-[r:RELATES]->() RETURN count(r)")
        row = result.get_next()
        return row[0] if row else 0

    def get_entities_by_type(self, etype: str) -> list[dict[str, Any]]:
        self._check_conn()
        result = self._conn.execute(
            f"MATCH (e:{self.NODE_TABLE}) WHERE e.type = $t RETURN e.id, e.name, e.type, e.description",
            {"t": etype},
        )
        rows: list[dict[str, Any]] = []
        while result.has_next():
            r = result.get_next()
            rows.append({"id": r[0], "name": r[1], "type": r[2], "description": r[3]})
        return rows

    def get_entity_names(self) -> list[str]:
        """Return all entity names in the graph (for intelligence sorting)."""
        self._check_conn()
        result = self._conn.execute(
            f"MATCH (e:{self.NODE_TABLE}) RETURN e.name"
        )
        names: list[str] = []
        while result.has_next():
            r = result.get_next()
            if r[0]:
                names.append(str(r[0]))
        return names

    def merge_alias_nodes(self, canonical: str, aliases: list[str]) -> int:
        """将别名 Entity 节点并入规范节点：重指其 RELATES 边到规范节点后删除别名节点。

        仅应在建图后、模拟前（Phase 2.5）调用——此时图中只有 RELATES 边，
        尚无 Event/ACTED/CAUSED/TARGETS，故合并成本低。返回实际合并的别名数。
        """
        canonical = (canonical or "").strip()
        alias_set = {a.strip() for a in aliases
                     if (a or "").strip() and (a or "").strip() != canonical}
        if not canonical or not alias_set:
            return 0
        self._check_conn()

        def _rows(cypher: str, params: dict) -> list[list[Any]]:
            res = self._conn.execute(cypher, params)
            out: list[list[Any]] = []
            while res.has_next():
                out.append(res.get_next())
            return out

        merged = 0
        with self._lock:
            crows = _rows(f"MATCH (c:{self.NODE_TABLE} {{name: $n}}) RETURN c.id LIMIT 1",
                          {"n": canonical})
            cid = crows[0][0] if crows else None
            for alias in alias_set:
                arows = _rows(f"MATCH (a:{self.NODE_TABLE} {{name: $n}}) RETURN a.id LIMIT 1",
                              {"n": alias})
                if not arows:
                    continue
                aid = arows[0][0]
                if cid is None:
                    # 规范节点缺失：将首个别名节点改名为规范名，充当规范节点
                    self._conn.execute(
                        f"MATCH (a:{self.NODE_TABLE} {{id: $id}}) SET a.name = $n",
                        {"id": aid, "n": canonical})
                    cid = aid
                    merged += 1
                    continue
                if aid == cid:
                    continue
                # 重指出边: alias -> y  ==>  canonical -> y
                # P2-6①: RETURN/SET 携带 evidence——旧版只转 relation/weight，
                # 别名节点上积累的证据文本在合并后丢失（关系可解释性受损）。
                # P2-6②: 显式跳过自环 yid==aid——旧版仅查 aid==cid，别名自环
                # 会先被 MERGE 成 c->alias 的新边再随 DETACH DELETE 删除，
                # 产生无意义的临时写放大。
                for rel, w, ev, yid in _rows(
                    f"MATCH (a:{self.NODE_TABLE} {{id: $id}})-[r:RELATES]->(y:{self.NODE_TABLE}) "
                    "RETURN r.relation, r.weight, r.evidence, y.id", {"id": aid}):
                    if yid in (cid, aid):
                        continue
                    self._conn.execute(
                        f"MATCH (c:{self.NODE_TABLE} {{id: $cid}}), (y:{self.NODE_TABLE} {{id: $yid}}) "
                        "MERGE (c)-[r:RELATES {relation: $rel}]->(y) "
                        "SET r.weight = $w, r.evidence = $ev",
                        {"cid": cid, "yid": yid, "rel": rel or "",
                         "w": w if w is not None else 1.0, "ev": ev or ""})
                # 重指入边: x -> alias  ==>  x -> canonical（同样携带 evidence）
                for rel, w, ev, xid in _rows(
                    f"MATCH (x:{self.NODE_TABLE})-[r:RELATES]->(a:{self.NODE_TABLE} {{id: $id}}) "
                    "RETURN r.relation, r.weight, r.evidence, x.id", {"id": aid}):
                    if xid in (cid, aid):
                        continue
                    self._conn.execute(
                        f"MATCH (x:{self.NODE_TABLE} {{id: $xid}}), (c:{self.NODE_TABLE} {{id: $cid}}) "
                        "MERGE (x)-[r:RELATES {relation: $rel}]->(c) "
                        "SET r.weight = $w, r.evidence = $ev",
                        {"xid": xid, "cid": cid, "rel": rel or "",
                         "w": w if w is not None else 1.0, "ev": ev or ""})
                # 删除别名节点及其残余边
                self._conn.execute(
                    f"MATCH (a:{self.NODE_TABLE} {{id: $id}}) DETACH DELETE a", {"id": aid})
                merged += 1
        return merged

    def get_entity_neighbors(self, entity_id: str, max_depth: int = 1) -> dict[str, Any]:
        """返回实体的关系邻居。

        1 跳返回带 relation/weight 的结构化邻居（用于盟友/对手识别与决策注入）；
        max_depth>1 时附带多跳邻居名称（仅作扩展上下文）。
        """
        rows = self.query(
            f"MATCH (e:{self.NODE_TABLE} {{id: $id}})-[r:RELATES]-(n:{self.NODE_TABLE}) "
            "RETURN r.relation, r.weight, n.id, n.name, n.type",
            {"id": entity_id},
        )
        neighbors = [
            {"relation": r[0] or "", "weight": (r[1] if r[1] is not None else 1.0),
             "id": r[2], "name": r[3] or "", "type": r[4] or ""}
            for r in rows
        ]
        extended: list[str] = []
        if max_depth > 1:
            erows = self.query(
                f"MATCH (e:{self.NODE_TABLE} {{id: $id}})-[:RELATES*2..{max_depth}]-(n:{self.NODE_TABLE}) "
                "RETURN DISTINCT n.name",
                {"id": entity_id},
            )
            extended = [r[0] for r in erows if r and r[0]]
        return {"entity_id": entity_id, "neighbors": neighbors, "extended": extended}

    def get_agent_timelines(self, limit_per_agent: int = 20) -> list[dict[str, Any]]:
        """按智能体聚合"行动—事件"时序（读取 Agent-[ACTED]->Event 时序行动图）。"""
        rows = self.query(
            f"MATCH (a:{self.AGENT_TABLE})-[r:ACTED]->(ev:{self.EVENT_TABLE}) "
            "RETURN a.id, a.name, r.action, r.timestamp, ev.description, ev.event_type, ev.effect, ev.driver "
            "ORDER BY r.timestamp"
        )
        grouped: dict[str, dict[str, Any]] = {}
        for r in rows:
            aid = r[0]
            bucket = grouped.setdefault(aid, {"agent_id": aid, "agent_name": r[1] or aid[:8],
                                              "actions": []})
            if len(bucket["actions"]) < limit_per_agent:
                bucket["actions"].append({
                    "action": r[2] or "", "timestamp": r[3] or "",
                    "description": r[4] or "", "event_type": r[5] or "",
                    "effect": r[6] or "", "driver": r[7] or "",
                })
        return list(grouped.values())

    def get_event_sequence(self, limit: int = 40) -> list[dict[str, Any]]:
        """全局按时间排序的事件序列（供因果链分析）。"""
        rows = self.query(
            f"MATCH (a:{self.AGENT_TABLE})-[r:ACTED]->(ev:{self.EVENT_TABLE}) "
            "RETURN r.timestamp, a.name, r.action, ev.description, ev.event_type, ev.effect, ev.driver "
            "ORDER BY r.timestamp"
        )
        seq = [{
            "timestamp": r[0] or "", "agent_name": r[1] or "", "action": r[2] or "",
            "description": r[3] or "", "event_type": r[4] or "",
            "effect": r[5] or "", "driver": r[6] or "",
        } for r in rows]
        return seq[-limit:] if limit and len(seq) > limit else seq

    # ── 因果链（硬档）：基于 CAUSED 边的确定性归因 ──

    def get_causal_summary(self, limit: int = 15) -> list[dict[str, Any]]:
        """全局"源→目标 累计指标影响"摘要，按致衰程度排序（供报告确定性归因）。"""
        rows = self.query(
            f"MATCH (a:{self.AGENT_TABLE})-[:ACTED]->(ev:{self.EVENT_TABLE})"
            f"-[c:CAUSED]->(e:{self.NODE_TABLE}) "
            "RETURN a.name, e.name, c.metric, sum(c.amount)"
        )
        items = [{
            "source": r[0] or "?", "target": r[1] or "?", "metric": r[2] or "",
            "amount": round(float(r[3]), 1) if r[3] is not None else 0.0,
        } for r in rows]
        items.sort(key=lambda x: x["amount"])
        return items[:limit]

    def get_causal_subgraph(self, limit: int = 3000) -> dict[str, Any]:
        """因果子图（Agent→Event→Entity，CAUSED 带 metric/amount），供前端因果视图。

        ACTED 上限 3000 + CAUSED 上限 12000，确保大量轮次时仍覆盖全图。
        当 CAUSED 引用了 ACTED 批次以外的 Event ID 时，自动补全 Event 节点，
        避免前端出现"零散圆锥体、无线条"的孤儿节点。
        """
        nodes: dict[str, dict[str, Any]] = {}
        links: list[dict[str, Any]] = []
        rows = self.query(
            f"MATCH (a:{self.AGENT_TABLE})-[:ACTED]->(ev:{self.EVENT_TABLE}) "
            "RETURN a.id, a.name, a.background, ev.id, ev.event_type, ev.round, ev.description "
            f"ORDER BY ev.round ASC LIMIT {max(1, int(limit) // 2)}"
        )
        # 超限截断偏置修复：旧版单向 ASC 截断只保留最早轮，超大 cast 丢残局。
        # 现双端取（最早一半 + 最近一半，按事件 id 去重），开局归因与残局
        # 后果都进因果图。
        rows += list(reversed(self.query(
            f"MATCH (a:{self.AGENT_TABLE})-[:ACTED]->(ev:{self.EVENT_TABLE}) "
            "RETURN a.id, a.name, a.background, ev.id, ev.event_type, ev.round, ev.description "
            f"ORDER BY ev.round DESC LIMIT {max(1, int(limit) // 2)}"
        )))
        _seen_ev: set = set()
        _deduped = []
        for r in rows:
            if r[3] in _seen_ev:
                continue
            _seen_ev.add(r[3])
            _deduped.append(r)
        rows = _deduped
        for r in rows:
            aid, aname, abg, eid, etype, rnd, edesc = r[0], r[1], r[2], r[3], r[4], r[5], r[6]
            nodes.setdefault(aid, {"id": aid, "kind": "agent", "label": aname or aid[:8],
                                   "desc": (abg or "")[:120]})
            nodes.setdefault(eid, {"id": eid, "kind": "event",
                                   "label": f"R{rnd or 0}:{etype or ''}",
                                   "desc": (edesc or "")[:80]})
            links.append({"source": aid, "target": eid, "type": "ACTED", "label": etype or ""})
        crows = self.query(
            f"MATCH (ev:{self.EVENT_TABLE})-[c:CAUSED]->(e:{self.NODE_TABLE}) "
            f"RETURN ev.id, e.id, e.name, e.description, c.metric, c.amount LIMIT {int(limit) * 4}"
        )
        for r in crows:
            eid, tid, tname, tdesc, metric, amount = r[0], r[1], r[2], r[3], r[4], r[5]
            nodes.setdefault(eid, {"id": eid, "kind": "event",
                                   "label": f"EV:{eid[:8]}", "desc": ""})
            nodes.setdefault(tid, {"id": tid, "kind": "entity", "label": tname or tid[:8],
                                   "desc": (tdesc or "")[:120]})
            lbl = f"{metric}{amount:+.0f}" if amount is not None else (metric or "")
            links.append({"source": eid, "target": tid, "type": "CAUSED", "label": lbl})
        # 硬上限：预防极端数据量导致前端力导图卡死
        max_nodes = 5000
        node_list = list(nodes.values())
        if len(node_list) > max_nodes:
            node_list = node_list[:max_nodes]
            keep_ids = {n["id"] for n in node_list}
            links = [link for link in links if link["source"] in keep_ids and link["target"] in keep_ids]
        return {"nodes": node_list, "links": links}

    def export_graph_data(self) -> dict[str, Any]:
        self._check_conn()
        nodes: list[dict[str, Any]] = []
        result = self._conn.execute(
            f"MATCH (e:{self.NODE_TABLE}) RETURN e.id, e.name, e.type, e.description"
        )
        while result.has_next():
            r = result.get_next()
            nodes.append({"id": r[0], "name": r[1], "type": r[2], "description": r[3]})

        links: list[dict[str, Any]] = []
        result = self._conn.execute(
            "MATCH (a)-[r:RELATES]->(b) RETURN a.id, b.id, r.relation, r.weight"
        )
        while result.has_next():
            r = result.get_next()
            links.append({"source": r[0], "target": r[1], "relation": r[2], "weight": r[3]})

        return {"nodes": nodes, "links": links}

    def close(self) -> None:
        # 溯源 sidecar 落盘（dirty 时才写）
        try:
            self.save_provenance()
        except Exception as e:
            logger.warning("[DeductionGraph] 溯源落盘失败: %s", e)
        with self._lock:
            self._closed = True
            # P1 修复：显式关闭 Kuzu 连接/数据库——旧版只把引用置 None，
            # 库文件锁要等 GC 终结器才释放：会话删除/缓存淘汰后目录
            # 仍被锁住（Windows 上无法删除），且连接资源随会话数累积。
            for _obj, _label in ((self._conn, "connection"), (self._db, "database")):
                if _obj is None:
                    continue
                try:
                    _obj.close()
                except Exception as e:
                    logger.warning("[DeductionGraph] 关闭 Kuzu %s 失败: %s", _label, e)
            self._conn = None
            self._db = None
        logger.info("[DeductionGraph] Kuzu database closed")
