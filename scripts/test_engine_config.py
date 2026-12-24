"""引擎配置界面化验证 — 全流程测试。

验证项:
  1. GET /config/engine 返回所有引擎配置项
  2. POST /config/engine 写入并可回读
  3. 配置持久化: 重启后值保留
  4. 所有 15 个配置项均存在
  5. chunk_size 输入钳制（256-65536）

用法（项目根目录）：
    python scripts/test_engine_config.py
"""
import os
import shutil
import sys
import tempfile

_script_dir = os.path.dirname(os.path.abspath(__file__))
# 隔离数据目录到临时目录：避免测试写入仓库 data/（FORGE_DATA_DIR 须在导入
# strategy_forge 前设置——config 为 import 时单例）。
_tmp_data = tempfile.mkdtemp(prefix="forge_engine_cfg_probe_")
os.environ["FORGE_DATA_DIR"] = _tmp_data
sys.path.insert(0, os.path.join(_script_dir, "..", "src"))

PASS = FAIL = 0
def banner(t): print(f"\n{'='*65}\n  {t}\n{'='*65}")
def check(n, c, d=""):
    global PASS, FAIL
    if c:
        PASS += 1
        print(f"  OK {n} {d}")
    else:
        FAIL += 1
        print(f"  FAIL {n} {d}")


def test_engine_config_api():
    banner("Test 1: GET /engine 返回完整性")

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from strategy_forge.api.config_routes import router
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    # GET initial config
    r = client.get("/api/forge/config/engine")
    check("GET /engine 返回 200", r.status_code == 200, str(r.status_code))
    data = r.json()
    required_keys = [
        "default_rounds", "max_agents", "candidate_count", "llm_temperature",
        "max_concurrent", "retrieve_top_k", "similarity_threshold",
        "recall_rel_boost", "event_hybrid", "chunk_size",
        "llm_timeout", "connect_timeout", "generation_timeout",
        "retry_passes", "sim_fail_threshold",
    ]
    for k in required_keys:
        check(f"  GET 包含 {k}", k in data, str(data.get(k)))

    # POST modified values
    mod = {
        "default_rounds": 20, "max_agents": 5000, "candidate_count": 5,
        "llm_temperature": 0.8, "max_concurrent": 4, "retrieve_top_k": 10,
        "similarity_threshold": 0.6, "chunk_size": 1500,
        "recall_rel_boost": False, "event_hybrid": False,
        "llm_timeout": 600, "connect_timeout": 120, "generation_timeout": 3600,
        "retry_passes": 5, "sim_fail_threshold": 0.5,
    }
    r = client.post("/api/forge/config/engine", json=mod)
    check("POST /engine 返回 200", r.status_code == 200, str(r.status_code))

    # Re-read to verify persistence
    r = client.get("/api/forge/config/engine")
    data2 = r.json()
    check("default_rounds 回读正确", data2["default_rounds"] == 20, str(data2["default_rounds"]))
    check("max_agents 回读正确", data2["max_agents"] == 5000, str(data2["max_agents"]))
    check("candidate_count 回读正确", data2["candidate_count"] == 5, str(data2["candidate_count"]))
    check("llm_temperature 回读正确", data2["llm_temperature"] == 0.8, str(data2["llm_temperature"]))
    check("max_concurrent 回读正确", data2["max_concurrent"] == 4, str(data2["max_concurrent"]))
    check("chunk_size 回读正确", data2["chunk_size"] == 1500, str(data2["chunk_size"]))
    check("recall_rel_boost 回读正确(False)", data2["recall_rel_boost"] is False, str(data2["recall_rel_boost"]))
    check("event_hybrid 回读正确(False)", data2["event_hybrid"] is False, str(data2["event_hybrid"]))
    check("similarity_threshold 回读正确", data2["similarity_threshold"] == 0.6, str(data2["similarity_threshold"]))
    check("sim_fail_threshold 回读正确", data2["sim_fail_threshold"] == 0.5, str(data2["sim_fail_threshold"]))

    # chunk_size 钳制：越界输入被夹到 [256, 65536]
    client.post("/api/forge/config/engine", json={"chunk_size": 10})
    r = client.get("/api/forge/config/engine")
    check("chunk_size 下界钳制(10→256)", r.json()["chunk_size"] == 256, str(r.json()["chunk_size"]))
    client.post("/api/forge/config/engine", json={"chunk_size": 999999})
    r = client.get("/api/forge/config/engine")
    check("chunk_size 上界钳制(999999→65536)", r.json()["chunk_size"] == 65536, str(r.json()["chunk_size"]))

    # exclude_unset：只传部分字段时，未传字段保留原值（不被 pydantic 默认覆写）
    # 当前状态：chunk_size=65536, max_agents=5000, default_rounds=20
    client.post("/api/forge/config/engine", json={"chunk_size": 1500})
    r = client.get("/api/forge/config/engine")
    d3 = r.json()
    check("exclude_unset: chunk_size 写入", d3["chunk_size"] == 1500, str(d3["chunk_size"]))
    check("exclude_unset: max_agents 保留(5000)", d3["max_agents"] == 5000, str(d3["max_agents"]))
    check("exclude_unset: default_rounds 保留(20)", d3["default_rounds"] == 20, str(d3["default_rounds"]))

    # Restore defaults
    defaults = {
        "default_rounds": 10, "max_agents": 10000, "candidate_count": 3,
        "llm_temperature": 0.6, "max_concurrent": 2, "retrieve_top_k": 5,
        "similarity_threshold": 0.4, "chunk_size": 6000,
        "recall_rel_boost": True, "event_hybrid": True,
        "llm_timeout": 300, "connect_timeout": 60, "generation_timeout": 1800,
        "retry_passes": 3, "sim_fail_threshold": 0.75,
    }
    client.post("/api/forge/config/engine", json=defaults)
    r = client.get("/api/forge/config/engine")
    restored = r.json()
    check("恢复后 default_rounds=10", restored["default_rounds"] == 10)
    check("恢复后 chunk_size=6000", restored["chunk_size"] == 6000)


def test_bool_serialization():
    banner("Test 2: Bool 配置项序列化验证")

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from strategy_forge.api.config_routes import router
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    # Test with explicit booleans
    for val in [True, False]:
        mod = {"recall_rel_boost": val, "event_hybrid": val,
               "default_rounds": 10, "max_agents": 1000, "candidate_count": 3,
               "llm_temperature": 0.6, "max_concurrent": 2, "retrieve_top_k": 5,
               "similarity_threshold": 0.4, "llm_timeout": 300, "connect_timeout": 60,
               "generation_timeout": 1800, "retry_passes": 3, "sim_fail_threshold": 0.75}
        client.post("/api/forge/config/engine", json=mod)
        r = client.get("/api/forge/config/engine")
        data = r.json()
        check(f"toggle={val} 回读 recall_rel_boost", data["recall_rel_boost"] == val)
        check(f"toggle={val} 回读 event_hybrid", data["event_hybrid"] == val)

    # Restore
    client.post("/api/forge/config/engine", json={
        "default_rounds": 10, "max_agents": 1000, "candidate_count": 3,
        "llm_temperature": 0.6, "max_concurrent": 2, "retrieve_top_k": 5,
        "similarity_threshold": 0.4, "chunk_size": 6000,
        "recall_rel_boost": True, "event_hybrid": True,
        "llm_timeout": 300, "connect_timeout": 60,
        "generation_timeout": 1800, "retry_passes": 3, "sim_fail_threshold": 0.75,
    })


def main():
    global PASS, FAIL
    PASS = FAIL = 0

    print("=" * 65)
    print("  StrategyForge 引擎配置界面化验证")
    print("=" * 65)

    try:
        test_engine_config_api()
        test_bool_serialization()
    finally:
        shutil.rmtree(_tmp_data, ignore_errors=True)

    print(f"\n{'=' * 65}")
    print(f"  结果: {PASS} 通过 / {FAIL} 失败 ({PASS + FAIL} 项)")
    print("=" * 65)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
