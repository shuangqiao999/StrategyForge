import { useState, useEffect, useCallback, useRef } from "react";
import ForceGraph3D from "react-force-graph-3d";

const API_BASE = import.meta.env.DEV
  ? "/api/forge"
  : "http://127.0.0.1:8000/api/forge";

const lbl: React.CSSProperties = { fontSize: 13, color: "#cbd5e1", marginBottom: 4, display: "block" };
const inp: React.CSSProperties = { height: 32, marginBottom: 8, width: "100%", background: "#1e293b", color: "#e2e8f0", border: "1px solid #334155", borderRadius: 6, padding: "0 8px", fontSize: 13 };
const btn: React.CSSProperties = { height: 28, fontSize: 13, borderRadius: 6, border: "1px solid #334155", cursor: "pointer", padding: "0 12px", background: "#1e293b", color: "#cbd5e1" };

// ── Types ──

interface SessionItem {
  id: string;
  title: string;
  status: string;
  phase: string;
  entity_count: number;
  relation_count: number;
  agent_count: number;
  current_round: number;
  total_rounds: number;
  created_at: string;
  error?: string;   // 修复（第二轮审计 P2-7）：失败会话的错误信息（列表展示）
}

interface GraphData {
  nodes: Array<{ id: string; name: string; type: string; description: string }>;
  links: Array<{ source: string; target: string; relation: string; weight: number }>;
}

interface LogEntry {
  phase: string;
  message: string;
  timestamp: string;
}

interface TimelineAction { action: string; timestamp: string; description: string; event_type: string; effect?: string; driver?: string; }
interface AgentTimeline { agent_id: string; agent_name: string; actions: TimelineAction[]; }
interface TimelineData {
  timelines: AgentTimeline[];
  sequence: Array<{ timestamp: string; agent_name: string; action: string; description: string; event_type: string; effect?: string; driver?: string }>;
}

interface CausalNode { id: string; kind: string; label: string; desc?: string; }
interface CausalLink { source: string; target: string; type: string; label: string; }
interface CausalData {
  nodes: CausalNode[];
  links: CausalLink[];
  summary: Array<{ source: string; target: string; metric: string; amount: number }>;
}

interface ReportData {
  summary?: string;
  key_events?: Array<any>;
  risk_alerts?: string[];
  recommendations?: string[];
  quantified?: boolean;
  domain?: string;
  final_states?: Record<string, { name: string; metrics: Record<string, number>; history?: any[]; alive: boolean }>;
  causal_summary?: string[];
  stage_narratives?: Array<{ stage: string; round_range: string; start_state: string; key_decisions: string; causal_logic: string; end_state: string }>;
  deviation_analysis?: Array<{ round: number; agent: string; decision: string; deviation_level: string; reason: string }>;
  conclusion?: string;
  // 修复（第二轮审计 P1-6）：客观裁决（规则包阈值确定性判定）此前只注入
  // LLM prompt 与落盘，前端零消费——权威胜负对用户不可见。
  verdict?: {
    winners?: string[];
    eliminated?: string[];
    not_met?: string[];
    threshold_desc?: string;
    logic_desc?: string;
    summary?: string;
    // P1a：win_score 语义澄清（逼近度连续分≠达标），后端裁决随 payload 下发
    score_note?: string;
  };
  // ── 锚点（推演前目标）收敛情况：核心锚点是否收敛、结论是什么 ──
  // 后端随报告落盘（goal_resolution）；未设置推演前目标时不下发。
  goal_resolution?: {
    goals?: string[];
    converged?: boolean;
    resolution?: string;
    converged_round?: number;
    checks?: number;
    last_gap?: string;
  };
  // ── P3/P4 反事实推演：分支点信息 + 差分分析（分析师视角，含正典基线） ──
  counterfactual?: {
    branch_title?: string;
    branch_chapter_index?: number | null;
    boundary_pos?: number | null;
    hypothesis?: string;
  };
  counterfactual_diff?: {
    degraded?: boolean;
    reason?: string;
    hypothesis?: string;
    branch_title?: string;
    branch_chapter_index?: number | null;
    canon_baseline_summary?: string;
    divergences?: Array<{ round: number | null; actor: string; action: string; canon_counterpart: string; impact: string }>;
    causal_chain?: Array<{ cause: string; effect: string; confidence: number; note: string }>;
    canon_events_affected?: Array<{ canon_event: string; outcome: string; reason: string; confidence: number }>;
    new_timeline?: string[];
    outcome_summary?: string;
    canon_fragments_count?: number;
  };
}

// ── P2/P3 书籍持久资产 ──

interface BookItem {
  book_id: string;
  title: string;
  status: string;          // pending | ingesting | ready | failed
  source_chars?: number;
  error?: string;
  created_at?: string;
}

interface BookChapter {
  index: number;
  title: string;
  number: number | null;
  start: number;
  end: number;
}

interface BookDetail extends BookItem {
  chapter_count?: number;
  chapters?: BookChapter[];
  has_source?: boolean;
}

interface TokenStats {
  total_prompt_tokens: number;
  total_completion_tokens: number;
  total_tokens: number;
  phases: Record<string, { prompt: number; completion: number; total: number }>;
  rounds: Record<string, { prompt: number; completion: number; total: number }>;
}

// ── P1b 集成推演（Ensemble）：同材料 N 次独立运行 + 共识/分布聚合 ──
// 后端 GET /ensemble/{id} 返回 job 快照；result 为 aggregate_ensemble 产出
// （runs 概览 / entities 统计 / consensus 共识），叙事模式或失败运行只进
// runs 概览不参与实体统计。

interface EnsembleRunSummary {
  run: number;
  quantified: boolean;
  winners: string[];
  eliminated: string[];
  not_met: string[];
  summary: string;
  conclusion: string;
}

interface EnsembleEntityStat {
  name: string;
  runs: number;
  win_score_mean: number;
  win_score_min: number;
  win_score_max: number;
  win_score_spread: number;
  success_rate: number;
  elimination_rate: number;
  stable_winner: boolean;
  stable_eliminated: boolean;
}

interface EnsembleConsensus {
  n_runs: number;
  stable_winners: string[];
  stable_eliminated: string[];
  high_variance: string[];
  headline?: string;
  note?: string;
}

interface EnsembleResult {
  runs: EnsembleRunSummary[];
  entities: EnsembleEntityStat[];
  consensus: EnsembleConsensus;
  session_ids?: string[];
  errors?: Array<{ run: number; session_id?: string; status: string; error: string }>;
  cancelled?: boolean;
}

interface EnsembleJob {
  id: string;
  status: string; // running | complete | failed | cancelled
  n_runs?: number;
  progress?: { current_run?: number; total_runs?: number; session_ids?: string[] } | null;
  result?: EnsembleResult | null;
  error?: string | null;
}

// ── Phase Labels ──

const PHASE_LABELS: Record<string, string> = {
  created: "已创建",
  ontology_running: "本体生成中...",
  graph_running: "图谱构建中...",
  agents_running: "智能体生成中...",
  simulating: "模拟推演中...",
  reporting: "报告生成中...",
  optimizing: "策略优化中...",
  complete: "已完成",
  failed: "失败",
  paused: "已暂停",
};
const RUNNING_SET = new Set(["ontology_running","graph_running","agents_running","simulating","reporting","optimizing"]);

const METRIC_LABELS: Record<string, string> = {
  strength: "军力", morale: "士气", supply: "补给", fatigue: "疲劳度", leadership: "领导力",
  market_share: "市场份额", cash_flow: "现金流", brand: "品牌", rnd: "研发",
  supply_chain: "供应链", support_rate: "支持率", economy: "经济", unity: "团结度",
  intl_relations: "国际关系", legislative_power: "立法权",
  population: "人口", resources: "资源", pollution: "污染", biodiversity: "生物多样性",
  stability: "稳定性", employment: "就业", infrastructure: "基础设施", finance: "财政",
  satisfaction: "满意度", tech_lead: "技术领先", chip_stock: "芯片储备",
  talent_pool: "人才池", patent_barrier: "专利壁垒", commercialization: "商业化",
  narrative_dominance: "舆情主导", public_trust: "公信力", polarization: "极化度",
  media_reach: "媒体触达",
};
const fmtMetric = (m: string) => METRIC_LABELS[m] || m;

const Toggle = ({ checked, onChange }: { checked: boolean; onChange: (v: boolean) => void }) => (
  <label style={{ display: "inline-flex", alignItems: "center", flexShrink: 0, cursor: "pointer" }}>
    <input type="checkbox" checked={checked} onChange={e => onChange(e.target.checked)}
      style={{ position: "absolute", opacity: 0, width: 0, height: 0 }} />
    <span style={{
      position: "relative", display: "inline-block", width: 36, height: 20,
      borderRadius: 10, background: checked ? "#22c55e" : "#475569",
      transition: "background 0.2s ease",
    }}>
      <span style={{
        position: "absolute", top: 2, left: checked ? 18 : 2,
        width: 16, height: 16, borderRadius: "50%", background: "#fff",
        transition: "left 0.2s ease", boxShadow: "0 1px 3px rgba(0,0,0,0.3)",
      }} />
    </span>
  </label>
);

// ── Main App ──

// 修复（第二轮审计 P1-4）：量化 prompt 硬性要求各维度段落以 "### 维度名"
// 开头，但旧版对报告正文用 pre-wrap 纯文本渲染——字面量 "### " 语法噪音
// 贯穿全文（用户看到报告的第一屏）。现按行拆分，标题渲染为样式化小标题。
// 不引入 markdown 依赖（保持打包体积，报告格式由 prompt 约定为受限子集）。
function renderReportBody(text: string) {
  const lines = String(text || "").split("\n");
  return (
    <div style={{ lineHeight: 2, color: "#e2e8f0" }}>
      {lines.map((line, i) => {
        const m = /^(#{1,4})\s+(.+)$/.exec(line);
        if (m) {
          return (
            <div key={i} style={{ fontWeight: 700, color: "#93c5fd", marginTop: 12, marginBottom: 2, fontSize: m[1].length <= 2 ? 15 : 14 }}>
              {m[2].trim()}
            </div>
          );
        }
        if (!line.trim()) return <div key={i}>&nbsp;</div>;
        return <div key={i} style={{ whiteSpace: "pre-wrap" }}>{line}</div>;
      })}
    </div>
  );
}

// ── P3/P4 反事实推演差分面板 ──
// 正典基线（T0 后原史）vs 反事实世界（推演结果）的对比展示：分歧点、
// 故事因果链（带置信度）、受影响原史事件、新时间线、结局判定。
// 降级时显示原因——分析师链路 best-effort，不阻断报告。

const IMPACT_STYLE: Record<string, { bg: string; fg: string; label: string }> = {
  high: { bg: "#7c2d12", fg: "#fdba74", label: "高影响" },
  medium: { bg: "#422006", fg: "#f59e0b", label: "中影响" },
  low: { bg: "#1e293b", fg: "#94a3b8", label: "低影响" },
};
const OUTCOME_LABEL: Record<string, { label: string; fg: string; bg: string }> = {
  unlikely_to_happen: { label: "大概率不会发生", fg: "#fca5a5", bg: "#450a0a" },
  different: { label: "走向改变", fg: "#fdba74", bg: "#422006" },
  unchanged: { label: "不受影响", fg: "#94a3b8", bg: "#1e293b" },
};

function CounterfactualPanel({ cf, diff }: {
  cf?: ReportData["counterfactual"];
  diff?: ReportData["counterfactual_diff"];
}) {
  const divs = diff?.divergences || [];
  const chain = diff?.causal_chain || [];
  const affected = diff?.canon_events_affected || [];
  const timeline = diff?.new_timeline || [];
  return (
    <div style={{ marginBottom: 18, background: "#0f172a", borderRadius: 8, padding: 14, borderLeft: "3px solid #c084fc" }}>
      <div style={{ fontSize: 14, fontWeight: 700, color: "#d8b4fe", marginBottom: 8, display: "flex", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
        🔀 反事实推演
        {(cf?.branch_title || diff?.branch_title) && (
          <span style={{ fontSize: 12, background: "#312e81", color: "#c4b5fd", borderRadius: 4, padding: "1px 8px", fontWeight: 400 }}>
            分支点：{cf?.branch_title || diff?.branch_title}
          </span>
        )}
      </div>
      {(cf?.hypothesis || diff?.hypothesis) && (
        <div style={{ fontSize: 13, color: "#e2e8f0", marginBottom: 8, lineHeight: 1.6 }}>
          假设：<span style={{ color: "#f0abfc" }}>{cf?.hypothesis || diff?.hypothesis}</span>
        </div>
      )}
      {diff?.degraded && (
        <div style={{ fontSize: 12, color: "#fbbf24", marginBottom: 8 }}>
          ⚠ 差分分析降级（报告其余部分不受影响）：{diff.reason || "分析器不可用"}
        </div>
      )}
      {diff?.outcome_summary && (
        <div style={{ fontSize: 13, marginBottom: 8 }}>
          {renderReportBody(diff.outcome_summary)}
        </div>
      )}
      {diff?.canon_baseline_summary && (
        <div style={{ fontSize: 12, color: "#94a3b8", marginBottom: 8, lineHeight: 1.6 }}>
          📜 正典基线（T0 之后原史本来会怎样）：{diff.canon_baseline_summary}
        </div>
      )}
      {divs.length > 0 && (
        <details open style={{ marginBottom: 8 }}>
          <summary style={{ fontSize: 13, fontWeight: 700, color: "#fb923c", cursor: "pointer", marginBottom: 6 }}>
            分歧点（{divs.length}）
          </summary>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {divs.map((d, i) => {
              const st = IMPACT_STYLE[d.impact] || IMPACT_STYLE.medium;
              return (
                <div key={i} style={{ background: "#111c33", borderRadius: 6, padding: "8px 12px", borderLeft: "2px solid #fb923c", fontSize: 12, lineHeight: 1.7 }}>
                  <div style={{ marginBottom: 2 }}>
                    {d.round != null && <span style={{ background: "#312e81", padding: "1px 6px", borderRadius: 4, fontSize: 11, marginRight: 6 }}>第{d.round}轮</span>}
                    {d.actor && <span style={{ color: "#93c5fd", marginRight: 6 }}>{d.actor}</span>}
                    <span style={{ background: st.bg, color: st.fg, padding: "1px 6px", borderRadius: 4, fontSize: 11 }}>{st.label}</span>
                  </div>
                  {d.action && <div style={{ color: "#e2e8f0" }}>反事实：{d.action}</div>}
                  {d.canon_counterpart && <div style={{ color: "#64748b" }}>原史：{d.canon_counterpart}</div>}
                </div>
              );
            })}
          </div>
        </details>
      )}
      {chain.length > 0 && (
        <details open style={{ marginBottom: 8 }}>
          <summary style={{ fontSize: 13, fontWeight: 700, color: "#f59e0b", cursor: "pointer", marginBottom: 6 }}>
            故事因果链（{chain.length} 条，置信度为因果证据强度）
          </summary>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {chain.map((c, i) => (
              <div key={i} style={{ background: "#111c33", borderRadius: 6, padding: "8px 12px", borderLeft: "2px solid #f59e0b", fontSize: 12, lineHeight: 1.7 }}>
                <div style={{ color: "#e2e8f0" }}>
                  <span style={{ color: "#fde68a" }}>{c.cause}</span>
                  <span style={{ color: "#64748b", margin: "0 6px" }}>→</span>
                  {c.effect}
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 3 }}>
                  <div style={{ flex: 1, maxWidth: 120, height: 4, background: "#1e293b", borderRadius: 2 }}>
                    <div style={{ width: `${Math.round((c.confidence ?? 0) * 100)}%`, height: "100%", background: "#f59e0b", borderRadius: 2 }} />
                  </div>
                  <span style={{ fontSize: 11, color: "#64748b" }}>置信度 {Math.round((c.confidence ?? 0) * 100)}%</span>
                  {c.note && <span style={{ fontSize: 11, color: "#64748b" }}>· {c.note}</span>}
                </div>
              </div>
            ))}
          </div>
        </details>
      )}
      {affected.length > 0 && (
        <details style={{ marginBottom: 8 }}>
          <summary style={{ fontSize: 13, fontWeight: 700, color: "#f87171", cursor: "pointer", marginBottom: 6 }}>
            受影响的原史事件（{affected.length}）
          </summary>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {affected.map((a, i) => {
              const st = OUTCOME_LABEL[a.outcome] || OUTCOME_LABEL.different;
              return (
                <div key={i} style={{ background: "#111c33", borderRadius: 6, padding: "8px 12px", borderLeft: "2px solid #ef4444", fontSize: 12, lineHeight: 1.7 }}>
                  <div style={{ marginBottom: 2 }}>
                    <span style={{ color: "#e2e8f0", marginRight: 8 }}>{a.canon_event}</span>
                    <span style={{ background: st.bg, color: st.fg, padding: "1px 6px", borderRadius: 4, fontSize: 11 }}>{st.label}</span>
                    <span style={{ fontSize: 11, color: "#64748b", marginLeft: 6 }}>置信度 {Math.round((a.confidence ?? 0) * 100)}%</span>
                  </div>
                  {a.reason && <div style={{ color: "#94a3b8" }}>{a.reason}</div>}
                </div>
              );
            })}
          </div>
        </details>
      )}
      {timeline.length > 0 && (
        <details style={{ marginBottom: 8 }}>
          <summary style={{ fontSize: 13, fontWeight: 700, color: "#4ade80", cursor: "pointer", marginBottom: 6 }}>
            反事实世界独有事件（{timeline.length}）
          </summary>
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            {timeline.map((t, i) => (
              <div key={i} style={{ fontSize: 12, color: "#e2e8f0", lineHeight: 1.7 }}>
                <span style={{ color: "#4ade80", marginRight: 6 }}>{i + 1}.</span>{t}
              </div>
            ))}
          </div>
        </details>
      )}
      {!!diff?.canon_fragments_count && (
        <div style={{ fontSize: 11, color: "#475569", marginTop: 4 }}>
          正典片段检索：{diff.canon_fragments_count} 块（分析师专属视角，推演智能体不可见）
        </div>
      )}
    </div>
  );
}

export default function App() {
  const [sessions, setSessions] = useState<SessionItem[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [title, setTitle] = useState("");
  const [sourceMaterial, setSourceMaterial] = useState("");
  const [graphData, setGraphData] = useState<GraphData | null>(null);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [report, setReport] = useState<ReportData | null>(null);
  const [timeline, setTimeline] = useState<TimelineData | null>(null);
  const [causal, setCausal] = useState<CausalData | null>(null);
  const [tokenData, setTokenData] = useState<TokenStats | null>(null);
  const [timelineView, setTimelineView] = useState<"timeline" | "causal">("timeline");
  const [mainTab, setMainTab] = useState<"graph" | "report" | "logs" | "timeline" | "optimize" | "token" | "dashboard">("graph");
  const [domain, setDomain] = useState("auto");
  // P2 快速模式（轻量推演档）：轮次≤5、智能体≤8、单动作，省 token
  const [quickMode, setQuickMode] = useState(false);
  // ── P2/P3/P4 反事实推演：书籍资产 + 分支点 + 反事实假设 ──
  const [showCf, setShowCf] = useState(false);
  const [books, setBooks] = useState<BookItem[]>([]);
  const [bookId, setBookId] = useState("");
  const [bookDetail, setBookDetail] = useState<BookDetail | null>(null);
  const [branchText, setBranchText] = useState("");          // 普通模式分支点（如"第八十二回"）
  const [branchChapterIdx, setBranchChapterIdx] = useState(""); // 书籍模式分支章（chapter_index）
  const [cfText, setCfText] = useState("");                  // 反事实假设
  const [bookUploading, setBookUploading] = useState(false);
  const bookFileRef = useRef<HTMLInputElement>(null);
  // ── P1b 集成推演：同材料 N 次独立运行 + 共识聚合 ──
  const [ensRuns, setEnsRuns] = useState(3);
  const [ensJob, setEnsJob] = useState<EnsembleJob | null>(null);
  const [ensStarting, setEnsStarting] = useState(false);
  const [showEnsResult, setShowEnsResult] = useState(false);
  const ensPollRef = useRef<number | null>(null);
  const [rounds, setRounds] = useState(10);
  const [roundMode, setRoundMode] = useState<"preset" | "custom">("preset");
  // 修复（第二轮审计 P2-17）：引擎设置里的"默认轮数"旧版是死配置——
  // rounds 硬编码初始 10，从不与设置同步，创建会话恒发显式 total_rounds，
  // 改设置零效果。现：用户未手动改过轮数时跟随 default_rounds。
  const [roundsTouched, setRoundsTouched] = useState(false);
  const [domains, setDomains] = useState<Array<{domain:string;name:string}>>([]);

  // ── 策略优化器 ──
  const [optEnabled, setOptEnabled] = useState(false);
  const [optIterations, setOptIterations] = useState(20);
  const [optObjective, setOptObjective] = useState("balanced");
  const [optMultiAction, setOptMultiAction] = useState(false);
  const [optMaxActions, setOptMaxActions] = useState(3);
  const [optWinCondition, setOptWinCondition] = useState("");
  const [optScenarios, setOptScenarios] = useState<Array<{ name: string; directive: string; entity_ref: string }>>([{ name: "方案 1", directive: "", entity_ref: "" }]);
  const [optRunning, setOptRunning] = useState(false);
  const [optProgress, setOptProgress] = useState<{ done: number; total: number; current: string; best_win: number } | null>(null);
  const [optReport, setOptReport] = useState<any>(null);
  const optPollRef = useRef<number | null>(null);
  const [selectedCausalNode, setSelectedCausalNode] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [creating, setCreating] = useState(false);
  const [uploading, setUploading] = useState(false);
  // 修复（第二轮审计 P2-16）：后端上传接口现显式返回 truncated 标志
  // （提取上限 1M / 注入上限 100k 字符），旧版静默截断让用户以为全文
  // 参与了推演。现以可见横幅告知。
  const [uploadNotice, setUploadNotice] = useState("");
  const [preGoal, setPreGoal] = useState("");
  const [interventionText, setInterventionText] = useState("");
  const [sending, setSending] = useState(false);
  const [ovAgent, setOvAgent] = useState<string | null>(null);
  const [ovAction, setOvAction] = useState("");
  const [ovIntensity, setOvIntensity] = useState(0.6);
  const [ovTarget, setOvTarget] = useState("");
  const [ovRounds, setOvRounds] = useState(1);
  const logsRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [trendSnapshots, setTrendSnapshots] = useState<Array<{round: number, entities: Array<{name:string, metrics:Record<string,number>, alive:boolean}>}>>([]);
  const graphRef = useRef<any>(null);
  const causalGraphRef = useRef<any>(null);
  const sseSidRef = useRef<string | null>(null);
  // 修复（F1）：持有当前活动的 EventSource，切换会话时可无条件关闭旧连接，
  // 杜绝"旧 es 泄漏 + 跨会话状态污染"。
  const esRef = useRef<EventSource | null>(null);
  // 修复（F2）：按日志 id 去重——服务端重连时会重推全量日志（catch-up），
  // 前端 append 不去重会导致日志爆炸。id 为 deduction_logs 自增主键，全局唯一。
  const seenLogIdsRef = useRef<Set<number>>(new Set());

  const zoomGraph = (rf: React.RefObject<any>, factor: number) => {
    const fg = rf.current; if (!fg) return;
    const pos = fg.cameraPosition();
    fg.cameraPosition({ x: pos.x * factor, y: pos.y * factor, z: pos.z * factor }, { x: 0, y: 0, z: 0 } as any, 300);
  };
  const resetGraph = (rf: React.RefObject<any>) => { rf.current?.zoomToFit(400, 50); };

  // ── Settings ──
  const [showSettings, setShowSettings] = useState(false);
  const [settingsTab, setSettingsTab] = useState<"llm" | "embed" | "engine">("llm");
  const [cfgLLMBase, setCfgLLMBase] = useState("");
  const [cfgLLMKey, setCfgLLMKey] = useState("");
  const [cfgLLMModel, setCfgLLMModel] = useState("");
  const [cfgLLMProvider, setCfgLLMProvider] = useState("");
  const [cfgLLMTemp, setCfgLLMTemp] = useState(0.3);
  const [cfgEmbedBase, setCfgEmbedBase] = useState("");
  const [cfgEmbedKey, setCfgEmbedKey] = useState("");
  const [cfgEmbedModel, setCfgEmbedModel] = useState("");
  const [cfgEmbedProvider, setCfgEmbedProvider] = useState("");
  const [cfgFetchingModels, setCfgFetchingModels] = useState(false);
  const [cfgLLMFetchedModels, setCfgLLMFetchedModels] = useState<string[]>([]);
  const [cfgLLMModelError, setCfgLLMModelError] = useState("");
  const [cfgEmbedFetchedModels, setCfgEmbedFetchedModels] = useState<string[]>([]);
  const [cfgEmbedModelError, setCfgEmbedModelError] = useState("");
  const [cfgSaving, setCfgSaving] = useState(false);
  const [cfgLLMTest, setCfgLLMTest] = useState<"" | "testing" | "ok" | "fail">("");
  const [cfgProviders, setCfgProviders] = useState<Array<{slug:string;name:string;default_llm_base_url:string;default_llm_model:string;default_embed_model:string;note:string}>>([]);

  // ── 引擎配置 ──
  const [cfgDefaultRounds, setCfgDefaultRounds] = useState(10);
  const [cfgMaxAgents, setCfgMaxAgents] = useState(10000);
  const [cfgCandidateCount, setCfgCandidateCount] = useState(3);
  const [cfgMaxConcurrent, setCfgMaxConcurrent] = useState(2);
  const [cfgRetrieveTopK, setCfgRetrieveTopK] = useState(5);
  const [cfgSimilarity, setCfgSimilarity] = useState(0.4);
  const [cfgRecallBoost, setCfgRecallBoost] = useState(true);
   const [cfgEventHybrid, setCfgEventHybrid] = useState(true);
   const [cfgRetryPasses, setCfgRetryPasses] = useState(3);
   const [cfgFailThreshold, setCfgFailThreshold] = useState(0.75);
   const [cfgChunkSize, setCfgChunkSize] = useState(6000);

  // ── 模型类型甄别：嵌入模型关键词 ──
  const EMBED_MODEL_KW = ["embed", "embedding", "bge", "e5", "gte", "stella", "nomic", "jina"];

  const fetchConfig = useCallback(async (): Promise<boolean> => {
    try {
      const [lr, er, pr, eng] = await Promise.all([
        fetch(`${API_BASE}/config/llm`).then(r => r.ok ? r.json() : null),
        fetch(`${API_BASE}/config/embedding`).then(r => r.ok ? r.json() : null),
        fetch(`${API_BASE}/config/providers`).then(r => r.ok ? r.json() : null),
        fetch(`${API_BASE}/config/engine`).then(r => r.ok ? r.json() : null),
      ]);
      if (lr) { setCfgLLMBase(lr.llm_base_url || ""); setCfgLLMKey(lr.llm_api_key || ""); setCfgLLMModel(lr.llm_model || ""); setCfgLLMProvider(lr.provider_slug || ""); setCfgLLMTemp(lr.llm_temperature ?? 0.3); }
      if (er) { setCfgEmbedBase(er.embedding_api_base || ""); setCfgEmbedKey(er.embedding_api_key || ""); setCfgEmbedModel(er.embedding_model_name || ""); setCfgEmbedProvider(er.provider_slug || ""); }
      if (pr) { setCfgProviders(pr.providers || []); }
      if (eng) {
        setCfgDefaultRounds(eng.default_rounds ?? 10); setCfgMaxAgents(eng.max_agents ?? 10000);
        setCfgCandidateCount(eng.candidate_count ?? 3); setCfgMaxConcurrent(eng.max_concurrent ?? 2);
        setCfgRetrieveTopK(eng.retrieve_top_k ?? 5); setCfgSimilarity(eng.similarity_threshold ?? 0.4);
        setCfgRecallBoost(eng.recall_rel_boost ?? true);
        setCfgEventHybrid(eng.event_hybrid ?? true);
        setCfgRetryPasses(eng.retry_passes ?? 3); setCfgFailThreshold(eng.sim_fail_threshold ?? 0.75);
        setCfgChunkSize(eng.chunk_size ?? 6000);
      }
      return !!(pr && (pr.providers || []).length);
    } catch { return false; }
  }, []);

  // 后端 exe 由 Tauri 启动需数秒就绪，挂载时轮询重试直到服务商加载成功。
  // 修复（F3）：重试耗尽后不再静默放弃——显示可见横幅（含诊断日志路径 +
  // 手动重试），避免"白屏无会话却无任何提示"的排查黑洞。
  const [backendDown, setBackendDown] = useState(false);
  const [pollNonce, setPollNonce] = useState(0);
  useEffect(() => {
    let cancelled = false;
    let attempts = 0;
    setBackendDown(false);
    const tick = async () => {
      if (cancelled) return;
      const ok = await fetchConfig();
      attempts += 1;
      if (ok) { setBackendDown(false); return; }
      if (attempts < 20 && !cancelled) setTimeout(tick, 1500);
      else if (!cancelled) setBackendDown(true);
    };
    tick();
    return () => { cancelled = true; };
  }, [fetchConfig, pollNonce]);

  // 修复（P2-17）：引擎设置"默认轮数"生效——用户未手动改过轮数时跟随设置值
  useEffect(() => {
    if (!roundsTouched && cfgDefaultRounds >= 1 && cfgDefaultRounds <= 100) {
      setRounds(cfgDefaultRounds);
    }
  }, [cfgDefaultRounds, roundsTouched]);

  // 动态加载规则包领域列表（内置 + 自定义），解耦前端硬编码
  useEffect(() => { fetchDomains(); }, []);

  // ── P2 书籍资产：列表拉取（冷启动重试）+ 摄入中自动轮询 + 详情章节 ──
  const fetchBooks = useCallback(async () => {
    for (let attempt = 0; attempt < 6; attempt++) {
      try {
        const r = await fetch(`${API_BASE}/books`);
        if (r.ok) { setBooks(await r.json()); return; }
      } catch { /* 后端未就绪，重试 */ }
      await new Promise(res => setTimeout(res, 800));
    }
  }, []);
  useEffect(() => { fetchBooks(); }, [fetchBooks]);
  // 有书籍处于 pending/ingesting 时轮询刷新（上传后等待摄入完成即可选择）
  useEffect(() => {
    if (!books.some(b => b.status === "pending" || b.status === "ingesting")) return;
    const t = setInterval(fetchBooks, 4000);
    return () => clearInterval(t);
  }, [books, fetchBooks]);
  // 选中书籍 → 拉详情（章节列表 = 分支点选择器数据源）
  useEffect(() => {
    if (!bookId) { setBookDetail(null); return; }
    let cancelled = false;
    fetch(`${API_BASE}/book/${bookId}`)
      .then(r => (r.ok ? r.json() : null))
      .then(d => { if (!cancelled) setBookDetail(d); })
      .catch(() => { if (!cancelled) setBookDetail(null); });
    return () => { cancelled = true; };
  }, [bookId]);

  const handleBookUpload = useCallback(async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBookUploading(true);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const r = await fetch(`${API_BASE}/book/upload`, { method: "POST", body: fd });
      if (!r.ok) {
        let detail = await r.text().catch(() => "");
        try { detail = JSON.parse(detail).detail || detail; } catch { /* 非 JSON 原样展示 */ }
        throw new Error(detail || `HTTP ${r.status}`);
      }
      await fetchBooks();
    } catch (err: any) {
      alert("书籍上传失败: " + (err.message || "未知错误"));
    }
    setBookUploading(false);
    e.target.value = "";
  }, [fetchBooks]);

  const fetchModels = useCallback(async () => {
    const base = settingsTab === "llm" ? cfgLLMBase : cfgEmbedBase;
    const key = settingsTab === "llm" ? cfgLLMKey : cfgEmbedKey;
    if (!base) return;
    setCfgFetchingModels(true);
    if (settingsTab === "llm") { setCfgLLMModelError(""); setCfgLLMFetchedModels([]); }
    else { setCfgEmbedModelError(""); setCfgEmbedFetchedModels([]); }
    try {
      const r = await fetch(`${API_BASE}/config/list-models`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_type: "openai", base_url: base, api_key: key }),
      });
      const data = await r.json();
      const all: string[] = data.models || [];
      if (data.error) {
        if (settingsTab === "llm") setCfgLLMModelError(data.error);
        else setCfgEmbedModelError(data.error);
      } else if (settingsTab === "llm") {
        // LLM tab: 过滤掉嵌入模型
        const filtered = all.filter(m => !EMBED_MODEL_KW.some(k => m.toLowerCase().includes(k)));
        setCfgLLMFetchedModels(filtered);
        if (filtered.length === 0) setCfgLLMModelError("未检测到对话模型（已过滤嵌入模型），请检查模型列表");
      } else {
        // Embedding tab: 仅保留嵌入模型，若全过滤则留全部
        const filtered = all.filter(m => EMBED_MODEL_KW.some(k => m.toLowerCase().includes(k)));
        setCfgEmbedFetchedModels(filtered.length > 0 ? filtered : all);
      }
    } catch (e: any) {
      if (settingsTab === "llm") setCfgLLMModelError(e.message || "Failed");
      else setCfgEmbedModelError(e.message || "Failed");
    }
    setCfgFetchingModels(false);
  }, [settingsTab, cfgLLMBase, cfgLLMKey, cfgEmbedBase, cfgEmbedKey]);

  const testLLM = useCallback(async () => {
    setCfgLLMTest("testing");
    try {
      const r = await fetch(`${API_BASE}/config/test-connection`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_type: "openai", base_url: cfgLLMBase, api_key: cfgLLMKey }),
      });
      const data = await r.json();
      setCfgLLMTest(data.ok ? "ok" : "fail");
    } catch { setCfgLLMTest("fail"); }
  }, [cfgLLMBase, cfgLLMKey]);

  const saveConfig = useCallback(async () => {
    setCfgSaving(true);
    try {
      // 修复（P2 r.ok 群）：旧版三个 POST 均不检查响应状态，保存失败（4xx/5xx）
      // 仍会关闭设置窗并静默回显旧值，用户误以为已保存。现逐项校验并上报。
      const r1 = await fetch(`${API_BASE}/config/llm`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ llm_base_url: cfgLLMBase, llm_api_key: cfgLLMKey, llm_model: cfgLLMModel, provider_slug: cfgLLMProvider, llm_temperature: cfgLLMTemp }),
      });
      if (!r1.ok) throw new Error(`LLM 配置保存失败 (${r1.status}): ${(await r1.text()).slice(0, 200)}`);
      const r2 = await fetch(`${API_BASE}/config/embedding`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ embedding_api_base: cfgEmbedBase, embedding_api_key: cfgEmbedKey, embedding_model_name: cfgEmbedModel, provider_slug: cfgEmbedProvider }),
      });
      if (!r2.ok) throw new Error(`嵌入配置保存失败 (${r2.status}): ${(await r2.text()).slice(0, 200)}`);
      const r3 = await fetch(`${API_BASE}/config/engine`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          default_rounds: cfgDefaultRounds, max_agents: cfgMaxAgents, candidate_count: cfgCandidateCount,
          llm_temperature: cfgLLMTemp, max_concurrent: cfgMaxConcurrent,
          retrieve_top_k: cfgRetrieveTopK, similarity_threshold: cfgSimilarity,
          recall_rel_boost: cfgRecallBoost, event_hybrid: cfgEventHybrid,
          retry_passes: cfgRetryPasses, sim_fail_threshold: cfgFailThreshold,
          chunk_size: cfgChunkSize,
        }),
      });
      if (!r3.ok) throw new Error(`引擎配置保存失败 (${r3.status}): ${(await r3.text()).slice(0, 200)}`);
      await fetchConfig();
      setShowSettings(false);
    } catch (e: any) {
      alert("配置保存失败: " + (e.message || "未知错误"));
    }
    setCfgSaving(false);
  }, [cfgLLMBase, cfgLLMKey, cfgLLMModel, cfgLLMProvider, cfgLLMTemp, cfgEmbedBase, cfgEmbedKey, cfgEmbedModel, cfgEmbedProvider,
      cfgDefaultRounds, cfgMaxAgents, cfgCandidateCount, cfgMaxConcurrent, cfgRetrieveTopK, cfgSimilarity,
      cfgRecallBoost, cfgEventHybrid,
      cfgRetryPasses, cfgFailThreshold, cfgChunkSize, fetchConfig]);

  const fetchSessions = useCallback(async (): Promise<boolean> => {
    try {
      const r = await fetch(`${API_BASE}/sessions`);
      if (r.ok) { setSessions(await r.json()); return true; }
      return false;
    } catch { return false; }
  }, []);

  // 冷启动时后端可能尚未就绪，轮询重试直到会话列表加载成功。
  // 修复（第二轮审计 P2-9）：依赖加入 pollNonce——后端恢复横幅的"手动
  // 重试"按钮只触发配置轮询重启，会话列表轮询早已耗尽 20 次退出，
  // 用户点重试后会话列表仍空白。现同步重启。
  useEffect(() => {
    let cancelled = false;
    let attempts = 0;
    const tick = async () => {
      if (cancelled) return;
      const ok = await fetchSessions();
      attempts += 1;
      if (!ok && attempts < 20 && !cancelled) setTimeout(tick, 1500);
    };
    tick();
    return () => { cancelled = true; };
  }, [fetchSessions, pollNonce]);

  const fetchGraph = useCallback(async (sessionId: string) => {
    try {
      const r = await fetch(`${API_BASE}/session/${sessionId}/graph`);
      // 修复（第二轮审计 P2-6）：失败路径显式清空——旧版仅在 r.ok 时
      // setState，后端 500 时界面保留上一会话的图谱（用户无法察觉的数据错位）
      if (r.ok) setGraphData(await r.json());
      else setGraphData(null);
    } catch { setGraphData(null); }
  }, []);

  const fetchTimeline = useCallback(async (sessionId: string) => {
    try {
      const r = await fetch(`${API_BASE}/session/${sessionId}/timeline`);
      if (r.ok) setTimeline(await r.json());
      else setTimeline(null);
    } catch { setTimeline(null); }
  }, []);

  const fetchCausal = useCallback(async (sessionId: string) => {
    try {
      const r = await fetch(`${API_BASE}/session/${sessionId}/causal`);
      if (r.ok) setCausal(await r.json());
      else setCausal(null);
    } catch { setCausal(null); }
  }, []);

  const fetchTokens = useCallback(async (sessionId: string) => {
    try {
      const r = await fetch(`${API_BASE}/session/${sessionId}/tokens`);
      if (r.ok) {
        const d = await r.json();
        setTokenData(d.stats && Object.keys(d.stats).length > 0 ? d.stats : null);
      }
    } catch (e: any) { console.error("Token fetch failed:", e.message); }
  }, []);

  const fetchDomains = useCallback(async () => {
    // 冷启动重试：后端(FastAPI)就绪前前端已挂载，首次 /domains 可能失败。
    // 最多重试 10 次、每次间隔 500ms，就绪后即成功；失败记 console.error 便于诊断。
    const maxRetries = 10;
    for (let attempt = 0; attempt < maxRetries; attempt++) {
      try {
        const r = await fetch(`${API_BASE}/domains`);
        if (r.ok) {
          setDomains((await r.json()).domains || []);
          return;
        }
        console.error("fetchDomains failed:", r.status, r.statusText);
      } catch (e: any) {
        console.error("fetchDomains failed:", e?.message);
      }
      await new Promise(res => setTimeout(res, 500));
    }
  }, []);

  // 运行前把多动作设置写入会话 config_json（普通推演与优化器统一读取）
  const persistSettings = useCallback(async (sessionId: string) => {
    try {
      await fetch(`${API_BASE}/session/${sessionId}/settings`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enable_multi_action: optMultiAction, max_actions: optMaxActions }),
      });
    } catch { /* ignore */ }
  }, [optMultiAction, optMaxActions]);

  const fetchLogs = useCallback(async (sessionId: string) => {
    try {
      const r = await fetch(`${API_BASE}/session/${sessionId}/logs?limit=0`);
      if (r.ok) setLogs(await r.json());
    } catch { /* ignore */ }
  }, []);

  const fetchReport = useCallback(async (sessionId: string) => {
    try {
      const r = await fetch(`${API_BASE}/session/${sessionId}/report`);
      if (r.ok) {
        const d = await r.json();
        const rep = d.report || null;
        setReport(rep && Object.keys(rep).length ? rep : null);
      } else setReport(null);
    } catch { setReport(null); }
  }, []);

  const selectSession = useCallback((id: string) => {
    setSelectedId(id);
    setMainTab("graph");
    // 修复（第二轮审计 P2-6）：切换会话必须清理会话级状态——旧版不清
    // snapshot/trendSnapshots/optReport，切到会话 B 后"态势"tab 仍渲染
    // 会话 A 的轮次快照与趋势曲线（轮号/实体名均属 A），数据错位不可察觉。
    setSnapshot(null);
    setTrendSnapshots([]);
    setOptReport(null);
    setOptProgress(null);
    setOptRunning(false);
    setLogs([]);
    fetchGraph(id);
    fetchLogs(id);
    fetchReport(id);
    fetchTimeline(id);
    fetchCausal(id);
    fetchTokens(id);
  }, [fetchGraph, fetchLogs, fetchReport, fetchTimeline, fetchCausal]);

  const handleCreate = useCallback(async () => {
    // 书籍模式：引用持久资产，种子材料可为空（突破内联 100k 上限）
    if (!title.trim()) return;
    if (!bookId && !sourceMaterial.trim()) return;
    setCreating(true);
    try {
      const cfg: Record<string, unknown> = { domain, total_rounds: rounds, quick_mode: quickMode };
      // P3/P4 反事实推演：分支点 + 假设（后端 config 自由格式，未配置=普通推演）
      if (showCf) {
        if (bookId) {
          if (branchChapterIdx !== "") cfg.branch_point = { chapter_index: parseInt(branchChapterIdx) };
        } else if (branchText.trim()) {
          cfg.branch_point = branchText.trim();   // 字符串形态，后端 resolve_branch_point 匹配
        }
        if (cfText.trim()) cfg.counterfactual = cfText.trim();
      }
      const r = await fetch(`${API_BASE}/session`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title,
          source_material: bookId ? "" : sourceMaterial,
          config: cfg,
          book_id: bookId,
        }),
      });
      // 修复（第二轮审计 P2-18）：旧版仅 if(r.ok)，创建失败（400/500）
      // 时按钮闪一下即恢复，无会话产生、无任何提示。
      if (!r.ok) {
        let detail = await r.text().catch(() => "");
        try { detail = JSON.parse(detail).detail || detail; } catch { /* 非 JSON 原样展示 */ }
        throw new Error(detail || `HTTP ${r.status}`);
      }
      const data = await r.json();
      setSelectedId(data.id);
      setSessions(prev => [{ id: data.id, title: data.title, status: data.status, phase: "", entity_count: 0, relation_count: 0, agent_count: 0, current_round: 0, total_rounds: rounds, created_at: data.created_at }, ...prev]);
      // 修复（第二轮审计 P1-2）：用户在创建页填写的"推演前愿景/目标"
      // 旧版被静默丢弃（sendPreGoal 全文件无调用点，pre_goals 机制不可达，
      // 优化器"回退会话 pre_goals"链路永远走不到）。现随创建串行提交。
      if (preGoal.trim()) {
        try {
          await fetch(`${API_BASE}/session/${data.id}/pre-goal`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ content: preGoal.trim() }),
          });
          setPreGoal("");
        } catch { /* 愿景提交失败不阻塞会话创建 */ }
      }
    } catch (err: any) {
      alert("创建会话失败: " + (err.message || "未知错误"));
    }
    setCreating(false);
  }, [title, sourceMaterial, domain, rounds, preGoal, quickMode,
      bookId, showCf, branchText, branchChapterIdx, cfText]);

  const handleFileUpload = useCallback(async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const ext = file.name.split(".").pop()?.toLowerCase();
    const allowed = ["txt","md","json","pdf","docx","py","js","ts","rs","go","java","c","cpp","h","csv","log","yaml","yml"];
    if (!ext || !allowed.includes(ext)) {
      e.target.value = "";
      return;
    }
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const r = await fetch(`${API_BASE}/upload`, { method: "POST", body: fd });
      if (!r.ok) {
        let detail = await r.text().catch(() => "");
        try { detail = JSON.parse(detail).detail || detail; } catch { /* 非 JSON 原样展示 */ }
        throw new Error(detail || `HTTP ${r.status}`);
      }
      const data = await r.json();
      setSourceMaterial(data.text_content);
      // 修复（P2-16）：截断显式上报
      if (data.truncated) {
        const orig = Number(data.original_size) || 0;
        setUploadNotice(`⚠ 文档内容过长（原文约 ${orig.toLocaleString()} 字符），仅前 10 万字符参与推演，后续内容不会被分析。`);
      } else {
        setUploadNotice("");
      }
      const titleHint = file.name.replace(/\.[^.]+$/, "").slice(0, 40);
      if (!title.trim()) setTitle(titleHint);
    } catch (err: any) {
      alert("文件上传失败: " + (err.message || "未知错误"));
    }
    setUploading(false);
    e.target.value = "";
  }, [title]);

  const handleStart = useCallback(async () => {
    if (!selectedId) return;
    setLoading(true);
    setLogs([]);
    try {
      await persistSettings(selectedId);
      const r = await fetch(`${API_BASE}/session/${selectedId}/start`, { method: "POST" });
      if (!r.ok) throw new Error(await r.text());
      await fetchSessions();
    } catch (e: any) {
      alert("推演启动失败: " + (e.message || "未知错误"));
    }
    setLoading(false);
  }, [selectedId, fetchSessions, persistSettings]);

  const handleCancel = useCallback(async () => {
    if (!selectedId) return;
    setLoading(true);
    try {
      const r = await fetch(`${API_BASE}/session/${selectedId}/pause`, { method: "POST" });
      if (!r.ok) throw new Error(await r.text());
    } catch (e: any) {
      alert("停止推演失败: " + (e.message || "未知错误"));
    }
    setLoading(false);
    await fetchSessions();
  }, [selectedId, fetchSessions]);

  const handleResume = useCallback(async () => {
    if (!selectedId) return;
    setLoading(true);
    setLogs([]);
    try {
      await persistSettings(selectedId);
      const r = await fetch(`${API_BASE}/session/${selectedId}/resume`, { method: "POST" });
      if (!r.ok) throw new Error(await r.text());
      setLoading(false);
      await fetchSessions();
    } catch (e: any) {
      setLoading(false);
      alert("继续推演失败: " + (e.message || "未知错误"));
    }
    setLoading(false);
  }, [selectedId, fetchSessions, persistSettings]);

  const handleDelete = useCallback(async (id: string, e?: React.MouseEvent) => {
    e?.stopPropagation();
    if (!window.confirm("确定删除该推演记录？将同时清除图谱、向量库与会话数据，且不可恢复。")) return;
    try {
      const r = await fetch(`${API_BASE}/session/${id}`, { method: "DELETE" });
      // 修复（第二轮审计 P2-7）：错误体是 JSON（{"detail": "..."}），旧版把
      // 原始 JSON 串整个弹给用户。现解析 detail 字段。
      if (!r.ok) {
        let detail = await r.text().catch(() => "");
        try { detail = JSON.parse(detail).detail || detail; } catch { /* 非 JSON 原样展示 */ }
        throw new Error(detail || `HTTP ${r.status}`);
      }
      // 修复（P2-6/P2-7）：删除当前会话时同步清理会话级状态（含优化器
      // 结果/进度与态势快照），避免切走后残留已删会话的数据。
      if (selectedId === id) {
        setSelectedId(null); setGraphData(null); setLogs([]); setReport(null);
        setTimeline(null); setCausal(null); setSnapshot(null); setTrendSnapshots([]);
        setOptReport(null); setOptProgress(null); setOptRunning(false);
      }
      fetchSessions();
    } catch (err: any) {
      alert("删除失败: " + (err.message || "未知错误"));
    }
  }, [selectedId, fetchSessions]);

  // ── P1b 集成推演：发起 / 取消 / 轮询 ──
  // 轮询与优化器同模式（setInterval + ref 清理）；每 tick 顺带刷新会话
  // 列表，让子会话（ensemble 每次运行创建的独立会话）实时出现在左侧列表。
  const pollEnsemble = useCallback((id: string) => {
    if (ensPollRef.current) window.clearInterval(ensPollRef.current);
    ensPollRef.current = window.setInterval(async () => {
      try {
        const r = await fetch(`${API_BASE}/ensemble/${id}`);
        if (!r.ok) return;
        const job: EnsembleJob = await r.json();
        setEnsJob(job);
        fetchSessions();
        if (job.status !== "running" && ensPollRef.current) {
          window.clearInterval(ensPollRef.current);
          ensPollRef.current = null;
        }
      } catch { /* 后端瞬时不可达，留给下一 tick */ }
    }, 5000);
  }, [fetchSessions]);

  const handleEnsemble = useCallback(async () => {
    if (!sourceMaterial.trim()) {
      alert("请先填写种子材料（集成推演对同一材料跑多次独立推演）");
      return;
    }
    setEnsStarting(true);
    try {
      const r = await fetch(`${API_BASE}/ensemble`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: title.trim() || "集成推演",
          source_material: sourceMaterial,
          config: {
            domain, total_rounds: rounds, quick_mode: quickMode,
            // 锚点继承：创建页设置的推演前目标（核心锚点）必须带入集成
            // 推演的每次运行——否则 N 次运行全部无锚点，"集成"沦为无
            // 方向即兴表演的重复（旧版静默丢弃用户设置）。
            pre_goals: preGoal.trim() ? [preGoal.trim()] : [],
          },
          n_runs: ensRuns,
        }),
      });
      if (!r.ok) {
        let detail = await r.text().catch(() => "");
        try { detail = JSON.parse(detail).detail || detail; } catch { /* 非 JSON 原样展示 */ }
        throw new Error(detail || `HTTP ${r.status}`);
      }
      const data = await r.json();
      setEnsJob({
        id: data.ensemble_id, status: "running", n_runs: data.n_runs,
        progress: { current_run: 0, total_runs: data.n_runs }, result: null,
      });
      setShowEnsResult(false);
      pollEnsemble(data.ensemble_id);
    } catch (err: any) {
      alert("发起集成推演失败: " + (err.message || "未知错误"));
    }
    setEnsStarting(false);
  }, [sourceMaterial, title, domain, rounds, quickMode, ensRuns, pollEnsemble, preGoal]);

  const handleEnsembleCancel = useCallback(async () => {
    if (!ensJob || ensJob.status !== "running") return;
    try { await fetch(`${API_BASE}/ensemble/${ensJob.id}/cancel`, { method: "POST" }); } catch { /* ignore */ }
  }, [ensJob]);

  // 组件卸载时清理集成轮询 interval（与优化器轮询同模式）
  useEffect(() => () => {
    if (ensPollRef.current) { window.clearInterval(ensPollRef.current); ensPollRef.current = null; }
  }, []);

  // ── 策略优化器函数 ──
  const addScenario = useCallback(() => {
    setOptScenarios(prev => [...prev, { name: `方案 ${prev.length + 1}`, directive: "", entity_ref: "" }]);
  }, []);
  const removeScenario = useCallback((idx: number) => {
    setOptScenarios(prev => prev.length <= 1 ? prev : prev.filter((_, i) => i !== idx));
  }, []);
  const updateScenario = useCallback((idx: number, field: "name" | "directive" | "entity_ref", val: string) => {
    setOptScenarios(prev => prev.map((s, i) => i === idx ? { ...s, [field]: val } : s));
  }, []);

  const pollOptimize = useCallback((id: string) => {
    if (optPollRef.current) window.clearInterval(optPollRef.current);
    optPollRef.current = window.setInterval(async () => {
      // 修复（第二轮审计 P2-10）：用户已切换到其它会话——停止以旧
      // session_id 轮询（旧版 interval 继续跑，完成时把旧会话日志灌进
      // 当前日志面板）。切回优化中的会话时由下方恢复 effect 重启轮询。
      if (selectedIdRef.current !== id) {
        if (optPollRef.current) { window.clearInterval(optPollRef.current); optPollRef.current = null; }
        return;
      }
      try {
        const r = await fetch(`${API_BASE}/session/${id}/optimize/result`);
        if (!r.ok) return;
        const d = await r.json();
        setOptProgress(d.progress || null);
        if (d.report && Object.keys(d.report).length) setOptReport(d.report);
        if (!d.running) {
          if (optPollRef.current) { window.clearInterval(optPollRef.current); optPollRef.current = null; }
          setOptRunning(false);
          fetchSessions();
          fetchLogs(id);
        }
      } catch { /* ignore */ }
    }, 2000);
  }, [fetchSessions, fetchLogs]);

  // selectedId 同步 ref：供 pollOptimize 等回调感知"当前会话已切换"
  const selectedIdRef = useRef<string | null>(null);
  useEffect(() => { selectedIdRef.current = selectedId; }, [selectedId]);

  // 修复（P2-10）：组件卸载时清理优化轮询 interval
  useEffect(() => () => {
    if (optPollRef.current) { window.clearInterval(optPollRef.current); optPollRef.current = null; }
  }, []);

  // 修复（P2-10）：切回正在优化的会话时恢复轮询（配合切走即清理）。
  // 切换会话时一次性查询后端该会话是否仍有优化任务在跑（含页面刷新后
  // 恢复的场景），有则重置进度显示并重启轮询。
  useEffect(() => {
    if (!selectedId) return;
    let cancelled = false;
    (async () => {
      try {
        const r = await fetch(`${API_BASE}/session/${selectedId}/optimize/result`);
        if (cancelled || !r.ok) return;
        const d = await r.json();
        if (cancelled || selectedIdRef.current !== selectedId) return;
        if (d.running) {
          setOptProgress(d.progress || null);
          if (d.report && Object.keys(d.report).length) setOptReport(d.report);
          setOptRunning(true);
          pollOptimize(selectedId);
        }
      } catch { /* ignore */ }
    })();
    return () => { cancelled = true; };
  }, [selectedId, pollOptimize]);

  const startOptimize = useCallback(async () => {
    if (!selectedId) return;
    const scenarios = optScenarios.filter(s => s.directive.trim()).map(s => ({
      name: s.name, directive: s.directive,
      win_target: s.entity_ref.trim() ? { entity_ref: s.entity_ref.trim() } : undefined,
    }));
    if (scenarios.length === 0) { alert("请至少填写一个方案的策略指令"); return; }
    if (!optWinCondition.trim() && !window.confirm("未填写胜利条件，将尝试使用会话的推演前目标(pre-goal)。是否继续？")) return;
    setOptRunning(true); setOptReport(null); setOptProgress(null); setMainTab("optimize"); setLogs([]);
    try {
      await persistSettings(selectedId);
      const r = await fetch(`${API_BASE}/session/${selectedId}/optimize`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scenarios, win_condition: optWinCondition, iterations: optIterations, objective: optObjective }),
      });
      if (!r.ok) throw new Error(await r.text());
      pollOptimize(selectedId);
    } catch (e: any) {
      setOptRunning(false);
      alert("优化启动失败: " + (e.message || "未知错误"));
    }
  }, [selectedId, optScenarios, optWinCondition, optIterations, optObjective, persistSettings, pollOptimize]);

  const cancelOptimize = useCallback(async () => {
    if (!selectedId) return;
    try { await fetch(`${API_BASE}/session/${selectedId}/optimize/cancel`, { method: "POST" }); } catch { /* ignore */ }
  }, [selectedId]);

  // 修复（第二轮审计 P1-2）：sendPreGoal 旧版全文件无调用点（死代码），
  // 创建页填写的"推演前愿景/目标"被静默丢弃。现已在 handleCreate 中
  // 随会话创建串行提交（见 handleCreate），此函数移除。

  const sendIntervention = useCallback(async () => {
    if (!selectedId || !interventionText.trim()) return;
    setSending(true);
    try {
      await fetch(`${API_BASE}/session/${selectedId}/intervene`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: interventionText, scope: "during" }),
      });
      setInterventionText("");
      await fetchLogs(selectedId);
    } catch (err: any) {
      alert("干预发送失败: " + (err.message || "未知错误"));
    }
    setSending(false);
  }, [selectedId, interventionText, fetchLogs]);

  const submitFsmOverride = useCallback(async (agent: string) => {
    if (!selectedId || !agent || !ovAction.trim()) { alert("请填写强制动作"); return; }
    try {
      const r = await fetch(`${API_BASE}/session/${selectedId}/fsm-override`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ agent, action_type: ovAction.trim(), intensity: ovIntensity, target: ovTarget.trim(), rounds: ovRounds }),
      });
      if (r.ok) { setOvAgent(null); setOvAction(""); setOvTarget(""); await fetchLogs(selectedId); }
      else alert("强制失败: " + (await r.text()));
    } catch (err: any) {
      alert("强制发送失败: " + (err.message || "未知错误"));
    }
  }, [selectedId, ovAction, ovIntensity, ovTarget, ovRounds, fetchLogs]);

  // SSE auto-refresh logs, graph, timeline during ALL running phases
  // 修复（F1/F2）：
  //  - esRef 持有活动连接，切换会话无条件关闭旧 es（修 F1：泄漏 + 跨会话污染 + 双连接）
  //  - 日志按 id 去重（修 F2：服务端重连重推全量日志导致的日志爆炸）
  //  - 依赖 selectedStatus 而非整个 sessions（避免每次 sessions 更新都重跑 effect 闪断连接）
  //  - onmessage 用 isCurrent() 校验，丢弃旧连接的残留消息
  //  - onerror 有限退避重连，仅当会话仍运行且仍被选中时才重连
  const selectedStatus = sessions.find(s => s.id === selectedId)?.status;
  useEffect(() => {
    // 复用模块级 RUNNING_SET（内容与旧内联列表一致，避免两处漂移）
    const shouldRun = !!selectedId && !!selectedStatus && RUNNING_SET.has(selectedStatus);

    // 目标会话不再运行（或已删除/未选中）→ 关闭连接
    if (!shouldRun) {
      if (esRef.current) { esRef.current.close(); esRef.current = null; }
      sseSidRef.current = null;
      return;
    }

    // 已连接此会话 → 保持存活（重渲染不重连，避免日志重推）
    if (sseSidRef.current === selectedId && esRef.current) return;

    // 切换会话或新连接 → 先无条件关闭旧连接（修 F1）
    if (esRef.current) { esRef.current.close(); esRef.current = null; }
    seenLogIdsRef.current = new Set();   // 切换会话重置去重集
    sseSidRef.current = selectedId;
    const es = new EventSource(`${API_BASE}/session/${selectedId}/stream`);
    esRef.current = es;

    // 校验：仅当本 es 仍是该会话的活动连接时才处理消息（防跨会话污染）
    const isCurrent = () => sseSidRef.current === selectedId && esRef.current === es;

    es.onmessage = (ev: MessageEvent) => {
      if (!isCurrent()) return;
      if (ev.data === "[DONE]") {
        es.close();
        if (esRef.current === es) esRef.current = null;
        if (sseSidRef.current === selectedId) sseSidRef.current = null;
        fetchSessions(); fetchGraph(selectedId); fetchReport(selectedId); fetchTimeline(selectedId); fetchCausal(selectedId); fetchTokens(selectedId);
        return;
      }
      try {
        const d = JSON.parse(ev.data);
        if (d.type === "round") {
          if (d.snapshot) {
            setSnapshot(d.snapshot);
            if (d.snapshot.entities && d.round) {
              setTrendSnapshots(prev => {
                const filtered = prev.filter(s => s.round !== d.round);
                return [...filtered, {round: d.round, entities: d.snapshot.entities}].sort((a,b) => a.round - b.round);
              });
            }
          }
          fetchGraph(selectedId);
          fetchTimeline(selectedId);
          fetchCausal(selectedId);
          fetchTokens(selectedId);
        } else if (d.type === "status") {
          if (["complete","failed"].includes(d.status)) return; // [DONE] will handle terminal status
          fetchSessions();
        } else if (d.type === "error") {
          // ignore
        } else {
          // 日志条目：按 id 去重（修 F2 日志爆炸）
          const lid = d.id;
          if (lid != null) {
            if (seenLogIdsRef.current.has(lid)) return;
            seenLogIdsRef.current.add(lid);
          }
          setLogs(prev => [...prev, { phase: d.phase || "", message: d.message || "", timestamp: d.timestamp || "" }]);
          if (logsRef.current) logsRef.current.scrollTop = logsRef.current.scrollHeight;
        }
      } catch { /* ignore */ }
    };

    // 有限退避重连（修 F2）：不立即 close（保留 EventSource 语义），但连续失败
    // 过多且会话本应仍运行时，放弃重连并回到轮询兜底，避免对已死后端无限重试。
    let retryCount = 0;
    es.onerror = () => {
      if (!isCurrent()) { es.close(); return; }
      retryCount++;
      if (retryCount > 8) {
        es.close();
        if (esRef.current === es) esRef.current = null;
        sseSidRef.current = null;
        fetchSessions();   // 交回 sessions 轮询/手动刷新兜底
        return;
      }
      // 其余情况交给 EventSource 自动重连（浏览器内建退避）；重推的日志由去重集吸收。
      fetchSessions();
    };

    // 注意：本 effect 不返回关闭型 cleanup——连接生命周期完全由上面的分支 +
    // esRef 管理（状态在运行态间切换时保持连接，避免日志重推）。组件卸载由
    // 下方专用 cleanup effect 负责关闭。
  }, [selectedId, selectedStatus]);

  // 卸载兜底：组件销毁时关闭活动 SSE 连接（含 StrictMode 双调用场景）
  useEffect(() => {
    return () => {
      if (esRef.current) { esRef.current.close(); esRef.current = null; }
      sseSidRef.current = null;
      seenLogIdsRef.current = new Set();
    };
  }, []);

  // Token 统计：前 3 次每 10 秒拉取，之后每 2 分钟
  useEffect(() => {
    if (!selectedId) return;
    let count = 0;
    let timer: number;
    const runningSet = new Set(["ontology_running","graph_running","agents_running","simulating","reporting","optimizing"]);
    const tick = () => {
      const sel = sessions.find(s => s.id === selectedId);
      if (sel && runningSet.has(sel.status)) {
        fetchTokens(selectedId);
      }
      count++;
      const delay = count < 3 ? 10000 : 120000;
      timer = window.setTimeout(tick, delay);
    };
    tick();
    return () => window.clearTimeout(timer);
  }, [selectedId, sessions, fetchTokens]);

  // 切换到 Token tab 时立即拉取
  useEffect(() => {
    if (mainTab === "token" && selectedId) {
      fetchTokens(selectedId);
    }
  }, [mainTab, selectedId, fetchTokens]);

  const selected = sessions.find(s => s.id === selectedId);

  return (
    <div className="grid h-full overflow-hidden" style={{ gridTemplateColumns: "320px 1fr" }}>
      {/* 修复（F3）：后端不可达时的全局可见提示（轮询 20 次失败后出现） */}
      {backendDown && (
        <div style={{ position: "fixed", top: 0, left: 0, right: 0, zIndex: 9999, background: "#7f1d1d", color: "#fecaca", padding: "10px 16px", fontSize: 13, display: "flex", alignItems: "center", gap: 12, borderBottom: "1px solid #b91c1c" }}>
          <span>⚠ 无法连接后端服务（127.0.0.1:8000），会话列表不可用。</span>
          <span style={{ color: "#fca5a5", fontSize: 12 }}>诊断日志：%LOCALAPPDATA%\StrategyForge\logs\launcher.log</span>
          <button onClick={() => setPollNonce(n => n + 1)} style={{ marginLeft: "auto", background: "#b91c1c", color: "#fff", border: "none", borderRadius: 6, padding: "4px 12px", cursor: "pointer", fontSize: 12, flexShrink: 0 }}>重试</button>
        </div>
      )}
      {/* ── Left Panel: Sessions ── */}
      <div className="border-r-2 border-border-bold overflow-auto p-6">
        <h3 className="flex justify-between items-center mb-4 text-base font-bold text-text-bright">
          <span>StrategyForge 战略推演</span>
          <button onClick={() => { fetchConfig(); setShowSettings(true); }} className="bg-bg-card border border-border text-text rounded-md py-0.5 px-2 cursor-pointer text-xs">⚙ 配置</button>
        </h3>

        <div className="mb-4 bg-bg border border-border rounded-[10px] p-4">
          <input
            className="h-8 mb-2 w-full bg-bg-input text-text border border-border rounded-md text-[13px] px-2.5"
            placeholder="会话标题"
            value={title}
            onChange={e => setTitle(e.target.value)}
          />
          {/* 修复（P2-16）：上传截断告警横幅 */}
          {uploadNotice && (
            <div className="text-[12px] mb-2 px-2.5 py-1.5 rounded-md" style={{ background: "#422006", color: "#fde68a", border: "1px solid #a16207" }}>
              {uploadNotice}
            </div>
          )}
          <textarea
            className="h-[100px] text-[13px] mb-2 w-full bg-bg-input text-text border border-border rounded-md p-2 resize-y"
            placeholder={bookId ? "书籍模式：使用下方所选书籍资产，无需种子材料" : "粘贴种子材料（或点击上传文档）"}
            value={sourceMaterial}
            disabled={!!bookId}
            style={bookId ? { opacity: 0.45 } : undefined}
            onChange={e => { setSourceMaterial(e.target.value); if (uploadNotice) setUploadNotice(""); }}
          />
          <textarea
            className="h-12 text-[13px] mb-2 w-full bg-bg-input text-text border border-border rounded-md p-2 resize-y"
            placeholder="推演前愿景/目标（可选）"
            value={preGoal}
            onChange={e => setPreGoal(e.target.value)}
          />
          <div className="flex gap-1.5 mb-2 items-center">
            <select
              value={roundMode === "preset" ? String(rounds) : "custom"}
              onChange={e => {
                const v = e.target.value;
                setRoundsTouched(true);
                if (v === "custom") { setRoundMode("custom"); return; }
                setRoundMode("preset");
                setRounds(parseInt(v));
              }}
              title="推演轮数"
              className="h-8 flex-1 bg-bg-card text-text border border-border rounded-md text-[13px]"
            >
              <option value="5">{">"} 5 轮</option>
              <option value="10">{">"} 10 轮（默认）</option>
              <option value="15">{">"} 15 轮</option>
              <option value="20">{">"} 20 轮</option>
              <option value="30">{">"} 30 轮</option>
              <option value="50">{">"} 50 轮</option>
              <option value="100">{">"} 100 轮</option>
              <option value="custom">✎ 手动输入...</option>
            </select>
            {roundMode === "custom" && (
              <input
                type="number"
                min={1} max={100}
                value={rounds}
                onChange={e => { const v = parseInt(e.target.value); if (v >= 1 && v <= 100) { setRoundsTouched(true); setRounds(v); } }}
                style={{ width: 70, height: 32, background: "#0f172a", color: "#e2e8f0", border: "1px solid #334155", borderRadius: 6, fontSize: 13, textAlign: "center" }}
                title="手动输入 1-100 轮"
              />
            )}
          </div>
          <select
            value={domain}
            onChange={e => setDomain(e.target.value)}
            className="h-8 mb-2 w-full bg-bg-card text-text border border-border rounded-md text-[13px]"
            title="推演领域"
          >
            <option value="auto">🤖 自动识别领域（量化）</option>
            {domains.length === 0
              ? <option disabled value="">⚠️ 请上传规则包 JSON（无内置规则包可用）</option>
              : domains.map(d => <option key={d.domain} value={d.domain}>{d.name}</option>)
            }
            <option value="narrative">📖 纯叙事（不量化）</option>
          </select>
          <label
            style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, color: "#94a3b8", marginBottom: 8, cursor: "pointer" }}
            title="快速模式：轮次≤5、智能体≤8（按频次取前8）、强制单动作——用覆盖度换 token 成本，适合轻量试探"
          >
            <input type="checkbox" checked={quickMode} onChange={e => setQuickMode(e.target.checked)} />
            ⚡ 快速模式（轻量推演：轮次≤5 · 智能体≤8 · 单动作）
          </label>
          {/* ── P2/P3/P4 反事实推演：书籍资产 + 分支点 + 假设 ── */}
          <div style={{ marginBottom: 8, background: "#0f172a", border: "1px solid #334155", borderRadius: 8, padding: "8px 10px" }}>
            <label
              style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, color: "#94a3b8", cursor: "pointer" }}
              title="反事实推演：指定分支点（如招安之争），假设作为全局不可变前提注入；智能体知识严格截断在分支点之前，报告生成正典基线差分"
            >
              <input type="checkbox" checked={showCf} onChange={e => setShowCf(e.target.checked)} />
              🔀 反事实推演（分支点 + 假设）
            </label>
            {showCf && (
              <div style={{ marginTop: 8 }}>
                <div style={{ display: "flex", gap: 6, alignItems: "center", marginBottom: 6 }}>
                  <select
                    value={bookId}
                    onChange={e => { setBookId(e.target.value); setBranchChapterIdx(""); }}
                    style={{ ...inp, height: 30, width: "auto", flex: 1, marginBottom: 0 }}
                    title="书籍资产：整本书摄入一次、会话轻量引用（无 100k 截断）"
                  >
                    <option value="">📄 不使用书籍（用上方种子材料）</option>
                    {books.map(b => (
                      <option key={b.book_id} value={b.book_id} disabled={b.status !== "ready"}>
                        {b.status === "ready" ? "📚" : b.status === "ingesting" ? "⏳" : "⚠️"} {b.title}
                        {b.status !== "ready"
                          ? `（${b.status === "ingesting" ? "摄入中" : b.status === "failed" ? "摄入失败" : "排队中"}）`
                          : ""}
                      </option>
                    ))}
                  </select>
                  <button
                    style={{ ...btn, flexShrink: 0, height: 30 }}
                    disabled={bookUploading}
                    title="上传书籍文件（txt/md/json/pdf/docx，长书无内联截断）"
                    onClick={() => bookFileRef.current?.click()}
                  >
                    {bookUploading ? "⏳" : "📚"} 书籍
                  </button>
                  <input
                    ref={bookFileRef} type="file"
                    accept=".txt,.md,.json,.pdf,.docx"
                    style={{ display: "none" }}
                    onChange={handleBookUpload}
                  />
                </div>
                {bookId ? (
                  <select
                    value={branchChapterIdx}
                    onChange={e => setBranchChapterIdx(e.target.value)}
                    style={{ ...inp, height: 30, marginBottom: 6 }}
                    title="分支章：推演从该章展开，智能体知识截断到该章之前"
                  >
                    <option value="">— 不设分支点（仅假设生效）—</option>
                    {(bookDetail?.chapters || []).map(c => (
                      <option key={c.index} value={String(c.index)}>{c.title}</option>
                    ))}
                  </select>
                ) : (
                  <input
                    style={{ ...inp, height: 30, marginBottom: 6 }}
                    placeholder="分支点，如：第八十二回（留空=不分支）"
                    value={branchText}
                    onChange={e => setBranchText(e.target.value)}
                  />
                )}
                <textarea
                  style={{ ...inp, height: 48, marginBottom: 0, padding: 6, resize: "vertical" }}
                  placeholder="反事实假设，如：宋江不接受招安，梁山继续对抗朝廷"
                  value={cfText}
                  onChange={e => setCfText(e.target.value)}
                />
                <div style={{ fontSize: 11, color: "#64748b", marginTop: 6, lineHeight: 1.5 }}>
                  智能体知识截断在分支点之前（不得预知未来）；假设作为全局不可变前提注入；
                  报告将生成「正典基线 vs 反事实世界」差分分析。
                </div>
              </div>
            )}
          </div>
          {domain !== "narrative" && (
            <div style={{ marginBottom: 6 }}>
              <input type="file" accept=".json" style={{ display: "none" }} onChange={async e => {
                const f = e.target.files?.[0]; if (!f) return;
                const text = await f.text();
                try { JSON.parse(text); } catch { alert("无效 JSON 文件"); return; }
                const r = await fetch(`${API_BASE}/rules/upload`, { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({ domain: f.name.replace(".json",""), content: text }) });
                if (r.ok) { await fetchDomains(); alert("规则包已上传并加载"); } else { alert("上传失败: " + (await r.text())); }
                e.target.value = "";
              }} id="rules-upload" />
              <button
                style={{ width: "100%", height: 30, fontSize: 12, background: "#1e293b", border: "1px solid #374151", borderRadius: 6, cursor: "pointer", color: "#cbd5e1", display: "flex", alignItems: "center", justifyContent: "center", gap: 6 }}
                onClick={() => (document.getElementById("rules-upload") as HTMLInputElement)?.click()}
              >📤 上传自定义规则包</button>
            </div>
          )}
          <input
            ref={fileInputRef}
            type="file"
            accept=".txt,.md,.json,.pdf,.docx,.py,.js,.ts,.rs,.go,.java,.c,.cpp,.csv,.log,.yaml,.yml"
            onChange={handleFileUpload}
            style={{ display: "none" }}
          />
          <button
            className="w-full h-[28px] text-[13px] mb-2 bg-bg-card border border-border rounded-md cursor-pointer flex items-center justify-center gap-1.5 text-muted transition-colors"
            onClick={() => fileInputRef.current?.click()}
            disabled={uploading}
          >
            {uploading ? "⏳" : "📎"}{" "}
            {uploading ? "解析中..." : "上传文档"}
          </button>
          <button
            className="btnPrimary w-full h-[34px] text-sm rounded-lg transition-all"
            onClick={handleCreate}
            disabled={creating}
          >
            {creating ? "创建中..." : "创建推演会话"}
          </button>
        </div>

        {/* ── P1b 集成推演面板：同材料 N 次独立运行 + 共识聚合 ── */}
        <div className="mb-4 bg-bg border border-border rounded-[10px] p-4">
          <div style={{ fontSize: 13, fontWeight: 700, color: "#cbd5e1", marginBottom: 4 }}>🎲 集成推演（共识聚合）</div>
          <div style={{ fontSize: 11, color: "#64748b", marginBottom: 8, lineHeight: 1.6 }}>
            对同一材料顺序执行 N 次独立推演（使用当前种子材料与上方配置，含推演前目标锚点），聚合各次客观裁决：全部运行一致达标/淘汰方记为共识，高方差方标记「单次结论不可靠」。对冲单次推演的非确定性。
          </div>
          <div style={{ display: "flex", gap: 6, alignItems: "center", marginBottom: 8 }}>
            <select
              value={ensRuns}
              onChange={e => setEnsRuns(parseInt(e.target.value))}
              disabled={ensJob?.status === "running"}
              style={{ ...inp, height: 28, width: 96, marginBottom: 0 }}
              title="独立运行次数（2-10）"
            >
              {[2, 3, 4, 5, 6, 8, 10].map(n => <option key={n} value={n}>{n} 次</option>)}
            </select>
            {ensJob?.status === "running" ? (
              <button
                onClick={handleEnsembleCancel}
                style={{ ...btn, flex: 1, background: "#7f1d1d", color: "#fecaca", border: "1px solid #b91c1c" }}
                title="取消后聚合已完成的运行（部分结果）"
              >
                取消（聚合已完成部分）
              </button>
            ) : (
              <button
                onClick={handleEnsemble}
                disabled={ensStarting || !sourceMaterial.trim()}
                style={{ ...btn, flex: 1, background: "#1d4ed8", color: "#fff", border: "none", opacity: ensStarting || !sourceMaterial.trim() ? 0.5 : 1 }}
                title="按当前种子材料与配置发起集成推演"
              >
                {ensStarting ? "发起中..." : "发起集成推演"}
              </button>
            )}
          </div>
          {ensJob?.status === "running" && (
            <div style={{ fontSize: 12, color: "#93c5fd", lineHeight: 1.6 }}>
              ⏳ 第 {(ensJob.progress?.current_run ?? 0)}/{ensJob.n_runs ?? ensJob.progress?.total_runs ?? "?"} 次运行中
              {(() => {
                const sids = ensJob.progress?.session_ids;
                const last = sids && sids.length > 0 ? sids[sids.length - 1] : null;
                return last ? (
                  <span style={{ color: "#64748b" }}>（子会话见左侧列表：{last.slice(0, 8)}）</span>
                ) : null;
              })()}
            </div>
          )}
          {ensJob && (ensJob.status === "complete" || ensJob.status === "cancelled") && ensJob.result && (
            <div style={{ fontSize: 12, lineHeight: 1.6 }}>
              <div style={{ color: ensJob.status === "cancelled" ? "#fbbf24" : "#4ade80", marginBottom: 6 }}>
                {ensJob.status === "cancelled" ? "⏹ 已取消（部分结果）" : "✅ 聚合完成"}
                {ensJob.result.consensus?.headline ? `：${ensJob.result.consensus.headline}` : ""}
              </div>
              <button onClick={() => setShowEnsResult(true)} style={{ ...btn, width: "100%" }}>
                查看聚合详情
              </button>
            </div>
          )}
          {ensJob?.status === "failed" && (
            <div style={{ fontSize: 12, color: "#fca5a5", lineHeight: 1.6 }}>
              ❌ 任务失败：{ensJob.error || "未知错误"}
            </div>
          )}
        </div>

        {/* ── 策略优化器面板（高级，默认关闭） ── */}
        <div className="mb-4 bg-bg border border-border rounded-[10px] p-3">
          <label style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer", fontSize: 13, color: "#e2e8f0" }}>
            <Toggle checked={optEnabled} onChange={setOptEnabled} />
            策略优化器
            <span style={{ fontSize: 11, color: "#94a3b8", background: "#1e293b", borderRadius: 8, padding: "1px 6px" }}>Beta</span>
            <span style={{ marginLeft: "auto", fontSize: 12, color: optEnabled ? "#34d399" : "#64748b" }}>{optEnabled ? "已启用" : "默认关闭"}</span>
          </label>
          {optEnabled && (
            <div style={{ marginTop: 10, display: "flex", flexDirection: "column", gap: 8 }}>
              <div>
                <label style={lbl}>每方案模拟次数：{optIterations}</label>
                <input type="range" min={2} max={100} step={1} value={optIterations} onChange={e => setOptIterations(parseInt(e.target.value))} style={{ width: "100%" }} />
              </div>
              <div>
                <label style={lbl}>优化目标</label>
                <select value={optObjective} onChange={e => setOptObjective(e.target.value)} style={{ ...inp, background: "#1e293b", color: "#e2e8f0", border: "1px solid #334155", borderRadius: 6 }}>
                  <option value="max_win_rate">📈 最高胜率</option>
                  <option value="min_cost">💰 最低成本/风险</option>
                  <option value="balanced">⚖️ 平衡（帕累托最优）</option>
                </select>
              </div>
              <div>
                <label style={lbl}>胜利条件（统一判定标准）</label>
                <textarea value={optWinCondition} onChange={e => setOptWinCondition(e.target.value)} placeholder="例：核心势力长期存续且主要人物善终（留空则用会话的推演前目标）" style={{ height: 50, fontSize: 13, width: "100%" }} />
              </div>
              <div>
                <label style={lbl}>候选方案（不同战略指令，逐一对比）</label>
                {optScenarios.map((s, i) => (
                  <div key={i} style={{ marginBottom: 6, background: "#1e293b", borderRadius: 6, padding: 6 }}>
                    <div style={{ display: "flex", gap: 4, marginBottom: 4 }}>
                      <input value={s.name} onChange={e => updateScenario(i, "name", e.target.value)} placeholder="方案名" style={{ flex: 1, height: 26, fontSize: 13 }} />
                      <button onClick={() => removeScenario(i)} disabled={optScenarios.length <= 1} style={{ ...btn, height: 26, background: "transparent", color: optScenarios.length <= 1 ? "#475569" : "#f87171", border: "none", cursor: optScenarios.length <= 1 ? "not-allowed" : "pointer" }}>✕</button>
                    </div>
                    <textarea value={s.directive} onChange={e => updateScenario(i, "directive", e.target.value)} placeholder="该方案的战略指令（如：坚决反对招安，独立发展）" style={{ height: 44, fontSize: 13, width: "100%" }} />
                    <input list={`ents-${i}`} value={s.entity_ref} onChange={e => updateScenario(i, "entity_ref", e.target.value)} placeholder="我方实体（留空=全体存活率；量化模式按此判胜）" style={{ height: 26, fontSize: 13, width: "100%", marginTop: 4 }} />
                    <datalist id={`ents-${i}`}>
                      {(graphData?.nodes || []).map(n => <option key={n.id} value={n.name} />)}
                    </datalist>
                  </div>
                ))}
                <button onClick={addScenario} style={{ ...btn, width: "100%", background: "#1e293b", color: "#cbd5e1" }}>＋ 添加方案</button>
              </div>
              <div style={{ fontSize: 12, color: "#64748b" }}>
                ⏱ 共 {optScenarios.length} 方案 × {optIterations} 次 = {optScenarios.length * optIterations} 次完整推演
                <span style={{ display: "block", fontSize: 11, color: "#475569" }}>本地 LM Studio 串行排队，单次约数分钟，建议先用小次数试跑</span>
              </div>
            </div>
          )}
        </div>

        <div className="text-sm font-semibold text-muted mb-2.5 pt-1 border-t border-border">会话列表（历史推演记录）</div>
        {sessions.length === 0 && (
          <div className="text-muted-weak text-sm text-center p-8">
            暂无推演会话，请创建新会话开始
          </div>
        )}
        {sessions.map(s => {
          // 修复（第二轮审计 P2-7）：旧版硬编码列表漏 "optimizing"——
          // 优化中的会话删除按钮可点，后端任务在行被删后继续跑成孤儿。
          // 复用模块级 RUNNING_SET（含 optimizing）。
          const running = RUNNING_SET.has(s.status);
          return (
            <div
              key={s.id}
              onClick={() => selectSession(s.id)}
              className={`px-3 py-2.5 mb-2 rounded-[10px] cursor-pointer transition-colors border-2 ${
                selectedId === s.id ? "bg-blue-900 border-accent" : "bg-bg-card border-border"
              }`}
            >
              <div className="flex justify-between items-center gap-1.5">
                <span className="text-[15px] font-semibold text-text-bright overflow-hidden text-ellipsis whitespace-nowrap">
                  {s.title || s.id.slice(0, 8)}
                </span>
                <button
                  title={running ? "推演进行中，无法删除" : "删除记录"}
                  onClick={e => handleDelete(s.id, e)}
                  disabled={running}
                  style={{ flexShrink: 0, background: "transparent", border: "none", color: running ? "#475569" : "#f87171", cursor: running ? "not-allowed" : "pointer", fontSize: 14, lineHeight: 1, padding: "0 2px" }}
                >🗑</button>
              </div>
              <div className="flex flex-wrap gap-1.5 mt-1.5 items-center">
                <span className="text-xs text-text bg-bg rounded px-2 py-0.5">{PHASE_LABELS[s.status] || s.status}</span>
                {s.entity_count > 0 && <span className="text-xs text-muted-weak">{s.entity_count} 实体</span>}
                {s.agent_count > 0 && <span className="text-xs text-muted-weak">{s.agent_count} 智能体</span>}
                {s.current_round > 0 && <span className="text-xs text-muted-weak">{s.current_round}/{s.total_rounds} 轮</span>}
              </div>
              {/* 修复（P2-7）：失败会话在列表直接显示错误原因，用户无需点进
                  会话才发现失败（旧版只有状态徽章"失败"，根因不可见） */}
              {s.status === "failed" && s.error && (
                <div className="text-[11px] mt-1 overflow-hidden text-ellipsis whitespace-nowrap" style={{ color: "#fca5a5" }} title={s.error}>
                  ⚠ {s.error}
                </div>
              )}
              <div className="text-[11px] text-muted-weak/80 mt-1">{(s.created_at || "").slice(0, 19).replace("T", " ")}</div>
            </div>
          );
        })}
      </div>

      {/* ── Right Panel ── */}
      <div className="grid overflow-hidden" style={{ gridTemplateRows: "auto auto 1fr auto" }}>
        {selected ? (
          <>
            <div className="min-h-[36px] px-3 py-1 flex flex-wrap gap-2 items-center justify-between">
              <div className="topbarStatusRow">
                <span className="topbarWs">{selected.title || selected.id.slice(0, 8)}</span>
                <span className="pill">{PHASE_LABELS[selected.status] || selected.status}</span>
                {selected.entity_count > 0 && <span className="pill">{selected.entity_count} 实体</span>}
                {selected.relation_count > 0 && <span className="pill">{selected.relation_count} 关系</span>}
                {selected.agent_count > 0 && <span className="pill">{selected.agent_count} 智能体</span>}
                {selected.current_round > 0 && <span className="pill">{selected.current_round}/{selected.total_rounds} 轮</span>}
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <label title="启用资源分配（多动作）：每方每轮可同时把资源分配给多个动作（如进攻+防守），运行前生效" style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 12, color: "#cbd5e1", cursor: "pointer" }}>
                  <Toggle checked={optMultiAction} onChange={setOptMultiAction} />
                  多动作
                </label>
                {optMultiAction && (
                  <select value={optMaxActions} onChange={e => setOptMaxActions(parseInt(e.target.value))} title="每方最多动作数" style={{ height: 24, fontSize: 12, background: "#0f172a", color: "#e2e8f0", border: "1px solid #334155", borderRadius: 4 }}>
                    <option value={2}>最多2</option>
                    <option value={3}>最多3</option>
                    <option value={4}>最多4</option>
                  </select>
                )}
                {optEnabled ? (
                  optRunning ? (
                    <button className="btnSmall" style={{ marginRight: 6, background: "#ef4444", color: "#fff", border: "none" }} onClick={cancelOptimize}>
                      取消优化
                    </button>
                  ) : (
                    <button className="btnSmall btnSmallPrimary" style={{ marginRight: 6 }} onClick={startOptimize}
                      disabled={selected ? (RUNNING_SET.has(selected.status) || (selected.agent_count || 0) < 1) : true}
                      title={!selected ? "请先选择会话" : (selected.agent_count || 0) < 1 ? "请先完成一次推演以生成智能体" : "启动策略优化"}>
                      启动优化
                    </button>
                  )
                ) : selected && RUNNING_SET.has(selected.status) ? (
                  <>
                    <span style={{ fontSize: 12, color: "#22c55e", background: "#052e16", borderRadius: 4, padding: "2px 8px", marginRight: 4 }}>
                      推演中
                    </span>
                    <button className="btnSmall" style={{ marginRight: 6, background: "#ef4444", color: "#fff", border: "none" }} onClick={handleCancel} disabled={loading}>
                      停止推演
                    </button>
                  </>
                ) : selected?.status === "paused" ||
                  // 修复（第二轮审计）：failed 会话若有进度（已跑过轮次或
                  // 已建智能体），提供「继续推演」断点恢复——后端异常路径
                  // 已保存进度快照且 resume 支持 failed 状态，旧版只能整段
                  // 重跑，LLM 瞬时故障的代价被放大到全量 token
                  (selected?.status === "failed" &&
                   ((selected.current_round || 0) > 0 || (selected.agent_count || 0) > 0)) ? (
                  <button
                    className="btnSmall"
                    style={{ marginRight: 6, background: "#16a34a", color: "#fff", border: "none" }}
                    // 修复（第二轮审计 P2-9）：暂停会话的"继续推演"旧版调
                    // handleStart（POST /start）——/start 是全新启动语义，
                    // 对 paused 会话要么被后端守卫拒绝、要么绕过快照恢复
                    // 从头重跑。应走 /resume（断点恢复）。
                    onClick={handleResume}
                    disabled={loading}
                    title={selected?.status === "failed"
                      ? "从失败点恢复推演（需先确保 LLM 服务可用）"
                      : undefined}
                  >
                    继续推演
                  </button>
                ) : selected?.status === "complete" ? (
                  <button
                    className="btnSmall btnSmallPrimary"
                    style={{ marginRight: 6 }}
                    onClick={handleStart}
                    disabled={loading}
                  >
                    重新推演
                  </button>
                ) : (
                  <button
                    className="btnSmall btnSmallPrimary"
                    style={{ marginRight: 6 }}
                    onClick={handleStart}
                    disabled={loading}
                  >
                    启动推演
                  </button>
                )}
              </div>
            </div>

            {/* 主区标签切换: 图谱 / 报告 / 日志 */}
            <div className="flex gap-1 pt-1.5 px-3">
              {(["graph", "report", "logs", "dashboard", "timeline", "optimize", "token"] as const).map(k => (
                <button
                  key={k}
                  onClick={() => setMainTab(k)}
                  className={`px-4 py-1 rounded-lg text-[13px] cursor-pointer border border-border transition-colors ${
                    mainTab === k ? "bg-accent text-white" : "bg-bg text-muted"
                  }`}
                >{k === "graph" ? "图谱" : k === "report" ? "报告" : k === "logs" ? "日志" : k === "dashboard" ? "态势" : k === "timeline" ? "时间线" : k === "token" ? "Token" : "优化"}</button>
              ))}
            </div>

            <div style={{ overflow: "auto", position: "relative", background: mainTab === "graph" ? "#0d1117" : "transparent" }}>
              {mainTab === "graph" && (
                graphData && graphData.nodes.length > 0 ? (
                  <div style={{ position: "absolute", top: 0, left: 0, right: 0, bottom: 0 }}>
                    <ForceGraph3D
                      ref={graphRef}
                      graphData={{
                        nodes: graphData.nodes.map(n => ({ id: n.id, name: n.name, group: n.type, desc: n.description })),
                        links: graphData.links.map(l => ({ source: l.source, target: l.target, value: l.relation })),
                      }}
                      nodeLabel={(n: any) => `${n.name}\n${n.group}`}
                      nodeColor={(n: any) => {
                        const palette = ["#60a5fa", "#f59e0b", "#34d399", "#a78bfa", "#f87171"];
                        const hash = [...(n.group || "")].reduce((h, c) => h + c.charCodeAt(0), 0);
                        return palette[hash % palette.length];
                      }}
                      nodeVal={(n: any) => (graphData.links.filter(l => l.source === n.id || l.target === n.id).length || 1) * 2}
                      linkLabel={(l: any) => String(l.value)}
                      linkWidth={0.5}
                      backgroundColor="#0d1117"
                    />
                    <div style={{ position: "absolute", top: 8, right: 8, display: "flex", flexDirection: "column", gap: 4, zIndex: 10 }}>
                      {[
                        { label: "＋", title: "放大", onClick: () => zoomGraph(graphRef, 0.7) },
                        { label: "−", title: "缩小", onClick: () => zoomGraph(graphRef, 1.4) },
                        { label: "⊡", title: "重置视图（显示全部节点与连线）", onClick: () => resetGraph(graphRef) },
                      ].map(b => (
                        <button key={b.label} title={b.title} onClick={b.onClick}
                          style={{ width: 28, height: 28, borderRadius: 4, cursor: "pointer", background: "rgba(15,23,42,0.7)", color: "#e2e8f0", border: "1px solid #334155", fontSize: 14, lineHeight: 1, display: "flex", alignItems: "center", justifyContent: "center" }}>
                          {b.label}
                        </button>
                      ))}
                    </div>
                  </div>
                ) : (
                  <div style={{ color: "#64748b", textAlign: "center", paddingTop: 200, fontSize: 14 }}>
                    {selected.status === "created" ? "上传文档或粘贴原文后启动推演" : "推演进行中或暂无图谱数据..."}
                  </div>
                )
              )}

              {mainTab === "report" && (
                <div style={{ padding: 16, color: "#cbd5e1", fontSize: 14, overflowY: "auto" }}>
                  {report ? (
                    <>
                      {/* ── 客观裁决（修复 P1-6：规则包阈值确定性判定，显著展示） ── */}
                      {report.verdict && (
                        <div style={{ marginBottom: 18, background: "#0f172a", borderRadius: 8, padding: 14, borderLeft: `3px solid ${(report.verdict.winners || []).length ? "#22c55e" : "#64748b"}` }}>
                          <div style={{ fontSize: 14, fontWeight: 700, color: "#94a3b8", marginBottom: 8 }}>⚖️ 客观裁决（按规则包阈值判定，非 LLM 叙述）</div>
                          <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 6 }}>
                            {(report.verdict.winners || []).map((w: string) => (
                              <span key={`w-${w}`} style={{ background: "#052e16", color: "#4ade80", border: "1px solid #16a34a", borderRadius: 6, padding: "2px 10px", fontSize: 13 }}>🏆 {w} 达标</span>
                            ))}
                            {(report.verdict.winners || []).length === 0 && (
                              <span style={{ background: "#1e293b", color: "#94a3b8", borderRadius: 6, padding: "2px 10px", fontSize: 13 }}>无实体达成胜利条件</span>
                            )}
                            {(report.verdict.eliminated || []).map((w: string) => (
                              <span key={`e-${w}`} style={{ background: "#450a0a", color: "#fca5a5", borderRadius: 6, padding: "2px 10px", fontSize: 13 }}>✘ {w} 已淘汰</span>
                            ))}
                            {(report.verdict.not_met || []).map((w: string) => (
                              <span key={`n-${w}`} style={{ background: "#1e293b", color: "#cbd5e1", borderRadius: 6, padding: "2px 10px", fontSize: 13 }}>— {w} 未达标</span>
                            ))}
                          </div>
                          <div style={{ fontSize: 12, color: "#64748b" }}>
                            胜利条件：{report.verdict.threshold_desc || "—"}（{report.verdict.logic_desc || "—"}）
                          </div>
                          {report.verdict.score_note && (
                            <div style={{ fontSize: 12, color: "#64748b", marginTop: 6, lineHeight: 1.5 }}>
                              ℹ️ {report.verdict.score_note}
                            </div>
                          )}
                        </div>
                      )}

                      {/* ── 锚点（推演前目标）收敛情况：核心锚点是否收敛、结论 ── */}
                      {report.goal_resolution && (report.goal_resolution.goals || []).length > 0 && (
                        <div style={{ marginBottom: 18, background: "#0f172a", borderRadius: 8, padding: 14, borderLeft: `3px solid ${report.goal_resolution.converged ? "#a855f7" : "#f59e0b"}` }}>
                          <div style={{ fontSize: 14, fontWeight: 700, color: "#94a3b8", marginBottom: 8 }}>
                            🎯 推演目标（核心锚点）· {report.goal_resolution.converged
                              ? `已收敛（第 ${report.goal_resolution.converged_round || "?"} 轮）`
                              : "未收敛"}
                          </div>
                          {(report.goal_resolution.goals || []).map((g: string, i: number) => (
                            <div key={`goal-${i}`} style={{ fontSize: 13, color: "#e2e8f0", marginBottom: 4, lineHeight: 1.5 }}>◆ {g}</div>
                          ))}
                          {report.goal_resolution.converged ? (
                            <div style={{ fontSize: 13, color: "#d8b4fe", marginTop: 6, lineHeight: 1.6 }}>
                              ✅ 收敛结论：{report.goal_resolution.resolution || "—"}
                            </div>
                          ) : (
                            <div style={{ fontSize: 12, color: "#94a3b8", marginTop: 6, lineHeight: 1.6 }}>
                              经 {report.goal_resolution.checks || 0} 次判定尚未得出明确答案
                              {report.goal_resolution.last_gap ? `；最近一次判定仍缺：${report.goal_resolution.last_gap}` : ""}
                            </div>
                          )}
                        </div>
                      )}

                      {/* ── P3/P4: 反事实推演差分（分支点 + 假设 + 正典基线对比） ── */}
                      {(report.counterfactual || report.counterfactual_diff) && (
                        <CounterfactualPanel
                          cf={report.counterfactual}
                          diff={report.counterfactual_diff}
                        />
                      )}

                      {/* ── 推演叙事报告 ── */}
                      {report.summary && (
                        <div style={{ marginBottom: 24, background: "#0f172a", borderRadius: 8, padding: 16, borderLeft: "3px solid #3b82f6" }}>
                          <div style={{ fontSize: 15, fontWeight: 700, color: "#60a5fa", marginBottom: 12 }}>
                            {report.quantified ? "📋 推演报告" : "📖 故事叙事"}
                          </div>
                          {renderReportBody(report.summary)}
                        </div>
                      )}

                      {/* ── 风险预警 ── */}
                      {report.risk_alerts && report.risk_alerts.length > 0 && (
                        <details open style={{ marginBottom: 18 }}>
                          <summary style={{ fontSize: 14, fontWeight: 700, color: "#f87171", cursor: "pointer", borderLeft: "3px solid #ef4444", paddingLeft: 8, marginBottom: 6 }}>
                            ⚠️ 风险预警（{report.risk_alerts.length} 条）
                          </summary>
                          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                            {report.risk_alerts.map((r: string, i: number) => (
                              <div key={i} style={{ background: "#0f172a", borderRadius: 6, padding: "8px 12px", borderLeft: "2px solid #ef4444", fontSize: 13, lineHeight: 1.7 }}>🔴 {r}</div>
                            ))}
                          </div>
                        </details>
                      )}

                      {/* ── 策略建议 ── */}
                      {report.recommendations && report.recommendations.length > 0 && (
                        <details open style={{ marginBottom: 18 }}>
                          <summary style={{ fontSize: 14, fontWeight: 700, color: "#22c55e", cursor: "pointer", borderLeft: "3px solid #22c55e", paddingLeft: 8, marginBottom: 6 }}>
                            💡 策略建议（{report.recommendations.length} 条）
                          </summary>
                          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                            {report.recommendations.map((r: string, i: number) => (
                              <div key={i} style={{ background: "#0f172a", borderRadius: 6, padding: "8px 12px", borderLeft: "2px solid #22c55e", fontSize: 13, lineHeight: 1.7 }}>{r}</div>
                            ))}
                          </div>
                        </details>
                      )}

                      {/* ── 关键因果链 ── */}
                      {report.causal_summary && report.causal_summary.length > 0 && (
                        <details open style={{ marginBottom: 18 }}>
                          <summary style={{ fontSize: 14, fontWeight: 700, color: "#f59e0b", cursor: "pointer", borderLeft: "3px solid #f59e0b", paddingLeft: 8, marginBottom: 6 }}>
                            关键因果链（{report.causal_summary.length} 条）
                          </summary>
                          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                            {report.causal_summary.map((c: string, i: number) => (
                              <div key={i} style={{ background: "#0f172a", borderRadius: 6, padding: "8px 12px", borderLeft: "2px solid #f59e0b", fontSize: 12, lineHeight: 1.7 }}>
                                {c}
                              </div>
                            ))}
                          </div>
                        </details>
                      )}

                      {/* ── 三、时序因果叙事 / 角色弧光 ── */}
                      {report.stage_narratives && report.stage_narratives.length > 0 && (
                        typeof report.stage_narratives[0] === "string" ? (
                          <div style={{ marginBottom: 18, background: "#0f172a", borderRadius: 8, padding: 14, borderLeft: "3px solid #a78bfa" }}>
                            <div style={{ fontSize: 14, fontWeight: 700, color: "#c4b5fd", marginBottom: 10 }}>🎭 角色弧光</div>
                            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                              {(report.stage_narratives as unknown as string[]).map((arc: string, i: number) => (
                                <div key={i} style={{ fontSize: 13, lineHeight: 1.7, color: "#e2e8f0" }}>
                                  {arc}
                                </div>
                              ))}
                            </div>
                          </div>
                        ) : (
                          <details open style={{ marginBottom: 18 }}>
                            <summary style={{ fontSize: 14, fontWeight: 700, color: "#a78bfa", cursor: "pointer", borderLeft: "3px solid #a78bfa", paddingLeft: 8, marginBottom: 6 }}>
                              时序因果叙事（{report.stage_narratives.length} 阶段）
                            </summary>
                            {(report.stage_narratives as any[]).map((s: any, i: number) => (
                              <div key={i} style={{ marginBottom: 12, background: "#0f172a", borderRadius: 6, padding: 10, borderLeft: "2px solid #a78bfa" }}>
                                <div style={{ fontWeight: 600, color: "#c4b5fd", marginBottom: 6 }}>
                                  <span style={{ background: "#312e81", padding: "1px 8px", borderRadius: 4, fontSize: 11, marginRight: 8 }}>
                                    {s.round_range || `第${(i*3+1)}-${(i+1)*3}轮`}
                                  </span>
                                  {s.stage || `阶段${i+1}`}
                                </div>
                                {s.start_state && <div style={{ fontSize: 12, color: "#94a3b8", marginBottom: 4, lineHeight: 1.6 }}>◉ 起始状态：{s.start_state}</div>}
                                {s.key_decisions && <div style={{ fontSize: 12, color: "#e2e8f0", marginBottom: 4, lineHeight: 1.6 }}>◉ 核心决策：{s.key_decisions}</div>}
                                {s.causal_logic && <div style={{ fontSize: 12, color: "#cbd5e1", marginBottom: 4, lineHeight: 1.6 }}>◉ 因果逻辑：{s.causal_logic}</div>}
                                {s.end_state && <div style={{ fontSize: 12, color: "#64748b", lineHeight: 1.6 }}>◉ 阶段终点：{s.end_state}</div>}
                              </div>
                            ))}
                          </details>
                        )
                      )}

                      {/* ── 四、偏离分析 ── */}
                      {report.deviation_analysis && report.deviation_analysis.length > 0 && (
                        <details open style={{ marginBottom: 18 }}>
                          <summary style={{ fontSize: 14, fontWeight: 700, color: "#fb923c", cursor: "pointer", borderLeft: "3px solid #fb923c", paddingLeft: 8, marginBottom: 6 }}>
                            决策偏离分析（{report.deviation_analysis.length} 次偏离）
                          </summary>
                          {report.deviation_analysis.map((d: any, i: number) => (
                            <div key={i} style={{ marginBottom: 8, background: "#0f172a", borderRadius: 6, padding: 10, borderLeft: "2px solid #fb923c" }}>
                              <div style={{ fontWeight: 600, color: "#fdba74", marginBottom: 4 }}>
                                第{d.round}轮 · {d.agent}
                                <span style={{ fontSize: 11, marginLeft: 8, background: d.deviation_level === "显著" ? "#7c2d12" : "#422006", padding: "1px 6px", borderRadius: 4, color: d.deviation_level === "显著" ? "#fdba74" : "#f59e0b" }}>
                                  {d.deviation_level}偏离
                                </span>
                              </div>
                              <div style={{ fontSize: 12, color: "#e2e8f0", marginBottom: 2 }}>决策：{d.decision}</div>
                              <div style={{ fontSize: 12, color: "#94a3b8" }}>原因：{d.reason}</div>
                            </div>
                          ))}
                        </details>
                      )}

                      {/* ── 五、结论 ── */}
                      {report.conclusion && (
                        report.quantified ? (
                          <details open style={{ marginBottom: 18 }}>
                            <summary style={{ fontSize: 14, fontWeight: 700, color: "#e2e8f0", cursor: "pointer", borderLeft: "3px solid #60a5fa", paddingLeft: 8, marginBottom: 6 }}>
                              结论
                            </summary>
                            <div style={{ marginBottom: 12, lineHeight: 1.8 }}>
                              {renderReportBody(report.conclusion)}
                            </div>
                          </details>
                        ) : (
                          <div style={{ marginBottom: 18, background: "#0f172a", borderRadius: 8, padding: 14, borderLeft: "3px solid #60a5fa" }}>
                            <div style={{ fontSize: 14, fontWeight: 700, color: "#60a5fa", marginBottom: 10 }}>📌 故事收束</div>
                            <div style={{ fontSize: 13 }}>
                              {renderReportBody(report.conclusion)}
                            </div>
                          </div>
                        )
                      )}

                      {/* ── 附录：关键事件（仅量化模式）── */}
                      {report.quantified && report.key_events && report.key_events.length > 0 && (
                        <details style={{ marginBottom: 18 }}>
                          <summary style={{ fontSize: 14, fontWeight: 700, color: "#64748b", cursor: "pointer", borderLeft: "3px solid #475569", paddingLeft: 8, marginBottom: 6 }}>
                            附录 · 关键事件 ({report.key_events.length} 条)
                          </summary>
                          <ul style={{ margin: 0, paddingLeft: 18, lineHeight: 1.8 }}>
                            {report.key_events.map((ev, i) => {
                              const text = typeof ev === "string" ? ev : (ev?.description || JSON.stringify(ev));
                              const round = ev && typeof ev === "object" && ev.round ? `[第${ev.round}轮] ` : "";
                              const sig = ev && typeof ev === "object" && ev.significance ? `（${ev.significance}）` : "";
                              return <li key={i}>{round}{text}{sig}</li>;
                            })}
                          </ul>
                        </details>
                      )}
                    </>
                  ) : (
                    <div style={{ color: "#64748b", textAlign: "center", paddingTop: 60 }}>
                      {selected.status === "complete" ? "暂无报告数据" : "推演完成后将生成报告"}
                    </div>
                  )}
                </div>
              )}

               {mainTab === "dashboard" && (
                <div style={{ padding: 16, color: "#cbd5e1", fontSize: 13, overflowY: "auto" }}>
                  {snapshot ? (
                    <>
                      {/* ── 自然语言态势简报 ── */}
                      <div style={{ marginBottom: 16, background: "#0f172a", borderRadius: 8, padding: 14, borderLeft: "3px solid #3b82f6", lineHeight: 1.7 }}>
                        <div style={{ fontSize: 14, fontWeight: 700, color: "#60a5fa", marginBottom: 10 }}>
                          📊 第 {snapshot.round || "?"} 轮态势简报
                          {snapshot.entity_count != null && (
                            <span style={{ fontSize: 12, fontWeight: 400, color: "#64748b", marginLeft: 12 }}>
                              共 {snapshot.entity_count} 个实体存活
                            </span>
                          )}
                        </div>
                        {(() => {
                          const groups = snapshot.groups as Record<string, { count: number; metrics: Record<string, number> }> | undefined;
                          const entities = snapshot.entities as Array<{ name: string; metrics: Record<string, number>; alive: boolean }> | undefined;
                          const alerts = snapshot.alerts as Array<{ entity: string; metric: string; value: number; threshold: number; severity: string }> | undefined;
                          const recent = snapshot.recent as Array<{ agent: string; action: string; content: string; round: number }> | undefined;
                          return (
                            <>
                              {/* 总体概况 */}
                              {groups && Object.keys(groups).length > 0 && (() => {
                                const domainNames = Object.keys(groups);
                                if (domainNames.length === 1 && domainNames[0] === "generic") return null;
                                const sortedMetrics = Object.keys(Object.values(groups)[0].metrics || {});
                                const topMetrics = sortedMetrics.slice(0, 4);
                                return (
                                  <div style={{ marginBottom: 10, fontSize: 13, color: "#cbd5e1" }}>
                                    阵营概况：{domainNames.map((d, i) => (
                                      <span key={d}>{i > 0 && "、"}<span style={{ color: ["#3b82f6", "#ef4444", "#22c55e", "#f59e0b"][i % 4] }}>{d}</span>（{groups[d].count}个实体）</span>
                                    ))}。
                                    {topMetrics.map(m => {
                                      const ranked = domainNames.map(d => ({ d, v: groups[d].metrics?.[m] || 0 })).sort((a, b) => b.v - a.v);
                                      if (ranked.length < 2 || ranked[0].v === ranked[1].v) return null;
                                      return <span key={m}>{fmtMetric(m)}：<span style={{ color: "#60a5fa" }}>{ranked[0].d}</span>（{ranked[0].v}分）领先，<span style={{ color: "#94a3b8" }}>{ranked[ranked.length - 1].d}</span>（{ranked[ranked.length - 1].v}分）落后。{" "}</span>;
                                    })}
                                  </div>
                                );
                              })()}

                              {/* 风险预警 */}
                              {alerts && alerts.length > 0 && (
                                <div style={{ marginBottom: 8 }}>
                                  <div style={{ fontSize: 13, fontWeight: 600, color: "#f59e0b", marginBottom: 4 }}>⚠️ 风险预警</div>
                                  {alerts.map((a, i) => {
                                    const gap = a.value - a.threshold;
                                    const pct = Math.round((a.value / Math.max(a.threshold, 1)) * 100);
                                    const desc = a.severity === "critical"
                                      ? `仅剩 ${a.value} 分，已跌破淘汰线（${a.threshold}），面临出局风险`
                                      : `降至 ${a.value} 分（安全线 ${a.threshold}），若不改善将进一步恶化`;
                                    return (
                                      <div key={i} style={{ color: a.severity === "critical" ? "#f87171" : "#f59e0b", fontSize: 12, marginBottom: 3 }}>
                                        {a.severity === "critical" ? "🔴" : "🟡"} {a.entity} {fmtMetric(a.metric)} — {desc}
                                      </div>
                                    );
                                  })}
                                </div>
                              )}

                              {/* 近期动态 */}
                              {recent && recent.length > 0 && (
                                <div>
                                  <div style={{ fontSize: 13, fontWeight: 600, color: "#a78bfa", marginBottom: 4 }}>📋 近期动态</div>
                                  {recent.map((r, i) => (
                                    <div key={i} style={{ fontSize: 12, color: "#94a3b8", marginBottom: 2, paddingLeft: 8, borderLeft: "2px solid #334155" }}>
                                      <span style={{ color: "#cbd5e1" }}>{r.agent}</span>
                                      <span style={{ color: "#64748b" }}> → {r.action}{r.content ? `（"${r.content.slice(0, 60)}${r.content.length > 60 ? "..." : ""}"）` : ""}</span>
                                    </div>
                                  ))}
                                </div>
                              )}
                            </>
                          );
                        })()}
                      </div>

                      {/* ── 实体指标一览表 ── */}
                      {snapshot.entities && snapshot.entities.length > 0 && (() => {
                        const entities = snapshot.entities as Array<{ name: string; metrics: Record<string, number>; alive: boolean }>;
                        const allKeys = new Set<string>();
                        entities.forEach(e => Object.keys(e.metrics || {}).forEach(k => allKeys.add(k)));
                        const keys = Array.from(allKeys).slice(0, 6);
                        const thresholds = (snapshot as any)._thresholds as Record<string, number> | undefined;
                        const getStatus = (e: typeof entities[0]) => {
                          if (!thresholds || !e.alive) return { dot: "#6b7280", text: "已淘汰" };
                           const maxRatio = Math.max(...keys.map(k => ((e.metrics || {})[k] || 0) / Math.max(thresholds[k] || 1, 1)));
                          if (keys.some(k => ((e.metrics || {})[k] || 0) <= (thresholds[k] || 0) * 1.5))
                            return { dot: "#ef4444", text: "危急" };
                          if (keys.some(k => ((e.metrics || {})[k] || 0) <= (thresholds[k] || 0) * 2))
                            return { dot: "#f97316", text: "受创" };
                          if (keys.some(k => ((e.metrics || {})[k] || 0) <= (thresholds[k] || 0) * 3))
                            return { dot: "#f59e0b", text: "承压" };
                          if (maxRatio >= 4) return { dot: "#16a34a", text: "强势" };
                          return { dot: "#22c55e", text: "稳定" };
                        };
                        const weightedScore = (e: typeof entities[0]) => {
                          if (!thresholds || !e.metrics) return 0;
                          let num = 0, den = 0;
                          for (const [k, v] of Object.entries(e.metrics)) {
                            const th = thresholds[k] || 100;
                            const w = 1 / Math.max(th, 1);
                            num += (v / 100) * w;
                            den += w;
                          }
                          return den > 0 ? (num / den) * 100 : 0;
                        };
                        return (
                          <div style={{ marginBottom: 16 }}>
                            <div style={{ fontSize: 14, fontWeight: 700, color: "#e2e8f0", marginBottom: 10, borderLeft: "3px solid #22c55e", paddingLeft: 8 }}>实体态势一览</div>
                            <div style={{ background: "#0f172a", borderRadius: 8, overflow: "hidden" }}>
                              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
                                <thead>
                                  <tr style={{ borderBottom: "1px solid #1e293b" }}>
                                    <th style={{ padding: "8px 10px", textAlign: "left", color: "#64748b", fontWeight: 600 }}>实体</th>
                                    {keys.map(k => <th key={k} style={{ padding: "8px 6px", textAlign: "center", color: "#64748b", fontWeight: 500, fontSize: 11 }}>{fmtMetric(k)}</th>)}
                                    <th style={{ padding: "8px 10px", textAlign: "center", color: "#64748b", fontWeight: 600, fontSize: 11 }}>状态</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {entities.map(e => {
                                    const st = getStatus(e);
                                    return (
                                      <tr key={e.name} style={{ borderBottom: "1px solid #1e293b" }}>
                                        <td style={{ padding: "7px 10px", color: e.alive ? "#e2e8f0" : "#475569", fontWeight: 500 }}>{e.name}</td>
                                        {keys.map(k => {
                                          const val = e.metrics?.[k];
                                          const th = thresholds?.[k];
                                          const warn = th != null && val != null && val <= th * 1.5;
                                          const crit = th != null && val != null && val <= th;
                                          return (
                                            <td key={k} style={{ padding: "7px 4px", textAlign: "center", color: crit ? "#f87171" : warn ? "#f59e0b" : "#94a3b8", fontWeight: crit ? 700 : 400 }}>
                                              {val != null ? val : "-"}
                                            </td>
                                          );
                                        })}
                                        <td style={{ padding: "7px 10px", textAlign: "center" }}>
                                          <span style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 11 }}>
                                            <span style={{ width: 6, height: 6, borderRadius: "50%", background: st.dot, display: "inline-block", flexShrink: 0 }} />
                                            <span style={{ color: st.dot }}>{st.text}</span>
                                          </span>
                                        </td>
                                      </tr>
                                    );
                                  })}
                                </tbody>
                              </table>
                            </div>
                          </div>
                        );
                      })()}

                      {/* ── 趋势折线图 ── */}
                      {trendSnapshots.length >= 2 && snapshot.entities && snapshot.entities.length > 0 && (() => {
                        const thresholds = (snapshot as any)._thresholds as Record<string, number> | undefined;
                        const colors = ["#3b82f6","#ef4444","#22c55e","#f59e0b","#a78bfa","#06b6d4","#f97316","#ec4899","#84cc16","#14b8a6","#e11d48","#8b5cf6","#10b981","#f43f5e","#0ea5e9","#d946ef","#65a30d","#0891b2","#be123c","#7c3aed","#059669","#e11d48","#0284c7","#c026d3","#4d7c0f","#0e7490","#9f1239"];
                        const allEntities = (snapshot.entities as Array<{name:string,metrics:Record<string,number>,alive:boolean}>);
                        const chartH = 200; const padL = 60; const padR = 30; const padB = 30; const padT = 10;
                        const svgW = 800; const svgH = chartH + padB + padT;
                        const plotW = svgW - padL - padR;
                        const plotH = chartH;
                        const rounds = trendSnapshots.map(s => s.round);
                        const minR = Math.min(...rounds); const maxR = Math.max(...rounds);
                        const xScale = (r: number) => padL + ((r - minR) / Math.max(maxR - minR, 1)) * plotW;
                        // Compute weighted scores for all entities across all rounds
                        const entityScores: Record<string, Array<{round:number,score:number}>> = {};
                        for (const ts of trendSnapshots) {
                          for (const ent of ts.entities) {
                            if (!entityScores[ent.name]) entityScores[ent.name] = [];
                            let num = 0, den = 0;
                            for (const [k,v] of Object.entries(ent.metrics || {})) {
                              const th = thresholds?.[k] || 100;
                              const w = 1 / Math.max(th, 1);
                              num += (v / 100) * w;
                              den += w;
                            }
                            entityScores[ent.name].push({round: ts.round, score: den > 0 ? (num/den)*100 : 0});
                          }
                        }
                        const allScores = Object.values(entityScores).flatMap(a => a.map(s => s.score));
                        const minScore = Math.min(...allScores, 0);
                        const maxScore = Math.max(...allScores, 100);
                        const yScale = (s: number) => padT + plotH - ((s - minScore) / Math.max(maxScore - minScore, 1)) * plotH;
                        return (
                          <div style={{ marginBottom: 16 }}>
                            <div style={{ fontSize: 14, fontWeight: 700, color: "#e2e8f0", marginBottom: 10, borderLeft: "3px solid #8b5cf6", paddingLeft: 8 }}>综合得分趋势</div>
                            <div style={{ overflowX: "auto", background: "#0f172a", borderRadius: 8, padding: 8 }}>
                              <svg width={svgW} height={svgH} style={{ display: "block" }}>
                                {/* Grid */}
                                {[0,1,2,3,4].map(i => { const y = padT + (i/4)*plotH; const v = maxScore - (i/4)*(maxScore-minScore); return <line key={i} x1={padL} y1={y} x2={svgW-padR} y2={y} stroke="#1e293b" strokeWidth={1} />; })}
                                {/* Y labels */}
                                {[0,1,2,3,4].map(i => { const y = padT + (i/4)*plotH; const v = maxScore - (i/4)*(maxScore-minScore); return <text key={i} x={padL-8} y={y+4} textAnchor="end" fill="#64748b" fontSize={9}>{v.toFixed(0)}</text>; })}
                                {/* X labels */}
                                {trendSnapshots.map(s => { const x = xScale(s.round); return <text key={s.round} x={x} y={svgH-8} textAnchor="middle" fill="#64748b" fontSize={9}>R{s.round}</text>; })}
                                {/* Lines */}
                                {Object.entries(entityScores).map(([name, points], ei) => {
                                  if (points.length < 2) return null;
                                  const d = points.map((p, i) => `${i===0?'M':'L'}${xScale(p.round).toFixed(1)},${yScale(p.score).toFixed(1)}`).join(' ');
                                  const s = points[points.length-1];
                                  const color = colors[ei % colors.length];
                                  return (
                                    <g key={name}>
                                      <path d={d} fill="none" stroke={color} strokeWidth={1.5} strokeOpacity={0.7} />
                                      {points.map((p,i) => <circle key={i} cx={xScale(p.round)} cy={yScale(p.score)} r={i===points.length-1?3:1.5} fill={i===points.length-1?color:"#1e293b"} stroke={color} strokeWidth={1} />)}
                                      <text x={xScale(s.round)+5} y={yScale(s.score)+4} fill={color} fontSize={9}>{name.length>6?name.slice(0,6)+"..":name}</text>
                                    </g>
                                  );
                                })}
                                {/* Legend */}
                                <text x={svgW-padR} y={padT+8} textAnchor="end" fill="#64748b" fontSize={9}>{rounds.length} rounds</text>
                              </svg>
                            </div>
                          </div>
                        );
                      })()}

                    </>
                  ) : (
                    <div style={{ color: "#64748b", textAlign: "center", paddingTop: 60 }}>
                      {selected?.status === "complete" ? "✅ 推演已完成，请查看「报告」Tab"
                        : selected?.status ? (["simulating", "reporting"].includes(selected.status) ? "⏳ 等待首轮推演数据..."
                        : "推演启动后将显示实时态势")
                        : "📌 请选择会话并启动推演"}
                    </div>
                  )}
                </div>
              )}

              {mainTab === "timeline" && (
                <div style={{ padding: 16, color: "#cbd5e1", fontSize: 13, display: "flex", flexDirection: "column", height: "100%" }}>
                  <div style={{ display: "flex", gap: 6, marginBottom: 12 }}>
                    {(["timeline", "causal"] as const).map(v => (
                      <button key={v} onClick={() => setTimelineView(v)} style={{ padding: "3px 12px", borderRadius: 6, fontSize: 13, cursor: "pointer", border: "1px solid #334155", background: timelineView === v ? "#3b82f6" : "#0f172a", color: timelineView === v ? "#fff" : "#94a3b8" }}>{v === "timeline" ? "时间线" : "因果图"}</button>
                    ))}
                  </div>
                  <div style={{ flex: 1, overflow: "auto" }}>
                  {timelineView === "timeline" ? (
                  timeline && (timeline.timelines.length > 0 || timeline.sequence.length > 0) ? (
                    <>
                      <div style={{ marginBottom: 18 }}>
                        <div style={{ fontSize: 13, fontWeight: 700, color: "#60a5fa", marginBottom: 6, borderLeft: "3px solid #3b82f6", paddingLeft: 8 }}>
                          智能体行动时间线
                        </div>
                        {timeline.timelines.map((t, i) => {
                          const hasFsm = t.actions.some(a => a.driver === "fsm");
                          const canOverride = selected?.status === "simulating";
                          return (
                          <div key={i} style={{ marginBottom: 10, background: "#0f172a", borderRadius: 6, padding: 8 }}>
                            <div style={{ fontWeight: 600, display: "flex", alignItems: "center", gap: 8 }}>
                              <span>{t.agent_name}</span>
                              {hasFsm && canOverride && (
                                <button onClick={() => { setOvAgent(ovAgent === t.agent_name ? null : t.agent_name); setOvAction(""); }}
                                  title="FSM 接管中，可强制指定该角色下一步动作"
                                  style={{ fontSize: 11, padding: "1px 8px", borderRadius: 6, cursor: "pointer", border: "1px solid #374151", background: "#1e293b", color: "#fbbf24" }}>⚙ 干预</button>
                              )}
                            </div>
                            {ovAgent === t.agent_name && (
                              <div style={{ display: "flex", flexWrap: "wrap", gap: 4, margin: "6px 0", background: "#1e293b", borderRadius: 6, padding: 6 }}>
                                <input value={ovAction} onChange={e => setOvAction(e.target.value)} placeholder="强制动作(如 attack)" style={{ flex: 1, minWidth: 100, height: 26, fontSize: 12 }} />
                                <input value={ovTarget} onChange={e => setOvTarget(e.target.value)} placeholder="目标(可选)" list="ov-ents" style={{ width: 90, height: 26, fontSize: 12 }} />
                                <input type="number" min={0} max={1} step={0.1} value={ovIntensity} onChange={e => setOvIntensity(Number(e.target.value))} title="强度" style={{ width: 56, height: 26, fontSize: 12 }} />
                                <input type="number" min={1} max={20} value={ovRounds} onChange={e => setOvRounds(Math.max(1, Number(e.target.value) || 1))} title="轮数" style={{ width: 48, height: 26, fontSize: 12 }} />
                                <button onClick={() => submitFsmOverride(t.agent_name)} style={{ height: 26, fontSize: 12, padding: "0 10px", borderRadius: 6, cursor: "pointer", border: "none", background: "#3b82f6", color: "#fff" }}>强制</button>
                                <datalist id="ov-ents">{(graphData?.nodes || []).map(n => <option key={n.id} value={n.name} />)}</datalist>
                              </div>
                            )}
                            <ul style={{ margin: "4px 0 0", paddingLeft: 18, lineHeight: 1.7 }}>
                              {t.actions.map((a, j) => (
                                <li key={j}>
                                  <span style={{ color: "#a78bfa" }}>{a.action}</span>
                                  {a.driver === "fsm" ? <span style={{ color: "#64748b", fontSize: 11 }}> [FSM]</span>
                                    : a.driver === "forced" ? <span style={{ color: "#fbbf24", fontSize: 11 }}> [强制]</span> : null}
                                  {a.description ? <span> — {a.description}</span> : null}
                                  {a.effect ? <span style={{ marginLeft: 6, fontSize: 11, color: a.effect.includes("-") ? "#f87171" : "#34d399" }}>（{a.effect}）</span> : null}
                                </li>
                              ))}
                            </ul>
                          </div>
                          );
                        })}
                      </div>
                      {timeline.sequence.length > 0 && (
                        <div>
                          <div style={{ fontSize: 13, fontWeight: 700, color: "#e2e8f0", marginBottom: 6, borderLeft: "3px solid #a78bfa", paddingLeft: 8 }}>事件序列（按时间）</div>
                          <ul style={{ margin: 0, paddingLeft: 18, lineHeight: 1.8 }}>
                            {timeline.sequence.map((e, i) => (
                              <li key={i}><span style={{ color: "#94a3b8" }}>{e.agent_name}</span> {e.action}{e.description ? `: ${e.description}` : ""}
                                {e.effect ? <span style={{ marginLeft: 6, fontSize: 11, color: e.effect.includes("-") ? "#f87171" : "#34d399" }}>（{e.effect}）</span> : null}
                              </li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </>
                  ) : (
                    <div style={{ color: "#64748b", textAlign: "center", paddingTop: 60 }}>
                      {selected.status === "complete" ? "暂无行动时序数据" : "推演完成后将生成行动时间线"}
                    </div>
                  )
                  ) : (
                     causal && causal.nodes.length > 0 ? (
                       <>
                         <div style={{ flex: 1, minHeight: 250, marginBottom: 12, background: "#0d1117", borderRadius: 6, position: "relative" }}>
                           <div style={{ position: "absolute", top: 0, left: 0, right: 0, bottom: 0 }}>
                             <ForceGraph3D
                             ref={causalGraphRef}
                             graphData={{
                               nodes: causal.nodes.map(n => ({ id: n.id, name: n.label, group: n.kind })),
                               links: causal.links.map(l => ({ source: l.source, target: l.target, value: l.label })),
                             }}
                             nodeLabel={(n: any) => `${n.name}\n${n.group}`}
                             nodeColor={(n: any) => n.group === "agent" ? "#3b82f6" : n.group === "event" ? "#a78bfa" : "#f59e0b"}
                             linkLabel={(l: any) => String(l.value)}
                             linkDirectionalArrowLength={3}
                             backgroundColor="#0d1117"
                             onNodeClick={(n: any) => setSelectedCausalNode(n ? n.id : null)}
                             />
                           </div>
                           <div style={{ position: "absolute", top: 8, right: 8, display: "flex", flexDirection: "column", gap: 4, zIndex: 10 }}>
                             {[
                               { label: "＋", title: "放大", onClick: () => zoomGraph(causalGraphRef, 0.7) },
                               { label: "−", title: "缩小", onClick: () => zoomGraph(causalGraphRef, 1.4) },
                               { label: "⊡", title: "重置视图（显示全部节点与连线）", onClick: () => resetGraph(causalGraphRef) },
                             ].map(b => (
                               <button key={b.label} title={b.title} onClick={b.onClick}
                                 style={{ width: 28, height: 28, borderRadius: 4, cursor: "pointer", background: "rgba(15,23,42,0.7)", color: "#e2e8f0", border: "1px solid #334155", fontSize: 14, lineHeight: 1, display: "flex", alignItems: "center", justifyContent: "center" }}>
                                 {b.label}
                               </button>
                             ))}
                           </div>
                         </div>
                         {selectedCausalNode && (
                           <div style={{ marginBottom: 12, background: "#0f172a", borderRadius: 6, padding: 10, borderLeft: "3px solid #60a5fa" }}>
                             <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                               <span style={{ fontWeight: 600, color: "#60a5fa", fontSize: 12 }}>
                                 📌 选中：{causal.nodes.find(n => n.id === selectedCausalNode)?.label || selectedCausalNode}
                               </span>
                               <button onClick={() => setSelectedCausalNode(null)} style={{ background: "none", border: "none", color: "#94a3b8", cursor: "pointer", fontSize: 14 }}>✕</button>
                             </div>
                              <div style={{ fontSize: 12, color: "#94a3b8", lineHeight: 1.6 }}>
                                {(() => {
                                  const node = causal.nodes.find(n => n.id === selectedCausalNode);
                                  if (!node) return null;
                                  const descParts: any[] = [];
                                  if (node.kind) descParts.push(<div key="kind">类型：{node.kind}</div>);
                                  if (node.desc) descParts.push(<div key="desc">{node.desc}</div>);
                                  // Collect connected nodes by direction
                                  const relatedLinks = causal.links.filter(l => l.source === selectedCausalNode || l.target === selectedCausalNode);
                                  if (relatedLinks.length === 0) return descParts;
                                  const incomingLinks = relatedLinks.filter(l => l.target === selectedCausalNode);
                                  const outgoingLinks = relatedLinks.filter(l => l.source === selectedCausalNode);
                                  // Helper: get top-5 connected nodes sorted by link count
                                  const getTopNodes = (links: typeof relatedLinks, pickId: (l: typeof relatedLinks[0]) => string, limit: number) => {
                                    const nodeIds = new Set(links.map(pickId));
                                    const scored = Array.from(nodeIds).map(id => {
                                      const n = causal.nodes.find(nn => nn.id === id);
                                      const count = links.filter(l => pickId(l) === id).length;
                                      return { node: n, count };
                                    }).filter(x => x.node).sort((a, b) => b.count - a.count).slice(0, limit);
                                    return scored;
                                  };
                                  // Incoming nodes (source → selected)
                                  if (incomingLinks.length > 0) {
                                    const topIn = getTopNodes(incomingLinks, l => l.source, 5);
                                    descParts.push(<div key="in-title" style={{ marginTop: 6, color: "#a78bfa", fontWeight: 600 }}>──── 来源（{topIn.length} 个节点指向此处）</div>);
                                    topIn.forEach((x, i) => {
                                      const lbl = x.node!.label + (x.node!.desc ? ` — ${x.node!.desc.slice(0, 80)}` : "");
                                      descParts.push(<div key={`in-${i}`} style={{ paddingLeft: 8 }}>• [{x.node!.kind}] {lbl}</div>);
                                    });
                                  }
                                  // Outgoing nodes (selected → target)
                                  if (outgoingLinks.length > 0) {
                                    const topOut = getTopNodes(outgoingLinks, l => l.target, 5);
                                    descParts.push(<div key="out-title" style={{ marginTop: 6, color: "#60a5fa", fontWeight: 600 }}>──── 去向（指向 {topOut.length} 个节点）</div>);
                                    topOut.forEach((x, i) => {
                                      const lbl = x.node!.label + (x.node!.desc ? ` — ${x.node!.desc.slice(0, 80)}` : "");
                                      descParts.push(<div key={`out-${i}`} style={{ paddingLeft: 8 }}>• [{x.node!.kind}] {lbl}</div>);
                                    });
                                  }
                                  return descParts;
                                })()}
                              </div>
                           </div>
                         )}
                         <div>
                           <div style={{ fontSize: 13, fontWeight: 700, color: "#f87171", marginBottom: 6, borderLeft: "3px solid #ef4444", paddingLeft: 8 }}>因果归因（源 → 目标 累计指标影响，负=致衰）</div>
                           <ul style={{ margin: 0, paddingLeft: 18, lineHeight: 1.8 }}>
                             {causal.summary.map((s, i) => (
                               <li key={i}><span style={{ color: "#94a3b8" }}>{s.source}</span> → <span style={{ color: "#94a3b8" }}>{s.target}</span>: {s.metric}{s.amount >= 0 ? "+" : ""}{s.amount}</li>
                             ))}
                           </ul>
                         </div>
                       </>
                    ) : (
                      <div style={{ color: "#64748b", textAlign: "center", paddingTop: 60 }}>
                        {selected.status === "complete" ? "暂无因果数据" : "推演完成后将生成因果图"}
                      </div>
                    )
                  )}
                </div>
                </div>
              )}

              {mainTab === "logs" && (
                <div ref={logsRef} style={{ padding: 8, fontSize: 12 }}>
                  {logs.length === 0 && (
                    <div style={{ color: "#94a3b8", textAlign: "center", padding: 10 }}>暂无日志</div>
                  )}
                  {logs.map((l, i) => (
                    <div key={i} style={{ padding: "1px 0", color: "#94a3b8", fontFamily: "monospace" }}>
                      <span style={{ color: "#3b82f6", marginRight: 8 }}>[{l.phase}]</span>
                      {l.message}
                    </div>
                  ))}
                </div>
              )}

              {mainTab === "optimize" && (
                <div style={{ padding: 16, color: "#cbd5e1", fontSize: 13 }}>
                  {optRunning && optProgress && (
                    <div style={{ marginBottom: 16 }}>
                      <div style={{ marginBottom: 4 }}>
                        进行中：{optProgress.current}（{optProgress.done}/{optProgress.total}，当前最高胜分 {optProgress.best_win.toFixed(2)}）
                      </div>
                      <div style={{ height: 8, background: "#0f172a", borderRadius: 4, overflow: "hidden" }}>
                        <div style={{ height: "100%", width: `${optProgress.total ? (optProgress.done / optProgress.total * 100) : 0}%`, background: "#3b82f6" }} />
                      </div>
                    </div>
                  )}
                  {!optReport && !optRunning && (
                    <div style={{ color: "#64748b", textAlign: "center", paddingTop: 60 }}>
                      在左侧启用“策略优化器”，配置胜利条件与多个方案后点“启动优化”。
                    </div>
                  )}
                  {optReport && (
                    <>
                      {optReport.cancelled && (
                        <div style={{ color: "#f59e0b", marginBottom: 8 }}>
                          ⚠ 优化已取消，以下为已完成部分（{optReport.completed_runs}/{optReport.total_runs}）
                        </div>
                      )}
                      {optReport.recommended && (
                        <div style={{ marginBottom: 16, background: "#0f172a", border: "1px solid #3b82f6", borderRadius: 8, padding: 12 }}>
                          <div style={{ fontSize: 13, fontWeight: 700, color: "#60a5fa", marginBottom: 4 }}>🏆 推荐方案：{optReport.recommended.name}</div>
                          <div style={{ fontSize: 13 }}>
                            胜率 {(optReport.recommended.win_mean * 100).toFixed(0)}%
                            （95%CI {(optReport.recommended.win_ci95[0] * 100).toFixed(0)}–{(optReport.recommended.win_ci95[1] * 100).toFixed(0)}%）
                            · 成功率 {(optReport.recommended.success_rate * 100).toFixed(0)}%
                             · 成本 {optReport.recommended.cost_mean.toFixed(2)}
                           </div>
                           {optReport.recommendation_rationale && (
                             <div style={{ fontSize: 13, color: "#94a3b8", marginTop: 6, lineHeight: 1.7 }}>
                               {optReport.recommendation_rationale}
                             </div>
                           )}
                         </div>
                      )}
                      {optReport.scenarios && optReport.scenarios.length > 0 && (
                        <div style={{ marginBottom: 16 }}>
                          <div style={{ fontSize: 13, fontWeight: 700, color: "#e2e8f0", marginBottom: 6 }}>胜率 / 成本 散点（帕累托前沿高亮）</div>
                          <svg width={360} height={300} style={{ background: "#0f172a", borderRadius: 8 }}>
                            <line x1={40} y1={260} x2={340} y2={260} stroke="#334155" />
                            <line x1={40} y1={20} x2={40} y2={260} stroke="#334155" />
                            {optReport.scenarios.map((s: any, i: number) => {
                              const cx = 40 + s.cost_mean * 300;
                              const cy = 260 - s.win_mean * 240;
                              return (
                                <g key={i}>
                                  <circle cx={cx} cy={cy} r={6} fill={s.is_pareto ? "#34d399" : "#64748b"} stroke="#0f172a" />
                                  <text x={cx + 8} y={cy + 4} fill="#cbd5e1" fontSize={10}>{s.name}</text>
                                </g>
                              );
                            })}
                            <text x={190} y={285} textAnchor="middle" fill="#94a3b8" fontSize={12}>成本 (Cost) →</text>
                            <text x={14} y={140} textAnchor="middle" fill="#94a3b8" fontSize={12} transform="rotate(-90, 14, 140)">胜率 (Win Rate) →</text>
                          </svg>
                        </div>
                      )}
                      <div style={{ fontSize: 13, fontWeight: 700, color: "#e2e8f0", marginBottom: 6 }}>各方案统计</div>
                      {optReport.scenarios && optReport.scenarios.map((s: any, i: number) => (
                        <div key={i} style={{ marginBottom: 8, background: "#0f172a", borderRadius: 6, padding: 8, borderLeft: `3px solid ${s.is_pareto ? "#34d399" : "#475569"}` }}>
                          <div style={{ fontWeight: 600 }}>{s.name} {s.is_pareto && <span style={{ fontSize: 11, color: "#34d399" }}>（帕累托）</span>}</div>
                          <div style={{ fontSize: 13, color: "#94a3b8" }}>
                            胜率 {(s.win_mean * 100).toFixed(0)}% ± {((s.win_ci95 ? (s.win_ci95[1] - s.win_mean) : 0) * 100).toFixed(0)}%
                            · 成功率 {(s.success_rate * 100).toFixed(0)}%
                            · 成本 {s.cost_mean.toFixed(2)}
                            · {s.runs} 次
                          </div>
                          {s.directive && <div style={{ fontSize: 12, color: "#64748b", marginTop: 2 }}>指令：{s.directive}</div>}
                        </div>
                      ))}
                    </>
                  )}
                </div>
              )}

              {mainTab === "token" && (
                <div style={{ padding: 16, color: "#cbd5e1", fontSize: 13, overflowY: "auto" }}>
                  {tokenData ? (
                    <>
                      {/* 总览卡片 */}
                      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))", gap: 10, marginBottom: 20 }}>
                        {(() => {
                          const fmt = (n: number) => n < 10000 ? `${n}` : n < 1_000_000 ? `${(n / 1000).toFixed(1)}K` : `${(n / 1_000_000).toFixed(2)}M`;
                          const t = (n: number) => `${fmt(n)} (入${fmt(tokenData.total_prompt_tokens)}/出${fmt(tokenData.total_completion_tokens)})`;
                          return [
                          { label: "总 Tokens", value: fmt(tokenData.total_tokens), color: "#3b82f6" },
                          { label: "输入", value: fmt(tokenData.total_prompt_tokens), color: "#8b5cf6" },
                          { label: "输出", value: fmt(tokenData.total_completion_tokens), color: "#06b6d4" },
                          { label: "输入/输出比", value: tokenData.total_prompt_tokens > 0 ? `1:${(tokenData.total_completion_tokens / tokenData.total_prompt_tokens).toFixed(2)}` : "N/A", color: "#f59e0b" },
                        ].map(c => (
                          <div key={c.label} style={{ background: "#0f172a", borderRadius: 8, padding: 12, borderLeft: `3px solid ${c.color}` }}>
                            <div style={{ fontSize: 11, color: "#94a3b8", marginBottom: 4 }}>{c.label}</div>
                            <div style={{ fontSize: 18, fontWeight: 700, color: c.color }}>{c.value}</div>
                          </div>
                        ))})()}
                      </div>

                      {/* 各阶段分布 */}
                      {tokenData.phases && Object.keys(tokenData.phases).length > 0 && (
                        <div style={{ marginBottom: 20 }}>
                          <div style={{ fontSize: 14, fontWeight: 700, color: "#e2e8f0", marginBottom: 10, borderLeft: "3px solid #3b82f6", paddingLeft: 8 }}>各阶段分布</div>
                          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                            {Object.entries(tokenData.phases).map(([phase, pdata]) => (
                              <div key={phase} style={{ display: "flex", alignItems: "center", gap: 8 }}>
                                <span style={{ width: 80, fontSize: 12, color: "#94a3b8", textAlign: "right", flexShrink: 0 }}>{phase === "ontology" ? "本体生成" : phase === "quantify" ? "量化识别" : phase === "graph" ? "图谱构建" : phase === "agents" ? "智能体工厂" : phase === "simulation" ? "模拟推演" : phase === "report" ? "报告生成" : phase === "resume" ? "续推恢复" : phase}</span>
                                <div style={{ flex: 1, height: 20, background: "#0f172a", borderRadius: 4, overflow: "hidden", display: "flex" }}>
                                   {tokenData.total_tokens > 0 && (
                                    <>
                                      <div style={{ height: "100%", background: "#8b5cf6", width: `${(pdata.prompt / tokenData.total_tokens * 100).toFixed(1)}%` }} title={`输入 ${pdata.prompt.toLocaleString()}`} />
                                      <div style={{ height: "100%", background: "#06b6d4", width: `${(pdata.completion / tokenData.total_tokens * 100).toFixed(1)}%` }} title={`输出 ${pdata.completion.toLocaleString()}`} />
                                    </>
                                  )}
                                </div>
                                <span style={{ width: 60, fontSize: 11, color: "#64748b", textAlign: "left", flexShrink: 0 }}>{pdata.total < 10000 ? pdata.total : pdata.total < 1_000_000 ? (pdata.total/1000).toFixed(1) + "K" : (pdata.total/1_000_000).toFixed(2) + "M"}</span>
                              </div>
                            ))}
                          </div>
                          <div style={{ display: "flex", gap: 16, marginTop: 8, fontSize: 11, color: "#64748b" }}>
                            <span><span style={{ color: "#8b5cf6" }}>■</span> 输入</span>
                            <span><span style={{ color: "#06b6d4" }}>■</span> 输出</span>
                          </div>
                        </div>
                      )}

                      {/* 轮次柱状图 */}
                      {tokenData.rounds && Object.keys(tokenData.rounds).length > 0 && (
                        <div style={{ marginBottom: 20 }}>
                          <div style={{ fontSize: 14, fontWeight: 700, color: "#e2e8f0", marginBottom: 10, borderLeft: "3px solid #f59e0b", paddingLeft: 8 }}>Token 消耗趋势 (每轮)</div>
                           {(() => {
                             const rounds = Object.entries(tokenData.rounds);
                             if (rounds.length === 0) return null;
                             const maxTotal = Math.max(...rounds.map(([, r]) => r.total), 1);
                             const barW = Math.max(12, Math.min(40, 800 / rounds.length));
                             const svgH = 160; const svgW = rounds.length * (barW + 6) + 40;
                             const chartH = 120; const padL = 50; const padB = 30;
                             // Dynamic label skipping to avoid overlap
                             const labelEvery = rounds.length <= 10 ? 1
                               : rounds.length <= 20 ? 2
                               : rounds.length <= 50 ? 5
                               : 10;
                            return (
                              <div style={{ overflowX: "auto" }}>
                                <svg width={svgW} height={svgH} style={{ display: "block" }}>
                                  {/* Y axis labels */}
                                  {[0, 1, 2, 3, 4].map(i => {
                                    const y = chartH - (i / 4) * chartH + 10;
                                    const val = maxTotal < 10000 ? (maxTotal * i / 4).toFixed(0)
                                      : maxTotal < 1_000_000 ? ((maxTotal / 1000) * i / 4).toFixed(1) + "K"
                                      : ((maxTotal / 1_000_000) * i / 4).toFixed(1) + "M";
                                    return <text key={i} x={padL - 8} y={y + 4} textAnchor="end" fill="#64748b" fontSize={10}>{val}</text>;
                                  })}
                                  {/* Grid lines */}
                                  {[0, 1, 2, 3, 4].map(i => {
                                    const y = chartH - (i / 4) * chartH + 10;
                                    return <line key={i} x1={padL} y1={y} x2={svgW} y2={y} stroke="#1e293b" strokeWidth={1} />;
                                  })}
                                  {rounds.map(([rnd, rdata], idx) => {
                                    const x = padL + idx * (barW + 6);
                                    const hPrompt = maxTotal > 0 ? (rdata.prompt / maxTotal) * chartH : 0;
                                    const hCompl = maxTotal > 0 ? (rdata.completion / maxTotal) * chartH : 0;
                                    const yBase = chartH + 10;
                                    return (
                                      <g key={rnd}>
                                        <rect x={x} y={yBase - hPrompt - hCompl} width={barW} height={hPrompt + hCompl} fill="#1e293b" rx={2} />
                                        <rect x={x} y={yBase - hPrompt - hCompl} width={barW} height={hPrompt} fill="#8b5cf6" rx={2} />
                                        <rect x={x} y={yBase - hCompl} width={barW} height={hCompl} fill="#06b6d4" rx={2} />
                                        {idx % labelEvery === 0 && (
                                          <text x={x + barW / 2} y={yBase + 14} textAnchor="middle" fill="#64748b" fontSize={9}>R{rnd}</text>
                                        )}
                                        <title>{`R${rnd}: 入${rdata.prompt.toLocaleString()} 出${rdata.completion.toLocaleString()} 合计${rdata.total.toLocaleString()}`}</title>
                                      </g>
                                    );
                                  })}
                                </svg>
                              </div>
                            );
                          })()}
                        </div>
                      )}
                    </>
                  ) : (
                    <div style={{ color: "#64748b", textAlign: "center", paddingTop: 60 }}>
                      {selected?.status && RUNNING_SET.has(selected.status) ? "等待 LLM 调用统计..." : "暂无 Token 统计数据"}
                    </div>
                  )}
                </div>
              )}
            </div>

            {selected.status === "simulating" && (
              <div style={{ display: "flex", gap: 6, padding: "6px 12px", borderTop: "1px solid #374151", background: "#1e293b" }}>
                <input
                  style={{ flex: 1, height: 28, fontSize: 13, width: "100%" }}
                  placeholder="输入干预指令（例如：全体转向保守策略）"
                  value={interventionText}
                  onChange={e => setInterventionText(e.target.value)}
                  onKeyDown={e => { if (e.key === "Enter") sendIntervention(); }}
                />
                <button
                  className="btnSmall btnSmallPrimary"
                  style={{ height: 28, fontSize: 12 }}
                  onClick={sendIntervention}
                  disabled={sending || !interventionText.trim()}
                >
                  {sending ? "发送中..." : "发送干预"}
                </button>
              </div>
            )}
          </>
        ) : (
          <div style={{ display: "flex", alignItems: "center", justifyContent: "center", height: "100%", color: "#94a3b8", fontSize: 14 }}>
            请选择一个推演会话以开始
          </div>
        )}
      </div>

      {/* ── P1b 集成推演结果模态框 ── */}
      {showEnsResult && ensJob?.result && (
        <div style={{ position: "fixed", inset: 0, background: "rgba(0,0,0,0.6)", zIndex: 100, display: "flex", alignItems: "center", justifyContent: "center" }} onClick={() => setShowEnsResult(false)}>
          <div style={{ background: "#0f172a", borderRadius: 12, padding: 20, width: 880, maxWidth: "92vw", maxHeight: "86vh", overflow: "auto", border: "1px solid #334155" }} onClick={e => e.stopPropagation()}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
              <h2 style={{ margin: 0, fontSize: 17, color: "#e2e8f0" }}>
                🎲 集成推演聚合
                {ensJob.status === "cancelled" && <span style={{ fontSize: 13, color: "#fbbf24", marginLeft: 8 }}>（已取消——仅聚合已完成运行）</span>}
              </h2>
              <button onClick={() => setShowEnsResult(false)} style={{ background: "none", border: "none", color: "#94a3b8", cursor: "pointer", fontSize: 20 }}>✕</button>
            </div>

            {(() => {
              const res = ensJob.result!;
              const c = res.consensus || {} as EnsembleConsensus;
              const hv = new Set(c.high_variance || []);
              return (
                <>
                  {/* ── 共识摘要 ── */}
                  <div style={{ background: "#0f172a", border: "1px solid #334155", borderLeft: "3px solid #3b82f6", borderRadius: 8, padding: 12, marginBottom: 14 }}>
                    <div style={{ fontSize: 14, fontWeight: 700, color: "#e2e8f0", marginBottom: 8 }}>
                      ⚖️ 共识（{c.n_runs ?? res.runs?.length ?? "?"} 次运行聚合）
                    </div>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 8 }}>
                      {(c.stable_winners || []).map(w => (
                        <span key={`ew-${w}`} style={{ background: "#052e16", color: "#4ade80", border: "1px solid #16a34a", borderRadius: 6, padding: "2px 10px", fontSize: 13 }}>🏆 {w} 一致达标</span>
                      ))}
                      {(c.stable_eliminated || []).map(w => (
                        <span key={`ee-${w}`} style={{ background: "#1e293b", color: "#94a3b8", border: "1px solid #475569", borderRadius: 6, padding: "2px 10px", fontSize: 13 }}>💀 {w} 一致淘汰</span>
                      ))}
                      {(c.high_variance || []).map(w => (
                        <span key={`ev-${w}`} style={{ background: "#422006", color: "#fde68a", border: "1px solid #a16207", borderRadius: 6, padding: "2px 10px", fontSize: 13 }}>⚠ {w} 高方差</span>
                      ))}
                      {(c.stable_winners || []).length === 0 && (c.stable_eliminated || []).length === 0 && (c.high_variance || []).length === 0 && (
                        <span style={{ fontSize: 13, color: "#64748b" }}>无跨运行一致的达标/淘汰方</span>
                      )}
                    </div>
                    {c.headline && <div style={{ fontSize: 13, color: "#cbd5e1", marginBottom: 6 }}>{c.headline}</div>}
                    {c.note && <div style={{ fontSize: 11, color: "#64748b", lineHeight: 1.6 }}>ℹ️ {c.note}</div>}
                  </div>

                  {/* ── 实体统计（按 win_score 均值降序，后端已排序） ── */}
                  {(res.entities || []).length > 0 && (
                    <div style={{ marginBottom: 14 }}>
                      <div style={{ fontSize: 14, fontWeight: 700, color: "#e2e8f0", marginBottom: 8, borderLeft: "3px solid #8b5cf6", paddingLeft: 8 }}>实体分布统计</div>
                      <div style={{ overflowX: "auto" }}>
                        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
                          <thead>
                            <tr style={{ color: "#94a3b8", textAlign: "left" }}>
                              {["实体", "参与运行", "win_score 均值", "极差", "达标率", "淘汰率", "跨运行判定"].map(h => (
                                <th key={h} style={{ padding: "6px 8px", borderBottom: "1px solid #334155", fontWeight: 600, whiteSpace: "nowrap" }}>{h}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {res.entities.map(e => (
                              <tr key={e.name} style={{ color: "#e2e8f0" }}>
                                <td style={{ padding: "6px 8px", borderBottom: "1px solid #1e293b", fontWeight: 600 }}>{e.name}</td>
                                <td style={{ padding: "6px 8px", borderBottom: "1px solid #1e293b" }}>{e.runs}</td>
                                <td style={{ padding: "6px 8px", borderBottom: "1px solid #1e293b" }}>{e.win_score_mean.toFixed(3)}<span style={{ color: "#64748b" }}>（{e.win_score_min.toFixed(2)}~{e.win_score_max.toFixed(2)}）</span></td>
                                <td style={{ padding: "6px 8px", borderBottom: "1px solid #1e293b", color: e.win_score_spread >= 0.15 ? "#fbbf24" : "#94a3b8" }}>{e.win_score_spread.toFixed(3)}</td>
                                <td style={{ padding: "6px 8px", borderBottom: "1px solid #1e293b" }}>{(e.success_rate * 100).toFixed(0)}%</td>
                                <td style={{ padding: "6px 8px", borderBottom: "1px solid #1e293b" }}>{(e.elimination_rate * 100).toFixed(0)}%</td>
                                <td style={{ padding: "6px 8px", borderBottom: "1px solid #1e293b", whiteSpace: "nowrap" }}>
                                  {e.stable_winner ? <span style={{ color: "#4ade80" }}>🏆 一致达标</span>
                                    : e.stable_eliminated ? <span style={{ color: "#94a3b8" }}>💀 一致淘汰</span>
                                    : hv.has(e.name) ? <span style={{ color: "#fbbf24" }}>⚠ 高方差（待验证）</span>
                                    : <span style={{ color: "#64748b" }}>—</span>}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <div style={{ fontSize: 11, color: "#64748b", marginTop: 6 }}>
                        注：win_score 为各胜利指标相对阈值的平均逼近度（0-1 连续分），不是胜负判据——高分≠获胜；达标与否以规则包阈值判定为准。
                      </div>
                    </div>
                  )}

                  {/* ── 各次运行裁决摘要 ── */}
                  {(res.runs || []).length > 0 && (
                    <div style={{ marginBottom: 14 }}>
                      <div style={{ fontSize: 14, fontWeight: 700, color: "#e2e8f0", marginBottom: 8, borderLeft: "3px solid #f59e0b", paddingLeft: 8 }}>各次运行裁决</div>
                      {res.runs.map(r => (
                        <div key={r.run} style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8, padding: "8px 12px", marginBottom: 6, fontSize: 12 }}>
                          <div style={{ display: "flex", flexWrap: "wrap", gap: 6, alignItems: "center", marginBottom: 4 }}>
                            <span style={{ fontWeight: 700, color: "#cbd5e1" }}>第 {r.run} 次</span>
                            <span style={{ color: r.quantified ? "#4ade80" : "#94a3b8", background: "#1e293b", borderRadius: 4, padding: "1px 6px", fontSize: 11 }}>{r.quantified ? "量化" : "叙事（无裁决）"}</span>
                            {(r.winners || []).map(w => <span key={`rw-${r.run}-${w}`} style={{ color: "#4ade80" }}>🏆 {w}</span>)}
                            {(r.eliminated || []).map(w => <span key={`re-${r.run}-${w}`} style={{ color: "#94a3b8" }}>💀 {w}</span>)}
                            {(r.not_met || []).length > 0 && <span style={{ color: "#64748b" }}>未达标：{r.not_met.join("、")}</span>}
                          </div>
                          {(r.summary || r.conclusion) && (
                            <div style={{ color: "#94a3b8", lineHeight: 1.6, maxHeight: 84, overflow: "auto", whiteSpace: "pre-wrap" }}>
                              {r.summary || r.conclusion}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}

                  {/* ── 失败/异常运行 ── */}
                  {(res.errors || []).length > 0 && (
                    <div style={{ marginBottom: 14 }}>
                      <div style={{ fontSize: 14, fontWeight: 700, color: "#fca5a5", marginBottom: 8, borderLeft: "3px solid #ef4444", paddingLeft: 8 }}>未产出报告的运行（不影响其余运行聚合）</div>
                      {res.errors!.map((er, i) => (
                        <div key={i} style={{ fontSize: 12, color: "#fca5a5", marginBottom: 4 }}>
                          第 {er.run} 次（{er.status}）：{er.error || "未知原因"}
                        </div>
                      ))}
                    </div>
                  )}

                  {/* ── 子会话跳转 ── */}
                  {(res.session_ids || []).length > 0 && (
                    <div>
                      <div style={{ fontSize: 12, color: "#64748b", marginBottom: 6 }}>子会话（点击在右侧查看详情）：</div>
                      <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                        {res.session_ids!.map((sid, i) => (
                          <button
                            key={sid}
                            onClick={() => { selectSession(sid); setShowEnsResult(false); }}
                            style={{ ...btn, fontSize: 12 }}
                            title={sid}
                          >
                            运行 {i + 1} · {sid.slice(0, 8)}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              );
            })()}
          </div>
        </div>
      )}

      {/* ── Settings Overlay ── */}
      {showSettings && (
        <div style={{ position: "fixed", inset: 0, background: "rgba(0,0,0,0.6)", zIndex: 100, display: "flex", alignItems: "center", justifyContent: "center" }} onClick={() => setShowSettings(false)}>
          <div style={{ background: "#0f172a", borderRadius: 12, padding: 24, width: 520, maxHeight: "80vh", overflow: "auto", border: "1px solid #334155" }} onClick={e => e.stopPropagation()}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16 }}>
              <h2 style={{ margin: 0, fontSize: 18 }}>LLM / 嵌入模型配置</h2>
              <button onClick={() => setShowSettings(false)} style={{ background: "none", border: "none", color: "#94a3b8", cursor: "pointer", fontSize: 20 }}>✕</button>
            </div>

            {/* Tabs */}
            <div style={{ display: "flex", gap: 4, marginBottom: 16 }}>
              <button onClick={() => setSettingsTab("llm")} style={{ flex: 1, padding: "6px 0", borderRadius: 6, border: "1px solid #334155", background: settingsTab === "llm" ? "#3b82f6" : "#0f172a", color: settingsTab === "llm" ? "#fff" : "#94a3b8", cursor: "pointer", fontSize: 13 }}>LLM 对话模型</button>
              <button onClick={() => setSettingsTab("embed")} style={{ flex: 1, padding: "6px 0", borderRadius: 6, border: "1px solid #334155", background: settingsTab === "embed" ? "#3b82f6" : "#0f172a", color: settingsTab === "embed" ? "#fff" : "#94a3b8", cursor: "pointer", fontSize: 13 }}>嵌入模型</button>
              <button onClick={() => setSettingsTab("engine")} style={{ flex: 1, padding: "6px 0", borderRadius: 6, border: "1px solid #334155", background: settingsTab === "engine" ? "#3b82f6" : "#0f172a", color: settingsTab === "engine" ? "#fff" : "#94a3b8", cursor: "pointer", fontSize: 13 }}>引擎</button>
            </div>

            {settingsTab === "llm" && (
              <>
                <label style={lbl}>服务商</label>
                {cfgProviders.length === 0 ? (
                  <div style={{ color: "#f59e0b", fontSize: 13, marginBottom: 8 }}>⚠ 无法加载服务商列表 — 请确认后端已启动 (http://127.0.0.1:8000/health)</div>
                ) : (
                <select value={cfgLLMProvider} onChange={e => { setCfgLLMProvider(e.target.value); const p = cfgProviders.find(x => x.slug === e.target.value); if (p?.default_llm_base_url) { setCfgLLMBase(p.default_llm_base_url); setCfgLLMTest(""); } }} style={{ ...inp, background: "#1e293b", color: "#e2e8f0", border: "1px solid #334155", borderRadius: 6 }}>
                  <option value="">选择服务商...</option>
                  {cfgProviders.map(p => <option key={p.slug} value={p.slug}>{p.name}{p.note ? ` (${p.note})` : ""}</option>)}
                </select>
                )}

                <label style={lbl}>API 地址</label>
                <input style={inp} value={cfgLLMBase} onChange={e => setCfgLLMBase(e.target.value)} placeholder="http://127.0.0.1:1234/v1" />
                <div style={{ marginTop: 4, marginBottom: 12, display: "flex", gap: 8 }}>
                  <button onClick={testLLM} disabled={cfgLLMTest === "testing"} style={{ ...btn, background: "#334155", color: "#e2e8f0" }}>
                    {cfgLLMTest === "testing" ? "测试中..." : cfgLLMTest === "ok" ? "✓ 连接成功" : cfgLLMTest === "fail" ? "✗ 连接失败" : "测试连接"}
                  </button>
                </div>

                <label style={lbl}>API Key</label>
                <input style={inp} type="password" value={cfgLLMKey} onChange={e => setCfgLLMKey(e.target.value)} placeholder="sk-... (LM Studio 无需填写)" />

                <label style={lbl}>模型名称</label>
                <input style={inp} value={cfgLLMModel} onChange={e => setCfgLLMModel(e.target.value)} placeholder="qwen/qwen3.5-9b" />
                <div style={{ marginTop: 4, marginBottom: 12 }}>
                  <button onClick={fetchModels} disabled={cfgFetchingModels} style={{ ...btn, background: "#334155", color: "#e2e8f0" }}>{cfgFetchingModels ? "获取中..." : "拉取模型列表"}</button>
                </div>
              </>
            )}
            {settingsTab === "embed" && (
              <>
                <label style={lbl}>服务商</label>
                <select value={cfgEmbedProvider} onChange={e => { setCfgEmbedProvider(e.target.value); const p = cfgProviders.find(x => x.slug === e.target.value); if (p?.default_llm_base_url) { setCfgEmbedBase(p.default_llm_base_url); } }} style={{ ...inp, background: "#1e293b", color: "#e2e8f0", border: "1px solid #334155", borderRadius: 6 }}>
                  <option value="">独立配置...</option>
                  {cfgProviders.map(p => <option key={p.slug} value={p.slug}>{p.name}{p.default_embed_model ? ` (${p.default_embed_model})` : ""}{p.note ? ` — ${p.note}` : ""}</option>)}
                </select>

                <label style={lbl}>嵌入 API 地址</label>
                <input style={inp} value={cfgEmbedBase} onChange={e => setCfgEmbedBase(e.target.value)} placeholder="http://127.0.0.1:1234/v1" />

                <label style={lbl}>嵌入 API Key</label>
                <input style={inp} type="password" value={cfgEmbedKey} onChange={e => setCfgEmbedKey(e.target.value)} placeholder="嵌入服务 API Key" />

                <label style={lbl}>嵌入模型名称</label>
                <input style={inp} value={cfgEmbedModel} onChange={e => setCfgEmbedModel(e.target.value)} placeholder="text-embedding-3-small" />
                <div style={{ marginTop: 4, marginBottom: 12 }}>
                  <button onClick={fetchModels} disabled={cfgFetchingModels} style={{ ...btn, background: "#334155", color: "#e2e8f0" }}>{cfgFetchingModels ? "获取中..." : "拉取模型列表"}</button>
                </div>
              </>
            )}

            {/* LLM Model list */}
            {settingsTab === "llm" && cfgLLMFetchedModels.length > 0 && (
              <div style={{ maxHeight: 180, overflow: "auto", marginBottom: 16, background: "#0f172a", borderRadius: 6, padding: 8 }}>
                <div style={{ fontSize: 12, color: "#64748b", marginBottom: 4 }}>对话模型 ({cfgLLMFetchedModels.length})</div>
                {cfgLLMFetchedModels.map(m => (
                  <div key={m} onClick={() => setCfgLLMModel(m)} style={{ padding: "3px 6px", cursor: "pointer", borderRadius: 4, fontSize: 13, color: cfgLLMModel === m ? "#3b82f6" : "#cbd5e1" }}>{m}</div>
                ))}
              </div>
            )}
            {settingsTab === "llm" && cfgLLMModelError && <div style={{ color: "#ef4444", fontSize: 13, marginBottom: 12 }}>{cfgLLMModelError}</div>}
            {/* Embed Model list */}
            {settingsTab === "embed" && cfgEmbedFetchedModels.length > 0 && (
              <div style={{ maxHeight: 180, overflow: "auto", marginBottom: 16, background: "#0f172a", borderRadius: 6, padding: 8 }}>
                <div style={{ fontSize: 12, color: "#64748b", marginBottom: 4 }}>嵌入模型 ({cfgEmbedFetchedModels.length})</div>
                {cfgEmbedFetchedModels.map(m => (
                  <div key={m} onClick={() => setCfgEmbedModel(m)} style={{ padding: "3px 6px", cursor: "pointer", borderRadius: 4, fontSize: 13, color: cfgEmbedModel === m ? "#3b82f6" : "#cbd5e1" }}>{m}</div>
                ))}
              </div>
            )}
            {settingsTab === "embed" && cfgEmbedModelError && <div style={{ color: "#ef4444", fontSize: 13, marginBottom: 12 }}>{cfgEmbedModelError}</div>}

            {/* ── 引擎配置 Tab ── */}
            {settingsTab === "engine" && (
              <>
                <div style={{ fontSize: 13, fontWeight: 700, color: "#94a3b8", marginBottom: 8, borderLeft: "3px solid #f59e0b", paddingLeft: 8 }}>推演控制</div>
                <label style={lbl}>默认轮数 <span style={{ color: "#64748b" }}>— 创建会话时的预设推演轮数</span></label>
                <input style={inp} type="number" min={1} max={100} value={cfgDefaultRounds} onChange={e => setCfgDefaultRounds(Math.max(1, Number(e.target.value) || 1))} />
                <label style={lbl}>最大智能体 <span style={{ color: "#64748b" }}>— 单次推演智能体数量上限</span></label>
                <input style={inp} type="number" min={1} max={50000} value={cfgMaxAgents} onChange={e => setCfgMaxAgents(Math.max(1, Number(e.target.value) || 1))} />
                <label style={lbl}>候选策略数 <span style={{ color: "#64748b" }}>— LLM 每条决策生成的候选策略数</span></label>
                <input style={inp} type="number" min={1} max={10} value={cfgCandidateCount} onChange={e => setCfgCandidateCount(Math.max(1, Number(e.target.value) || 1))} />

                <div style={{ fontSize: 13, fontWeight: 700, color: "#94a3b8", marginTop: 12, marginBottom: 8, borderLeft: "3px solid #f59e0b", paddingLeft: 8 }}>LLM 行为</div>
                <label style={lbl}>决策温度: {cfgLLMTemp.toFixed(1)} <span style={{ color: "#64748b" }}>— 越高决策越随机</span></label>
                <input type="range" min={0} max={1} step={0.1} value={cfgLLMTemp} onChange={e => setCfgLLMTemp(parseFloat(e.target.value))} style={{ width: "100%" }} />
                <label style={lbl}>并发上限 <span style={{ color: "#64748b" }}>— 同时进行的 LLM 请求数</span></label>
                <input style={inp} type="number" min={1} max={16} value={cfgMaxConcurrent} onChange={e => setCfgMaxConcurrent(Math.max(1, Number(e.target.value) || 1))} />
                <label style={lbl}>重试次数 <span style={{ color: "#64748b" }}>— 连接失败额外重试次数</span></label>
                <input style={inp} type="number" min={0} max={10} value={cfgRetryPasses} onChange={e => setCfgRetryPasses(Math.max(0, Number(e.target.value) || 0))} />
                <label style={lbl}>故障中断比: {cfgFailThreshold.toFixed(2)} <span style={{ color: "#64748b" }}>— agent 故障超此比例则中断推演</span></label>
                <input type="range" min={0} max={1} step={0.05} value={cfgFailThreshold} onChange={e => setCfgFailThreshold(parseFloat(e.target.value))} style={{ width: "100%" }} />

                <div style={{ fontSize: 13, fontWeight: 700, color: "#94a3b8", marginTop: 12, marginBottom: 8, borderLeft: "3px solid #f59e0b", paddingLeft: 8 }}>检索</div>
                <label style={lbl}>Top-K <span style={{ color: "#64748b" }}>— 语义检索返回片段数</span></label>
                <input style={inp} type="number" min={1} max={30} value={cfgRetrieveTopK} onChange={e => setCfgRetrieveTopK(Math.max(1, Number(e.target.value) || 1))} />
                <label style={lbl}>相似度阈值: {cfgSimilarity.toFixed(2)} <span style={{ color: "#64748b" }}>— 检索匹配最低相似度</span></label>
                <input type="range" min={0} max={1} step={0.05} value={cfgSimilarity} onChange={e => setCfgSimilarity(parseFloat(e.target.value))} style={{ width: "100%" }} />
                <label style={{ ...lbl, display: "flex", alignItems: "center", gap: 8 }}>混合检索 <span style={{ color: "#64748b" }}>— LanceDB 向量+全文混合</span><Toggle checked={cfgEventHybrid} onChange={setCfgEventHybrid} /></label>
                <label style={{ ...lbl, display: "flex", alignItems: "center", gap: 8 }}>关系增强 <span style={{ color: "#64748b" }}>— Kuzu 邻居增强检索</span><Toggle checked={cfgRecallBoost} onChange={setCfgRecallBoost} /></label>
                <label style={lbl}>分块大小: {cfgChunkSize} <span style={{ color: "#64748b" }}>— 语义分块上限（影响嵌入精度，默认1000）</span></label>
                <input style={inp} type="number" min={256} max={65536} step={64} value={cfgChunkSize} onChange={e => setCfgChunkSize(Math.min(65536, Math.max(256, Number(e.target.value) || 6000)))} />
              </>
            )}

            <button onClick={saveConfig} disabled={cfgSaving} style={{ ...btn, width: "100%", background: "#3b82f6", color: "#fff", height: 36, fontSize: 14 }}>
              {cfgSaving ? "保存中..." : "保存配置"}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
