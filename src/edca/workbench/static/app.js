"use strict";

const app = document.querySelector("#app");
const modalRoot = document.querySelector("#modal-root");
const toastRoot = document.querySelector("#toast-root");
const pageTitle = document.querySelector("#page-title");

const state = {
  bootstrap: null,
  batch: null,
  reviews: [],
  reviewIndex: 0,
  pollTimer: null,
  route: "home",
};

const phaseLabels = {
  draft: "待处理",
  importing: "正在导入",
  quality_checking: "正在质检",
  qc_blocked: "质检阻断",
  ready_for_agent: "等待 Agent",
  agent_running: "Agent 运行中",
  agent_complete: "Agent 已完成",
  awaiting_review: "等待复核",
  reviewing: "复核中",
  review_complete: "复核完成",
  exporting: "正在导出",
  completed: "已完成",
  failed: "运行失败",
};

const phaseOrder = {
  draft: 0,
  importing: 1,
  quality_checking: 1,
  qc_blocked: 1,
  ready_for_agent: 2,
  agent_running: 2,
  agent_complete: 2,
  awaiting_review: 3,
  reviewing: 3,
  review_complete: 4,
  exporting: 4,
  completed: 5,
  failed: -1,
};

const phaseOptions = [
  ["idle", "空闲"],
  ["approach", "接近"],
  ["contact_or_grasp", "接触/抓取"],
  ["manipulate_or_transport", "操作/移动"],
  ["release", "释放"],
  ["retract", "撤回"],
  ["recovery", "恢复"],
  ["failure", "失败"],
];

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatDate(value) {
  if (!value) return "—";
  return new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
  }).format(new Date(value));
}

function formatDuration(seconds) {
  const value = Number(seconds || 0);
  const minutes = Math.floor(value / 60);
  return `${String(minutes).padStart(2, "0")}:${(value % 60).toFixed(1).padStart(4, "0")}`;
}

function toast(message, isError = false) {
  const node = document.createElement("div");
  node.className = `toast${isError ? " error" : ""}`;
  node.textContent = message;
  toastRoot.appendChild(node);
  setTimeout(() => node.remove(), 4200);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `请求失败：${response.status}`);
  return body;
}

function badge(record) {
  let tone = "";
  if (["completed", "review_complete", "ready_for_agent"].includes(record.stage)) tone = "success";
  if (["awaiting_review", "reviewing", "agent_running", "importing", "quality_checking", "exporting"].includes(record.stage)) tone = "blue";
  if (record.stage === "qc_blocked") tone = "warning";
  if (record.stage === "failed") tone = "danger";
  const running = record.job_status === "running" ? " running" : "";
  return `<span class="badge ${tone}${running}">${escapeHtml(phaseLabels[record.stage] || record.stage)}</span>`;
}

function setHeader(title, showNew = true) {
  pageTitle.textContent = title;
  document.querySelector('[data-action="new-batch"]').classList.toggle("hidden", !showNew);
}

function clearPoll() {
  if (state.pollTimer) clearTimeout(state.pollTimer);
  state.pollTimer = null;
}

async function loadBootstrap() {
  clearPoll();
  state.bootstrap = await api("/api/bootstrap");
  state.route = "home";
  state.batch = null;
  setHeader("批次中心");
  renderDashboard();
}

function renderDashboard() {
  const data = state.bootstrap;
  const batches = data.batches || [];
  app.innerHTML = `
    <section class="hero">
      <div>
        <p class="hero-kicker">VENDOR-NEUTRAL EMBODIED DATA</p>
        <h2>从供应商原始数据到人工确认标签，一套工作流完成</h2>
        <p>选择受控目录中的数据，系统会依次完成格式映射、确定性质检、Agent 预标注、人工复核和能力约束导出。</p>
      </div>
      <button class="button" type="button" data-action="new-batch">开始新批次 →</button>
    </section>
    <section class="stats-grid">
      ${statCard("数据批次", data.stats.batch_count, "当前工作区累计")}
      ${statCard("后台运行", data.stats.running_count, "单机顺序执行")}
      ${statCard("等待复核", data.stats.review_count, "需要人工确认")}
      ${statCard("完成交付", data.stats.completed_count, "已生成标准数据包")}
    </section>
    <div class="section-heading">
      <div><h2>最近批次</h2><p>点击批次查看各阶段进度、质检结论和复核任务。</p></div>
      <span class="badge">可用数据源 ${data.sources.length} 个</span>
    </div>
    ${batches.length ? `<section class="batch-grid">${batches.map(batchCard).join("")}</section>` : emptyBatches()}
  `;
}

function statCard(label, value, hint) {
  return `<article class="stat-card"><span class="stat-label">${label}</span><div class="stat-value">${value}</div><span class="stat-hint">${hint}</span></article>`;
}

function batchCard(record) {
  const quality = record.summaries?.quality;
  const review = record.summaries?.review;
  return `
    <article class="batch-card" data-action="open-batch" data-batch-id="${escapeHtml(record.batch_id)}">
      <div class="batch-head"><div><h3>${escapeHtml(record.name)}</h3><span class="batch-id">${escapeHtml(record.batch_id)}</span></div>${badge(record)}</div>
      <div class="batch-meta">
        <div class="meta-block"><small>数据格式</small><strong>${escapeHtml(record.reader_id)}</strong></div>
        <div class="meta-block"><small>Episode</small><strong>${record.preview?.episode_count ?? "—"}</strong></div>
        <div class="meta-block"><small>质检通过</small><strong>${quality ? quality.passed_count : "—"}</strong></div>
        <div class="meta-block"><small>已批准</small><strong>${review ? review.approved_count : "—"}</strong></div>
      </div>
      <div class="card-footer"><span>${escapeHtml(record.status_message)}</span><span>${formatDate(record.updated_at)}</span></div>
    </article>`;
}

function emptyBatches() {
  return `<div class="empty-state"><div class="empty-icon">＋</div><h2>还没有处理批次</h2><p>先使用内置三视角样例熟悉流程；之后把已授权的数据目录放入工作台收件箱，再创建真实批次。</p><button class="button primary" data-action="new-batch">新建第一个批次</button></div>`;
}

function openNewBatch() {
  const sources = state.bootstrap.sources;
  const profiles = state.bootstrap.profiles;
  const sourceOptions = sources.map((item) => `<option value="${escapeHtml(item.source_id)}" data-reader="${escapeHtml(item.reader_id)}">${escapeHtml(item.name)} · ${escapeHtml(item.reader_id)}</option>`).join("");
  const profileOptions = profiles.map((item) => `<option value="${escapeHtml(item.profile_id)}" data-reader="${escapeHtml(item.reader_id)}">${escapeHtml(item.profile_id)} · ${escapeHtml(item.description)}</option>`).join("");
  modalRoot.innerHTML = `
    <div class="modal-backdrop">
      <form class="modal" id="new-batch-form">
        <div class="modal-head"><div><h2>新建处理批次</h2><p class="muted">只读取受控目录，原始文件不会被修改。</p></div><button class="close-button" type="button" data-action="close-modal">×</button></div>
        <div class="modal-body form-grid">
          <div class="form-field full"><label for="batch-name">批次名称</label><input class="input" id="batch-name" name="name" required placeholder="例如：B公司杯子整理测试_001" /></div>
          <div class="form-field full"><label for="source-id">数据目录</label><select id="source-id" name="source_id" required>${sourceOptions || '<option value="">收件箱中没有可识别数据</option>'}</select><span class="field-help">真实数据请先复制到 ${escapeHtml(state.bootstrap.inbox)}，然后刷新工作台。</span></div>
          <div class="form-field full"><label for="profile-id">数据 Profile</label><select id="profile-id" name="profile_id" required>${profileOptions}</select><span id="profile-help" class="field-help">Profile 定义供应商字段到统一 Schema 的语义映射。</span></div>
          <div class="callout full">首次出现的新供应商格式仍需技术人员确认字段、坐标系和时间语义；普通同事只能选择已经审核过的 Profile。</div>
        </div>
        <div class="modal-foot"><button class="button ghost" type="button" data-action="close-modal">取消</button><button class="button primary" type="submit">检测并创建批次</button></div>
      </form>
    </div>`;
  syncProfileChoice();
}

function syncProfileChoice() {
  const source = document.querySelector("#source-id");
  const profile = document.querySelector("#profile-id");
  if (!source || !profile) return;
  const reader = source.selectedOptions[0]?.dataset.reader;
  const matching = [...profile.options].find((option) => option.dataset.reader === reader);
  if (matching) profile.value = matching.value;
}

async function submitNewBatch(form) {
  const data = Object.fromEntries(new FormData(form));
  const button = form.querySelector('button[type="submit"]');
  button.disabled = true;
  button.textContent = "正在检查…";
  try {
    const record = await api("/api/batches", { method: "POST", body: JSON.stringify(data) });
    modalRoot.innerHTML = "";
    toast("批次已创建，已完成格式和字段预检");
    await openBatch(record.batch_id);
  } catch (error) {
    toast(error.message, true);
    button.disabled = false;
    button.textContent = "检测并创建批次";
  }
}

async function openBatch(batchId, preserveScroll = false) {
  clearPoll();
  const scroll = window.scrollY;
  state.batch = await api(`/api/batches/${encodeURIComponent(batchId)}`);
  state.route = "batch";
  setHeader(state.batch.name, false);
  renderBatch();
  if (preserveScroll) window.scrollTo(0, scroll);
  if (state.batch.job_status === "running") {
    state.pollTimer = setTimeout(() => openBatch(batchId, true), 900);
  }
}

function stepper(record) {
  const current = phaseOrder[record.stage] ?? 0;
  const labels = ["识别数据", "导入与质检", "Agent 预标注", "人工复核", "标准导出"];
  return `<div class="stepper">${labels.map((label, index) => {
    const done = current > index || (record.stage === "completed" && index === 4);
    const active = current === index && !done;
    return `<div class="step ${done ? "done" : ""} ${active ? "active" : ""}"><span class="step-number">${done ? "✓" : index + 1}</span><strong>${label}</strong></div>`;
  }).join("")}</div>`;
}

function renderBatch() {
  const record = state.batch;
  const q = record.summaries?.quality;
  const a = record.summaries?.agent;
  const r = record.summaries?.review;
  app.innerHTML = `
    <div class="button-row" style="margin-bottom:14px"><button class="button ghost small" data-action="home">← 返回批次中心</button>${badge(record)}</div>
    <section class="panel">
      <div class="panel-head"><div><h2>处理进度</h2><p>${escapeHtml(record.status_message)}</p></div>${actionButtons(record)}</div>
      ${stepper(record)}
      ${record.job_status === "running" ? `<div class="progress-track"><div class="progress-fill" style="width:${record.progress}%"></div></div><div class="status-line"><span>${escapeHtml(record.active_operation)}</span><span>${record.progress}%</span></div>` : ""}
      ${record.error ? `<div class="callout danger" style="margin-top:14px">${escapeHtml(record.error)}</div>` : ""}
    </section>
    <section class="detail-grid" style="margin-top:18px">
      <div>
        <section class="panel">
          <div class="panel-head"><div><h2>数据预览</h2><p>创建批次时只做轻量扫描，不计算大文件校验和。</p></div><span class="badge blue">${escapeHtml(record.reader_id)}</span></div>
          <div class="detail-kvs">
            ${detailKv("Episode", record.preview?.episode_count ?? "—")}
            ${detailKv("视频视角", record.preview?.video_view_count ?? "—")}
            ${detailKv("全部数据流", record.preview?.stream_count ?? "—")}
            ${detailKv("Profile", record.profile_id)}
            ${detailKv("数据集", record.preview?.dataset_id || "—")}
            ${detailKv("预检问题", record.preview?.issues ?? 0)}
          </div>
          ${previewTable(record.preview?.episodes || [])}
        </section>
        ${q ? qualityPanel(q) : ""}
        ${a ? agentPanel(a, record) : ""}
        ${r ? reviewPanel(r, record) : ""}
        ${record.exports?.length ? exportPanel(record) : ""}
      </div>
      <div>
        <section class="panel">
          <div class="panel-head"><div><h3>批次信息</h3><p>原始数据保持只读</p></div></div>
          <div class="form-field"><label>数据目录</label><div class="detail-kv"><strong class="path-value">${escapeHtml(record.source_uri)}</strong></div></div>
          <div class="form-field" style="margin-top:12px"><label>工作目录</label><div class="detail-kv"><strong class="path-value">${escapeHtml(record.output_uri)}</strong></div></div>
          <div class="form-field" style="margin-top:12px"><label>创建时间</label><div class="detail-kv"><strong>${formatDate(record.created_at)}</strong></div></div>
        </section>
        <section class="panel">
          <div class="panel-head"><div><h3>运行记录</h3><p>每一步均写入批次审计</p></div></div>
          <div class="events">${[...(record.events || [])].reverse().map(eventRow).join("")}</div>
        </section>
      </div>
    </section>`;
}

function actionButtons(record) {
  if (record.job_status === "running") return `<button class="button" disabled><span class="spinner"></span>正在处理</button>`;
  if (record.stage === "draft") return `<button class="button primary" data-action="prepare-batch">开始导入与质检</button>`;
  if (record.stage === "ready_for_agent") return `<button class="button primary" data-action="configure-agent">配置并运行 Agent</button>`;
  if (["awaiting_review", "reviewing", "review_complete", "completed"].includes(record.stage)) return `<button class="button primary" data-action="open-review">进入标注工作台</button>`;
  if (record.stage === "qc_blocked") return `<span class="badge warning">请检查质检问题后新建批次</span>`;
  if (record.stage === "failed") return `<span class="badge danger">请根据错误信息处理后新建批次</span>`;
  return "";
}

function detailKv(label, value) {
  return `<div class="detail-kv"><small>${label}</small><strong>${escapeHtml(value)}</strong></div>`;
}

function previewTable(episodes) {
  if (!episodes.length) return "";
  return `<div class="table-wrap" style="margin-top:17px"><table><thead><tr><th>Episode</th><th>任务</th><th>时长</th><th>数据流</th></tr></thead><tbody>${episodes.map((item) => `<tr><td class="mono">${escapeHtml(item.episode_id)}</td><td>${escapeHtml(item.task || "未提供")}</td><td>${item.duration_seconds == null ? "—" : `${Number(item.duration_seconds).toFixed(2)}s`}</td><td>${item.streams.map((stream) => `<span class="badge">${escapeHtml(stream.role)}</span>`).join(" ")}</td></tr>`).join("")}</tbody></table></div>`;
}

function qualityPanel(summary) {
  const issues = Object.entries(summary.issue_counts_by_code || {});
  return `<section class="panel"><div class="panel-head"><div><h2>质量检测</h2><p>确定性规则先挡住损坏、缺流和时间轴异常数据。</p></div><span class="badge ${summary.blocked_count ? "warning" : "success"}">${summary.blocked_count ? "存在阻断" : "允许进入 Agent"}</span></div><div class="stats-grid" style="margin:0">${statCard("Episode", summary.episode_count, "本批次")}${statCard("通过", summary.passed_count, "可继续处理")}${statCard("警告", summary.warning_count, "需要关注")}${statCard("阻断", summary.blocked_count, "不会进入 Agent")}</div>${issues.length ? `<div class="callout warning" style="margin-top:14px">${issues.map(([code, count]) => `${escapeHtml(code)} × ${count}`).join("　")}</div>` : ""}</section>`;
}

function agentPanel(summary, record) {
  const settings = record.model_settings;
  return `<section class="panel"><div class="panel-head"><div><h2>Agent 预标注</h2><p>${settings ? `${escapeHtml(settings.provider)}/${escapeHtml(settings.model)} · ${escapeHtml(summary.orchestration_engine)}` : ""}</p></div><span class="badge blue">VLM 调用 ${summary.model_call_count}</span></div><div class="detail-kvs">${detailKv("生成提案", summary.preannotated_count)}${detailKv("等待复核", summary.review_count)}${detailKv("逐视角验证", summary.verification_call_count)}${detailKv("自适应证据", summary.adaptive_episode_count)}${detailKv("证据工具调用", summary.evidence_tool_call_count)}${detailKv("失败", summary.failed_count)}</div></section>`;
}

function reviewPanel(summary, record) {
  return `<section class="panel"><div class="panel-head"><div><h2>人工复核</h2><p>只有人工批准才会授予 C2 正式语义标签。</p></div><button class="button primary small" data-action="open-review">继续复核</button></div><div class="stats-grid" style="margin:0">${statCard("待处理", summary.pending_count, "需要人工判断")}${statCard("已批准", summary.approved_count, "可以导出")}${statCard("已拒绝", summary.rejected_count, "不进入交付")}${statCard("重分析", summary.reanalysis_count, "定向补证据")}</div>${summary.approved_count ? `<div class="button-row" style="margin-top:16px"><button class="button primary" data-action="export" data-export-type="edca_bundle">导出 EDCA Bundle</button><button class="button" data-action="export" data-export-type="lerobot_v3">尝试导出 LeRobot v3</button></div>` : ""}</section>`;
}

function exportPanel(record) {
  return `<section class="panel"><div class="panel-head"><div><h2>导出记录</h2><p>压缩包包含正式标签、质量报告、视频和审计信息。</p></div></div><div class="table-wrap"><table><thead><tr><th>格式</th><th>Episode</th><th>资格</th><th>时间</th><th></th></tr></thead><tbody>${[...record.exports].reverse().map((item) => `<tr><td>${escapeHtml(item.export_type)}</td><td>${item.episode_count}</td><td><span class="badge ${item.eligible ? "success" : "warning"}">${item.eligible ? "通过" : "未通过"}</span></td><td>${formatDate(item.created_at)}</td><td>${item.archive_uri ? `<a class="button small" href="/api/batches/${encodeURIComponent(record.batch_id)}/downloads/${encodeURIComponent(item.export_id)}">下载 ZIP</a>` : `<button class="button small" data-action="show-export-checks" data-export-id="${escapeHtml(item.export_id)}">查看原因</button>`}</td></tr>`).join("")}</tbody></table></div></section>`;
}

function eventRow(event) {
  return `<div class="event ${escapeHtml(event.level)}"><span class="event-dot"></span><p><strong>${escapeHtml(event.stage)}</strong><br>${escapeHtml(event.message)}</p><small>${formatDate(event.occurred_at)}</small></div>`;
}

async function startPrepare() {
  await api(`/api/batches/${encodeURIComponent(state.batch.batch_id)}/prepare`, { method: "POST", body: "{}" });
  toast("导入与质检已进入后台队列");
  await openBatch(state.batch.batch_id);
}

function openAgentConfig() {
  const defaults = state.batch.model_settings || state.bootstrap.default_model_settings;
  modalRoot.innerHTML = `<div class="modal-backdrop"><form class="modal" id="agent-form"><div class="modal-head"><div><h2>运行 Agent 预标注</h2><p class="muted">密钥不会保存在工作台；线上 Provider 使用服务进程的环境变量。</p></div><button class="close-button" type="button" data-action="close-modal">×</button></div><div class="modal-body form-grid"><div class="form-field"><label>Provider</label><select name="provider"><option value="replay" ${defaults.provider === "replay" ? "selected" : ""}>Replay（仅内置样例）</option><option value="ollama" ${defaults.provider === "ollama" ? "selected" : ""}>Ollama（本机模型）</option><option value="openai" ${defaults.provider === "openai" ? "selected" : ""}>OpenAI / 兼容 Provider</option></select></div><div class="form-field"><label>模型名称</label><input class="input" name="model" value="${escapeHtml(defaults.model)}" required /></div><div class="form-field full"><label>Ollama URL</label><input class="input" name="ollama_url" value="${escapeHtml(defaults.ollama_url)}" /></div><div class="form-field full"><label>可选 API Base URL</label><input class="input" name="model_base_url" value="${escapeHtml(defaults.model_base_url || "")}" placeholder="留空使用 Provider 默认地址" /></div><div class="form-field"><label>结构化输出</label><select name="structured_output_method"><option value="json_schema">JSON Schema</option><option value="function_calling">Function Calling</option><option value="json_mode">JSON Mode</option></select></div><div class="form-field"><label>编排引擎</label><select name="engine"><option value="langgraph">LangGraph</option><option value="native">Native baseline</option></select></div><div class="callout warning full">Replay 只用于内置合成样例。真实数据必须选择支持图像输入的 Ollama 或已安装 LangChain 集成的线上模型。</div></div><div class="modal-foot"><button class="button ghost" type="button" data-action="close-modal">取消</button><button class="button primary" type="submit">确认并运行</button></div></form></div>`;
}

async function submitAgent(form) {
  const payload = Object.fromEntries(new FormData(form));
  if (!payload.model_base_url) payload.model_base_url = null;
  const button = form.querySelector('button[type="submit"]');
  button.disabled = true;
  try {
    await api(`/api/batches/${encodeURIComponent(state.batch.batch_id)}/agent`, { method: "POST", body: JSON.stringify(payload) });
    modalRoot.innerHTML = "";
    toast("Agent 已进入后台队列");
    await openBatch(state.batch.batch_id);
  } catch (error) {
    toast(error.message, true);
    button.disabled = false;
  }
}

async function openReview() {
  clearPoll();
  state.reviews = (await api(`/api/batches/${encodeURIComponent(state.batch.batch_id)}/reviews`)).items;
  state.reviewIndex = Math.min(state.reviewIndex, Math.max(state.reviews.length - 1, 0));
  state.route = "review";
  setHeader("人工标注与复核", false);
  renderReview();
}

function renderReview() {
  const items = state.reviews;
  if (!items.length) {
    app.innerHTML = `<button class="button ghost small" data-action="back-batch">← 返回批次</button><div class="empty-state" style="margin-top:16px"><div class="empty-icon">✓</div><h2>没有可复核的 Agent 提案</h2><p>请检查 Agent 阶段是否成功产生预标注。</p></div>`;
    return;
  }
  const item = items[state.reviewIndex];
  const annotation = item.proposal || { task_description: "", objects: [], outcome: "uncertain", segments: [], anomalies: [], view_assessments: [], overall_confidence: 0 };
  app.innerHTML = `<div class="review-toolbar"><button class="button ghost small" data-action="back-batch">← 返回批次</button><div><span class="badge ${item.current_status === "approved" ? "success" : "blue"}">${escapeHtml(item.current_status)}</span> <span class="badge">证据轮次 ${item.evidence_round}</span></div></div><div class="review-layout"><aside class="review-queue">${items.map((entry, index) => queueItem(entry, index)).join("")}</aside><div><section class="panel"><div class="panel-head"><div><h2>${escapeHtml(item.episode_id)}</h2><p>${escapeHtml(item.task_instruction || "源数据未提供任务描述")}</p></div><div>${(item.review_reasons || []).map((reason) => `<span class="badge warning">${escapeHtml(reason)}</span>`).join(" ")}</div></div>${videoWorkspace(item, annotation)}</section><form id="annotation-form"><section class="panel"><div class="panel-head"><div><h2>结构化语义标签</h2><p>修改表单即可，系统会在批准前重新验证字段和时间边界。</p></div><span class="badge blue">AI 置信度 ${Number(annotation.overall_confidence || 0).toFixed(2)}</span></div><div class="annotation-grid"><div class="form-field"><label>任务描述</label><input class="input" name="task_description" value="${escapeHtml(annotation.task_description)}" required /></div><div class="form-field"><label>操作对象（逗号分隔）</label><input class="input" name="objects" value="${escapeHtml((annotation.objects || []).join(", "))}" /></div><div class="form-field"><label>任务结果</label><select name="outcome"><option value="success" ${annotation.outcome === "success" ? "selected" : ""}>成功</option><option value="failure" ${annotation.outcome === "failure" ? "selected" : ""}>失败</option><option value="uncertain" ${annotation.outcome === "uncertain" ? "selected" : ""}>不确定</option></select></div></div><div class="section-heading"><div><h3>动作阶段与时间区间</h3><p>点击上方时间轴色块可跳转视频；修改后重新渲染时间轴。</p></div><button class="button small" type="button" data-action="add-segment">＋ 添加阶段</button></div><div id="segments-editor">${segmentsEditor(annotation.segments || [])}</div><div class="form-grid" style="margin-top:16px"><div class="form-field"><label>异常说明（每行一条）</label><textarea name="anomalies">${escapeHtml((annotation.anomalies || []).join("\n"))}</textarea></div><div class="form-field"><label>审核备注</label><textarea name="comment" placeholder="记录修改原因、遮挡情况或拒绝原因"></textarea></div></div>${viewAssessments(annotation.view_assessments || [])}</section><div class="review-actions"><div><input class="input" style="width:180px" name="reviewer" value="${escapeHtml(localStorage.getItem("edcaReviewer") || "")}" placeholder="审核人姓名（必填）" required /></div><div><button class="button danger" type="button" data-action="reject-review">拒绝</button><button class="button warning" type="button" data-action="reanalyze-review">定向重分析</button><button class="button primary" type="submit">批准并下一条 →</button></div></div></form></div></div>`;
  setupVideoSync();
}

function queueItem(item, index) {
  const tone = item.current_status === "approved" ? "success" : item.current_status === "rejected" ? "danger" : "blue";
  return `<button class="queue-item ${index === state.reviewIndex ? "active" : ""}" data-action="select-review" data-index="${index}"><strong>${escapeHtml(item.episode_id)}</strong><span class="badge ${tone}">${escapeHtml(item.current_status)}</span><br><small>${escapeHtml(item.task_instruction || "未提供任务")}</small></button>`;
}

function videoWorkspace(item, annotation) {
  const videos = item.videos || [];
  const fallback = item.contact_sheets || [];
  const duration = Number(item.duration_seconds || Math.max(...(annotation.segments || []).map((segment) => segment.end_seconds), 1));
  const media = videos.length ? `<div class="video-grid">${videos.map((video, index) => `<figure class="video-card"><video class="sync-video" data-master="${index === 0}" preload="metadata" src="${escapeHtml(video.url)}" playsinline></video><figcaption class="video-caption"><span>${escapeHtml(video.stream_name)}</span><span>${escapeHtml(video.role)}</span></figcaption></figure>`).join("")}</div>` : `<div class="callout warning">当前 Episode 没有可播放视频，以下仅显示 Agent 证据图。</div><div class="video-grid" style="margin-top:12px">${fallback.map((image) => `<figure class="video-card"><img src="${escapeHtml(image.url)}" alt="${escapeHtml(image.key)}" style="width:100%;display:block"><figcaption class="video-caption">${escapeHtml(image.key)}</figcaption></figure>`).join("")}</div>`;
  return `${media}<div class="sync-controls"><button class="button small" type="button" data-action="toggle-play">▶ 同步播放</button><input id="video-seek" type="range" min="0" max="${duration}" value="0" step="0.01"><span id="timecode" class="timecode">00:00.0 / ${formatDuration(duration)}</span></div><div class="timeline" data-duration="${duration}">${timelineSegments(annotation.segments || [], duration)}<span id="timeline-playhead" class="timeline-playhead" style="left:0"></span></div>`;
}

function timelineSegments(segments, duration) {
  if (!duration) return "";
  return segments.map((segment) => {
    const left = Math.max(0, Number(segment.start_seconds) / duration * 100);
    const width = Math.max(1, (Number(segment.end_seconds) - Number(segment.start_seconds)) / duration * 100);
    return `<button class="timeline-segment" type="button" data-action="seek-segment" data-time="${Number(segment.start_seconds)}" style="left:${left}%;width:${width}%" title="${escapeHtml(segment.description)}">${escapeHtml(segment.label)}</button>`;
  }).join("");
}

function segmentsEditor(segments) {
  return segments.map((segment, index) => `<div class="segment-row" data-segment-index="${index}"><select class="segment-label">${phaseOptions.map(([value, label]) => `<option value="${value}" ${segment.label === value ? "selected" : ""}>${label}</option>`).join("")}</select><input class="input segment-start" type="number" min="0" step="0.01" value="${Number(segment.start_seconds)}" title="开始秒"><input class="input segment-end" type="number" min="0.01" step="0.01" value="${Number(segment.end_seconds)}" title="结束秒"><input class="input segment-description" value="${escapeHtml(segment.description)}" placeholder="阶段描述"><input class="input segment-confidence" type="number" min="0" max="1" step="0.01" value="${Number(segment.confidence)}" title="置信度"><button class="icon-button" type="button" data-action="remove-segment" title="删除阶段">×</button></div>`).join("") || `<div class="callout">当前没有动作阶段，点击“添加阶段”创建。</div>`;
}

function viewAssessments(items) {
  if (!items.length) return "";
  return `<div class="section-heading"><div><h3>逐视角判断</h3><p>用于解释 Agent 为什么给出当前结论。</p></div></div><div class="view-assessments">${items.map((item) => `<article class="view-assessment"><strong>${escapeHtml(item.stream_name)}</strong><span class="badge ${item.outcome === "success" ? "success" : "warning"}" style="float:right">${escapeHtml(item.outcome)} · ${Number(item.confidence).toFixed(2)}</span><p>${escapeHtml(item.summary)}</p></article>`).join("")}</div>`;
}

function setupVideoSync() {
  const videos = [...document.querySelectorAll(".sync-video")];
  const seek = document.querySelector("#video-seek");
  const timecode = document.querySelector("#timecode");
  const playhead = document.querySelector("#timeline-playhead");
  if (!videos.length || !seek) return;
  const master = videos[0];
  let syncing = false;
  master.addEventListener("timeupdate", () => {
    if (syncing) return;
    syncing = true;
    seek.value = String(master.currentTime);
    const max = Number(seek.max || master.duration || 0);
    timecode.textContent = `${formatDuration(master.currentTime)} / ${formatDuration(max)}`;
    playhead.style.left = `${max ? master.currentTime / max * 100 : 0}%`;
    videos.slice(1).forEach((video) => {
      if (Math.abs(video.currentTime - master.currentTime) > 0.12) video.currentTime = master.currentTime;
    });
    syncing = false;
  });
  master.addEventListener("play", () => videos.slice(1).forEach((video) => video.play().catch(() => {})));
  master.addEventListener("pause", () => videos.slice(1).forEach((video) => video.pause()));
  seek.addEventListener("input", () => seekVideos(Number(seek.value)));
}

function seekVideos(value) {
  document.querySelectorAll(".sync-video").forEach((video) => { video.currentTime = value; });
  const seek = document.querySelector("#video-seek");
  if (seek) seek.value = String(value);
}

function togglePlay() {
  const master = document.querySelector(".sync-video");
  const button = document.querySelector('[data-action="toggle-play"]');
  if (!master) return;
  if (master.paused) {
    master.play().catch((error) => toast(`浏览器无法播放视频：${error.message}`, true));
    if (button) button.textContent = "❚❚ 同步暂停";
  } else {
    master.pause();
    if (button) button.textContent = "▶ 同步播放";
  }
}

function addSegment() {
  const editor = document.querySelector("#segments-editor");
  const rows = [...editor.querySelectorAll(".segment-row")];
  const lastEnd = rows.length ? Number(rows.at(-1).querySelector(".segment-end").value) : 0;
  const segments = collectSegments(false);
  segments.push({ label: "approach", start_seconds: lastEnd, end_seconds: lastEnd + 0.5, description: "待补充", evidence_views: state.reviews[state.reviewIndex].available_views || [], confidence: 0.5 });
  editor.innerHTML = segmentsEditor(segments);
}

function collectSegments(strict = true) {
  const views = state.reviews[state.reviewIndex].available_views || [];
  return [...document.querySelectorAll(".segment-row")].map((row) => {
    const start = Number(row.querySelector(".segment-start").value);
    const end = Number(row.querySelector(".segment-end").value);
    if (strict && end <= start) throw new Error("动作阶段结束时间必须大于开始时间");
    return { label: row.querySelector(".segment-label").value, start_seconds: start, end_seconds: end, description: row.querySelector(".segment-description").value.trim() || "人工修订阶段", evidence_views: views.length ? views : ["unknown"], confidence: Number(row.querySelector(".segment-confidence").value) };
  });
}

function collectAnnotation() {
  const form = document.querySelector("#annotation-form");
  const original = state.reviews[state.reviewIndex].proposal;
  return {
    ...original,
    task_description: form.elements.task_description.value.trim(),
    objects: form.elements.objects.value.split(/[,，]/).map((item) => item.trim()).filter(Boolean),
    outcome: form.elements.outcome.value,
    segments: collectSegments(),
    anomalies: form.elements.anomalies.value.split("\n").map((item) => item.trim()).filter(Boolean),
  };
}

async function approveReview(form) {
  if (!form.reportValidity()) return;
  const reviewer = form.elements.reviewer.value.trim();
  localStorage.setItem("edcaReviewer", reviewer);
  try {
    await api(reviewActionUrl("approve"), { method: "POST", body: JSON.stringify({ reviewer, comment: form.elements.comment.value.trim(), annotation: collectAnnotation() }) });
    toast("审核结果已保存为 C2 正式标签");
    const previousId = state.reviews[state.reviewIndex].episode_id;
    state.reviews = (await api(`/api/batches/${encodeURIComponent(state.batch.batch_id)}/reviews`)).items;
    const nextPending = state.reviews.findIndex((item) => item.current_status !== "approved" && item.episode_id !== previousId);
    state.reviewIndex = nextPending >= 0 ? nextPending : Math.min(state.reviewIndex, state.reviews.length - 1);
    renderReview();
  } catch (error) { toast(error.message, true); }
}

function reviewActionUrl(action) {
  const item = state.reviews[state.reviewIndex];
  return `/api/batches/${encodeURIComponent(state.batch.batch_id)}/reviews/${encodeURIComponent(item.episode_id)}/${action}`;
}

async function rejectReview() {
  const form = document.querySelector("#annotation-form");
  const reviewer = form.elements.reviewer.value.trim();
  if (!reviewer) { toast("请先填写审核人姓名", true); return; }
  try {
    await api(reviewActionUrl("reject"), { method: "POST", body: JSON.stringify({ reviewer, comment: form.elements.comment.value.trim() || "人工判定提案不可用" }) });
    toast("该 Episode 已拒绝，不会进入交付");
    await openReview();
  } catch (error) { toast(error.message, true); }
}

function openReanalysis() {
  const item = state.reviews[state.reviewIndex];
  const form = document.querySelector("#annotation-form");
  const reviewer = form.elements.reviewer.value.trim();
  if (!reviewer) { toast("请先填写审核人姓名", true); return; }
  modalRoot.innerHTML = `<div class="modal-backdrop"><form class="modal" id="reanalyze-form"><div class="modal-head"><div><h2>定向重分析</h2><p class="muted">只补充可疑视角和时间区间，结果仍需再次人工批准。</p></div><button class="close-button" type="button" data-action="close-modal">×</button></div><div class="modal-body form-grid"><div class="form-field full"><label>问题类型</label><select name="error_type"><option value="phase_boundary">阶段边界</option><option value="outcome">成功/失败判断</option><option value="object">操作对象</option><option value="task_description">任务描述</option><option value="occlusion">遮挡</option><option value="other">其他</option></select></div><div class="form-field full"><label>目标视角</label><select name="target_view">${(item.available_views || []).map((view) => `<option value="${escapeHtml(view)}">${escapeHtml(view)}</option>`).join("")}</select></div><div class="form-field"><label>开始秒</label><input class="input" type="number" name="start_seconds" min="0" step="0.01" /></div><div class="form-field"><label>结束秒</label><input class="input" type="number" name="end_seconds" min="0.01" step="0.01" /></div><div class="form-field full"><label>反馈说明</label><textarea name="comment" required placeholder="例如：右手视角在抓取边界处判断过早"></textarea></div></div><div class="modal-foot"><button class="button ghost" type="button" data-action="close-modal">取消</button><button class="button warning" type="submit">提交重分析</button></div></form></div>`;
}

async function submitReanalysis(form) {
  const reviewForm = document.querySelector("#annotation-form");
  const values = Object.fromEntries(new FormData(form));
  const payload = { reviewer: reviewForm.elements.reviewer.value.trim(), comment: values.comment, error_types: [values.error_type], target_views: values.target_view ? [values.target_view] : [], start_seconds: values.start_seconds === "" ? null : Number(values.start_seconds), end_seconds: values.end_seconds === "" ? null : Number(values.end_seconds) };
  try {
    await api(reviewActionUrl("reanalyze"), { method: "POST", body: JSON.stringify(payload) });
    modalRoot.innerHTML = "";
    toast("Agent 已完成定向重分析，请再次检查更新后的提案");
    await openReview();
  } catch (error) { toast(error.message, true); }
}

async function startExport(type) {
  try {
    await api(`/api/batches/${encodeURIComponent(state.batch.batch_id)}/export`, { method: "POST", body: JSON.stringify({ export_type: type }) });
    toast("导出任务已进入后台队列");
    await openBatch(state.batch.batch_id);
  } catch (error) { toast(error.message, true); }
}

function showExportChecks(exportId) {
  const record = state.batch.exports.find((item) => item.export_id === exportId);
  modalRoot.innerHTML = `<div class="modal-backdrop"><div class="modal"><div class="modal-head"><div><h2>导出资格检查</h2><p class="muted">系统不会为纯视频数据虚构 action/state。</p></div><button class="close-button" data-action="close-modal">×</button></div><div class="modal-body"><div class="events">${record.checks.map((check) => `<div class="event ${check.passed ? "success" : "error"}"><span class="event-dot"></span><p><strong>${escapeHtml(check.check_id)}</strong><br>${escapeHtml(check.message)}</p><span class="badge ${check.passed ? "success" : "danger"}">${check.passed ? "通过" : "失败"}</span></div>`).join("")}</div></div></div></div>`;
}

function showGuide() {
  modalRoot.innerHTML = `<div class="modal-backdrop"><div class="modal large"><div class="modal-head"><div><h2>非技术同事使用流程</h2><p class="muted">常规批次无需命令行，也不需要理解供应商原始目录结构。</p></div><button class="close-button" data-action="close-modal">×</button></div><div class="modal-body guide-steps">${[["1","准备数据","将合法导出的数据目录放入 data/inbox；内置样例无需复制。"],["2","新建批次","选择数据源和已审核 Profile，系统先展示 Episode、视角和字段映射。"],["3","导入与质检","点击一次启动；损坏、缺失或时间轴异常数据会被阻断。"],["4","Agent 预标注","选择本地 Ollama 或已配置线上模型，生成结构化任务、对象、结果和阶段。"],["5","人工复核","同步观看多视角视频，通过表单修改标签；必要时指定视角和区间重分析。"],["6","导出交付","批准结果导出为自包含 EDCA Bundle；具备 state/action/timestamp 才允许 LeRobot。"]].map(([n,t,d]) => `<div class="guide-step"><span>${n}</span><div><strong>${t}</strong><p>${d}</p></div></div>`).join("")}</div></div></div>`;
}

document.addEventListener("click", async (event) => {
  const target = event.target.closest("[data-action]");
  if (!target) return;
  const action = target.dataset.action;
  try {
    if (action === "new-batch") openNewBatch();
    else if (action === "close-modal") modalRoot.innerHTML = "";
    else if (action === "refresh") await loadBootstrap();
    else if (action === "home") await loadBootstrap();
    else if (action === "open-batch") await openBatch(target.dataset.batchId);
    else if (action === "prepare-batch") await startPrepare();
    else if (action === "configure-agent") openAgentConfig();
    else if (action === "open-review") await openReview();
    else if (action === "back-batch") await openBatch(state.batch.batch_id);
    else if (action === "select-review") { state.reviewIndex = Number(target.dataset.index); renderReview(); }
    else if (action === "toggle-play") togglePlay();
    else if (action === "seek-segment") seekVideos(Number(target.dataset.time));
    else if (action === "add-segment") addSegment();
    else if (action === "remove-segment") { target.closest(".segment-row").remove(); }
    else if (action === "reject-review") await rejectReview();
    else if (action === "reanalyze-review") openReanalysis();
    else if (action === "export") await startExport(target.dataset.exportType);
    else if (action === "show-export-checks") showExportChecks(target.dataset.exportId);
    else if (action === "show-guide") showGuide();
  } catch (error) { toast(error.message, true); }
});

document.addEventListener("change", (event) => {
  if (event.target.id === "source-id") syncProfileChoice();
});

document.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (event.target.id === "new-batch-form") await submitNewBatch(event.target);
  else if (event.target.id === "agent-form") await submitAgent(event.target);
  else if (event.target.id === "annotation-form") await approveReview(event.target);
  else if (event.target.id === "reanalyze-form") await submitReanalysis(event.target);
});

window.addEventListener("hashchange", () => {
  if (location.hash === "#/" && state.route !== "home") loadBootstrap().catch((error) => toast(error.message, true));
});

loadBootstrap().catch((error) => {
  app.innerHTML = `<div class="callout danger">工作台加载失败：${escapeHtml(error.message)}</div>`;
});
