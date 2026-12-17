const $ = (id) => document.getElementById(id);

const state = {
  sessionId: sessionStorage.getItem("kb-session-id") || crypto.randomUUID(),
  mode: sessionStorage.getItem("kb-mode") || "agent",
  apiKey: sessionStorage.getItem("kb-api-key") || "",
  busy: false,
  documents: [],
  status: null,
};
sessionStorage.setItem("kb-session-id", state.sessionId);

const notice = $("notice");
const questionInput = $("question");

function node(tag, className = "", text = "") {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== "") element.textContent = text;
  return element;
}

function showNotice(text, isError = false) {
  notice.textContent = text || "";
  notice.classList.toggle("error", Boolean(isError));
}

function formatTime(value) {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" });
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return "";
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / 1024 / 1024).toFixed(1) + " MB";
}

function safeHttpUrl(value) {
  try {
    const url = new URL(String(value));
    if (url.protocol === "http:" || url.protocol === "https:") return url.href;
  } catch (error) {
    return null;
  }
  return null;
}

function formatDate(value) {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleDateString("zh-CN");
}

async function api(path, options = {}) {
  const { method = "GET", body, headers = {} } = options;
  const requestHeaders = { ...headers };
  if (state.apiKey) requestHeaders["X-API-Key"] = state.apiKey;

  const request = { method, headers: requestHeaders };
  if (body instanceof FormData) {
    request.body = body;
  } else if (body !== undefined) {
    requestHeaders["Content-Type"] = "application/json";
    request.body = JSON.stringify(body);
  }

  let response = await fetch("/api/" + path, request);
  if (response.status === 401) {
    const entered = window.prompt("请输入服务端配置的 API_KEY：", state.apiKey);
    if (entered !== null) {
      state.apiKey = entered.trim();
      sessionStorage.setItem("kb-api-key", state.apiKey);
      if (state.apiKey) return api(path, options);
    }
  }

  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof payload.detail === "string" ? payload.detail : "请求失败，请检查本机服务状态。";
    throw new Error(detail);
  }
  return payload;
}

function setBusy(value) {
  state.busy = value;
  ["upload-button", "examples-button", "new-chat", "mode-agent", "mode-rag", "send-button"].forEach((id) => {
    const element = $(id);
    if (element) element.disabled = value;
  });
  document.querySelectorAll(".delete-button").forEach((button) => {
    button.disabled = value;
  });
  questionInput.setAttribute("aria-busy", String(value));
}

async function run(label, action) {
  if (state.busy) return;
  setBusy(true);
  showNotice(label);
  try {
    await action();
  } catch (error) {
    showNotice(error.message, true);
  } finally {
    setBusy(false);
    scrollToBottom();
  }
}

function scrollToBottom() {
  const scroller = $("chat-scroll");
  requestAnimationFrame(() => {
    scroller.scrollTop = scroller.scrollHeight;
  });
}

/* ----------------------------- documents ---------------------------- */
function renderStatus() {
  const data = state.status;
  const panel = $("status-panel");
  panel.replaceChildren();
  const caption = $("mode-caption");

  if (!data) {
    caption.textContent = "本地服务连接中…";
    return;
  }

  const llmAvailable = data.llm.mode === "ollama" && data.llm.available;
  const llmLabel = data.llm.mode === "ollama" ? data.llm.model : "原文摘录模式";
  addStatusRow(panel, "LLM", llmLabel, llmAvailable);
  addStatusRow(panel, "Embedding", data.embedding.model, data.embedding.available);
  addStatusRow(panel, "向量库", data.vector.backend, true);
  if (data.web_search) {
    const web = data.web_search;
    const webLabel = web.available
      ? web.provider
      : web.enabled
        ? `缺少 ${web.key_env}`
        : "已关闭";
    addStatusRow(panel, "联网搜索", webLabel, web.available);
  }

  if (data.agent.enabled && data.llm.available) {
    const toolCount = Array.isArray(data.agent.tools) ? data.agent.tools.length : 0;
    caption.textContent = `ReAct Agent 已就绪 · ${toolCount} 个工具可用`;
  } else if (data.llm.mode === "extract") {
    caption.textContent = "检索摘录模式 · 不会调用本地大模型";
  } else if (!data.llm.available) {
    caption.textContent = "本地模型暂不可用，回答会自动降级为检索摘录";
  } else {
    caption.textContent = "直接 RAG 模式";
  }
}

function addStatusRow(panel, label, value, healthy) {
  const row = node("div", "status-row");
  row.append(node("span", "", label));
  const strong = node("strong");
  const dot = node("i", "status-dot " + (healthy ? "ok" : "warn"));
  dot.setAttribute("aria-hidden", "true");
  strong.append(dot, document.createTextNode(String(value)));
  row.append(strong);
  panel.append(row);
}

function renderDocuments() {
  const list = $("document-list");
  list.replaceChildren();
  $("document-count").textContent = String(state.documents.length);

  if (!state.documents.length) {
    list.append(node("div", "empty-documents", "还没有文档。\n上传 PDF / TXT，或先导入示例制度。"));
    return;
  }

  state.documents.forEach((doc) => {
    const row = node("div", "document-item");
    const extension = (doc.filename.split(".").pop() || "?").slice(0, 4).toUpperCase();
    row.append(node("div", "document-icon", extension));

    const info = node("div", "document-info");
    const name = node("div", "document-name", doc.filename);
    name.title = doc.filename;
    info.append(name);
    info.append(
      node(
        "div",
        "document-meta",
        `${doc.chunk_count} 个片段 · ${formatBytes(doc.size_bytes)}`
      )
    );

    const remove = node("button", "delete-button", "✕");
    remove.type = "button";
    remove.title = `删除《${doc.filename}》`;
    remove.setAttribute("aria-label", `删除《${doc.filename}》`);
    remove.addEventListener("click", () => deleteDocument(doc));

    row.append(info, remove);
    list.append(row);
  });
}

async function refreshDocuments() {
  state.documents = await api("documents");
  renderDocuments();
  renderSuggestions();
}

async function deleteDocument(doc) {
  if (state.busy) return;
  if (!window.confirm(`删除《${doc.filename}》后，所有会话记忆也会一并清空。继续吗？`)) return;
  await run("正在删除文档并清空会话记忆…", async () => {
    await api("documents/" + encodeURIComponent(doc.id), { method: "DELETE" });
    startFreshSession(false);
    await refreshDocuments();
    showNotice("文档已删除，会话记忆已清空。");
  });
}

async function uploadFiles(files) {
  if (!files.length) return;
  const uploaded = [];
  const failed = [];
  await run("正在解析、语义分块并建立向量索引…", async () => {
    for (const file of files) {
      const form = new FormData();
      form.append("file", file);
      try {
        const result = await api("documents", { method: "POST", body: form });
        if (result.duplicate) {
          failed.push(`${file.name}：内容已存在，已跳过`);
        } else {
          uploaded.push(file.name);
        }
      } catch (error) {
        failed.push(`${file.name}：${error.message}`);
      }
    }
    await refreshDocuments();
    if (uploaded.length) {
      showNotice(`已导入 ${uploaded.length} 份文档。${failed.length ? "部分文件未导入。" : ""}`);
    }
    if (failed.length) {
      console.warn("上传失败：", failed);
      if (!uploaded.length) throw new Error(failed[0]);
      showNotice(`已导入 ${uploaded.length} 份，${failed.length} 份未导入：${failed[0]}`, true);
    }
  });
}

async function importExamples() {
  await run("正在导入示例制度…", async () => {
    const results = await api("examples", { method: "POST" });
    const imported = results.filter((item) => !item.duplicate).length;
    const duplicates = results.length - imported;
    await refreshDocuments();
    if (imported) {
      showNotice(`已导入 ${imported} 份示例制度。${duplicates ? `跳过 ${duplicates} 份重复文档。` : ""}`);
    } else {
      showNotice("示例制度已全部存在，无需重复导入。");
    }
  });
}

/* ----------------------------- suggestions -------------------------- */
function renderSuggestions() {
  const container = $("suggestions");
  container.replaceChildren();
  const webAvailable = Boolean(state.status?.web_search?.available);
  const addSuggestion = (text) => {
    const button = node("button", "suggestion", text);
    button.type = "button";
    button.addEventListener("click", () => {
      questionInput.value = text;
      submitQuestion();
    });
    container.append(button);
  };

  if (!state.documents.length) {
    const hint = node("div", "empty-documents", "上传 PDF / TXT，或先导入示例制度开始体验。");
    hint.style.margin = "0 auto";
    hint.style.maxWidth = "430px";
    container.append(hint);
    if (webAvailable) addSuggestion("联网搜索今天上海天气");
    return;
  }

  const names = state.documents.map((doc) => doc.filename);
  const suggestions = ["知识库有哪些文档？"];
  if (names.some((name) => name.includes("差旅"))) {
    suggestions.push("差旅报销的住宿费上限是多少？");
    suggestions.push("差旅报销需要提供哪些材料？");
    suggestions.push("把 450 元乘以 5 晚是多少？");
  } else if (names.some((name) => name.includes("休假"))) {
    suggestions.push("年假申请需要提前几天？");
  } else {
    suggestions.push(`《${names[0]}》主要讲了什么？`);
  }
  if (names.some((name) => name.includes("休假")) && !suggestions.includes("年假申请需要提前几天？")) {
    suggestions.push("年假申请需要提前几天？");
  }
  if (webAvailable) suggestions.push("联网搜索 DeepSeek V4.1 最近更新");

  suggestions.slice(0, webAvailable ? 5 : 4).forEach(addSuggestion);
}

/* ------------------------------- messages --------------------------- */
function showEmptyState(show) {
  $("empty-state").hidden = !show;
}

function addUserMessage(text) {
  const message = node("div", "message user");
  const body = node("div", "message-body");
  body.append(node("div", "bubble", text));
  message.append(body);
  $("message-list").append(message);
  showEmptyState(false);
  scrollToBottom();
}

function addAssistantPlaceholder() {
  const message = node("div", "message assistant");
  const avatar = node("div", "avatar", "知");
  const body = node("div", "message-body");
  const head = node("div", "message-head");
  head.append(node("span", "badge", "思考中"));
  body.append(head);
  body.append(node("div", "bubble", "正在分析问题并调用工具…"));
  message.append(avatar, body);
  $("message-list").append(message);
  showEmptyState(false);
  scrollToBottom();
  return message;
}

function badgeClass(mode) {
  if (mode === "agent") return "badge agent";
  if (mode === "fallback") return "badge fallback";
  if (mode === "refused") return "badge refused";
  return "badge";
}

function modeLabel(mode) {
  return {
    agent: "ReAct Agent",
    rag: "RAG 直答",
    fallback: "检索摘录",
    refused: "依据不足",
  }[mode] || "历史回答";
}

function addAssistantMessage(data, options = {}) {
  const persisted = Boolean(options.persisted);
  const message = node("div", "message assistant");
  const avatar = node("div", "avatar", "知");
  const body = node("div", "message-body");
  const head = node("div", "message-head");

  if (!persisted && data.mode) {
    head.append(node("span", badgeClass(data.mode), modeLabel(data.mode)));
  } else if (persisted) {
    head.append(node("span", "badge", "历史回答"));
  }
  if (data.created_at || !persisted) {
    head.append(node("span", "message-time", formatTime(data.created_at || new Date().toISOString())));
  }
  body.append(head);

  const bubble = node("div", "bubble", data.content || data.answer || "");
  body.append(bubble);

  if (data.fallback_reason) {
    body.append(node("div", "fallback-note", data.fallback_reason));
  }

  const sources = data.sources || [];
  if (sources.length) {
    const details = node("details", "sources");
    details.open = true;
    details.append(node("summary", "", `参考来源 · ${sources.length} 条`));
    const list = node("div", "source-list");
    sources.forEach((source) => {
      const isWeb = source.source_type === "web";
      const item = node("div", "source-item");
      const sourceHead = node("div", "source-head");
      const sourceName = node("span", "source-name");
      if (isWeb) {
        sourceName.append(node("span", "source-tag", "网页"));
        const title = source.title || source.filename || "未命名网页";
        const href = safeHttpUrl(source.url);
        if (href) {
          const link = node("a", "source-link", title);
          link.href = href;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.title = "在新窗口打开来源网页";
          sourceName.append(link);
        } else {
          sourceName.append(document.createTextNode(title));
        }
      } else {
        sourceName.textContent = `《${source.filename || "未知文档"}》`;
      }
      sourceHead.append(sourceName);
      if (isWeb) {
        if (source.site_name) {
          sourceHead.append(node("span", "source-location", source.site_name));
        }
        const date = formatDate(source.published_at);
        if (date) {
          sourceHead.append(node("span", "source-date", date));
        }
      } else if (source.page) {
        sourceHead.append(node("span", "source-location", `第 ${source.page} 页`));
      }
      if (typeof source.vector_score === "number") {
        const score = `相似度 ${source.vector_score.toFixed(2)} · 重排 ${(source.rerank_score || 0).toFixed(2)}`;
        sourceHead.append(node("span", "source-score", score));
      } else if (isWeb && typeof source.search_score === "number") {
        sourceHead.append(
          node("span", "source-score", `搜索评分 ${source.search_score.toFixed(2)}`)
        );
      }
      item.append(sourceHead);
      item.append(node("p", "source-text", source.text || ""));
      list.append(item);
    });
    details.append(list);
    body.append(details);
  }

  const steps = data.steps || [];
  if (steps.length) {
    const details = node("details", "trace");
    details.append(node("summary", "", `工具调用过程 · ${steps.length} 步`));
    const list = node("div", "step-list");
    steps.forEach((step, index) => {
      const item = node("div", "step-item");
      item.append(node("div", "step-head", `${index + 1}. ${step.tool}`));
      try {
        item.append(
          node("pre", "step-arguments", JSON.stringify(step.arguments || {}, null, 2))
        );
      } catch (error) {
        item.append(node("pre", "step-arguments", String(step.arguments || "")));
      }
      if (step.observation) {
        item.append(node("div", "step-observation", "观察：" + step.observation));
      }
      list.append(item);
    });
    details.append(list);
    body.append(details);
  }

  if (typeof data.total_ms === "number") {
    const pieces = [];
    if (typeof data.retrieval_ms === "number") pieces.push(`检索 ${Math.round(data.retrieval_ms)} ms`);
    if (typeof data.generation_ms === "number") pieces.push(`生成 ${Math.round(data.generation_ms)} ms`);
    pieces.push(`总计 ${Math.round(data.total_ms)} ms`);
    body.append(node("div", "meta-line", pieces.join(" · ")));
  }

  message.append(avatar, body);
  $("message-list").append(message);
  showEmptyState(false);
  scrollToBottom();
}

function addErrorMessage(text) {
  const message = node("div", "message assistant error");
  const avatar = node("div", "avatar", "!");
  const body = node("div", "message-body");
  const head = node("div", "message-head");
  head.append(node("span", "badge refused", "请求失败"));
  body.append(head);
  body.append(node("div", "bubble", text || "抱歉，请求失败，请稍后重试。"));
  message.append(avatar, body);
  $("message-list").append(message);
  showEmptyState(false);
  scrollToBottom();
}

async function loadHistory() {
  const messages = await api(`sessions/${state.sessionId}/messages`);
  const list = $("message-list");
  list.replaceChildren();
  if (!messages.length) {
    showEmptyState(true);
    return;
  }
  messages.forEach((message) => {
    if (message.role === "user") {
      addUserMessage(message.content);
    } else if (message.role === "assistant") {
      addAssistantMessage(
        {
          answer: message.content,
          content: message.content,
          sources: message.sources || [],
          created_at: message.created_at,
        },
        { persisted: true }
      );
    }
  });
  showEmptyState(false);
  scrollToBottom();
}

/* -------------------------------- chat ------------------------------ */
async function submitQuestion() {
  if (state.busy) return;
  const question = questionInput.value.trim();
  if (!question) return;

  questionInput.value = "";
  autoSize();
  showNotice("");
  addUserMessage(question);
  const pending = addAssistantPlaceholder();
  setBusy(true);

  try {
    const result = await api("chat", {
      method: "POST",
      body: {
        question,
        session_id: state.sessionId,
        mode: state.mode,
      },
    });
    pending.remove();
    if (result.session_id && result.session_id !== state.sessionId) {
      state.sessionId = result.session_id;
      sessionStorage.setItem("kb-session-id", state.sessionId);
    }
    addAssistantMessage(result);
  } catch (error) {
    pending.remove();
    addErrorMessage(error.message);
    showNotice(error.message, true);
  } finally {
    setBusy(false);
    scrollToBottom();
    questionInput.focus();
  }
}

function startFreshSession(deleteRemote = true) {
  const oldSession = state.sessionId;
  if (deleteRemote) {
    api(`sessions/${oldSession}`, { method: "DELETE" }).catch(() => {});
  }
  state.sessionId = crypto.randomUUID();
  sessionStorage.setItem("kb-session-id", state.sessionId);
  $("message-list").replaceChildren();
  showEmptyState(true);
}

async function deleteRemoteSession() {
  await api(`sessions/${state.sessionId}`, { method: "DELETE" });
}

/* ------------------------------- events ----------------------------- */
function setMode(mode) {
  state.mode = mode === "rag" ? "rag" : "agent";
  sessionStorage.setItem("kb-mode", state.mode);
  $("mode-agent").classList.toggle("active", state.mode === "agent");
  $("mode-rag").classList.toggle("active", state.mode === "rag");
  $("mode-agent").setAttribute("aria-pressed", String(state.mode === "agent"));
  $("mode-rag").setAttribute("aria-pressed", String(state.mode === "rag"));
  $("generation-mode-label").textContent = state.mode === "agent" ? "Agent 模式" : "RAG 直答模式";
}

function autoSize() {
  questionInput.style.height = "auto";
  questionInput.style.height = Math.min(questionInput.scrollHeight, 160) + "px";
}

$("upload-button").addEventListener("click", () => $("file-input").click());
$("file-input").addEventListener("change", async (event) => {
  const files = Array.from(event.target.files || []);
  event.target.value = "";
  await uploadFiles(files);
});
$("examples-button").addEventListener("click", importExamples);

$("new-chat").addEventListener("click", async () => {
  if (state.busy) return;
  await run("正在开启新对话…", async () => {
    await deleteRemoteSession();
    startFreshSession(false);
    questionInput.focus();
    showNotice("已开启新对话。");
  });
});

$("mode-agent").addEventListener("click", () => !state.busy && setMode("agent"));
$("mode-rag").addEventListener("click", () => !state.busy && setMode("rag"));

$("chat-form").addEventListener("submit", (event) => {
  event.preventDefault();
  submitQuestion();
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    submitQuestion();
  }
});
questionInput.addEventListener("input", autoSize);

async function initialize() {
  setMode(state.mode);
  setBusy(false);
  try {
    state.status = await api("status");
    renderStatus();
    await refreshDocuments();
    await loadHistory();
  } catch (error) {
    showNotice(error.message, true);
    renderStatus();
  }
}

initialize();
