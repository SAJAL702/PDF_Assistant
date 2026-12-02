"use strict";

const el = (id) => document.getElementById(id);
const state = { documents: [], selected: new Set(), busy: false, health: null, answer: "" };

function node(tag, className, text) {
  const result = document.createElement(tag);
  if (className) result.className = className;
  if (text !== undefined) result.textContent = String(text);
  return result;
}

function plural(count, noun) {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

function feedback(message, kind = "success") {
  const target = el("feedback");
  target.textContent = message;
  target.className = `feedback ${kind}`;
  target.hidden = !message;
}

function updateControls() {
  const hasSelection = state.selected.size > 0;
  const hasQuestion = el("question").value.trim().length >= 3;
  el("ask-button").disabled = state.busy || !hasSelection || !hasQuestion;
  el("search-button").disabled = state.busy || !hasSelection || !hasQuestion;
  for (const id of ["upload-button", "file-input", "load-sample", "select-all", "refresh-status"]) {
    el(id).disabled = state.busy;
  }
  document.querySelectorAll(".document-checkbox, .delete-document").forEach((item) => {
    item.disabled = state.busy;
  });
  el("question-form").setAttribute("aria-busy", String(state.busy));
  el("upload-button").setAttribute("aria-busy", String(state.busy));
  el("selection-summary").textContent = state.documents.length
    ? `${state.selected.size} of ${state.documents.length} selected`
    : "No documents yet";
  el("select-all").hidden = state.documents.length === 0;
  el("select-all").textContent = state.selected.size === state.documents.length ? "Deselect all" : "Select all";
}

function busy(value) {
  state.busy = value;
  updateControls();
}

async function request(path, options = {}, timeout = 300000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    const response = await fetch(path, { ...options, signal: controller.signal });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : null;
      throw new Error(detail || `The request could not be completed (${response.status}).`);
    }
    return data;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("This request took too long. Check the app terminal and try again.");
    if (error instanceof TypeError) throw new Error("Cannot reach the app. Make sure the server is still running, then try again.");
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

function showHealth(data) {
  state.health = data;
  const maxMB = data.limits?.max_upload_mb || 20;
  el("upload-limit").textContent = `Text-based PDFs · Up to ${maxMB} MB each`;
  const demo = data.mode === "demo";
  el("demo-banner").hidden = !demo;
  el("model-status-dot").className = "status-dot";
  el("connection-detail").hidden = true;
  if (demo) {
    el("model-status").textContent = "Demo workspace";
    el("model-status-dot").classList.add("warning");
  } else if (data.llm?.reachable && data.llm?.available) {
    el("model-status").textContent = `${data.llm.model} · Ready`;
    el("model-status-dot").classList.add("ready");
  } else {
    el("model-status-dot").classList.add("warning");
    el("model-status").textContent = data.llm?.reachable ? "Model not installed" : "Ollama not connected";
    const detail = data.llm?.error || "Open Ollama and make sure your chat model is installed. You can still upload PDFs and search passages.";
    el("connection-detail").textContent = detail;
    el("connection-detail").hidden = false;
  }
}

async function refreshHealth(quiet = true) {
  try {
    const data = await request("/api/health", {}, 20000);
    showHealth(data);
    if (!quiet) feedback("Model status refreshed.");
  } catch (error) {
    el("model-status").textContent = "Server unavailable";
    el("model-status-dot").className = "status-dot warning";
    if (!quiet) feedback(error.message, "error");
  }
}

function deleteIcon() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 20 20");
  svg.setAttribute("fill", "none");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", "M4 6h12M8 3h4l1 3H7l1-3ZM6 6l1 11h6l1-11M9 9v5M11 9v5");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "1.3");
  path.setAttribute("stroke-linecap", "round");
  path.setAttribute("stroke-linejoin", "round");
  svg.append(path);
  return svg;
}

function renderDocuments() {
  const list = el("document-list");
  list.replaceChildren();
  el("document-count").textContent = state.documents.length;
  el("library-empty").hidden = state.documents.length > 0;
  for (const doc of state.documents) {
    const row = node("div", `document-item${state.selected.has(doc.id) ? " selected" : ""}`);
    const label = node("label", "document-label");
    const checkbox = node("input", "document-checkbox");
    checkbox.type = "checkbox";
    checkbox.checked = state.selected.has(doc.id);
    checkbox.setAttribute("aria-label", `Use ${doc.filename} for questions`);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) state.selected.add(doc.id);
      else state.selected.delete(doc.id);
      row.classList.toggle("selected", checkbox.checked);
      updateControls();
    });
    const text = node("span", "document-text");
    text.append(node("span", "document-name", doc.filename));
    text.append(node("span", "document-meta", `${plural(doc.pages, "page")} · ${plural(doc.chunks, "passage")}`));
    label.append(checkbox, text);
    const remove = node("button", "delete-document");
    remove.type = "button";
    remove.title = `Remove ${doc.filename}`;
    remove.setAttribute("aria-label", `Remove ${doc.filename}`);
    remove.append(deleteIcon());
    remove.addEventListener("click", () => deleteDocument(doc));
    row.append(label, remove);
    list.append(row);
  }
  updateControls();
}

async function refreshDocuments(selectNew = false) {
  const data = await request("/api/documents", {}, 20000);
  const previousIds = new Set(state.documents.map((doc) => doc.id));
  state.documents = data.documents || [];
  const existingIds = new Set(state.documents.map((doc) => doc.id));
  state.selected = new Set([...state.selected].filter((id) => existingIds.has(id)));
  if (selectNew) {
    for (const doc of state.documents) if (!previousIds.has(doc.id)) state.selected.add(doc.id);
  }
  renderDocuments();
}

function clearResult() {
  state.answer = "";
  el("result-panel").hidden = true;
  el("welcome-panel").hidden = false;
}

async function deleteDocument(doc) {
  if (state.busy || !window.confirm(`Remove "${doc.filename}" from this app? This removes its saved PDF and search index.`)) return;
  busy(true);
  feedback("Removing document…", "loading");
  try {
    await request(`/api/documents/${encodeURIComponent(doc.id)}`, { method: "DELETE" });
    await refreshDocuments();
    clearResult();
    feedback(`Removed ${doc.filename}.`);
  } catch (error) {
    feedback(error.message, "error");
  } finally {
    busy(false);
  }
}

async function uploadFiles(files) {
  if (state.busy || !files.length) return;
  const selected = [...files];
  const maxMB = state.health?.limits?.max_upload_mb || 20;
  const invalid = selected.find((file) => !file.name.toLowerCase().endsWith(".pdf") || file.size > maxMB * 1024 * 1024 || file.size === 0);
  if (invalid) {
    feedback(`Choose a non-empty PDF up to ${maxMB} MB. Please check: ${invalid.name}`, "error");
    el("file-input").value = "";
    return;
  }
  busy(true);
  let completed = 0;
  let duplicates = 0;
  const warnings = [];
  try {
    for (let i = 0; i < selected.length; i++) {
      const file = selected[i];
      feedback(`Preparing ${file.name} (${i + 1}/${selected.length})… The first upload may take longer while the embedding model loads.`, "loading");
      const form = new FormData();
      form.append("file", file);
      const result = await request("/api/documents", { method: "POST", body: form });
      completed++;
      if (result.duplicate) duplicates++;
      if (result.document?.id) state.selected.add(result.document.id);
      warnings.push(...(result.warnings || []));
      await refreshDocuments(true);
    }
    clearResult();
    let message = `${plural(completed, "document")} ready. Ask a question to begin.`;
    if (duplicates) message += ` ${plural(duplicates, "file")} already existed and was reused.`;
    if (warnings.length) message += ` ${warnings.join(" ")}`;
    feedback(message);
  } catch (error) {
    const prefix = completed ? `${plural(completed, "document")} prepared. ` : "";
    feedback(`${prefix}${error.message}`, "error");
  } finally {
    el("file-input").value = "";
    busy(false);
    refreshHealth();
  }
}

async function loadSample() {
  if (state.busy) return;
  busy(true);
  feedback("Preparing the sample agreement… The first upload may take longer while the embedding model loads.", "loading");
  try {
    const result = await request("/api/demo-document", { method: "POST" });
    if (result.document?.id) state.selected.add(result.document.id);
    await refreshDocuments(true);
    clearResult();
    feedback(`The fictional sample agreement is ready. Choose an example question or write your own.${result.warnings?.length ? ` ${result.warnings.join(" ")}` : ""}`);
  } catch (error) {
    feedback(error.message, "error");
  } finally {
    busy(false);
    refreshHealth();
  }
}

function renderSources(sources) {
  const list = el("source-list");
  list.replaceChildren();
  el("source-count").textContent = plural(sources.length, "passage");
  if (!sources.length) {
    list.append(node("p", "no-sources", "No matching passages were found. Try a more specific question or select another document."));
    return;
  }
  for (const source of sources) {
    const card = node("article", "source-card");
    const top = node("div", "source-topline");
    const label = node("div", "source-label");
    label.append(node("span", "source-citation", source.citation));
    label.append(node("span", "source-file", source.filename));
    const page = Number.isInteger(source.page) && source.page > 0 ? source.page : 1;
    const link = node("a", "source-page", `Open PDF · page ${page} ↗`);
    link.href = `/api/documents/${encodeURIComponent(source.document_id)}/file#page=${page}`;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.setAttribute("aria-label", `Open ${source.filename}, PDF page ${page}, in a new tab`);
    top.append(label, link);
    card.append(top, node("p", "source-excerpt", source.text));
    if (Number.isFinite(source.score)) {
      const score = node("span", "source-score", `Retrieval score ${source.score.toFixed(3)}`);
      score.title = "A score used to rank matching passages, not a measure of factual certainty.";
      card.append(score);
    }
    list.append(card);
  }
}

function renderResult(data, question, searchOnly) {
  const sourceQuote = !searchOnly && data.answer_type === "source_quote";
  state.answer = searchOnly ? "" : (data.answer || "");
  el("welcome-panel").hidden = true;
  el("result-panel").hidden = false;
  el("result-eyebrow").textContent = searchOnly ? "DOCUMENT SEARCH" : sourceQuote ? "DIRECT SOURCE QUOTATION" : data.mode === "demo" ? "DEMO EXCERPTS" : "YOUR ANSWER";
  el("result-heading").textContent = searchOnly ? "Passages worth a closer look" : sourceQuote ? "Top retrieved passage" : data.refused ? "An answer could not be supported" : "Here’s what the documents say";
  el("asked-question").textContent = question;
  el("answer-text").textContent = state.answer;
  el("answer-text").hidden = searchOnly;
  el("answer-text").classList.toggle("refused", Boolean(data.refused));
  el("copy-answer").hidden = searchOnly || !state.answer;
  el("copy-answer").textContent = sourceQuote ? "Copy quotation" : "Copy answer";
  el("answer-warnings").textContent = (data.warnings || []).join("\n");
  el("answer-warnings").hidden = !data.warnings?.length;
  el("sources-heading").textContent = searchOnly ? "Matching passages" : "Retrieved passages";
  renderSources(data.sources || []);
}

async function ask(searchOnly = false) {
  if (state.busy) return;
  const question = el("question").value.trim();
  if (question.length < 3) {
    el("question").focus();
    feedback("Enter a question with at least 3 characters.", "error");
    return;
  }
  if (!state.selected.size) {
    feedback("Select at least one document to search.", "error");
    return;
  }
  busy(true);
  feedback(searchOnly ? "Searching your selected documents…" : "Finding relevant passages and preparing your answer…", "loading");
  try {
    const data = await request(searchOnly ? "/api/search" : "/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, document_ids: [...state.selected] }),
    }, searchOnly ? 300000 : 420000);
    renderResult(data, question, searchOnly);
    feedback("");
    el("result-panel").scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth", block: "nearest" });
  } catch (error) {
    feedback(error.message, "error");
  } finally {
    busy(false);
  }
}

el("upload-button").addEventListener("click", () => el("file-input").click());
el("file-input").addEventListener("change", (event) => uploadFiles(event.target.files));
el("load-sample").addEventListener("click", loadSample);
el("refresh-status").addEventListener("click", () => refreshHealth(false));
el("question").addEventListener("input", updateControls);
el("question-form").addEventListener("submit", (event) => { event.preventDefault(); ask(false); });
el("search-button").addEventListener("click", () => ask(true));
el("question").addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    ask(false);
  }
});
el("select-all").addEventListener("click", () => {
  state.selected = state.selected.size === state.documents.length ? new Set() : new Set(state.documents.map((doc) => doc.id));
  renderDocuments();
});
document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => {
    el("question").value = button.dataset.question;
    el("question").focus();
    updateControls();
  });
});
el("copy-answer").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(state.answer);
    el("copy-answer").textContent = "Copied";
  } catch {
    feedback("Copy is unavailable in this browser. You can select and copy the answer text directly.", "error");
  }
});

const dropzone = el("upload-button");
for (const name of ["dragenter", "dragover"]) {
  dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    if (!state.busy) dropzone.classList.add("drag-over");
  });
}
for (const name of ["dragleave", "drop"]) {
  dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    dropzone.classList.remove("drag-over");
  });
}
dropzone.addEventListener("drop", (event) => uploadFiles(event.dataTransfer.files));
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => event.preventDefault());

async function initialize() {
  busy(true);
  const results = await Promise.allSettled([refreshHealth(), refreshDocuments(true)]);
  for (const result of results) if (result.status === "rejected") feedback(result.reason.message, "error");
  busy(false);
}

initialize();
