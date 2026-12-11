"use strict";

const $ = (sel) => document.querySelector(sel);
const PRIORITY_COLORS = { P1: "#d64545", P2: "#e8883a", P3: "#d9a920", P4: "#7f95ad" };

const state = {
  meta: null,
  tickets: [],
  stats: null,
  selectedId: null,
  editing: false,
  chart: null,
  filters: { category: "", priority: "", team: "", sentiment: "", q: "" },
};

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  let data = null;
  try { data = await res.json(); } catch { /* non-JSON error page */ }
  if (!res.ok) throw new Error((data && data.error) || `Request failed (${res.status})`);
  return data;
}

function setStatus(message, kind = "ok") {
  const el = $("#status");
  el.textContent = message;
  el.className = `status ${kind}`;
}

function setBusy(busy) {
  ["#btn-triage", "#btn-sample", "#btn-clear"].forEach((s) => { $(s).disabled = busy; });
  $("#dropzone").style.pointerEvents = busy ? "none" : "";
}

function queryString() {
  const params = new URLSearchParams();
  Object.entries(state.filters).forEach(([k, v]) => { if (v) params.set(k, v); });
  const qs = params.toString();
  return qs ? `?${qs}` : "";
}

/* ---------- loading ---------- */
async function refresh() {
  const [t, s] = await Promise.all([api(`/api/tickets${queryString()}`), api(`/api/stats${queryString()}`)]);
  state.tickets = t.tickets;
  state.stats = s;
  if (state.selectedId && !state.tickets.some((x) => x.id === state.selectedId)) state.selectedId = null;
  if (!state.selectedId && state.tickets.length) state.selectedId = state.tickets[0].id;
  render();
}

function render() {
  renderTable();
  renderResult();
  renderChart();
}

/* ---------- table ---------- */
function summaryOf(t) {
  const text = t.subject ? `${t.subject}: ${t.body}` : t.body;
  return text.length > 90 ? `${text.slice(0, 90)}…` : text;
}

function renderTable() {
  const body = $("#tickets-body");
  $("#count").textContent = state.tickets.length ? `(${state.tickets.length})` : "";
  if (!state.tickets.length) {
    body.innerHTML = '<tr class="empty-row"><td colspan="7">No tickets yet. Paste one above or load the samples.</td></tr>';
    return;
  }
  body.innerHTML = state.tickets.map((t) => `
    <tr data-id="${t.id}" tabindex="0" class="${t.id === state.selectedId ? "selected" : ""}">
      <td>${esc(t.display_id)}</td>
      <td class="summary">${esc(summaryOf(t))}</td>
      <td>${esc(t.category)}</td>
      <td><span class="dot" style="background:${PRIORITY_COLORS[t.priority]}"></span>${esc(t.priority)} · ${esc(t.priority_label)}</td>
      <td>${esc(t.sentiment)}</td>
      <td>${esc(t.team)}</td>
      <td class="muted">${esc(t.engine)}</td>
    </tr>`).join("");
}

function selectRow(row) {
  if (!row || !row.dataset.id) return;
  state.selectedId = Number(row.dataset.id);
  state.editing = false;
  renderTable();
  renderResult();
  $("#result-card").scrollIntoView({ block: "nearest", behavior: "smooth" });
}

/* ---------- result card ---------- */
function renderResult() {
  const card = $("#result-card");
  const t = state.tickets.find((x) => x.id === state.selectedId);
  if (!t) {
    card.innerHTML = '<div class="empty">Triage a ticket to see its category, priority, team and a drafted reply here.</div>';
    return;
  }
  const replyHtml = state.editing
    ? `<textarea id="reply-edit" maxlength="1200" aria-label="Edit drafted reply">${esc(t.reply)}</textarea>`
    : `<div class="reply-box" id="reply-text">${esc(t.reply)}</div>`;
  card.innerHTML = `
    <div class="result-title"><h3>Ticket ${esc(t.display_id)}</h3><span class="muted small">${esc(t.engine)}</span></div>
    <div class="chips">
      <span class="chip">${esc(t.category)}</span>
      <span class="chip ${t.priority.toLowerCase()}">${esc(t.priority)} · ${esc(t.priority_label)}</span>
      <span class="chip">${esc(t.sentiment)}</span>
    </div>
    <div class="route"><strong>Route to:</strong> ${esc(t.team)}</div>
    <span class="field-label">Drafted reply</span>
    ${replyHtml}
    <div class="row">
      <button class="btn" id="btn-copy" type="button">Copy reply</button>
      <button class="btn" id="btn-edit" type="button">${state.editing ? "Save" : "Edit"}</button>
      ${state.editing ? '<button class="btn ghost" id="btn-cancel" type="button">Cancel</button>' : ""}
    </div>
    ${t.engine === "offline-fallback" ? '<div class="note">The AI model was unavailable for this ticket, so the built-in rule-based engine answered. Review it before sending.</div>' : ""}
    <details class="original"><summary>Original ticket</summary><p>${esc(t.subject ? `${t.subject}\n\n${t.body}` : t.body)}</p></details>`;
}

async function copyReply() {
  const t = state.tickets.find((x) => x.id === state.selectedId);
  if (!t) return;
  try {
    await navigator.clipboard.writeText(t.reply);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = t.reply;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  const btn = $("#btn-copy");
  if (btn) { btn.textContent = "Copied ✓"; setTimeout(() => { if ($("#btn-copy")) $("#btn-copy").textContent = "Copy reply"; }, 1500); }
}

async function toggleEdit() {
  if (!state.editing) { state.editing = true; renderResult(); $("#reply-edit").focus(); return; }
  const reply = $("#reply-edit").value.trim();
  try {
    await api(`/api/tickets/${state.selectedId}`, {
      method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ reply }),
    });
    state.editing = false;
    setStatus("Reply saved.");
    await refresh();
  } catch (err) { setStatus(err.message, "error"); }
}

/* ---------- chart ---------- */
function renderChart() {
  const s = state.stats;
  const canvas = $("#chart");
  const fallback = $("#chart-fallback");
  if (!s) return;
  const empty = s.total === 0;
  canvas.parentElement.style.display = empty || !window.Chart ? "none" : "";
  fallback.innerHTML = "";

  if (empty) { fallback.innerHTML = '<div class="empty">No data yet.</div>'; return; }

  if (!window.Chart) { // Chart.js CDN blocked/offline: simple CSS bars instead
    const max = Math.max(...s.by_category, 1);
    fallback.innerHTML = s.categories.map((c, i) => `
      <div class="bar-row"><span>${esc(c)}</span>
        <div class="bar-track">${s.priorities.map((p) => `<div class="bar-seg" title="${p}: ${s.matrix[p][i]}" style="width:${(s.matrix[p][i] / max) * 100}%;background:${PRIORITY_COLORS[p]}"></div>`).join("")}</div>
        <span>${s.by_category[i]}</span></div>`).join("");
    return;
  }

  const textColor = getComputedStyle(document.documentElement).getPropertyValue("--muted").trim() || "#666";
  const gridColor = getComputedStyle(document.documentElement).getPropertyValue("--border").trim() || "#ddd";
  const datasets = s.priorities.map((p) => ({
    label: `${p} ${s.priority_labels[p]}`, data: s.matrix[p], backgroundColor: PRIORITY_COLORS[p], borderRadius: 3,
  }));
  if (state.chart) {
    state.chart.data.labels = s.categories;
    state.chart.data.datasets = datasets;
    state.chart.update();
    return;
  }
  state.chart = new Chart(canvas, {
    type: "bar",
    data: { labels: s.categories, datasets },
    options: {
      indexAxis: "y", responsive: true, maintainAspectRatio: false,
      scales: {
        x: { stacked: true, ticks: { precision: 0, color: textColor }, grid: { color: gridColor }, title: { display: true, text: "Tickets", color: textColor } },
        y: { stacked: true, ticks: { color: textColor }, grid: { display: false } },
      },
      plugins: { legend: { position: "bottom", labels: { color: textColor, boxWidth: 12 } } },
    },
  });
}

/* ---------- actions ---------- */
function summarise(res, noun) {
  const n = res.tickets.length;
  const fallbacks = res.tickets.filter((t) => t.engine === "offline-fallback").length;
  let msg = `Triaged ${n} ${noun}${n === 1 ? "" : "s"}.`;
  if (fallbacks) msg += ` ${fallbacks} used the rule-based fallback because the AI model failed.`;
  if (res.warnings && res.warnings.length) msg += ` ${res.warnings.join(" ")}`;
  return msg;
}

async function afterTriage(res, noun) {
  state.selectedId = res.tickets[0].id;
  state.editing = false;
  await refresh();
  setStatus(summarise(res, noun));
}

async function triageText() {
  const text = $("#ticket-text").value.trim();
  if (!text) { setStatus("Please paste some ticket text first.", "error"); return; }
  setBusy(true); setStatus("Triaging…");
  try {
    const res = await api("/api/triage", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
    $("#ticket-text").value = "";
    updateCount();
    await afterTriage(res, "ticket");
  } catch (err) { setStatus(err.message, "error"); } finally { setBusy(false); }
}

async function loadSamples() {
  setBusy(true); setStatus("Triaging the sample tickets…");
  try { await afterTriage(await api("/api/triage/sample", { method: "POST" }), "sample ticket"); }
  catch (err) { setStatus(err.message, "error"); } finally { setBusy(false); }
}

async function uploadCsv(file) {
  if (!file) return;
  if (!/\.csv$/i.test(file.name)) { setStatus("Please choose a .csv file.", "error"); return; }
  const form = new FormData();
  form.append("file", file);
  setBusy(true); setStatus(`Triaging ${file.name}…`);
  try { await afterTriage(await api("/api/triage/csv", { method: "POST", body: form }), "ticket"); }
  catch (err) { setStatus(err.message, "error"); } finally { setBusy(false); $("#file-input").value = ""; }
}

async function clearAll() {
  if (!state.tickets.length && !state.stats?.total) { setStatus("Nothing to clear."); return; }
  if (!confirm("Delete all stored tickets? This cannot be undone.")) return;
  try {
    const res = await api("/api/tickets", { method: "DELETE" });
    state.selectedId = null;
    await refresh();
    setStatus(`Deleted ${res.deleted} ticket${res.deleted === 1 ? "" : "s"}.`);
  } catch (err) { setStatus(err.message, "error"); }
}

function csvCell(value) {
  let s = String(value ?? "");
  if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`; // neutralise spreadsheet formula injection
  return `"${s.replace(/"/g, '""')}"`;
}

function exportCsv() {
  if (!state.tickets.length) { setStatus("Nothing to export.", "error"); return; }
  const cols = ["display_id", "subject", "body", "category", "priority", "sentiment", "team", "reply", "engine"];
  const lines = [cols.join(",")].concat(state.tickets.map((t) => cols.map((c) => csvCell(t[c])).join(",")));
  const blob = new Blob(["﻿" + lines.join("\n")], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "triaged_tickets.csv";
  a.click();
  URL.revokeObjectURL(a.href);
}

function updateCount() {
  const max = state.meta?.max_chars ?? 5000;
  $("#char-count").textContent = `${$("#ticket-text").value.length.toLocaleString()} / ${max.toLocaleString()} characters`;
}

/* ---------- setup ---------- */
function fillSelect(id, label, options) {
  $(id).innerHTML = `<option value="">All ${label}</option>` + options.map((o) => `<option>${esc(o)}</option>`).join("");
}

function setupEvents() {
  $("#btn-triage").addEventListener("click", triageText);
  $("#btn-sample").addEventListener("click", loadSamples);
  $("#btn-clear").addEventListener("click", clearAll);
  $("#btn-export").addEventListener("click", exportCsv);
  $("#ticket-text").addEventListener("input", updateCount);
  $("#ticket-text").addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") triageText(); });

  const zone = $("#dropzone");
  const input = $("#file-input");
  zone.addEventListener("click", () => input.click());
  zone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  input.addEventListener("change", () => uploadCsv(input.files[0]));
  ["dragenter", "dragover"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove("over"); }));
  zone.addEventListener("drop", (e) => uploadCsv(e.dataTransfer.files[0]));

  const bindFilter = (id, key) => $(id).addEventListener(key === "q" ? "input" : "change", (e) => {
    state.filters[key] = e.target.value;
    clearTimeout(bindFilter.timer);
    bindFilter.timer = setTimeout(() => refresh().catch((err) => setStatus(err.message, "error")), key === "q" ? 250 : 0);
  });
  bindFilter("#f-category", "category");
  bindFilter("#f-priority", "priority");
  bindFilter("#f-team", "team");
  bindFilter("#f-sentiment", "sentiment");
  bindFilter("#f-q", "q");

  $("#tickets-body").addEventListener("click", (e) => selectRow(e.target.closest("tr")));
  $("#tickets-body").addEventListener("keydown", (e) => { if (e.key === "Enter") selectRow(e.target.closest("tr")); });
  $("#result-card").addEventListener("click", (e) => {
    const id = e.target.id;
    if (id === "btn-copy") copyReply();
    else if (id === "btn-edit") toggleEdit();
    else if (id === "btn-cancel") { state.editing = false; renderResult(); }
  });
}

async function init() {
  setupEvents();
  try {
    state.meta = await api("/api/meta");
    const badge = $("#engine-badge");
    if (state.meta.engine === "llm") {
      badge.textContent = `AI model: ${state.meta.model}`;
      badge.classList.add("llm");
    } else {
      badge.textContent = "Offline rule-based engine (no API key)";
      badge.title = "Set ANTHROPIC_API_KEY to classify with an LLM";
    }
    fillSelect("#f-category", "categories", state.meta.categories);
    fillSelect("#f-priority", "priorities", state.meta.priorities);
    fillSelect("#f-team", "teams", state.meta.teams);
    fillSelect("#f-sentiment", "sentiments", state.meta.sentiments);
    updateCount();
    await refresh();
  } catch (err) { setStatus(err.message, "error"); }
}

document.addEventListener("DOMContentLoaded", init);
