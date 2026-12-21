#!/usr/bin/env python3
"""Read-only live dashboard for Kubernetes nodes and training pods."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HTML = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PTNAS Survival · Live Cluster</title>
<style>
  :root {
    --bg: #f4f6fa;
    --panel: #ffffff;
    --border: #d8dde6;
    --ink: #202124;
    --muted: #5f6368;
    --blue: #1a73e8;
    --blue-soft: #e8f0fe;
    --orange: #f6b26b;
    --orange-soft: #fff3e6;
    --orange-strong: #e69138;
    --green: #188038;
    --green-soft: #e6f4ea;
    --amber: #b06000;
    --amber-soft: #fef7e0;
    --red: #c5221f;
    --red-soft: #fce8e6;
    --gray-soft: #eef1f5;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "DejaVu Sans", system-ui, -apple-system, Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    font-size: 14px;
  }
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    padding: 16px 28px;
    background: #fff;
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 10;
  }
  .brand { display: flex; align-items: center; gap: 14px; }
  .logo {
    width: 42px; height: 42px; border-radius: 12px;
    display: grid; place-items: center;
    background: linear-gradient(135deg, #f6b26b, #fce5cd);
    border: 1px solid #e6b888;
    font-weight: 800; color: #5c3a12; letter-spacing: -0.5px;
  }
  h1 { margin: 0; font-size: 19px; letter-spacing: -0.2px; }
  .subtitle { margin: 3px 0 0; color: var(--muted); font-size: 12px; }
  .top-actions { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .live {
    display: inline-flex; align-items: center; gap: 7px;
    font-size: 12px; font-weight: 700; color: var(--green);
    background: var(--green-soft); border: 1px solid #b9dfc2;
    padding: 6px 10px; border-radius: 999px;
  }
  .live.paused { color: var(--amber); background: var(--amber-soft); border-color: #f1d18a; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
  .live:not(.paused) .dot { animation: pulse 1.4s ease-in-out infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; transform: scale(1); } 50% { opacity: .35; transform: scale(.85); } }
  button, .btn {
    border: 1px solid var(--border); background: #fff; color: var(--ink);
    border-radius: 9px; padding: 8px 12px; font: inherit; font-size: 12.5px;
    cursor: pointer; text-decoration: none; font-weight: 600;
  }
  button:hover, .btn:hover { border-color: #b5bdc9; background: #fafbfc; }
  .btn.primary { background: var(--blue); color: #fff; border-color: var(--blue); }
  .btn.primary:hover { background: #1666d6; }
  main { max-width: 1500px; margin: 0 auto; padding: 22px 28px 30px; }
  .stats {
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px; margin-bottom: 18px;
  }
  .stat {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 13px 16px;
  }
  .stat .label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .7px; font-weight: 700; }
  .stat .value { margin-top: 5px; font-size: 26px; font-weight: 800; letter-spacing: -0.6px; }
  .stat .hint { margin-top: 2px; color: var(--muted); font-size: 11.5px; }
  .layout { display: grid; grid-template-columns: minmax(0, 1fr) 370px; gap: 18px; align-items: start; }
  .panel {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 16px; padding: 16px;
  }
  .section-head {
    display: flex; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 12px;
  }
  .section-head h2 { margin: 0; font-size: 15px; }
  .section-head .hint { color: var(--muted); font-size: 12px; }
  .node-card {
    background: var(--gray-soft); border: 1px solid #cdd3dd;
    border-radius: 15px; padding: 15px; margin-bottom: 14px;
  }
  .node-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; }
  .eyebrow { color: var(--muted); font-size: 10px; font-weight: 800; letter-spacing: 1px; }
  .node-head h3 { margin: 4px 0 2px; font-size: 17px; }
  .node-meta { color: var(--muted); font-size: 12px; margin-top: 2px; }
  .badge {
    display: inline-flex; align-items: center; gap: 5px;
    border-radius: 999px; padding: 4px 9px; font-size: 11px; font-weight: 700;
    border: 1px solid transparent; white-space: nowrap;
  }
  .badge.ok, .badge.running, .badge.succeeded, .badge.complete { background: var(--green-soft); color: var(--green); border-color: #b9dfc2; }
  .badge.pending, .badge.active { background: var(--amber-soft); color: var(--amber); border-color: #f1d18a; }
  .badge.failed, .badge.terminating { background: var(--red-soft); color: var(--red); border-color: #f3b8b4; }
  .badge.neutral { background: #f1f3f4; color: var(--muted); border-color: #e0e3e7; }
  .badge.new-badge { background: var(--orange-strong); color: #fff; border-color: var(--orange-strong); }
  .resource-bars { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 13px 0 15px; }
  .bar-label { display: flex; justify-content: space-between; font-size: 11.5px; color: var(--muted); margin-bottom: 4px; }
  .bar { height: 7px; border-radius: 99px; background: #dfe3ea; overflow: hidden; }
  .bar > span { display: block; height: 100%; border-radius: 99px; background: var(--orange-strong); }
  .pod-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(275px, 1fr)); gap: 12px; }
  .pod-card {
    background: #fff; border: 1.5px solid #e4c7a4;
    border-radius: 13px; padding: 12px 13px;
    transition: box-shadow .25s, border-color .25s;
    min-width: 0;
  }
  .pod-card.training { border-color: #f6b26b; background: #fffaf5; }
  .pod-card.pending { border-color: #e5c16c; background: #fffdf5; }
  .pod-card.succeeded { border-color: #9bc9a8; background: #f8fcf9; }
  .pod-card.failed { border-color: #e0a09a; background: #fff8f7; }
  .pod-card.terminating { border-color: #d5a6a2; background: #fff8f7; opacity: .85; }
  .pod-card.new {
    border-color: var(--orange-strong);
    box-shadow: 0 0 0 4px rgba(230,145,56,.20), 0 7px 18px rgba(230,145,56,.16);
  }
  .pod-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .pod-name { font-family: "DejaVu Sans Mono", monospace; font-weight: 700; font-size: 12.2px; overflow-wrap: anywhere; }
  .pod-sub { color: var(--muted); font-size: 11.5px; margin-top: 4px; }
  .pod-tags { display: flex; flex-wrap: wrap; gap: 5px; margin: 8px 0 9px; }
  .pod-meta { display: grid; grid-template-columns: 1fr; gap: 4px; margin: 0; }
  .pod-meta .row { display: flex; justify-content: space-between; gap: 10px; font-size: 11.5px; }
  .pod-meta dt { color: var(--muted); margin: 0; }
  .pod-meta dd { margin: 0; text-align: right; font-family: "DejaVu Sans Mono", monospace; font-size: 11px; overflow-wrap: anywhere; }
  .empty-pods {
    border: 1.5px dashed #cdd3dd; border-radius: 12px; padding: 22px;
    text-align: center; color: var(--muted); background: rgba(255,255,255,.55);
  }
  .empty-pods b { color: var(--ink); }
  .sidebar { display: grid; gap: 14px; }
  .sidebar h2 { margin: 0 0 10px; font-size: 15px; }
  .steps { margin: 0; padding-left: 19px; color: #3c4043; font-size: 12.5px; line-height: 1.55; }
  .steps li { margin-bottom: 7px; }
  .steps code { background: var(--blue-soft); color: #174ea6; padding: 1px 5px; border-radius: 5px; font-size: 11px; }
  .codebox {
    background: #f7f9fc; border: 1px solid #e1e6ee; border-radius: 9px;
    padding: 9px 10px; margin: 10px 0 0; font-family: "DejaVu Sans Mono", monospace;
    font-size: 10.5px; white-space: pre-wrap; overflow-wrap: anywhere; color: #3c4043;
  }
  .demo-actions { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
  .note { color: var(--muted); font-size: 11.5px; margin-top: 10px; line-height: 1.45; }
  .activity { display: grid; gap: 7px; max-height: 360px; overflow: auto; }
  .activity-row { display: grid; grid-template-columns: 58px 10px 1fr; gap: 7px; align-items: start; font-size: 11.8px; }
  .activity-time { color: var(--muted); font-family: "DejaVu Sans Mono", monospace; font-size: 10.5px; padding-top: 1px; }
  .activity-dot { width: 8px; height: 8px; border-radius: 50%; background: #c7ccd4; margin-top: 4px; }
  .activity-row.new .activity-dot { background: var(--orange-strong); }
  .activity-row.update .activity-dot { background: var(--blue); }
  .activity-row.remove .activity-dot { background: var(--red); }
  .activity-row.ok .activity-dot { background: var(--green); }
  .platform-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; }
  .platform-card {
    background: #fbfcfe; border: 1px solid #dbe3ee; border-radius: 12px; padding: 11px 12px;
  }
  .platform-card.api { background: #f5f9ff; border-color: #c6dafc; }
  .platform-card.postgres { background: #f5faff; border-color: #b9d2ee; }
  .platform-card.s3 { background: #f6fbf4; border-color: #b9d9b1; }
  .platform-name { font-family: "DejaVu Sans Mono", monospace; font-size: 11.5px; font-weight: 700; overflow-wrap: anywhere; }
  .platform-meta { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
  .banner {
    display: none; margin-bottom: 14px; padding: 10px 13px;
    border-radius: 10px; background: var(--red-soft); border: 1px solid #f3b8b4;
    color: #8a1c18; font-size: 12.5px;
  }
  .banner.show { display: block; }
  .badge.production { background: #fff3e6; color: #8a4b0f; border-color: #f0c9a5; }
  .badge.deleted { background: #f1f3f4; color: #5f6368; border-color: #e0e3e7; }
  .badge.submitted { background: var(--amber-soft); color: var(--amber); border-color: #f1d18a; }
  .data-layout { display: grid; grid-template-columns: 1fr 1.2fr; gap: 18px; margin-top: 18px; align-items: start; }
  .dataset-grid { display: grid; gap: 10px; }
  .dataset-card {
    background: #f7fbf5; border: 1px solid #b9d9b1; border-radius: 12px; padding: 11px 12px;
  }
  .dataset-meta { color: var(--muted); font-size: 11.5px; margin-top: 5px; }
  .dataset-meta b { color: var(--ink); }
  .s3-path {
    margin-top: 7px; padding: 6px 8px; border-radius: 7px;
    background: rgba(255,255,255,.7); border: 1px solid #dbe6d8;
    font-family: "DejaVu Sans Mono", monospace; font-size: 10.5px;
    color: #3c4043; overflow-wrap: anywhere;
  }
  .registry-box {
    background: #fffaf5; border: 1px solid #efc9a2; border-radius: 12px;
    padding: 10px 12px; margin-bottom: 10px;
  }
  .registry-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .registry-name { font-family: "DejaVu Sans Mono", monospace; font-weight: 700; font-size: 12px; }
  .registry-versions { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
  .run-grid { display: grid; gap: 10px; }
  .run-card {
    background: #fbfcfe; border: 1px solid #dbe3ee; border-radius: 12px; padding: 11px 12px;
  }
  .run-card.production { border-color: #e69138; background: #fffaf5; box-shadow: 0 0 0 3px rgba(230,145,56,.12); }
  .run-sub { color: var(--muted); font-size: 11.5px; margin-top: 4px; overflow-wrap: anywhere; }
  .run-tags { display: flex; gap: 5px; flex-wrap: wrap; margin: 8px 0 6px; }
  .run-meta { display: grid; gap: 4px; }
  .run-meta .row { display: flex; justify-content: space-between; gap: 10px; font-size: 11.5px; }
  .run-meta dt { color: var(--muted); margin: 0; }
  .run-meta dd { margin: 0; text-align: right; font-family: "DejaVu Sans Mono", monospace; font-size: 10.5px; overflow-wrap: anywhere; }
  .api-note {
    border: 1.5px dashed #e5c16c; border-radius: 10px; padding: 12px;
    background: #fffdf5; color: var(--amber); font-size: 12px;
  }
  footer { color: var(--muted); font-size: 11.5px; text-align: center; padding: 0 20px 24px; }
  @media (max-width: 1100px) {
    .layout { grid-template-columns: 1fr; }
    .stats { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .sidebar { grid-template-columns: 1fr 1fr; }
  }
  @media (max-width: 720px) {
    .topbar { padding: 12px 16px; align-items: flex-start; flex-direction: column; }
    main { padding: 16px; }
    .stats { grid-template-columns: 1fr 1fr; }
    .sidebar { grid-template-columns: 1fr; }
    .resource-bars { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <div class="logo">PT</div>
    <div>
      <h1>PTNAS Survival · Live Cluster</h1>
      <p class="subtitle" id="subtitle">подключение к Kubernetes…</p>
    </div>
  </div>
  <div class="top-actions">
    <a class="btn" id="swaggerLink" href="http://127.0.0.1:8080/docs" target="_blank" rel="noopener">Swagger</a>
    <span class="live" id="liveBadge"><span class="dot"></span><span id="liveText">LIVE</span></span>
    <button id="pauseBtn" type="button">Пауза</button>
    <button id="refreshBtn" type="button">Обновить</button>
  </div>
</header>

<main>
  <div class="banner" id="errorBanner"></div>

  <section class="stats" id="stats">
    <div class="stat"><div class="label">Датасеты в S3</div><div class="value" id="statDatasets">—</div><div class="hint" id="statDatasetsHint">объектов в S3</div></div>
    <div class="stat"><div class="label">Training pods</div><div class="value" id="statPods">—</div><div class="hint" id="statPodsHint">Running / всего</div></div>
    <div class="stat"><div class="label">Модели в S3</div><div class="value" id="statModels">—</div><div class="hint" id="statModelsHint">runs в S3</div></div>
    <div class="stat"><div class="label">Active jobs</div><div class="value" id="statJobs">—</div><div class="hint">Running / Pending</div></div>
    <div class="stat"><div class="label">Namespace</div><div class="value" id="statNamespace" style="font-size:17px;letter-spacing:-0.1px">—</div><div class="hint">read-only view</div></div>
  </section>

  <div class="layout">
    <section class="panel">
      <div class="section-head">
        <h2>Worker nodes</h2>
        <span class="hint">Pod'ы показываются на узле, где они запущены</span>
      </div>
      <div id="nodes"></div>
    </section>

    <aside class="sidebar">
      <section class="panel">
        <div class="section-head" style="margin-bottom:8px">
          <h2 style="margin:0">Live activity</h2>
          <span class="hint" id="activityHint">ожидание событий</span>
        </div>
        <div class="activity" id="activity"></div>
      </section>
    </aside>
  </div>

  <div class="data-layout">
    <section class="panel">
      <div class="section-head">
        <h2>Датасеты · S3</h2>
        <span class="hint" id="datasetHint">—</span>
      </div>
      <div class="dataset-grid" id="datasets"></div>
    </section>

    <section class="panel">
      <div class="section-head">
        <h2>Результаты конвейера</h2>
        <span class="hint" id="modelsHint">—</span>
      </div>
      <div id="models"></div>
    </section>
  </div>
</main>

<footer>Read-only dashboard · автообновление каждые 0.5 секунды · источник: kubectl + API /v1/datasets, /v1/runs</footer>

<script>
const REFRESH_MS = 500;
let paused = false;
let state = null;
let seen = new Map();
let newUntil = {};
let activity = [];
let initialized = false;
let errorShown = false;

const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

function fmtAge(iso) {
  if (!iso) return '—';
  const t = new Date(iso).getTime();
  if (Number.isNaN(t)) return '—';
  const sec = Math.max(0, Math.floor((Date.now() - t) / 1000));
  if (sec < 60) return sec + 's';
  const min = Math.floor(sec / 60);
  if (min < 60) return min + 'm ' + (sec % 60) + 's';
  const h = Math.floor(min / 60);
  return h + 'h ' + (min % 60) + 'm';
}

function phaseClass(phase) {
  return String(phase || 'unknown').toLowerCase();
}

function phaseBadge(phase) {
  const cls = phaseClass(phase);
  return `<span class="badge ${esc(cls)}">${esc(phase || 'Unknown')}</span>`;
}

function jobBadge(jobState) {
  if (!jobState) return '';
  const cls = jobState === 'Complete' ? 'complete' : jobState === 'Failed' ? 'failed' : 'active';
  return `<span class="badge ${cls}">Job: ${esc(jobState)}</span>`;
}

function addActivity(text, kind = 'info') {
  activity.unshift({ time: new Date(), text, kind });
  activity = activity.slice(0, 40);
  renderActivity();
}

function renderActivity() {
  const el = $('activity');
  if (!activity.length) {
    el.innerHTML = '<div class="note">Пока событий нет. Запустите run — появление Pod\'а появится здесь.</div>';
    return;
  }
  el.innerHTML = activity.map((a) => {
    const ts = a.time.toLocaleTimeString('ru-RU', { hour12: false });
    return `<div class="activity-row ${esc(a.kind)}"><div class="activity-time">${esc(ts)}</div><div class="activity-dot"></div><div>${esc(a.text)}</div></div>`;
  }).join('');
}

function processActivity(st) {
  const current = new Map();
  for (const p of st.training_pods || []) current.set(p.name, p);
  if (!initialized) {
    initialized = true;
    addActivity(`Подключено: ${st.training_pods?.length || 0} training Pod'ов, узлов: ${st.nodes?.length || 0}`, 'ok');
  } else {
    for (const [name, p] of current) {
      const old = seen.get(name);
      if (!old) {
        newUntil[name] = Date.now() + 12000;
        addActivity(`Новый Pod: ${name} (${p.phase})`, 'new');
      } else if (old.phase !== p.phase || old.job_state !== p.job_state) {
        addActivity(`${name}: ${old.phase}${old.job_state ? ' / ' + old.job_state : ''} → ${p.phase}${p.job_state ? ' / ' + p.job_state : ''}`, 'update');
      }
    }
    for (const [name, old] of seen) {
      if (!current.has(name)) {
        addActivity(`Pod удалён: ${name}`, 'remove');
        delete newUntil[name];
      }
    }
  }
  seen = new Map([...current].map(([name, p]) => [name, { phase: p.phase, job_state: p.job_state }]));
}

function renderTrainingPod(p) {
  const isNew = (newUntil[p.name] || 0) > Date.now();
  const cls = [phaseClass(p.phase), isNew ? 'new' : ''].filter(Boolean).join(' ');
  const tags = [];
  if (isNew) tags.push('<span class="badge new-badge">NEW</span>');
  if (p.job_state) tags.push(jobBadge(p.job_state));
  return `
    <div class="pod-card training ${esc(cls)}">
      <div class="pod-top">
        <div class="pod-name">${esc(p.name)}</div>
        <div>${phaseBadge(p.phase)}</div>
      </div>
      <div class="pod-sub">${esc(p.app || 'training')}${p.node ? ' · ' + esc(p.node) : ''}</div>
      <div class="pod-tags">${tags.join('')}</div>
      <dl class="pod-meta">
        <div class="row"><dt>Job</dt><dd>${esc(p.job_name || '—')}</dd></div>
        <div class="row"><dt>Run</dt><dd>${esc(p.run_id || '—')}</dd></div>
        <div class="row"><dt>Container</dt><dd>${esc(p.container_names || 'train')}</dd></div>
        <div class="row"><dt>Resources</dt><dd>${esc(p.resource_text || '—')}</dd></div>
        <div class="row"><dt>Age</dt><dd>${esc(fmtAge(p.created_at))}</dd></div>
      </dl>
    </div>`;
}

function renderNode(node, pods) {
  const readyCls = node.ready ? 'ok' : 'failed';
  const podsHtml = pods.length
    ? pods.map(renderTrainingPod).join('')
    : `<div class="empty-pods"><b>Нет training Pod'ов.</b><br>Запустите run в Swagger — Pod появится здесь автоматически.</div>`;
  const cpuPct = Math.max(0, Math.min(100, Number(node.request_cpu_pct || 0)));
  const memPct = Math.max(0, Math.min(100, Number(node.request_mem_pct || 0)));
  return `
    <div class="node-card">
      <div class="node-head">
        <div>
          <div class="eyebrow">NODE</div>
          <h3>${esc(node.name)}</h3>
          <div class="node-meta">${esc(node.roles || 'worker')} · ${esc(node.kubelet_version || '')} · Pods: ${pods.length} training</div>
        </div>
        <span class="badge ${readyCls}">${node.ready ? 'Ready' : 'NotReady'}</span>
      </div>
      <div class="node-meta">CPU: ${esc(node.request_cpu_text)} / ${esc(node.alloc_cpu_text)} · Memory: ${esc(node.request_mem_text)} / ${esc(node.alloc_mem_text)}</div>
      <div class="resource-bars">
        <div>
          <div class="bar-label"><span>CPU requests</span><span>${cpuPct.toFixed(0)}%</span></div>
          <div class="bar"><span style="width:${cpuPct}%"></span></div>
        </div>
        <div>
          <div class="bar-label"><span>Memory requests</span><span>${memPct.toFixed(0)}%</span></div>
          <div class="bar"><span style="width:${memPct}%"></span></div>
        </div>
      </div>
      <div class="pod-grid">${podsHtml}</div>
    </div>`;
}

function renderPlatformPod(p) {
  const kind = p.app === 'survival-api' ? 'api' : p.app === 'postgres' ? 'postgres' : p.app === 's3' ? 's3' : '';
  return `
    <div class="platform-card ${kind}">
      <div class="pod-top">
        <div class="platform-name">${esc(p.name)}</div>
        ${phaseBadge(p.phase)}
      </div>
      <div class="pod-sub">${esc(p.app || '—')} · Ready ${esc(p.ready)}</div>
      <div class="platform-meta">
        <span class="badge neutral">restarts ${esc(p.restarts)}</span>
        <span class="badge neutral">${esc(p.resource_text || '—')}</span>
      </div>
    </div>`;
}

function fmtNum(v, digits = 3) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(digits) : '—';
}

function stateBadge(state) {
  const s = String(state || 'unknown').toLowerCase();
  let cls = 'submitted';
  if (s === 'succeeded' || s === 'complete') cls = 'succeeded';
  else if (s === 'failed') cls = 'failed';
  else if (s === 'running') cls = 'running';
  else if (s === 'deleted') cls = 'deleted';
  return `<span class="badge ${cls}">${esc(state || 'unknown')}</span>`;
}

function renderDatasets(st) {
  const el = $('datasets');
  const list = st.datasets || [];
  $('datasetHint').textContent = st.api_error ? 'API недоступен' : `${st.datasets_total ?? list.length} в S3`;
  if (st.api_error) {
    el.innerHTML = `<div class="api-note">API недоступен: ${esc(st.api_error)}</div>`;
    return;
  }
  if (!list.length) {
    el.innerHTML = '<div class="empty-pods">Датасетов пока нет.</div>';
    return;
  }
  el.innerHTML = list.map((d) => `
    <div class="dataset-card">
      <div class="pod-top">
        <div class="pod-name">${esc(d.dataset_id)}</div>
        <span class="badge ok">${esc(d.status || 'valid')}</span>
      </div>
      <div class="dataset-meta"><b>${esc(d.rows)}</b> rows · <b>${esc((d.columns || []).length)}</b> columns · event-rate <b>${esc(fmtNum(d.event_rate, 3))}</b></div>
      <div class="dataset-meta">sha256: <span style="font-family:'DejaVu Sans Mono',monospace">${esc(String(d.sha256 || '').slice(0, 16))}…</span></div>
      <div class="s3-path">${esc(d.path || d.s3_key || '—')}</div>
    </div>`).join('');
}

function runMetricsText(metrics) {
  const h = metrics && metrics.holdout;
  if (!h) return '—';
  return `C-index ${fmtNum(h.uno_c, 3)} · IBS ${fmtNum(h.ibs, 3)}`;
}

function renderRunCard(r) {
  const m = r.metrics;
  const modelPath = r.artifact ? `${String(r.artifact).replace(/\/$/, '')}/model.joblib` : '—';
  return `
    <div class="run-card">
      <div class="pod-top">
        <div class="pod-name">${esc(r.run_id)}</div>
        <div>${stateBadge(r.state)}</div>
      </div>
      <div class="run-sub">dataset: ${esc(r.dataset_id || '—')} · job: ${esc(r.job || '—')}</div>
      <div class="run-tags">
        <span class="badge ${m && m.holdout ? 'ok' : 'neutral'}">${esc(runMetricsText(m))}</span>
        <span class="badge neutral">pop ${esc((r.spec || {}).population ?? '—')} · epochs ${esc((r.spec || {}).epochs ?? '—')}</span>
      </div>
      <div class="run-meta">
        <div class="row"><dt>Model</dt><dd>${esc(modelPath)}</dd></div>
      </div>
    </div>`;
}

function renderModels(st) {
  const el = $('models');
  const runs = st.runs || [];
  const runsHint = st.runs_total && st.runs_total > runs.length ? `runs ${runs.length}/${st.runs_total}` : (runs.length ? `runs ${runs.length}` : '');
  $('modelsHint').textContent = st.api_error ? 'API недоступен' : (runsHint || 'пока нет результатов');
  if (st.api_error) {
    el.innerHTML = `<div class="api-note">API недоступен: ${esc(st.api_error)}</div>`;
    return;
  }
  if (!runs.length) {
    el.innerHTML = '<div class="empty-pods">Результатов конвейера пока нет. Запустите run в Swagger.</div>';
    return;
  }
  el.innerHTML = `<div class="run-grid">${runs.map(renderRunCard).join('')}</div>`;
}

function render(st) {
  $('subtitle').textContent = `namespace ${st.namespace} · context ${st.context || '—'} · обновлено ${new Date().toLocaleTimeString('ru-RU', { hour12: false })}`;
  const dsTotal = st.datasets_total ?? (st.datasets || []).length;
  const modelRunsTotal = st.model_runs_total ?? 0;
  const modelsTotal = st.models_s3_total ?? modelRunsTotal;
  $('statDatasets').textContent = st.api_error ? '—' : String(dsTotal);
  $('statDatasetsHint').textContent = st.api_error ? 'API недоступен' : 'объектов в S3';
  $('statPods').textContent = `${st.counts.training_running}/${st.counts.training_pods}`;
  $('statPodsHint').textContent = 'Running / всего';
  $('statModels').textContent = st.api_error ? '—' : String(modelsTotal);
  $('statModelsHint').textContent = st.api_error ? 'API недоступен' : `runs ${modelRunsTotal} в S3`;
  $('statJobs').textContent = `${st.counts.active_jobs}`;
  $('statNamespace').textContent = st.namespace;

  const byNode = new Map();
  const knownNodes = new Set((st.nodes || []).map((n) => n.name));
  for (const p of st.training_pods || []) {
    const key = p.node || '__pending__';
    if (!byNode.has(key)) byNode.set(key, []);
    byNode.get(key).push(p);
  }
  const nodesHtml = (st.nodes || []).map((n) => renderNode(n, byNode.get(n.name) || [])).join('');
  const orphanPods = [];
  for (const [key, pods] of byNode) {
    if (key !== '__pending__' && !knownNodes.has(key)) orphanPods.push(...pods);
  }
  const pendingPods = byNode.get('__pending__') || [];
  const extraPods = [...pendingPods, ...orphanPods];
  let extraHtml = '';
  if (extraPods.length) {
    extraHtml = renderNode({
      name: 'Pending / unscheduled',
      ready: false,
      roles: 'scheduler',
      kubelet_version: '',
      request_cpu_text: '0', request_mem_text: '0',
      alloc_cpu_text: '—', alloc_mem_text: '—',
      request_cpu_pct: 0, request_mem_pct: 0
    }, extraPods).replace('NODE', 'UNSCHEDULED');
  }
  $('nodes').innerHTML = nodesHtml + extraHtml || '<div class="empty-pods">Узлы не найдены.</div>';
  renderDatasets(st);
  renderModels(st);
  renderActivity();
}

function showError(message) {
  const el = $('errorBanner');
  el.textContent = 'Ошибка чтения кластера: ' + message;
  el.classList.add('show');
  if (!errorShown) {
    addActivity('Ошибка чтения Kubernetes: ' + message, 'remove');
    errorShown = true;
  }
}

function hideError() {
  $('errorBanner').classList.remove('show');
  errorShown = false;
}

async function loadState() {
  if (paused) return;
  try {
    const res = await fetch('/api/state', { cache: 'no-store' });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    if (data.error) {
      showError(data.error);
      return;
    }
    hideError();
    state = data;
    processActivity(data);
    render(data);
    $('activityHint').textContent = 'обновлено ' + new Date().toLocaleTimeString('ru-RU', { hour12: false });
  } catch (err) {
    showError(err.message || String(err));
  }
}

$('pauseBtn').addEventListener('click', () => {
  paused = !paused;
  $('pauseBtn').textContent = paused ? 'Продолжить' : 'Пауза';
  $('liveBadge').classList.toggle('paused', paused);
  $('liveText').textContent = paused ? 'PAUSED' : 'LIVE';
  if (!paused) loadState();
});
$('refreshBtn').addEventListener('click', () => loadState());

(function init() {
  const host = location.hostname || '127.0.0.1';
  const link = $('swaggerLink');
  link.href = `http://${host}:8080/docs`;
  renderActivity();
  loadState();
  setInterval(loadState, REFRESH_MS);
})();
</script>
</body>
</html>
"""


def _parse_cpu(value) -> float:
    if value is None or value == "":
        return 0.0
    s = str(value)
    if s.endswith("m"):
        return float(s[:-1]) / 1000.0
    if s.endswith("n"):
        return float(s[:-1]) / 1e9
    return float(s)


def _parse_mem(value) -> float:
    if value is None or value == "":
        return 0.0
    s = str(value)
    units = {
        "Ki": 1024.0,
        "Mi": 1024.0 ** 2,
        "Gi": 1024.0 ** 3,
        "Ti": 1024.0 ** 4,
        "K": 1000.0,
        "M": 1000.0 ** 2,
        "G": 1000.0 ** 3,
    }
    for suffix, mult in units.items():
        if s.endswith(suffix):
            return float(s[: -len(suffix)]) * mult
    return float(s)


def _fmt_cpu(value: float) -> str:
    if value <= 0:
        return "0"
    if value < 1:
        return f"{value * 1000:.0f}m"
    return f"{value:g}"


def _fmt_mem(value: float) -> str:
    if value <= 0:
        return "0"
    for suffix, div, digits in (("Gi", 1024.0 ** 3, 1), ("Mi", 1024.0 ** 2, 0), ("Ki", 1024.0, 0)):
        if value >= div:
            return f"{value / div:.{digits}f}{suffix}"
    return f"{value:.0f}B"


def _kubectl_json(*args: str, timeout: int = 10) -> dict:
    cmd = ["kubectl", *args, "-o", "json", f"--request-timeout={timeout}s"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 5)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"kubectl exited with {proc.returncode}")
    stdout = proc.stdout.strip()
    if not stdout:
        raise RuntimeError("kubectl returned empty output")
    return json.loads(stdout)


def _current_context() -> str:
    try:
        out = subprocess.run(
            ["kubectl", "config", "current-context"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def _pod_effective_resources(pod: dict) -> tuple[float, float]:
    def requests(containers):
        cpu = 0.0
        mem = 0.0
        for c in containers or []:
            res = (c.get("resources") or {}).get("requests") or {}
            cpu += _parse_cpu(res.get("cpu"))
            mem += _parse_mem(res.get("memory"))
        return cpu, mem

    app_cpu, app_mem = requests(pod.get("spec", {}).get("containers"))
    init_cpu, init_mem = requests(pod.get("spec", {}).get("initContainers"))
    return max(app_cpu, init_cpu), max(app_mem, init_mem)


def _container_resources(pod: dict, preferred: list[str]) -> str:
    containers = pod.get("spec", {}).get("containers") or []
    chosen = None
    for name in preferred:
        for c in containers:
            if c.get("name") == name:
                chosen = c
                break
        if chosen:
            break
    if chosen is None and containers:
        chosen = containers[0]
    if not chosen:
        return "—"
    res = chosen.get("resources") or {}
    req = res.get("requests") or {}
    lim = res.get("limits") or {}
    req_text = f"{_fmt_cpu(_parse_cpu(req.get('cpu')))}/{_fmt_mem(_parse_mem(req.get('memory')))}"
    lim_text = f"{_fmt_cpu(_parse_cpu(lim.get('cpu')))}/{_fmt_mem(_parse_mem(lim.get('memory')))}"
    return f"req {req_text} · lim {lim_text}"


def _job_state(job: dict) -> str:
    status = job.get("status") or {}
    conditions = {c.get("type"): c.get("status") for c in (status.get("conditions") or [])}
    if conditions.get("Complete") == "True":
        return "Complete"
    if conditions.get("Failed") == "True":
        return "Failed"
    if status.get("active"):
        return "Active"
    if status.get("succeeded"):
        return "Complete"
    if status.get("failed"):
        return "Failed"
    return "Pending"


_API_METRICS_CACHE: dict[str, tuple[float, dict | None]] = {}


def _api_get(api_url: str, path: str, timeout: float = 2.5):
    url = api_url.rstrip("/") + path
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _cached_metrics(api_url: str, run_id: str):
    now = time.time()
    cached = _API_METRICS_CACHE.get(run_id)
    if cached and now - cached[0] < 3.0:
        return cached[1]
    try:
        value = _api_get(api_url, f"/v1/runs/{run_id}/metrics", timeout=2.0)
    except Exception:
        value = None
    _API_METRICS_CACHE[run_id] = (now, value)
    return value


def get_state(namespace: str, api_url: str = "") -> dict:
    timestamp = time.time()
    try:
        nodes_raw = _kubectl_json("get", "nodes")
        pods_raw = _kubectl_json("get", "pods", "-n", namespace)
        jobs_raw = _kubectl_json("get", "jobs", "-n", namespace)
    except Exception as exc:
        return {
            "timestamp": timestamp,
            "namespace": namespace,
            "context": _current_context(),
            "error": str(exc),
            "nodes": [],
            "training_pods": [],
            "platform_pods": [],
            "jobs": [],
            "datasets": [],
            "runs": [],
            "models_s3_total": 0,
            "model_runs_total": 0,
            "api_error": None,
            "counts": {},
        }

    jobs_map = {}
    for job in jobs_raw.get("items", []):
        name = job.get("metadata", {}).get("name", "")
        jobs_map[name] = {
            "name": name,
            "state": _job_state(job),
            "active": (job.get("status") or {}).get("active") or 0,
            "succeeded": (job.get("status") or {}).get("succeeded") or 0,
            "failed": (job.get("status") or {}).get("failed") or 0,
        }

    node_items = []
    for node in nodes_raw.get("items", []):
        meta = node.get("metadata", {})
        status = node.get("status", {})
        labels = meta.get("labels") or {}
        conditions = {c.get("type"): c.get("status") for c in (status.get("conditions") or [])}
        roles = [k.split("/", 1)[1] for k in labels if k.startswith("node-role.kubernetes.io/")]
        alloc = status.get("allocatable") or {}
        node_items.append({
            "name": meta.get("name", ""),
            "ready": conditions.get("Ready") == "True",
            "roles": ", ".join(roles) if roles else "worker",
            "kubelet_version": (status.get("nodeInfo") or {}).get("kubeletVersion", ""),
            "alloc_cpu": _parse_cpu(alloc.get("cpu")),
            "alloc_mem": _parse_mem(alloc.get("memory")),
            "request_cpu": 0.0,
            "request_mem": 0.0,
            "pod_count": 0,
        })
    node_by_name = {n["name"]: n for n in node_items}

    training_pods = []
    platform_pods = []
    for pod in pods_raw.get("items", []):
        meta = pod.get("metadata", {})
        spec = pod.get("spec", {})
        status = pod.get("status", {})
        labels = meta.get("labels") or {}
        name = meta.get("name", "")
        phase = status.get("phase", "Unknown")
        if meta.get("deletionTimestamp"):
            phase = "Terminating"
        app = labels.get("app", "")
        job_name = labels.get("job-name", "")
        is_training = app == "survnas-run" or job_name.startswith("survnas-run-") or name.startswith("survnas-run-")
        container_statuses = status.get("containerStatuses") or []
        ready_count = sum(1 for c in container_statuses if c.get("ready"))
        containers = spec.get("containers") or []
        restarts = sum(c.get("restartCount", 0) for c in container_statuses)
        run_id = labels.get("run-id") or (job_name[12:] if job_name.startswith("survnas-run-") else "")
        node_name = spec.get("nodeName", "")
        preferred = ["train"] if is_training else ["api"]
        item = {
            "name": name,
            "app": app,
            "phase": phase,
            "node": node_name,
            "ready": f"{ready_count}/{len(containers)}",
            "restarts": restarts,
            "job_name": job_name,
            "job_state": jobs_map.get(job_name, {}).get("state", ""),
            "run_id": run_id,
            "container_names": ", ".join(c.get("name", "") for c in containers),
            "resource_text": _container_resources(pod, preferred),
            "created_at": meta.get("creationTimestamp", ""),
        }
        if is_training:
            training_pods.append(item)
        else:
            platform_pods.append(item)

        if node_name in node_by_name and phase in ("Running", "Pending", "Terminating"):
            cpu, mem = _pod_effective_resources(pod)
            node_by_name[node_name]["request_cpu"] += cpu
            node_by_name[node_name]["request_mem"] += mem
            node_by_name[node_name]["pod_count"] += 1

    for node in node_items:
        alloc_cpu = node["alloc_cpu"] or 1.0
        alloc_mem = node["alloc_mem"] or 1.0
        node["request_cpu_text"] = _fmt_cpu(node["request_cpu"])
        node["request_mem_text"] = _fmt_mem(node["request_mem"])
        node["alloc_cpu_text"] = _fmt_cpu(node["alloc_cpu"])
        node["alloc_mem_text"] = _fmt_mem(node["alloc_mem"])
        node["request_cpu_pct"] = (node["request_cpu"] / alloc_cpu) * 100.0
        node["request_mem_pct"] = (node["request_mem"] / alloc_mem) * 100.0

    training_pods.sort(key=lambda p: (p.get("created_at") or "", p.get("name") or ""))
    platform_pods.sort(key=lambda p: p.get("name") or "")

    api_pods = [p for p in platform_pods if p.get("app") == "survival-api"]
    api_ready = sum(1 for p in api_pods if p.get("phase") == "Running" and p.get("ready", "").split("/")[0] == p.get("ready", "").split("/")[-1])
    active_jobs = sum(1 for j in jobs_map.values() if j["state"] in ("Active", "Pending"))

    datasets = []
    datasets_total = 0
    runs = []
    runs_total = 0
    model_runs_total = 0
    models_s3_total = 0
    api_error = None
    if api_url:
        errors = []
        try:
            datasets = _api_get(api_url, "/v1/datasets").get("datasets", []) or []
            datasets_total = len(datasets)
        except Exception as exc:
            errors.append(f"datasets: {exc}")
        try:
            all_runs = _api_get(api_url, "/v1/runs").get("runs", []) or []
            runs_total = len(all_runs)
            model_run_ids = {
                r.get("run_id") for r in all_runs
                if r.get("run_id") and r.get("artifact")
                and r.get("state") in ("succeeded", "deleted")
            }
            model_runs_total = len(model_run_ids)
            models_s3_total = model_runs_total
            for r in all_runs[:15]:
                item = dict(r)
                state = item.get("state")
                item["metrics"] = (_cached_metrics(api_url, item.get("run_id", ""))
                                   if state in ("succeeded", "deleted", "failed") else None)
                runs.append(item)
        except Exception as exc:
            errors.append(f"runs: {exc}")
        api_error = "; ".join(errors) if errors else None

    return {
        "timestamp": timestamp,
        "namespace": namespace,
        "context": _current_context(),
        "error": None,
        "nodes": node_items,
        "training_pods": training_pods,
        "platform_pods": platform_pods,
        "jobs": list(jobs_map.values()),
        "datasets": datasets,
        "datasets_total": datasets_total,
        "runs": runs,
        "runs_total": runs_total,
        "models_s3_total": models_s3_total,
        "model_runs_total": model_runs_total,
        "api_error": api_error,
        "counts": {
            "nodes": len(node_items),
            "nodes_ready": sum(1 for n in node_items if n["ready"]),
            "training_pods": len(training_pods),
            "training_running": sum(1 for p in training_pods if p.get("phase") == "Running"),
            "api_ready": api_ready,
            "api_total": len(api_pods),
            "active_jobs": active_jobs,
        },
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "survnas-live/1.0"

    def _send(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/healthz":
            self._send(200, b"ok", "text/plain; charset=utf-8")
            return
        if path == "/api/state":
            state = get_state(self.server.namespace, self.server.api_url)
            self._send(200, json.dumps(state, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def log_message(self, fmt, *args):
        return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", default="survival-nas")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--api-url", default="http://127.0.0.1:8080")
    args = parser.parse_args()

    if not shutil.which("kubectl"):
        raise SystemExit("kubectl not found in PATH")

    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    server.namespace = args.namespace
    server.api_url = args.api_url
    context = _current_context()
    print(f"Live dashboard: http://{args.bind}:{args.port}")
    print(f"Namespace: {args.namespace}; context: {context or '—'}")
    print(f"API: {args.api_url}")
    print("Read-only. Launch runs in Swagger/API; pods appear here automatically.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
