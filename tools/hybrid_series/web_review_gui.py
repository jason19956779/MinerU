# Copyright (c) Opendatalab. All rights reserved.
"""Local HTML5 browser GUI for PI gold-standard verification with real HTML table rendering."""

from __future__ import annotations

import json
import threading
import time
import urllib.parse
import webbrowser
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .common import REPO_ROOT
from .md_table_render import render_blind_ab_html, render_markdown_table_html
from .review_gold_gui import (
    _DEFAULT_RIGHT_FONT_SIZE,
    GoldGuiState,
    _format_panel,
    _label_meta,
    _sorted_label_keys,
    build_pack_queue,
    load_pack,
)

_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Golden Reviewer</title>
<style>
  :root {
    --bg-root: #0f172a;
    --bg-panel: #1e293b;
    --bg-panel-alt: #111827;
    --bg-paper: #ffffff;
    --border-ui: #334155;
    --fg-main: #f8fafc;
    --fg-muted: #94a3b8;
    --accent: #38bdf8;
    --right-font-size: 14pt;
    --split-left: 50%;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    height: 100vh;
    width: 100vw;
    overflow: hidden;
    background: var(--bg-root);
    color: var(--fg-main);
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    display: flex;
    flex-direction: column;
  }
  button {
    font-family: inherit;
    cursor: pointer;
    border: none;
    border-radius: 5px;
    transition: filter 0.12s ease;
  }
  button:hover { filter: brightness(1.12); }
  button:active { filter: brightness(0.95); }

  /* Top header */
  #topbar {
    background: var(--bg-panel-alt);
    border-bottom: 1px solid var(--border-ui);
    padding: 7px 14px;
    flex: 0 0 auto;
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  #header-primary {
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.01em;
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  #header-meta {
    font-family: Consolas, "Cascadia Mono", monospace;
    font-size: 12px;
    color: var(--fg-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .tier-badge {
    display: inline-block;
    padding: 1px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    color: #0f172a;
  }
  .tier-1 { background: #f87171; }
  .tier-2 { background: #fbbf24; }
  .tier-3 { background: #34d399; }
  .prev-pill {
    display: inline-block;
    padding: 1px 7px;
    border-radius: 4px;
    background: #334155;
    color: #fde68a;
    font-size: 11px;
    font-weight: 600;
  }

  /* Split middle area */
  #split-container {
    flex: 1 1 auto;
    min-height: 0;
    display: flex;
    flex-direction: row;
    width: 100%;
    overflow: hidden;
  }
  .pane {
    min-width: 240px;
    min-height: 0;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  #left-pane {
    flex: 0 0 var(--split-left);
    background: #0b1120;
  }
  #right-pane {
    flex: 1 1 auto;
    background: #0f172a;
  }
  #right-pane.hidden { display: none; }
  #left-pane.expanded { flex: 1 1 100% !important; }

  #divider {
    flex: 0 0 8px;
    background: #334155;
    cursor: col-resize;
    position: relative;
    user-select: none;
    touch-action: none;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  #divider:hover, #divider.dragging { background: #38bdf8; }
  #divider::after {
    content: "";
    width: 2px;
    height: 36px;
    border-radius: 2px;
    background: rgba(248, 250, 252, 0.55);
  }
  #divider.hidden { display: none; }

  /* Sub-toolbars */
  .subbar {
    flex: 0 0 auto;
    background: #162032;
    border-bottom: 1px solid var(--border-ui);
    padding: 5px 10px;
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    font-size: 12px;
  }
  .subbar-title {
    font-weight: 700;
    color: #93c5fd;
    margin-right: auto;
    font-size: 12.5px;
    white-space: nowrap;
  }
  .tool-group {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 2px 5px;
  }
  .tool-btn {
    background: #334155;
    color: var(--fg-main);
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 7px;
  }
  .tool-btn.active {
    background: #0284c7;
    color: #ffffff;
  }
  .tool-readout {
    background: #1e293b;
    color: #93c5fd;
    font-family: Consolas, monospace;
    font-size: 11.5px;
    font-weight: 700;
    padding: 3px 6px;
    min-width: 44px;
    text-align: center;
  }
  .tool-hint {
    color: var(--fg-muted);
    font-size: 11px;
    white-space: nowrap;
  }
  #font-slider {
    width: 82px;
    accent-color: #38bdf8;
    cursor: pointer;
    margin: 0 2px;
  }

  /* Left PDF viewport */
  #pdf-viewport {
    flex: 1 1 auto;
    min-height: 0;
    overflow: auto;
    background: #0b1120;
    position: relative;
    cursor: grab;
    display: flex;
    padding: 10px;
  }
  #pdf-viewport.dragging { cursor: grabbing; user-select: none; }
  #pdf-stage {
    margin: auto;
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 auto;
  }
  #pdf-img {
    display: block;
    background: #ffffff;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.55);
    user-select: none;
    -webkit-user-drag: none;
    border-radius: 2px;
  }

  /* Keep the task visible even when the evidence sidebar is closed. */
  #question-strip {
    flex: 0 0 auto;
    background: #172554;
    border-bottom: 1px solid #1e3a8a;
    color: #e0f2fe;
    padding: 6px 12px;
    font-size: 16px;
    font-weight: 600;
    line-height: 1.35;
  }
  #question-strip:empty { display: none; }
  #evidence-notes {
    padding: 6px 12px;
    color: #e0f2fe;
    background: #172554;
    font-size: 13px;
    white-space: pre-wrap;
  }
  #evidence-notes:empty { display: none; }
  #right-viewport {
    flex: 1 1 auto;
    min-height: 0;
    overflow: auto;
    padding: 14px;
  }
  #right-viewport.rendered-bg {
    background: #e2e8f0;
  }
  #right-viewport.raw-bg {
    background: #0f172a;
  }

  /* Rendered HTML table card */
  .md-table-doc {
    background: var(--bg-paper);
    color: #111827;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    box-shadow: 0 2px 12px rgba(15, 23, 42, 0.14);
    padding: 14px 16px;
    display: block;
    width: fit-content;
    min-width: min(100%, 420px);
    max-width: 100%;
  }
  .md-table-doc.wide-mode {
    width: fit-content;
    max-width: none;
  }
  .md-meta-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    background: #0f172a;
    color: #f1f5f9;
    padding: 6px 11px;
    border-radius: 5px;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 10px;
  }
  .md-kind-badge {
    background: #334155;
    color: #38bdf8;
    font-family: Consolas, monospace;
    font-size: 11px;
    padding: 2px 7px;
    border-radius: 4px;
    white-space: nowrap;
  }
  .md-caption {
    font-size: var(--right-font-size);
    line-height: 1.45;
    color: #0f172a;
    margin-bottom: 10px;
    max-width: 78ch;
  }
  .md-footnote {
    font-size: calc(var(--right-font-size) * 0.88);
    line-height: 1.4;
    color: #475569;
    margin-top: 10px;
    max-width: 78ch;
  }
  .md-table-scroll {
    overflow: auto;
    max-width: 100%;
  }
  .md-rendered-table {
    border-collapse: collapse;
    font-family: "Segoe UI", system-ui, sans-serif;
    font-size: var(--right-font-size);
    line-height: 1.42;
    color: #111827;
    background: #ffffff;
    border: 2px solid #64748b;
    width: auto;
    max-width: 100%;
    user-select: text;
  }
  .md-table-doc.wide-mode .md-rendered-table {
    width: max-content;
    max-width: none;
  }
  .md-table-doc.wide-mode .md-rendered-table th,
  .md-table-doc.wide-mode .md-rendered-table td {
    white-space: nowrap;
  }
  .md-rendered-table th,
  .md-rendered-table td {
    border: 1px solid #cbd5e1;
    padding: 0.4em 0.72em;
    vertical-align: top;
    text-align: left;
  }
  .md-rendered-table thead th,
  .md-rendered-table thead td {
    position: sticky;
    top: 0;
    background: #e2e8f0;
    color: #0f172a;
    font-weight: 700;
    z-index: 2;
    box-shadow: inset 0 -2px 0 #64748b;
  }
  .md-rendered-table tbody th {
    background: #e2e8f0;
    color: #0f172a;
    font-weight: 700;
  }
  .md-rendered-table.no-thead tbody tr:first-child td {
    background: #eef2f6;
    font-weight: 600;
    border-bottom: 2px solid #94a3b8;
  }
  .md-rendered-table tbody tr:nth-child(even) td {
    background: #f8fafc;
  }
  .md-rendered-table tbody tr:hover td {
    background: #eff6ff;
  }
  .md-rendered-table code {
    font-family: Consolas, monospace;
    background: #f1f5f9;
    padding: 0.08em 0.28em;
    border-radius: 3px;
    font-size: 0.92em;
  }
  .md-math {
    font-family: "Cambria Math", "STIX Two Math", Georgia, serif;
    white-space: nowrap;
  }
  .md-frac {
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    vertical-align: middle;
    line-height: 1.05;
    margin: 0 0.12em;
    font-size: 0.88em;
  }
  .md-frac-num {
    border-bottom: 1px solid currentColor;
    padding: 0 0.18em;
  }
  .md-frac-den {
    padding: 0 0.18em;
  }
  .md-error-box {
    background: #fef2f2;
    border: 2px solid #dc2626;
    color: #b91c1c;
    font-weight: 700;
    padding: 10px 12px;
    border-radius: 5px;
    margin-bottom: 10px;
    font-size: var(--right-font-size);
  }
  .md-raw-fallback {
    font-family: Consolas, monospace;
    font-size: var(--right-font-size);
    white-space: pre-wrap;
    color: #1e293b;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    padding: 10px;
    border-radius: 5px;
    user-select: text;
  }

  /* Full-page & blinded side-by-side A/B rendering */
  .md-page-doc {
    background: var(--bg-paper);
    color: #111827;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.12);
    padding: 14px 16px;
    min-width: 0;
  }
  .md-page-body {
    font-family: "Segoe UI", system-ui, sans-serif;
    font-size: var(--right-font-size);
    line-height: 1.5;
    color: #111827;
    user-select: text;
    overflow-wrap: anywhere;
  }
  .md-page-body .md-p { margin: 0 0 0.65em 0; white-space: pre-wrap; }
  .md-page-body .md-h { margin: 0.7em 0 0.35em 0; color: #0f172a; line-height: 1.25; font-weight: 700; }
  .md-page-body .md-h1 { font-size: 1.38em; border-bottom: 1px solid #cbd5e1; padding-bottom: 0.15em; }
  .md-page-body .md-h2 { font-size: 1.24em; }
  .md-page-body .md-h3 { font-size: 1.12em; }
  .md-page-body .md-h4, .md-page-body .md-h5, .md-page-body .md-h6 { font-size: 1.03em; }
  .md-page-body .md-display-math {
    font-family: "Cambria Math", "STIX Two Math", Georgia, serif;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 0.5em 0.8em;
    margin: 0.6em 0;
    overflow-x: auto;
    text-align: center;
  }
  .md-page-body .md-img-chip {
    display: inline-block;
    background: #e0f2fe;
    border: 1px solid #7dd3fc;
    color: #0369a1;
    font-family: Consolas, monospace;
    font-size: 0.86em;
    padding: 3px 8px;
    border-radius: 4px;
    margin: 0.4em 0;
  }
  .md-page-body .md-list, .md-page-body .md-ol-list { margin: 0.3em 0 0.65em 1.4em; padding: 0; }
  .md-page-body .md-ol-list { list-style: none; margin-left: 0.5em; }
  .md-page-body .md-table-scroll { margin: 0.6em 0; }
  .md-empty { color: #64748b; font-style: italic; }

  .ab-wrapper { display: flex; flex-direction: column; gap: 12px; }
  .ab-view-bar {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    background: #0f172a;
    padding: 6px 8px;
    border-radius: 6px;
    border: 1px solid #334155;
  }
  .ab-view-tab {
    background: #334155;
    color: #f8fafc;
    font-size: 12px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 4px;
  }
  .ab-view-tab.active { background: #0284c7; color: #ffffff; }
  .ab-badge-wrap { display: inline-flex; align-items: center; gap: 6px; }
  .ab-note-badge { background: #78350f; color: #fef3c7; }
  .ab-diff-card {
    background: var(--bg-paper);
    color: #111827;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 12px 14px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.12);
  }
  .ab-diff-grid {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    gap: 8px;
  }
  .ab-diff-heads { margin-bottom: 6px; }
  .ab-col-head {
    font-size: 12px;
    font-weight: 700;
    padding: 5px 9px;
    border-radius: 4px;
    letter-spacing: 0.01em;
  }
  .ab-head-a { background: #d1fae5; color: #065f46; border-left: 4px solid #10b981; margin-bottom: 8px; }
  .ab-head-b { background: #dbeafe; color: #1e40af; border-left: 4px solid #3b82f6; margin-bottom: 8px; }
  .ab-hunk { border: 1px solid #cbd5e1; border-radius: 6px; overflow: hidden; margin-top: 8px; }
  .ab-hunk-head {
    background: #f1f5f9;
    color: #334155;
    font-family: Consolas, monospace;
    font-size: 11px;
    font-weight: 700;
    padding: 3px 9px;
    border-bottom: 1px solid #cbd5e1;
  }
  .ab-hunk .ab-diff-grid { display: block; }
  .ab-diff-row {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    border-top: 1px solid #e2e8f0;
    font-family: Consolas, "Cascadia Mono", monospace;
    font-size: calc(var(--right-font-size) * 0.86);
    line-height: 1.45;
  }
  .ab-diff-row:first-child { border-top: none; }
  .ab-diff-row.ab-ctx { background: #f8fafc; color: #475569; }
  .ab-diff-row.ab-changed { background: #ffffff; color: #0f172a; }
  .ab-cell { padding: 4px 8px; white-space: pre-wrap; overflow-wrap: anywhere; user-select: text; }
  .ab-cell + .ab-cell { border-left: 1px solid #cbd5e1; }
  .ab-empty-line { color: #94a3b8; }
  mark.ab-a { background: #a7f3d0; color: #064e3b; padding: 0 2px; border-radius: 2px; }
  mark.ab-b { background: #bfdbfe; color: #1e3a8a; padding: 0 2px; border-radius: 2px; }
  .ab-full-grid {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    gap: 10px;
    align-items: start;
  }
  .ab-mode-diff .ab-full-grid { display: none; }
  .ab-mode-a .ab-diff-card, .ab-mode-a .ab-col-b { display: none; }
  .ab-mode-a .ab-full-grid { grid-template-columns: minmax(0, 1fr); }
  .ab-mode-b .ab-diff-card, .ab-mode-b .ab-col-a { display: none; }
  .ab-mode-b .ab-full-grid { grid-template-columns: minmax(0, 1fr); }

  /* Raw text / evidence view */
  #raw-pre {
    margin: 0;
    font-family: Consolas, "Cascadia Mono", monospace;
    font-size: var(--right-font-size);
    line-height: 1.5;
    color: #e5e7eb;
    white-space: pre-wrap;
    word-break: break-word;
    user-select: text;
  }

  /* Bottom bar */
  #bottombar {
    flex: 0 0 auto;
    background: var(--bg-panel-alt);
    border-top: 1px solid var(--border-ui);
    padding: 7px 14px;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  #status-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    font-size: 13px;
    font-weight: 700;
  }
  #status-msg {
    color: #22d3ee;
    font-size: 12px;
    text-align: right;
  }
  #note-row {
    display: none;
    align-items: center;
    gap: 8px;
  }
  #note-row.open { display: flex; flex-wrap: wrap; }
  #answer-fields { display: flex; flex: 1 1 620px; flex-wrap: wrap; gap: 8px; }
  #answer-fields label { display: grid; flex: 1 1 100px; color: #fde68a; font-size: 13px; gap: 4px; }
  #answer-fields input { min-width: 0; padding: 7px; border-radius: 4px; border: 1px solid #64748b; }
  #answer-fields label:has(input[required]) { color: #e0f2fe; }
  #answer-fields input[aria-invalid=true] { outline: 2px solid #fb7185; }
  #note-row.open + #actions-row { display: none; }
  #note-input {
    flex: 1 1 auto;
    background: #0f172a;
    color: var(--fg-main);
    border: 1px solid #475569;
    border-radius: 5px;
    padding: 5px 8px;
    font-size: 13px;
    font-family: inherit;
  }
  #note-input:focus { outline: 2px solid #38bdf8; border-color: transparent; }
  #actions-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }
  #decision-buttons, #nav-buttons {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .decision-btn {
    color: #0f172a;
    font-size: 12.5px;
    font-weight: 700;
    padding: 6px 12px;
  }
  .nav-btn {
    background: #334155;
    color: var(--fg-main);
    font-size: 12px;
    font-weight: 600;
    padding: 6px 10px;
  }
  #controls-hint {
    font-family: Consolas, monospace;
    font-size: 11px;
    color: var(--fg-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  /* Finished screen */
  #finished-overlay {
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(15, 23, 42, 0.96);
    align-items: center;
    justify-content: center;
    z-index: 50;
  }
  #finished-overlay.open { display: flex; }
  #finished-card {
    background: #1e293b;
    border: 1px solid #475569;
    border-radius: 12px;
    padding: 28px 34px;
    max-width: 520px;
    text-align: center;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.55);
  }
  #finished-card h1 { margin: 0 0 10px 0; font-size: 22px; color: #34d399; }
  #finished-card p { color: #cbd5e1; font-size: 14px; line-height: 1.5; margin: 8px 0; }
</style>
</head>
<body>
  <div id="topbar">
    <div id="header-primary"></div>
    <div id="header-meta"></div>
  </div>
  <div id="question-strip" role="heading" aria-level="1"></div>

  <div id="split-container">
    <section id="left-pane" class="pane">
      <div class="subbar">
        <span class="subbar-title">PDF Source</span>
        <div class="tool-group">
          <button class="tool-btn" id="btn-context" hidden>[x] Context</button>
          <button class="tool-btn" id="btn-crop" title="Close-up of the target [v]">[v] Close-up</button>
          <button class="tool-btn" id="btn-full" title="Full page view [f]">[f] Full page</button>
        </div>
        <div class="tool-group">
          <button class="tool-btn" id="btn-fit-page" title="Fit entire image inside pane">Fit Page</button>
          <button class="tool-btn" id="btn-fit-width" title="Fit image width to pane [w]">[w] Fit Width</button>
          <button class="tool-btn" id="btn-zoom-out" title="Zoom out [-]">-</button>
          <span class="tool-readout" id="pdf-zoom-readout">100%</span>
          <button class="tool-btn" id="btn-zoom-in" title="Zoom in [+]">+</button>
          <button class="tool-btn" id="btn-zoom-cycle" title="Cycle zoom presets [z]">[z]</button>
        </div>
        <span class="tool-hint">Wheel=Zoom · Drag=Pan</span>
      </div>
      <div id="pdf-viewport">
        <div id="pdf-stage">
          <img id="pdf-img" alt="PDF evidence preview" draggable="false">
        </div>
      </div>
    </section>

    <div id="divider" title="Drag to resize panes · Double-click to reset"></div>

    <section id="right-pane" class="pane">
      <div class="subbar">
        <span class="subbar-title" id="right-title">Evidence</span>
        <div class="tool-group" id="font-controls" title="Adjust the evidence font ([ / ] or Ctrl+Wheel)">
          <span style="color:#94a3b8;font-size:11px;padding-left:2px;">Font:</span>
          <button class="tool-btn" id="btn-font-minus" title="Smaller text [[]">A-</button>
          <input type="range" id="font-slider" min="10" max="32" step="1" value="14" aria-label="Right panel font size">
          <button class="tool-btn tool-readout" id="btn-font-reset" title="Reset font size to 14pt">14pt</button>
          <button class="tool-btn" id="btn-font-plus" title="Larger text []]">A+</button>
        </div>
        <div class="tool-group" id="table-fit-controls">
          <button class="tool-btn" id="btn-fit-compact" title="Fit table to content">Compact</button>
          <button class="tool-btn" id="btn-fit-wide" title="Scroll without wrapping cells">Scroll Wide</button>
        </div>
        <button class="tool-btn" id="btn-toggle-right" title="Toggle Rendered HTML / Raw Markdown [t]">[t] Raw MD</button>
      </div>
      <div id="evidence-notes"></div>
      <div id="right-viewport" class="rendered-bg">
        <div id="html-container"></div>
        <pre id="raw-pre" style="display:none;"></pre>
      </div>
    </section>
  </div>

  <div id="bottombar">
    <div id="status-row">
      <span id="proposal-text"></span>
      <span id="status-msg" role="status"></span>
    </div>
    <div id="note-row">
      <div id="answer-fields"></div>
      <button class="nav-btn" id="btn-note-save">Save [Enter]</button>
      <button class="nav-btn" id="btn-draft">Save draft</button>
      <button class="nav-btn" id="btn-note-cancel">Cancel [Esc]</button>
    </div>
    <div id="actions-row">
      <div id="decision-buttons"></div>
      <div id="nav-buttons">
        <button class="nav-btn" id="btn-back">[b] Back</button>
        <button class="nav-btn" id="btn-skip">[s] Skip</button>
        <button class="nav-btn" id="btn-note">[c] Note</button>
        <button class="nav-btn" id="btn-quit">[q] Quit</button>
      </div>
    </div>
    <div id="controls-hint"></div>
  </div>

  <div id="finished-overlay">
    <div id="finished-card">
      <h1>Session Complete</h1>
      <p id="finished-summary"></p>
      <p style="font-size:12.5px;color:#94a3b8;">Decisions saved to gold.jsonl. You can close this tab.</p>
    </div>
  </div>

<script>
(() => {
  const DEFAULT_FONT_PT = 14;
  const MIN_FONT_PT = 10;
  const MAX_FONT_PT = 32;
  const PDF_ZOOM_PRESETS = [1.0, 1.35, 1.8, 2.4];

  let appState = null;
  let lastCaseKey = null;
  let lastImageSrc = null;
  let pdfFitMode = "page"; // "page" | "width"
  let pdfZoom = 1.0;
  let tableFitMode = localStorage.getItem("goldReviewTableFit") || "compact"; // "compact" | "wide"
  let splitInitialized = false;
  let noteEditing = false;

  const el = (id) => document.getElementById(id);
  const pdfViewport = el("pdf-viewport");
  const pdfImg = el("pdf-img");
  const rightPane = el("right-pane");
  const leftPane = el("left-pane");
  const divider = el("divider");
  const rightViewport = el("right-viewport");
  const htmlContainer = el("html-container");
  const rawPre = el("raw-pre");
  const fontSlider = el("font-slider");
  const fontResetBtn = el("btn-font-reset");
  const noteRow = el("note-row");
  const fields = el("answer-fields");
  let saving = false;

  function setSplitPct(pct, persist = true) {
    const clamped = Math.max(22, Math.min(78, pct));
    document.documentElement.style.setProperty("--split-left", `${clamped.toFixed(2)}%`);
    if (persist && appState && appState.schema && appState.schema.pack_id) {
      localStorage.setItem(`goldReviewSplitPct_${appState.schema.pack_id}`, String(clamped));
    }
    applyPdfSizing();
  }

  function applyPdfSizing() {
    if (!pdfImg.naturalWidth || !pdfImg.naturalHeight) return;
    const vw = Math.max(120, pdfViewport.clientWidth - 20);
    const vh = Math.max(120, pdfViewport.clientHeight - 20);
    let baseW = pdfImg.naturalWidth;
    let baseH = pdfImg.naturalHeight;
    if (pdfFitMode === "width") {
      const scale = vw / baseW;
      baseW = vw;
      baseH = baseH * scale;
    } else {
      const scale = Math.min(vw / baseW, vh / baseH);
      baseW = baseW * scale;
      baseH = baseH * scale;
    }
    pdfImg.style.width = `${Math.max(40, Math.round(baseW * pdfZoom))}px`;
    pdfImg.style.height = `${Math.max(40, Math.round(baseH * pdfZoom))}px`;
    el("pdf-zoom-readout").textContent = `${Math.round(pdfZoom * 100)}%`;
    el("btn-fit-page").classList.toggle("active", pdfFitMode === "page");
    el("btn-fit-width").classList.toggle("active", pdfFitMode === "width");
  }

  function applyRightFont(pt) {
    const clamped = Math.max(MIN_FONT_PT, Math.min(MAX_FONT_PT, Math.round(pt)));
    document.documentElement.style.setProperty("--right-font-size", `${clamped}pt`);
    fontSlider.value = String(clamped);
    fontResetBtn.textContent = `${clamped}pt`;
    localStorage.setItem("goldReviewFontSize", String(clamped));
  }

  function applyTableFit(mode) {
    tableFitMode = mode === "wide" ? "wide" : "compact";
    localStorage.setItem("goldReviewTableFit", tableFitMode);
    el("btn-fit-compact").classList.toggle("active", tableFitMode === "compact");
    el("btn-fit-wide").classList.toggle("active", tableFitMode === "wide");
    const doc = htmlContainer.querySelector(".md-table-doc");
    if (doc) doc.classList.toggle("wide-mode", tableFitMode === "wide");
  }

  async function postAction(payload) {
    if (saving) return;
    saving = true;
    try {
    const resp = await fetch("/api/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({...payload, stable_id: appState.item.stable_id}),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Request failed");
    renderState(data);
    return data;
    } catch (error) {
      el("status-msg").textContent = "Save failed. " + error.message;
    } finally { saving = false; }
  }

  function renderFinished(data) {
    const c = data.counts || {};
    el("finished-summary").textContent =
      `Saved ${c.session_saved || 0} decision(s) — approved: ${c.approved || 0}, ` +
      `overridden: ${c.overridden || 0}, skipped: ${c.skipped || 0}. ` +
      `Pack progress: ${data.reviewed || 0}/${data.total_tasks || 0}.`;
    el("finished-overlay").classList.add("open");
  }

  function buildDecisionButtons(schema) {
    const wrap = el("decision-buttons");
    wrap.textContent = "";
    const labels = (schema && schema.labels) || {};
    const keys = Object.keys(labels).sort((a, b) => {
      const a0 = a === "0" ? 1 : 0;
      const b0 = b === "0" ? 1 : 0;
      if (a0 !== b0) return a0 - b0;
      return Number(a) - Number(b);
    });
    for (const k of keys) {
      const meta = labels[k] || {};
      const btn = document.createElement("button");
      btn.className = "decision-btn";
      btn.style.background = meta.color || "#94a3b8";
      const edit = k === "1" && appState.item.note_answer;
      btn.textContent = `[${k}] ${edit ? "Enter answer" : meta.name || k}`;
      btn.addEventListener("click", () => { btn.blur(); if (edit) openNoteEditor(); else postAction({ key: k }); });
      wrap.appendChild(btn);
    }
  }

  function renderState(data) {
    appState = data;
    if (data.finished) {
      renderFinished(data);
      return;
    }
    const item = data.item;
    if (!item) {
      renderFinished(data);
      return;
    }

    if (!splitInitialized) {
      const savedPct = localStorage.getItem(`goldReviewSplitPct_${data.schema.pack_id}`);
      const defaultLeft = (1.0 - Number(data.sidebar_ratio || 0.5)) * 100;
      setSplitPct(savedPct ? Number(savedPct) : defaultLeft, false);
      splitInitialized = true;
    }
    if (lastCaseKey !== item.stable_id) buildDecisionButtons(data.schema);

    document.title = `Golden Reviewer — ${data.schema.pack_id} (#${item.display_number})`;

    // Header
    const hp = el("header-primary");
    hp.textContent = "";
    if (!data.blind && item.review_tier) {
      const tierSpan = document.createElement("span");
      tierSpan.className = `tier-badge tier-${item.review_tier}`;
      tierSpan.textContent = `Tier ${item.review_tier}`;
      hp.appendChild(tierSpan);
    }

    const titleSpan = document.createElement("span");
    titleSpan.textContent =
      `[${data.schema.pack_id}] Queue [${data.pos + 1}/${data.queue_len}] · ` +
      `Reviewed [${data.reviewed}/${data.total_tasks}] · Case #${item.display_number} · ` +
      data.view_mode.replace("_", " ").toUpperCase();
    hp.appendChild(titleSpan);

    if (data.panel && data.panel.prev_review) {
      const prevSpan = document.createElement("span");
      prevSpan.className = "prev-pill";
      prevSpan.textContent = data.panel.prev_review;
      hp.appendChild(prevSpan);
    }

    el("header-meta").textContent = (data.panel && data.panel.header_meta) || "";
    const question = data.schema.question || "";
    el("question-strip").textContent = item.note_answer
      ? question.split("Press C")[0] + " Press 1 to answer. Enter saves and advances."
      : question;
    el("btn-note").hidden = item.note_answer;

    // Reset zoom & scroll when advancing to a different case
    const caseKey = `${item.stable_id}`;
    const caseChanged = lastCaseKey !== null && lastCaseKey !== caseKey;
    if (caseChanged) {
      pdfZoom = 1.0;
      pdfViewport.scrollTop = 0;
      pdfViewport.scrollLeft = 0;
      rightViewport.scrollTop = 0;
      rightViewport.scrollLeft = 0;
    }
    lastCaseKey = caseKey;

    // PDF image
    el("btn-full").classList.toggle("active", data.view_mode === "full_page");
    el("btn-context").hidden = !item.context_image_url;
    el("btn-context").classList.toggle("active", data.view_mode === "context");
    el("btn-crop").classList.toggle("active", data.view_mode === "crop");
    const targetSrc = {
      full_page: item.full_image_url, context: item.context_image_url, crop: item.crop_image_url
    }[data.view_mode];
    if (targetSrc !== lastImageSrc) {
      lastImageSrc = targetSrc;
      pdfZoom = 1.0;
      pdfViewport.scrollTop = pdfViewport.scrollLeft = 0;
      pdfImg.src = targetSrc;
    } else {
      applyPdfSizing();
    }

    // Right pane visibility & content
    const showRight = Boolean(data.show_text);
    rightPane.classList.toggle("hidden", !showRight);
    divider.classList.toggle("hidden", !showRight);
    leftPane.classList.toggle("expanded", !showRight);

    applyRightFont(data.right_font_size || DEFAULT_FONT_PT);

    const hasHtml = Boolean(item.has_rendered_html);
    const showRendered = showRight && hasHtml && data.right_view_mode === "rendered";
    const toggleBtn = el("btn-toggle-right");
    if (hasHtml) {
      toggleBtn.textContent = showRendered ? "[t] Raw MD" : "[t] Rendered HTML";
    } else {
      toggleBtn.textContent = showRight ? "[t] Hide Sidebar" : "[t] Show Sidebar";
    }

    el("table-fit-controls").style.display = showRendered && !item.is_ab_comparison ? "inline-flex" : "none";
    el("evidence-notes").textContent = showRendered
      ? [data.panel.rationale_line, data.panel.note_line].filter(Boolean).join("\n") : "";
    if (showRendered) {
      el("right-title").textContent = item.is_ab_comparison ? "Transcribed Content (Side-by-Side)" : "Rendered HTML Table";
      rightViewport.classList.add("rendered-bg");
      rightViewport.classList.remove("raw-bg");
      htmlContainer.style.display = "block";
      rawPre.style.display = "none";
      htmlContainer.innerHTML = item.rendered_html || "";
      if (!item.is_ab_comparison) applyTableFit(tableFitMode);
    } else {
      el("right-title").textContent = hasHtml ? "Raw Markdown Source" : "Evidence & Context";
      rightViewport.classList.add("raw-bg");
      rightViewport.classList.remove("rendered-bg");
      htmlContainer.style.display = "none";
      rawPre.style.display = "block";
      rawPre.textContent = data.raw_text || "";
    }

    // Bottom status bar
    const propEl = el("proposal-text");
    propEl.textContent = (data.panel && data.panel.proposal_line) || "";
    propEl.style.color = (data.panel && data.panel.proposal_color) || "#f8fafc";
    el("status-msg").textContent = data.status_message || "";
    el("controls-hint").textContent =
      item.source_review ? "F Full page   V Detail   X Adjacent pages   +/− Zoom   B Back   S Skip"
        : `${(data.panel && data.panel.controls_line) || ""}  [w]=FitWidth`;
    if (item.source_review) propEl.textContent = item.note_answer
      ? "Save & next submits your answer. Save draft keeps this case open."
      : "Choose one answer to save and advance.";
  }

  pdfImg.addEventListener("load", () => applyPdfSizing());
  window.addEventListener("resize", () => applyPdfSizing());

  // Divider dragging
  let draggingDivider = false;
  divider.addEventListener("pointerdown", (e) => {
    draggingDivider = true;
    divider.classList.add("dragging");
    divider.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  divider.addEventListener("pointermove", (e) => {
    if (!draggingDivider) return;
    const rect = el("split-container").getBoundingClientRect();
    const pct = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100;
    setSplitPct(pct, true);
  });
  divider.addEventListener("pointerup", (e) => {
    draggingDivider = false;
    divider.classList.remove("dragging");
    try { divider.releasePointerCapture(e.pointerId); } catch (_) {}
  });
  divider.addEventListener("dblclick", () => {
    const defLeft = appState ? (1.0 - Number(appState.sidebar_ratio || 0.5)) * 100 : 50;
    setSplitPct(defLeft, true);
  });

  // Left PDF drag-to-pan & wheel zoom
  let panning = false;
  let panStartX = 0, panStartY = 0, panScrollL = 0, panScrollT = 0;
  pdfViewport.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    panning = true;
    pdfViewport.classList.add("dragging");
    panStartX = e.clientX;
    panStartY = e.clientY;
    panScrollL = pdfViewport.scrollLeft;
    panScrollT = pdfViewport.scrollTop;
    pdfViewport.setPointerCapture(e.pointerId);
  });
  pdfViewport.addEventListener("pointermove", (e) => {
    if (!panning) return;
    pdfViewport.scrollLeft = panScrollL - (e.clientX - panStartX);
    pdfViewport.scrollTop = panScrollT - (e.clientY - panStartY);
  });
  pdfViewport.addEventListener("pointerup", (e) => {
    panning = false;
    pdfViewport.classList.remove("dragging");
    try { pdfViewport.releasePointerCapture(e.pointerId); } catch (_) {}
  });
  pdfViewport.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    pdfZoom = Math.max(0.5, Math.min(4.0, Number((pdfZoom * factor).toFixed(2))));
    applyPdfSizing();
  }, { passive: false });

  // Ctrl+Wheel font size adjustment on right pane
  rightViewport.addEventListener("wheel", (e) => {
    if (!e.ctrlKey) return;
    e.preventDefault();
    const cur = Number(fontSlider.value) || DEFAULT_FONT_PT;
    const next = Math.max(MIN_FONT_PT, Math.min(MAX_FONT_PT, cur + (e.deltaY < 0 ? 1 : -1)));
    applyRightFont(next);
    postAction({ font_size: next });
  }, { passive: false });

  // Font controls (live slider + debounced backend sync)
  let fontTimer = null;
  function commitFontSize(pt) {
    const clamped = Math.max(MIN_FONT_PT, Math.min(MAX_FONT_PT, Math.round(pt)));
    applyRightFont(clamped);
    clearTimeout(fontTimer);
    fontTimer = setTimeout(() => postAction({ font_size: clamped }), 80);
  }
  fontSlider.addEventListener("input", () => commitFontSize(Number(fontSlider.value)));
  fontSlider.addEventListener("change", () => fontSlider.blur());
  el("btn-font-minus").addEventListener("click", (e) => {
    e.currentTarget.blur();
    commitFontSize((Number(fontSlider.value) || DEFAULT_FONT_PT) - 2);
  });
  el("btn-font-plus").addEventListener("click", (e) => {
    e.currentTarget.blur();
    commitFontSize((Number(fontSlider.value) || DEFAULT_FONT_PT) + 2);
  });
  fontResetBtn.addEventListener("click", (e) => { e.currentTarget.blur(); commitFontSize(DEFAULT_FONT_PT); });

  // Table fit toggle
  el("btn-fit-compact").addEventListener("click", (e) => { e.currentTarget.blur(); applyTableFit("compact"); });
  el("btn-fit-wide").addEventListener("click", (e) => { e.currentTarget.blur(); applyTableFit("wide"); });

  // Delegated A/B view switcher
  htmlContainer.addEventListener("click", (e) => {
    const btn = e.target && e.target.closest ? e.target.closest(".ab-view-tab[data-ab-view]") : null;
    if (!btn) return;
    btn.blur();
    const wrap = btn.closest(".ab-wrapper");
    if (!wrap) return;
    const mode = btn.getAttribute("data-ab-view");
    wrap.classList.remove("ab-mode-both", "ab-mode-diff", "ab-mode-a", "ab-mode-b");
    wrap.classList.add(`ab-mode-${mode}`);
    wrap.querySelectorAll(".ab-view-tab").forEach((t) => t.classList.toggle("active", t === btn));
  });

  // Left toolbar buttons
  function selectView(key) {
    pdfFitMode = "page";
    pdfZoom = 1.0;
    postAction({ key });
  }
  for (const [id, key] of [["btn-full", "f"], ["btn-crop", "v"], ["btn-context", "x"]]) {
    el(id).addEventListener("click", (e) => { e.currentTarget.blur(); selectView(key); });
  }
  el("btn-fit-page").addEventListener("click", (e) => {
    e.currentTarget.blur();
    pdfFitMode = "page";
    pdfZoom = 1.0;
    applyPdfSizing();
  });
  el("btn-fit-width").addEventListener("click", (e) => {
    e.currentTarget.blur();
    pdfFitMode = "width";
    pdfZoom = 1.0;
    applyPdfSizing();
  });
  el("btn-zoom-in").addEventListener("click", (e) => {
    e.currentTarget.blur();
    pdfZoom = Math.min(4.0, Number((pdfZoom * 1.25).toFixed(2)));
    applyPdfSizing();
  });
  el("btn-zoom-out").addEventListener("click", (e) => {
    e.currentTarget.blur();
    pdfZoom = Math.max(0.5, Number((pdfZoom / 1.25).toFixed(2)));
    applyPdfSizing();
  });
  el("btn-zoom-cycle").addEventListener("click", (e) => {
    e.currentTarget.blur();
    const next = PDF_ZOOM_PRESETS.find((z) => z > pdfZoom + 0.05) || PDF_ZOOM_PRESETS[0];
    pdfZoom = next;
    applyPdfSizing();
  });

  el("btn-toggle-right").addEventListener("click", (e) => { e.currentTarget.blur(); postAction({ key: "t" }); });
  el("btn-back").addEventListener("click", (e) => { e.currentTarget.blur(); postAction({ key: "b" }); });
  el("btn-skip").addEventListener("click", (e) => { e.currentTarget.blur(); postAction({ key: "s" }); });
  el("btn-quit").addEventListener("click", (e) => { e.currentTarget.blur(); postAction({ key: "q" }); });

  function openNoteEditor() {
    if (saving || noteEditing) return;
    noteEditing = true;
    const names = appState.item.note_fields;
    const values = names.length ? appState.current_note.split("|") : [appState.current_note];
    fields.replaceChildren();
    (names.length ? names : [appState.item.note_answer ? "Number, marks and next word" : "Note"]).forEach((name,i) => {
      const label = document.createElement("label");
      const required = names.length ? appState.item.required_fields.includes(name) : appState.item.note_answer;
      const title = {"value":"Boxed value", "row":"Row label", "column path":"Column headings",
        "unit":"Unit", "uncertainty":"Uncertainty"}[name] || name;
      label.textContent = title + (required ? " (required)" : " (optional)");
      const input = document.createElement("input");
      input.type = "text";
      input.required = required;
      input.value = (values[i] || "").trim();
      input.placeholder = required ? ({"value":"Number in blue box", "row":"Full label on left",
        "column path":"Group > heading"}[name] || name) : "Leave blank if absent";
      if (name === "row" || name === "column path") label.style.flexGrow = "2";
      label.appendChild(input);
      fields.appendChild(label);
    });
    el("btn-note-save").textContent = appState.item.note_answer ? "Save & next [Enter]" : "Save draft [Enter]";
    el("btn-draft").hidden = !appState.item.note_answer;
    noteRow.classList.add("open");
    fields.querySelector("input").focus();
    fields.querySelector("input").select();
  }
  async function closeNoteEditor(save, draft = false) {
    if (saving || !noteEditing) return;
    if (save) {
      const inputs = [...fields.querySelectorAll("input")];
      const submit = appState.item.note_answer && !draft;
      const note = inputs.map(input => input.value.trim()).join(" | ");
      const sid = appState.item.stable_id;
      const result = await postAction({note, submit});
      if (!result) return;
      if (submit && result.item?.stable_id === sid) {
        const missing = inputs.filter(input => input.required && !input.value.trim());
        inputs.forEach(input => input.setAttribute("aria-invalid", String(missing.includes(input))));
        missing[0]?.focus();
        return;
      }
    }
    noteEditing = false;
    noteRow.classList.remove("open");
    fields.replaceChildren();
  }
  el("btn-draft").addEventListener("click", () => closeNoteEditor(true, true));
  el("btn-note").addEventListener("click", (e) => { e.currentTarget.blur(); openNoteEditor(); });
  el("btn-note-save").addEventListener("click", (e) => { e.currentTarget.blur(); closeNoteEditor(true); });
  el("btn-note-cancel").addEventListener("click", (e) => { e.currentTarget.blur(); closeNoteEditor(false); });

  fields.addEventListener("keydown", (e) => {
    if (e.isComposing) return;
    e.stopPropagation();
    if (e.key === "Enter") {
      e.preventDefault();
      closeNoteEditor(true);
    } else if (e.key === "Escape") {
      e.preventDefault();
      closeNoteEditor(false);
    }
  });

  // Global keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = (e.target && e.target.tagName || "").toLowerCase();
    if (noteEditing || tag === "input" || tag === "textarea") return;
    if (!appState || appState.finished) return;

    const k = e.key;
    const lower = k.toLowerCase();
    if (lower === "c" || (lower === "1" && appState.item.note_answer)) {
      e.preventDefault();
      openNoteEditor();
      return;
    }
    if (lower === "w") {
      e.preventDefault();
      pdfFitMode = pdfFitMode === "width" ? "page" : "width";
      pdfZoom = 1.0;
      applyPdfSizing();
      return;
    }
    if (k === "+" || k === "=") {
      e.preventDefault();
      pdfZoom = Math.min(4.0, Number((pdfZoom * 1.25).toFixed(2)));
      applyPdfSizing();
      return;
    }
    if (k === "-" || k === "_") {
      e.preventDefault();
      pdfZoom = Math.max(0.5, Number((pdfZoom / 1.25).toFixed(2)));
      applyPdfSizing();
      return;
    }
    if (lower === "z") {
      e.preventDefault();
      pdfZoom = PDF_ZOOM_PRESETS.find((z) => z > pdfZoom + 0.05) || PDF_ZOOM_PRESETS[0];
      applyPdfSizing();
      return;
    }
    if (k === "[") {
      e.preventDefault();
      commitFontSize((Number(fontSlider.value) || DEFAULT_FONT_PT) - 2);
      return;
    }
    if (k === "]") {
      e.preventDefault();
      commitFontSize((Number(fontSlider.value) || DEFAULT_FONT_PT) + 2);
      return;
    }
    if (k === "Enter") {
      e.preventDefault();
      postAction({ key: "enter" });
      return;
    }
    if (k === "Escape") {
      e.preventDefault();
      postAction({ key: "esc" });
      return;
    }
    if (lower === "f" || lower === "v" || (lower === "x" && appState.item.context_image_url)) {
      e.preventDefault();
      selectView(lower);
      return;
    }
    if (["t", "s", "b", "q", "y", "a"].includes(lower) || Object.hasOwn(appState.schema.labels, k)) {
      e.preventDefault();
      postAction({ key: lower });
    }
  });

  // Initial load
  fetch("/api/state")
    .then((r) => r.json())
    .then((data) => renderState(data))
    .catch((err) => {
      el("header-primary").textContent = `Failed to load state: ${err}`;
    });
})();
</script>
</body>
</html>
"""


def _extract_markdown_source(item: dict[str, Any]) -> str:
    """Return untruncated Markdown source for a table task when available."""
    md_src = item.get("markdown_source")
    if isinstance(md_src, str) and md_src.strip():
        return md_src
    detail = str(item.get("evidence_detail") or "")
    marker = "EXTRACTED MARKDOWN:\n"
    if marker in detail:
        return detail.split(marker, 1)[1].strip()
    return ""


def _resolve_pack_image(pack_dir_resolved: Path, raw_path: str | None) -> tuple[Path | None, bool]:
    """Resolve an image path strictly within pack_dir; returns (path_or_none, forbidden)."""
    if not raw_path:
        return None, False
    candidate = Path(raw_path)
    resolved = candidate.resolve() if candidate.is_absolute() else (REPO_ROOT / candidate).resolve()
    try:
        resolved.relative_to(pack_dir_resolved)
    except ValueError:
        return None, True
    if not resolved.is_file():
        return None, False
    return resolved, False


def _serialize_state(state: GoldGuiState) -> dict[str, Any]:
    """Serialize active GoldGuiState and sanitized rendered HTML table payload for the web UI."""
    item = state.current_item()
    has_rendered_pack = any(
        bool(t.get("markdown_source") or t.get("rendered_md_image_path") or t.get("candidate_a_markdown") is not None)
        for t in state.tasks
    )
    sidebar_ratio = max(0.22, min(0.75, float(state.schema.get("sidebar_ratio", 0.50 if has_rendered_pack else 0.32))))
    payload: dict[str, Any] = {
        "finished": bool(state.finished or item is None),
        "pos": state.pos,
        "queue_len": len(state.queue),
        "reviewed": len(state.gold_by_id),
        "total_tasks": len(state.tasks),
        "blind": state.blind,
        "view_mode": state.view_mode,
        "show_text": state.show_text,
        "right_view_mode": state.right_view_mode,
        "right_font_size": state.right_font_size,
        "current_note": state.current_note(),
        "counts": dict(state.counts),
        "status_message": state.status_message,
        "sidebar_ratio": sidebar_ratio,
        "schema": {
            "pack_id": state.schema.get("pack_id"),
            "experiment_id": state.schema.get("experiment_id"),
            "title": state.schema.get("title"),
            "question": (item or {}).get("question") or state.schema.get("question"),
            "labels": {
                k: _label_meta(state.schema, int(k))
                for k in _sorted_label_keys(state.schema)
                if not item or "allowed_labels" not in item or int(k) in item["allowed_labels"]
            },
        },
        "panel": _format_panel(state) if item is not None else {},
        "raw_text": "",
        "item": None,
    }
    if item is None:
        return payload

    case_idx = int(item["case_index"])
    is_ab_comparison = item.get("candidate_a_markdown") is not None and item.get("candidate_b_markdown") is not None
    panel = payload["panel"]
    rendered_html = ""
    if is_ab_comparison:
        cand_a = str(item["candidate_a_markdown"])
        cand_b = str(item["candidate_b_markdown"])
        has_rendered_html = True
        if state.blind:
            banner = f"{item.get('slug')} p.{item.get('page_1based')}"
        else:
            banner = f"{item.get('slug')} p.{item.get('page_1based')}  |  {item.get('subtask') or 'page'}"
        rendered_html = render_blind_ab_html(
            cand_a,
            cand_b,
            header_banner=banner,
            full_mode_diff_note=str(item.get("full_mode_diff_note") or ""),
        )
        payload["raw_text"] = cand_a if cand_a == cand_b else f"=== CANDIDATE A ===\n{cand_a}\n\n=== CANDIDATE B ===\n{cand_b}"
    else:
        md_source = _extract_markdown_source(item)
        has_rendered_html = bool(md_source or item.get("rendered_md_image_path"))
        if has_rendered_html:
            if state.blind:
                banner = f"{item.get('slug')} p.{item.get('page_1based')}" if item.get("slug") else "table"
            else:
                banner = f"{item.get('subtask') or 'table'}"
                summary = str(item.get("evidence_summary") or "")
                if summary:
                    banner = f"{item.get('slug')} p.{item.get('page_1based')}  |  {summary}"
            rendered_html = render_markdown_table_html(md_source, header_banner=banner)
        if state.blind and md_source:
            payload["raw_text"] = md_source
        else:
            sections = []
            if not state.blind and panel.get("rationale_line"):
                sections.append(panel["rationale_line"])
            if panel.get("note_line"):
                sections.append(panel["note_line"])
            detail_text = str(item.get("evidence_detail") or "")
            if state.blind and "EXTRACTED MARKDOWN:\n" in detail_text:
                detail_text = detail_text.split("EXTRACTED MARKDOWN:\n", 1)[1].strip()
            if detail_text:
                sections.append("─" * 38 + "\n" + detail_text)
            payload["raw_text"] = "\n\n".join(s for s in sections if s)

    requires_note = {int(x) for x in state.schema.get("requires_note", [])}
    allowed_labels = {int(x) for x in item.get("allowed_labels", [])}
    payload["item"] = {
        "case_index": case_idx,
        "display_number": item.get("display_number", case_idx),
        "source_review": bool(state.schema.get("source_review") or state.schema.get("pack_id") == "G12_hybrid_source_checks"),
        "required_fields": item.get("required_fields", item.get("note_fields", [])),
        "stable_id": str(item["stable_id"]),
        "note_fields": item.get("note_fields", []),
        "note_answer": bool(requires_note & allowed_labels),
        "slug": str(item.get("slug") or ""),
        "page_1based": int(item.get("page_1based") or 1),
        "review_tier": None if state.blind else int(item.get("review_tier") or 1),
        "subtask": "" if state.blind else str(item.get("subtask") or ""),
        "split": str(item.get("split") or "dev"),
        "full_image_url": f"/api/image/full?case={case_idx}",
        "crop_image_url": f"/api/image/crop?case={case_idx}",
        "context_image_url": f"/api/image/context?case={case_idx}" if state.has_context else None,
        "has_rendered_html": has_rendered_html,
        "is_ab_comparison": is_ab_comparison,
        "rendered_html": rendered_html,
    }
    return payload


def create_gold_web_server(
    pack_dir: Path,
    *,
    state: GoldGuiState,
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[ThreadingHTTPServer, threading.Event]:
    """Create a localhost-only ThreadingHTTPServer serving the HTML5 gold verification GUI."""
    pack_dir_resolved = pack_dir.resolve()
    tasks_by_index: dict[int, dict[str, Any]] = {int(t["case_index"]): t for t in state.tasks}
    state_lock = threading.Lock()
    shutdown_event = threading.Event()
    page_bytes = _HTML_PAGE.encode("utf-8")

    class _GoldReviewHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            self._send_bytes(status, "application/json; charset=utf-8", json.dumps(obj).encode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            if path == "/":
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", page_bytes)
                return
            if path == "/api/state":
                with state_lock:
                    data = _serialize_state(state)
                self._send_json(HTTPStatus.OK, data)
                return
            if path.startswith("/api/image/"):
                kind = path[len("/api/image/") :]
                if kind not in ("full", "crop", "context"):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown image kind: {kind!r}"})
                    return
                query = urllib.parse.parse_qs(parsed.query)
                case_vals = query.get("case") or []
                if not case_vals or not case_vals[0].isdigit():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing or invalid 'case' query parameter."})
                    return
                item = tasks_by_index.get(int(case_vals[0]))
                if item is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Case not found: {case_vals[0]}"})
                    return
                field = "full_page_image_path" if kind == "full" else f"{kind}_image_path"
                img_path, forbidden = _resolve_pack_image(pack_dir_resolved, item.get(field))
                if forbidden:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Image path escapes verification pack directory."})
                    return
                if img_path is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Image file not found."})
                    return
                self._send_bytes(HTTPStatus.OK, "image/png", img_path.read_bytes())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path != "/api/action":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            try:
                content_len = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(max(0, content_len))
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object.")
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"})
                return

            with state_lock:
                active = state.current_item() or {}
                if "stable_id" in payload and payload["stable_id"] != active.get("stable_id"):
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Case changed. Reload before saving."})
                    return
                if "font_size" in payload:
                    try:
                        state.set_right_font_size(int(payload["font_size"]))
                    except (TypeError, ValueError):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "font_size must be an integer."})
                        return
                elif "note" in payload:
                    try:
                        state.set_note(str(payload["note"]))
                        if payload.get("submit") and 1 in active.get("allowed_labels", []):
                            state.handle_key("1")
                    except OSError as exc:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                        return
                elif "key" in payload:
                    state.handle_key(str(payload["key"]))
                else:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Expected 'key', 'font_size', or 'note'."})
                    return
                data = _serialize_state(state)
                should_shutdown = bool(state.finished)

            self._send_json(HTTPStatus.OK, data)
            if should_shutdown:
                shutdown_event.set()

    server = ThreadingHTTPServer((host, port), _GoldReviewHandler)
    return server, shutdown_event


def run_gold_web_session(
    pack_dir: Path,
    *,
    tier_filter: str = "all",
    split_filter: str = "all",
    blind: bool = False,
    re_review: bool = False,
    limit: int | None = None,
    right_font_size: int = _DEFAULT_RIGHT_FONT_SIZE,
    port: int = 0,
    open_browser: bool = True,
    output_fn: Callable[[str], None] = print,
) -> dict[str, int]:
    """Run the localhost HTML5 browser verification session backed by atomic gold.jsonl persistence."""
    schema, tasks, gold_by_id = load_pack(pack_dir)
    queue = build_pack_queue(
        tasks,
        gold_by_id,
        tier_filter=tier_filter,
        split_filter=split_filter,
        re_review=re_review,
        limit=limit,
    )
    if not queue:
        output_fn("No cases match the selected filter (all requested items are already reviewed).")
        return {"session_saved": 0, "approved": 0, "overridden": 0, "skipped": 0}

    state = GoldGuiState(
        schema=schema,
        tasks=tasks,
        queue=queue,
        gold_by_id=gold_by_id,
        gold_path=pack_dir / "gold.jsonl",
        blind=blind,
        right_font_size=right_font_size,
    )
    server, shutdown_event = create_gold_web_server(pack_dir, state=state, host="127.0.0.1", port=port)
    bound_port = int(server.server_address[1])
    url = f"http://127.0.0.1:{bound_port}/"

    serve_thread = threading.Thread(target=server.serve_forever, daemon=True)
    serve_thread.start()
    output_fn(f"Review GUI running at {url} (press q in browser or Ctrl+C here to quit)")
    if open_browser:
        webbrowser.open(url, new=2)

    try:
        while not shutdown_event.is_set():
            shutdown_event.wait(timeout=0.25)
        # Allow the browser to finish receiving the final response payload before closing sockets.
        time.sleep(0.15)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        serve_thread.join(timeout=2.0)

    output_fn(
        f"\nSession saved: {state.counts['session_saved']} "
        f"(approved={state.counts['approved']}, overridden={state.counts['overridden']}, skipped={state.counts['skipped']}) "
        f"-> {pack_dir / 'gold.jsonl'}"
    )
    return state.counts


__all__ = [
    "create_gold_web_server",
    "run_gold_web_session",
]
