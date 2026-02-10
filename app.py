"""Simple web GUI for take_splitter."""

import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, render_template_string, request, jsonify, send_file

from take_splitter.video import extract_audio, split_video, get_video_duration, generate_waveform_peaks
from take_splitter.transcribe import transcribe, TranscriptSegment
from take_splitter.segment import detect_phrases, generate_clip_filename, Phrase
from take_splitter.analyze import analyze_takes, resegment_long_phrases, generate_analyzed_filename, TakeQuality

app = Flask(__name__)

# Store processing status
processing_status = {}

# Session persistence
SESSIONS_DIR = Path('sessions')
SESSIONS_DIR.mkdir(exist_ok=True)
STALE_SESSION_HOURS = 24


def save_session_to_disk(task_id):
    """Serialize session state to sessions/<task_id>/session.json (atomic write)."""
    if task_id not in processing_status:
        return
    session_dir = SESSIONS_DIR / task_id
    session_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = session_dir / 'session.json.tmp'
    final_path = session_dir / 'session.json'
    with open(tmp_path, 'w') as f:
        json.dump(processing_status[task_id], f)
    os.replace(str(tmp_path), str(final_path))


def delete_session_from_disk(task_id):
    """Remove the session directory for a task."""
    session_dir = SESSIONS_DIR / task_id
    if session_dir.exists():
        shutil.rmtree(session_dir, ignore_errors=True)


def load_sessions_from_disk():
    """Restore 'review' sessions from disk at startup."""
    if not SESSIONS_DIR.exists():
        return
    for session_dir in SESSIONS_DIR.iterdir():
        if not session_dir.is_dir():
            continue
        session_file = session_dir / 'session.json'
        if not session_file.exists():
            continue
        try:
            with open(session_file) as f:
                data = json.load(f)
            # Restore review and done sessions — processing/splitting can't resume
            if data.get('status') not in ('review', 'done'):
                shutil.rmtree(session_dir, ignore_errors=True)
                continue
            # Validate video file still exists
            video_path = data.get('video_path')
            if not video_path or not Path(video_path).exists():
                shutil.rmtree(session_dir, ignore_errors=True)
                continue
            processing_status[session_dir.name] = data
        except (json.JSONDecodeError, OSError):
            shutil.rmtree(session_dir, ignore_errors=True)


load_sessions_from_disk()

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Take Splitter</title>
    <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🪓</text></svg>">
    <style>
        * {
            box-sizing: border-box;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 16px 20px;
            background: #0a0a0b;
            color: #e8e8ed;
            -webkit-font-smoothing: antialiased;
        }
        body.landing {
            display: flex;
            flex-direction: column;
            min-height: 100vh;
        }
        h1 {
            text-align: left;
            color: #f0f0f5;
            margin: 0 0 4px 0;
            font-size: 20px;
            font-weight: 600;
            letter-spacing: -0.02em;
        }
        .subtitle {
            text-align: left;
            color: #6b6f76;
            margin: 0 0 16px 0;
            font-size: 13px;
        }
        body:not(.landing) .subtitle {
            display: none;
        }
        .drop-zone {
            border: 1px solid #26262e;
            border-radius: 10px;
            padding: 60px 20px;
            text-align: center;
            background: #131316;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        body.landing .drop-zone {
            flex: 1;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
        }
        .drop-zone.hidden {
            display: none;
        }
        .drop-zone:hover, .drop-zone.drag-over {
            border-color: #5e6ad2;
            background: rgba(94, 106, 210, 0.06);
        }
        .drop-zone.processing {
            border-color: #f2994a;
            background: rgba(242, 153, 74, 0.06);
            cursor: not-allowed;
        }
        .drop-zone.done {
            border-color: #4cb782;
            background: rgba(76, 183, 130, 0.06);
        }
        .drop-zone p {
            margin: 0;
            color: #6b6f76;
            font-size: 16px;
        }
        .drop-zone .icon {
            font-size: 48px;
            margin-bottom: 15px;
        }
        input[type="file"] {
            display: none;
        }
        .info-row {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
            margin-top: 16px;
        }
        @media (max-width: 700px) {
            .info-row { grid-template-columns: 1fr; }
        }
        .settings {
            background: #131316;
            border: 1px solid #26262e;
            border-radius: 10px;
            padding: 16px;
        }
        .settings h3 {
            margin-top: 0;
            color: #f0f0f5;
            font-weight: 600;
            font-size: 14px;
        }
        .setting-row {
            display: flex;
            align-items: center;
            margin-bottom: 15px;
        }
        .setting-row label {
            flex: 0 0 200px;
            color: #8b8d98;
            font-size: 13px;
        }
        .setting-row input, .setting-row select {
            flex: 1;
            padding: 8px 12px;
            border: 1px solid #26262e;
            border-radius: 6px;
            font-size: 14px;
            background: #1b1b1f;
            color: #e8e8ed;
        }
        .setting-row input:focus, .setting-row select:focus {
            outline: none;
            border-color: #5e6ad2;
        }
        .status {
            margin-top: 20px;
            padding: 20px;
            background: #131316;
            border: 1px solid #26262e;
            border-radius: 10px;
            display: none;
        }
        .status.visible {
            display: block;
        }
        .status h3 {
            margin-top: 0;
            color: #f0f0f5;
            font-weight: 600;
        }
        .progress-bar {
            height: 4px;
            background: #1e1e24;
            border-radius: 2px;
            overflow: hidden;
            margin: 15px 0;
        }
        .progress-bar .fill {
            height: 100%;
            background: #5e6ad2;
            width: 0%;
            transition: width 0.3s;
        }
        .log {
            background: #1b1b1f;
            border: 1px solid #26262e;
            border-radius: 6px;
            padding: 15px;
            font-family: 'SF Mono', 'Menlo', 'Monaco', monospace;
            font-size: 12px;
            max-height: 200px;
            overflow-y: auto;
            color: #8b8d98;
            line-height: 1.6;
        }
        .result {
            margin-top: 20px;
            padding: 20px;
            background: rgba(76, 183, 130, 0.08);
            border: 1px solid rgba(76, 183, 130, 0.2);
            border-radius: 10px;
            display: none;
        }
        .result.visible {
            display: block;
        }
        .result h3 {
            margin-top: 0;
            color: #4cb782;
            font-weight: 600;
        }
        .result p {
            color: #8b8d98;
        }
        .result strong {
            color: #e8e8ed;
        }

        /* Review UI styles */
        body.review-active {
            max-width: 1400px;
        }
        .review-panel {
            margin-top: 12px;
            display: none;
            height: 100vh;
        }
        .review-panel.visible {
            display: flex;
            flex-direction: column;
        }
        .review-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
            flex-shrink: 0;
        }
        .review-header h3 {
            margin: 0;
            color: #f0f0f5;
            font-weight: 600;
            font-size: 15px;
        }
        .review-actions {
            display: flex;
            gap: 10px;
        }
        .review-stacks {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
            flex: 1;
            min-height: 0;
        }
        .stack-column {
            min-width: 0;
            display: flex;
            flex-direction: column;
            min-height: 0;
        }
        .stack-video-container {
            background: #000;
            border-radius: 8px;
            overflow: hidden;
            margin-bottom: 8px;
            border: 1px solid #26262e;
            flex-shrink: 0;
        }
        .stack-video-container video {
            width: 100%;
            max-height: 180px;
            object-fit: contain;
            display: block;
        }
        .stack-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
            flex-wrap: wrap;
            gap: 6px;
            flex-shrink: 0;
        }
        .stack-header h4 {
            margin: 0;
            color: #e8e8ed;
            font-size: 13px;
            font-weight: 600;
        }
        .stack-header-actions {
            display: flex;
            gap: 6px;
        }
        .stack-clip-list {
            flex: 1;
            overflow-y: auto;
            min-height: 0;
        }
        .clip-card.dragging {
            opacity: 0.4;
        }
        .clip-card.drag-over-top {
            box-shadow: 0 -2px 0 0 #f2994a;
        }
        .clip-card.drag-over-bottom {
            box-shadow: 0 2px 0 0 #f2994a;
        }
        .stack-empty {
            padding: 30px 16px;
            text-align: center;
            color: #4e4f56;
            background: #131316;
            border-radius: 8px;
            border: 1px dashed #26262e;
            font-size: 13px;
        }
        .btn-sm-move {
            padding: 4px 10px;
            border: none;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            background: #4cb782;
            color: #fff;
        }
        .btn-sm-move:hover {
            background: #3da472;
        }
        .btn-sm-move-back {
            padding: 4px 10px;
            border: none;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            background: #f2994a;
            color: #fff;
        }
        .btn-sm-move-back:hover {
            background: #d98a42;
        }
        .btn-play-all {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            padding: 6px 14px;
            border: none;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            background: #26262e;
            color: #e8e8ed;
        }
        .btn-play-all:hover {
            background: #33333d;
        }
        .btn-play-all.playing {
            background: #e5484d;
        }
        .btn-play-all.playing:hover {
            background: #d13438;
        }
        .btn {
            padding: 10px 20px;
            border: none;
            border-radius: 8px;
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        .btn-primary {
            background: #5e6ad2;
            color: #fff;
        }
        .btn-primary:hover {
            background: #6e79d6;
        }
        .btn-danger {
            background: rgba(229, 72, 77, 0.15);
            color: #e5484d;
            border: 1px solid rgba(229, 72, 77, 0.25);
        }
        .btn-danger:hover {
            background: rgba(229, 72, 77, 0.25);
        }
        .btn-secondary {
            background: #26262e;
            color: #e8e8ed;
        }
        .btn-secondary:hover {
            background: #33333d;
        }
        .btn:disabled {
            opacity: 0.35;
            cursor: not-allowed;
        }
        .clip-list {
            max-height: 600px;
            overflow-y: auto;
        }
        .clip-card {
            background: #131316;
            border: 1px solid #26262e;
            border-radius: 8px;
            padding: 10px 12px;
            margin-bottom: 6px;
            transition: border-color 0.15s ease;
        }
        .clip-card:hover {
            border-color: #33333d;
        }
        .clip-card.clip-good {
            background: rgba(76, 183, 130, 0.05);
            border-color: rgba(76, 183, 130, 0.15);
        }
        .clip-card.clip-bad {
            background: rgba(229, 72, 77, 0.05);
            border-color: rgba(229, 72, 77, 0.15);
        }
        .clip-card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 4px;
        }
        .clip-card-header .clip-number {
            font-weight: 600;
            color: #e8e8ed;
            font-size: 13px;
        }
        .clip-card-header .clip-actions {
            display: flex;
            gap: 6px;
        }
        .btn-sm {
            padding: 4px 10px;
            border: none;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.15s ease;
        }
        .btn-sm-play {
            background: #5e6ad2;
            color: #fff;
            display: inline-flex;
            align-items: center;
            gap: 3px;
        }
        .btn-sm svg, .btn-mode-toggle svg, .btn-play-all svg {
            pointer-events: none;
            flex-shrink: 0;
        }
        .btn-sm-play:hover {
            background: #6e79d6;
        }
        .btn-mode-toggle {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            padding: 4px 10px;
            border: 1px solid #26262e;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 600;
            cursor: pointer;
            background: transparent;
            color: #8b8d98;
            transition: all 0.15s ease;
        }
        .btn-mode-toggle:hover {
            border-color: #33333d;
            color: #e8e8ed;
        }
        .btn-mode-toggle.active {
            background: #f2994a;
            border-color: #f2994a;
            color: #fff;
        }
        .merge-affordance {
            display: flex;
            align-items: center;
            justify-content: center;
            height: 0;
            position: relative;
            z-index: 5;
            cursor: pointer;
            opacity: 0;
            pointer-events: none;
            transition: opacity 0.1s;
        }
        .merge-mode .merge-affordance {
            opacity: 1;
            pointer-events: auto;
        }
        .merge-affordance:hover .merge-icon {
            background: #f2994a;
            color: #fff;
        }
        .merge-icon {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            line-height: 1;
            padding: 2px 10px;
            border-radius: 4px;
            font-size: 10px;
            color: #8b8d98;
            background: #1e1e24;
            transition: all 0.1s;
        }
        .toast {
            position: fixed;
            bottom: 24px;
            left: 50%;
            transform: translateX(-50%) translateY(20px);
            background: #27ae60;
            color: #fff;
            padding: 10px 20px;
            border-radius: 8px;
            font-size: 13px;
            font-weight: 600;
            opacity: 0;
            transition: opacity 0.3s, transform 0.3s;
            z-index: 1000;
            pointer-events: none;
        }
        .toast.visible {
            opacity: 1;
            transform: translateX(-50%) translateY(0);
            pointer-events: auto;
        }
        .export-toast {
            text-align: center;
            padding: 14px 24px;
        }
        .toast-message {
            font-size: 14px;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .toast-path {
            font-size: 11px;
            font-weight: 400;
            opacity: 0.85;
            margin-bottom: 10px;
            word-break: break-all;
        }
        .toast-open-btn {
            background: rgba(255,255,255,0.2);
            color: #fff;
            border: none;
            border-radius: 5px;
            padding: 6px 16px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.15s;
        }
        .toast-open-btn:hover {
            background: rgba(255,255,255,0.35);
        }
        .split-words {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0;
            margin: 6px 0;
            font-size: 12px;
            line-height: 1;
        }
        .split-word {
            padding: 3px 4px;
            color: #c8c9cf;
            white-space: nowrap;
        }
        .split-divider {
            width: 12px;
            height: 22px;
            cursor: pointer;
            background: transparent;
            border-radius: 2px;
            transition: background 0.1s;
            flex-shrink: 0;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .split-divider::after {
            content: '';
            width: 2px;
            height: 14px;
            background: #33333d;
            border-radius: 1px;
            transition: background 0.1s, height 0.1s;
        }
        .split-divider:hover::after {
            background: #f2994a;
            height: 18px;
        }
        .split-divider.selected::after {
            background: #f2994a;
            width: 3px;
            height: 18px;
        }
        .clip-text {
            color: #c8c9cf;
            font-size: 12px;
            margin-bottom: 6px;
            font-style: normal;
        }
        .quality-badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 10px;
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            margin-left: 8px;
            cursor: pointer;
            letter-spacing: 0.02em;
        }
        .quality-good {
            background: rgba(76, 183, 130, 0.15);
            color: #4cb782;
        }
        .quality-bad {
            background: rgba(229, 72, 77, 0.15);
            color: #e5484d;
        }
        .quality-neutral {
            background: rgba(139, 141, 152, 0.15);
            color: #8b8d98;
        }
        .timeline-container {
            position: relative;
            height: 50px;
            margin-bottom: 2px;
            user-select: none;
        }
        .timeline-track {
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 50px;
            background: #1b1b1f;
            border-radius: 4px;
            overflow: hidden;
        }
        .timeline-waveform {
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            border-radius: 4px;
        }
        .timeline-active {
            position: absolute;
            top: 0;
            height: 100%;
            background: #5e6ad2;
            opacity: 0.2;
            border-radius: 4px;
        }
        .timeline-playhead {
            position: absolute;
            top: 0;
            width: 2px;
            height: 50px;
            background: #e5484d;
            z-index: 5;
            display: none;
        }
        .timeline-handle {
            position: absolute;
            bottom: 0;
            width: 0;
            height: 0;
            cursor: ew-resize;
            z-index: 10;
        }
        .timeline-handle.start-handle {
            border-left: 12px solid #5e6ad2;
            border-right: 12px solid transparent;
            border-top: 18px solid transparent;
            border-bottom: 0;
            margin-left: -2px;
        }
        .timeline-handle.end-handle {
            border-left: 12px solid transparent;
            border-right: 12px solid #5e6ad2;
            border-top: 18px solid transparent;
            border-bottom: 0;
            margin-left: -22px;
        }
        .time-labels {
            display: flex;
            justify-content: space-between;
            font-size: 11px;
            color: #4e4f56;
            font-family: 'SF Mono', 'Menlo', 'Monaco', monospace;
        }
        .time-labels .adjusted {
            color: #5e6ad2;
            font-weight: 600;
        }

        /* Pipeline steps panel */
        .pipeline-steps {
            background: #131316;
            border: 1px solid #26262e;
            border-radius: 10px;
            padding: 16px;
            display: none;
        }
        .pipeline-steps.visible {
            display: block;
        }
        .pipeline-steps h3 {
            margin-top: 0;
            color: #f0f0f5;
            margin-bottom: 12px;
            font-weight: 600;
            font-size: 14px;
        }
        .pipeline-step {
            display: flex;
            align-items: center;
            padding: 8px 0;
            border-bottom: 1px solid #1e1e24;
        }
        .pipeline-step:last-child {
            border-bottom: none;
        }
        .step-icon {
            width: 22px;
            height: 22px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 12px;
            margin-right: 12px;
            flex-shrink: 0;
        }
        .step-icon.done {
            background: rgba(76, 183, 130, 0.15);
            color: #4cb782;
        }
        .step-icon.pending {
            background: #1e1e24;
            color: #4e4f56;
        }
        .step-body {
            flex: 1;
            min-width: 0;
        }
        .step-name {
            font-weight: 600;
            font-size: 13px;
            color: #e8e8ed;
        }
        .step-detail {
            font-size: 12px;
            color: #4e4f56;
            margin-top: 2px;
        }
        .step-rerun {
            font-size: 12px;
            color: #5e6ad2;
            cursor: pointer;
            margin-left: 12px;
            flex-shrink: 0;
        }
        .step-rerun:hover {
            text-decoration: underline;
        }

        /* Scrollbar styling */
        ::-webkit-scrollbar {
            width: 6px;
        }
        ::-webkit-scrollbar-track {
            background: transparent;
        }
        ::-webkit-scrollbar-thumb {
            background: #26262e;
            border-radius: 3px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: #33333d;
        }
    </style>
    <script src="https://unpkg.com/lucide@latest/dist/umd/lucide.min.js"></script>
</head>
<body class="landing">
    <h1>Take Splitter</h1>
    <p class="subtitle">Drop a video to split it into individual phrase attempts</p>

    <div class="drop-zone" id="dropZone">
        <div class="icon">🎬</div>
        <p>Drag & drop a video file here<br><small>or click to browse</small></p>
        <input type="file" id="fileInput" accept="video/*">
    </div>

    <div class="info-row" id="infoRow">
        <div class="settings" id="settingsPanel">
            <h3>Settings</h3>
            <div class="setting-row">
                <label for="silenceThreshold">Silence threshold (seconds)</label>
                <input type="number" id="silenceThreshold" value="1.5" step="0.1" min="0.1">
            </div>
            <div class="setting-row">
                <label for="minPhraseDuration">Min phrase duration (seconds)</label>
                <input type="number" id="minPhraseDuration" value="0.5" step="0.1" min="0.1">
            </div>
            <div class="setting-row">
                <label for="padding">Padding around cuts (seconds)</label>
                <input type="number" id="padding" value="0.3" step="0.05" min="0">
            </div>
            <div class="setting-row">
                <label for="whisperMode">Whisper mode</label>
                <select id="whisperMode">
                    <option value="api">API (OpenAI)</option>
                    <option value="local">Local</option>
                </select>
            </div>
            <div class="setting-row">
                <label for="analyzeTakes">Analyze take quality (GPT)</label>
                <input type="checkbox" id="analyzeTakes" checked style="flex: 0; width: auto;">
            </div>
        </div>
        <div class="pipeline-steps" id="pipelineSteps">
            <h3>Pipeline Steps</h3>
            <div id="pipelineStepsList"></div>
        </div>
    </div>

    <div class="status" id="status">
        <h3 id="statusTitle">Processing...</h3>
        <div class="progress-bar">
            <div class="fill" id="progressFill"></div>
        </div>
        <div class="log" id="log"></div>
    </div>

    <div class="review-panel" id="reviewPanel">
        <div class="review-header">
            <h3>Clip Curation</h3>
            <div class="review-actions">
                <button class="btn btn-danger" id="discardBtn">Discard Session</button>
            </div>
        </div>
        <div class="review-stacks">
            <div class="stack-column" id="leftStack">
                <div class="stack-video-container">
                    <video id="leftVideo" preload="auto"></video>
                </div>
                <div class="stack-header">
                    <h4>All Clips (<span id="leftCount">0</span>)</h4>
                    <div class="stack-header-actions">
                        <button class="btn-mode-toggle" id="splitToggleLeft" onclick="toggleSplitMode('left')"><i data-lucide="scissors" style="width:14px;height:14px"></i> Split</button>
                        <button class="btn-mode-toggle" id="mergeToggleLeft" onclick="toggleMergeMode('left')"><i data-lucide="merge" style="width:14px;height:14px"></i> Merge</button>
                    </div>
                </div>
                <div class="stack-clip-list" id="leftClipList"></div>
            </div>
            <div class="stack-column" id="rightStack">
                <div class="stack-video-container">
                    <video id="rightVideo" preload="auto"></video>
                </div>
                <div class="stack-header">
                    <h4>Approved (<span id="rightCount">0</span>)</h4>
                    <div class="stack-header-actions">
                        <button class="btn-mode-toggle" id="splitToggleRight" onclick="toggleSplitMode('right')"><i data-lucide="scissors" style="width:14px;height:14px"></i> Split</button>
                        <button class="btn-mode-toggle" id="mergeToggleRight" onclick="toggleMergeMode('right')"><i data-lucide="merge" style="width:14px;height:14px"></i> Merge</button>
                        <button class="btn-play-all" id="playAllBtn" disabled><i data-lucide="play" style="width:14px;height:14px"></i> Play All</button>
                        <button class="btn btn-primary" id="confirmBtn" disabled>Export Stack</button>
                    </div>
                </div>
                <div class="stack-clip-list" id="rightClipList"></div>
            </div>
        </div>
    </div>

    <div class="result" id="result">
        <h3>Done!</h3>
        <p id="resultText"></p>
    </div>

    <script>
        const dropZone = document.getElementById('dropZone');
        const fileInput = document.getElementById('fileInput');
        const settingsPanel = document.getElementById('settingsPanel');
        const status = document.getElementById('status');
        const statusTitle = document.getElementById('statusTitle');
        const progressFill = document.getElementById('progressFill');
        const log = document.getElementById('log');
        const result = document.getElementById('result');
        const resultText = document.getElementById('resultText');
        const reviewPanel = document.getElementById('reviewPanel');
        const leftVideo = document.getElementById('leftVideo');
        const rightVideo = document.getElementById('rightVideo');
        const leftClipList = document.getElementById('leftClipList');
        const rightClipList = document.getElementById('rightClipList');
        const leftCount = document.getElementById('leftCount');
        const rightCount = document.getElementById('rightCount');
        const confirmBtn = document.getElementById('confirmBtn');
        const discardBtn = document.getElementById('discardBtn');
        const playAllBtn = document.getElementById('playAllBtn');

        let isProcessing = false;
        let currentTaskId = null;
        let clipAdjustments = [];
        let playbackRAF = null;
        let activePlayIndex = -1;
        let activePlayStack = null;
        let waveformData = null;
        let segmentsData = [];
        let currentVideoDuration = 0;

        // Right stack ordering (array of globalIndex values in display order)
        let rightOrder = [];

        // Play All state
        let playAllQueue = [];
        let playAllCurrent = 0;
        let playAllRAF = null;
        let isPlayingAll = false;

        // Drag state
        let dragState = null;

        const CONTEXT_PAD = 3;

        dropZone.addEventListener('click', () => {
            if (!isProcessing) fileInput.click();
        });

        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            if (!isProcessing) dropZone.classList.add('drag-over');
        });

        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('drag-over');
        });

        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('drag-over');
            if (!isProcessing && e.dataTransfer.files.length > 0) {
                handleFile(e.dataTransfer.files[0]);
            }
        });

        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFile(e.target.files[0]);
            }
        });

        function handleFile(file) {
            if (!file.type.startsWith('video/')) {
                alert('Please select a video file');
                return;
            }

            isProcessing = true;
            document.body.classList.remove('landing');
            dropZone.classList.add('hidden');

            status.classList.add('visible');
            result.classList.remove('visible');
            reviewPanel.classList.remove('visible');
            document.body.classList.remove('review-active');
            document.getElementById('pipelineSteps').classList.remove('visible');
            log.innerHTML = '';
            progressFill.style.width = '0%';

            const formData = new FormData();
            formData.append('video', file);
            formData.append('silence_threshold', document.getElementById('silenceThreshold').value);
            formData.append('min_phrase_duration', document.getElementById('minPhraseDuration').value);
            formData.append('padding', document.getElementById('padding').value);
            formData.append('whisper_mode', document.getElementById('whisperMode').value);
            formData.append('analyze_takes', document.getElementById('analyzeTakes').checked);

            addLog('Uploading video...');

            fetch('/process', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.task_id) {
                    currentTaskId = data.task_id;
                    pollStatus(data.task_id);
                } else {
                    throw new Error(data.error || 'Unknown error');
                }
            })
            .catch(error => {
                addLog('Error: ' + error.message);
                resetUI();
            });
        }

        function pollStatus(taskId) {
            fetch(`/status/${taskId}`)
            .then(response => response.json())
            .then(data => {
                if (data.logs) {
                    log.innerHTML = data.logs.map(l => l).join('<br>');
                    log.scrollTop = log.scrollHeight;
                }

                progressFill.style.width = (data.progress || 0) + '%';
                statusTitle.textContent = data.status_text || 'Processing...';

                if (data.status === 'review') {
                    // Phase 1 complete — show review UI
                    status.classList.remove('visible');
                    waveformData = data.waveform || null;
                    segmentsData = data.segments || [];
                    showReviewUI(taskId, data.clips, data.video_duration);
                    showPipelineSteps(data.step_info, 'review');
                } else if (data.status === 'splitting') {
                    // Phase 2 in progress — keep polling
                    setTimeout(() => pollStatus(taskId), 500);
                } else if (data.status === 'done') {
                    status.classList.remove('visible');
                    isProcessing = false;
                } else if (data.status === 'error') {
                    addLog('Error: ' + data.error);
                    resetUI();
                } else {
                    setTimeout(() => pollStatus(taskId), 500);
                }
            })
            .catch(error => {
                addLog('Error checking status: ' + error.message);
                resetUI();
            });
        }

        function addLog(message) {
            log.innerHTML += message + '<br>';
            log.scrollTop = log.scrollHeight;
        }

        function resetUI() {
            isProcessing = false;
            currentTaskId = null;
            document.body.classList.add('landing');
            dropZone.classList.remove('hidden');
            dropZone.querySelector('p').innerHTML = 'Drag & drop a video file here<br><small>or click to browse</small>';
            reviewPanel.classList.remove('visible');
            document.body.classList.remove('review-active');
            document.getElementById('pipelineSteps').classList.remove('visible');
            result.classList.remove('visible');
            stopPlayback();
            stopPlayAll();
            activeSplitStack = null;
            activeMergeStack = null;
            rightOrder = [];
        }

        // ── Review UI ────────────────────────────────────────────────

        function showReviewUI(taskId, clips, videoDuration) {
            reviewPanel.classList.add('visible');
            document.body.classList.add('review-active');
            currentVideoDuration = videoDuration;
            activeSplitStack = null;
            activeMergeStack = null;

            // Load video for both players
            const videoSrc = `/video/${taskId}`;
            leftVideo.src = videoSrc;
            rightVideo.src = videoSrc;

            // Build clip adjustments (all start in left stack)
            clipAdjustments = clips.map((c, i) => ({
                index: c.index != null ? c.index : i,
                clipNum: String(i + 1),
                start: c.start,
                end: c.end,
                originalStart: c.start,
                originalEnd: c.end,
                text: c.text,
                quality: c.quality || null,
                reason: c.reason || null,
                stack: 'left'
            }));
            rightOrder = [];

            renderStacks();
        }

        function renderStacks() {
            const leftClips = [];
            const rightClips = [];

            // Sync rightOrder with actual right-stack clips
            const rightIndices = new Set();
            clipAdjustments.forEach((clip, i) => {
                if (clip.stack === 'right') rightIndices.add(i);
                else leftClips.push({clip, globalIndex: i});
            });
            // Remove stale entries and add any missing ones
            rightOrder = rightOrder.filter(i => rightIndices.has(i));
            rightIndices.forEach(i => { if (!rightOrder.includes(i)) rightOrder.push(i); });
            // Build rightClips in manual order
            rightOrder.forEach(i => rightClips.push({clip: clipAdjustments[i], globalIndex: i}));

            // Update counts
            leftCount.textContent = leftClips.length;
            rightCount.textContent = rightClips.length;

            // Enable/disable buttons based on right stack
            const hasApproved = rightClips.length > 0;
            confirmBtn.disabled = !hasApproved;
            playAllBtn.disabled = !hasApproved;

            // Update toggle button states
            document.getElementById('splitToggleLeft').classList.toggle('active', activeSplitStack === 'left');
            document.getElementById('splitToggleRight').classList.toggle('active', activeSplitStack === 'right');
            document.getElementById('mergeToggleLeft').classList.toggle('active', activeMergeStack === 'left');
            document.getElementById('mergeToggleRight').classList.toggle('active', activeMergeStack === 'right');

            // Merge mode class on clip lists
            leftClipList.classList.toggle('merge-mode', activeMergeStack === 'left');
            rightClipList.classList.toggle('merge-mode', activeMergeStack === 'right');

            // Render left stack
            leftClipList.innerHTML = '';
            if (leftClips.length === 0) {
                leftClipList.innerHTML = '<div class="stack-empty">All clips moved to Approved</div>';
            } else {
                leftClips.forEach(({clip, globalIndex}, displayIdx) => {
                    leftClipList.appendChild(buildClipCard(clip, globalIndex, currentVideoDuration, 'left', clip.clipNum));
                    // Add merge affordance between cards
                    if (activeMergeStack === 'left' && displayIdx < leftClips.length - 1) {
                        leftClipList.appendChild(buildMergeAffordance(globalIndex, leftClips[displayIdx + 1].globalIndex));
                    }
                });
            }

            // Render right stack
            rightClipList.innerHTML = '';
            if (rightClips.length === 0) {
                rightClipList.innerHTML = '<div class="stack-empty">Move clips here to include in final video</div>';
            } else {
                rightClips.forEach(({clip, globalIndex}, displayIdx) => {
                    rightClipList.appendChild(buildClipCard(clip, globalIndex, currentVideoDuration, 'right', clip.clipNum));
                    if (activeMergeStack === 'right' && displayIdx < rightClips.length - 1) {
                        rightClipList.appendChild(buildMergeAffordance(globalIndex, rightClips[displayIdx + 1].globalIndex));
                    }
                });
            }

            // Render Lucide icons in dynamically created buttons
            if (typeof lucide !== 'undefined') lucide.createIcons();
        }

        function buildClipCard(clip, index, videoDuration, stack, displayNum) {
            const card = document.createElement('div');
            const qualityClass = clip.quality === 'good' ? ' clip-good' : clip.quality === 'bad' ? ' clip-bad' : '';
            card.className = 'clip-card' + qualityClass;
            card.id = `clip-card-${index}`;

            // Drag-and-drop reordering for right stack
            if (stack === 'right') {
                card.draggable = true;
                card.dataset.globalIndex = index;
                card.addEventListener('dragstart', (e) => {
                    card.classList.add('dragging');
                    e.dataTransfer.effectAllowed = 'move';
                    e.dataTransfer.setData('text/plain', String(index));
                });
                card.addEventListener('dragend', () => {
                    card.classList.remove('dragging');
                    clearDragIndicators();
                });
                card.addEventListener('dragover', (e) => {
                    e.preventDefault();
                    e.dataTransfer.dropEffect = 'move';
                    if (card.classList.contains('dragging')) return;
                    clearDragIndicators();
                    const rect = card.getBoundingClientRect();
                    const midY = rect.top + rect.height / 2;
                    if (e.clientY < midY) {
                        card.classList.add('drag-over-top');
                    } else {
                        card.classList.add('drag-over-bottom');
                    }
                });
                card.addEventListener('dragleave', () => {
                    card.classList.remove('drag-over-top', 'drag-over-bottom');
                });
                card.addEventListener('drop', (e) => {
                    e.preventDefault();
                    const dropAbove = card.classList.contains('drag-over-top');
                    clearDragIndicators();
                    const draggedIndex = parseInt(e.dataTransfer.getData('text/plain'));
                    const targetIndex = index;
                    if (draggedIndex === targetIndex) return;

                    const fromPos = rightOrder.indexOf(draggedIndex);
                    let toPos = rightOrder.indexOf(targetIndex);
                    if (fromPos === -1 || toPos === -1) return;

                    rightOrder.splice(fromPos, 1);
                    // Recalculate toPos after removal
                    toPos = rightOrder.indexOf(targetIndex);
                    // Insert before or after target depending on drop half
                    const insertPos = dropAbove ? toPos : toPos + 1;
                    rightOrder.splice(insertPos, 0, draggedIndex);

                    renderStacks();
                    debouncedSaveAdjustments();
                });
            }

            // Quality badge HTML
            let badgeHtml = '';
            if (clip.quality) {
                const cls = clip.quality === 'good' ? 'quality-good' : clip.quality === 'bad' ? 'quality-bad' : 'quality-neutral';
                badgeHtml = `<span class="quality-badge ${cls}" title="${escapeHtml(clip.reason || '')}" onclick="cycleQuality(${index})">${clip.quality}</span>`;
            }

            // Context window
            const ctxStart = Math.max(0, clip.originalStart - CONTEXT_PAD);
            const ctxEnd = Math.min(videoDuration, clip.originalEnd + CONTEXT_PAD);
            const ctxDuration = ctxEnd - ctxStart;

            // Move button depends on stack
            const moveBtn = stack === 'left'
                ? `<button class="btn-sm btn-sm-move" onclick="moveClip(${index}, 'right')">&rarr;</button>`
                : `<button class="btn-sm btn-sm-move-back" onclick="moveClip(${index}, 'left')">&larr;</button>`;

            // In split mode, show word tokens instead of plain text
            const inSplitMode = activeSplitStack === stack;
            let textHtml;
            if (inSplitMode) {
                const words = getWordsForClip(clip);
                if (words.length >= 2) {
                    const tokens = words.map((w, wi) => {
                        const divider = wi > 0
                            ? `<div class="split-divider" onclick="immediateSplit(${index}, ${wi})"></div>`
                            : '';
                        return `${divider}<span class="split-word">${escapeHtml(w.text)}</span>`;
                    }).join('');
                    textHtml = `<div class="split-words">${tokens}</div>`;
                } else {
                    textHtml = `<div class="clip-text">"${escapeHtml(clip.text)}"</div>`;
                }
            } else {
                textHtml = `<div class="clip-text">"${escapeHtml(clip.text)}"</div>`;
            }

            card.innerHTML = `
                <div class="clip-card-header">
                    <span>
                        <span class="clip-number">#${displayNum}</span>
                        ${badgeHtml}
                    </span>
                    <div class="clip-actions">
                        <button class="btn-sm btn-sm-play" id="play-btn-${index}" onclick="togglePlayClip(${index}, '${stack}')"><i data-lucide="play" style="width:12px;height:12px"></i> Play</button>
                        ${moveBtn}
                    </div>
                </div>
                ${textHtml}
                <div class="timeline-container" id="timeline-${index}"
                     data-ctx-start="${ctxStart}" data-ctx-duration="${ctxDuration}" data-stack="${stack}">
                    <div class="timeline-track">
                        <canvas class="timeline-waveform" id="waveform-${index}"></canvas>
                        <div class="timeline-active" id="active-${index}"></div>
                        <div class="timeline-playhead" id="playhead-${index}"></div>
                    </div>
                    <div class="timeline-handle start-handle" id="handle-start-${index}"></div>
                    <div class="timeline-handle end-handle" id="handle-end-${index}"></div>
                </div>
                <div class="time-labels">
                    <span id="label-start-${index}">${formatTime(clip.start)}</span>
                    <span id="label-end-${index}">${formatTime(clip.end)}</span>
                </div>
            `;

            // Position handles and draw waveform after card is in DOM
            requestAnimationFrame(() => {
                positionHandles(index);
                drawWaveform(index);
            });

            // Setup drag listeners on handles and click-to-seek on track
            setTimeout(() => {
                const startHandle = document.getElementById(`handle-start-${index}`);
                const endHandle = document.getElementById(`handle-end-${index}`);
                if (startHandle) setupDrag(startHandle, index, 'start');
                if (endHandle) setupDrag(endHandle, index, 'end');
                setupTrackClick(index, stack);
            }, 0);

            return card;
        }

        function clearDragIndicators() {
            rightClipList.querySelectorAll('.drag-over-top, .drag-over-bottom').forEach(el => {
                el.classList.remove('drag-over-top', 'drag-over-bottom');
            });
        }

        function moveClip(globalIndex, targetStack) {
            clipAdjustments[globalIndex].stack = targetStack;
            if (targetStack === 'right') {
                if (!rightOrder.includes(globalIndex)) rightOrder.push(globalIndex);
            } else {
                rightOrder = rightOrder.filter(i => i !== globalIndex);
            }
            stopPlayback();
            stopPlayAll();
            renderStacks();
            debouncedSaveAdjustments();
        }

        function positionHandles(index) {
            const clip = clipAdjustments[index];
            const timeline = document.getElementById(`timeline-${index}`);
            if (!timeline) return;

            const track = timeline.querySelector('.timeline-track');
            const trackRect = track.getBoundingClientRect();
            const trackWidth = trackRect.width;
            if (trackWidth === 0) {
                requestAnimationFrame(() => positionHandles(index));
                return;
            }

            const ctxStart = parseFloat(timeline.dataset.ctxStart);
            const ctxDuration = parseFloat(timeline.dataset.ctxDuration);

            const startFrac = (clip.start - ctxStart) / ctxDuration;
            const endFrac = (clip.end - ctxStart) / ctxDuration;

            // Active region
            const activeEl = document.getElementById(`active-${index}`);
            if (activeEl) {
                activeEl.style.left = (startFrac * 100) + '%';
                activeEl.style.width = ((endFrac - startFrac) * 100) + '%';
            }

            // Handles
            const startHandle = document.getElementById(`handle-start-${index}`);
            const endHandle = document.getElementById(`handle-end-${index}`);
            if (startHandle) startHandle.style.left = (startFrac * 100) + '%';
            if (endHandle) endHandle.style.left = (endFrac * 100) + '%';

            // Labels
            const isStartAdjusted = Math.abs(clip.start - clip.originalStart) > 0.05;
            const isEndAdjusted = Math.abs(clip.end - clip.originalEnd) > 0.05;

            const labelStart = document.getElementById(`label-start-${index}`);
            const labelEnd = document.getElementById(`label-end-${index}`);
            if (labelStart) {
                labelStart.textContent = formatTime(clip.start);
                labelStart.className = isStartAdjusted ? 'adjusted' : '';
            }
            if (labelEnd) {
                labelEnd.textContent = formatTime(clip.end);
                labelEnd.className = isEndAdjusted ? 'adjusted' : '';
            }
        }

        function setupDrag(handleEl, index, handle) {
            function onStart(e) {
                e.preventDefault();
                const clientX = e.touches ? e.touches[0].clientX : e.clientX;
                const timeline = document.getElementById(`timeline-${index}`);
                const track = timeline.querySelector('.timeline-track');
                const clip = clipAdjustments[index];

                dragState = {
                    index: index,
                    handle: handle,
                    startX: clientX,
                    origTime: handle === 'start' ? clip.start : clip.end,
                    ctxStart: parseFloat(timeline.dataset.ctxStart),
                    ctxDuration: parseFloat(timeline.dataset.ctxDuration),
                    trackWidth: track.getBoundingClientRect().width
                };

                document.addEventListener('mousemove', onMove);
                document.addEventListener('mouseup', onEnd);
                document.addEventListener('touchmove', onMove, {passive: false});
                document.addEventListener('touchend', onEnd);
            }

            function onMove(e) {
                if (!dragState) return;
                e.preventDefault();
                const clientX = e.touches ? e.touches[0].clientX : e.clientX;
                const dx = clientX - dragState.startX;
                const timeDelta = (dx / dragState.trackWidth) * dragState.ctxDuration;
                let newTime = dragState.origTime + timeDelta;

                const clip = clipAdjustments[dragState.index];
                const minDuration = 0.1;

                if (dragState.handle === 'start') {
                    newTime = Math.max(dragState.ctxStart, Math.min(newTime, clip.end - minDuration));
                    clip.start = Math.round(newTime * 100) / 100;
                } else {
                    const ctxEnd = dragState.ctxStart + dragState.ctxDuration;
                    newTime = Math.max(clip.start + minDuration, Math.min(newTime, ctxEnd));
                    clip.end = Math.round(newTime * 100) / 100;
                }

                positionHandles(dragState.index);
            }

            function onEnd() {
                dragState = null;
                document.removeEventListener('mousemove', onMove);
                document.removeEventListener('mouseup', onEnd);
                document.removeEventListener('touchmove', onMove);
                document.removeEventListener('touchend', onEnd);
                debouncedSaveAdjustments();
            }

            handleEl.addEventListener('mousedown', onStart);
            handleEl.addEventListener('touchstart', onStart, {passive: false});
        }

        function drawWaveform(index) {
            if (!waveformData || !waveformData.peaks) return;

            const canvas = document.getElementById(`waveform-${index}`);
            if (!canvas) return;

            const timeline = document.getElementById(`timeline-${index}`);
            const ctxStart = parseFloat(timeline.dataset.ctxStart);
            const ctxDuration = parseFloat(timeline.dataset.ctxDuration);

            const rect = canvas.parentElement.getBoundingClientRect();
            const dpr = window.devicePixelRatio || 1;
            const w = rect.width;
            const h = rect.height;

            canvas.width = w * dpr;
            canvas.height = h * dpr;
            canvas.style.width = w + 'px';
            canvas.style.height = h + 'px';

            const ctx = canvas.getContext('2d');
            ctx.scale(dpr, dpr);

            const pps = waveformData.peaks_per_second;
            const peakStart = Math.floor(ctxStart * pps);
            const peakEnd = Math.ceil((ctxStart + ctxDuration) * pps);
            const peaks = waveformData.peaks.slice(peakStart, peakEnd);

            if (peaks.length === 0) return;

            const barWidth = w / peaks.length;
            const midY = h / 2;

            ctx.fillStyle = '#33333d';

            for (let i = 0; i < peaks.length; i++) {
                const amp = peaks[i];
                const barH = Math.max(1, amp * h * 0.9);
                const x = i * barWidth;
                ctx.fillRect(x, midY - barH / 2, Math.max(barWidth - 0.5, 0.5), barH);
            }
        }

        let isPaused = false;

        function togglePlayClip(index, stack) {
            if (activePlayIndex === index && !isPaused) {
                // Pause: freeze in place, keep playhead visible
                pausePlayback();
            } else if (activePlayIndex === index && isPaused) {
                // Resume from paused position
                resumePlayback();
            } else {
                // Play a new clip from its start
                playClipFromTime(index, stack, clipAdjustments[index].start);
            }
        }

        function playClipFromTime(index, stack, startTime) {
            stopPlayback();
            stopPlayAll();
            const clip = clipAdjustments[index];
            activePlayIndex = index;
            activePlayStack = stack;
            isPaused = false;

            const btn = document.getElementById(`play-btn-${index}`);
            if (btn) { btn.innerHTML = '<i data-lucide="pause" style="width:12px;height:12px"></i> Pause'; lucide.createIcons(); }

            const video = stack === 'left' ? leftVideo : rightVideo;
            video.currentTime = startTime;

            const playhead = document.getElementById(`playhead-${index}`);
            if (playhead) playhead.style.display = 'block';

            const playPromise = video.play();
            if (playPromise) playPromise.catch(() => {});

            function tick() {
                if (activePlayIndex !== index || isPaused) return;
                const t = video.currentTime;

                const timeline = document.getElementById(`timeline-${index}`);
                if (timeline && playhead) {
                    const ctxStart = parseFloat(timeline.dataset.ctxStart);
                    const ctxDuration = parseFloat(timeline.dataset.ctxDuration);
                    const frac = (t - ctxStart) / ctxDuration;
                    playhead.style.left = (Math.max(0, Math.min(1, frac)) * 100) + '%';
                }

                if (t >= clip.end) {
                    stopPlayback();
                    return;
                }
                playbackRAF = requestAnimationFrame(tick);
            }
            playbackRAF = requestAnimationFrame(tick);
        }

        function pausePlayback() {
            if (activePlayIndex < 0) return;
            isPaused = true;
            if (playbackRAF) {
                cancelAnimationFrame(playbackRAF);
                playbackRAF = null;
            }
            const video = activePlayStack === 'left' ? leftVideo : rightVideo;
            video.pause();
            const btn = document.getElementById(`play-btn-${activePlayIndex}`);
            if (btn) { btn.innerHTML = '<i data-lucide="play" style="width:12px;height:12px"></i> Play'; lucide.createIcons(); }
        }

        function resumePlayback() {
            if (activePlayIndex < 0) return;
            isPaused = false;
            const index = activePlayIndex;
            const stack = activePlayStack;
            const clip = clipAdjustments[index];
            const video = stack === 'left' ? leftVideo : rightVideo;

            const btn = document.getElementById(`play-btn-${index}`);
            if (btn) { btn.innerHTML = '<i data-lucide="pause" style="width:12px;height:12px"></i> Pause'; lucide.createIcons(); }

            const playhead = document.getElementById(`playhead-${index}`);
            const playPromise = video.play();
            if (playPromise) playPromise.catch(() => {});

            function tick() {
                if (activePlayIndex !== index || isPaused) return;
                const t = video.currentTime;

                const timeline = document.getElementById(`timeline-${index}`);
                if (timeline && playhead) {
                    const ctxStart = parseFloat(timeline.dataset.ctxStart);
                    const ctxDuration = parseFloat(timeline.dataset.ctxDuration);
                    const frac = (t - ctxStart) / ctxDuration;
                    playhead.style.left = (Math.max(0, Math.min(1, frac)) * 100) + '%';
                }

                if (t >= clip.end) {
                    stopPlayback();
                    return;
                }
                playbackRAF = requestAnimationFrame(tick);
            }
            playbackRAF = requestAnimationFrame(tick);
        }

        function stopPlayback() {
            if (playbackRAF) {
                cancelAnimationFrame(playbackRAF);
                playbackRAF = null;
            }
            if (activePlayIndex >= 0) {
                const playhead = document.getElementById(`playhead-${activePlayIndex}`);
                if (playhead) playhead.style.display = 'none';
                const btn = document.getElementById(`play-btn-${activePlayIndex}`);
                if (btn) { btn.innerHTML = '<i data-lucide="play" style="width:12px;height:12px"></i> Play'; lucide.createIcons(); }
            }
            activePlayIndex = -1;
            activePlayStack = null;
            isPaused = false;
            leftVideo.pause();
            rightVideo.pause();
        }

        function setupTrackClick(index, stack) {
            const timeline = document.getElementById(`timeline-${index}`);
            if (!timeline) return;
            const track = timeline.querySelector('.timeline-track');

            track.style.cursor = 'pointer';
            track.addEventListener('click', (e) => {
                // Don't interfere with handle drags
                if (dragState) return;

                const rect = track.getBoundingClientRect();
                const frac = (e.clientX - rect.left) / rect.width;
                const ctxStart = parseFloat(timeline.dataset.ctxStart);
                const ctxDuration = parseFloat(timeline.dataset.ctxDuration);
                const clickTime = ctxStart + frac * ctxDuration;

                // Clamp to clip boundaries
                const clip = clipAdjustments[index];
                const seekTime = Math.max(clip.start, Math.min(clickTime, clip.end - 0.05));

                playClipFromTime(index, stack, seekTime);
            });
        }

        // ── Play All ─────────────────────────────────────────────────

        playAllBtn.addEventListener('click', () => {
            if (isPlayingAll) {
                stopPlayAll();
                return;
            }
            stopPlayback();

            // Collect right-stack clips in manual order
            playAllQueue = rightOrder.map(i => ({...clipAdjustments[i], globalIndex: i}));

            if (playAllQueue.length === 0) return;

            isPlayingAll = true;
            playAllCurrent = 0;
            playAllBtn.innerHTML = '<i data-lucide="square" style="width:14px;height:14px"></i> Stop'; lucide.createIcons();
            playAllBtn.classList.add('playing');

            // Start first clip
            const first = playAllQueue[0];
            rightVideo.currentTime = first.start;
            showPlayAllPlayhead(first.globalIndex);

            const playPromise = rightVideo.play();
            if (playPromise) playPromise.catch(() => {});

            function tick() {
                if (!isPlayingAll) return;
                const t = rightVideo.currentTime;
                const item = playAllQueue[playAllCurrent];

                // Update playhead on current clip's timeline
                updatePlayAllPlayhead(item.globalIndex, t);

                if (t >= item.end) {
                    hidePlayAllPlayhead(item.globalIndex);
                    playAllCurrent++;

                    if (playAllCurrent >= playAllQueue.length) {
                        stopPlayAll();
                        return;
                    }

                    const next = playAllQueue[playAllCurrent];
                    showPlayAllPlayhead(next.globalIndex);

                    // Seek only if there's a gap; otherwise let it keep playing
                    if (Math.abs(t - next.start) > 0.05) {
                        rightVideo.currentTime = next.start;
                    }
                }
                playAllRAF = requestAnimationFrame(tick);
            }
            playAllRAF = requestAnimationFrame(tick);
        });

        function showPlayAllPlayhead(globalIndex) {
            const playhead = document.getElementById(`playhead-${globalIndex}`);
            if (playhead) playhead.style.display = 'block';
        }

        function hidePlayAllPlayhead(globalIndex) {
            const playhead = document.getElementById(`playhead-${globalIndex}`);
            if (playhead) playhead.style.display = 'none';
        }

        function updatePlayAllPlayhead(globalIndex, currentTime) {
            const timeline = document.getElementById(`timeline-${globalIndex}`);
            const playhead = document.getElementById(`playhead-${globalIndex}`);
            if (timeline && playhead) {
                const ctxStart = parseFloat(timeline.dataset.ctxStart);
                const ctxDuration = parseFloat(timeline.dataset.ctxDuration);
                const frac = (currentTime - ctxStart) / ctxDuration;
                playhead.style.left = (Math.max(0, Math.min(1, frac)) * 100) + '%';
            }
        }

        function stopPlayAll() {
            if (isPlayingAll && playAllQueue.length > 0 && playAllCurrent < playAllQueue.length) {
                hidePlayAllPlayhead(playAllQueue[playAllCurrent].globalIndex);
            }
            isPlayingAll = false;
            playAllQueue = [];
            playAllCurrent = 0;
            if (playAllRAF) {
                cancelAnimationFrame(playAllRAF);
                playAllRAF = null;
            }
            rightVideo.pause();
            playAllBtn.innerHTML = '<i data-lucide="play" style="width:14px;height:14px"></i> Play All'; lucide.createIcons();
            playAllBtn.classList.remove('playing');
        }

        let activeSplitStack = null;  // 'left' | 'right' | null
        let activeMergeStack = null;  // 'left' | 'right' | null

        function getWordsForClip(clip) {
            return segmentsData.filter(s => s.end > clip.start - 0.05 && s.start < clip.end + 0.05);
        }

        function toggleSplitMode(stack) {
            activeMergeStack = null;
            activeSplitStack = activeSplitStack === stack ? null : stack;
            stopPlayback();
            renderStacks();
        }

        function toggleMergeMode(stack) {
            activeSplitStack = null;
            activeMergeStack = activeMergeStack === stack ? null : stack;
            stopPlayback();
            renderStacks();
        }

        function immediateSplit(globalIndex, wordIdx) {
            const clip = clipAdjustments[globalIndex];
            const words = getWordsForClip(clip);

            const leftWords = words.slice(0, wordIdx);
            const rightWords = words.slice(wordIdx);

            if (leftWords.length === 0 || rightWords.length === 0) return;

            const splitTime = (leftWords[leftWords.length - 1].end + rightWords[0].start) / 2;
            const leftText = leftWords.map(w => w.text).join(' ');
            const rightText = rightWords.map(w => w.text).join(' ');

            // Assign sub-numbers: "7" becomes "7a" and "7b"
            const baseNum = clip.clipNum.replace(/[a-z]+$/, '');
            clip.clipNum = baseNum + 'a';

            const newClip = {
                index: clip.index,
                clipNum: baseNum + 'b',
                start: splitTime,
                end: clip.end,
                originalStart: splitTime,
                originalEnd: clip.end,
                text: rightText,
                quality: clip.quality,
                reason: clip.reason,
                stack: clip.stack
            };

            clip.end = splitTime;
            clip.originalEnd = splitTime;
            clip.text = leftText;

            clipAdjustments.splice(globalIndex + 1, 0, newClip);

            // Update rightOrder: indices after insertion point shift +1
            rightOrder = rightOrder.map(i => i > globalIndex ? i + 1 : i);
            // If the split clip was in the right stack, insert the new half after it
            if (clip.stack === 'right') {
                const pos = rightOrder.indexOf(globalIndex);
                if (pos !== -1) rightOrder.splice(pos + 1, 0, globalIndex + 1);
            }

            stopPlayback();
            stopPlayAll();
            renderStacks();
            debouncedSaveAdjustments();
        }

        function buildMergeAffordance(topIndex, bottomIndex) {
            const el = document.createElement('div');
            el.className = 'merge-affordance';
            el.onclick = () => mergeClips(topIndex, bottomIndex);
            el.title = 'Merge these clips';
            el.innerHTML = '<div class="merge-icon"><span>\u2193</span><span>\u2191</span></div>';
            return el;
        }

        function mergeClips(topIndex, bottomIndex) {
            const topClip = clipAdjustments[topIndex];
            const bottomClip = clipAdjustments[bottomIndex];
            if (!topClip || !bottomClip) return;

            // Extend top clip to cover both
            topClip.start = Math.min(topClip.start, bottomClip.start);
            topClip.end = Math.max(topClip.end, bottomClip.end);
            topClip.originalStart = Math.min(topClip.originalStart, bottomClip.originalStart || bottomClip.start);
            topClip.originalEnd = Math.max(topClip.originalEnd, bottomClip.originalEnd || bottomClip.end);
            topClip.text = topClip.text + ' ' + bottomClip.text;

            // If both halves share the same base number (e.g. "7a"+"7b"), restore to "7"
            const topBase = topClip.clipNum.replace(/[a-z]+$/, '');
            const bottomBase = bottomClip.clipNum.replace(/[a-z]+$/, '');
            if (topBase === bottomBase) topClip.clipNum = topBase;

            // Remove the bottom clip
            clipAdjustments.splice(bottomIndex, 1);

            // Update rightOrder: remove bottomIndex, shift indices above it down by 1
            rightOrder = rightOrder.filter(i => i !== bottomIndex).map(i => i > bottomIndex ? i - 1 : i);

            stopPlayback();
            stopPlayAll();
            renderStacks();
            debouncedSaveAdjustments();
        }

        function cycleQuality(index) {
            const clip = clipAdjustments[index];
            const cycle = {good: 'bad', bad: 'neutral', neutral: 'good'};
            clip.quality = cycle[clip.quality] || 'good';
            clip.reason = '';
            renderStacks();
            debouncedSaveAdjustments();
        }

        // ── Confirm / Discard ────────────────────────────────────────

        confirmBtn.addEventListener('click', () => {
            if (!currentTaskId) return;
            confirmBtn.disabled = true;
            discardBtn.disabled = true;
            stopPlayback();
            stopPlayAll();

            const approvedClips = rightOrder.map(i => clipAdjustments[i]);

            const payload = {
                clips: approvedClips.map(c => ({
                    index: c.index,
                    start: c.start,
                    end: c.end,
                    text: c.text,
                    quality: c.quality,
                    reason: c.reason
                })),
                padding: parseFloat(document.getElementById('padding').value)
            };

            confirmBtn.textContent = 'Exporting...';

            fetch(`/confirm/${currentTaskId}`, {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(payload)
            })
            .then(r => r.json())
            .then(data => {
                if (data.error) {
                    alert('Error: ' + data.error);
                    confirmBtn.disabled = false;
                    confirmBtn.textContent = 'Export Stack';
                    discardBtn.disabled = false;
                    return;
                }
                // Poll until export finishes, staying on review UI
                pollExport(data.task_id);
            })
            .catch(err => {
                alert('Error: ' + err.message);
                confirmBtn.disabled = false;
                confirmBtn.textContent = 'Export Stack';
                discardBtn.disabled = false;
            });
        });

        function pollExport(taskId) {
            fetch(`/status/${taskId}`)
            .then(r => r.json())
            .then(data => {
                if (data.status === 'splitting') {
                    confirmBtn.textContent = data.status_text || 'Exporting...';
                    setTimeout(() => pollExport(taskId), 500);
                } else if (data.status === 'done') {
                    showExportToast(data.clip_count, data.output_dir_path);
                    confirmBtn.textContent = 'Export Stack';
                    confirmBtn.disabled = false;
                    discardBtn.disabled = false;
                    showPipelineSteps(data.step_info, 'done');
                } else if (data.status === 'error') {
                    alert('Export failed: ' + (data.error || 'Unknown error'));
                    confirmBtn.textContent = 'Export Stack';
                    confirmBtn.disabled = false;
                    discardBtn.disabled = false;
                } else {
                    setTimeout(() => pollExport(taskId), 500);
                }
            })
            .catch(() => {
                confirmBtn.textContent = 'Export Stack';
                confirmBtn.disabled = false;
                discardBtn.disabled = false;
            });
        }

        function showToast(message) {
            const toast = document.createElement('div');
            toast.className = 'toast';
            toast.textContent = message;
            document.body.appendChild(toast);
            requestAnimationFrame(() => toast.classList.add('visible'));
            setTimeout(() => {
                toast.classList.remove('visible');
                setTimeout(() => toast.remove(), 300);
            }, 3000);
        }

        function showExportToast(clipCount, outputPath) {
            const toast = document.createElement('div');
            toast.className = 'toast export-toast';
            toast.innerHTML = `
                <div class="toast-message">Exported ${clipCount} clips</div>
                <div class="toast-path">${escapeHtml(outputPath || '')}</div>
                <button class="toast-open-btn" onclick="openOutputFolder()">Open Folder</button>
            `;
            document.body.appendChild(toast);
            requestAnimationFrame(() => toast.classList.add('visible'));
            // Auto-dismiss after 8 seconds
            const timer = setTimeout(() => {
                toast.classList.remove('visible');
                setTimeout(() => toast.remove(), 300);
            }, 8000);
            toast._timer = timer;
        }

        function openOutputFolder() {
            if (!currentTaskId) return;
            fetch(`/open-output/${currentTaskId}`, {method: 'POST'}).catch(() => {});
            // Dismiss toast
            const toast = document.querySelector('.export-toast');
            if (toast) {
                clearTimeout(toast._timer);
                toast.classList.remove('visible');
                setTimeout(() => toast.remove(), 300);
            }
        }

        discardBtn.addEventListener('click', () => {
            if (!currentTaskId) return;
            if (!confirm('Discard this session? Temp files will be cleaned up.')) return;
            stopPlayback();
            stopPlayAll();

            fetch(`/discard/${currentTaskId}`, {method: 'POST'})
            .then(r => r.json())
            .then(() => resetUI())
            .catch(() => resetUI());
        });

        // ── Helpers ──────────────────────────────────────────────────

        function formatTime(seconds) {
            const m = Math.floor(seconds / 60);
            const s = (seconds % 60).toFixed(2);
            return m > 0 ? `${m}:${s.padStart(5, '0')}` : `${s}s`;
        }

        function escapeHtml(str) {
            const div = document.createElement('div');
            div.textContent = str;
            return div.innerHTML;
        }

        // ── Debounced auto-save of handle adjustments ────────────────

        let saveTimeout = null;
        function debouncedSaveAdjustments() {
            if (saveTimeout) clearTimeout(saveTimeout);
            saveTimeout = setTimeout(saveAdjustmentsToServer, 500);
        }

        function saveAdjustmentsToServer() {
            if (!currentTaskId || !clipAdjustments.length) return;
            const payload = {
                adjustments: clipAdjustments.map(c => ({
                    index: c.index,
                    clipNum: c.clipNum,
                    start: c.start,
                    end: c.end,
                    originalStart: c.originalStart,
                    originalEnd: c.originalEnd,
                    text: c.text,
                    stack: c.stack,
                    quality: c.quality,
                    reason: c.reason
                })),
                right_order: rightOrder
            };
            fetch(`/save-adjustments/${currentTaskId}`, {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(payload)
            }).catch(() => {}); // best-effort
        }

        // ── Pipeline Steps ────────────────────────────────────────────

        function showPipelineSteps(stepInfo, currentStatus) {
            const panel = document.getElementById('pipelineSteps');
            const list = document.getElementById('pipelineStepsList');
            if (!stepInfo) {
                panel.classList.remove('visible');
                return;
            }

            const t = stepInfo.step_times || {};
            function timeStr(key) { return t[key] != null ? ` — ${t[key]}s` : ''; }

            const steps = [
                {
                    name: 'Extract audio',
                    detail: `Audio extracted from video${timeStr('extract_audio')}`,
                    done: true,
                    rerunStep: null
                },
                {
                    name: 'Transcribe',
                    detail: `${stepInfo.word_count} words (${stepInfo.whisper_mode} mode)${timeStr('transcribe')}`,
                    done: true,
                    rerunStep: 'transcribe'
                },
                {
                    name: 'Detect phrases',
                    detail: `${stepInfo.pre_resegment_count || stepInfo.phrase_count} phrases (threshold=${stepInfo.silence_threshold}s, min=${stepInfo.min_phrase_duration}s)${timeStr('detect_phrases')}`,
                    done: true,
                    rerunStep: 'detect_phrases'
                },
                {
                    name: 'Split merged takes',
                    detail: stepInfo.pre_resegment_count && stepInfo.pre_resegment_count !== stepInfo.phrase_count
                        ? `${stepInfo.pre_resegment_count} → ${stepInfo.phrase_count} phrases${timeStr('resegment')}`
                        : `No merged takes found${timeStr('resegment')}`,
                    done: true,
                    rerunStep: null
                },
                {
                    name: 'Analyze quality',
                    detail: stepInfo.analyze_enabled && stepInfo.quality_counts
                        ? `${stepInfo.quality_counts.good} good, ${stepInfo.quality_counts.bad} bad, ${stepInfo.quality_counts.neutral} neutral${timeStr('analyze')}`
                        : (stepInfo.analyze_enabled ? 'Enabled' : 'Skipped'),
                    done: true,
                    rerunStep: 'analyze'
                },
                {
                    name: 'Export clips',
                    detail: currentStatus === 'done'
                        ? `${stepInfo.clip_count} clips exported (padding=${stepInfo.padding}s)${timeStr('export')}`
                        : 'Pending',
                    done: currentStatus === 'done',
                    rerunStep: currentStatus === 'done' ? 'split' : null
                }
            ];

            list.innerHTML = steps.map(step => {
                const iconClass = step.done ? 'done' : 'pending';
                const iconChar = step.done ? '&#10003;' : '&#9675;';
                const rerunHtml = step.rerunStep
                    ? `<span class="step-rerun" onclick="rerunFrom('${step.rerunStep}')">Rerun</span>`
                    : '';
                return `
                    <div class="pipeline-step">
                        <div class="step-icon ${iconClass}">${iconChar}</div>
                        <div class="step-body">
                            <div class="step-name">${step.name}</div>
                            <div class="step-detail">${step.detail}</div>
                        </div>
                        ${rerunHtml}
                    </div>
                `;
            }).join('');

            panel.classList.add('visible');
        }

        function rerunFrom(step) {
            if (!currentTaskId) return;

            const settings = {
                silence_threshold: parseFloat(document.getElementById('silenceThreshold').value),
                min_phrase_duration: parseFloat(document.getElementById('minPhraseDuration').value),
                padding: parseFloat(document.getElementById('padding').value),
                whisper_mode: document.getElementById('whisperMode').value,
                analyze_takes: document.getElementById('analyzeTakes').checked,
            };

            // Hide review/result/pipeline, show status
            reviewPanel.classList.remove('visible');
            document.body.classList.remove('review-active');
            result.classList.remove('visible');
            document.getElementById('pipelineSteps').classList.remove('visible');
            status.classList.add('visible');
            statusTitle.textContent = 'Rerunning...';
            progressFill.style.width = '20%';
            log.innerHTML = '';
            addLog(`Rerunning from "${step}"...`);
            stopPlayback();
            stopPlayAll();

            isProcessing = true;

            fetch(`/rerun/${currentTaskId}`, {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({from_step: step, settings: settings})
            })
            .then(r => r.json())
            .then(data => {
                if (data.error) {
                    addLog('Error: ' + data.error);
                    resetUI();
                    return;
                }
                pollStatus(data.task_id);
            })
            .catch(err => {
                addLog('Error: ' + err.message);
                resetUI();
            });
        }

        // ── Initialize Lucide icons ──────────────────────────────────
        if (typeof lucide !== 'undefined') lucide.createIcons();

        // ── Page-load session restoration ────────────────────────────

        (function restoreSession() {
            fetch('/sessions/active')
            .then(r => r.json())
            .then(data => {
                if (!data.active) return;

                currentTaskId = data.task_id;

                if (data.status === 'review') {
                    isProcessing = true;
                    document.body.classList.remove('landing');
                    dropZone.classList.add('hidden');
                    waveformData = data.waveform || null;
                    segmentsData = data.segments || [];

                    showReviewUI(data.task_id, data.clips, data.video_duration);
                    showPipelineSteps(data.step_info, 'review');

                    // Restore saved adjustments (may differ in length due to merge/split)
                    if (data.saved_adjustments && data.saved_adjustments.length > 0) {
                        clipAdjustments = data.saved_adjustments.map((c, i) => ({
                            index: c.index,
                            clipNum: c.clipNum || String(i + 1),
                            start: c.start,
                            end: c.end,
                            originalStart: c.originalStart != null ? c.originalStart : c.start,
                            originalEnd: c.originalEnd != null ? c.originalEnd : c.end,
                            text: c.text || '',
                            quality: c.quality || null,
                            reason: c.reason || null,
                            stack: c.stack || 'left'
                        }));
                        if (data.saved_right_order) rightOrder = data.saved_right_order;
                        renderStacks();
                    }

                } else if (data.status === 'done') {
                    // Export already happened — just show landing for a fresh start
                    // (review data is no longer needed)

                } else if (data.status === 'processing' || data.status === 'splitting') {
                    isProcessing = true;
                    document.body.classList.remove('landing');
                    dropZone.classList.add('hidden');
                    status.classList.add('visible');
                    statusTitle.textContent = data.status === 'splitting' ? 'Exporting clips...' : 'Processing...';
                    pollStatus(data.task_id);
                }
            })
            .catch(() => {});
        })();
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/process', methods=['POST'])
def process_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400

    video = request.files['video']
    if video.filename == '':
        return jsonify({'error': 'No video file selected'}), 400

    # Get settings
    silence_threshold = float(request.form.get('silence_threshold', 1.5))
    min_phrase_duration = float(request.form.get('min_phrase_duration', 0.5))
    padding = float(request.form.get('padding', 0.1))
    whisper_mode = request.form.get('whisper_mode', 'api')
    analyze_takes_enabled = request.form.get('analyze_takes', 'false').lower() == 'true'

    # Create output directory named after video
    video_name = Path(video.filename).stem
    output_dir = Path('output') / video_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate task ID first, use session dir instead of temp dir
    task_id = str(uuid.uuid4())
    session_dir = SESSIONS_DIR / task_id
    session_dir.mkdir(parents=True, exist_ok=True)

    # Save uploaded video to session dir
    temp_dir = str(session_dir)
    video_path = session_dir / video.filename
    video.save(video_path)

    processing_status[task_id] = {
        'status': 'processing',
        'status_text': 'Starting...',
        'progress': 0,
        'logs': [],
        'output_dir': str(output_dir),
        'video_path': str(video_path),
        'video_filename': video.filename,
        'temp_dir': temp_dir,
        'padding': padding,
        'created_at': time.time(),
    }

    # Process Phase 1 in background thread
    thread = threading.Thread(
        target=analyze_video_task,
        args=(task_id, video_path, output_dir, silence_threshold,
              min_phrase_duration, whisper_mode, temp_dir,
              analyze_takes_enabled)
    )
    thread.start()

    return jsonify({'task_id': task_id})


def analyze_video_task(task_id, video_path, output_dir, silence_threshold,
                       min_phrase_duration, whisper_mode, temp_dir,
                       analyze_takes_enabled=True):
    """Phase 1: Extract audio, transcribe, detect phrases, optionally analyze."""
    status = processing_status[task_id]

    try:
        step_times = {}

        # Step 1: Extract audio
        status['status_text'] = 'Extracting audio...'
        status['progress'] = 10
        status['logs'].append('Extracting audio from video...')

        t0 = time.time()
        audio_path = Path(temp_dir) / 'audio.mp3'
        extract_audio(video_path, audio_path)
        step_times['extract_audio'] = round(time.time() - t0, 1)
        status['logs'].append(f'Audio extracted successfully ({step_times["extract_audio"]}s)')

        # Generate waveform peaks for review UI
        status['logs'].append('Generating waveform data...')
        waveform = generate_waveform_peaks(audio_path)
        status['waveform'] = waveform
        status['logs'].append(f'Waveform: {len(waveform["peaks"])} peaks over {waveform["duration"]}s')

        # Step 2: Transcribe
        status['status_text'] = 'Transcribing...'
        status['progress'] = 25
        status['logs'].append(f'Transcribing audio using {whisper_mode} mode...')

        t0 = time.time()
        segments = transcribe(audio_path, mode=whisper_mode)
        step_times['transcribe'] = round(time.time() - t0, 1)
        status['logs'].append(f'Found {len(segments)} word segments ({step_times["transcribe"]}s)')

        # Cache segments for potential rerun (avoids re-transcription)
        status['segments'] = [{'text': s.text, 'start': s.start, 'end': s.end} for s in segments]

        # Step 3: Detect phrases
        status['status_text'] = 'Detecting phrases...'
        status['progress'] = 40
        status['logs'].append('Analyzing silence gaps...')

        t0 = time.time()
        phrases = detect_phrases(
            segments,
            silence_threshold=silence_threshold,
            min_phrase_duration=min_phrase_duration
        )
        step_times['detect_phrases'] = round(time.time() - t0, 1)
        status['logs'].append(f'Detected {len(phrases)} phrases ({step_times["detect_phrases"]}s)')

        if not phrases:
            status['status'] = 'done'
            status['status_text'] = 'Done (no phrases found)'
            status['progress'] = 100
            status['clip_count'] = 0
            return

        # Step 3b: Resegment suspiciously long phrases via LLM
        status['status_text'] = 'Checking for merged takes...'
        status['progress'] = 45
        pre_count = len(phrases)
        t0 = time.time()
        phrases = resegment_long_phrases(phrases, segments)
        step_times['resegment'] = round(time.time() - t0, 1)
        if len(phrases) != pre_count:
            status['logs'].append(f'Resegmented: {pre_count} → {len(phrases)} phrases ({step_times["resegment"]}s)')
        else:
            status['logs'].append(f'No merged takes detected ({step_times["resegment"]}s)')

        # Step 4: Analyze takes with GPT (optional)
        analyzed = None
        if analyze_takes_enabled:
            status['status_text'] = 'Analyzing take quality...'
            status['progress'] = 50
            status['logs'].append('Analyzing takes with GPT...')

            t0 = time.time()
            full_transcript = " ".join(seg.text for seg in segments)
            analyzed = analyze_takes(full_transcript, phrases, segments=segments)
            step_times['analyze'] = round(time.time() - t0, 1)

            good_count = sum(1 for t in analyzed if t.quality == TakeQuality.GOOD)
            bad_count = sum(1 for t in analyzed if t.quality == TakeQuality.BAD)
            neutral_count = sum(1 for t in analyzed if t.quality == TakeQuality.NEUTRAL)
            status['logs'].append(f'Analysis complete: {good_count} good, {bad_count} bad, {neutral_count} neutral ({step_times["analyze"]}s)')

        # Get video duration for review UI
        video_duration = get_video_duration(video_path)

        # Build clips array for the review UI (padding applied here so
        # handles show the actual cut points — split uses padding=0)
        padding = status.get('padding', 0.3)
        clips = []
        if analyzed:
            for i, take in enumerate(analyzed):
                clips.append({
                    'index': i,
                    'start': max(0, take.start - padding),
                    'end': min(video_duration, take.end + padding),
                    'text': take.text,
                    'quality': take.quality.value,
                    'reason': take.reason,
                })
        else:
            for i, phrase in enumerate(phrases):
                clips.append({
                    'index': i,
                    'start': max(0, phrase.start - padding),
                    'end': min(video_duration, phrase.end + padding),
                    'text': phrase.text,
                })

        # Build step_info for pipeline steps panel
        quality_counts = None
        if analyzed:
            quality_counts = {
                'good': sum(1 for t in analyzed if t.quality == TakeQuality.GOOD),
                'bad': sum(1 for t in analyzed if t.quality == TakeQuality.BAD),
                'neutral': sum(1 for t in analyzed if t.quality == TakeQuality.NEUTRAL),
            }

        status['step_info'] = {
            'word_count': len(segments),
            'whisper_mode': whisper_mode,
            'phrase_count': len(phrases),
            'pre_resegment_count': pre_count,
            'silence_threshold': silence_threshold,
            'min_phrase_duration': min_phrase_duration,
            'analyze_enabled': analyze_takes_enabled,
            'quality_counts': quality_counts,
            'step_times': step_times,
        }

        # Pause for review
        status['status'] = 'review'
        status['status_text'] = 'Ready for review'
        status['progress'] = 50
        status['clips'] = clips
        status['video_duration'] = video_duration
        status['analyze_enabled'] = analyze_takes_enabled
        status['logs'].append('Ready for clip review — adjust boundaries and confirm.')

        # Persist session to disk so it survives page reloads / server restarts
        save_session_to_disk(task_id)

    except Exception as e:
        status['status'] = 'error'
        status['error'] = str(e)
        status['logs'].append(f'Error: {str(e)}')
        # Clean up on error
        delete_session_from_disk(task_id)


def split_video_task(task_id):
    """Phase 2: Export approved clips as individual video files."""
    status = processing_status[task_id]

    video_path = Path(status['video_path'])
    output_dir = Path(status['output_dir'])
    padding = status.get('padding', 0.1)
    adjusted_clips = status['adjusted_clips']

    try:
        status['status'] = 'splitting'
        status['status_text'] = 'Exporting clips...'
        status['logs'].append('Exporting approved clips...')

        t0_export = time.time()

        manifest = {
            'source': video_path.name,
            'clips': []
        }

        exported_files = []
        for i, adj in enumerate(adjusted_clips):
            progress = 55 + int(((i + 1) / len(adjusted_clips)) * 40)
            status['progress'] = progress
            status['status_text'] = f'Exporting clip {i + 1}/{len(adjusted_clips)}...'

            # Generate filename from clip text
            text = adj.get('text', 'untitled')
            safe_text = re.sub(r'[^a-z0-9]+', '_', text.lower()).strip('_')
            if len(safe_text) > 40:
                safe_text = safe_text[:40].rstrip('_')
            safe_text = safe_text or 'untitled'

            quality_prefix = ''
            if adj.get('quality') in ('good', 'bad'):
                quality_prefix = f'{adj["quality"]}_'

            filename = f'{i + 1:03d}_{quality_prefix}{safe_text}.mp4'
            clip_path = output_dir / filename
            split_video(video_path, clip_path, adj['start'], adj['end'], padding=padding)
            exported_files.append(filename)

            clip_info = {
                'file': filename,
                'start': adj['start'],
                'end': adj['end'],
                'text': adj.get('text', '')
            }
            if adj.get('quality'):
                clip_info['quality'] = adj['quality']
                clip_info['quality_reason'] = adj.get('reason')

            manifest['clips'].append(clip_info)

            quality_str = f' [{adj["quality"]}]' if adj.get('quality') else ''
            status['logs'].append(f'Exported clip {i + 1}: {filename}{quality_str}')

        # Write manifest
        manifest_path = output_dir / 'manifest.json'
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)

        export_time = round(time.time() - t0_export, 1)

        status['status'] = 'done'
        status['status_text'] = 'Export complete!'
        status['progress'] = 100
        status['clip_count'] = len(adjusted_clips)
        status['output_dir_name'] = output_dir.name
        status['output_dir_path'] = str(output_dir.resolve())
        status['exported_files'] = exported_files
        status['logs'].append(f'Exported {len(adjusted_clips)} clips to {output_dir.name}/ ({export_time}s)')

        # Augment step_info with export data
        step_info = status.get('step_info', {})
        step_info['padding'] = padding
        step_info['clip_count'] = len(adjusted_clips)
        step_times = step_info.get('step_times', {})
        step_times['export'] = export_time
        step_info['step_times'] = step_times
        status['step_info'] = step_info

        # Save session so done state persists
        save_session_to_disk(task_id)

    except Exception as e:
        status['status'] = 'error'
        status['error'] = str(e)
        status['logs'].append(f'Error: {str(e)}')


def rerun_pipeline_task(task_id, from_step, settings):
    """Rerun pipeline from a given step using cached data."""
    status = processing_status[task_id]

    try:
        status['status'] = 'processing'
        status['progress'] = 20
        status['logs'] = ['Rerunning pipeline...']

        video_path = status['video_path']
        temp_dir = status['temp_dir']
        audio_path = Path(temp_dir) / 'audio.mp3'

        silence_threshold = settings.get('silence_threshold', 1.5)
        min_phrase_duration = settings.get('min_phrase_duration', 0.5)
        whisper_mode = settings.get('whisper_mode', 'api')
        analyze_takes_enabled = settings.get('analyze_takes', True)

        # Preserve existing step_times from the original run
        step_times = status.get('step_info', {}).get('step_times', {})

        if from_step == 'transcribe':
            # Re-transcribe from cached audio
            status['status_text'] = 'Re-transcribing...'
            status['progress'] = 25
            status['logs'].append(f'Re-transcribing audio using {whisper_mode} mode...')

            t0 = time.time()
            segments = transcribe(audio_path, mode=whisper_mode)
            step_times['transcribe'] = round(time.time() - t0, 1)
            status['logs'].append(f'Found {len(segments)} word segments ({step_times["transcribe"]}s)')
            status['segments'] = [{'text': s.text, 'start': s.start, 'end': s.end} for s in segments]
        else:
            # Reconstruct segments from cached data
            cached = status.get('segments', [])
            segments = [TranscriptSegment(text=s['text'], start=s['start'], end=s['end']) for s in cached]
            status['logs'].append(f'Using cached transcription ({len(segments)} words)')

        # Detect phrases
        status['status_text'] = 'Re-detecting phrases...'
        status['progress'] = 40
        status['logs'].append(f'Detecting phrases (threshold={silence_threshold}s, min={min_phrase_duration}s)...')

        t0 = time.time()
        phrases = detect_phrases(
            segments,
            silence_threshold=silence_threshold,
            min_phrase_duration=min_phrase_duration
        )
        step_times['detect_phrases'] = round(time.time() - t0, 1)
        status['logs'].append(f'Detected {len(phrases)} phrases ({step_times["detect_phrases"]}s)')

        if not phrases:
            status['status'] = 'review'
            status['status_text'] = 'Ready for review (no phrases found)'
            status['progress'] = 50
            status['clips'] = []
            status['step_info'] = {
                'word_count': len(segments),
                'whisper_mode': whisper_mode,
                'phrase_count': 0,
                'silence_threshold': silence_threshold,
                'min_phrase_duration': min_phrase_duration,
                'analyze_enabled': analyze_takes_enabled,
                'quality_counts': None,
                'step_times': step_times,
            }
            save_session_to_disk(task_id)
            return

        # Resegment suspiciously long phrases via LLM
        status['status_text'] = 'Checking for merged takes...'
        status['progress'] = 45
        pre_count = len(phrases)
        t0 = time.time()
        phrases = resegment_long_phrases(phrases, segments)
        step_times['resegment'] = round(time.time() - t0, 1)
        if len(phrases) != pre_count:
            status['logs'].append(f'Resegmented: {pre_count} → {len(phrases)} phrases ({step_times["resegment"]}s)')
        else:
            status['logs'].append(f'No merged takes detected ({step_times["resegment"]}s)')

        # Analyze takes (optional)
        analyzed = None
        if analyze_takes_enabled:
            status['status_text'] = 'Re-analyzing take quality...'
            status['progress'] = 50
            status['logs'].append('Analyzing takes with GPT...')

            t0 = time.time()
            full_transcript = " ".join(seg.text for seg in segments)
            analyzed = analyze_takes(full_transcript, phrases, segments=segments)
            step_times['analyze'] = round(time.time() - t0, 1)

            good_count = sum(1 for t in analyzed if t.quality == TakeQuality.GOOD)
            bad_count = sum(1 for t in analyzed if t.quality == TakeQuality.BAD)
            neutral_count = sum(1 for t in analyzed if t.quality == TakeQuality.NEUTRAL)
            status['logs'].append(f'Analysis complete: {good_count} good, {bad_count} bad, {neutral_count} neutral ({step_times["analyze"]}s)')

        # Get video duration
        video_duration = get_video_duration(video_path)

        # Build clips array (padding applied here so handles show actual cut points)
        padding = settings.get('padding', status.get('padding', 0.3))
        clips = []
        if analyzed:
            for i, take in enumerate(analyzed):
                clips.append({
                    'index': i,
                    'start': max(0, take.start - padding),
                    'end': min(video_duration, take.end + padding),
                    'text': take.text,
                    'quality': take.quality.value,
                    'reason': take.reason,
                })
        else:
            for i, phrase in enumerate(phrases):
                clips.append({
                    'index': i,
                    'start': max(0, phrase.start - padding),
                    'end': min(video_duration, phrase.end + padding),
                    'text': phrase.text,
                })

        # Build step_info
        quality_counts = None
        if analyzed:
            quality_counts = {
                'good': sum(1 for t in analyzed if t.quality == TakeQuality.GOOD),
                'bad': sum(1 for t in analyzed if t.quality == TakeQuality.BAD),
                'neutral': sum(1 for t in analyzed if t.quality == TakeQuality.NEUTRAL),
            }

        status['step_info'] = {
            'word_count': len(segments),
            'whisper_mode': whisper_mode,
            'phrase_count': len(phrases),
            'pre_resegment_count': pre_count,
            'silence_threshold': silence_threshold,
            'min_phrase_duration': min_phrase_duration,
            'analyze_enabled': analyze_takes_enabled,
            'quality_counts': quality_counts,
            'step_times': step_times,
        }

        # Return to review
        status['status'] = 'review'
        status['status_text'] = 'Ready for review'
        status['progress'] = 50
        status['clips'] = clips
        status['video_duration'] = video_duration
        status['analyze_enabled'] = analyze_takes_enabled
        # Clear old adjustments since clips changed
        status.pop('saved_adjustments', None)
        status.pop('adjusted_clips', None)
        status['logs'].append('Ready for clip review — adjust boundaries and confirm.')

        save_session_to_disk(task_id)

    except Exception as e:
        status['status'] = 'error'
        status['error'] = str(e)
        status['logs'].append(f'Error: {str(e)}')


@app.route('/rerun/<task_id>', methods=['POST'])
def rerun_step(task_id):
    """Rerun pipeline from a specific step."""
    if task_id not in processing_status:
        return jsonify({'error': 'Task not found'}), 404

    status = processing_status[task_id]
    if status.get('status') not in ('review', 'done'):
        return jsonify({'error': 'Task must be in review or done state'}), 400

    data = request.get_json()
    if not data or 'from_step' not in data:
        return jsonify({'error': 'Missing from_step'}), 400

    from_step = data['from_step']
    settings = data.get('settings', {})

    if from_step == 'split':
        # Update padding and re-assemble using existing adjusted_clips or current clips
        if 'padding' in settings:
            status['padding'] = settings['padding']
        # Use current clips as adjusted_clips if none saved
        if 'adjusted_clips' not in status:
            status['adjusted_clips'] = [
                {'index': c['index'], 'start': c['start'], 'end': c['end'],
                 'text': c.get('text', ''), 'quality': c.get('quality'),
                 'reason': c.get('reason')}
                for c in status.get('clips', [])
            ]
        status['logs'] = []
        thread = threading.Thread(target=split_video_task, args=(task_id,))
        thread.start()
    elif from_step in ('transcribe', 'detect_phrases', 'analyze'):
        thread = threading.Thread(
            target=rerun_pipeline_task,
            args=(task_id, from_step, settings)
        )
        thread.start()
    else:
        return jsonify({'error': f'Unknown step: {from_step}'}), 400

    return jsonify({'task_id': task_id})


@app.route('/video/<task_id>')
def serve_video(task_id):
    """Serve the uploaded video for browser playback (supports Range requests)."""
    if task_id not in processing_status:
        return jsonify({'error': 'Task not found'}), 404

    video_path = processing_status[task_id].get('video_path')
    if not video_path or not Path(video_path).exists():
        return jsonify({'error': 'Video file not found'}), 404

    return send_file(video_path, conditional=True)


@app.route('/confirm/<task_id>', methods=['POST'])
def confirm_split(task_id):
    """Receive adjusted timestamps and trigger Phase 2 (splitting)."""
    if task_id not in processing_status:
        return jsonify({'error': 'Task not found'}), 404

    status = processing_status[task_id]
    if status.get('status') not in ('review', 'done'):
        return jsonify({'error': 'Task is not in review status'}), 400

    data = request.get_json()
    if not data or 'clips' not in data:
        return jsonify({'error': 'Missing clips data'}), 400

    # Store adjusted clip timestamps
    status['adjusted_clips'] = data['clips']

    # Accept padding from client if provided
    if 'padding' in data:
        status['padding'] = data['padding']

    # Launch Phase 2 in background
    thread = threading.Thread(target=split_video_task, args=(task_id,))
    thread.start()

    return jsonify({'task_id': task_id})


@app.route('/open-output/<task_id>', methods=['POST'])
def open_output(task_id):
    """Open the output folder in the OS file manager."""
    if task_id not in processing_status:
        return jsonify({'error': 'Task not found'}), 404
    output_dir = processing_status[task_id].get('output_dir')
    if not output_dir or not Path(output_dir).exists():
        return jsonify({'error': 'Output folder not found'}), 404
    import subprocess as _sp
    import sys as _sys
    folder = str(Path(output_dir).resolve())
    if _sys.platform == 'darwin':
        _sp.Popen(['open', folder])
    elif _sys.platform == 'win32':
        _sp.Popen(['explorer', folder])
    else:
        _sp.Popen(['xdg-open', folder])
    return jsonify({'ok': True, 'path': folder})


@app.route('/discard/<task_id>', methods=['POST'])
def discard_task(task_id):
    """Abandon review and clean up temp files."""
    if task_id not in processing_status:
        return jsonify({'error': 'Task not found'}), 404

    delete_session_from_disk(task_id)
    del processing_status[task_id]
    return jsonify({'ok': True})


@app.route('/save-adjustments/<task_id>', methods=['POST'])
def save_adjustments(task_id):
    """Save handle adjustment positions to session."""
    if task_id not in processing_status:
        return jsonify({'error': 'Task not found'}), 404

    status = processing_status[task_id]
    if status.get('status') not in ('review', 'done'):
        return jsonify({'error': 'Task is not in review status'}), 400

    data = request.get_json()
    if not data or 'adjustments' not in data:
        return jsonify({'error': 'Missing adjustments data'}), 400

    status['saved_adjustments'] = data['adjustments']
    if 'right_order' in data:
        status['saved_right_order'] = data['right_order']
    save_session_to_disk(task_id)
    return jsonify({'ok': True})


@app.route('/sessions/active')
def get_active_session():
    """Return the most recent active session for page-load restoration."""
    best_id = None
    best_time = 0
    for task_id, status in processing_status.items():
        if status.get('status') in ('review', 'done', 'processing', 'splitting'):
            created = status.get('created_at', 0)
            if created > best_time:
                best_time = created
                best_id = task_id

    if not best_id:
        return jsonify({'active': False})

    status = processing_status[best_id]
    resp = {
        'active': True,
        'task_id': best_id,
        'status': status['status'],
        'video_filename': status.get('video_filename', ''),
        'step_info': status.get('step_info'),
    }

    if status['status'] == 'review':
        resp['clips'] = status.get('clips', [])
        resp['video_duration'] = status.get('video_duration', 0)
        resp['waveform'] = status.get('waveform')
        resp['saved_adjustments'] = status.get('saved_adjustments')
        resp['saved_right_order'] = status.get('saved_right_order')
        resp['segments'] = status.get('segments', [])

    return jsonify(resp)


@app.route('/status/<task_id>')
def get_status(task_id):
    if task_id not in processing_status:
        return jsonify({'error': 'Task not found'}), 404

    status = processing_status[task_id]

    # Build response, stripping internal-only keys
    resp = {}
    internal_keys = {'video_path', 'temp_dir', 'created_at', 'padding',
                     'adjusted_clips', 'analyze_enabled', 'waveform',
                     'video_filename', 'saved_adjustments', 'saved_right_order', 'segments'}
    for key, val in status.items():
        if key not in internal_keys:
            resp[key] = val

    # Include waveform and segments only in the review response
    if status.get('status') == 'review':
        if 'waveform' in status:
            resp['waveform'] = status['waveform']
        if 'segments' in status:
            resp['segments'] = status['segments']

    return jsonify(resp)


# ── Stale session cleanup ────────────────────────────────────────

def cleanup_stale_sessions():
    """Periodically clean up sessions stuck in 'review' or 'done' for over STALE_SESSION_HOURS."""
    while True:
        time.sleep(300)  # Check every 5 minutes
        now = time.time()
        stale_ids = []
        for task_id, status in list(processing_status.items()):
            if status.get('status') in ('review', 'done'):
                created = status.get('created_at', now)
                if now - created > STALE_SESSION_HOURS * 3600:
                    stale_ids.append(task_id)

        for task_id in stale_ids:
            if task_id in processing_status:
                delete_session_from_disk(task_id)
                del processing_status[task_id]


_cleanup_thread = threading.Thread(target=cleanup_stale_sessions, daemon=True)
_cleanup_thread.start()


if __name__ == '__main__':
    print("Starting Take Splitter web UI...")
    print("Open http://localhost:5001 in your browser")
    app.run(debug=True, port=5001)
