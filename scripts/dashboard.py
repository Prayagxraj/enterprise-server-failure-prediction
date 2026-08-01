#!/usr/bin/env python3
"""Interactive Streamlit dashboard for server failure prediction."""

from __future__ import annotations

import sys
import textwrap
import warnings
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)

from src.data.loader import DataLoader
from src.evaluation.metrics import DowntimeEvaluator
from src.evaluation.splits import split_by_clients
from src.pipeline import ServerFailurePipeline

MODEL_DIR = ROOT / "models" / "saved"
RISK_COLORS = {
    "low": "#22c55e",
    "medium": "#eab308",
    "high": "#f97316",
    "critical": "#ef4444",
}

# ── Design tokens ─────────────────────────────────────────────────────────────
ACCENT = "#6D5DF5"
ACCENT_2 = "#9B7DFB"
ACCENT_3 = "#06b6d4"
SURFACE = "rgba(30, 41, 59, 0.55)"
BORDER = "rgba(109, 93, 245, 0.22)"

# Consistent inline SVG icons (20×20, stroke-based)
_ICONS = {
    "fleet": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>',
    "search": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
    "server": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="2" width="20" height="8" rx="2"/><rect x="2" y="14" width="20" height="8" rx="2"/><line x1="6" y1="6" x2="6.01" y2="6"/><line x1="6" y1="18" x2="6.01" y2="18"/></svg>',
    "performance": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>',
    "servers": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="2" width="20" height="8" rx="2"/><rect x="2" y="14" width="20" height="8" rx="2"/></svg>',
    "failure": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>',
    "risk": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "downtime": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>',
    "target": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "precision": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
    "recall": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.55a11 11 0 0 1 14.08 0"/><path d="M1.42 9a16 16 0 0 1 21.16 0"/><path d="M8.53 16.11a6 6 0 0 1 6.95 0"/><line x1="12" y1="20" x2="12.01" y2="20"/></svg>',
    "chart": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "bolt": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
}

PLOTLY_TEMPLATE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15, 23, 42, 0.35)",
    font=dict(family="Inter, sans-serif", color="#94a3b8", size=12),
    title_font=dict(size=15, color="#f1f5f9"),
    margin=dict(t=48, b=36, l=48, r=24),
    xaxis=dict(
        gridcolor="rgba(148, 163, 184, 0.08)",
        linecolor="rgba(148, 163, 184, 0.15)",
        zerolinecolor="rgba(148, 163, 184, 0.08)",
    ),
    yaxis=dict(
        gridcolor="rgba(148, 163, 184, 0.08)",
        linecolor="rgba(148, 163, 184, 0.15)",
        zerolinecolor="rgba(148, 163, 184, 0.08)",
    ),
    legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0),
    hoverlabel=dict(bgcolor="#1e293b", font_color="#f8fafc", bordercolor=BORDER),
)

PREMIUM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

@keyframes pulse-dot {
    0%, 100% { opacity: 1; transform: scale(1); box-shadow: 0 0 0 0 currentColor; }
    50%       { opacity: 0.7; transform: scale(0.88); box-shadow: 0 0 0 4px transparent; }
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* ── App shell ── */
.stApp {
    background: radial-gradient(ellipse 80% 50% at 50% -10%, rgba(109,93,245,0.12) 0%, transparent 55%),
                radial-gradient(ellipse 60% 40% at 100% 0%, rgba(155,125,251,0.07) 0%, transparent 50%),
                #0b0f19;
}

header[data-testid="stHeader"] { background: transparent; }

.block-container {
    padding-top: 1.5rem;
    max-width: 1400px;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0c1018 0%, #121828 100%);
    border-right: 1px solid rgba(109, 93, 245, 0.14);
}
[data-testid="stSidebar"] .block-container { padding-top: 1.75rem; }
[data-testid="stSidebar"] h5, [data-testid="stSidebar"] h6 {
    color: #94a3b8 !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.07em;
}
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stCheckbox label {
    color: #cbd5e1 !important;
    font-size: 0.85rem !important;
}
.sidebar-brand {
    padding: 0.9rem 1rem;
    margin-bottom: 1.25rem;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(109,93,245,0.2) 0%, rgba(155,125,251,0.1) 100%);
    border: 1px solid rgba(109, 93, 245, 0.28);
}
.sidebar-brand-title {
    font-size: 1rem;
    font-weight: 700;
    color: #f1f5f9;
    letter-spacing: -0.02em;
}
.sidebar-brand-sub {
    font-size: 0.72rem;
    color: #94a3b8;
    margin-top: 0.25rem;
}

/* ── Hero ── */
.hero {
    position: relative;
    overflow: hidden;
    padding: 2rem 2.25rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    background: linear-gradient(135deg, #6D5DF5 0%, #9B7DFB 100%);
    border: 1px solid rgba(255,255,255,0.14);
    box-shadow: 0 24px 64px rgba(109, 93, 245, 0.28), inset 0 1px 0 rgba(255,255,255,0.12);
}
.hero::before {
    content: '';
    position: absolute;
    top: -60%; right: -15%;
    width: 55%; height: 220%;
    background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 65%);
    pointer-events: none;
}
.hero-title {
    position: relative;
    color: #fff;
    font-size: 2.625rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.04em;
    line-height: 1.1;
}
.hero-tagline {
    position: relative;
    color: rgba(255, 255, 255, 0.85);
    font-size: 1rem;
    margin: 0.6rem 0 0 0;
    font-weight: 400;
}
.hero-badges {
    position: relative;
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
    margin-top: 1.15rem;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.2);
    color: rgba(255,255,255,0.92);
    backdrop-filter: blur(8px);
}
.status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
    animation: pulse-dot 2s ease-in-out infinite;
}
.status-dot.amber {
    background: #fbbf24;
    color: rgba(251, 191, 36, 0.5);
    box-shadow: 0 0 6px rgba(251, 191, 36, 0.7);
}
.status-dot.green {
    background: #4ade80;
    color: rgba(74, 222, 128, 0.5);
    box-shadow: 0 0 6px rgba(74, 222, 128, 0.7);
}

/* ── Section headers ── */
.section-header {
    margin: 0.5rem 0 1.5rem 0;
}
.section-title {
    font-size: 1.35rem;
    font-weight: 700;
    color: #f1f5f9;
    letter-spacing: -0.02em;
    margin: 0;
    padding-bottom: 0.55rem;
    border-bottom: 2px solid transparent;
    border-image: linear-gradient(90deg, #6D5DF5 0%, rgba(109,93,245,0.4) 60%, transparent 100%) 1;
}
.section-subtitle {
    font-size: 0.85rem;
    color: #64748b;
    margin: 0.5rem 0 0 0;
}

/* ── KPI cards ── */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-bottom: 1.25rem;
}
@media (max-width: 900px) {
    .kpi-grid { grid-template-columns: repeat(2, 1fr); }
}
.kpi-grid.five-col { grid-template-columns: repeat(5, 1fr); }
@media (max-width: 1100px) {
    .kpi-grid.five-col { grid-template-columns: repeat(3, 1fr); }
}
.kpi-card {
    background: rgba(18, 24, 38, 0.85);
    border: 1px solid rgba(109, 93, 245, 0.14);
    border-radius: 14px;
    padding: 1.15rem 1.3rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.16);
    transition: border-color 0.22s ease, transform 0.22s ease, box-shadow 0.22s ease;
}
.kpi-card:hover {
    border-color: rgba(109, 93, 245, 0.45);
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(109, 93, 245, 0.14);
}
.kpi-top {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    margin-bottom: 0.55rem;
}
.kpi-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #64748b;
}
.kpi-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 32px;
    height: 32px;
    border-radius: 8px;
    background: rgba(109, 93, 245, 0.12);
    color: #9B7DFB;
    flex-shrink: 0;
}
.kpi-icon svg { display: block; }
.kpi-value {
    font-size: 1.85rem;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: -0.03em;
    line-height: 1.1;
}
.kpi-delta {
    font-size: 0.75rem;
    margin-top: 0.45rem;
    font-weight: 500;
}
.kpi-delta.positive { color: #4ade80; }
.kpi-delta.negative { color: #f87171; }
.kpi-delta.neutral  { color: #94a3b8; }

/* ── Chart panels ── */
.chart-panel-caption {
    font-size: 0.78rem;
    color: #64748b;
    margin: -0.25rem 0 1rem 0;
    padding: 0.65rem 1rem;
    background: rgba(18, 24, 38, 0.7);
    border-radius: 8px;
    border-left: 3px solid #6D5DF5;
}

/* ── Filter panel (bordered container) ── */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(18, 24, 38, 0.75) !important;
    border-color: rgba(109, 93, 245, 0.14) !important;
    border-radius: 12px !important;
}

/* ── Feature cards ── */
.feature-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 1rem;
    margin-top: 1.5rem;
}
@media (max-width: 768px) {
    .feature-grid { grid-template-columns: 1fr; }
}
.feature-card {
    padding: 1.35rem 1.4rem;
    border-radius: 14px;
    background: rgba(18, 24, 38, 0.85);
    border: 1px solid rgba(109, 93, 245, 0.14);
    transition: border-color 0.22s ease, transform 0.22s ease, box-shadow 0.22s ease;
}
.feature-card:hover {
    border-color: rgba(109, 93, 245, 0.5);
    transform: translateY(-2px);
    box-shadow: 0 10px 36px rgba(109, 93, 245, 0.16);
}
.feature-card-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 40px;
    height: 40px;
    border-radius: 10px;
    background: rgba(109, 93, 245, 0.14);
    color: #9B7DFB;
    margin-bottom: 0.85rem;
}
.feature-card-icon svg { display: block; }
.feature-card-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: #e2e8f0;
    margin: 0 0 0.4rem 0;
}
.feature-card-desc {
    font-size: 0.82rem;
    color: #64748b;
    margin: 0;
    line-height: 1.55;
}

/* ── Risk badge ── */
.risk-badge {
    display: inline-block;
    padding: 0.35rem 0.85rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.risk-low      { background: rgba(34,197,94,0.15);  color: #4ade80; border: 1px solid rgba(34,197,94,0.3); }
.risk-medium   { background: rgba(234,179,8,0.15);  color: #facc15; border: 1px solid rgba(234,179,8,0.3); }
.risk-high     { background: rgba(249,115,22,0.15); color: #fb923c; border: 1px solid rgba(249,115,22,0.3); }
.risk-critical { background: rgba(239,68,68,0.15);  color: #f87171; border: 1px solid rgba(239,68,68,0.3); }

/* ── Detail stat box ── */
.stat-box {
    background: rgba(18, 24, 38, 0.75);
    border: 1px solid rgba(109, 93, 245, 0.14);
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
}
.stat-box-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748b;
}
.stat-box-value {
    font-size: 1.1rem;
    font-weight: 600;
    color: #f1f5f9;
    margin-top: 0.25rem;
}

/* ── Streamlit overrides ── */
[data-testid="stMetric"] {
    background: rgba(18, 24, 38, 0.85);
    border: 1px solid rgba(109, 93, 245, 0.14);
    border-radius: 12px;
    padding: 0.85rem 1rem;
}
[data-testid="stMetricLabel"] { color: #64748b !important; font-size: 0.75rem !important; font-weight: 600 !important; }
[data-testid="stMetricValue"] { color: #ffffff !important; font-weight: 700 !important; }

.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: transparent;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
}
.stTabs [data-baseweb="tab"] {
    background: rgba(18, 24, 38, 0.6);
    border-radius: 10px 10px 0 0;
    border: 1px solid transparent;
    color: #94a3b8;
    font-weight: 500;
    font-size: 0.85rem;
    padding: 0.6rem 1.1rem;
}
.stTabs [aria-selected="true"] {
    background: rgba(109, 93, 245, 0.16) !important;
    border-color: rgba(109, 93, 245, 0.35) !important;
    color: #e0e7ff !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid rgba(109, 93, 245, 0.12);
    border-radius: 12px;
    overflow: hidden;
}

.stDownloadButton button {
    background: linear-gradient(135deg, #6D5DF5, #9B7DFB) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

div[data-testid="stExpander"] {
    border: 1px solid rgba(109, 93, 245, 0.12);
    border-radius: 12px;
    background: rgba(18, 24, 38, 0.5);
}

[data-testid="stSidebar"] .stButton > button[kind="primary"],
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6D5DF5 0%, #9B7DFB 100%) !important;
    border: none !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 16px rgba(109, 93, 245, 0.38) !important;
    transition: box-shadow 0.2s ease, transform 0.2s ease !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover,
.stButton > button[kind="primary"]:hover {
    box-shadow: 0 6px 22px rgba(109, 93, 245, 0.5) !important;
    transform: translateY(-1px) !important;
}
.stButton > button[kind="secondary"],
[data-testid="stSidebar"] .stButton > button:not([kind="primary"]) {
    border-radius: 10px !important;
    border-color: rgba(109, 93, 245, 0.3) !important;
    background: rgba(18, 24, 38, 0.6) !important;
    color: #cbd5e1 !important;
}

hr { border-color: rgba(148, 163, 184, 0.12) !important; }
</style>
"""


def inject_styles() -> None:
    st.html(PREMIUM_CSS)


def render_html(html: str, *, sidebar: bool = False) -> None:
    """Render raw HTML without Markdown interpreting indented lines as code blocks."""
    cleaned = textwrap.dedent(html).strip()
    target = st.sidebar if sidebar else st
    target.html(cleaned)


def style_plotly(fig: go.Figure, height: int = 350) -> go.Figure:
    fig.update_layout(**PLOTLY_TEMPLATE, height=height)
    return fig


def render_hero(*, ready: bool = False, n_servers: int = 0, n_clients: int = 0) -> None:
    if ready:
        status_badge = (
            '<span class="hero-badge">'
            '<span class="status-dot green"></span>'
            'Pipeline Active'
            '</span>'
        )
        stats_badges = (
            f'<span class="hero-badge">{n_servers:,} servers monitored</span>'
            f'<span class="hero-badge">{n_clients} clients</span>'
            f'<span class="hero-badge">&lt; 5s inference</span>'
        )
    else:
        status_badge = (
            '<span class="hero-badge">'
            '<span class="status-dot amber"></span>'
            'Awaiting Training'
            '</span>'
        )
        stats_badges = ""

    # Single self-contained HTML block — use st.html to avoid Markdown code-block escaping
    render_html(f"""
        <div class="hero">
            <h1 class="hero-title">Sonar</h1>
            <p class="hero-tagline">Global data center monitoring · ML-powered failure forecasting</p>
            <div class="hero-badges">
                {status_badge}
                {stats_badges}
            </div>
        </div>
    """)


def section_header(title: str, subtitle: str = "") -> None:
    sub = f'<p class="section-subtitle">{subtitle}</p>' if subtitle else ""
    render_html(f"""
        <div class="section-header">
            <h2 class="section-title">{title}</h2>
            {sub}
        </div>
    """)


def kpi_card(label: str, value: str, icon_key: str = "", delta: str = "", delta_kind: str = "neutral") -> str:
    icon_html = f'<span class="kpi-icon">{_ICONS[icon_key]}</span>' if icon_key in _ICONS else ""
    delta_html = f'<div class="kpi-delta {delta_kind}">{delta}</div>' if delta else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-top"><span class="kpi-label">{label}</span>{icon_html}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{delta_html}'
        f'</div>'
    )


def feature_card_html(title: str, desc: str, icon_key: str) -> str:
    icon = _ICONS.get(icon_key, "")
    return (
        f'<div class="feature-card">'
        f'<div class="feature-card-icon">{icon}</div>'
        f'<p class="feature-card-title">{title}</p>'
        f'<p class="feature-card-desc">{desc}</p>'
        f'</div>'
    )


def render_feature_grid() -> None:
    cards = [
        feature_card_html(
            "Fleet Overview",
            "Risk distribution, downtime reduction KPIs, and per-client failure breakdown.",
            "fleet",
        ),
        feature_card_html(
            "Server Explorer",
            "Filter by client, risk level, and probability. Export results as CSV.",
            "search",
        ),
        feature_card_html(
            "Server Detail",
            "Per-server gauge, telemetry sparklines, error and crash logs.",
            "server",
        ),
        feature_card_html(
            "Model Performance",
            "F1, precision, recall, latency profile, and feature importances.",
            "performance",
        ),
    ]
    render_html(f'<div class="feature-grid">{"".join(cards)}</div>')


def render_kpi_row(cards: list[str], *, five_col: bool = False) -> None:
    cls = "kpi-grid five-col" if five_col else "kpi-grid"
    render_html(f'<div class="{cls}">{"".join(cards)}</div>')


def risk_badge_html(level: str) -> str:
    lvl = str(level).lower()
    return f'<span class="risk-badge risk-{lvl}">{lvl}</span>'


def init_session_state() -> None:
    defaults = {
        "pipeline": None,
        "data": None,
        "predictions": None,
        "eval_result": None,
        "train_metrics": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def risk_gauge(probability: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "font": {"size": 38, "color": "#f1f5f9", "family": "Inter"}},
            title={"text": "Failure Probability", "font": {"size": 14, "color": "#94a3b8"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#475569", "tickwidth": 1},
                "bar": {"color": ACCENT, "thickness": 0.75},
                "bgcolor": "rgba(15, 23, 42, 0.5)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 25], "color": "rgba(34, 197, 94, 0.25)"},
                    {"range": [25, 50], "color": "rgba(234, 179, 8, 0.25)"},
                    {"range": [50, 75], "color": "rgba(249, 115, 22, 0.25)"},
                    {"range": [75, 100], "color": "rgba(239, 68, 68, 0.25)"},
                ],
                "threshold": {
                    "line": {"color": "#ef4444", "width": 3},
                    "thickness": 0.85,
                    "value": 75,
                },
            },
        )
    )
    return style_plotly(fig, height=300)


def metric_sparkline(metrics: pd.DataFrame, column: str, title: str, color: str) -> go.Figure:
    df = metrics.sort_values("timestamp")
    fig = px.line(df, x="timestamp", y=column, title=title)
    fig.update_traces(
        line_color=color,
        line_width=2.5,
        fill="tozeroy",
        fillcolor=f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.08)",
    )
    fig.update_layout(xaxis_title="", yaxis_title="")
    return style_plotly(fig, height=240)


def run_pipeline(num_clients: int, servers_per_dc: int, adapt: bool) -> None:
    with st.spinner("Generating monitoring data..."):
        pipeline = ServerFailurePipeline()
        data = pipeline.generate_data(
            num_clients=num_clients,
            servers_per_datacenter=servers_per_dc,
        )

    clients = sorted(data["labels"]["client_id"].unique())
    if len(clients) < 2:
        train_data = data
        holdout_client = None
    else:
        holdout_client = int(clients[-1])
        train_clients = [int(c) for c in clients[:-1]]
        train_data, _ = split_by_clients(data, train_clients, [holdout_client])

    with st.spinner("Training model (held-out client for honest metrics)..."):
        train_result = pipeline.train(train_data)
        if adapt and pipeline.adapter:
            pipeline.adapt_to_clients(train_data)

    with st.spinner("Running predictions..."):
        predictions = pipeline.predict(data)
        if holdout_client is not None:
            holdout_only = DataLoader.filter_by_client(data, holdout_client)
            eval_result = pipeline.evaluate(holdout_only)
            eval_result["holdout_client"] = holdout_client
        else:
            eval_result = pipeline.evaluate(data)

    pipeline.save(MODEL_DIR)
    st.session_state.pipeline = pipeline
    st.session_state.data = data
    st.session_state.predictions = predictions
    st.session_state.eval_result = eval_result
    st.session_state.train_metrics = train_result
    st.session_state.holdout_client = holdout_client


def load_saved_model(num_clients: int, servers_per_dc: int) -> None:
    """Generate fresh data and train with holdout split for honest dashboard metrics."""
    pipeline = ServerFailurePipeline()
    data = pipeline.generate_data(
        num_clients=num_clients,
        servers_per_datacenter=servers_per_dc,
    )

    clients = sorted(data["labels"]["client_id"].unique())
    if len(clients) < 2:
        st.error("Need at least 2 clients for holdout evaluation.")
        return

    holdout_client = int(clients[-1])
    train_clients = [int(c) for c in clients[:-1]]
    train_data, _ = split_by_clients(data, train_clients, [holdout_client])

    with st.spinner("Training on held-out split..."):
        pipeline.train(train_data)
        if pipeline.adapter:
            pipeline.adapt_to_clients(train_data)

    predictions = pipeline.predict(data)
    holdout_only = DataLoader.filter_by_client(data, holdout_client)
    eval_result = pipeline.evaluate(holdout_only)
    eval_result["holdout_client"] = holdout_client

    st.session_state.pipeline = pipeline
    st.session_state.data = data
    st.session_state.predictions = predictions
    st.session_state.eval_result = eval_result


def merge_predictions_with_labels(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    """Merge predictions with ground-truth labels and explicit at-risk flag."""
    merged = predictions.merge(
        labels[["client_id", "datacenter_id", "server_id", "will_fail", "server_key"]],
        on=["client_id", "datacenter_id", "server_id"],
        how="left",
    )
    merged["server_label"] = merged.apply(
        lambda r: f"client{int(r['client_id'])}_dc{int(r['datacenter_id'])}_srv{int(r['server_id'])}",
        axis=1,
    )
    # Ground truth vs model prediction — must be separate columns
    merged["actual_failure"] = merged["will_fail"].astype(int)
    merged["predicted_at_risk"] = (
        merged["failure_probability"] >= threshold
    ).astype(int)
    return merged


def sidebar() -> dict:
    render_html("""
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">Sonar</div>
            <div class="sidebar-brand-sub">Configure · Train · Monitor</div>
        </div>
    """, sidebar=True)

    st.sidebar.markdown("##### Data Generation")
    num_clients = st.sidebar.slider("Clients", 1, 10, 5)
    servers_per_dc = st.sidebar.slider("Servers per datacenter", 10, 100, 30, step=10)

    st.sidebar.markdown("##### Alert Settings")
    threshold = st.sidebar.slider("Alert threshold", 0.0, 1.0, 0.5, 0.05)
    adapt = st.sidebar.checkbox("Enable client adaptation", value=True)

    st.sidebar.divider()
    st.sidebar.markdown("##### Actions")
    col1, col2 = st.sidebar.columns(2)
    if col1.button("Train & Run", type="primary", use_container_width=True):
        run_pipeline(num_clients, servers_per_dc, adapt)
        st.sidebar.success("Pipeline ready!")
    if col2.button("Reload", use_container_width=True):
        load_saved_model(num_clients, servers_per_dc)
        st.sidebar.success("Model loaded!")

    return {"threshold": threshold, "num_clients": num_clients, "servers_per_dc": servers_per_dc}


def page_overview(merged: pd.DataFrame, data: dict, eval_result: dict, threshold: float) -> None:
    section_header(
        "Fleet Overview",
        "Real-time risk posture across your entire server fleet",
    )

    n_servers = len(merged)
    n_failures = int(merged["actual_failure"].sum())
    n_at_risk = int(merged["predicted_at_risk"].sum())
    n_false_positives = int(
        ((merged["predicted_at_risk"] == 1) & (merged["actual_failure"] == 0)).sum()
    )
    n_false_negatives = int(
        ((merged["predicted_at_risk"] == 0) & (merged["actual_failure"] == 1)).sum()
    )
    downtime = eval_result["downtime_metrics"]
    dt_kind = "positive" if downtime.meets_target else "negative"

    render_kpi_row([
        kpi_card("Total Servers", f"{n_servers:,}", "servers"),
        kpi_card("Actual Failures", str(n_failures), "failure"),
        kpi_card("At-Risk (Predicted)", str(n_at_risk), "risk"),
        kpi_card(
            "Downtime Reduction",
            f"{downtime.downtime_reduction_pct:.1%}",
            "downtime",
            delta=f"Target: 40%",
            delta_kind=dt_kind,
        ),
    ])
    render_html(
        f'<div class="chart-panel-caption">'
        f'Threshold <strong>{threshold:.2f}</strong> · '
        f'False positives <strong>{n_false_positives}</strong> · '
        f'False negatives <strong>{n_false_negatives}</strong> · '
        f'At-risk = probability ≥ threshold (distinct from actual failures)'
        f'</div>'
    )

    col_left, col_right = st.columns(2)

    risk_counts = merged["risk_level"].astype(str).value_counts().reset_index()
    risk_counts.columns = ["Risk Level", "Count"]

    fig_risk = px.bar(
        risk_counts,
        x="Risk Level",
        y="Count",
        color="Risk Level",
        color_discrete_map=RISK_COLORS,
        title="Servers by Risk Level",
    )
    fig_risk.update_layout(showlegend=False)
    col_left.plotly_chart(style_plotly(fig_risk), use_container_width=True)

    fig_hist = px.histogram(
        merged,
        x="failure_probability",
        nbins=30,
        title="Failure Probability Distribution",
        color_discrete_sequence=[ACCENT],
    )
    fig_hist.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="#ef4444",
        line_width=2,
        annotation_text=f"Threshold {threshold:.2f}",
        annotation_font_color="#f87171",
    )
    fig_hist.update_traces(marker_line_width=0, opacity=0.85)
    col_right.plotly_chart(style_plotly(fig_hist), use_container_width=True)

    by_client = (
        merged.groupby("client_id", as_index=False)
        .agg(
            servers=("server_label", "count"),
            avg_risk=("failure_probability", "mean"),
            failures=("actual_failure", "sum"),
            at_risk=("predicted_at_risk", "sum"),
        )
    )
    fig_client = px.bar(
        by_client,
        x="client_id",
        y=["failures", "at_risk"],
        barmode="group",
        title="Failures vs At-Risk by Client",
        labels={"value": "Count", "client_id": "Client ID", "variable": "Category"},
        color_discrete_map={"failures": "#ef4444", "at_risk": "#f97316"},
    )
    fig_client.update_layout(bargap=0.25, bargroupgap=0.08)
    st.plotly_chart(style_plotly(fig_client, height=380), use_container_width=True)

    missing_rate = (
        data["metrics"][["memory_usage_pct", "disk_io_mbps", "network_latency_ms"]]
        .isna()
        .mean()
        .mean()
    )
    holdout_note = ""
    if isinstance(eval_result, dict) and "holdout_client" in eval_result:
        holdout_note = f" · Client {eval_result['holdout_client']} held out during training"
    st.caption(
        f"Dataset: {data['labels']['client_id'].nunique()} clients · "
        f"{len(data['metrics']):,} metric records · "
        f"{missing_rate:.1%} missing data{holdout_note}"
    )


def page_explorer(merged: pd.DataFrame, threshold: float) -> None:
    section_header(
        "Server Explorer",
        "Filter, inspect, and export at-risk servers across your fleet",
    )

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns(4)
        clients = ["All"] + sorted(merged["client_id"].unique().tolist())
        risk_levels = ["All", "low", "medium", "high", "critical"]

        sel_client = f1.selectbox("Client", clients)
        sel_risk = f2.selectbox("Risk Level", risk_levels)
        min_prob = f3.slider("Min probability", 0.0, 1.0, 0.0, 0.05)
        only_failures = f4.checkbox("Actual failures only")

    filtered = merged.copy()
    if sel_client != "All":
        filtered = filtered[filtered["client_id"] == int(sel_client)]
    if sel_risk != "All":
        filtered = filtered[filtered["risk_level"].astype(str) == sel_risk]
    filtered = filtered[filtered["failure_probability"] >= min_prob]
    if only_failures:
        filtered = filtered[filtered["will_fail"] == 1]

    filtered = filtered.sort_values("failure_probability", ascending=False)

    render_html(
        f'<div class="chart-panel-caption">'
        f'<strong>{len(filtered):,}</strong> servers match your filters · '
        f'Alert threshold <strong>{threshold:.2f}</strong>'
        f'</div>'
    )

    display_cols = [
        "server_label",
        "client_id",
        "datacenter_id",
        "server_id",
        "failure_probability",
        "risk_level",
        "will_fail",
    ]
    st.dataframe(
        filtered[display_cols].rename(
            columns={
                "server_label": "Server",
                "failure_probability": "Probability",
                "risk_level": "Risk",
                "will_fail": "Actual Failure",
            }
        ),
        use_container_width=True,
        height=420,
        column_config={
            "Probability": st.column_config.ProgressColumn(
                "Probability",
                format="%.2f",
                min_value=0,
                max_value=1,
            ),
        },
    )

    if len(filtered) > 0:
        st.download_button(
            "⬇ Download filtered results (CSV)",
            filtered.to_csv(index=False),
            file_name="server_predictions.csv",
            mime="text/csv",
            use_container_width=False,
        )


def page_server_detail(data: dict, pipeline: ServerFailurePipeline, merged: pd.DataFrame) -> None:
    section_header(
        "Server Detail",
        "Deep-dive into metrics, logs, and failure probability for a single server",
    )

    server_options = merged.sort_values("failure_probability", ascending=False)["server_label"].tolist()
    selected = st.selectbox("Select server", server_options, label_visibility="collapsed")

    row = merged[merged["server_label"] == selected].iloc[0]
    client_id = int(row["client_id"])
    dc_id = int(row["datacenter_id"])
    server_id = int(row["server_id"])
    risk_level = str(row["risk_level"]).lower()

    c1, c2, c3 = st.columns([1.2, 0.9, 0.9])
    with c1:
        st.plotly_chart(risk_gauge(row["failure_probability"]), use_container_width=True)
    with c2:
        render_html(f"""
            <div class="stat-box">
                <div class="stat-box-label">Risk Level</div>
                <div class="stat-box-value">{risk_badge_html(risk_level)}</div>
            </div>
            <div class="stat-box">
                <div class="stat-box-label">Actual Failure</div>
                <div class="stat-box-value">{"Yes ✗" if row["will_fail"] else "No ✓"}</div>
            </div>
        """)
    with c3:
        result = pipeline.predict_server(data, client_id, dc_id, server_id)
        render_html(f"""
            <div class="stat-box">
                <div class="stat-box-label">Inference Time</div>
                <div class="stat-box-value">{result['prediction_time_seconds']:.4f}s</div>
            </div>
            <div class="stat-box">
                <div class="stat-box-label">Server Key</div>
                <div class="stat-box-value" style="font-size:0.85rem;">{selected}</div>
            </div>
        """)

    st.markdown("##### Telemetry")
    metrics = data["metrics"][
        (data["metrics"]["client_id"] == client_id)
        & (data["metrics"]["datacenter_id"] == dc_id)
        & (data["metrics"]["server_id"] == server_id)
    ]
    errors = data["error_logs"][
        (data["error_logs"]["client_id"] == client_id)
        & (data["error_logs"]["datacenter_id"] == dc_id)
        & (data["error_logs"]["server_id"] == server_id)
    ]
    crashes = data["crash_logs"][
        (data["crash_logs"]["client_id"] == client_id)
        & (data["crash_logs"]["datacenter_id"] == dc_id)
        & (data["crash_logs"]["server_id"] == server_id)
    ]

    m1, m2, m3 = st.columns(3)
    m1.plotly_chart(metric_sparkline(metrics, "memory_usage_pct", "Memory Usage (%)", ACCENT))
    m2.plotly_chart(metric_sparkline(metrics, "disk_io_mbps", "Disk I/O (MB/s)", ACCENT_2))
    m3.plotly_chart(metric_sparkline(metrics, "network_latency_ms", "Network Latency (ms)", ACCENT_3))

    st.markdown("##### Logs")
    log_col1, log_col2 = st.columns(2)
    with log_col1:
        st.markdown(f"**Error Logs** · {len(errors)} entries")
        if errors.empty:
            st.info("No error logs for this server.")
        else:
            st.dataframe(errors[["timestamp", "message"]], use_container_width=True, height=220)
    with log_col2:
        st.markdown(f"**Crash Logs** · {len(crashes)} entries")
        if crashes.empty:
            st.info("No crash logs for this server.")
        else:
            st.dataframe(crashes[["timestamp", "message"]], use_container_width=True, height=220)


def page_model_performance(eval_result: dict, pipeline: ServerFailurePipeline) -> None:
    section_header(
        "Model Performance",
        "Evaluation metrics, latency profile, and feature importances",
    )

    mm = eval_result["model_metrics"]
    latency = eval_result["latency_report"]
    downtime = eval_result["downtime_metrics"]

    render_kpi_row([
        kpi_card("F1 Score", f"{mm['f1']:.3f}", "target"),
        kpi_card("Precision", f"{mm['precision']:.3f}", "precision"),
        kpi_card("Recall", f"{mm['recall']:.3f}", "recall"),
        kpi_card("ROC-AUC", f"{mm['roc_auc']:.3f}", "chart"),
        kpi_card(
            "Max Latency",
            f"{latency['max_seconds']:.3f}s",
            "bolt",
            delta="SLA: 5.0s",
            delta_kind="positive" if latency["max_seconds"] < 5.0 else "negative",
        ),
    ], five_col=True)

    col_a, col_b = st.columns(2)
    with col_a:
        cm_data = pd.DataFrame(
            {
                "Category": ["True Positives", "False Positives", "False Negatives"],
                "Count": [
                    downtime.true_positives,
                    downtime.false_positives,
                    downtime.false_negatives,
                ],
            }
        )
        fig_cm = px.bar(
            cm_data,
            x="Category",
            y="Count",
            color="Category",
            title="Prediction Outcomes",
            color_discrete_sequence=[ACCENT, "#f97316", "#ef4444"],
        )
        fig_cm.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(fig_cm), use_container_width=True)

    with col_b:
        lat_df = pd.DataFrame({
            "metric": ["Mean", "P95", "Max"],
            "seconds": [
                latency["mean_seconds"],
                latency["p95_seconds"],
                latency["max_seconds"],
            ],
        })
        fig_lat = px.bar(
            lat_df,
            x="metric",
            y="seconds",
            title="Inference Latency",
            color="metric",
            color_discrete_sequence=[ACCENT, ACCENT_2, ACCENT_3],
        )
        fig_lat.add_hline(
            y=5.0,
            line_dash="dash",
            line_color="#ef4444",
            line_width=2,
            annotation_text="5s SLA",
            annotation_font_color="#f87171",
        )
        fig_lat.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(fig_lat), use_container_width=True)

    st.markdown("##### Top Feature Importances")
    importance = pipeline.predictor.get_feature_importance(15)
    fig_imp = px.bar(
        importance,
        x="importance",
        y="feature",
        orientation="h",
        title="Top 15 Features Driving Predictions",
        color="importance",
        color_continuous_scale=[[0, ACCENT_3], [0.5, ACCENT], [1, ACCENT_2]],
    )
    fig_imp.update_layout(
        yaxis={"categoryorder": "total ascending"},
        coloraxis_showscale=False,
    )
    st.plotly_chart(style_plotly(fig_imp, height=480), use_container_width=True)

    with st.expander("Full downtime evaluation report"):
        st.code(eval_result["downtime_report"])


def main() -> None:
    st.set_page_config(
        page_title="Sonar",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_styles()
    init_session_state()

    settings = sidebar()

    ready = st.session_state.predictions is not None
    n_servers = len(st.session_state.predictions) if ready else 0
    n_clients = (
        st.session_state.data["labels"]["client_id"].nunique()
        if ready and st.session_state.data
        else 0
    )
    render_hero(ready=ready, n_servers=n_servers, n_clients=n_clients)

    if not ready:
        render_html("""
            <div class="chart-panel-caption">
                Click <strong>Train & Run</strong> in the sidebar to generate data, train the model,
                and populate the dashboard.
            </div>
        """)
        render_feature_grid()
        return

    merged = merge_predictions_with_labels(
        st.session_state.predictions,
        st.session_state.data["labels"],
        settings["threshold"],
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Fleet Overview", "Server Explorer", "Server Detail", "Model Performance"]
    )
    with tab1:
        page_overview(merged, st.session_state.data, st.session_state.eval_result, settings["threshold"])
    with tab2:
        page_explorer(merged, settings["threshold"])
    with tab3:
        page_server_detail(st.session_state.data, st.session_state.pipeline, merged)
    with tab4:
        page_model_performance(st.session_state.eval_result, st.session_state.pipeline)


if __name__ == "__main__":
    main()
