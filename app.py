"""Cozy Board-Game Streamlit application for Project 16: Quantum Tic-Tac-Toe."""

from __future__ import annotations

import html
import inspect
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from quantum_tic_tac_toe.game_engine import GameEngine
from quantum_tic_tac_toe.models import GameStatus, Player, QTTTError, QuantumMove
from quantum_tic_tac_toe.quantum_analytics import (
    VALID_EXPERIMENT_SHOTS,
    BeforeAfterCollapseComparison,
    QuantumStateDistribution,
    SamplingExperimentResult,
    build_before_after_collapse_comparison,
    compute_active_move_breakdown,
    extract_state_distribution,
    run_sampling_experiment,
)
from quantum_tic_tac_toe.visualization import (
    CellDisplayInfo,
    build_before_after_trigger_chart,
    build_board_connections,
    build_board_representation,
    build_board_svg_markup,
    build_cell_occupancy_chart,
    build_circuit_figure,
    build_circuit_register_summary,
    build_circuit_text,
    build_experiment_comparison_chart,
    build_experiment_counts_chart,
    build_move_assignment_chart,
    build_move_graph_figure,
    build_state_probability_chart,
    encode_svg_data_uri,
    format_collapse_history,
    format_move_subscript,
    resolve_tile_palette,
)

st.set_page_config(
    page_title="Quantum Tic-Tac-Toe",
    page_icon="♟️",
    layout="wide",
)

_NAV_ITEMS: tuple[tuple[str, str], ...] = (
    ("circuit", "🔌 Quantum Circuit"),
    ("probabilities", "📊 Quantum State Probabilities"),
    ("collapse", "💥 Measurement & Collapse Log"),
    ("experiment", "🧪 Experiment Dashboard"),
    ("graph", "🕸️ Move Graph"),
    ("separation", "⚖️ Quantum vs Classical"),
    ("history", "📜 Game History"),
    ("guide", "🎓 Quantum Guide"),
)
_VALID_VIEWS: frozenset[str] = frozenset(view_key for view_key, _ in _NAV_ITEMS)

_CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

/* Cozy Warm Cream Board-Game Theme */
.stApp {
    background-color: #F5EBDD !important;
    color: #493C30 !important;
    font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
}

div[data-testid="stMainBlockContainer"] {
    padding-top: 4.5rem !important;
    padding-bottom: 2rem !important;
    max-width: 1240px !important;
    margin: 0 auto !important;
}

h1, h2, h3, .qttt-display-font {
    font-family: 'Fraunces', Georgia, 'Times New Roman', serif !important;
    color: #493C30 !important;
    letter-spacing: -0.01em;
}

.stMarkdown p, .stMarkdown li, label {
    color: #493C30;
}

code, pre {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
}

/* Warm Sidebar */
section[data-testid="stSidebar"] {
    background-color: #EFE2CF !important;
    border-right: 1px solid #D6C1A2 !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #493C30 !important;
}

/* Welcome Screen Hero, Concept Cards, How-To-Play & Decorative 3x3 Preview */
@keyframes qtttGentleRise {
    from {
        opacity: 0;
        transform: translateY(10px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.qttt-hero-animate {
    animation: qtttGentleRise 0.48s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.qttt-stagger-1 {
    animation: qtttGentleRise 0.52s 0.06s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.qttt-stagger-2 {
    animation: qtttGentleRise 0.52s 0.12s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.qttt-stagger-3 {
    animation: qtttGentleRise 0.52s 0.18s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.qttt-hero-panel {
    background-color: #FFF9EF;
    border: 1.5px solid #D6C1A2;
    border-radius: 22px;
    padding: 28px 30px;
    margin-bottom: 1rem;
    box-shadow: 0 10px 26px rgba(73, 60, 48, 0.07);
}

.qttt-welcome-tag {
    display: inline-block;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #315B43;
    background-color: #E4EFE7;
    border: 1px solid #B8D2BF;
    border-radius: 999px;
    padding: 5px 14px;
    margin-bottom: 14px;
}

.qttt-hero-headline {
    font-family: 'Fraunces', Georgia, 'Times New Roman', serif !important;
    font-size: clamp(1.75rem, 3.1vw, 2.35rem);
    font-weight: 700;
    line-height: 1.16;
    color: #493C30;
    margin: 0 0 14px 0;
}

.qttt-welcome-subtitle {
    color: #6E5E4E;
    font-size: 1.02rem;
    line-height: 1.62;
    margin: 0 0 18px 0;
}

.qttt-welcome-meta {
    display: inline-block;
    font-size: 0.88rem;
    font-weight: 600;
    color: #8B7863;
    background-color: #F5EBDD;
    border: 1px solid #D6C1A2;
    border-radius: 10px;
    padding: 7px 14px;
    margin-top: 10px;
}

.qttt-preview-showcase {
    background-color: #FFF9EF;
    border: 1.5px solid #D6C1A2;
    border-radius: 22px;
    padding: 22px 22px 18px 22px;
    box-shadow: 0 12px 28px rgba(73, 60, 48, 0.08);
    text-align: center;
}

.qttt-preview-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.78rem;
    font-weight: 700;
    color: #8B7863;
    margin-bottom: 12px;
    padding: 0 4px;
}

.qttt-preview-pill {
    font-size: 0.72rem;
    font-weight: 700;
    color: #5E4B8B;
    background-color: #EDE8F6;
    border: 1px solid #C8BBE2;
    border-radius: 999px;
    padding: 3px 10px;
}

.qttt-preview-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    width: min(100%, 312px);
    margin: 0 auto 12px auto;
    border: 2px solid #D6C1A2;
    border-radius: 14px;
    overflow: hidden;
    background-color: #D6C1A2;
    box-shadow: 0 8px 20px rgba(73, 60, 48, 0.07);
}

.qttt-preview-cell {
    aspect-ratio: 1 / 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: space-between;
    background-color: #FFF9EF;
    border: 1px solid #D6C1A2;
    padding: 7px 5px;
    transition: transform 0.18s ease, box-shadow 0.18s ease, background-color 0.18s ease;
    cursor: default;
}

.qttt-preview-cell:hover {
    transform: translateY(-2px);
    box-shadow: inset 0 0 0 1.5px #B9684F;
    background-color: #F7ECDC;
}

.qttt-preview-cell.x-cell {
    background-color: #EAF2EC;
}

.qttt-preview-cell.o-cell {
    background-color: #F8EBE5;
}

.qttt-preview-cell.q-cell {
    background-color: #EDE8F6;
    box-shadow: inset 0 0 0 1px rgba(183, 166, 216, 0.7);
}

.qttt-preview-num {
    font-size: 0.66rem;
    font-weight: 700;
    color: #8B7863;
    align-self: flex-start;
}

.qttt-preview-mark {
    font-size: 1.50rem;
    font-weight: 800;
    line-height: 1.05;
}

.qttt-preview-mark.x { color: #315B43; }
.qttt-preview-mark.o { color: #B9684F; }
.qttt-preview-mark.q { color: #5E4B8B; font-size: 0.90rem; }
.qttt-preview-mark.empty { color: #C2AF95; font-size: 1.05rem; }

.qttt-preview-sub {
    font-size: 0.64rem;
    font-weight: 600;
    color: #8B7863;
}

.qttt-preview-legend {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 12px;
    font-size: 0.76rem;
    font-weight: 600;
    color: #8B7863;
}

.qttt-section-heading {
    font-family: 'Fraunces', Georgia, serif !important;
    font-size: 1.32rem;
    font-weight: 700;
    color: #493C30;
    margin: 1.25rem 0 0.75rem 0;
}

.qttt-concept-card {
    background-color: #FFF9EF;
    border: 1.5px solid #D6C1A2;
    border-radius: 18px;
    padding: 20px 20px 18px 20px;
    height: 100%;
    box-shadow: 0 6px 18px rgba(73, 60, 48, 0.05);
    transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
}

.qttt-concept-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 24px rgba(73, 60, 48, 0.09);
    border-color: #B9684F;
}

.qttt-concept-icon {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 1.25rem;
    margin-bottom: 12px;
    border: 1.5px solid #D6C1A2;
}

.qttt-concept-icon.sup {
    background-color: #EDE8F6;
    border-color: #C8BBE2;
    color: #5E4B8B;
}

.qttt-concept-icon.ent {
    background-color: #EAF2EC;
    border-color: #B8D2BF;
    color: #315B43;
}

.qttt-concept-icon.col {
    background-color: #F8EBE5;
    border-color: #E2BEB0;
    color: #B9684F;
}

.qttt-concept-title {
    font-family: 'Fraunces', Georgia, serif;
    font-size: 1.08rem;
    font-weight: 700;
    color: #493C30;
    margin: 0 0 8px 0;
}

.qttt-concept-body {
    font-size: 0.90rem;
    line-height: 1.55;
    color: #6E5E4E;
    margin: 0;
}

.qttt-step-card {
    background-color: #FFF9EF;
    border: 1.5px solid #D6C1A2;
    border-radius: 16px;
    padding: 18px 18px;
    height: 100%;
    box-shadow: 0 5px 14px rgba(73, 60, 48, 0.04);
    transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
}

.qttt-step-card:hover {
    transform: translateY(-2px);
    border-color: #315B43;
    box-shadow: 0 10px 20px rgba(73, 60, 48, 0.08);
}

.qttt-step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    height: 30px;
    border-radius: 999px;
    background-color: #315B43;
    color: #FFF9EF;
    font-weight: 700;
    font-size: 0.88rem;
    margin-bottom: 10px;
}

.qttt-step-title {
    font-family: 'Fraunces', Georgia, serif;
    font-size: 1.0rem;
    font-weight: 700;
    color: #493C30;
    margin: 0 0 6px 0;
}

.qttt-step-desc {
    font-size: 0.88rem;
    line-height: 1.5;
    color: #8B7863;
    margin: 0;
}

@media (max-width: 768px) {
    .qttt-hero-panel,
    .qttt-preview-showcase {
        padding: 20px 16px;
    }
    .qttt-preview-grid {
        width: min(100%, 270px);
    }
    .qttt-header-banner {
        padding: 12px 14px;
    }
}

@media (prefers-reduced-motion: reduce) {
    .qttt-hero-animate,
    .qttt-stagger-1,
    .qttt-stagger-2,
    .qttt-stagger-3 {
        animation: none !important;
        transform: none !important;
    }
    .qttt-preview-cell,
    .qttt-concept-card,
    .qttt-step-card,
    .st-key-enter_game_btn button {
        transition: none !important;
        transform: none !important;
    }
}

/* Cozy Warm Header & Metric Cards */
.qttt-header-banner {
    background-color: #FFF9EF;
    border: 1.5px solid #D6C1A2;
    border-radius: 16px;
    padding: 12px 18px;
    margin: 0.25rem 0 0.65rem 0;
    width: 100%;
    box-sizing: border-box;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px 14px;
    box-shadow: 0 4px 14px rgba(73, 60, 48, 0.05);
}

.qttt-header-text {
    flex: 1 1 240px;
    min-width: 0;
}

.qttt-header-title {
    font-family: 'Fraunces', Georgia, serif;
    font-size: 1.55rem;
    font-weight: 700;
    line-height: 1.2;
    color: #493C30;
    margin: 0;
}

.qttt-header-sub {
    font-size: 0.86rem;
    line-height: 1.4;
    color: #8B7863;
    margin-top: 2px;
}

.qttt-turn-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
    white-space: nowrap;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
    border: 1.5px solid #D6C1A2;
    background-color: #F5EBDD;
    color: #493C30;
}

.qttt-turn-badge.turn-x {
    background-color: #EAF2EC;
    border-color: #315B43;
    color: #315B43;
}

.qttt-turn-badge.turn-o {
    background-color: #F8EBE5;
    border-color: #B9684F;
    color: #B9684F;
}

div[data-testid="stMetric"] {
    background-color: #FFF9EF !important;
    border: 1.5px solid #D6C1A2 !important;
    border-radius: 14px !important;
    padding: 10px 14px !important;
    box-shadow: 0 4px 12px rgba(73, 60, 48, 0.05);
}

div[data-testid="stMetricLabel"] p {
    color: #8B7863 !important;
    font-size: 0.72rem !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 700 !important;
}

div[data-testid="stMetricValue"] {
    color: #493C30 !important;
    font-weight: 700 !important;
}

/* Warm Player Summary Cards Below Board */
.qttt-player-card {
    background-color: #FFF9EF;
    border: 1.5px solid #D6C1A2;
    border-radius: 14px;
    padding: 10px 14px;
    margin-top: 0.35rem;
    box-shadow: 0 4px 12px rgba(73, 60, 48, 0.05);
}

.qttt-player-card.x-active {
    border-color: #315B43;
    background-color: #F4F9F5;
}

.qttt-player-card.o-active {
    border-color: #B9684F;
    background-color: #FCF5F1;
}

.qttt-player-title {
    font-weight: 700;
    font-size: 0.92rem;
    margin-bottom: 4px;
}

.qttt-player-title.x { color: #315B43; }
.qttt-player-title.o { color: #B9684F; }

.qttt-player-meta {
    font-size: 0.80rem;
    color: #8B7863;
    line-height: 1.4;
}

/* Right Column Move Controls & Staging Card */
.qttt-card-box {
    background-color: #FFF9EF;
    border: 1.5px solid #D6C1A2;
    border-radius: 16px;
    padding: 14px 16px;
    margin-bottom: 0.65rem;
    box-shadow: 0 6px 16px rgba(73, 60, 48, 0.06);
}

.qttt-slots-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
}

.qttt-slot-chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.84rem;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 10px;
    border: 1.5px dashed #D6C1A2;
    background-color: #F5EBDD;
    color: #8B7863;
}

.qttt-slot-chip.slot1-filled {
    border-style: solid;
    border-color: #315B43;
    background-color: #E4F2E8;
    color: #244231;
}

.qttt-slot-chip.slot2-filled {
    border-style: solid;
    border-color: #5E4B8B;
    background-color: #EDE8F6;
    color: #46376B;
}

.qttt-instruction-line {
    font-size: 0.86rem;
    color: #8B7863;
    margin: 0;
}

.qttt-section-label {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8B7863;
    margin: 0.75rem 0 0.4rem 0;
}

/* Action & Control Buttons */
div.stButton > button {
    width: 100%;
    border-radius: 12px;
    font-weight: 600;
    transition: background-color 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease, transform 0.12s ease;
}

.st-key-enter_game_btn button,
.st-key-submit_quantum_btn button,
.st-key-forced_classical_btn button,
.st-key-run_exp_btn button {
    background-color: #315B43 !important;
    color: #FFF9EF !important;
    border: 1.5px solid #264835 !important;
    box-shadow: 0 4px 12px rgba(49, 91, 67, 0.18) !important;
}

.st-key-enter_game_btn button p,
.st-key-submit_quantum_btn button p,
.st-key-forced_classical_btn button p,
.st-key-run_exp_btn button p {
    color: #FFF9EF !important;
}

.st-key-enter_game_btn button:hover:not(:disabled),
.st-key-submit_quantum_btn button:hover:not(:disabled),
.st-key-forced_classical_btn button:hover:not(:disabled),
.st-key-run_exp_btn button:hover:not(:disabled) {
    background-color: #274A36 !important;
    box-shadow: 0 6px 16px rgba(49, 91, 67, 0.25) !important;
    transform: translateY(-1px);
}

.st-key-enter_game_btn button:active:not(:disabled) {
    background-color: #1F3D2C !important;
    box-shadow: inset 0 2px 5px rgba(0, 0, 0, 0.18), 0 2px 6px rgba(49, 91, 67, 0.18) !important;
    transform: translateY(1px);
}

.st-key-enter_game_btn button:focus-visible {
    outline: 3px solid #B9684F !important;
    outline-offset: 3px !important;
}

.st-key-submit_quantum_btn button:disabled {
    background-color: #EAE0D0 !important;
    color: #8B7863 !important;
    border: 1.5px solid #D6C1A2 !important;
    box-shadow: none !important;
}

.st-key-submit_quantum_btn button:disabled p {
    color: #8B7863 !important;
}

.st-key-clear_sel_btn button,
.st-key-inline_restart_btn button,
.st-key-main_restart_btn button,
.st-key-sidebar_restart_btn button,
.st-key-sidebar_welcome_btn button,
.st-key-sidebar_enter_game_btn button,
.st-key-return_welcome_btn button {
    background-color: #FFF9EF !important;
    color: #493C30 !important;
    border: 1.5px solid #D6C1A2 !important;
}

.st-key-clear_sel_btn button:hover:not(:disabled),
.st-key-inline_restart_btn button:hover:not(:disabled),
.st-key-main_restart_btn button:hover:not(:disabled),
.st-key-sidebar_restart_btn button:hover:not(:disabled),
.st-key-sidebar_welcome_btn button:hover:not(:disabled),
.st-key-sidebar_enter_game_btn button:hover:not(:disabled),
.st-key-return_welcome_btn button:hover:not(:disabled) {
    background-color: #F3E8D7 !important;
    border-color: #B9684F !important;
}

/* Rounded Box Navigation Menu Cards (Right Panel, vertical sidebar-like menu) */
.st-key-qttt_nav_menu div[data-testid="stButton"] {
    margin-bottom: 6px !important;
}

.st-key-qttt_nav_menu div[data-testid="stButton"] > button {
    background-color: #FFF9EF !important;
    color: #493C30 !important;
    border: 1.5px solid #D6C1A2 !important;
    border-radius: 12px !important;
    padding: 9px 14px !important;
    justify-content: flex-start !important;
    text-align: left !important;
    box-shadow: 0 2px 8px rgba(73, 60, 48, 0.04) !important;
}

.st-key-qttt_nav_menu div[data-testid="stButton"] > button:hover {
    background-color: #F7ECDC !important;
    border-color: #B9684F !important;
}

.st-key-qttt_nav_menu div[data-testid="stButton"] > button div[data-testid="stMarkdownContainer"],
.st-key-qttt_nav_menu div[data-testid="stButton"] > button p {
    width: 100% !important;
    text-align: left !important;
    margin: 0 !important;
    font-size: 0.90rem !important;
    font-weight: 600 !important;
    color: inherit !important;
}

.st-key-qttt_analytics_panel {
    background-color: #FFF9EF;
    border: 1.5px solid #D6C1A2;
    border-radius: 16px;
    padding: 16px 18px;
    margin-top: 0.65rem;
    box-shadow: 0 6px 18px rgba(73, 60, 48, 0.06);
}

/* Fixed, Stable, Connected 3x3 Playable Board Container (Left Column) */
div[data-testid="stLayoutWrapper"]:has(> .st-key-qttt_board) {
    width: min(100%, 420px) !important;
    max-width: 420px !important;
    min-width: 0 !important;
    margin: 0.35rem auto 0.85rem auto !important;
    padding: 0 !important;
    align-self: center !important;
    box-sizing: border-box !important;
}

.st-key-qttt_board {
    width: min(100%, 420px) !important;
    max-width: 420px !important;
    min-width: 0 !important;
    flex: 0 0 auto !important;
    align-self: center !important;
    margin: 0.35rem auto 0.85rem auto !important;
    padding: 0 !important;
    border: 3px solid #D6C1A2 !important;
    border-radius: 16px !important;
    overflow: hidden !important;
    gap: 0 !important;
    row-gap: 0 !important;
    background-color: #D6C1A2 !important;
    box-shadow: 0 12px 26px rgba(73, 60, 48, 0.10) !important;
    box-sizing: border-box !important;
}

div[data-testid="stLayoutWrapper"]:has(> .st-key-qttt_board) > .st-key-qttt_board {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 !important;
}

.st-key-qttt_board div[data-testid="stVerticalBlock"],
.st-key-qttt_board div[data-testid="stLayoutWrapper"] {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    gap: 0 !important;
    row-gap: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    box-sizing: border-box !important;
}

.st-key-qttt_board [data-testid="stElementContainer"]:has(.qttt-board-flag),
.st-key-qttt_board [data-testid="stMarkdown"]:has(.qttt-board-flag) {
    display: none !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}

.st-key-qttt_board div[data-testid="stHorizontalBlock"] {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: stretch !important;
    width: 100% !important;
    max-width: 100% !important;
    gap: 0 !important;
    column-gap: 0 !important;
    row-gap: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    box-sizing: border-box !important;
}

.st-key-qttt_board div[data-testid="column"],
.st-key-qttt_board div[data-testid="stColumn"] {
    flex: 1 1 0% !important;
    width: calc(100% / 3) !important;
    max-width: calc(100% / 3) !important;
    min-width: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    box-sizing: border-box !important;
}

.st-key-qttt_board div[data-testid="stElementContainer"],
.st-key-qttt_board div[data-testid="stButton"] {
    display: block !important;
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    box-sizing: border-box !important;
}

/* Identical square tactile tiles with sand grid lines */
.st-key-qttt_board div[data-testid="stButton"] > button {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    aspect-ratio: 1 / 1 !important;
    height: auto !important;
    min-height: 0 !important;
    border-radius: 0 !important;
    margin: 0 !important;
    padding: 8px 6px !important;
    border: 1px solid #D6C1A2 !important;
    box-sizing: border-box !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: flex-start !important;
    overflow: visible !important;
    white-space: normal !important;
    transition: background-color 0.16s ease, box-shadow 0.16s ease;
}

:where(.st-key-qttt_board div[data-testid="stButton"]) > button {
    background-color: transparent !important;
    color: #493C30 !important;
}

.st-key-qttt_board div[data-testid="stButton"] > button:hover:not(:disabled):not([kind="primary"]) {
    background-color: rgba(244, 233, 216, 0.36) !important;
    box-shadow: inset 0 0 0 2px #B9684F !important;
}

.st-key-qttt_board div[data-testid="stButton"] > button[kind="primary"] {
    background-color: transparent !important;
    color: #244231 !important;
    box-shadow: inset 0 0 0 3px #315B43 !important;
}

.st-key-qttt_board div[data-testid="stButton"] > button:disabled {
    opacity: 1 !important;
    cursor: default !important;
}

.st-key-qttt_board div[data-testid="stButton"] > button div[data-testid="stMarkdownContainer"] {
    width: 100% !important;
    max-width: 100% !important;
    flex: 1 1 auto !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: flex-start !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: visible !important;
}

.st-key-qttt_board div[data-testid="stButton"] > button p {
    width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    text-align: center !important;
    line-height: 1.25 !important;
    font-size: 0.76rem !important;
    color: inherit !important;
    text-shadow: 0 0 6px rgba(255, 249, 239, 0.94), 0 0 2px rgba(255, 249, 239, 0.98);
    white-space: normal !important;
    overflow-wrap: break-word !important;
    word-break: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
}

.st-key-qttt_board div[data-testid="stButton"] > button p::first-line {
    font-size: 0.76rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.02em !important;
    color: #8B7863 !important;
    line-height: 1.35 !important;
}

.st-key-qttt_board div[data-testid="stButton"] > button p strong {
    display: inline-block !important;
    margin-top: 18px !important;
    margin-bottom: 4px !important;
    font-size: 0.90rem !important;
    font-weight: 700 !important;
    line-height: 1.2 !important;
}

.qttt-board-legend {
    width: min(100%, 420px);
    margin: 0 auto 0.55rem auto;
    padding: 8px 12px;
    box-sizing: border-box;
    background-color: #FFF9EF;
    border: 1.5px solid #D6C1A2;
    border-radius: 12px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: center;
    gap: 8px 14px;
    font-size: 0.74rem;
    font-weight: 600;
    color: #6E5E4E;
}

.qttt-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
}

.qttt-swatch {
    display: inline-block;
    width: 22px;
    height: 0;
    border-radius: 999px;
}

.qttt-swatch-active {
    border-top: 2.5px dashed #7E97AD;
}

.qttt-swatch-resolved {
    border-top: 2.5px solid #493C30;
    opacity: 0.75;
}

.qttt-swatch-win {
    border-top: 4px solid #315B43;
    box-shadow: 0 0 0 2px rgba(207, 227, 212, 0.9);
}
</style>
"""

_CONTAINER_PARAMS = inspect.signature(st.container).parameters


def _container_kwargs(key: str, *, width: int | None = None) -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if "key" in _CONTAINER_PARAMS:
        kwargs["key"] = key
    if width is not None and "width" in _CONTAINER_PARAMS:
        kwargs["width"] = width
    return kwargs


_BOARD_CONTAINER_KWARGS = _container_kwargs("qttt_board", width=420)
_NAV_CONTAINER_KWARGS = _container_kwargs("qttt_nav_menu")
_ANALYTICS_CONTAINER_KWARGS = _container_kwargs("qttt_analytics_panel")

_BUTTON_STRETCH_KWARGS: dict[str, object] = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.button).parameters
    else {"use_container_width": True}
)


def _ensure_session_state() -> None:
    """Initialize persistent Streamlit session state across reruns."""
    if "screen" not in st.session_state:
        st.session_state["screen"] = "welcome"
    if "active_view" not in st.session_state or st.session_state["active_view"] not in _VALID_VIEWS:
        st.session_state["active_view"] = "circuit"
    if "engine" not in st.session_state:
        st.session_state["engine"] = GameEngine()
    if "selected_cells" not in st.session_state:
        st.session_state["selected_cells"] = []
    if "last_error" not in st.session_state:
        st.session_state["last_error"] = None
    if "last_notice" not in st.session_state:
        st.session_state["last_notice"] = None
    if "last_experiment" not in st.session_state:
        st.session_state["last_experiment"] = None
    if "last_experiment_turn" not in st.session_state:
        st.session_state["last_experiment_turn"] = None
    if "experiment_error" not in st.session_state:
        st.session_state["experiment_error"] = None
    if "cached_dist_key" not in st.session_state:
        st.session_state["cached_dist_key"] = None
    if "cached_dist" not in st.session_state:
        st.session_state["cached_dist"] = None
    if "cached_collapse_key" not in st.session_state:
        st.session_state["cached_collapse_key"] = None
    if "cached_collapse_cmp" not in st.session_state:
        st.session_state["cached_collapse_cmp"] = None


def _get_engine() -> GameEngine:
    return st.session_state["engine"]


def _enter_game_callback() -> None:
    """Navigate from welcome screen to the game screen without resetting an active game."""
    st.session_state["screen"] = "game"
    st.session_state["last_error"] = None


def _return_to_welcome_callback() -> None:
    """Return to the welcome screen safely while preserving all current game state."""
    st.session_state["screen"] = "welcome"
    st.session_state["last_error"] = None


def _set_active_view_callback(view_key: str) -> None:
    """Switch active analytics view in the right column without altering game state."""
    if view_key in _VALID_VIEWS:
        st.session_state["active_view"] = view_key
        st.session_state["last_error"] = None


def _get_cached_distribution(engine: GameEngine) -> QuantumStateDistribution | None:
    """Avoid recomputing identical circuit statevectors on cell-selection reruns."""
    cache_key = (
        len(engine.state.history),
        engine.state.next_move_id,
        engine.current_circuit.num_qubits,
        tuple(m.collapsed_cell for m in engine.state.moves),
    )
    if st.session_state["cached_dist_key"] != cache_key:
        st.session_state["cached_dist"] = extract_state_distribution(
            engine.current_circuit,
            engine.quantum_engine,
        )
        st.session_state["cached_dist_key"] = cache_key
    return st.session_state["cached_dist"]


def _get_cached_collapse_comparison(engine: GameEngine) -> BeforeAfterCollapseComparison | None:
    """Cache pre- vs post-measurement state comparison for the latest collapse event."""
    if not engine.state.collapse_history:
        return None
    latest_event = engine.state.collapse_history[-1]
    cache_key = (len(engine.state.collapse_history), latest_event.trigger_move_id)
    if st.session_state["cached_collapse_key"] != cache_key:
        is_latest_turn = bool(
            engine.state.history and engine.state.history[-1].collapse_event is latest_event
        )
        post_circ = engine.current_circuit if is_latest_turn else None
        st.session_state["cached_collapse_cmp"] = build_before_after_collapse_comparison(
            state=engine.state,
            collapse_event=latest_event,
            quantum_engine=engine.quantum_engine,
            post_circuit=post_circ,
        )
        st.session_state["cached_collapse_key"] = cache_key
    return st.session_state["cached_collapse_cmp"]


def _toggle_cell_selection(cell_idx: int) -> None:
    """Toggle selection of an uncollapsed board cell across Streamlit reruns."""
    engine = _get_engine()
    st.session_state["last_error"] = None
    st.session_state["last_notice"] = None

    if engine.state.is_game_over or engine.state.cells[cell_idx].is_collapsed:
        return

    selected: list[int] = list(st.session_state["selected_cells"])
    if engine.is_forced_classical_turn:
        st.session_state["selected_cells"] = [cell_idx]
        return

    if cell_idx in selected:
        selected.remove(cell_idx)
        st.session_state["selected_cells"] = selected
    elif len(selected) < 2:
        selected.append(cell_idx)
        st.session_state["selected_cells"] = selected
    else:
        st.session_state["last_error"] = (
            "Two cells are already selected. Click a selected cell to deselect it or click Clear Selection."
        )


def _clear_selection() -> None:
    st.session_state["selected_cells"] = []
    st.session_state["last_error"] = None
    st.session_state["last_notice"] = None


def _submit_quantum_move() -> None:
    """Validate selected cells and submit a two-cell quantum move via GameEngine."""
    engine = _get_engine()
    selected: list[int] = list(st.session_state["selected_cells"])

    if len(selected) != 2:
        st.session_state["last_error"] = "Please select two different uncollapsed cells before submitting."
        return

    try:
        snapshot = engine.play_quantum_move(selected[0], selected[1])
    except QTTTError as exc:
        st.session_state["last_error"] = str(exc)
        return
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.session_state["last_error"] = f"Unexpected error while submitting move: {exc}"
        return

    st.session_state["selected_cells"] = []
    st.session_state["last_error"] = None
    if snapshot.collapse_event is not None:
        qm = snapshot.collapse_event.quantum_measurement
        st.session_state["last_notice"] = (
            f"Move #{snapshot.move.move_id} ({snapshot.move.player.value}: {snapshot.move.cell_a}↔{snapshot.move.cell_b}) "
            f"closed a cycle! 1-shot quantum measurement placed Move #{qm.trigger_move_id} at Cell {qm.collapsed_cell}, "
            f"and classical BFS cascade resolved the remaining component."
        )
    else:
        st.session_state["last_notice"] = (
            f"Move #{snapshot.move.move_id} ({snapshot.move.player.value}) placed in superposition "
            f"across Cells {snapshot.move.cell_a} and {snapshot.move.cell_b}."
        )


def _submit_forced_classical_move(cell_idx: int) -> None:
    """Claim the sole remaining uncollapsed cell as a forced classical 9th move."""
    engine = _get_engine()
    try:
        snapshot = engine.play_forced_classical_move(cell_idx)
    except QTTTError as exc:
        st.session_state["last_error"] = str(exc)
        return
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.session_state["last_error"] = f"Unexpected error during forced classical move: {exc}"
        return

    st.session_state["selected_cells"] = []
    st.session_state["last_error"] = None
    st.session_state["last_notice"] = (
        f"Move #{snapshot.move.move_id} ({snapshot.move.player.value}) claimed the final Cell {cell_idx} "
        "classically (no extra quantum ancilla allocated)."
    )


def _restart_game() -> None:
    """Reset the entire game state cleanly."""
    engine = _get_engine()
    use_seed = st.session_state.get("use_fixed_seed", False)
    seed_val = int(st.session_state.get("fixed_seed_input", 42)) if use_seed else None
    engine.restart(sampler_seed=seed_val)
    st.session_state["selected_cells"] = []
    st.session_state["last_error"] = None
    st.session_state["last_notice"] = "Match restarted."
    st.session_state["last_experiment"] = None
    st.session_state["last_experiment_turn"] = None
    st.session_state["experiment_error"] = None
    st.session_state["cached_dist_key"] = None
    st.session_state["cached_dist"] = None
    st.session_state["cached_collapse_key"] = None
    st.session_state["cached_collapse_cmp"] = None


def _run_experiment_callback() -> None:
    """Execute a non-destructive multi-shot sampling experiment on an active move."""
    engine = _get_engine()
    st.session_state["experiment_error"] = None

    active_moves = _get_active_quantum_moves(engine)
    if not active_moves:
        st.session_state["experiment_error"] = "No active quantum moves available to sample."
        return

    selected_move_id = st.session_state.get("exp_move_id")
    target_move = next((m for m in active_moves if m.move_id == selected_move_id), None)
    if target_move is None:
        st.session_state["experiment_error"] = "Selected move is no longer active; pick an active move."
        return

    shots = int(st.session_state.get("exp_shots", 1000))
    use_exp_seed = bool(st.session_state.get("exp_use_seed", False))
    exp_seed = int(st.session_state.get("exp_seed_val", 123)) if use_exp_seed else None

    try:
        result = run_sampling_experiment(
            circuit=engine.current_circuit,
            quantum_engine=engine.quantum_engine,
            target_move=target_move,
            shots=shots,
            seed=exp_seed,
        )
    except Exception as exc:
        st.session_state["experiment_error"] = f"Experiment failed: {exc}"
        return

    st.session_state["last_experiment"] = result
    st.session_state["last_experiment_turn"] = len(engine.state.history)


def _get_active_quantum_moves(engine: GameEngine) -> list[QuantumMove]:
    return [
        m
        for m in engine.state.moves
        if m.move_id in engine.state.active_move_ids and not m.is_classical_forced
    ]


def _format_tile_label(
    cell_info: CellDisplayInfo,
    selection_order: int | None,
    forced_turn: bool,
    game_over: bool,
) -> str:
    """Format compact Markdown text rendered inside a fixed-size square board tile."""
    if cell_info.is_collapsed:
        owner = cell_info.owner.value if cell_info.owner is not None else "?"
        if cell_info.in_winning_line:
            return f"#{cell_info.index}  \n**{owner}**  \n★ Win ({cell_info.primary_label})"
        return f"#{cell_info.index}  \n**{owner}**  \n({cell_info.primary_label})"

    if cell_info.is_selected:
        order_tag = "1st" if selection_order == 1 else "2nd"
        if cell_info.status == "spooky":
            return f"{order_tag} • #{cell_info.index}  \n**{cell_info.primary_label}**  \nSelected"
        return f"{order_tag} • #{cell_info.index}  \n**Selected**"

    if cell_info.status == "spooky":
        return f"#{cell_info.index}  \n**{cell_info.primary_label}**  \nQuantum"

    if game_over:
        return f"#{cell_info.index}  \n**Empty**"

    if forced_turn:
        return f"#{cell_info.index}  \n**Final Cell**"

    return f"#{cell_info.index}  \n**Available**"


def _build_board_overlay_css(svg_data_uri: str) -> str:
    """Attach the SVG tile-fill and move/win connection overlay to the 3x3 board."""
    return (
        "<style>\n"
        ".st-key-qttt_board {\n"
        "    background-color: #FFF9EF !important;\n"
        f'    background-image: url("{svg_data_uri}") !important;\n'
        "    background-size: 100% 100% !important;\n"
        "    background-position: center !important;\n"
        "    background-repeat: no-repeat !important;\n"
        "}\n"
        "</style>"
    )


def _build_tile_state_css(
    board_info: list[CellDisplayInfo],
    selected_cells: list[int],
) -> str:
    """Generate per-cell tile CSS for empty, 1st/2nd selected, lavender quantum, X/O, and win states."""
    rules: list[str] = []
    for cell_info in board_info:
        if (
            not cell_info.in_winning_line
            and not cell_info.is_collapsed
            and not cell_info.is_selected
            and cell_info.status != "spooky"
        ):
            continue

        selector = f".st-key-qttt_board .st-key-cell_btn_{cell_info.index} button"
        mark_selector = f"{selector} p strong"
        palette = resolve_tile_palette(cell_info, selected_cells)
        rules.append(
            f"{selector} {{ --qttt-tile-bg: {palette['bg']}; background-color: transparent !important; "
            f"color: {palette['fg']} !important; box-shadow: {palette['box_shadow']} !important; }}"
        )
        if cell_info.in_winning_line or cell_info.is_collapsed:
            rules.append(
                f"{mark_selector} {{ color: {palette['mark_color']} !important; font-size: 2.05rem !important; "
                "font-weight: 800 !important; line-height: 1.05 !important; margin-top: 6px !important; "
                "margin-bottom: 4px !important; }}"
            )
        elif cell_info.status == "spooky":
            rules.append(
                f"{mark_selector} {{ color: {palette['mark_color']} !important; font-size: 0.90rem !important; "
                "margin-top: 10px !important; margin-bottom: 4px !important; }}"
            )
    return "<style>\n" + "\n".join(rules) + "\n</style>"


def _build_nav_state_css(active_view: str) -> str:
    """Highlight the currently selected analytics navigation box card."""
    return (
        "<style>\n"
        f".st-key-qttt_nav_menu .st-key-nav_btn_{active_view} button {{\n"
        "    background-color: #EAF2EC !important;\n"
        "    color: #244231 !important;\n"
        "    border-color: #315B43 !important;\n"
        "    box-shadow: inset 4px 0 0 0 #315B43, 0 3px 10px rgba(49, 91, 67, 0.10) !important;\n"
        "}\n"
        "</style>"
    )


def _render_sidebar(engine: GameEngine) -> None:
    """Render clean board-game sidebar navigation, restart controls, status, and rules."""
    state = engine.state
    current_screen = st.session_state.get("screen", "welcome")
    with st.sidebar:
        st.header("♟️ Table Controls")

        if current_screen == "game":
            st.button(
                "🏠 Welcome Screen",
                key="sidebar_welcome_btn",
                on_click=_return_to_welcome_callback,
                **_BUTTON_STRETCH_KWARGS,
            )
        else:
            st.button(
                "🎲 Enter Game",
                key="sidebar_enter_game_btn",
                on_click=_enter_game_callback,
                **_BUTTON_STRETCH_KWARGS,
            )

        st.button(
            "↻ Restart Game",
            key="sidebar_restart_btn",
            on_click=_restart_game,
            **_BUTTON_STRETCH_KWARGS,
        )

        use_seed = st.checkbox("Use deterministic collapse seed", key="use_fixed_seed")
        if use_seed:
            st.number_input(
                "Game Seed (applied on Restart)",
                min_value=0,
                max_value=2_000_000_000,
                value=42,
                step=1,
                key="fixed_seed_input",
            )

        st.divider()
        st.subheader("Match Status")
        if state.is_game_over:
            status_note = f"Finished ({state.win_result.status.value})"
        else:
            status_note = f"Player {state.current_player.value}'s Turn • Move #{state.next_move_id}"
        st.caption(status_note)
        st.caption(
            f"Collapsed Cells: {len(state.collapsed_cells)} / 9 • "
            f"Active Quantum Moves: {len(state.active_move_ids)}"
        )

        st.divider()
        with st.expander("📖 Rules & Instructions", expanded=False):
            st.markdown(
                """
1. **Quantum Moves:** Pick **two uncollapsed cells** to place a mark in two-cell superposition (`H`, `X`, `CX`).
2. **Cycles & Collapse:** When moves form a cycle in the constraint graph:
   - **Quantum Measurement:** Qiskit `StatevectorSampler` (`shots=1`) samples the trigger move's ancilla.
   - **Classical BFS Cascade:** Remaining cycle/component moves settle deterministically.
3. **Final 9th Move:** If 1 uncollapsed cell remains, claim it classically without creating an ancilla.
4. **Simultaneous Win:** If both X and O complete a row together, the line with the **smallest maximum `move_id`** wins.
                """
            )


def _render_welcome_screen(engine: GameEngine) -> None:
    """Render the cozy board-game welcome landing page with hero, preview, concepts, and rules."""
    st.title("Quantum Tic-Tac-Toe")

    preview_cells = [
        ("0", "X", "x-cell", "x", "Collapsed X₁"),
        ("1", "X₂ · O₄", "q-cell", "q", "Superposition"),
        ("2", "·", "", "empty", "Open"),
        ("3", "·", "", "empty", "Open"),
        ("4", "O", "o-cell", "o", "Collapsed O₂"),
        ("5", "O₄ · X₅", "q-cell", "q", "Superposition"),
        ("6", "·", "", "empty", "Open"),
        ("7", "X₂", "q-cell", "q", "Linked ↔ #1"),
        ("8", "X", "x-cell", "x", "Collapsed X₃"),
    ]
    preview_html = "".join(
        f'<div class="qttt-preview-cell {cls}">'
        f'<span class="qttt-preview-num">#{idx}</span>'
        f'<span class="qttt-preview-mark {mcls}">{html.escape(mark)}</span>'
        f'<span class="qttt-preview-sub">{html.escape(sub)}</span>'
        "</div>"
        for idx, mark, cls, mcls, sub in preview_cells
    )

    hero_left, hero_right = st.columns([1.12, 1.0], gap="large")
    with hero_left:
        st.markdown(
            '<div class="qttt-hero-panel qttt-hero-animate">'
            '<div class="qttt-welcome-tag">Cozy Tabletop Quantum Strategy • Qiskit 2.x</div>'
            '<h2 class="qttt-hero-headline">One board. Two players. Infinite possibilities.</h2>'
            '<p class="qttt-welcome-subtitle">'
            "A warm tabletop twist on classic Tic-Tac-Toe. Instead of claiming one square at a time, "
            "each quantum move spans two cells in superposition until cyclic entanglements collapse onto the board."
            "</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.button(
            "Enter Game",
            key="enter_game_btn",
            type="primary",
            on_click=_enter_game_callback,
            **_BUTTON_STRETCH_KWARGS,
        )
        if engine.state.history:
            st.caption(
                f"Match in progress (Turn {len(engine.state.history)} played) — "
                "clicking Enter Game resumes your current board."
            )
        st.markdown(
            '<div class="qttt-welcome-meta">Two players | 3×3 board | Quantum moves</div>',
            unsafe_allow_html=True,
        )

    with hero_right:
        st.markdown(
            '<div class="qttt-preview-showcase qttt-hero-animate">'
            '<div class="qttt-preview-header">'
            "<span>Decorative Board Preview</span>"
            '<span class="qttt-preview-pill">X₂ ↔ #1 &amp; #7 Linked</span>'
            "</div>"
            f'<div class="qttt-preview-grid">{preview_html}</div>'
            '<div class="qttt-preview-legend">'
            '<span style="color:#315B43;">■ X (Forest Green)</span>'
            '<span style="color:#B9684F;">■ O (Terracotta)</span>'
            '<span style="color:#5E4B8B;">■ Quantum Superposition</span>'
            "</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown('<h3 class="qttt-section-heading">Quantum Concepts on the Table</h3>', unsafe_allow_html=True)
    concept_specs = (
        (
            "qttt-stagger-1",
            "sup",
            "🌓",
            "Superposition",
            "Each quantum move prepares an ancilla qubit with Hadamard, X, and CNOT gates so one move exists across two uncollapsed cells at once.",
        ),
        (
            "qttt-stagger-2",
            "ent",
            "🕸️",
            "Entanglement",
            "Moves that share board squares become linked inside the move-constraint graph, forming connected chains and loops of coupled choices.",
        ),
        (
            "qttt-stagger-3",
            "col",
            "💥",
            "Measurement and Collapse",
            "Closing a loop triggers a real 1-shot Qiskit StatevectorSampler measurement on the loop-closing move, followed by a deterministic BFS cascade.",
        ),
    )
    concept_cols = st.columns(3, gap="medium")
    for col, (stagger_cls, icon_cls, icon_char, title_text, body_text) in zip(concept_cols, concept_specs):
        with col:
            st.markdown(
                f'<div class="qttt-concept-card {stagger_cls}">'
                f'<div class="qttt-concept-icon {icon_cls}">{icon_char}</div>'
                f'<div class="qttt-concept-title">{html.escape(title_text)}</div>'
                f'<p class="qttt-concept-body">{html.escape(body_text)}</p>'
                "</div>",
                unsafe_allow_html=True,
            )

    st.markdown('<h3 class="qttt-section-heading">How to Play</h3>', unsafe_allow_html=True)
    step_specs = (
        (
            "qttt-stagger-1",
            "1",
            "Select two uncollapsed cells",
            "Click any two available or active quantum cells on the 3×3 board to fill Slot 1 and Slot 2.",
        ),
        (
            "qttt-stagger-2",
            "2",
            "Submit your quantum move",
            "Press Submit Quantum Move to place your paired marks and update the circuit and move graph.",
        ),
        (
            "qttt-stagger-3",
            "3",
            "Discover how measurement and collapse resolve the board",
            "When moves form a cycle, watch quantum measurement and cascade collapse lock marks into a race for three in a row.",
        ),
    )
    step_cols = st.columns(3, gap="medium")
    for col, (stagger_cls, num_text, step_title, step_desc) in zip(step_cols, step_specs):
        with col:
            st.markdown(
                f'<div class="qttt-step-card {stagger_cls}">'
                f'<div class="qttt-step-num">{html.escape(num_text)}</div>'
                f'<div class="qttt-step-title">{html.escape(step_title)}</div>'
                f'<p class="qttt-step-desc">{html.escape(step_desc)}</p>'
                "</div>",
                unsafe_allow_html=True,
            )


def _render_game_header(engine: GameEngine) -> None:
    """Render constant-height header + telemetry row so board position never shifts."""
    state = engine.state
    status_labels = {
        GameStatus.IN_PROGRESS: "In Progress",
        GameStatus.X_WIN: "Player X Wins!",
        GameStatus.O_WIN: "Player O Wins!",
        GameStatus.DRAW: "Draw",
    }

    if state.is_game_over:
        badge_cls = "turn-x" if state.win_result.status is GameStatus.X_WIN else (
            "turn-o" if state.win_result.status is GameStatus.O_WIN else ""
        )
        badge_text = status_labels[state.win_result.status]
    else:
        badge_cls = "turn-x" if state.current_player is Player.X else "turn-o"
        badge_text = f"Player {state.current_player.value}'s Turn"

    st.markdown(
        '<div class="qttt-header-banner">'
        '<div class="qttt-header-text">'
        '<div class="qttt-header-title">Quantum Tic-Tac-Toe</div>'
        '<div class="qttt-header-sub">Two players | 3×3 board | Qiskit StatevectorSampler &amp; NetworkX cycles</div>'
        "</div>"
        f'<div class="qttt-turn-badge {badge_cls}">{html.escape(badge_text)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Game Status", status_labels[state.win_result.status])
    c2.metric(
        "Current Turn",
        "—" if state.is_game_over else f"Player {state.current_player.value}",
    )
    c3.metric("Next Move #", "Done" if state.is_game_over else f"#{state.next_move_id}")
    c4.metric("Active Quantum Moves", len(state.active_move_ids))
    c5.metric("Collapsed Cells", f"{len(state.collapsed_cells)} / 9")


def _render_player_summary_cards(engine: GameEngine) -> None:
    """Render cozy Player X (forest green) and Player O (terracotta) summary cards below board."""
    state = engine.state
    col_x, col_o = st.columns(2, gap="small")

    for col, player in ((col_x, Player.X), (col_o, Player.O)):
        is_x = player is Player.X
        color_cls = "x" if is_x else "o"
        active_cls = ""
        if not state.is_game_over and state.current_player is player:
            active_cls = "x-active" if is_x else "o-active"

        collapsed = [
            f"#{c.index}"
            for c in state.cells
            if c.collapsed_mark is not None and c.collapsed_mark.player is player
        ]
        active_marks = [
            format_move_subscript(m.player, m.move_id)
            for m in state.moves
            if m.player is player and m.move_id in state.active_move_ids
        ]
        score_text = f"Score: {state.win_result.scores[player]:.1f}" if state.is_game_over else "Match live"
        status_tag = "Active Turn" if (not state.is_game_over and state.current_player is player) else score_text

        with col:
            st.markdown(
                f'<div class="qttt-player-card {active_cls}">'
                f'<div class="qttt-player-title {color_cls}">'
                f'Player {player.value} • {"Forest Green" if is_x else "Terracotta"}</div>'
                '<div class="qttt-player-meta">'
                f'{html.escape(status_tag)}<br>'
                f'Collapsed: {len(collapsed)} ({html.escape(", ".join(collapsed) if collapsed else "None")})<br>'
                f'Quantum: {len(active_marks)} ({html.escape(", ".join(active_marks) if active_marks else "None")})'
                "</div></div>",
                unsafe_allow_html=True,
            )


def _render_board_legend() -> None:
    """Render a compact visual legend below the board explaining connection styles."""
    st.markdown(
        '<div class="qttt-board-legend" aria-label="Board connection legend">'
        '<span class="qttt-legend-item">'
        '<span class="qttt-swatch qttt-swatch-active"></span>'
        "Active Entanglement (superposition)"
        "</span>"
        '<span class="qttt-legend-item">'
        '<span class="qttt-swatch qttt-swatch-resolved"></span>'
        "Collapsed Move (measurement + classical BFS)"
        "</span>"
        '<span class="qttt-legend-item">'
        '<span class="qttt-swatch qttt-swatch-win"></span>'
        "Winning Line"
        "</span>"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_board_column(engine: GameEngine) -> None:
    """Render the fixed-position 3x3 interactive board and player badges in the left column."""
    selected_cells: list[int] = list(st.session_state["selected_cells"])
    board_info = build_board_representation(engine.state, selected_cells=selected_cells)
    connections = build_board_connections(engine.state)
    svg_markup = build_board_svg_markup(
        board_info,
        connections,
        selected_cells=selected_cells,
    )
    st.markdown(_build_board_overlay_css(encode_svg_data_uri(svg_markup)), unsafe_allow_html=True)
    st.markdown(_build_tile_state_css(board_info, selected_cells), unsafe_allow_html=True)

    with st.container(**_BOARD_CONTAINER_KWARGS):
        st.markdown('<span class="qttt-board-flag"></span>', unsafe_allow_html=True)
        for row in range(3):
            cols = st.columns(3, gap="small")
            for col in range(3):
                cell_info = board_info[row * 3 + col]
                sel_order = (
                    selected_cells.index(cell_info.index) + 1
                    if cell_info.index in selected_cells
                    else None
                )
                tile_label = _format_tile_label(
                    cell_info,
                    selection_order=sel_order,
                    forced_turn=engine.is_forced_classical_turn,
                    game_over=engine.state.is_game_over,
                )
                with cols[col]:
                    st.button(
                        tile_label,
                        key=f"cell_btn_{cell_info.index}",
                        type="primary" if cell_info.is_selected else "secondary",
                        disabled=not cell_info.is_selectable,
                        on_click=_toggle_cell_selection,
                        args=(cell_info.index,),
                        **_BUTTON_STRETCH_KWARGS,
                    )

    _render_board_legend()
    _render_player_summary_cards(engine)


def _render_move_controls(engine: GameEngine) -> None:
    """Render Slot 1 / Slot 2 move controls, action buttons, and feedback inside right column."""
    selected_cells: list[int] = list(st.session_state["selected_cells"])
    current = engine.state.current_player

    if engine.state.is_game_over:
        wr = engine.state.win_result
        score_text = f"Scores — X: {wr.scores[Player.X]:.1f} | O: {wr.scores[Player.O]:.1f}"
        if wr.status is GameStatus.DRAW:
            st.info(f"**{wr.reason}** ({score_text})")
        else:
            winner_player = Player.X if wr.status is GameStatus.X_WIN else Player.O
            win_lines = wr.winning_lines.get(winner_player, ())
            lines_text = ", ".join(str(line) for line in win_lines) if win_lines else "—"
            st.success(
                f"**Winner: Player {winner_player.value}** • **Winning Line(s): `{lines_text}`** — "
                f"{wr.reason} ({score_text})"
            )
        st.button(
            "↻ Restart Game",
            key="main_restart_btn",
            on_click=_restart_game,
            **_BUTTON_STRETCH_KWARGS,
        )
    elif engine.is_forced_classical_turn:
        final_cell = engine.state.uncollapsed_cells[0]
        st.info(
            f"**Forced Classical 9th Move Required:** Only **Cell {final_cell}** remains uncollapsed, "
            "so two distinct cells cannot be selected for superposition. "
            f"Player **{current.value}** must claim Cell {final_cell} classically (no ancilla allocated)."
        )
        c_claim, c_restart = st.columns([2, 1], gap="small")
        with c_claim:
            st.button(
                f"Claim Final Cell #{final_cell} ({current.value}{engine.state.next_move_id})",
                key="forced_classical_btn",
                type="primary",
                on_click=_submit_forced_classical_move,
                args=(final_cell,),
                **_BUTTON_STRETCH_KWARGS,
            )
        with c_restart:
            st.button(
                "↻ Restart",
                key="inline_restart_btn",
                on_click=_restart_game,
                **_BUTTON_STRETCH_KWARGS,
            )
    else:
        slot1_label = f"Slot 1: Cell #{selected_cells[0]}" if len(selected_cells) >= 1 else "Slot 1: Empty"
        slot2_label = f"Slot 2: Cell #{selected_cells[1]}" if len(selected_cells) == 2 else "Slot 2: Empty"
        slot1_cls = "slot1-filled" if len(selected_cells) >= 1 else ""
        slot2_cls = "slot2-filled" if len(selected_cells) == 2 else ""

        if len(selected_cells) == 2:
            instruction = f"Ready to submit quantum move {current.value}{engine.state.next_move_id}."
        elif len(selected_cells) == 1:
            instruction = "Select 1 more uncollapsed cell on the board for Slot 2."
        else:
            instruction = "Select 2 uncollapsed cells on the board."

        sel_display = (
            "None"
            if not selected_cells
            else " ↔ ".join(f"Cell {idx}" for idx in selected_cells)
        )

        st.markdown(
            '<div class="qttt-card-box">'
            '<div class="qttt-slots-row">'
            f'<span class="qttt-slot-chip {slot1_cls}">{html.escape(slot1_label)}</span>'
            '<span style="color:#8B7863;font-weight:700;">⇄</span>'
            f'<span class="qttt-slot-chip {slot2_cls}">{html.escape(slot2_label)}</span>'
            "</div>"
            f'<p class="qttt-instruction-line">{html.escape(instruction)}</p>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(f"**Player {current.value} Selection:** `{sel_display}`")

        b_submit, b_clear, b_restart = st.columns([1.4, 0.85, 0.75], gap="small")
        with b_submit:
            st.button(
                "Submit Quantum Move",
                key="submit_quantum_btn",
                type="primary",
                disabled=len(selected_cells) != 2,
                on_click=_submit_quantum_move,
                **_BUTTON_STRETCH_KWARGS,
            )
        with b_clear:
            st.button(
                "Clear Selection",
                key="clear_sel_btn",
                disabled=len(selected_cells) == 0,
                on_click=_clear_selection,
                **_BUTTON_STRETCH_KWARGS,
            )
        with b_restart:
            st.button(
                "Restart",
                key="inline_restart_btn",
                on_click=_restart_game,
                **_BUTTON_STRETCH_KWARGS,
            )

    if st.session_state["last_error"]:
        st.error(st.session_state["last_error"])
    elif st.session_state["last_notice"]:
        st.info(st.session_state["last_notice"])
        st.session_state["last_notice"] = None


def _render_navigation_menu() -> str:
    """Render 8 rounded selectable navigation box cards below move controls."""
    active_view: str = st.session_state.get("active_view", "circuit")
    st.markdown(_build_nav_state_css(active_view), unsafe_allow_html=True)
    st.markdown('<div class="qttt-section-label">Quantum Table Inspector</div>', unsafe_allow_html=True)

    with st.container(**_NAV_CONTAINER_KWARGS):
        for view_key, label in _NAV_ITEMS:
            display_label = f"● {label}" if view_key == active_view else label
            st.button(
                display_label,
                key=f"nav_btn_{view_key}",
                on_click=_set_active_view_callback,
                args=(view_key,),
                **_BUTTON_STRETCH_KWARGS,
            )
    return active_view


def _render_collapse_tab(engine: GameEngine) -> None:
    """Render Before/After Measurement visualization and classical BFS cascade log."""
    st.subheader("Measurement & Collapse Log")
    if not engine.state.collapse_history:
        st.info(
            "No cycle collapses have occurred yet. When quantum moves form a cycle in the "
            "move-constraint graph, a 1-shot Qiskit StatevectorSampler measurement resolves the trigger move."
        )
        return

    summaries = format_collapse_history(engine.state.collapse_history, engine.state.moves)
    latest = summaries[-1]
    latest_event = engine.state.collapse_history[-1]
    comparison = _get_cached_collapse_comparison(engine)

    st.markdown(f"**Latest Collapse:** {latest.headline}")
    st.caption(f"Triggering Move: {latest.trigger_description}")

    if comparison is not None:
        st.markdown("##### Before vs. After Measurement")
        before_col, after_col = st.columns(2)
        with before_col:
            st.info(
                "**BEFORE MEASUREMENT (Quantum Pre-Collapse State)**\n\n"
                f"- Trigger Ancilla: `move[{comparison.ancilla_index}]` "
                f"({comparison.pre_distribution.num_qubits} qubits total)\n"
                f"- Outcome `|0⟩ → Cell {comparison.cell_a}`: **P = {comparison.pre_trigger_prob_0:.4f}**\n"
                f"- Outcome `|1⟩ → Cell {comparison.cell_b}`: **P = {comparison.pre_trigger_prob_1:.4f}**\n"
                f"- Active non-zero basis states: {comparison.pre_distribution.nonzero_basis_count}"
            )
        with after_col:
            st.success(
                "**AFTER MEASUREMENT (One-Shot Sample: `shots=1`)**\n\n"
                f"- Sampled Ancilla Bit: **`|{comparison.sampled_bit}⟩`** (`shots=1`)\n"
                f"- Trigger Move #{comparison.trigger_move_id} Assigned To: **Cell {comparison.collapsed_cell}**\n"
                f"- Post-Collapse Circuit Qubits: {comparison.post_distribution.num_qubits} "
                f"(non-zero states: {comparison.post_distribution.nonzero_basis_count})"
            )

        st.plotly_chart(
            build_before_after_trigger_chart(comparison),
            key=f"before_after_chart_{len(engine.state.collapse_history)}",
        )
        st.caption(f"**Circuit Reconstruction Note:** {comparison.reconstruction_note}")

    q_col, c_col = st.columns(2)
    with q_col:
        st.success(f"**QUANTUM: Trigger Measurement (`shots=1`)**\n\n{latest.quantum_measurement_text}")
    with c_col:
        cascade_md = "\n".join(f"- {item}" for item in latest.cascade_items)
        st.warning(f"**CLASSICAL: Deterministic BFS Cascade**\n\n{cascade_md}")

    st.markdown("**Final Collapsed Marks:** " + ", ".join(f"`{m}`" for m in latest.final_collapsed_marks))

    if comparison is not None:
        with st.expander("Before vs. After Circuit Text Comparison", expanded=False):
            st.markdown("**Pre-Measurement Quantum Circuit:**")
            st.code(build_circuit_text(comparison.pre_circuit), language="text")
            st.markdown("**Measured Circuit (`shots=1` on `collapse_bit`):**")
            st.code(latest_event.quantum_measurement.measurement_circuit_text or "Unavailable", language="text")
            st.markdown("**Post-Collapse Reconstructed Circuit:**")
            st.code(build_circuit_text(comparison.post_circuit), language="text")

    if len(summaries) > 1:
        with st.expander(f"Previous Collapse Events ({len(summaries) - 1})", expanded=False):
            for idx, summary in enumerate(reversed(summaries[:-1]), start=1):
                st.markdown(f"**Collapse #{len(summaries) - idx}**")
                st.markdown(summary.markdown_summary)
                st.divider()


def _render_circuit_tab(engine: GameEngine) -> None:
    """Render Qiskit circuit visualization with fold control and ASCII fallback."""
    st.subheader("Quantum Circuit")
    compat = engine.quantum_engine.compatibility_report
    qiskit_ver = compat.qiskit_version if compat else "2.x"
    num_ancillas = len([m for m in engine.state.moves if not m.is_classical_forced])
    st.caption(
        f"Qiskit {qiskit_ver} • {build_circuit_register_summary(engine.current_circuit)} • "
        f"Board register `cell[0..8]` vs. Move ancilla register `move` ({num_ancillas} allocated, max 9)."
    )

    fold_choice = st.selectbox(
        "Circuit Line Folding (for larger circuits)",
        options=[24, 32, 48, -1],
        index=0,
        format_func=lambda f: "No folding (-1)" if f == -1 else f"Fold after {f} layers",
        key="circuit_fold_choice",
    )

    render_res = build_circuit_figure(
        engine.current_circuit,
        title="Active Quantum Tic-Tac-Toe Circuit (cell=Board, move=Ancillas)",
        fold=fold_choice,
    )
    if render_res.warning_message:
        st.warning(render_res.warning_message)
    st.pyplot(render_res.figure, clear_figure=True)
    plt.close(render_res.figure)

    with st.expander("ASCII Text Circuit View (Always Available)", expanded=False):
        st.code(build_circuit_text(engine.current_circuit), language="text")


def _render_probabilities_tab(engine: GameEngine) -> None:
    """Render actual statevector basis-state and move-marginal probability visualizations."""
    st.subheader("Quantum State Probabilities")
    dist = _get_cached_distribution(engine)
    if dist is None:
        st.info("Quantum circuit is not initialized.")
        return

    m1, m2 = st.columns(2)
    m1.metric("Normalization ∑|αᵢ|²", f"{dist.normalization_sum:.8f}")
    m2.metric("Board / Ancilla Qubits", f"{dist.num_board_qubits} / {dist.num_ancilla_qubits}")
    m3, m4 = st.columns(2)
    m3.metric("Non-Zero Basis States", dist.nonzero_basis_count)
    m4.metric("Active Quantum Moves", len(engine.state.active_move_ids))

    show_all = st.checkbox(
        f"Show all {dist.nonzero_basis_count} non-zero basis states (default shows top 12)",
        value=False,
        key="show_all_basis_states",
    )
    max_display = dist.nonzero_basis_count if show_all else 12

    st.plotly_chart(
        build_state_probability_chart(dist, max_bars=max(1, max_display)),
        key="state_prob_chart",
    )

    display_entries = dist.all_basis_states if show_all else dist.top_basis_states
    table_rows = [
        {
            "Basis |bitstring⟩": f"|{entry.full_bitstring}⟩",
            "Board |1⟩ Cells": (
                ", ".join(str(c) for c in entry.occupied_cells) if entry.occupied_cells else "None"
            ),
            "Move Ancilla Bits": (
                ", ".join(f"move[{a}]={b}" for a, b in entry.ancilla_bits)
                if entry.ancilla_bits
                else "None"
            ),
            "Amplitude": f"{entry.amplitude_real:+.4f}{entry.amplitude_imag:+.4f}i",
            "Probability |α|²": round(entry.probability, 6),
        }
        for entry in display_entries
    ]
    with st.expander(f"Basis-State Probability Table ({len(table_rows)} shown)", expanded=False):
        st.dataframe(table_rows, hide_index=True)

    st.divider()
    active_moves = _get_active_quantum_moves(engine)
    if active_moves:
        st.markdown("##### Selected Active Move Assignment & Parity Marginals")
        st.caption(
            "Derived directly from the current statevector. Ancilla marginals show move branch weights, "
            "while board `(cell_a, cell_b)` marginals reveal mod-2 parity correlations (`00`/`11`) when moves overlap."
        )
        move_ids = [m.move_id for m in active_moves]
        move_map = {m.move_id: m for m in active_moves}
        chosen_id = st.selectbox(
            "Inspect Active Move",
            options=move_ids,
            format_func=lambda mid: (
                f"Move #{mid} ({move_map[mid].player.value}: Cell {move_map[mid].cell_a} ↔ {move_map[mid].cell_b})"
            ),
            key="prob_inspect_move_id",
        )
        breakdown = compute_active_move_breakdown(dist, move_map[chosen_id])
        st.plotly_chart(build_move_assignment_chart(breakdown), key="active_move_marginal_chart")
    else:
        st.info("No active uncollapsed quantum moves currently exist; all board qubits are in classical basis states.")

    st.plotly_chart(build_cell_occupancy_chart(dist), key="cell_occupancy_chart")


def _render_experiment_tab(engine: GameEngine) -> None:
    """Render self-contained Experiment Mode controls and sampling statistics."""
    st.subheader("Quantum Measurement Experiment Dashboard")
    st.caption(
        "Sample an active quantum move repeatedly using Qiskit StatevectorSampler "
        "without altering the current game state."
    )

    active_moves = _get_active_quantum_moves(engine)
    if not active_moves:
        st.info("Play a quantum move on the board to select an active move for repeated sampling.")
    else:
        move_ids = [m.move_id for m in active_moves]
        move_labels = {
            m.move_id: f"Move #{m.move_id} ({m.player.value}: Cell {m.cell_a} ↔ {m.cell_b}, anc[{m.ancilla_index}])"
            for m in active_moves
        }
        e_move_col, e_shots_col = st.columns([1.4, 1.0], gap="small")
        with e_move_col:
            st.selectbox(
                "Active Move to Sample",
                options=move_ids,
                format_func=lambda mid: move_labels[mid],
                key="exp_move_id",
            )
        with e_shots_col:
            st.selectbox(
                "Measurement Shots",
                options=list(VALID_EXPERIMENT_SHOTS),
                index=2,
                key="exp_shots",
            )

        exp_use_seed = st.checkbox("Use fixed experiment seed", key="exp_use_seed")
        if exp_use_seed:
            st.number_input(
                "Experiment Seed",
                min_value=0,
                max_value=2_000_000_000,
                value=123,
                step=1,
                key="exp_seed_val",
            )
        st.button(
            "▶️ Run Sampling Experiment",
            key="run_exp_btn",
            type="primary",
            on_click=_run_experiment_callback,
            **_BUTTON_STRETCH_KWARGS,
        )

    if st.session_state["experiment_error"]:
        st.error(st.session_state["experiment_error"])

    result: SamplingExperimentResult | None = st.session_state.get("last_experiment")
    if result is None:
        return

    exp_turn = st.session_state.get("last_experiment_turn")
    if exp_turn != len(engine.state.history):
        st.warning(
            f"This experiment was captured at Turn {exp_turn} (the game is now at Turn {len(engine.state.history)}). "
            "Re-run to sample the latest circuit."
        )

    s1, s2, s3 = st.columns(3)
    s1.metric("Total Shots", result.shots)
    s2.metric("Max |Δp| Error", f"{result.max_absolute_error:.4f}")
    s3.metric("1σ Std Error √(pq/N)", f"{result.standard_error:.4f}")
    s4, s5 = st.columns(2)
    s4.metric("Theory Norm ∑|α|²", f"{result.theoretical_normalization:.6f}")
    s5.metric("Empirical Norm ∑p̂", f"{result.empirical_normalization:.6f}")

    st.plotly_chart(build_experiment_counts_chart(result), key="exp_counts_chart")
    st.plotly_chart(build_experiment_comparison_chart(result), key="exp_compare_chart")

    stats_rows = [
        {
            "Outcome": f"|0⟩ → Cell {result.cell_a}",
            "Measured Count": result.counts["0"],
            "Empirical Prob": round(result.empirical_probs["0"], 5),
            "Theoretical Prob": round(result.theoretical_probs["0"], 5),
            "Absolute Error |Δp|": round(result.absolute_errors["0"], 5),
        },
        {
            "Outcome": f"|1⟩ → Cell {result.cell_b}",
            "Measured Count": result.counts["1"],
            "Empirical Prob": round(result.empirical_probs["1"], 5),
            "Theoretical Prob": round(result.theoretical_probs["1"], 5),
            "Absolute Error |Δp|": round(result.absolute_errors["1"], 5),
        },
    ]
    st.dataframe(stats_rows, hide_index=True)

    st.info(
        "**Statistical Sampling Variation:** Each measurement shot is an independent Bernoulli trial governed "
        f"by the Born-rule marginal probability (Qiskit {result.qiskit_version} `StatevectorSampler`). "
        f"For $N = {result.shots}$ shots, the theoretical binomial standard error is "
        f"$\\sigma = \\sqrt{{p(1-p)/N}} \\approx {result.standard_error:.4f}$. Increasing the shot count "
        "from 100 to 5000 reduces sampling noise by roughly $\\sqrt{50} \\approx 7.1\\times$, converging empirical "
        "frequencies toward the exact statevector probability."
    )


def _render_move_graph_tab(engine: GameEngine) -> None:
    """Render NetworkX constraint graph and latest cycle highlight."""
    st.subheader("Move Graph")
    latest_collapse = engine.state.history[-1].collapse_event if engine.state.history else None
    highlight_cycle = (
        latest_collapse.cascade_resolution.cycle_move_ids if latest_collapse is not None else None
    )
    st.caption(
        "Nodes represent board cells (0–8) and edges represent quantum moves. "
        "Solid forest-green (X) and terracotta (O) lines show active superpositions; "
        "dotted taupe lines are past collapsed moves; crimson highlights the latest cycle."
    )
    graph_fig = build_move_graph_figure(
        graph=engine.graph_engine.graph,
        moves=engine.state.moves,
        cells=engine.state.cells,
        highlight_cycle=highlight_cycle,
    )
    st.plotly_chart(graph_fig, key="move_constraint_graph")


def _render_quantum_vs_classical_tab() -> None:
    """Clearly separate quantum operations from classical operations in the application."""
    st.subheader("Quantum vs. Classical Operation Separation")
    q_col, c_col = st.columns(2)
    with q_col:
        st.success(
            """
### ⚛️ Quantum Operations (`quantum_tic_tac_toe/quantum_engine.py`, Qiskit 2.x)
- **Circuit Preparation:** Initializes 9 board qubits (`cell[0..8]`) and up to 9 move ancillas (`move[0..8]`).
- **Superposition:** Applies Hadamard gates (`H`) to active move ancillas.
- **Entanglement / Coupling:** Applies Pauli-`X` and `CNOT` (`CX`) gates from ancillas onto target board qubits.
- **Statevector Probabilities:** Computes exact Born-rule probabilities $|\\alpha_i|^2$ from `Statevector.from_instruction`.
- **Trigger Measurement & Sampling:** Runs `StatevectorSampler` (`shots=1` in gameplay; `100–5000` in Experiment Mode) to sample `collapse_bit` on the trigger ancilla.
            """
        )
    with c_col:
        st.warning(
            """
### 🧮 Classical Operations (`graph_engine.py`, `game_engine.py`)
- **Cycle Detection:** Searches the `networkx.MultiGraph` for 2-cycles and $L \\ge 3$ cycles after each move.
- **BFS Cascade Resolution:** Propagates deterministic spanning-tree assignments (`one mark per cell`) across the remaining component after the trigger measurement.
- **Board State Updates:** Clears spooky marks and writes permanent `CollapsedMark`s.
- **Winner / Draw Detection:** Checks all 8 `WIN_LINES` over collapsed marks and resolves simultaneous wins by smallest max `move_id`.
- **Post-Collapse Circuit Reconstruction:** Rebuilds a static circuit with `X` gates for collapsed cells/ancillas (since `StatevectorSampler` has no mid-circuit measurements).
            """
        )


def _render_history_tab(engine: GameEngine) -> None:
    """Render chronological move and collapse timeline."""
    st.subheader("Game History")
    if not engine.state.history:
        st.info("No moves played yet.")
        return

    for snap in engine.state.history:
        move = snap.move
        mark_str = format_move_subscript(move.player, move.move_id)
        if move.is_classical_forced:
            move_desc = f"Forced classical move on **Cell {move.cell_a}** (no ancilla)"
        else:
            move_desc = f"Cells **{move.cell_a} ↔ {move.cell_b}** (`anc[{move.ancilla_index}]`)"

        collapse_badge = (
            f" — 💥 **Collapsed** ({len(snap.collapse_event.assignments)} moves resolved)"
            if snap.collapse_event is not None
            else ""
        )
        st.markdown(
            f"**Turn {snap.turn_number}:** Player **{move.player.value}** (`{mark_str}`) • "
            f"{move_desc}{collapse_badge} • Status: `{snap.status_after.value}`"
        )


def _render_educational_tab() -> None:
    """Render concise educational explanations matching the implemented circuit."""
    st.subheader("Quantum Guide")
    with st.expander("What is a qubit?", expanded=True):
        st.markdown(
            "A **qubit** is a two-level quantum bit whose state is a unit vector in $\\mathbb{C}^2$ spanned by "
            "$|0\\rangle$ and $|1\\rangle$. Here, `cell[0..8]` track board occupancy and `move[k]` tracks the binary "
            "branch choice (`0 → cell_a`, `1 → cell_b`) of quantum move $k$."
        )
    with st.expander("What is superposition?"):
        st.markdown(
            "**Superposition** means a quantum system exists in a linear combination "
            "$|\\psi\\rangle = \\alpha|0\\rangle + \\beta|1\\rangle$ with $|\\alpha|^2 + |\\beta|^2 = 1$ until measured. "
            "Before collapse, an active move is simultaneously associated with both selected cells."
        )
    with st.expander("What does a Hadamard gate (H) do?"):
        st.markdown(
            "The **Hadamard gate** maps $|0\\rangle \\mapsto \\frac{|0\\rangle + |1\\rangle}{\\sqrt{2}}$. "
            "Every quantum move begins by applying `qc.h(anc_qubit)` so its ancilla starts in an equal 50/50 superposition."
        )
    with st.expander("What does a CNOT gate (CX) do?"):
        st.markdown(
            "The **Controlled-NOT (CNOT)** gate flips a target qubit if and only if the control qubit is $|1\\rangle$. "
            "Combined with `qc.x(cell[a])`, `qc.cx(anc, cell[a])` and `qc.cx(anc, cell[b])` produce "
            "$\\frac{1}{\\sqrt{2}}(|0\\rangle_a|10\\rangle_{AB} + |1\\rangle_a|01\\rangle_{AB})$ on empty cells, "
            "and accumulate mod-2 XOR parity across shared cells when moves overlap."
        )
    with st.expander("What is measurement?"):
        st.markdown(
            "**Measurement** projects a quantum state onto a classical basis bit (`0` or `1`). "
            "When a cycle forms, `StatevectorSampler` appends a terminal `measure(anc, collapse_bit)` and executes `shots=1`."
        )
    with st.expander("What is the Born rule?"):
        st.markdown(
            "The **Born rule** states that measuring basis outcome $|x\\rangle$ occurs with probability "
            "$P(x) = |\\alpha_x|^2$, where $\\sum_x |\\alpha_x|^2 = 1$. You can test this convergence live in the "
            "**Experiment Dashboard** across 100 to 5000 shots."
        )
    with st.expander("Quantum measurement vs. classical BFS cascade"):
        st.markdown(
            "Only **one** qubit—the cycle-closing move's ancilla—undergoes actual Born-rule quantum measurement (`shots=1`). "
            "Once that cell is claimed, the rest of the cyclic component is forced **classically and deterministically** "
            "by Breadth-First Search on the NetworkX spanning tree so no two marks ever occupy the same cell."
        )


def _render_active_analytics_panel(engine: GameEngine, active_view: str) -> None:
    """Render the active analytics module inside the right column."""
    view_handlers = {
        "circuit": _render_circuit_tab,
        "probabilities": _render_probabilities_tab,
        "collapse": _render_collapse_tab,
        "experiment": _render_experiment_tab,
        "graph": _render_move_graph_tab,
        "separation": lambda _eng: _render_quantum_vs_classical_tab(),
        "history": _render_history_tab,
        "guide": lambda _eng: _render_educational_tab(),
    }
    handler = view_handlers.get(active_view, _render_circuit_tab)
    with st.container(**_ANALYTICS_CONTAINER_KWARGS):
        handler(engine)


def _render_game_screen(engine: GameEngine) -> None:
    """Render the two-column cozy board-game layout."""
    _render_game_header(engine)
    left_col, right_col = st.columns([1.0, 1.25], gap="large")

    with left_col:
        _render_board_column(engine)

    with right_col:
        _render_move_controls(engine)
        active_view = _render_navigation_menu()
        _render_active_analytics_panel(engine, active_view)


def main() -> None:
    """Run the Quantum Tic-Tac-Toe Streamlit application."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    _ensure_session_state()
    engine = _get_engine()

    _render_sidebar(engine)
    if st.session_state.get("screen", "welcome") == "welcome":
        _render_welcome_screen(engine)
    else:
        _render_game_screen(engine)


if __name__ == "__main__":
    main()
