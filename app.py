"""Interactive Streamlit application for Project 16: Quantum Tic-Tac-Toe."""

from __future__ import annotations

import html

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from qttt.game_engine import GameEngine
from qttt.models import GameStatus, Player, QTTTError, QuantumMove
from qttt.quantum_analytics import (
    VALID_EXPERIMENT_SHOTS,
    BeforeAfterCollapseComparison,
    QuantumStateDistribution,
    SamplingExperimentResult,
    build_before_after_collapse_comparison,
    compute_active_move_breakdown,
    extract_state_distribution,
    run_sampling_experiment,
)
from qttt.visualization import (
    CellDisplayInfo,
    build_before_after_trigger_chart,
    build_board_representation,
    build_cell_occupancy_chart,
    build_circuit_figure,
    build_circuit_register_summary,
    build_circuit_text,
    build_experiment_comparison_chart,
    build_experiment_counts_chart,
    build_move_assignment_chart,
    build_move_graph_figure,
    build_state_probability_chart,
    format_collapse_history,
    format_move_subscript,
)

st.set_page_config(
    page_title="Quantum Tic-Tac-Toe",
    page_icon="⚛️",
    layout="wide",
)

_CUSTOM_CSS = """
<style>
div.stButton > button {
    width: 100%;
    border-radius: 8px;
}

/* Connected 3x3 Tic-Tac-Toe board scoped strictly to the container holding .qttt-board-flag */
div[data-testid="stVerticalBlock"]:has(.qttt-board-flag):not(:has(div[data-testid="stVerticalBlock"] .qttt-board-flag)) {
    max-width: 450px;
    width: 100%;
    margin: 0.5rem auto 1rem auto;
    border: 3px solid #1E293B;
    border-radius: 12px;
    overflow: hidden;
    gap: 0 !important;
    background-color: #1E293B;
    box-shadow: 0 10px 25px rgba(15, 23, 42, 0.10);
}

/* Hide the marker element row inside the board container so it adds zero height */
div[data-testid="stVerticalBlock"]:has(.qttt-board-flag):not(:has(div[data-testid="stVerticalBlock"] .qttt-board-flag)) > div:has(.qttt-board-flag) {
    display: none !important;
}

/* Keep the 3 columns strictly 3-across with zero gap so tiles touch seamlessly */
div[data-testid="stVerticalBlock"]:has(.qttt-board-flag):not(:has(div[data-testid="stVerticalBlock"] .qttt-board-flag)) div[data-testid="stHorizontalBlock"] {
    gap: 0 !important;
    flex-wrap: nowrap !important;
}

div[data-testid="stVerticalBlock"]:has(.qttt-board-flag):not(:has(div[data-testid="stVerticalBlock"] .qttt-board-flag)) div[data-testid="column"],
div[data-testid="stVerticalBlock"]:has(.qttt-board-flag):not(:has(div[data-testid="stVerticalBlock"] .qttt-board-flag)) div[data-testid="stColumn"] {
    flex: 1 1 0 !important;
    min-width: 0 !important;
    padding: 0 !important;
}

div[data-testid="stVerticalBlock"]:has(.qttt-board-flag):not(:has(div[data-testid="stVerticalBlock"] .qttt-board-flag)) div[data-testid="stButton"] {
    margin: 0 !important;
}

/* Square tile styling & shared grid lines for all 9 board buttons */
div[data-testid="stVerticalBlock"]:has(.qttt-board-flag):not(:has(div[data-testid="stVerticalBlock"] .qttt-board-flag)) div[data-testid="stButton"] > button {
    width: 100% !important;
    aspect-ratio: 1 / 1 !important;
    height: auto !important;
    min-height: 96px !important;
    border-radius: 0 !important;
    margin: 0 !important;
    padding: 8px 6px !important;
    border: 1px solid #64748B !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: background-color 0.15s ease, box-shadow 0.15s ease;
}

/* Base tile colors kept at minimal specificity so per-cell state CSS cleanly overrides them */
:where(div[data-testid="stVerticalBlock"]:has(.qttt-board-flag):not(:has(div[data-testid="stVerticalBlock"] .qttt-board-flag)) div[data-testid="stButton"]) > button {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
}

div[data-testid="stVerticalBlock"]:has(.qttt-board-flag):not(:has(div[data-testid="stVerticalBlock"] .qttt-board-flag)) div[data-testid="stButton"] > button:hover:not(:disabled):not([kind="primary"]) {
    background-color: #E2E8F0 !important;
}

div[data-testid="stVerticalBlock"]:has(.qttt-board-flag):not(:has(div[data-testid="stVerticalBlock"] .qttt-board-flag)) div[data-testid="stButton"] > button[kind="primary"] {
    background-color: #BAE6FD !important;
    color: #0C4A6E !important;
    box-shadow: inset 0 0 0 4px #0284C7 !important;
}

div[data-testid="stVerticalBlock"]:has(.qttt-board-flag):not(:has(div[data-testid="stVerticalBlock"] .qttt-board-flag)) div[data-testid="stButton"] > button:disabled {
    opacity: 1 !important;
    cursor: default !important;
}

div[data-testid="stVerticalBlock"]:has(.qttt-board-flag):not(:has(div[data-testid="stVerticalBlock"] .qttt-board-flag)) div[data-testid="stButton"] p {
    text-align: center !important;
    margin: 0 !important;
    line-height: 1.35 !important;
    font-size: 0.95rem !important;
    white-space: pre-line !important;
    word-break: break-word !important;
}
</style>
"""


def _ensure_session_state() -> None:
    """Initialize persistent Streamlit session state across reruns."""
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
    st.session_state["last_notice"] = "Game restarted."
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


def _format_tile_label(cell_info: CellDisplayInfo, forced_turn: bool, game_over: bool) -> str:
    """Format multi-line Markdown button text rendered inside a square board tile."""
    if cell_info.is_collapsed:
        owner = cell_info.owner.value if cell_info.owner is not None else "?"
        if cell_info.in_winning_line:
            return f"#{cell_info.index}  \n**{owner}** ★  \nWin ({cell_info.primary_label})"
        return f"#{cell_info.index}  \n**{owner}**  \n({cell_info.primary_label})"

    if cell_info.is_selected:
        if cell_info.status == "spooky":
            return f"✓ #{cell_info.index}  \n**{cell_info.primary_label}**  \nSelected"
        return f"✓ #{cell_info.index}  \nSelected"

    if cell_info.status == "spooky":
        return f"#{cell_info.index}  \n**{cell_info.primary_label}**  \nQuantum"

    if game_over:
        return f"#{cell_info.index}  \n—  \nEmpty"

    if forced_turn:
        return f"#{cell_info.index}  \nFinal Cell"

    return f"#{cell_info.index}  \nAvailable"


def _build_tile_state_css(board_info: list[CellDisplayInfo]) -> str:
    """Generate per-cell tile CSS rules for collapsed X/O, winning, spooky, and selected states."""
    scope = (
        'div[data-testid="stVerticalBlock"]:has(.qttt-board-flag)'
        ':not(:has(div[data-testid="stVerticalBlock"] .qttt-board-flag))'
    )
    rules: list[str] = []
    for cell_info in board_info:
        selector = f"{scope} .st-key-cell_btn_{cell_info.index} button"
        if cell_info.in_winning_line:
            rules.append(
                f"{selector} {{ background-color: #DCFCE7 !important; color: #14532D !important; "
                "box-shadow: inset 0 0 0 3px #16A34A !important; }"
            )
        elif cell_info.is_collapsed:
            if cell_info.owner is Player.X:
                rules.append(
                    f"{selector} {{ background-color: #DBEAFE !important; color: #1E3A8A !important; }}"
                )
            else:
                rules.append(
                    f"{selector} {{ background-color: #FFEDD5 !important; color: #9A3412 !important; }}"
                )
        elif cell_info.is_selected:
            rules.append(
                f"{selector} {{ background-color: #BAE6FD !important; color: #0C4A6E !important; "
                "box-shadow: inset 0 0 0 4px #0284C7 !important; }}"
            )
        elif cell_info.status == "spooky":
            rules.append(
                f"{selector} {{ background-color: #ECFEFF !important; color: #155E75 !important; }}"
            )
    return "<style>\n" + "\n".join(rules) + "\n</style>"


def _render_sidebar(engine: GameEngine) -> None:
    """Render game controls, Experiment Mode launcher, and rules in sidebar."""
    with st.sidebar:
        st.header("Controls & Rules")
        st.button("🔄 Restart Game", key="sidebar_restart_btn", on_click=_restart_game)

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
        st.subheader("🧪 Quantum Experiment Mode")
        st.caption(
            "Sample an active quantum move repeatedly using Qiskit StatevectorSampler "
            "without altering the current game state."
        )
        active_moves = _get_active_quantum_moves(engine)
        if not active_moves:
            st.info("Play a quantum move to select an active move for repeated sampling.")
        else:
            move_ids = [m.move_id for m in active_moves]
            move_labels = {
                m.move_id: f"Move #{m.move_id} ({m.player.value}: Cell {m.cell_a} ↔ {m.cell_b}, anc[{m.ancilla_index}])"
                for m in active_moves
            }
            st.selectbox(
                "Active Move to Sample",
                options=move_ids,
                format_func=lambda mid: move_labels[mid],
                key="exp_move_id",
            )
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
            )

        if st.session_state["experiment_error"]:
            st.error(st.session_state["experiment_error"])

        st.divider()
        with st.expander("How Quantum Tic-Tac-Toe Works", expanded=False):
            st.markdown(
                """
1. **Quantum Moves:** Select **two distinct uncollapsed cells** to create a superposition (`H`, `X`, `CX`) on a move ancilla coupled to those two board qubits.
2. **Cycles & Collapse:** When moves form a cycle in the NetworkX constraint graph:
   - **Quantum Measurement:** `StatevectorSampler` (`shots=1`) samples the trigger ancilla.
   - **Classical BFS Cascade:** Remaining edges in that cyclic component are forced deterministically to unique cells.
3. **Forced 9th Classical Move:** When 1 uncollapsed cell remains, the active player claims it classically without a new ancilla.
4. **Simultaneous-Win Tie-Breaker:** If a collapse completes lines for both X and O, the line with the **smallest maximum `move_id`** wins (`1.0` vs `0.5`).
                """
            )


def _render_header(engine: GameEngine) -> None:
    """Render title, overview, status metrics, and win/draw banner."""
    st.title("⚛️ Quantum Tic-Tac-Toe")
    st.caption(
        "Two-player turn-based Quantum Tic-Tac-Toe powered by Qiskit 2.x StatevectorSampler, "
        "exact statevector probability analysis, NetworkX cycle detection, and BFS cascade collapse."
    )

    state = engine.state
    status_labels = {
        GameStatus.IN_PROGRESS: "In Progress",
        GameStatus.X_WIN: "Player X Wins!",
        GameStatus.O_WIN: "Player O Wins!",
        GameStatus.DRAW: "Draw",
    }

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Game Status", status_labels[state.win_result.status])
    c2.metric(
        "Current Turn",
        "—" if state.is_game_over else f"Player {state.current_player.value}",
    )
    c3.metric("Next Move #", "Done" if state.is_game_over else f"#{state.next_move_id}")
    c4.metric("Active Quantum Moves", len(state.active_move_ids))
    c5.metric("Collapsed Cells", f"{len(state.collapsed_cells)} / 9")

    if state.is_game_over:
        wr = state.win_result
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

    if st.session_state["last_error"]:
        st.error(st.session_state["last_error"])
    elif st.session_state["last_notice"]:
        st.info(st.session_state["last_notice"])
        st.session_state["last_notice"] = None


def _render_board_section(engine: GameEngine) -> None:
    """Render one connected square 3x3 interactive Tic-Tac-Toe board and move controls.

    Each cell is rendered directly as a square Streamlit button tile inside a
    3-column x 3-row layout (with zero nested `st.columns`).
    """
    st.subheader("Interactive 3×3 Quantum Board")
    selected_cells: list[int] = list(st.session_state["selected_cells"])
    board_info = build_board_representation(engine.state, selected_cells=selected_cells)
    st.markdown(_build_tile_state_css(board_info), unsafe_allow_html=True)

    with st.container():
        st.markdown('<span class="qttt-board-flag"></span>', unsafe_allow_html=True)
        for row in range(3):
            cols = st.columns(3, gap="small")
            for col in range(3):
                cell_info = board_info[row * 3 + col]
                tile_label = _format_tile_label(
                    cell_info,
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
                    )

    _render_move_controls(engine, selected_cells)


def _render_move_controls(engine: GameEngine, selected_cells: list[int]) -> None:
    """Render quantum two-cell submission controls or forced 9th move controls at top level."""
    if engine.state.is_game_over:
        c_left, c_mid, c_right = st.columns([0.55, 3.0, 0.55])
        with c_mid:
            st.markdown("**Game Complete.** Start a new match below.")
            st.button("🔄 Restart Game", key="main_restart_btn", on_click=_restart_game)
        return

    current = engine.state.current_player
    if engine.is_forced_classical_turn:
        final_cell = engine.state.uncollapsed_cells[0]
        c_left, c_mid, c_right = st.columns([0.55, 3.0, 0.55])
        with c_mid:
            st.info(
                f"**Forced Classical 9th Move Required:** Only **Cell {final_cell}** remains uncollapsed, "
                "so two distinct cells cannot be selected for a quantum superposition. "
                f"Player **{current.value}** must claim Cell {final_cell} classically (no new ancilla qubit is created)."
            )
            st.button(
                f"Claim Final Cell #{final_cell} as Player {current.value}",
                key="forced_classical_btn",
                type="primary",
                on_click=_submit_forced_classical_move,
                args=(final_cell,),
            )
        return

    sel_display = (
        "None"
        if not selected_cells
        else " ↔ ".join(f"Cell {idx}" for idx in selected_cells)
    )
    row_cols = st.columns([0.55, 1.45, 0.8, 0.75, 0.55])
    with row_cols[1]:
        st.markdown(f"**Player {current.value} Selection:** `{sel_display}`")
        st.button(
            f"Submit Quantum Move ({current.value}{engine.state.next_move_id})",
            key="submit_quantum_btn",
            type="primary",
            disabled=len(selected_cells) != 2,
            on_click=_submit_quantum_move,
        )
    with row_cols[2]:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        st.button(
            "Clear Selection",
            key="clear_sel_btn",
            disabled=len(selected_cells) == 0,
            on_click=_clear_selection,
        )
    with row_cols[3]:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        st.button("Restart", key="inline_restart_btn", on_click=_restart_game)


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
    """Render improved Qiskit circuit visualization with fold control and fallback."""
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
    dist = _get_cached_distribution(engine)
    if dist is None:
        st.info("Quantum circuit is not initialized.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Normalization ∑|αᵢ|²", f"{dist.normalization_sum:.8f}")
    m2.metric("Board / Ancilla Qubits", f"{dist.num_board_qubits} / {dist.num_ancilla_qubits}")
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
    """Render the Quantum Measurement Experiment Dashboard and statistics."""
    st.subheader("Quantum Measurement Experiment Dashboard")
    result: SamplingExperimentResult | None = st.session_state.get("last_experiment")
    if result is None:
        st.info(
            "Use the **Quantum Experiment Mode** controls in the left sidebar to choose an active move "
            "and shot count (`100`, `500`, `1000`, or `5000`), then click **Run Sampling Experiment**."
        )
        return

    exp_turn = st.session_state.get("last_experiment_turn")
    if exp_turn != len(engine.state.history):
        st.warning(
            f"This experiment was captured at Turn {exp_turn} (the game is now at Turn {len(engine.state.history)}). "
            "Re-run from the sidebar to sample the latest circuit."
        )

    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Total Shots", result.shots)
    s2.metric("Max |Δp| Error", f"{result.max_absolute_error:.4f}")
    s3.metric("1σ Std Error √(pq/N)", f"{result.standard_error:.4f}")
    s4.metric("Theory Norm ∑|α|²", f"{result.theoretical_normalization:.6f}")
    s5.metric("Empirical Norm ∑p̂", f"{result.empirical_normalization:.6f}")

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(build_experiment_counts_chart(result), key="exp_counts_chart")
    with c_right:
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


def _render_quantum_vs_classical_tab() -> None:
    """Clearly separate quantum operations from classical operations in the application."""
    st.subheader("Quantum vs. Classical Operation Separation")
    q_col, c_col = st.columns(2)
    with q_col:
        st.success(
            """
### ⚛️ Quantum Operations (`qttt/quantum_engine.py`, Qiskit 2.x)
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


def _render_educational_tab() -> None:
    """Render concise educational explanations matching the implemented circuit."""
    st.subheader("Interactive Quantum Computing Guide")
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


def _render_analytics_tabs(engine: GameEngine) -> None:
    """Render quantum visualizations, collapse logs, experiment dashboard, and history below board."""
    (
        tab_circuit,
        tab_probs,
        tab_collapse,
        tab_exp,
        tab_graph,
        tab_sep,
        tab_history,
        tab_guide,
    ) = st.tabs(
        [
            "🔌 Quantum Circuit",
            "📊 Quantum State Probabilities",
            "💥 Measurement & Collapse Log",
            "🧪 Experiment Dashboard",
            "🕸️ Move Graph",
            "⚖️ Quantum vs Classical",
            "📜 Game History",
            "🎓 Quantum Guide",
        ]
    )

    with tab_circuit:
        _render_circuit_tab(engine)

    with tab_probs:
        _render_probabilities_tab(engine)

    with tab_collapse:
        _render_collapse_tab(engine)

    with tab_exp:
        _render_experiment_tab(engine)

    latest_collapse = engine.state.history[-1].collapse_event if engine.state.history else None
    highlight_cycle = (
        latest_collapse.cascade_resolution.cycle_move_ids if latest_collapse is not None else None
    )

    with tab_graph:
        st.caption(
            "Nodes represent board cells (0–8) and edges represent quantum moves. "
            "Solid lines are active superpositions; dotted gray lines are past collapsed moves; "
            "red lines highlight the cycle from the latest collapse."
        )
        graph_fig = build_move_graph_figure(
            graph=engine.graph_engine.graph,
            moves=engine.state.moves,
            cells=engine.state.cells,
            highlight_cycle=highlight_cycle,
        )
        st.plotly_chart(graph_fig, key="move_constraint_graph")

    with tab_sep:
        _render_quantum_vs_classical_tab()

    with tab_history:
        st.subheader("Chronological Move & Collapse History")
        if not engine.state.history:
            st.info("No moves played yet.")
        else:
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

    with tab_guide:
        _render_educational_tab()


def main() -> None:
    """Run the Quantum Tic-Tac-Toe Streamlit application."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    _ensure_session_state()
    engine = _get_engine()

    _render_sidebar(engine)
    _render_header(engine)
    _render_board_section(engine)

    st.divider()
    _render_analytics_tabs(engine)


if __name__ == "__main__":
    main()
