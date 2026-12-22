"""Unit and rendering smoke tests for Stage 3 visualization helpers."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import matplotlib.figure
import matplotlib.pyplot as plt
import networkx as nx
import plotly.graph_objects as go
import pytest
from qiskit import QuantumCircuit

from quantum_tic_tac_toe.game_engine import GameEngine
from quantum_tic_tac_toe.graph_engine import EntanglementGraphEngine
from quantum_tic_tac_toe.models import (
    NUM_CELLS,
    CellState,
    CollapsedMark,
    GameState,
    GameStatus,
    Player,
    QuantumMove,
    SpookyMark,
    WinResult,
)
from quantum_tic_tac_toe.quantum_analytics import (
    build_before_after_collapse_comparison,
    compute_active_move_breakdown,
    extract_state_distribution,
    run_sampling_experiment,
)
from quantum_tic_tac_toe.visualization import (
    CONNECTION_ACTIVE_ENTANGLEMENT,
    CONNECTION_RESOLVED_COLLAPSED,
    CONNECTION_WINNING,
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
    format_collapse_event,
    format_collapse_history,
)


def test_empty_board_visualization() -> None:
    state = GameState()
    board = build_board_representation(state)
    assert len(board) == NUM_CELLS
    for idx, cell_info in enumerate(board):
        assert cell_info.index == idx
        assert cell_info.status == "empty"
        assert cell_info.primary_label == f"Cell {idx}"
        assert not cell_info.is_collapsed
        assert cell_info.is_selectable
        assert not cell_info.is_selected
        assert cell_info.owner is None
        assert not cell_info.in_winning_line


def test_active_spooky_marks_and_selection_visualization() -> None:
    state = GameState()
    state.cells[0].add_spooky_mark(SpookyMark(move_id=1, player=Player.X, partner_cell=4))
    state.cells[4].add_spooky_mark(SpookyMark(move_id=1, player=Player.X, partner_cell=0))
    state.cells[4].add_spooky_mark(SpookyMark(move_id=2, player=Player.O, partner_cell=8))

    board = build_board_representation(state, selected_cells=[4])
    assert board[0].status == "spooky"
    assert "X₁" in board[0].primary_label
    assert board[0].is_selectable
    assert not board[0].is_selected

    assert board[4].status == "spooky"
    assert "X₁" in board[4].primary_label
    assert "O₂" in board[4].primary_label
    assert board[4].move_ids == (1, 2)
    assert board[4].is_selected
    assert board[4].is_selectable


def test_collapsed_marks_and_winning_line_visualization() -> None:
    engine = GameEngine(sampler_seed=7, verify_quantum_backend=False)
    # Build a deterministic win on some line or manually inspect a collapsed board state
    state = GameState()
    state.cells[0].collapse(CollapsedMark(move_id=1, player=Player.X))
    state.cells[1].collapse(CollapsedMark(move_id=3, player=Player.X))
    state.cells[2].collapse(CollapsedMark(move_id=5, player=Player.X))
    state.cells[4].collapse(CollapsedMark(move_id=2, player=Player.O))

    board = build_board_representation(state, selected_cells=[0, 8])
    assert board[0].status == "collapsed"
    assert board[0].primary_label == "X₁"
    assert board[0].is_collapsed
    assert not board[0].is_selectable
    assert not board[0].is_selected  # collapsed cell cannot stay selected
    assert board[0].owner is Player.X

    assert board[4].status == "collapsed"
    assert board[4].primary_label == "O₂"
    assert board[4].owner is Player.O

    assert board[8].status == "empty"
    assert board[8].is_selected

    # Verify winning_lines highlighting using a completed GameEngine state
    engine.state.cells[0].collapse(CollapsedMark(move_id=1, player=Player.X))
    engine.state.cells[1].collapse(CollapsedMark(move_id=3, player=Player.X))
    engine.state.cells[2].collapse(CollapsedMark(move_id=5, player=Player.X))
    engine.state.win_result = engine._evaluate_winner()  # noqa: SLF001
    win_board = build_board_representation(engine.state)
    assert all(win_board[i].in_winning_line for i in (0, 1, 2))
    assert not win_board[3].in_winning_line

    # On a simultaneous win, only the tie-breaker winner's line should be highlighted
    sim_state = GameState()
    for idx, mid in ((0, 1), (1, 3), (2, 5)):
        sim_state.cells[idx].collapse(CollapsedMark(move_id=mid, player=Player.X))
    for idx, mid in ((3, 2), (4, 4), (5, 6)):
        sim_state.cells[idx].collapse(CollapsedMark(move_id=mid, player=Player.O))
    sim_state.win_result = WinResult(
        status=GameStatus.X_WIN,
        winning_lines={Player.X: ((0, 1, 2),), Player.O: ((3, 4, 5),)},
        scores={Player.X: 1.0, Player.O: 0.5},
        tie_breaker_max_move_id={Player.X: 5, Player.O: 6},
    )
    sim_board = build_board_representation(sim_state)
    assert all(sim_board[i].in_winning_line for i in (0, 1, 2))
    assert all(not sim_board[i].in_winning_line for i in (3, 4, 5))


def test_active_move_graph_and_cycle_highlighting() -> None:
    graph_engine = EntanglementGraphEngine()
    m1 = QuantumMove(move_id=1, ancilla_index=0, player=Player.X, cell_a=0, cell_b=2)
    m2 = QuantumMove(move_id=2, ancilla_index=1, player=Player.O, cell_a=2, cell_b=4)
    m3 = QuantumMove(move_id=3, ancilla_index=2, player=Player.X, cell_a=4, cell_b=0)

    assert graph_engine.add_quantum_move(m1) is None
    assert graph_engine.add_quantum_move(m2) is None
    cycle = graph_engine.add_quantum_move(m3)
    assert cycle is not None

    # Active graph without cycle highlight
    fig_plain = build_move_graph_figure(graph_engine.graph, [m1, m2, m3])
    assert isinstance(fig_plain, go.Figure)
    assert "not physical quantum entanglement" in fig_plain.layout.annotations[0].text.lower()
    assert any(trace.name == "Active X Move" for trace in fig_plain.data)

    # Graph with highlighted cycle traces
    fig_cycle = build_move_graph_figure(graph_engine.graph, [m1, m2, m3], highlight_cycle=cycle)
    assert isinstance(fig_cycle, go.Figure)
    highlighted_traces = [trace for trace in fig_cycle.data if trace.name == "Highlighted Cycle"]
    assert len(highlighted_traces) == 3  # all 3 cycle edges highlighted

    # Empty graph renders safely with guidance annotation
    empty_graph = EntanglementGraphEngine()
    fig_empty = build_move_graph_figure(empty_graph.graph, [])
    assert isinstance(fig_empty, go.Figure)
    assert len(fig_empty.layout.annotations) == 2


def test_circuit_figure_generation_and_empty_fallbacks() -> None:
    engine = GameEngine(sampler_seed=4, verify_quantum_backend=False)

    # Initial 9-qubit circuit
    res_init = build_circuit_figure(engine.current_circuit, title="Initial Circuit")
    assert isinstance(res_init.figure, matplotlib.figure.Figure)
    plt.close(res_init.figure)

    # Active circuit after quantum moves
    engine.play_quantum_move(0, 4)
    engine.play_quantum_move(4, 8)
    res_active = build_circuit_figure(engine.current_circuit, title="Active Circuit")
    assert isinstance(res_active.figure, matplotlib.figure.Figure)
    assert "cell" in build_circuit_text(engine.current_circuit)
    plt.close(res_active.figure)

    # Graceful empty / None handling
    res_none = build_circuit_figure(None)
    assert isinstance(res_none.figure, matplotlib.figure.Figure)
    assert not res_none.used_mpl_drawer
    plt.close(res_none.figure)

    empty_qc = QuantumCircuit(0)
    res_zero = build_circuit_figure(empty_qc)
    assert isinstance(res_zero.figure, matplotlib.figure.Figure)
    assert not res_zero.used_mpl_drawer
    plt.close(res_zero.figure)

    assert "0 qubits" in build_circuit_text(empty_qc)
    assert "No quantum circuit" in build_circuit_text(None)


def test_collapse_event_formatting_distinguishes_quantum_vs_bfs() -> None:
    engine = GameEngine(sampler_seed=12, verify_quantum_backend=False)
    engine.play_quantum_move(0, 1)
    engine.play_quantum_move(1, 2)
    snap = engine.play_quantum_move(2, 0)
    assert snap.collapse_event is not None

    summary = format_collapse_event(snap.collapse_event, engine.state.moves)
    assert "StatevectorSampler" in summary.quantum_measurement_text
    assert "shots=1" in summary.quantum_measurement_text
    assert "Deterministic Classical BFS Cascade" in summary.markdown_summary
    assert len(summary.cascade_items) == 2
    assert len(summary.final_collapsed_marks) == 3

    history_summaries = format_collapse_history(engine.state.collapse_history, engine.state.moves)
    assert len(history_summaries) == 1
    assert format_collapse_history([], engine.state.moves) == []


def test_invalid_visualization_inputs_raise_clear_errors() -> None:
    with pytest.raises(ValueError):
        build_board_representation("invalid")  # type: ignore[arg-type]

    bad_state = GameState()
    bad_state.cells.pop()  # 8 cells instead of 9
    with pytest.raises(ValueError):
        build_board_representation(bad_state)

    incomplete_graph = nx.MultiGraph()
    incomplete_graph.add_nodes_from([0, 1, 2])
    with pytest.raises(ValueError):
        build_move_graph_figure(incomplete_graph, [])

    with pytest.raises(ValueError):
        build_move_graph_figure("not_a_graph", [])  # type: ignore[arg-type]

    valid_graph = EntanglementGraphEngine().graph
    with pytest.raises(ValueError):
        build_move_graph_figure(valid_graph, [], cells=[CellState(index=0)])

    with pytest.raises(ValueError):
        build_circuit_figure("not_a_circuit")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        build_circuit_text(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        format_collapse_event(None)  # type: ignore[arg-type]


def test_phase3_probability_and_experiment_charts_and_error_handling() -> None:
    engine = GameEngine(sampler_seed=14, verify_quantum_backend=False)

    # Empty / None circuit visualization handling
    assert "not initialized" in build_circuit_register_summary(None).lower()
    fig_none_dist = build_state_probability_chart(None)
    assert isinstance(fig_none_dist, go.Figure)
    fig_none_occ = build_cell_occupancy_chart(None)
    assert isinstance(fig_none_occ, go.Figure)

    # Active overlapping moves charts
    engine.play_quantum_move(0, 1)
    engine.play_quantum_move(1, 2)
    dist = extract_state_distribution(engine.current_circuit, engine.quantum_engine)
    assert dist is not None

    assert "cell[0..8]" in build_circuit_register_summary(engine.current_circuit)
    fig_prob = build_state_probability_chart(dist, max_bars=4)
    assert isinstance(fig_prob, go.Figure)
    assert "1.000000" in fig_prob.layout.title.text

    fig_occ = build_cell_occupancy_chart(dist)
    assert isinstance(fig_occ, go.Figure)

    breakdown = compute_active_move_breakdown(dist, engine.state.moves[0])
    fig_move = build_move_assignment_chart(breakdown)
    assert isinstance(fig_move, go.Figure)

    # Sampling experiment charts
    exp_res = run_sampling_experiment(
        circuit=engine.current_circuit,
        quantum_engine=engine.quantum_engine,
        target_move=engine.state.moves[0],
        shots=100,
        seed=55,
    )
    fig_counts = build_experiment_counts_chart(exp_res)
    fig_cmp = build_experiment_comparison_chart(exp_res)
    assert isinstance(fig_counts, go.Figure)
    assert isinstance(fig_cmp, go.Figure)

    # Cycle collapse Before/After chart
    snap3 = engine.play_quantum_move(2, 0)
    assert snap3.collapse_event is not None
    cmp_obj = build_before_after_collapse_comparison(
        engine.state,
        snap3.collapse_event,
        engine.quantum_engine,
        post_circuit=engine.current_circuit,
    )
    fig_ba = build_before_after_trigger_chart(cmp_obj)
    assert isinstance(fig_ba, go.Figure)

    # Invalid visualization inputs raise ValueError
    with pytest.raises(ValueError):
        build_state_probability_chart(dist, max_bars=0)
    with pytest.raises(ValueError):
        build_state_probability_chart("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_cell_occupancy_chart("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_move_assignment_chart("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_before_after_trigger_chart("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_experiment_counts_chart("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_experiment_comparison_chart("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_circuit_register_summary("bad")  # type: ignore[arg-type]


def test_board_connections_active_entanglement_and_overlapping_curves() -> None:
    engine = GameEngine(sampler_seed=7, verify_quantum_backend=False)
    assert build_board_connections(engine.state) == []

    # Diagonal move (0, 4) and collinear perimeter jump (0, 2)
    engine.play_quantum_move(0, 4)
    conns_one = build_board_connections(engine.state)
    assert len(conns_one) == 1
    assert conns_one[0].kind == CONNECTION_ACTIVE_ENTANGLEMENT
    assert conns_one[0].cells == (0, 4)
    assert conns_one[0].move_ids == (1,)
    assert conns_one[0].resolution_source == "active_superposition"
    assert conns_one[0].curve_offset == pytest.approx(0.0)

    engine.play_quantum_move(0, 2)
    conns_two = build_board_connections(engine.state)
    assert len(conns_two) == 2
    assert all(c.kind == CONNECTION_ACTIVE_ENTANGLEMENT for c in conns_two)
    jump_conn = next(c for c in conns_two if c.cells == (0, 2))
    assert abs(jump_conn.curve_offset) > 0.0  # steers clear of intermediate cell #1

    board_info = build_board_representation(engine.state)
    svg = build_board_svg_markup(board_info, conns_two)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert 'stroke="#7E97AD"' in svg
    assert 'stroke-dasharray="7 5"' in svg
    assert 'stroke-opacity="0.62"' in svg
    assert 'data-kind="resolved_collapsed"' not in svg
    assert 'data-kind="winning_line"' not in svg
    assert encode_svg_data_uri(svg).startswith("data:image/svg+xml;base64,")


def test_board_connections_measurement_bfs_cascade_and_partial_collapse() -> None:
    engine = GameEngine(sampler_seed=19, verify_quantum_backend=False)
    # Component A: (0, 1) -> (1, 2) -> (2, 0) forms 3-cycle
    # Component B: (6, 8) remains unrelated active superposition
    engine.play_quantum_move(0, 1)  # Move #1 (X) -> cascade
    engine.play_quantum_move(6, 8)  # Move #2 (O) -> unrelated active
    engine.play_quantum_move(1, 2)  # Move #3 (X) -> cascade
    snap4 = engine.play_quantum_move(2, 0)  # Move #4 (O) -> trigger quantum measurement
    assert snap4.collapse_event is not None

    conns = build_board_connections(engine.state)
    assert len(conns) == 4
    by_move = {c.move_ids[0]: c for c in conns}

    assert by_move[2].kind == CONNECTION_ACTIVE_ENTANGLEMENT
    assert by_move[2].resolution_source == "active_superposition"

    assert by_move[4].kind == CONNECTION_RESOLVED_COLLAPSED
    assert by_move[4].resolution_source == "quantum_measurement"
    assert by_move[4].collapsed_cell in (2, 0)

    for cascade_id in (1, 3):
        assert by_move[cascade_id].kind == CONNECTION_RESOLVED_COLLAPSED
        assert by_move[cascade_id].resolution_source == "classical_bfs_cascade"
        assert by_move[cascade_id].collapsed_cell is not None

    board_info = build_board_representation(engine.state)
    svg = build_board_svg_markup(board_info, conns)
    ET.fromstring(svg)
    assert 'stroke="#493C30"' in svg
    assert 'data-kind="resolved_collapsed"' in svg
    assert 'data-kind="active_entanglement"' in svg
    assert 'data-source="quantum_measurement"' in svg
    assert 'data-source="classical_bfs_cascade"' in svg


def test_board_connections_winning_lines_priority_draw_and_restart() -> None:
    # Check row (0, 1, 2), column (1, 4, 7), and diagonal (2, 4, 6) winning connections
    for line in ((0, 1, 2), (1, 4, 7), (2, 4, 6)):
        state = GameState()
        for offset, cell_idx in enumerate(line):
            move_id = offset + 1
            state.cells[cell_idx].collapse(CollapsedMark(move_id=move_id, player=Player.X))
        state.moves = [
            QuantumMove(
                move_id=1,
                ancilla_index=0,
                player=Player.X,
                cell_a=line[0],
                cell_b=line[1],
                collapsed_cell=line[0],
            )
        ]
        state.win_result = WinResult(
            status=GameStatus.X_WIN,
            winning_lines={Player.X: (line,)},
            scores={Player.X: 1.0, Player.O: 0.0},
        )
        conns = build_board_connections(state)
        assert conns[-1].kind == CONNECTION_WINNING
        assert conns[-1].cells == line

        svg = build_board_svg_markup(build_board_representation(state), conns)
        root = ET.fromstring(svg)
        groups = [elem.attrib.get("id") for elem in root]
        assert groups[-1] == "qttt-winning-connections"
        assert 'stroke="#315B43"' in svg

    # Simultaneous win must highlight only the tie-breaker winner's line
    sim_state = GameState()
    for idx, mid in ((0, 1), (1, 3), (2, 5)):
        sim_state.cells[idx].collapse(CollapsedMark(move_id=mid, player=Player.X))
    for idx, mid in ((3, 2), (4, 4), (5, 6)):
        sim_state.cells[idx].collapse(CollapsedMark(move_id=mid, player=Player.O))
    sim_state.win_result = WinResult(
        status=GameStatus.X_WIN,
        winning_lines={Player.X: ((0, 1, 2),), Player.O: ((3, 4, 5),)},
        scores={Player.X: 1.0, Player.O: 0.5},
    )
    sim_conns = build_board_connections(sim_state)
    assert [c.cells for c in sim_conns if c.kind == CONNECTION_WINNING] == [(0, 1, 2)]

    # Draw state with forced 9th classical move emits no winning line and no line for 1-cell move
    draw_state = GameState()
    draw_state.moves = [
        QuantumMove(
            move_id=1,
            ancilla_index=0,
            player=Player.X,
            cell_a=0,
            cell_b=1,
            collapsed_cell=0,
        ),
        QuantumMove(
            move_id=9,
            ancilla_index=None,
            player=Player.X,
            cell_a=8,
            cell_b=8,
            is_classical_forced=True,
            collapsed_cell=8,
        ),
    ]
    draw_state.win_result = WinResult(
        status=GameStatus.DRAW,
        winning_lines={},
        scores={Player.X: 0.5, Player.O: 0.5},
    )
    draw_conns = build_board_connections(draw_state)
    assert [c for c in draw_conns if c.kind == CONNECTION_WINNING] == []
    assert [c for c in draw_conns if 9 in c.move_ids] == []
    assert len(draw_conns) == 1
    assert draw_conns[0].kind == CONNECTION_RESOLVED_COLLAPSED

    # Engine restart clears all connections completely
    engine = GameEngine(sampler_seed=11, verify_quantum_backend=False)
    engine.play_quantum_move(0, 4)
    assert len(build_board_connections(engine.state)) == 1
    engine.restart()
    assert build_board_connections(engine.state) == []

    # Invalid inputs raise clear errors
    with pytest.raises(ValueError):
        build_board_connections("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_board_svg_markup([], [])
