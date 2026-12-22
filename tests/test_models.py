"""Unit tests for Stage 1 domain models and state invariants."""

from __future__ import annotations

import pytest

from quantum_tic_tac_toe.models import (
    MAX_MOVES,
    NUM_CELLS,
    WIN_LINES,
    CellState,
    CollapsedMark,
    GameState,
    GameStatus,
    InvalidMoveError,
    Player,
    QuantumMeasurementResult,
    QuantumMove,
    SpookyMark,
)


def test_initial_game_state_invariants() -> None:
    state = GameState()
    assert len(state.cells) == NUM_CELLS
    assert [c.index for c in state.cells] == list(range(9))
    assert state.current_player is Player.X
    assert Player.X.opponent is Player.O
    assert Player.O.opponent is Player.X
    assert state.next_move_id == 1
    assert state.next_ancilla_index == 0
    assert state.uncollapsed_cells == list(range(9))
    assert state.collapsed_cells == set()
    assert state.win_result.status is GameStatus.IN_PROGRESS
    assert not state.is_game_over
    assert len(WIN_LINES) == 8


def test_cell_state_spooky_and_collapse_guards() -> None:
    cell = CellState(index=4)
    assert cell.row == 1
    assert cell.col == 1
    assert not cell.is_collapsed

    mark = SpookyMark(move_id=1, player=Player.X, partner_cell=0)
    cell.add_spooky_mark(mark)
    assert cell.spooky_marks == [mark]

    # Duplicate move_id or self-partner rejected
    with pytest.raises(InvalidMoveError):
        cell.add_spooky_mark(mark)
    with pytest.raises(InvalidMoveError):
        cell.add_spooky_mark(SpookyMark(move_id=2, player=Player.O, partner_cell=4))

    # Collapse clears spooky marks and prevents re-collapse or new spooky marks
    collapsed = CollapsedMark(move_id=1, player=Player.X)
    cell.collapse(collapsed)
    assert cell.is_collapsed
    assert cell.collapsed_mark == collapsed
    assert cell.spooky_marks == []

    with pytest.raises(InvalidMoveError):
        cell.add_spooky_mark(SpookyMark(move_id=2, player=Player.O, partner_cell=8))
    with pytest.raises(InvalidMoveError):
        cell.collapse(CollapsedMark(move_id=2, player=Player.O))


def test_quantum_move_and_forced_classical_move_validation() -> None:
    q_move = QuantumMove(move_id=1, ancilla_index=0, player=Player.X, cell_a=0, cell_b=4)
    collapsed_q_move = q_move.with_collapsed_cell(4)
    assert collapsed_q_move.collapsed_cell == 4
    assert q_move.collapsed_cell is None  # frozen dataclass unchanged

    with pytest.raises(InvalidMoveError):
        q_move.with_collapsed_cell(8)
    with pytest.raises(InvalidMoveError):
        collapsed_q_move.with_collapsed_cell(0)

    # Identical cells rejected for quantum moves
    with pytest.raises(ValueError):
        QuantumMove(move_id=2, ancilla_index=1, player=Player.O, cell_a=3, cell_b=3)

    # Forced single-cell classical 9th move must have NO ancilla and equal cells
    forced = QuantumMove(
        move_id=MAX_MOVES,
        ancilla_index=None,
        player=Player.X,
        cell_a=8,
        cell_b=8,
        is_classical_forced=True,
    )
    assert forced.ancilla_index is None
    assert forced.is_classical_forced

    with pytest.raises(ValueError):
        QuantumMove(
            move_id=9,
            ancilla_index=8,
            player=Player.X,
            cell_a=8,
            cell_b=8,
            is_classical_forced=True,
        )
    with pytest.raises(ValueError):
        QuantumMove(
            move_id=9,
            ancilla_index=None,
            player=Player.X,
            cell_a=7,
            cell_b=8,
            is_classical_forced=True,
        )


def test_measurement_result_requires_single_shot() -> None:
    res = QuantumMeasurementResult(
        trigger_move_id=2,
        ancilla_index=1,
        sampled_bit=1,
        collapsed_cell=4,
        shots=1,
    )
    assert res.shots == 1
    with pytest.raises(ValueError):
        QuantumMeasurementResult(
            trigger_move_id=2,
            ancilla_index=1,
            sampled_bit=0,
            collapsed_cell=0,
            shots=10,
        )
    with pytest.raises(ValueError):
        QuantumMeasurementResult(
            trigger_move_id=2,
            ancilla_index=1,
            sampled_bit=2,
            collapsed_cell=0,
            shots=1,
        )
