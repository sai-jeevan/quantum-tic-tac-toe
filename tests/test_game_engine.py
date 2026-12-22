"""Comprehensive unit and integration tests for Stage 2 GameEngine."""

from __future__ import annotations

from itertools import combinations

import pytest

from quantum_tic_tac_toe.game_engine import GameEngine
from quantum_tic_tac_toe.models import (
    MAX_MOVES,
    NUM_CELLS,
    WIN_LINES,
    GameStatus,
    InvalidMoveError,
    Player,
)


def _find_seed_for_sequence(
    moves: list[tuple[int, int]],
    predicate,
    max_seeds: int = 256,
) -> tuple[int, GameEngine]:
    """Deterministically locate a seed whose real 1-shot Qiskit collapses match `predicate`."""
    for seed in range(max_seeds):
        engine = GameEngine(sampler_seed=seed, verify_quantum_backend=False)
        try:
            for cell_a, cell_b in moves:
                if engine.state.is_game_over:
                    break
                engine.play_quantum_move(cell_a, cell_b)
        except InvalidMoveError:
            continue
        if predicate(engine):
            return seed, engine
    raise AssertionError("No deterministic seed satisfied predicate within search budget.")


def test_initial_game_state() -> None:
    engine = GameEngine(sampler_seed=1)
    assert len(engine.state.cells) == NUM_CELLS
    assert engine.state.current_player is Player.X
    assert engine.state.next_move_id == 1
    assert engine.state.next_ancilla_index == 0
    assert engine.state.win_result.status is GameStatus.IN_PROGRESS
    assert not engine.state.is_game_over
    assert not engine.is_forced_classical_turn
    assert engine.state.history == []
    assert engine.state.collapse_history == []
    assert len(engine.get_valid_moves()) == 36  # C(9, 2)
    assert engine.current_circuit.num_qubits == 9
    assert [reg.name for reg in engine.current_circuit.qregs] == ["cell"]


def test_valid_quantum_moves_and_alternating_turns() -> None:
    engine = GameEngine(sampler_seed=7, verify_quantum_backend=False)

    snap1 = engine.play_quantum_move(0, 4)
    assert snap1.turn_number == 1
    assert snap1.move.player is Player.X
    assert snap1.move.move_id == 1
    assert snap1.move.ancilla_index == 0
    assert snap1.collapse_event is None
    assert engine.state.current_player is Player.O
    assert len(engine.state.cells[0].spooky_marks) == 1
    assert len(engine.state.cells[4].spooky_marks) == 1
    assert engine.current_circuit.num_qubits == 10

    snap2 = engine.play_quantum_move(4, 8)
    assert snap2.turn_number == 2
    assert snap2.move.player is Player.O
    assert snap2.move.move_id == 2
    assert snap2.move.ancilla_index == 1
    assert snap2.collapse_event is None
    assert engine.state.current_player is Player.X
    assert engine.state.active_move_ids == {1, 2}
    assert engine.current_circuit.num_qubits == 11


def test_invalid_cell_selection_and_turn_validation() -> None:
    engine = GameEngine(sampler_seed=5, verify_quantum_backend=False)

    # Out of range & wrong type / bool
    for bad_pair in [(-1, 2), (0, 9), (True, 2), (1, "3")]:
        with pytest.raises(InvalidMoveError):
            engine.play_quantum_move(bad_pair[0], bad_pair[1])  # type: ignore[arg-type]

    # Same cell rejected for quantum move
    with pytest.raises(InvalidMoveError):
        engine.play_quantum_move(3, 3)

    # Wrong explicit player rejected
    with pytest.raises(InvalidMoveError):
        engine.play_quantum_move(0, 1, player=Player.O)

    # Forced classical move disallowed when > 1 cells remain
    with pytest.raises(InvalidMoveError):
        engine.play_forced_classical_move(0)

    # Failed validations must leave state untouched
    assert engine.state.current_player is Player.X
    assert engine.state.next_move_id == 1
    assert engine.state.moves == []
    assert engine.graph_engine.active_move_ids == set()


def test_active_spooky_marks_and_pauli_x_do_not_trigger_win() -> None:
    """Verify three uncollapsed spooky marks in a line do not trigger a classical win."""
    engine = GameEngine(sampler_seed=9, verify_quantum_backend=False)

    # X places spooky marks on cells 0, 1, 2 (row 0) via disjoint branches (0,3), (1,4), (2,5)
    engine.play_quantum_move(0, 3)  # move 1 (X) -> X gate on cell[0]
    engine.play_quantum_move(6, 7)  # move 2 (O)
    engine.play_quantum_move(1, 4)  # move 3 (X) -> X gate on cell[1]
    engine.play_quantum_move(7, 8)  # move 4 (O)
    engine.play_quantum_move(2, 5)  # move 5 (X) -> X gate on cell[2]

    # Even though X has spooky marks across (0, 1, 2) and Pauli-X gates on cell[0..2],
    # no cell has collapsed yet, so game MUST remain IN_PROGRESS.
    assert all(not engine.state.cells[i].is_collapsed for i in (0, 1, 2))
    assert engine.state.win_result.status is GameStatus.IN_PROGRESS
    assert not engine.state.is_game_over
    assert engine.state.win_result.winning_lines == {}


def test_cycle_triggered_collapse_updates_board_and_rejects_collapsed_cells() -> None:
    engine = GameEngine(sampler_seed=12, verify_quantum_backend=False)

    # Move 1 (X) and Move 2 (O) create a 2-cycle on cells (0, 4)
    snap1 = engine.play_quantum_move(0, 4)
    assert snap1.collapse_event is None

    snap2 = engine.play_quantum_move(0, 4)
    assert snap2.collapse_event is not None
    event = snap2.collapse_event
    assert event.trigger_move_id == 2
    assert event.quantum_measurement.shots == 1
    assert event.quantum_measurement.sampled_bit in (0, 1)
    assert set(event.assignments.keys()) == {1, 2}
    assert set(event.assignments.values()) == {0, 4}

    # Verify spooky marks cleared and collapsed marks assigned properly
    for cell_idx in (0, 4):
        cell = engine.state.cells[cell_idx]
        assert cell.is_collapsed
        assert cell.spooky_marks == []
        assert cell.collapsed_mark is not None

    assert engine.state.active_move_ids == set()
    assert engine.graph_engine.collapsed_cells == {0, 4}
    assert len(engine.state.collapse_history) == 1

    # Previously collapsed cells cannot be occupied again
    with pytest.raises(InvalidMoveError):
        engine.play_quantum_move(0, 2)
    with pytest.raises(InvalidMoveError):
        engine.play_quantum_move(5, 4)
    assert engine.state.next_move_id == 3


def test_three_cycle_with_attached_tree_collapse_preserves_unrelated_component() -> None:
    engine = GameEngine(sampler_seed=3, verify_quantum_backend=False)

    # Component A (unrelated): (6, 8) and (8, 7)
    engine.play_quantum_move(6, 8)  # move 1 (X)
    engine.play_quantum_move(8, 7)  # move 2 (O)

    # Component B: (0, 1), (1, 2), (1, 3) + closing edge (2, 0)
    engine.play_quantum_move(0, 1)  # move 3 (X)
    engine.play_quantum_move(1, 2)  # move 4 (O)
    engine.play_quantum_move(1, 3)  # move 5 (X)
    snap6 = engine.play_quantum_move(2, 0)  # move 6 (O) closes 3-cycle {0,1,2} + branch 1-3

    assert snap6.collapse_event is not None
    assert set(snap6.collapse_event.assignments.keys()) == {3, 4, 5, 6}
    assert set(snap6.collapse_event.assignments.values()) == {0, 1, 2, 3}

    # Verify Component A remains completely active in board, graph, and statevector
    assert engine.state.active_move_ids == {1, 2}
    assert not engine.state.cells[6].is_collapsed
    assert not engine.state.cells[7].is_collapsed
    assert not engine.state.cells[8].is_collapsed
    assert {m.move_id for m in engine.state.cells[8].spooky_marks} == {1, 2}
    assert engine.graph_engine.active_move_ids == {1, 2}

    sv = engine.get_statevector()
    # Collapsed cells {0, 1, 2, 3} have deterministic |1> probability 1.0
    assert pytest.approx(sv.probabilities_dict(qargs=[0, 1, 2, 3])["1111"]) == 1.0
    # Unrelated active component (move 1=(6,8), move 2=(8,7)) still has 4 uniform branches
    comp_a_probs = sv.probabilities_dict(qargs=[6, 7, 8])
    assert len(comp_a_probs) == 4
    for prob in comp_a_probs.values():
        assert pytest.approx(prob) == 0.25


def test_forced_final_classical_move_produces_draw_without_ancilla() -> None:
    # Target drawn board: X={0,2,3,7,8}, O={1,4,5,6}
    pair_moves = [
        (0, 1), (0, 1),  # m1(X)->0, m2(O)->1
        (2, 4), (2, 4),  # m3(X)->2, m4(O)->4
        (3, 5), (3, 5),  # m5(X)->3, m6(O)->5
        (7, 6), (7, 6),  # m7(X)->7, m8(O)->6
    ]

    def _x_gets_0237(eng: GameEngine) -> bool:
        return (
            eng.state.cells[0].collapsed_mark is not None
            and eng.state.cells[0].collapsed_mark.player is Player.X
            and eng.state.cells[2].collapsed_mark is not None
            and eng.state.cells[2].collapsed_mark.player is Player.X
            and eng.state.cells[3].collapsed_mark is not None
            and eng.state.cells[3].collapsed_mark.player is Player.X
            and eng.state.cells[7].collapsed_mark is not None
            and eng.state.cells[7].collapsed_mark.player is Player.X
        )

    _, engine = _find_seed_for_sequence(pair_moves, _x_gets_0237)
    assert engine.is_forced_classical_turn
    assert engine.state.current_player is Player.X
    assert engine.state.uncollapsed_cells == [8]
    assert engine.get_valid_moves() == [(8, 8)]

    # Two-cell quantum move must be rejected when only 1 cell remains
    with pytest.raises(InvalidMoveError):
        engine.play_quantum_move(8, 0)

    # Wrong cell rejected for forced classical move
    with pytest.raises(InvalidMoveError):
        engine.play_forced_classical_move(0)

    snap9 = engine.play_forced_classical_move(8)
    assert snap9.move.move_id == MAX_MOVES
    assert snap9.move.player is Player.X
    assert snap9.move.is_classical_forced is True
    assert snap9.move.ancilla_index is None
    assert snap9.move.collapsed_cell == 8

    # Crucial requirement: forced 9th classical move allocates NO 9th quantum ancilla
    move_regs = [r for r in engine.current_circuit.qregs if r.name == "move"]
    assert len(move_regs) == 1
    assert len(move_regs[0]) == 8

    assert engine.state.win_result.status is GameStatus.DRAW
    assert engine.state.win_result.scores == {Player.X: 0.5, Player.O: 0.5}
    assert engine.state.is_game_over


def test_forced_final_classical_move_can_win() -> None:
    # Target X={0,4,6,7} and O={1,2,3,5}, then X takes final cell 8 to complete (0,4,8)
    pair_moves = [
        (0, 1), (0, 1),  # X->0, O->1
        (4, 3), (4, 3),  # X->4, O->3
        (6, 2), (6, 2),  # X->6, O->2
        (7, 5), (7, 5),  # X->7, O->5
    ]

    def _ready_for_diagonal_win(eng: GameEngine) -> bool:
        return (
            not eng.state.is_game_over
            and eng.state.cells[0].collapsed_mark is not None
            and eng.state.cells[0].collapsed_mark.player is Player.X
            and eng.state.cells[4].collapsed_mark is not None
            and eng.state.cells[4].collapsed_mark.player is Player.X
            and eng.state.cells[6].collapsed_mark is not None
            and eng.state.cells[6].collapsed_mark.player is Player.X
            and eng.state.cells[7].collapsed_mark is not None
            and eng.state.cells[7].collapsed_mark.player is Player.X
        )

    _, engine = _find_seed_for_sequence(pair_moves, _ready_for_diagonal_win)
    snap9 = engine.play_move(8, None)  # dispatch to forced classical move
    assert snap9.move.ancilla_index is None
    assert engine.state.win_result.status is GameStatus.X_WIN
    assert (0, 4, 8) in engine.state.win_result.winning_lines[Player.X]


@pytest.mark.parametrize("line", WIN_LINES)
def test_all_eight_winning_combinations(line: tuple[int, int, int]) -> None:
    a, b, c = line
    others = [idx for idx in range(NUM_CELLS) if idx not in line]
    d, e, f = next(
        combo for combo in combinations(others, 3) if tuple(sorted(combo)) not in WIN_LINES
    )
    moves = [(a, d), (a, d), (b, e), (b, e), (c, f), (c, f)]

    def _x_won_on_line(eng: GameEngine) -> bool:
        return (
            eng.state.win_result.status is GameStatus.X_WIN
            and line in eng.state.win_result.winning_lines.get(Player.X, ())
        )

    _, engine = _find_seed_for_sequence(moves, _x_won_on_line)
    assert engine.state.win_result.status is GameStatus.X_WIN
    assert engine.state.win_result.scores[Player.X] == 1.0
    assert line in engine.state.win_result.winning_lines[Player.X]


def test_simultaneous_win_tie_breaker_o_wins_smaller_max_move_id() -> None:
    # m1(X), m2(O) -> X=0, O=3
    # m3(X), m4(O) -> X=1, O=4
    # m5(X):(2,6), m6(O):(5,6), m7(X):(2,5) closes 3-cycle; if m7->2, X={0,1,2}(max=7), O={3,4,5}(max=6)
    moves = [(0, 3), (0, 3), (1, 4), (1, 4), (2, 6), (5, 6), (2, 5)]

    def _simultaneous_o_tiebreak(eng: GameEngine) -> bool:
        wr = eng.state.win_result
        return (
            wr.status is GameStatus.O_WIN
            and Player.X in wr.winning_lines
            and Player.O in wr.winning_lines
        )

    _, engine = _find_seed_for_sequence(moves, _simultaneous_o_tiebreak)
    wr = engine.state.win_result
    assert wr.status is GameStatus.O_WIN
    assert (0, 1, 2) in wr.winning_lines[Player.X]
    assert (3, 4, 5) in wr.winning_lines[Player.O]
    assert wr.tie_breaker_max_move_id == {Player.X: 7, Player.O: 6}
    assert wr.scores == {Player.X: 0.5, Player.O: 1.0}


def test_simultaneous_win_tie_breaker_x_wins_smaller_max_move_id() -> None:
    # m1(X), m2(O) -> X=0, O=3
    # m3(X), m4(O) -> X=1, O=4
    # m5(X):(2,6), m6(O):(5,6), m7(X):(7,8) unrelated, m8(O):(2,5) closes 3-cycle;
    # if m8->5, m5->2, m6->6 => X={0,1,2}(max=5), O={3,4,5}(max=8) -> X wins tie-breaker!
    moves = [(0, 3), (0, 3), (1, 4), (1, 4), (2, 6), (5, 6), (7, 8), (2, 5)]

    def _simultaneous_x_tiebreak(eng: GameEngine) -> bool:
        wr = eng.state.win_result
        return (
            wr.status is GameStatus.X_WIN
            and Player.X in wr.winning_lines
            and Player.O in wr.winning_lines
        )

    _, engine = _find_seed_for_sequence(moves, _simultaneous_x_tiebreak)
    wr = engine.state.win_result
    assert wr.status is GameStatus.X_WIN
    assert (0, 1, 2) in wr.winning_lines[Player.X]
    assert (3, 4, 5) in wr.winning_lines[Player.O]
    assert wr.tie_breaker_max_move_id == {Player.X: 5, Player.O: 8}
    assert wr.scores == {Player.X: 1.0, Player.O: 0.5}
    # Verify unrelated move 7 on (7, 8) stayed active when cycle resolved
    assert engine.state.active_move_ids == {7}


def test_game_over_rejects_further_moves() -> None:
    moves = [(0, 3), (0, 3), (1, 4), (1, 4), (2, 5), (2, 5)]
    _, engine = _find_seed_for_sequence(
        moves,
        lambda eng: eng.state.win_result.status is GameStatus.X_WIN,
    )
    assert engine.state.is_game_over
    assert engine.get_valid_moves() == []

    with pytest.raises(InvalidMoveError):
        engine.play_quantum_move(6, 7)
    with pytest.raises(InvalidMoveError):
        engine.play_forced_classical_move(8)
    with pytest.raises(InvalidMoveError):
        engine.play_move(6, 7)


def test_game_history_and_deterministic_restart() -> None:
    moves = [(0, 3), (0, 3), (1, 4), (1, 4), (2, 5), (2, 5)]
    seed, engine = _find_seed_for_sequence(
        moves,
        lambda eng: eng.state.win_result.status is GameStatus.X_WIN,
    )

    assert len(engine.state.history) == 6
    assert [s.turn_number for s in engine.state.history] == [1, 2, 3, 4, 5, 6]
    assert engine.state.history[0].collapse_event is None
    assert engine.state.history[1].collapse_event is not None
    assert engine.state.history[-1].status_after is GameStatus.X_WIN

    first_assignments = [e.assignments for e in engine.state.collapse_history]
    first_labels = engine.state.history[-1].cell_labels

    # Restart preserves deterministic seed by default and resets everything cleanly
    engine.restart()
    assert engine.state.history == []
    assert engine.state.collapse_history == []
    assert engine.state.moves == []
    assert engine.state.active_move_ids == set()
    assert engine.state.current_player is Player.X
    assert engine.state.next_move_id == 1
    assert engine.state.next_ancilla_index == 0
    assert engine.graph_engine.active_move_ids == set()
    assert engine.graph_engine.collapsed_cells == set()
    assert engine.current_circuit.num_qubits == 9
    assert not engine.state.is_game_over

    # Replay the exact same moves and verify deterministic reproduction
    for cell_a, cell_b in moves:
        engine.play_quantum_move(cell_a, cell_b)

    assert [e.assignments for e in engine.state.collapse_history] == first_assignments
    assert engine.state.history[-1].cell_labels == first_labels
    assert engine.state.win_result.status is GameStatus.X_WIN
    assert engine.sampler_seed == seed
