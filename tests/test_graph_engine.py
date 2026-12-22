"""Unit tests for NetworkX MultiGraph topology, cycle detection, and BFS cascade."""

from __future__ import annotations

import pytest

from quantum_tic_tac_toe.graph_engine import EntanglementGraphEngine
from quantum_tic_tac_toe.models import InvalidMoveError, Player, QuantumMove


def _qmove(move_id: int, player: Player, a: int, b: int) -> QuantumMove:
    return QuantumMove(
        move_id=move_id,
        ancilla_index=move_id - 1,
        player=player,
        cell_a=a,
        cell_b=b,
    )


def test_acyclic_moves_produce_no_cycle() -> None:
    engine = EntanglementGraphEngine()
    assert engine.add_quantum_move(_qmove(1, Player.X, 0, 1)) is None
    assert engine.add_quantum_move(_qmove(2, Player.O, 1, 2)) is None
    assert engine.add_quantum_move(_qmove(3, Player.X, 2, 5)) is None
    assert engine.add_quantum_move(_qmove(4, Player.O, 6, 8)) is None  # disconnected tree
    assert engine.detect_cycle() is None
    assert engine.active_move_ids == {1, 2, 3, 4}


def test_two_cycle_parallel_edges_detected_and_collapsed() -> None:
    engine = EntanglementGraphEngine()
    assert engine.add_quantum_move(_qmove(1, Player.X, 0, 4)) is None
    cycle = engine.add_quantum_move(_qmove(2, Player.O, 0, 4))
    assert cycle is not None
    assert set(cycle.cycle_cells) == {0, 4}
    assert set(cycle.cycle_move_ids) == {1, 2}

    cascade = engine.resolve_component_cascade(trigger_move_id=2, trigger_cell=4, cycle_info=cycle)
    assert cascade.trigger_move_id == 2
    assert cascade.trigger_cell == 4
    assert cascade.cascade_assignments == {1: 0}
    assert cascade.all_assignments == {2: 4, 1: 0}
    assert engine.collapsed_cells == {0, 4}
    assert engine.active_move_ids == set()
    assert engine.graph.number_of_edges() == 0


def test_three_cycle_with_attached_tree_cascades_cleanly_leaving_unrelated_component() -> None:
    engine = EntanglementGraphEngine()
    # Unrelated active component on cells (6, 8) -> (8, 7)
    assert engine.add_quantum_move(_qmove(1, Player.X, 6, 8)) is None
    assert engine.add_quantum_move(_qmove(2, Player.O, 8, 7)) is None

    # Tree attached to future cycle: (0, 1), (1, 2), (1, 3), (3, 4)
    assert engine.add_quantum_move(_qmove(3, Player.X, 0, 1)) is None
    assert engine.add_quantum_move(_qmove(4, Player.O, 1, 2)) is None
    assert engine.add_quantum_move(_qmove(5, Player.X, 1, 3)) is None
    assert engine.add_quantum_move(_qmove(6, Player.O, 3, 4)) is None

    # Closing edge (2, 0) forms 3-cycle {0, 1, 2} with attached tree branch 1->3->4
    cycle = engine.add_quantum_move(_qmove(7, Player.X, 2, 0))
    assert cycle is not None
    assert set(cycle.cycle_cells) == {0, 1, 2}
    assert set(cycle.cycle_move_ids) == {3, 4, 7}
    assert set(cycle.component_cells) == {0, 1, 2, 3, 4}
    assert set(cycle.component_move_ids) == {3, 4, 5, 6, 7}

    # Quantum measurement chooses trigger_move 7 -> cell 0
    cascade = engine.resolve_component_cascade(trigger_move_id=7, trigger_cell=0, cycle_info=cycle)
    assert cascade.trigger_cell == 0
    assert cascade.all_assignments == {
        7: 0,
        3: 1,
        4: 2,
        5: 3,
        6: 4,
    }
    # Check bijection: 5 moves onto 5 unique cells
    assert len(set(cascade.all_assignments.values())) == 5
    assert engine.collapsed_cells == {0, 1, 2, 3, 4}

    # Unrelated active component (6, 8)-(8, 7) MUST remain completely unchanged
    assert engine.active_move_ids == {1, 2}
    assert engine.graph.has_edge(6, 8, key=1)
    assert engine.graph.has_edge(8, 7, key=2)
    assert engine.detect_cycle() is None


def test_four_cycle_resolution_alternate_orientation() -> None:
    engine = EntanglementGraphEngine()
    assert engine.add_quantum_move(_qmove(1, Player.X, 0, 1)) is None
    assert engine.add_quantum_move(_qmove(2, Player.O, 1, 4)) is None
    assert engine.add_quantum_move(_qmove(3, Player.X, 4, 3)) is None
    cycle = engine.add_quantum_move(_qmove(4, Player.O, 3, 0))
    assert cycle is not None
    assert set(cycle.cycle_cells) == {0, 1, 3, 4}

    # If trigger move 4 (3, 0) collapses to cell 3:
    cascade = engine.resolve_component_cascade(trigger_move_id=4, trigger_cell=3, cycle_info=cycle)
    assert cascade.all_assignments == {
        4: 3,
        3: 4,
        2: 1,
        1: 0,
    }


def test_collapsed_cells_cannot_be_reoccupied() -> None:
    engine = EntanglementGraphEngine()
    engine.add_quantum_move(_qmove(1, Player.X, 0, 4))
    cycle = engine.add_quantum_move(_qmove(2, Player.O, 0, 4))
    assert cycle is not None
    engine.resolve_component_cascade(trigger_move_id=2, trigger_cell=0, cycle_info=cycle)

    # Cannot place a quantum move touching collapsed cell 0 or 4
    with pytest.raises(InvalidMoveError):
        engine.add_quantum_move(_qmove(3, Player.X, 0, 2))
    with pytest.raises(InvalidMoveError):
        engine.add_quantum_move(_qmove(3, Player.X, 5, 4))

    # Cannot mark an already-collapsed cell classical again
    with pytest.raises(InvalidMoveError):
        engine.mark_cell_collapsed(0)

    # Mark final forced cell works on an uncollapsed isolated cell, then rejects repeat
    engine.mark_cell_collapsed(8)
    assert 8 in engine.collapsed_cells
    with pytest.raises(InvalidMoveError):
        engine.mark_cell_collapsed(8)
