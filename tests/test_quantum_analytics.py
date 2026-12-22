"""Tests for Phase 3 statevector probability extraction, collapse comparison, and sampling experiments."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit

from quantum_tic_tac_toe.game_engine import GameEngine
from quantum_tic_tac_toe.models import NUM_CELLS, Player, QuantumMove
from quantum_tic_tac_toe.quantum_analytics import (
    VALID_EXPERIMENT_SHOTS,
    build_before_after_collapse_comparison,
    compute_active_move_breakdown,
    extract_state_distribution,
    run_sampling_experiment,
)


def test_probability_extraction_normalization_and_top_k() -> None:
    engine = GameEngine(sampler_seed=7, verify_quantum_backend=False)

    # Empty initial circuit: 9 board qubits in |000000000>
    dist0 = extract_state_distribution(engine.current_circuit, engine.quantum_engine)
    assert dist0 is not None
    assert dist0.num_qubits == NUM_CELLS
    assert dist0.num_ancilla_qubits == 0
    assert dist0.nonzero_basis_count == 1
    assert pytest.approx(dist0.normalization_sum) == 1.0
    assert dist0.top_basis_states[0].occupied_cells == ()
    assert pytest.approx(dist0.top_basis_states[0].probability) == 1.0
    assert all(p == 0.0 for p in dist0.cell_occupancy_probs.values())

    # Add 5 independent/overlapping quantum moves -> 2^5 = 32 non-zero basis states
    engine.play_quantum_move(0, 1)
    engine.play_quantum_move(1, 2)
    engine.play_quantum_move(3, 4)
    engine.play_quantum_move(4, 5)
    engine.play_quantum_move(6, 7)

    dist = extract_state_distribution(engine.current_circuit, engine.quantum_engine, max_top_states=8)
    assert dist is not None
    assert dist.num_qubits == 14
    assert dist.num_ancilla_qubits == 5
    assert dist.nonzero_basis_count == 32
    assert len(dist.top_basis_states) == 8
    assert len(dist.all_basis_states) == 32
    assert pytest.approx(dist.normalization_sum) == 1.0
    assert pytest.approx(sum(s.probability for s in dist.all_basis_states)) == 1.0


def test_marginal_probabilities_and_overlapping_board_parity_correlation() -> None:
    engine = GameEngine(sampler_seed=11, verify_quantum_backend=False)
    engine.play_quantum_move(0, 1)  # Move 1 (X)
    engine.play_quantum_move(1, 2)  # Move 2 (O) shares cell 1 with Move 1!

    dist = extract_state_distribution(engine.current_circuit, engine.quantum_engine)
    assert dist is not None

    # Validate cell occupancy marginals match analytical P(cell=1) = 0.5 for cells 0, 1, 2 and 0 elsewhere
    for idx in (0, 1, 2):
        assert pytest.approx(dist.cell_occupancy_probs[idx]) == 0.5
    for idx in range(3, NUM_CELLS):
        assert pytest.approx(dist.cell_occupancy_probs[idx]) == 0.0

    # Cross-check against Qiskit Statevector probabilities_dict directly
    sv = engine.get_statevector()
    for anc_idx in (0, 1):
        p0, p1 = dist.ancilla_marginal_probs[anc_idx]
        q_probs = sv.probabilities_dict(qargs=[NUM_CELLS + anc_idx])
        assert pytest.approx(p0) == q_probs["0"]
        assert pytest.approx(p1) == q_probs["1"]

    # Overlapping moves introduce mod-2 collisions on cell 1 -> (cell 0, cell 1) has 00 and 11 weight!
    m1 = engine.state.moves[0]
    breakdown = compute_active_move_breakdown(dist, m1)
    assert breakdown.has_board_parity_correlation is True
    assert pytest.approx(breakdown.board_pair_probs["00"]) == 0.25
    assert pytest.approx(breakdown.board_pair_probs["01"]) == 0.25
    assert pytest.approx(breakdown.board_pair_probs["10"]) == 0.25
    assert pytest.approx(breakdown.board_pair_probs["11"]) == 0.25
    assert pytest.approx(sum(breakdown.board_pair_probs.values())) == 1.0


def test_before_and_after_collapse_comparison_consistency() -> None:
    engine = GameEngine(sampler_seed=15, verify_quantum_backend=False)
    engine.play_quantum_move(0, 1)
    engine.play_quantum_move(1, 2)
    snap = engine.play_quantum_move(2, 0)
    assert snap.collapse_event is not None

    cmp = build_before_after_collapse_comparison(
        state=engine.state,
        collapse_event=snap.collapse_event,
        quantum_engine=engine.quantum_engine,
        post_circuit=engine.current_circuit,
    )

    assert cmp.trigger_move_id == 3
    assert cmp.shots == 1
    assert cmp.pre_distribution.nonzero_basis_count == 8  # 3 active moves prior to collapse
    assert pytest.approx(cmp.pre_trigger_prob_0) == 0.5
    assert pytest.approx(cmp.pre_trigger_prob_1) == 0.5
    assert cmp.sampled_bit in (0, 1)
    assert cmp.collapsed_cell == (cmp.cell_a if cmp.sampled_bit == 0 else cmp.cell_b)
    assert cmp.post_distribution.nonzero_basis_count == 1  # reconstructed classical product state
    assert pytest.approx(cmp.post_distribution.normalization_sum) == 1.0
    assert "reconstructed" in cmp.reconstruction_note.lower()


@pytest.mark.parametrize("shots", VALID_EXPERIMENT_SHOTS)
def test_sampling_experiment_shots_counts_statistics_and_game_isolation(shots: int) -> None:
    engine = GameEngine(sampler_seed=21, verify_quantum_backend=False)
    engine.play_quantum_move(0, 4)
    engine.play_quantum_move(4, 8)

    # Snapshot full game state before running experiment
    moves_before = list(engine.state.moves)
    active_before = set(engine.state.active_move_ids)
    turn_before = engine.state.next_move_id
    player_before = engine.state.current_player
    circuit_before = engine.current_circuit.copy()
    sv_before = engine.get_statevector()

    target_move = engine.state.moves[0]
    res = run_sampling_experiment(
        circuit=engine.current_circuit,
        quantum_engine=engine.quantum_engine,
        target_move=target_move,
        shots=shots,
        seed=99,
    )

    assert res.shots == shots
    assert res.counts["0"] + res.counts["1"] == shots
    assert pytest.approx(res.empirical_probs["0"]) == res.counts["0"] / shots
    assert pytest.approx(res.empirical_probs["1"]) == res.counts["1"] / shots
    assert pytest.approx(res.empirical_normalization) == 1.0
    assert pytest.approx(res.theoretical_normalization) == 1.0
    assert pytest.approx(res.theoretical_probs["0"]) == 0.5
    assert pytest.approx(res.theoretical_probs["1"]) == 0.5
    assert pytest.approx(res.absolute_errors["0"]) == abs(res.empirical_probs["0"] - res.theoretical_probs["0"])
    assert pytest.approx(res.absolute_errors["1"]) == abs(res.empirical_probs["1"] - res.theoretical_probs["1"])
    assert pytest.approx(res.max_absolute_error) == max(res.absolute_errors.values())
    assert pytest.approx(res.standard_error) == np.sqrt(0.25 / shots)

    # Fixed seed must be 100% reproducible
    res_repeat = run_sampling_experiment(
        circuit=engine.current_circuit,
        quantum_engine=engine.quantum_engine,
        target_move=target_move,
        shots=shots,
        seed=99,
    )
    assert res_repeat.counts == res.counts

    # Running experiment MUST NOT mutate game state, graph, or circuit
    assert engine.state.moves == moves_before
    assert engine.state.active_move_ids == active_before
    assert engine.state.next_move_id == turn_before
    assert engine.state.current_player is player_before
    assert engine.current_circuit == circuit_before
    assert np.allclose(engine.get_statevector().data, sv_before.data)


def test_empty_uninitialized_and_invalid_analytics_inputs() -> None:
    engine = GameEngine(verify_quantum_backend=False)

    assert extract_state_distribution(None, engine.quantum_engine) is None
    assert extract_state_distribution(QuantumCircuit(0), engine.quantum_engine) is None

    with pytest.raises(ValueError):
        extract_state_distribution("not_a_circuit", engine.quantum_engine)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        extract_state_distribution(QuantumCircuit(3), engine.quantum_engine)
    with pytest.raises(ValueError):
        extract_state_distribution(engine.current_circuit, engine.quantum_engine, max_top_states=0)

    # Invalid experiment shots or non-active move
    engine.play_quantum_move(0, 4)
    active_move = engine.state.moves[0]
    with pytest.raises(ValueError):
        run_sampling_experiment(engine.current_circuit, engine.quantum_engine, active_move, shots=250)

    forced_move = QuantumMove(
        move_id=9,
        ancilla_index=None,
        player=Player.X,
        cell_a=8,
        cell_b=8,
        is_classical_forced=True,
        collapsed_cell=8,
    )
    with pytest.raises(ValueError):
        run_sampling_experiment(engine.current_circuit, engine.quantum_engine, forced_move, shots=100)
