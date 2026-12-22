"""Unit and statevector verification tests for Qiskit 2.x QuantumCircuitEngine."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_tic_tac_toe.game_engine import GameEngine
from quantum_tic_tac_toe.models import (
    MAX_MOVES,
    NUM_CELLS,
    CellState,
    CollapsedMark,
    Player,
    QuantumBackendError,
    QuantumMove,
)
from quantum_tic_tac_toe.quantum_engine import QuantumCircuitEngine, verify_qiskit_compatibility


def _empty_cells() -> list[CellState]:
    return [CellState(index=i) for i in range(NUM_CELLS)]


def _expected_statevector_for_active_moves(
    collapsed_cells: set[int],
    collapsed_moves: dict[int, int],  # ancilla_index -> bit (0 or 1)
    active_moves: list[QuantumMove],
    num_ancillas: int,
) -> np.ndarray:
    """Compute exact expected little-endian statevector over (9 board + num_ancillas) qubits."""
    total_qubits = NUM_CELLS + num_ancillas
    expected = np.zeros(1 << total_qubits, dtype=np.complex128)
    num_active = len(active_moves)
    amplitude = 1.0 / np.sqrt(1 << num_active)

    for mask in range(1 << num_active):
        board_bits = {c: (1 if c in collapsed_cells else 0) for c in range(NUM_CELLS)}
        anc_bits = {k: collapsed_moves.get(k, 0) for k in range(num_ancillas)}

        for idx, move in enumerate(active_moves):
            bit = (mask >> idx) & 1
            assert move.ancilla_index is not None
            anc_bits[move.ancilla_index] = bit
            chosen_cell = move.cell_a if bit == 0 else move.cell_b
            board_bits[chosen_cell] ^= 1

        basis_index = 0
        for q in range(NUM_CELLS):
            basis_index |= board_bits[q] << q
        for a in range(num_ancillas):
            basis_index |= anc_bits[a] << (NUM_CELLS + a)

        expected[basis_index] += amplitude

    return expected


def test_qiskit_2x_compatibility_check() -> None:
    report = verify_qiskit_compatibility(seed=123)
    major = int(report.qiskit_version.split(".", 1)[0])
    assert major >= 2
    assert report.supports_sampler_v2 is True
    assert report.supports_one_shot is True
    assert report.statevector_available is True


def test_qubit_counts_and_single_move_bell_entanglement() -> None:
    engine = QuantumCircuitEngine(seed=7)
    cells = _empty_cells()
    move1 = QuantumMove(move_id=1, ancilla_index=0, player=Player.X, cell_a=0, cell_b=4)

    qc = engine.build_circuit(cells, [move1])
    assert qc.num_qubits == 10  # 9 board qubits + 1 move ancilla
    assert [reg.name for reg in qc.qregs] == ["cell", "move"]
    assert len(qc.qregs[0]) == 9
    assert len(qc.qregs[1]) == 1

    sv = engine.compute_statevector(qc)
    expected = _expected_statevector_for_active_moves(
        collapsed_cells=set(),
        collapsed_moves={},
        active_moves=[move1],
        num_ancillas=1,
    )
    assert np.allclose(sv.data, expected)

    # Specifically confirm anti-correlated outcomes (|0>_a |10>_04 and |1>_a |01>_04)
    probs = sv.probabilities_dict(qargs=[0, 4, 9])  # q0, q4, anc0
    assert pytest.approx(probs.get("001", 0.0)) == 0.5  # anc0=0, q4=0, q0=1
    assert pytest.approx(probs.get("110", 0.0)) == 0.5  # anc0=1, q4=1, q0=0
    assert probs.get("000", 0.0) == 0.0
    assert probs.get("011", 0.0) == 0.0


def test_complete_statevector_for_overlapping_quantum_moves() -> None:
    """Validate full 11-qubit statevector when two moves share cell 1 (mod-2 parity)."""
    engine = QuantumCircuitEngine(seed=7)
    cells = _empty_cells()
    move1 = QuantumMove(move_id=1, ancilla_index=0, player=Player.X, cell_a=0, cell_b=1)
    move2 = QuantumMove(move_id=2, ancilla_index=1, player=Player.O, cell_a=1, cell_b=2)

    qc = engine.build_circuit(cells, [move1, move2])
    assert qc.num_qubits == 11

    sv = engine.compute_statevector(qc)
    expected = _expected_statevector_for_active_moves(
        collapsed_cells=set(),
        collapsed_moves={},
        active_moves=[move1, move2],
        num_ancillas=2,
    )
    assert np.allclose(sv.data, expected)

    # Explicit check of all 4 computational basis terms (note anc1=0, anc0=1 -> q1 flips twice to 0)
    probs = sv.probabilities_dict()
    assert len(probs) == 4
    expected_keys = {
        "00000000011": 0.25,  # a1=0, a0=0 -> q0=1, q1=1, q2=0
        "10000000101": 0.25,  # a1=1, a0=0 -> q0=1, q1=0, q2=1
        "01000000000": 0.25,  # a1=0, a0=1 -> q0=0, q1=1^1=0, q2=0
        "11000000110": 0.25,  # a1=1, a0=1 -> q0=0, q1=1, q2=1
    }
    for key, prob in expected_keys.items():
        assert pytest.approx(probs[key]) == prob


def test_complete_statevector_for_three_move_cycle_circuit() -> None:
    """Validate full 12-qubit statevector across a 3-cycle (0,1)-(1,2)-(2,0)."""
    engine = QuantumCircuitEngine(seed=7)
    cells = _empty_cells()
    m1 = QuantumMove(move_id=1, ancilla_index=0, player=Player.X, cell_a=0, cell_b=1)
    m2 = QuantumMove(move_id=2, ancilla_index=1, player=Player.O, cell_a=1, cell_b=2)
    m3 = QuantumMove(move_id=3, ancilla_index=2, player=Player.X, cell_a=2, cell_b=0)

    qc = engine.build_circuit(cells, [m1, m2, m3])
    assert qc.num_qubits == 12
    sv = engine.compute_statevector(qc)
    expected = _expected_statevector_for_active_moves(
        collapsed_cells=set(),
        collapsed_moves={},
        active_moves=[m1, m2, m3],
        num_ancillas=3,
    )
    assert np.allclose(sv.data, expected)

    # Exactly 2 out of 8 ancilla configurations saturate all three cycle board qubits |111>_{012}
    board_012_probs = sv.probabilities_dict(qargs=[0, 1, 2])
    assert pytest.approx(board_012_probs["111"]) == 0.25


def test_partial_collapse_preserves_collapsed_cells_and_unrelated_components() -> None:
    """Verify collapsed cells stay |1> with p=1.0 while unrelated active moves stay superposed."""
    engine = QuantumCircuitEngine(seed=11)
    cells = _empty_cells()
    cells[0].collapse(CollapsedMark(move_id=1, player=Player.X))
    cells[1].collapse(CollapsedMark(move_id=2, player=Player.O))

    m1 = QuantumMove(move_id=1, ancilla_index=0, player=Player.X, cell_a=0, cell_b=1, collapsed_cell=0)
    m2 = QuantumMove(move_id=2, ancilla_index=1, player=Player.O, cell_a=0, cell_b=1, collapsed_cell=1)
    # Two unrelated overlapping active moves in component {4, 5, 7}
    m3 = QuantumMove(move_id=3, ancilla_index=2, player=Player.X, cell_a=4, cell_b=5)
    m4 = QuantumMove(move_id=4, ancilla_index=3, player=Player.O, cell_a=5, cell_b=7)
    # Forced classical single-cell move on cell 8 creates NO ancilla
    cells[8].collapse(CollapsedMark(move_id=5, player=Player.X))
    m5_forced = QuantumMove(
        move_id=5,
        ancilla_index=None,
        player=Player.X,
        cell_a=8,
        cell_b=8,
        is_classical_forced=True,
        collapsed_cell=8,
    )

    qc = engine.build_circuit(cells, [m1, m2, m3, m4, m5_forced])
    # 9 board qubits + 4 quantum move ancillas (m5_forced creates NO ancilla)
    assert qc.num_qubits == 13
    assert len(qc.qregs[1]) == 4

    sv = engine.compute_statevector(qc)
    expected = _expected_statevector_for_active_moves(
        collapsed_cells={0, 1, 8},
        collapsed_moves={0: 0, 1: 1},
        active_moves=[m3, m4],
        num_ancillas=4,
    )
    assert np.allclose(sv.data, expected)

    # Collapsed cells 0, 1, 8 must have deterministic probability 1.0 of |1>
    assert pytest.approx(sv.probabilities_dict(qargs=[0, 1, 8])["111"]) == 1.0
    # Unused cells 2, 3, 6 must remain |0> with probability 1.0
    assert pytest.approx(sv.probabilities_dict(qargs=[2, 3, 6])["000"]) == 1.0


def test_max_nine_move_ancillas_enforced() -> None:
    engine = QuantumCircuitEngine(verify_on_init=False)
    cells = _empty_cells()
    moves = [
        QuantumMove(move_id=i + 1, ancilla_index=i, player=Player.X if i % 2 == 0 else Player.O, cell_a=0, cell_b=1)
        for i in range(MAX_MOVES)
    ]
    qc = engine.build_circuit(cells, moves)
    assert qc.num_qubits == 18

    extra_move = QuantumMove(move_id=9, ancilla_index=8, player=Player.X, cell_a=2, cell_b=3)
    with pytest.raises(ValueError):
        engine.build_circuit(cells, moves + [extra_move])


def test_reproducible_one_shot_measurement_with_fixed_seed() -> None:
    engine = QuantumCircuitEngine(seed=42)
    cells = _empty_cells()
    m1 = QuantumMove(move_id=1, ancilla_index=0, player=Player.X, cell_a=2, cell_b=6)
    m2 = QuantumMove(move_id=2, ancilla_index=1, player=Player.O, cell_a=2, cell_b=6)

    seen_bits: set[int] = set()
    for test_seed in range(20):
        res_a = engine.measure_trigger_move(cells, [m1, m2], trigger_move=m2, seed=test_seed)
        res_b = engine.measure_trigger_move(cells, [m1, m2], trigger_move=m2, seed=test_seed)

        # Exact same seed must yield exact same 1-shot quantum measurement outcome
        assert res_a.sampled_bit == res_b.sampled_bit
        assert res_a.collapsed_cell == res_b.collapsed_cell
        assert res_a.shots == 1
        assert res_a.collapsed_cell == (m2.cell_a if res_a.sampled_bit == 0 else m2.cell_b)
        assert "collapse_bit" in res_a.measurement_circuit_text
        seen_bits.add(res_a.sampled_bit)

    # Confirm both 0 (cell_a) and 1 (cell_b) outcomes are sampled across seeds
    assert seen_bits == {0, 1}


def test_measurement_circuit_has_no_mid_circuit_measurements() -> None:
    engine = QuantumCircuitEngine(verify_on_init=False)
    cells = _empty_cells()
    m1 = QuantumMove(move_id=1, ancilla_index=0, player=Player.X, cell_a=0, cell_b=1)
    qc = engine.build_circuit(cells, [m1])
    qc_meas = engine.build_measurement_circuit(qc, m1)

    measure_positions = [idx for idx, inst in enumerate(qc_meas.data) if inst.operation.name == "measure"]
    assert measure_positions == [len(qc_meas.data) - 1]

    # Passing an already-measured circuit back into compute_statevector / build_measurement_circuit must fail
    with pytest.raises(QuantumBackendError):
        engine.compute_statevector(qc_meas)
    with pytest.raises(QuantumBackendError):
        engine.build_measurement_circuit(qc_meas, m1)


def test_analytical_single_move_amplitudes_phase_and_normalization() -> None:
    """Verify exact closed-form state (|0>_a |10>_AB + |1>_a |01>_AB) / sqrt(2)."""
    engine = QuantumCircuitEngine(verify_on_init=False)
    cells = _empty_cells()
    cell_a, cell_b = 2, 7
    move = QuantumMove(move_id=1, ancilla_index=0, player=Player.X, cell_a=cell_a, cell_b=cell_b)

    qc = engine.build_circuit(cells, [move])
    sv = engine.compute_statevector(qc)

    # Exact normalization & probability conservation
    probs = np.abs(sv.data) ** 2
    assert np.isclose(np.sum(probs), 1.0)
    assert sv.is_valid()

    # Exact analytical ket indices (little-endian: board 0..8, anc0 at bit 9)
    idx_branch_0 = 1 << cell_a
    idx_branch_1 = (1 << NUM_CELLS) | (1 << cell_b)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)

    assert np.isclose(sv.data[idx_branch_0], inv_sqrt2 + 0j)
    assert np.isclose(sv.data[idx_branch_1], inv_sqrt2 + 0j)

    # All other 2^10 - 2 basis amplitudes must be identically zero (no relative phase/leakage)
    mask = np.ones(len(sv.data), dtype=bool)
    mask[idx_branch_0] = False
    mask[idx_branch_1] = False
    assert np.allclose(sv.data[mask], 0.0)


def test_analytical_three_cycle_parity_marginals_and_order_invariance() -> None:
    """Verify exact analytical parity conservation, uniform marginals, and order invariance."""
    engine = QuantumCircuitEngine(verify_on_init=False)
    cells = _empty_cells()
    m1 = QuantumMove(move_id=1, ancilla_index=0, player=Player.X, cell_a=0, cell_b=1)
    m2 = QuantumMove(move_id=2, ancilla_index=1, player=Player.O, cell_a=1, cell_b=2)
    m3 = QuantumMove(move_id=3, ancilla_index=2, player=Player.X, cell_a=2, cell_b=0)

    qc = engine.build_circuit(cells, [m1, m2, m3])
    sv = engine.compute_statevector(qc)

    # Probability conservation
    assert np.isclose(np.sum(np.abs(sv.data) ** 2), 1.0)
    inv_sqrt8 = 1.0 / np.sqrt(8.0)

    # Closed-form F_2 algebra: q0 = (~a0)^a2, q1 = a0^(~a1), q2 = a1^(~a2)
    expected_indices: set[int] = set()
    for a2 in (0, 1):
        for a1 in (0, 1):
            for a0 in (0, 1):
                q0 = (1 ^ a0) ^ a2
                q1 = a0 ^ (1 ^ a1)
                q2 = a1 ^ (1 ^ a2)
                idx = (a2 << 11) | (a1 << 10) | (a0 << 9) | (q2 << 2) | (q1 << 1) | q0
                expected_indices.add(idx)
                assert np.isclose(sv.data[idx], inv_sqrt8 + 0j)

    assert len(expected_indices) == 8
    other_probs = [abs(sv.data[i]) ** 2 for i in range(len(sv.data)) if i not in expected_indices]
    assert np.allclose(other_probs, 0.0)

    # Board parity invariant: q0 ^ q1 ^ q2 == 1 -> odd-weight states 0.25 each, even-weight 0.0
    board_probs = sv.probabilities_dict(qargs=[0, 1, 2])
    for bitstr in ("111", "100", "010", "001"):
        assert pytest.approx(board_probs.get(bitstr, 0.0)) == 0.25
    for bitstr in ("000", "110", "101", "011"):
        assert board_probs.get(bitstr, 0.0) == 0.0

    # Each ancilla marginal must remain unbiased 50/50
    for anc_qubit in (9, 10, 11):
        anc_probs = sv.probabilities_dict(qargs=[anc_qubit])
        assert pytest.approx(anc_probs["0"]) == 0.5
        assert pytest.approx(anc_probs["1"]) == 0.5

    # Reordered move construction must yield identical full statevector (no order bias)
    qc_reordered = engine.build_circuit(cells, [m3, m1, m2])
    sv_reordered = engine.compute_statevector(qc_reordered)
    assert np.allclose(sv_reordered.data, sv.data)


def test_disconnected_components_factorize_as_exact_tensor_product() -> None:
    """Verify P(A, B) == P(A) * P(B) with zero spurious correlation across components."""
    engine = QuantumCircuitEngine(verify_on_init=False)
    cells = _empty_cells()
    # Component A on {0, 1}
    m1 = QuantumMove(move_id=1, ancilla_index=0, player=Player.X, cell_a=0, cell_b=1)
    # Component B on {4, 5, 7}
    m2 = QuantumMove(move_id=2, ancilla_index=1, player=Player.O, cell_a=4, cell_b=5)
    m3 = QuantumMove(move_id=3, ancilla_index=2, player=Player.X, cell_a=5, cell_b=7)

    qc = engine.build_circuit(cells, [m1, m2, m3])
    sv = engine.compute_statevector(qc)

    probs_a = sv.probabilities_dict(qargs=[0, 1, 9])
    probs_b = sv.probabilities_dict(qargs=[4, 5, 7, 10, 11])
    probs_joint = sv.probabilities_dict(qargs=[0, 1, 9, 4, 5, 7, 10, 11])

    assert pytest.approx(sum(probs_a.values())) == 1.0
    assert pytest.approx(sum(probs_b.values())) == 1.0
    assert pytest.approx(sum(probs_joint.values())) == 1.0

    for k_a, p_a in probs_a.items():
        for k_b, p_b in probs_b.items():
            # qargs=[A..., B...] places B... on the left and A... on the right in little-endian
            assert pytest.approx(probs_joint.get(k_b + k_a, 0.0)) == p_a * p_b


def test_partial_collapse_leaves_unrelated_component_reduced_state_invariant() -> None:
    """Verify collapsing one cyclic component leaves an unrelated active component invariant."""
    engine = GameEngine(sampler_seed=19, verify_quantum_backend=False)
    # Unrelated active component on cells {6, 8}
    engine.play_quantum_move(6, 8)
    sv_before = engine.get_statevector()
    probs_68_before = sv_before.probabilities_dict(qargs=[6, 8, 9])

    # Separate cyclic component on cells {0, 1, 2}
    engine.play_quantum_move(0, 1)
    engine.play_quantum_move(1, 2)
    snap_collapse = engine.play_quantum_move(2, 0)
    assert snap_collapse.collapse_event is not None

    sv_after = engine.get_statevector()
    probs_68_after = sv_after.probabilities_dict(qargs=[6, 8, 9])
    for key in ("001", "110"):
        assert pytest.approx(probs_68_after.get(key, 0.0)) == probs_68_before.get(key, 0.0)
        assert pytest.approx(probs_68_after.get(key, 0.0)) == 0.5
    assert set(probs_68_after.keys()) == {"001", "110"}
    assert sv_after.is_valid()


def test_sampler_empirical_distribution_consistent_with_statevector_born_rule() -> None:
    """Check 1-shot StatevectorSampler across 40 seeds agrees with unbiased 50/50 Born rule."""
    engine = QuantumCircuitEngine(verify_on_init=False)
    cells = _empty_cells()
    m1 = QuantumMove(move_id=1, ancilla_index=0, player=Player.X, cell_a=0, cell_b=1)
    m2 = QuantumMove(move_id=2, ancilla_index=1, player=Player.O, cell_a=1, cell_b=2)
    m3 = QuantumMove(move_id=3, ancilla_index=2, player=Player.X, cell_a=2, cell_b=0)

    qc = engine.build_circuit(cells, [m1, m2, m3])
    sv = engine.compute_statevector(qc)
    expected_p0 = sv.probabilities_dict(qargs=[11])["0"]
    assert pytest.approx(expected_p0) == 0.5

    zeros = 0
    ones = 0
    for seed in range(40):
        res = engine.measure_trigger_move(cells, [m1, m2, m3], trigger_move=m3, seed=seed)
        if res.sampled_bit == 0:
            assert res.collapsed_cell == m3.cell_a
            zeros += 1
        else:
            assert res.collapsed_cell == m3.cell_b
            ones += 1

    assert zeros + ones == 40
    assert zeros >= 8 and ones >= 8  # sanity bound well inside binomial(40, 0.5)

