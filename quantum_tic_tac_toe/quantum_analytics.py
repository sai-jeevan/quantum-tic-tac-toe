"""Statevector probability extraction, before/after collapse snapshots, and sampling experiments."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector

from quantum_tic_tac_toe.models import (
    NUM_CELLS,
    CellState,
    CollapsedMark,
    CollapseEvent,
    GameState,
    QuantumBackendError,
    QuantumMove,
)
from quantum_tic_tac_toe.quantum_engine import QuantumCircuitEngine

VALID_EXPERIMENT_SHOTS: tuple[int, ...] = (100, 500, 1000, 5000)


@dataclass(frozen=True)
class BasisStateProbability:
    """Single computational basis state and its Born-rule probability from a Statevector."""

    basis_index: int
    full_bitstring: str
    occupied_cells: tuple[int, ...]
    ancilla_bits: tuple[tuple[int, int], ...]  # (ancilla_index, bit)
    amplitude_real: float
    amplitude_imag: float
    probability: float


@dataclass(frozen=True)
class ActiveMoveProbabilityBreakdown:
    """Marginal ancilla and board-pair probabilities derived directly from a Statevector."""

    move_id: int
    ancilla_index: int
    cell_a: int
    cell_b: int
    ancilla_prob_0: float
    ancilla_prob_1: float
    board_pair_probs: dict[str, float]  # keys: "00", "01", "10", "11" for (cell_a, cell_b)
    has_board_parity_correlation: bool


@dataclass(frozen=True)
class QuantumStateDistribution:
    """Complete probability summary derived from squared Statevector amplitude magnitudes."""

    num_qubits: int
    num_board_qubits: int
    num_ancilla_qubits: int
    normalization_sum: float
    nonzero_basis_count: int
    top_basis_states: tuple[BasisStateProbability, ...]
    all_basis_states: tuple[BasisStateProbability, ...]
    cell_occupancy_probs: dict[int, float]
    ancilla_marginal_probs: dict[int, tuple[float, float]]


@dataclass(frozen=True)
class BeforeAfterCollapseComparison:
    """Pre-measurement circuit distribution vs. 1-shot result and reconstructed post-collapse state."""

    trigger_move_id: int
    ancilla_index: int
    cell_a: int
    cell_b: int
    pre_circuit: QuantumCircuit
    pre_distribution: QuantumStateDistribution
    pre_trigger_prob_0: float
    pre_trigger_prob_1: float
    sampled_bit: int
    collapsed_cell: int
    shots: int
    post_circuit: QuantumCircuit
    post_distribution: QuantumStateDistribution
    cascade_assignments: dict[int, int]
    reconstruction_note: str


@dataclass(frozen=True)
class SamplingExperimentResult:
    """Results of a non-destructive multi-shot Qiskit StatevectorSampler experiment."""

    move_id: int
    ancilla_index: int
    cell_a: int
    cell_b: int
    shots: int
    seed: int | None
    counts: dict[str, int]
    empirical_probs: dict[str, float]
    theoretical_probs: dict[str, float]
    absolute_errors: dict[str, float]
    max_absolute_error: float
    theoretical_normalization: float
    empirical_normalization: float
    standard_error: float
    qiskit_version: str


def extract_state_distribution(
    circuit: QuantumCircuit | None,
    quantum_engine: QuantumCircuitEngine,
    max_top_states: int = 12,
    prob_threshold: float = 1e-12,
) -> QuantumStateDistribution | None:
    """Extract squared-magnitude basis probabilities and qubit marginals from `circuit`.

    Returns None when `circuit` is None or has 0 qubits.
    Raises ValueError on invalid inputs.
    """
    if circuit is None:
        return None
    if not isinstance(circuit, QuantumCircuit):
        raise ValueError(f"Expected QuantumCircuit or None, got {type(circuit).__name__}.")
    if circuit.num_qubits == 0:
        return None
    if circuit.num_qubits < NUM_CELLS:
        raise ValueError(
            f"Expected at least {NUM_CELLS} board qubits in circuit, got {circuit.num_qubits}."
        )
    if max_top_states < 1:
        raise ValueError(f"max_top_states must be >= 1, got {max_top_states}.")

    sv: Statevector = quantum_engine.compute_statevector(circuit)
    amplitudes = np.asarray(sv.data, dtype=np.complex128)
    probs = np.real(amplitudes * np.conj(amplitudes))
    normalization_sum = float(np.sum(probs))

    num_qubits = circuit.num_qubits
    num_ancilla_qubits = num_qubits - NUM_CELLS

    nz_indices = np.flatnonzero(probs > prob_threshold)
    # Sort descending by probability, then ascending by basis index for determinism.
    order = sorted(
        (int(idx) for idx in nz_indices),
        key=lambda idx: (-float(probs[idx]), idx),
    )

    all_states: list[BasisStateProbability] = []
    for idx in order:
        bitstring = format(idx, f"0{num_qubits}b")
        occupied_cells = tuple(c for c in range(NUM_CELLS) if (idx >> c) & 1)
        ancilla_bits = tuple(
            (a, (idx >> (NUM_CELLS + a)) & 1) for a in range(num_ancilla_qubits)
        )
        amp = amplitudes[idx]
        all_states.append(
            BasisStateProbability(
                basis_index=idx,
                full_bitstring=bitstring,
                occupied_cells=occupied_cells,
                ancilla_bits=ancilla_bits,
                amplitude_real=float(np.real(amp)),
                amplitude_imag=float(np.imag(amp)),
                probability=float(probs[idx]),
            )
        )

    nz_probs = probs[nz_indices]
    cell_occupancy_probs: dict[int, float] = {}
    for cell_idx in range(NUM_CELLS):
        mask = ((nz_indices >> cell_idx) & 1) == 1
        cell_occupancy_probs[cell_idx] = float(np.sum(nz_probs[mask]))

    ancilla_marginal_probs: dict[int, tuple[float, float]] = {}
    for anc_idx in range(num_ancilla_qubits):
        q_idx = NUM_CELLS + anc_idx
        mask_1 = ((nz_indices >> q_idx) & 1) == 1
        p1 = float(np.sum(nz_probs[mask_1]))
        p0 = float(np.sum(nz_probs[~mask_1]))
        ancilla_marginal_probs[anc_idx] = (p0, p1)

    return QuantumStateDistribution(
        num_qubits=num_qubits,
        num_board_qubits=NUM_CELLS,
        num_ancilla_qubits=num_ancilla_qubits,
        normalization_sum=normalization_sum,
        nonzero_basis_count=len(all_states),
        top_basis_states=tuple(all_states[:max_top_states]),
        all_basis_states=tuple(all_states),
        cell_occupancy_probs=cell_occupancy_probs,
        ancilla_marginal_probs=ancilla_marginal_probs,
    )


def compute_active_move_breakdown(
    distribution: QuantumStateDistribution,
    move: QuantumMove,
) -> ActiveMoveProbabilityBreakdown:
    """Compute exact marginal ancilla and board-pair probabilities for an active move."""
    if not isinstance(distribution, QuantumStateDistribution):
        raise ValueError("distribution must be a QuantumStateDistribution instance.")
    if move.is_classical_forced or move.ancilla_index is None:
        raise ValueError(f"Move #{move.move_id} has no quantum ancilla.")
    if move.collapsed_cell is not None:
        raise ValueError(f"Move #{move.move_id} is already collapsed.")
    if move.ancilla_index not in distribution.ancilla_marginal_probs:
        raise ValueError(
            f"Move #{move.move_id} ancilla index {move.ancilla_index} is absent from circuit distribution."
        )

    p0, p1 = distribution.ancilla_marginal_probs[move.ancilla_index]

    board_pair_probs: dict[str, float] = {"00": 0.0, "01": 0.0, "10": 0.0, "11": 0.0}
    for entry in distribution.all_basis_states:
        bit_a = (entry.basis_index >> move.cell_a) & 1
        bit_b = (entry.basis_index >> move.cell_b) & 1
        board_pair_probs[f"{bit_a}{bit_b}"] += entry.probability

    has_correlation = (board_pair_probs["00"] + board_pair_probs["11"]) > 1e-9
    return ActiveMoveProbabilityBreakdown(
        move_id=move.move_id,
        ancilla_index=move.ancilla_index,
        cell_a=move.cell_a,
        cell_b=move.cell_b,
        ancilla_prob_0=p0,
        ancilla_prob_1=p1,
        board_pair_probs=board_pair_probs,
        has_board_parity_correlation=has_correlation,
    )


def build_before_after_collapse_comparison(
    state: GameState,
    collapse_event: CollapseEvent,
    quantum_engine: QuantumCircuitEngine,
    post_circuit: QuantumCircuit | None = None,
) -> BeforeAfterCollapseComparison:
    """Reconstruct the exact pre-measurement circuit and compare with post-collapse state.

    Clearly notes that the post-measurement circuit is reconstructed by
    `QuantumCircuitEngine.build_circuit()` using classical assignments, not
    produced by mid-circuit physical wavefunction collapse inside `StatevectorSampler`.
    """
    if not isinstance(state, GameState):
        raise ValueError(f"Expected GameState, got {type(state).__name__}.")
    if not isinstance(collapse_event, CollapseEvent):
        raise ValueError(f"Expected CollapseEvent, got {type(collapse_event).__name__}.")

    trigger_id = collapse_event.trigger_move_id
    trigger_move = next((m for m in state.moves if m.move_id == trigger_id), None)
    if trigger_move is None or trigger_move.ancilla_index is None:
        raise ValueError(f"Could not locate quantum trigger move #{trigger_id} in state.moves.")

    # Identify which collapse events occurred strictly before `collapse_event`.
    earlier_collapsed_moves: set[int] = set()
    found_target = False
    for ev in state.collapse_history:
        if ev is collapse_event or (
            ev.trigger_move_id == collapse_event.trigger_move_id
            and ev.assignments == collapse_event.assignments
        ):
            found_target = True
            break
        earlier_collapsed_moves.update(ev.assignments.keys())

    if not found_target:
        raise ValueError(f"CollapseEvent for trigger move #{trigger_id} not found in collapse_history.")

    pre_cells = [CellState(index=i) for i in range(NUM_CELLS)]
    pre_moves: list[QuantumMove] = []
    post_cells = [CellState(index=i) for i in range(NUM_CELLS)]
    post_moves: list[QuantumMove] = []
    target_assignments = collapse_event.assignments

    for move in state.moves:
        if move.move_id > trigger_id:
            continue
        if move.move_id in earlier_collapsed_moves and move.collapsed_cell is not None:
            pre_moves.append(move)
            pre_cells[move.collapsed_cell].collapse(
                CollapsedMark(move_id=move.move_id, player=move.player)
            )
            post_moves.append(move)
            post_cells[move.collapsed_cell].collapse(
                CollapsedMark(move_id=move.move_id, player=move.player)
            )
        else:
            pre_moves.append(replace(move, collapsed_cell=None))
            if move.move_id in target_assignments:
                target_cell = target_assignments[move.move_id]
                post_moves.append(replace(move, collapsed_cell=target_cell))
                post_cells[target_cell].collapse(
                    CollapsedMark(move_id=move.move_id, player=move.player)
                )
            else:
                post_moves.append(replace(move, collapsed_cell=None))

    pre_circuit = quantum_engine.build_circuit(pre_cells, pre_moves)
    resolved_post_circuit = (
        post_circuit
        if post_circuit is not None
        else quantum_engine.build_circuit(post_cells, post_moves)
    )
    pre_distribution = extract_state_distribution(pre_circuit, quantum_engine)
    post_distribution = extract_state_distribution(resolved_post_circuit, quantum_engine)
    assert pre_distribution is not None and post_distribution is not None

    anc_idx = collapse_event.quantum_measurement.ancilla_index
    pre_p0, pre_p1 = pre_distribution.ancilla_marginal_probs[anc_idx]
    qm = collapse_event.quantum_measurement

    return BeforeAfterCollapseComparison(
        trigger_move_id=trigger_id,
        ancilla_index=anc_idx,
        cell_a=trigger_move.cell_a,
        cell_b=trigger_move.cell_b,
        pre_circuit=pre_circuit,
        pre_distribution=pre_distribution,
        pre_trigger_prob_0=pre_p0,
        pre_trigger_prob_1=pre_p1,
        sampled_bit=qm.sampled_bit,
        collapsed_cell=qm.collapsed_cell,
        shots=qm.shots,
        post_circuit=resolved_post_circuit,
        post_distribution=post_distribution,
        cascade_assignments=dict(collapse_event.cascade_resolution.cascade_assignments),
        reconstruction_note=(
            "Qiskit's StatevectorSampler does not support mid-circuit measurements; "
            "this post-collapse circuit was classically reconstructed by QuantumCircuitEngine "
            "using Pauli-X gates to fix the collapsed cells and move ancillas determined by "
            "the 1-shot trigger measurement plus the deterministic classical BFS cascade."
        ),
    )


def run_sampling_experiment(
    circuit: QuantumCircuit,
    quantum_engine: QuantumCircuitEngine,
    target_move: QuantumMove,
    shots: int,
    seed: int | None = None,
) -> SamplingExperimentResult:
    """Execute a non-destructive multi-shot StatevectorSampler experiment on `target_move`.

    Clones `circuit` before adding a terminal measurement so the active game
    state and circuit are never modified.
    """
    if not isinstance(circuit, QuantumCircuit):
        raise ValueError(f"Expected QuantumCircuit, got {type(circuit).__name__}.")
    if shots not in VALID_EXPERIMENT_SHOTS:
        raise ValueError(f"shots must be one of {VALID_EXPERIMENT_SHOTS}, got {shots}.")
    if target_move.is_classical_forced or target_move.ancilla_index is None:
        raise ValueError(f"Move #{target_move.move_id} has no quantum ancilla to sample.")
    if target_move.collapsed_cell is not None:
        raise ValueError(f"Move #{target_move.move_id} is already collapsed.")

    report = quantum_engine.ensure_compatible()

    # Theoretical marginals computed directly from unmeasured pure statevector.
    dist = extract_state_distribution(circuit, quantum_engine)
    if dist is None:
        raise QuantumBackendError("Cannot run sampling experiment on an empty circuit.")
    theo_0, theo_1 = dist.ancilla_marginal_probs[target_move.ancilla_index]

    # Measure cloned circuit with requested shots.
    qc_exp = quantum_engine.build_measurement_circuit(circuit, target_move)
    sampler = StatevectorSampler(default_shots=shots, seed=seed)
    job = sampler.run([qc_exp], shots=shots)
    pub_result = job.result()[0]
    raw_counts = pub_result.data.collapse_bit.get_counts()

    count_0 = int(raw_counts.get("0", 0))
    count_1 = int(raw_counts.get("1", 0))
    if count_0 + count_1 != shots:
        raise QuantumBackendError(
            f"StatevectorSampler returned {count_0 + count_1} shots, expected {shots}."
        )

    emp_0 = count_0 / shots
    emp_1 = count_1 / shots
    err_0 = abs(emp_0 - theo_0)
    err_1 = abs(emp_1 - theo_1)
    std_err = float(np.sqrt(max(0.0, theo_0 * theo_1) / shots))

    return SamplingExperimentResult(
        move_id=target_move.move_id,
        ancilla_index=target_move.ancilla_index,
        cell_a=target_move.cell_a,
        cell_b=target_move.cell_b,
        shots=shots,
        seed=seed,
        counts={"0": count_0, "1": count_1},
        empirical_probs={"0": emp_0, "1": emp_1},
        theoretical_probs={"0": theo_0, "1": theo_1},
        absolute_errors={"0": err_0, "1": err_1},
        max_absolute_error=max(err_0, err_1),
        theoretical_normalization=dist.normalization_sum,
        empirical_normalization=emp_0 + emp_1,
        standard_error=std_err,
        qiskit_version=report.qiskit_version,
    )
