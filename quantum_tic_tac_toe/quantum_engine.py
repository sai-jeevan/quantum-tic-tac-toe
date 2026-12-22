"""Qiskit 2.x circuit builder and StatevectorSampler measurement engine."""

from __future__ import annotations

from dataclasses import dataclass

import qiskit
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.primitives import BaseSamplerV2, StatevectorSampler
from qiskit.quantum_info import Statevector

from quantum_tic_tac_toe.models import (
    MAX_MOVES,
    NUM_CELLS,
    CellState,
    QuantumBackendError,
    QuantumMeasurementResult,
    QuantumMove,
)


@dataclass(frozen=True)
class QiskitCompatibilityReport:
    """Verification report for the installed Qiskit SDK 2.x and StatevectorSampler."""

    qiskit_version: str
    sampler_class: str
    supports_sampler_v2: bool
    supports_one_shot: bool
    statevector_available: bool


def verify_qiskit_compatibility(seed: int | None = 0) -> QiskitCompatibilityReport:
    """Verify Qiskit >= 2.0 and StatevectorSampler V2 single-shot compatibility."""
    version_str = getattr(qiskit, "__version__", "0.0.0")
    try:
        major_version = int(version_str.split(".", 1)[0])
    except (ValueError, IndexError) as exc:
        raise QuantumBackendError(f"Unparseable Qiskit version string: {version_str!r}") from exc

    if major_version < 2:
        raise QuantumBackendError(
            f"Qiskit SDK 2.x is required, but version {version_str!r} is installed."
        )

    if not issubclass(StatevectorSampler, BaseSamplerV2):
        raise QuantumBackendError(
            "StatevectorSampler does not implement Qiskit BaseSamplerV2 as expected."
        )

    # Probe a minimal 1-qubit circuit with shots=1 and BitArray decoding.
    try:
        probe_q = QuantumRegister(1, "q")
        probe_c = ClassicalRegister(1, "probe_bit")
        probe_qc = QuantumCircuit(probe_q, probe_c)
        probe_qc.h(probe_q[0])

        sv = Statevector.from_instruction(probe_qc)
        statevector_ok = len(sv) == 2

        probe_qc.measure(probe_q[0], probe_c[0])
        sampler = StatevectorSampler(default_shots=1, seed=seed)
        pub_result = sampler.run([probe_qc], shots=1).result()[0]
        bitstrings = pub_result.data.probe_bit.get_bitstrings()
        one_shot_ok = len(bitstrings) == 1 and bitstrings[0] in ("0", "1")
    except Exception as exc:
        raise QuantumBackendError(
            f"StatevectorSampler single-shot compatibility check failed on Qiskit {version_str}: {exc}"
        ) from exc

    if not one_shot_ok:
        raise QuantumBackendError(
            f"Unexpected StatevectorSampler single-shot output on Qiskit {version_str}."
        )

    return QiskitCompatibilityReport(
        qiskit_version=version_str,
        sampler_class=f"{StatevectorSampler.__module__}.{StatevectorSampler.__name__}",
        supports_sampler_v2=True,
        supports_one_shot=True,
        statevector_available=statevector_ok,
    )


class QuantumCircuitEngine:
    """Builds and simulates Quantum Tic-Tac-Toe circuits using Qiskit 2.x.

    Register layout:
    - `cell`: 9 board qubits representing cells 0..8.
    - `move`: up to 9 move ancilla qubits (one per quantum two-cell move; forced
      classical single-cell moves do not allocate an ancilla qubit).
    """

    def __init__(self, seed: int | None = None, verify_on_init: bool = True) -> None:
        self.seed = seed
        self.compatibility_report: QiskitCompatibilityReport | None = (
            verify_qiskit_compatibility(seed=seed) if verify_on_init else None
        )

    def ensure_compatible(self) -> QiskitCompatibilityReport:
        """Verify Qiskit compatibility lazily if not already verified."""
        if self.compatibility_report is None:
            self.compatibility_report = verify_qiskit_compatibility(seed=self.seed)
        return self.compatibility_report

    def build_circuit(
        self,
        cells: list[CellState],
        moves: list[QuantumMove],
    ) -> QuantumCircuit:
        """Build the pure-state QuantumCircuit reflecting collapsed cells and active moves.

        Previously collapsed cells and moves are prepared deterministically in the
        computational basis (separated by a barrier when active moves also exist) so
        subsequent StatevectorSampler runs cannot re-randomize collapsed outcomes.
        Active quantum moves apply `H` on their move ancilla followed by `X` and `CX`
        operations onto their two target board qubits.
        """
        if len(cells) != NUM_CELLS:
            raise ValueError(f"Expected {NUM_CELLS} cells, got {len(cells)}.")

        quantum_moves = [m for m in moves if not m.is_classical_forced]
        if len(quantum_moves) > MAX_MOVES:
            raise ValueError(f"At most {MAX_MOVES} move ancilla qubits are allowed, got {len(quantum_moves)}.")

        # Validate contiguous, unique ancilla indices bounded strictly below MAX_MOVES.
        ancilla_indices = [m.ancilla_index for m in quantum_moves]
        if any(idx is None or not (0 <= idx < MAX_MOVES) for idx in ancilla_indices):
            raise ValueError(f"Invalid ancilla indices detected: {ancilla_indices}")
        if len(set(ancilla_indices)) != len(ancilla_indices):
            raise ValueError(f"Duplicate ancilla indices detected: {ancilla_indices}")

        num_ancillas = (max(ancilla_indices) + 1) if ancilla_indices else 0
        if num_ancillas > MAX_MOVES:
            raise ValueError(f"Allocated ancillas ({num_ancillas}) exceed limit {MAX_MOVES}.")

        board_reg = QuantumRegister(NUM_CELLS, name="cell")
        if num_ancillas > 0:
            anc_reg = QuantumRegister(num_ancillas, name="move")
            qc = QuantumCircuit(board_reg, anc_reg, name="quantum_ttt")
        else:
            anc_reg = None
            qc = QuantumCircuit(board_reg, name="quantum_ttt")

        collapsed_cells = [cell for cell in cells if cell.is_collapsed]
        collapsed_quantum_moves = [m for m in quantum_moves if m.collapsed_cell is not None]
        active_quantum_moves = [m for m in quantum_moves if m.collapsed_cell is None]

        # 1. Prepare deterministic classical basis states for collapsed cells and moves.
        for cell in collapsed_cells:
            qc.x(board_reg[cell.index])

        if anc_reg is not None:
            for move in collapsed_quantum_moves:
                assert move.ancilla_index is not None
                if move.collapsed_cell == move.cell_b:
                    qc.x(anc_reg[move.ancilla_index])

        if (collapsed_cells or collapsed_quantum_moves) and active_quantum_moves:
            qc.barrier()

        # 2. Encode active two-cell quantum superpositions using H + X + CX.
        if anc_reg is not None:
            for move in active_quantum_moves:
                assert move.ancilla_index is not None
                anc_qubit = anc_reg[move.ancilla_index]
                qc.h(anc_qubit)
                qc.x(board_reg[move.cell_a])
                qc.cx(anc_qubit, board_reg[move.cell_a])
                qc.cx(anc_qubit, board_reg[move.cell_b])

        return qc

    def compute_statevector(self, qc: QuantumCircuit) -> Statevector:
        """Compute the exact pure Statevector of an unmeasured QuantumCircuit."""
        self._assert_no_measurements(qc)
        return Statevector.from_instruction(qc)

    def build_measurement_circuit(
        self,
        qc: QuantumCircuit,
        trigger_move: QuantumMove,
    ) -> QuantumCircuit:
        """Clone `qc` and append a terminal measurement on `trigger_move`'s ancilla."""
        self._assert_no_measurements(qc)
        if trigger_move.is_classical_forced or trigger_move.ancilla_index is None:
            raise ValueError(f"Move {trigger_move.move_id} has no quantum ancilla to measure.")
        if trigger_move.collapsed_cell is not None:
            raise ValueError(f"Move {trigger_move.move_id} is already collapsed.")

        move_regs = [reg for reg in qc.qregs if reg.name == "move"]
        if not move_regs:
            raise QuantumBackendError("Quantum circuit does not contain a 'move' ancilla register.")
        anc_reg = move_regs[0]
        if trigger_move.ancilla_index >= len(anc_reg):
            raise QuantumBackendError(
                f"Ancilla index {trigger_move.ancilla_index} out of bounds for register size {len(anc_reg)}."
            )

        qc_meas = qc.copy(name="quantum_ttt_measure")
        meas_anc_reg = [reg for reg in qc_meas.qregs if reg.name == "move"][0]
        collapse_reg = ClassicalRegister(1, name="collapse_bit")
        qc_meas.add_register(collapse_reg)
        qc_meas.barrier()
        qc_meas.measure(meas_anc_reg[trigger_move.ancilla_index], collapse_reg[0])
        return qc_meas

    def measure_trigger_move(
        self,
        cells: list[CellState],
        moves: list[QuantumMove],
        trigger_move: QuantumMove,
        seed: int | None = None,
    ) -> QuantumMeasurementResult:
        """Execute 1-shot measurement on `trigger_move`'s ancilla via StatevectorSampler."""
        report = self.ensure_compatible()
        qc = self.build_circuit(cells, moves)
        qc_meas = self.build_measurement_circuit(qc, trigger_move)

        effective_seed = self.seed if seed is None else seed
        sampler = StatevectorSampler(default_shots=1, seed=effective_seed)
        job = sampler.run([qc_meas], shots=1)
        pub_result = job.result()[0]
        bitstrings = pub_result.data.collapse_bit.get_bitstrings()
        if len(bitstrings) != 1 or bitstrings[0] not in ("0", "1"):
            raise QuantumBackendError(f"Expected single 1-bit outcome from StatevectorSampler, got {bitstrings!r}")

        sampled_bit = int(bitstrings[0])
        collapsed_cell = trigger_move.cell_a if sampled_bit == 0 else trigger_move.cell_b
        assert trigger_move.ancilla_index is not None

        return QuantumMeasurementResult(
            trigger_move_id=trigger_move.move_id,
            ancilla_index=trigger_move.ancilla_index,
            sampled_bit=sampled_bit,
            collapsed_cell=collapsed_cell,
            shots=1,
            measurement_circuit_text=str(qc_meas.draw(output="text")),
            qiskit_version=report.qiskit_version,
        )

    @staticmethod
    def _assert_no_measurements(qc: QuantumCircuit) -> None:
        """Ensure a circuit contains no mid-circuit or terminal measurements/control-flow."""
        forbidden_ops = {"measure", "reset", "if_else", "while_loop", "for_loop"}
        for inst in qc.data:
            if inst.operation.name in forbidden_ops:
                raise QuantumBackendError(
                    f"StatevectorSampler circuit cannot contain {inst.operation.name!r} before terminal measurement."
                )
