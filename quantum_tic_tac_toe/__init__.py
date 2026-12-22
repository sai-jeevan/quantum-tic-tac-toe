"""Core Quantum Tic-Tac-Toe package (Stage 1 modules)."""

from quantum_tic_tac_toe.graph_engine import CycleInfo, EntanglementGraphEngine
from quantum_tic_tac_toe.models import (
    MAX_MOVES,
    NUM_CELLS,
    WIN_LINES,
    CascadeResolutionResult,
    CellState,
    CollapseEvent,
    CollapsedMark,
    GameState,
    GameStatus,
    InvalidMoveError,
    Player,
    QTTTError,
    QuantumBackendError,
    QuantumMeasurementResult,
    QuantumMove,
    SpookyMark,
    TurnSnapshot,
    WinResult,
)
from quantum_tic_tac_toe.quantum_engine import (
    QiskitCompatibilityReport,
    QuantumCircuitEngine,
    verify_qiskit_compatibility,
)

__all__ = [
    "CascadeResolutionResult",
    "CellState",
    "CollapseEvent",
    "CollapsedMark",
    "CycleInfo",
    "EntanglementGraphEngine",
    "GameState",
    "GameStatus",
    "InvalidMoveError",
    "MAX_MOVES",
    "NUM_CELLS",
    "Player",
    "QTTTError",
    "QiskitCompatibilityReport",
    "QuantumBackendError",
    "QuantumCircuitEngine",
    "QuantumMeasurementResult",
    "QuantumMove",
    "SpookyMark",
    "TurnSnapshot",
    "WIN_LINES",
    "WinResult",
    "verify_qiskit_compatibility",
]
