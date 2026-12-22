"""Domain models, constants, and state structures for Quantum Tic-Tac-Toe."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum

NUM_CELLS: int = 9
MAX_MOVES: int = 9

WIN_LINES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)


class QTTTError(Exception):
    """Base exception for Quantum Tic-Tac-Toe domain errors."""


class InvalidMoveError(QTTTError):
    """Raised when a move or collapse transition violates game rules."""


class QuantumBackendError(QTTTError):
    """Raised when Qiskit SDK / StatevectorSampler verification or execution fails."""


class Player(str, Enum):
    """Active players in Quantum Tic-Tac-Toe."""

    X = "X"
    O = "O"

    @property
    def opponent(self) -> "Player":
        """Return the opposing player."""
        return Player.O if self is Player.X else Player.X


class GameStatus(str, Enum):
    """Overall game lifecycle status."""

    IN_PROGRESS = "in_progress"
    X_WIN = "x_win"
    O_WIN = "o_win"
    DRAW = "draw"


@dataclass(frozen=True)
class SpookyMark:
    """An uncollapsed quantum mark on a board cell paired with a partner cell."""

    move_id: int
    player: Player
    partner_cell: int

    def __post_init__(self) -> None:
        if not 1 <= self.move_id <= MAX_MOVES:
            raise ValueError(f"move_id must be in 1..{MAX_MOVES}, got {self.move_id}")
        if not 0 <= self.partner_cell < NUM_CELLS:
            raise ValueError(f"partner_cell must be in 0..{NUM_CELLS - 1}, got {self.partner_cell}")


@dataclass(frozen=True)
class CollapsedMark:
    """A classically collapsed mark permanently occupying a cell."""

    move_id: int
    player: Player

    def __post_init__(self) -> None:
        if not 1 <= self.move_id <= MAX_MOVES:
            raise ValueError(f"move_id must be in 1..{MAX_MOVES}, got {self.move_id}")


@dataclass
class CellState:
    """Mutable state of a single 3x3 board cell (index 0..8)."""

    index: int
    spooky_marks: list[SpookyMark] = field(default_factory=list)
    collapsed_mark: CollapsedMark | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.index < NUM_CELLS:
            raise ValueError(f"Cell index must be in 0..{NUM_CELLS - 1}, got {self.index}")

    @property
    def row(self) -> int:
        """Zero-based board row (0..2)."""
        return self.index // 3

    @property
    def col(self) -> int:
        """Zero-based board column (0..2)."""
        return self.index % 3

    @property
    def is_collapsed(self) -> bool:
        """Return True once this cell holds a classically collapsed mark."""
        return self.collapsed_mark is not None

    def add_spooky_mark(self, mark: SpookyMark) -> None:
        """Attach an uncollapsed spooky mark to this cell if it is not yet collapsed."""
        if self.is_collapsed:
            raise InvalidMoveError(f"Cell {self.index} is already collapsed and cannot accept spooky marks.")
        if mark.partner_cell == self.index:
            raise InvalidMoveError(f"Spooky mark partner_cell cannot equal cell index {self.index}.")
        if any(existing.move_id == mark.move_id for existing in self.spooky_marks):
            raise InvalidMoveError(f"Move {mark.move_id} already has a spooky mark on cell {self.index}.")
        self.spooky_marks.append(mark)

    def remove_spooky_mark(self, move_id: int) -> None:
        """Remove a spooky mark belonging to move_id if present."""
        self.spooky_marks = [mark for mark in self.spooky_marks if mark.move_id != move_id]

    def collapse(self, mark: CollapsedMark) -> None:
        """Permanently collapse this cell to a classical mark and clear active spooky marks."""
        if self.is_collapsed:
            raise InvalidMoveError(
                f"Cell {self.index} is already collapsed to {self.collapsed_mark} and cannot collapse again."
            )
        self.collapsed_mark = mark
        self.spooky_marks.clear()


@dataclass(frozen=True)
class QuantumMove:
    """Record of a move played by X or O (quantum two-cell or forced final classical cell)."""

    move_id: int
    ancilla_index: int | None
    player: Player
    cell_a: int
    cell_b: int
    is_classical_forced: bool = False
    collapsed_cell: int | None = None

    def __post_init__(self) -> None:
        if not 1 <= self.move_id <= MAX_MOVES:
            raise ValueError(f"move_id must be in 1..{MAX_MOVES}, got {self.move_id}")
        if not (0 <= self.cell_a < NUM_CELLS and 0 <= self.cell_b < NUM_CELLS):
            raise ValueError(f"Move cells must be in 0..{NUM_CELLS - 1}, got ({self.cell_a}, {self.cell_b})")

        if self.is_classical_forced:
            if self.cell_a != self.cell_b:
                raise ValueError("Forced classical single-cell move must have cell_a == cell_b.")
            if self.ancilla_index is not None:
                raise ValueError("Forced classical single-cell move must not allocate a quantum ancilla.")
        else:
            if self.cell_a == self.cell_b:
                raise ValueError("Quantum move must target two distinct cells.")
            if self.ancilla_index is None or not (0 <= self.ancilla_index < MAX_MOVES):
                raise ValueError(
                    f"Quantum move ancilla_index must be in 0..{MAX_MOVES - 1}, got {self.ancilla_index}"
                )

        if self.collapsed_cell is not None and self.collapsed_cell not in (self.cell_a, self.cell_b):
            raise ValueError(
                f"collapsed_cell {self.collapsed_cell} must be one of ({self.cell_a}, {self.cell_b})"
            )

    def with_collapsed_cell(self, cell: int) -> "QuantumMove":
        """Return a copy of this move collapsed onto the given cell."""
        if self.collapsed_cell is not None:
            raise InvalidMoveError(f"Move {self.move_id} is already collapsed to cell {self.collapsed_cell}.")
        if cell not in (self.cell_a, self.cell_b):
            raise InvalidMoveError(
                f"Move {self.move_id} cannot collapse to cell {cell}; valid targets are ({self.cell_a}, {self.cell_b})."
            )
        return replace(self, collapsed_cell=cell)


@dataclass(frozen=True)
class QuantumMeasurementResult:
    """Actual 1-shot quantum measurement outcome obtained from Qiskit StatevectorSampler."""

    trigger_move_id: int
    ancilla_index: int
    sampled_bit: int
    collapsed_cell: int
    shots: int = 1
    measurement_circuit_text: str = ""
    qiskit_version: str = ""

    def __post_init__(self) -> None:
        if self.sampled_bit not in (0, 1):
            raise ValueError(f"sampled_bit must be 0 or 1, got {self.sampled_bit}")
        if self.shots != 1:
            raise ValueError(f"Quantum collapse measurement requires shots=1, got {self.shots}")
        if not 0 <= self.collapsed_cell < NUM_CELLS:
            raise ValueError(f"collapsed_cell must be in 0..{NUM_CELLS - 1}, got {self.collapsed_cell}")


@dataclass(frozen=True)
class CascadeResolutionResult:
    """Deterministic classical graph cascade following a quantum trigger measurement."""

    trigger_move_id: int
    trigger_cell: int
    cycle_cells: tuple[int, ...]
    cycle_move_ids: tuple[int, ...]
    component_cells: tuple[int, ...]
    cascade_assignments: dict[int, int]
    all_assignments: dict[int, int]


@dataclass(frozen=True)
class CollapseEvent:
    """Full audit record separating quantum measurement from classical graph cascade."""

    trigger_move_id: int
    quantum_measurement: QuantumMeasurementResult
    cascade_resolution: CascadeResolutionResult
    assignments: dict[int, int]


@dataclass(frozen=True)
class WinResult:
    """Outcome of classical 3-in-a-row and draw evaluation."""

    status: GameStatus = GameStatus.IN_PROGRESS
    winning_lines: dict[Player, tuple[tuple[int, int, int], ...]] = field(default_factory=dict)
    scores: dict[Player, float] = field(
        default_factory=lambda: {Player.X: 0.0, Player.O: 0.0}
    )
    tie_breaker_max_move_id: dict[Player, int] = field(default_factory=dict)
    reason: str = ""


@dataclass(frozen=True)
class TurnSnapshot:
    """Immutable turn-by-turn history entry for inspection and replay."""

    turn_number: int
    move: QuantumMove
    collapse_event: CollapseEvent | None
    cell_labels: tuple[str, ...]
    status_after: GameStatus


@dataclass
class GameState:
    """Complete Quantum Tic-Tac-Toe state container."""

    cells: list[CellState] = field(default_factory=lambda: [CellState(index=i) for i in range(NUM_CELLS)])
    moves: list[QuantumMove] = field(default_factory=list)
    active_move_ids: set[int] = field(default_factory=set)
    current_player: Player = Player.X
    next_move_id: int = 1
    next_ancilla_index: int = 0
    collapse_history: list[CollapseEvent] = field(default_factory=list)
    history: list[TurnSnapshot] = field(default_factory=list)
    win_result: WinResult = field(default_factory=WinResult)
    sampler_seed: int | None = None

    def __post_init__(self) -> None:
        if len(self.cells) != NUM_CELLS:
            raise ValueError(f"GameState requires exactly {NUM_CELLS} cells, got {len(self.cells)}")

    @property
    def collapsed_cells(self) -> set[int]:
        """Return indices of all cells that are currently classically collapsed."""
        return {cell.index for cell in self.cells if cell.is_collapsed}

    @property
    def uncollapsed_cells(self) -> list[int]:
        """Return sorted indices of cells that are not yet classically collapsed."""
        return [cell.index for cell in self.cells if not cell.is_collapsed]

    @property
    def is_game_over(self) -> bool:
        """Return True if the game has ended in a win or draw."""
        return self.win_result.status is not GameStatus.IN_PROGRESS
