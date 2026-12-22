"""Turn-based Quantum Tic-Tac-Toe game engine coordinating models, graph, and Qiskit circuit."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from quantum_tic_tac_toe.graph_engine import CycleInfo, EntanglementGraphEngine
from quantum_tic_tac_toe.models import (
    MAX_MOVES,
    NUM_CELLS,
    WIN_LINES,
    CollapsedMark,
    CollapseEvent,
    GameState,
    GameStatus,
    InvalidMoveError,
    Player,
    QuantumMove,
    SpookyMark,
    TurnSnapshot,
    WinResult,
)
from quantum_tic_tac_toe.quantum_engine import QuantumCircuitEngine

_UNSET = object()


class GameEngine:
    """Orchestrates two-player Quantum Tic-Tac-Toe gameplay.

    Game rules implemented:
    - Players X and O alternate turns starting with X.
    - On normal turns (>= 2 uncollapsed cells available), a player selects two
      distinct uncollapsed cells to create a two-cell quantum superposition
      encoded on a dedicated move ancilla via `QuantumCircuitEngine`.
    - Active moves are tracked in `EntanglementGraphEngine` (NetworkX MultiGraph)
      to detect cycles after every move.
    - When a cycle closes, `StatevectorSampler` (shots=1) measures the cycle-closing
      trigger move's ancilla, and deterministic BFS cascade resolves the remaining
      cyclic component without touching unrelated active components.
    - When only one uncollapsed cell remains, the current player must place a
      forced classical single-cell ninth move without allocating a quantum ancilla.
    - Simultaneous 3-in-a-row wins after a collapse follow the standard Quantum
      Tic-Tac-Toe tie-breaker: the player whose winning line has the smallest
      maximum `move_id` wins (`1.0` vs `0.5`).
    """

    def __init__(
        self,
        sampler_seed: int | None = None,
        verify_quantum_backend: bool = True,
    ) -> None:
        self.sampler_seed = sampler_seed
        self._rng: np.random.Generator | None = (
            np.random.default_rng(sampler_seed) if sampler_seed is not None else None
        )
        self.graph_engine = EntanglementGraphEngine()
        self.quantum_engine = QuantumCircuitEngine(
            seed=sampler_seed,
            verify_on_init=verify_quantum_backend,
        )
        self.state = GameState(sampler_seed=sampler_seed)
        self.current_circuit: QuantumCircuit = self.quantum_engine.build_circuit(
            self.state.cells,
            self.state.moves,
        )

    @property
    def is_forced_classical_turn(self) -> bool:
        """Return True when exactly one uncollapsed cell remains and the game is active."""
        return not self.state.is_game_over and len(self.state.uncollapsed_cells) == 1

    def restart(self, sampler_seed: int | None | object = _UNSET) -> GameState:
        """Reset board, graph topology, quantum circuit, and history for a new game."""
        if sampler_seed is not _UNSET:
            self.sampler_seed = sampler_seed  # type: ignore[assignment]

        self._rng = (
            np.random.default_rng(self.sampler_seed)
            if self.sampler_seed is not None
            else None
        )
        self.quantum_engine.seed = self.sampler_seed
        self.graph_engine.reset()
        self.state = GameState(sampler_seed=self.sampler_seed)
        self.current_circuit = self.quantum_engine.build_circuit(
            self.state.cells,
            self.state.moves,
        )
        return self.state

    def play_move(
        self,
        cell_a: int,
        cell_b: int | None = None,
        player: Player | None = None,
    ) -> TurnSnapshot:
        """Dispatch either a two-cell quantum move or a forced single-cell classical move."""
        if cell_b is None:
            return self.play_forced_classical_move(cell_a, player=player)
        return self.play_quantum_move(cell_a, cell_b, player=player)

    def play_quantum_move(
        self,
        cell_a: int,
        cell_b: int,
        player: Player | None = None,
    ) -> TurnSnapshot:
        """Play a quantum move across two distinct uncollapsed cells."""
        self._validate_turn_preconditions(player)
        self._validate_cell_index(cell_a, label="cell_a")
        self._validate_cell_index(cell_b, label="cell_b")

        uncollapsed = self.state.uncollapsed_cells
        if len(uncollapsed) < 2:
            raise InvalidMoveError(
                "Only one uncollapsed cell remains; play a forced classical move on "
                f"cell {uncollapsed[0]} instead."
                if len(uncollapsed) == 1
                else "No uncollapsed cells remain."
            )
        if cell_a == cell_b:
            raise InvalidMoveError(
                f"Quantum move requires two distinct cells, got ({cell_a}, {cell_b})."
            )
        if self.state.cells[cell_a].is_collapsed:
            raise InvalidMoveError(f"Cell {cell_a} is already collapsed and cannot be occupied again.")
        if self.state.cells[cell_b].is_collapsed:
            raise InvalidMoveError(f"Cell {cell_b} is already collapsed and cannot be occupied again.")
        if self.state.next_ancilla_index >= MAX_MOVES:
            raise InvalidMoveError(f"Maximum quantum ancilla limit ({MAX_MOVES}) reached.")

        active_player = self.state.current_player
        move = QuantumMove(
            move_id=self.state.next_move_id,
            ancilla_index=self.state.next_ancilla_index,
            player=active_player,
            cell_a=cell_a,
            cell_b=cell_b,
            is_classical_forced=False,
        )

        collapse_event: CollapseEvent | None = None
        cycle_info: CycleInfo | None = None

        # Run graph cycle check and (if needed) quantum measurement + cascade atomically
        # before committing state mutations so errors never leave state half-updated.
        try:
            cycle_info = self.graph_engine.add_quantum_move(move)
            prospective_moves = [*self.state.moves, move]
            if cycle_info is not None:
                collapse_seed = self._next_collapse_seed()
                measurement = self.quantum_engine.measure_trigger_move(
                    cells=self.state.cells,
                    moves=prospective_moves,
                    trigger_move=move,
                    seed=collapse_seed,
                )
                cascade = self.graph_engine.resolve_component_cascade(
                    trigger_move_id=move.move_id,
                    trigger_cell=measurement.collapsed_cell,
                    cycle_info=cycle_info,
                )
                collapse_event = CollapseEvent(
                    trigger_move_id=move.move_id,
                    quantum_measurement=measurement,
                    cascade_resolution=cascade,
                    assignments=dict(cascade.all_assignments),
                )
        except Exception:
            # Roll back only if the edge was added and not yet resolved by cascade.
            if move.move_id in self.graph_engine.active_move_ids:
                self.graph_engine.graph.remove_edge(move.cell_a, move.cell_b, key=move.move_id)
                self.graph_engine._move_endpoints.pop(move.move_id, None)  # noqa: SLF001
            raise

        # Commit move and spooky marks to GameState.
        self.state.moves.append(move)
        self.state.active_move_ids.add(move.move_id)
        self.state.cells[cell_a].add_spooky_mark(
            SpookyMark(move_id=move.move_id, player=active_player, partner_cell=cell_b)
        )
        self.state.cells[cell_b].add_spooky_mark(
            SpookyMark(move_id=move.move_id, player=active_player, partner_cell=cell_a)
        )

        # Apply collapse updates if a cycle triggered resolution.
        if collapse_event is not None:
            self._apply_collapse_event(collapse_event)

        # Rebuild active quantum circuit reflecting current classical & uncollapsed state.
        self.current_circuit = self.quantum_engine.build_circuit(
            self.state.cells,
            self.state.moves,
        )

        # Evaluate classical win/draw conditions and record snapshot.
        self.state.win_result = self._evaluate_winner()
        committed_move = self.state.moves[-1]
        self.state.next_move_id += 1
        self.state.next_ancilla_index += 1
        self.state.current_player = active_player.opponent

        snapshot = TurnSnapshot(
            turn_number=len(self.state.history) + 1,
            move=committed_move,
            collapse_event=collapse_event,
            cell_labels=self._format_cell_labels(),
            status_after=self.state.win_result.status,
        )
        self.state.history.append(snapshot)
        return snapshot

    def play_forced_classical_move(
        self,
        cell: int,
        player: Player | None = None,
    ) -> TurnSnapshot:
        """Play a forced single-cell classical move when only one uncollapsed cell remains.

        This move is assigned to the active player, occupies the sole remaining
        uncollapsed cell, allocates NO quantum ancilla, and triggers win/draw evaluation.
        """
        self._validate_turn_preconditions(player)
        self._validate_cell_index(cell, label="cell")

        uncollapsed = self.state.uncollapsed_cells
        if len(uncollapsed) != 1:
            raise InvalidMoveError(
                "Forced classical single-cell move is only allowed when exactly 1 uncollapsed cell "
                f"remains (currently {len(uncollapsed)} available)."
            )
        if cell != uncollapsed[0]:
            raise InvalidMoveError(
                f"Cell {cell} is already collapsed; the only available final cell is {uncollapsed[0]}."
            )
        if self.state.cells[cell].is_collapsed:
            raise InvalidMoveError(f"Cell {cell} is already collapsed and cannot be occupied again.")

        active_player = self.state.current_player
        move = QuantumMove(
            move_id=self.state.next_move_id,
            ancilla_index=None,
            player=active_player,
            cell_a=cell,
            cell_b=cell,
            is_classical_forced=True,
            collapsed_cell=cell,
        )

        self.graph_engine.mark_cell_collapsed(cell)
        self.state.cells[cell].collapse(CollapsedMark(move_id=move.move_id, player=active_player))
        self.state.moves.append(move)

        self.current_circuit = self.quantum_engine.build_circuit(
            self.state.cells,
            self.state.moves,
        )
        self.state.win_result = self._evaluate_winner()

        self.state.next_move_id += 1
        # Forced classical moves must NOT allocate or advance next_ancilla_index.
        self.state.current_player = active_player.opponent

        snapshot = TurnSnapshot(
            turn_number=len(self.state.history) + 1,
            move=move,
            collapse_event=None,
            cell_labels=self._format_cell_labels(),
            status_after=self.state.win_result.status,
        )
        self.state.history.append(snapshot)
        return snapshot

    def get_statevector(self) -> Statevector:
        """Compute the exact pure Statevector of the current active QuantumCircuit."""
        return self.quantum_engine.compute_statevector(self.current_circuit)

    def get_valid_moves(self) -> list[tuple[int, int]]:
        """Return all currently legal cell selections as `(cell_a, cell_b)` pairs."""
        if self.state.is_game_over or self.state.next_move_id > MAX_MOVES:
            return []
        uncollapsed = self.state.uncollapsed_cells
        if len(uncollapsed) == 1:
            return [(uncollapsed[0], uncollapsed[0])]
        pairs: list[tuple[int, int]] = []
        for idx, a in enumerate(uncollapsed):
            for b in uncollapsed[idx + 1 :]:
                pairs.append((a, b))
        return pairs

    def _validate_turn_preconditions(self, player: Player | None) -> None:
        """Validate game-active state, move limits, and turn ownership."""
        if self.state.is_game_over:
            raise InvalidMoveError(
                f"Game is already over ({self.state.win_result.status.value}). Restart to play again."
            )
        if self.state.next_move_id > MAX_MOVES:
            raise InvalidMoveError(f"Maximum number of moves ({MAX_MOVES}) has already been reached.")
        if player is not None and player is not self.state.current_player:
            raise InvalidMoveError(
                f"It is Player {self.state.current_player.value}'s turn, not Player {player.value}."
            )

    @staticmethod
    def _validate_cell_index(cell: int, label: str) -> None:
        """Validate that `cell` is an integer in 0..8 (excluding bool)."""
        if isinstance(cell, bool) or not isinstance(cell, int):
            raise InvalidMoveError(f"{label} must be an integer in 0..{NUM_CELLS - 1}, got {cell!r}.")
        if not 0 <= cell < NUM_CELLS:
            raise InvalidMoveError(f"{label} must be in 0..{NUM_CELLS - 1}, got {cell}.")

    def _next_collapse_seed(self) -> int | None:
        """Derive a deterministic per-collapse seed when `sampler_seed` is configured."""
        if self._rng is None:
            return None
        return int(self._rng.integers(0, 2**31 - 1))

    def _apply_collapse_event(self, collapse_event: CollapseEvent) -> None:
        """Apply a resolved collapse event onto `self.state.cells`, `moves`, and history."""
        move_by_id = {move.move_id: move for move in self.state.moves}

        for move_id, collapsed_cell in collapse_event.assignments.items():
            move = move_by_id.get(move_id)
            if move is None:
                raise InvalidMoveError(f"Collapse referenced unknown move_id {move_id}.")

            # Clear spooky marks from both endpoints of the resolved move.
            self.state.cells[move.cell_a].remove_spooky_mark(move_id)
            self.state.cells[move.cell_b].remove_spooky_mark(move_id)

            # Update the collapsed move record and permanently collapse the target cell.
            updated_move = move.with_collapsed_cell(collapsed_cell)
            move_idx = next(i for i, m in enumerate(self.state.moves) if m.move_id == move_id)
            self.state.moves[move_idx] = updated_move
            self.state.active_move_ids.discard(move_id)
            self.state.cells[collapsed_cell].collapse(
                CollapsedMark(move_id=move_id, player=move.player)
            )

        self.state.collapse_history.append(collapse_event)

    def _evaluate_winner(self) -> WinResult:
        """Evaluate all 8 classical winning lines, simultaneous tie-breaker, and draw state."""
        player_lines: dict[Player, list[tuple[tuple[int, int, int], int]]] = {
            Player.X: [],
            Player.O: [],
        }

        for line in WIN_LINES:
            marks = [self.state.cells[idx].collapsed_mark for idx in line]
            if any(mark is None for mark in marks):
                continue
            owners = {mark.player for mark in marks if mark is not None}
            if len(owners) == 1:
                owner = next(iter(owners))
                max_move_id = max(mark.move_id for mark in marks if mark is not None)
                player_lines[owner].append((line, max_move_id))

        x_wins = player_lines[Player.X]
        o_wins = player_lines[Player.O]

        if x_wins and not o_wins:
            best_x = min(max_id for _, max_id in x_wins)
            return WinResult(
                status=GameStatus.X_WIN,
                winning_lines={Player.X: tuple(line for line, _ in x_wins)},
                scores={Player.X: 1.0, Player.O: 0.0},
                tie_breaker_max_move_id={Player.X: best_x},
                reason=f"Player X achieved three-in-a-row (max move_id {best_x}).",
            )

        if o_wins and not x_wins:
            best_o = min(max_id for _, max_id in o_wins)
            return WinResult(
                status=GameStatus.O_WIN,
                winning_lines={Player.O: tuple(line for line, _ in o_wins)},
                scores={Player.X: 0.0, Player.O: 1.0},
                tie_breaker_max_move_id={Player.O: best_o},
                reason=f"Player O achieved three-in-a-row (max move_id {best_o}).",
            )

        if x_wins and o_wins:
            best_x = min(max_id for _, max_id in x_wins)
            best_o = min(max_id for _, max_id in o_wins)
            winning_lines = {
                Player.X: tuple(line for line, _ in x_wins),
                Player.O: tuple(line for line, _ in o_wins),
            }
            tie_breakers = {Player.X: best_x, Player.O: best_o}

            if best_x < best_o:
                return WinResult(
                    status=GameStatus.X_WIN,
                    winning_lines=winning_lines,
                    scores={Player.X: 1.0, Player.O: 0.5},
                    tie_breaker_max_move_id=tie_breakers,
                    reason=(
                        "Simultaneous three-in-a-row: Player X wins tie-breaker "
                        f"(smallest max move_id {best_x} < O's {best_o})."
                    ),
                )

            return WinResult(
                status=GameStatus.O_WIN,
                winning_lines=winning_lines,
                scores={Player.X: 0.5, Player.O: 1.0},
                tie_breaker_max_move_id=tie_breakers,
                reason=(
                    "Simultaneous three-in-a-row: Player O wins tie-breaker "
                    f"(smallest max move_id {best_o} < X's {best_x})."
                ),
            )

        # Draw when no valid moves remain (all 9 cells collapsed or all 9 moves played).
        if not self.state.uncollapsed_cells or self.state.next_move_id >= MAX_MOVES:
            return WinResult(
                status=GameStatus.DRAW,
                winning_lines={},
                scores={Player.X: 0.5, Player.O: 0.5},
                tie_breaker_max_move_id={},
                reason="Draw: no winning lines and no valid moves remaining.",
            )

        return WinResult(status=GameStatus.IN_PROGRESS)

    def _format_cell_labels(self) -> tuple[str, ...]:
        """Return compact human-readable cell labels for TurnSnapshot history."""
        labels: list[str] = []
        for cell in self.state.cells:
            if cell.collapsed_mark is not None:
                labels.append(f"{cell.collapsed_mark.player.value}{cell.collapsed_mark.move_id}")
            elif cell.spooky_marks:
                labels.append(",".join(f"{m.player.value}{m.move_id}" for m in cell.spooky_marks))
            else:
                labels.append("")
        return tuple(labels)
