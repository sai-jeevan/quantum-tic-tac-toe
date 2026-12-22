"""Topological move-constraint graph, cycle detection, and BFS cascade resolution.

Note: The NetworkX MultiGraph maintained here models classical move-incidence
constraints (which cells share candidate moves) for cycle detection and
deterministic cascade bookkeeping. It is NOT a physical representation of
quantum entanglement; the physical quantum state lives in the Qiskit circuit
statevector built by `quantum_tic_tac_toe.quantum_engine`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import networkx as nx

from quantum_tic_tac_toe.models import (
    NUM_CELLS,
    CascadeResolutionResult,
    InvalidMoveError,
    QuantumMove,
)


@dataclass(frozen=True)
class CycleInfo:
    """Description of a detected cycle and its surrounding connected component."""

    cycle_edges: tuple[tuple[int, int, int], ...]
    cycle_cells: tuple[int, ...]
    cycle_move_ids: tuple[int, ...]
    component_cells: tuple[int, ...]
    component_move_ids: tuple[int, ...]


class EntanglementGraphEngine:
    """Manages active move-incidence topology with NetworkX MultiGraph.

    Each board cell 0..8 is a node, and each active (uncollapsed) quantum move
    adds an undirected edge `(cell_a, cell_b, key=move_id)`. Cycles—including
    2-cycles from parallel moves between the same pair of cells—are detected
    after each move and resolved by deterministic classical BFS cascade once a
    quantum measurement selects the trigger move's collapsed cell.
    """

    def __init__(self) -> None:
        self.graph: nx.MultiGraph = nx.MultiGraph()
        self.graph.add_nodes_from(range(NUM_CELLS))
        self._collapsed_cells: set[int] = set()
        self._move_endpoints: dict[int, tuple[int, int]] = {}

    @property
    def collapsed_cells(self) -> set[int]:
        """Return a copy of the set of permanently collapsed cell indices."""
        return set(self._collapsed_cells)

    @property
    def active_move_ids(self) -> set[int]:
        """Return the set of currently uncollapsed move IDs in the graph."""
        return set(self._move_endpoints.keys())

    def reset(self) -> None:
        """Clear all active edges and collapsed cell tracking."""
        self.graph.clear()
        self.graph.add_nodes_from(range(NUM_CELLS))
        self._collapsed_cells.clear()
        self._move_endpoints.clear()

    def add_quantum_move(self, move: QuantumMove) -> CycleInfo | None:
        """Add an active quantum move edge and return CycleInfo if a cycle formed."""
        if move.is_classical_forced:
            raise InvalidMoveError(
                "Forced classical single-cell moves must use mark_cell_collapsed(), not add_quantum_move()."
            )
        if move.collapsed_cell is not None:
            raise InvalidMoveError(f"Move {move.move_id} is already collapsed.")
        if move.move_id in self._move_endpoints:
            raise InvalidMoveError(f"Move {move.move_id} is already active in the graph.")
        if move.cell_a in self._collapsed_cells or move.cell_b in self._collapsed_cells:
            raise InvalidMoveError(
                f"Cannot play quantum move {move.move_id} on already-collapsed cells "
                f"({move.cell_a}, {move.cell_b})."
            )

        self.graph.add_edge(
            move.cell_a,
            move.cell_b,
            key=move.move_id,
            move_id=move.move_id,
            player=move.player.value,
        )
        self._move_endpoints[move.move_id] = (move.cell_a, move.cell_b)
        return self.detect_cycle(source=move.cell_a)

    def mark_cell_collapsed(self, cell: int) -> None:
        """Mark a single cell classically collapsed (e.g., forced 9th move)."""
        if not 0 <= cell < NUM_CELLS:
            raise InvalidMoveError(f"Cell {cell} is out of range 0..{NUM_CELLS - 1}.")
        if cell in self._collapsed_cells:
            raise InvalidMoveError(f"Cell {cell} is already collapsed and cannot become occupied again.")
        if self.graph.degree(cell) > 0:
            raise InvalidMoveError(
                f"Cell {cell} still has {self.graph.degree(cell)} active quantum edge(s) and cannot be "
                "marked classically collapsed directly."
            )
        self._collapsed_cells.add(cell)

    def detect_cycle(self, source: int | None = None) -> CycleInfo | None:
        """Detect any 2-cycle (parallel edges) or L>=3 cycle in the active graph.

        If `source` is provided, inspection is scoped to `source`'s connected component.
        Returns None when the inspected subgraph is acyclic.
        """
        if source is not None:
            if not 0 <= source < NUM_CELLS:
                raise ValueError(f"source must be in 0..{NUM_CELLS - 1}, got {source}")
            scope_nodes = set(nx.node_connected_component(self.graph, source))
        else:
            scope_nodes = set(self.graph.nodes())

        # Check parallel edges first because undirected nx.find_cycle ignores 2-cycles
        # between the same pair of vertices in MultiGraph.
        two_cycle = self._find_two_cycle(scope_nodes)
        if two_cycle is not None:
            return self._build_cycle_info(two_cycle)

        # Look for simple cycles of length >= 3.
        try:
            if source is not None:
                raw_cycle = nx.find_cycle(self.graph, source=source)
            else:
                raw_cycle = nx.find_cycle(self.graph)
        except nx.NetworkXNoCycle:
            return None

        cycle_edges = tuple((int(u), int(v), int(k)) for u, v, k in raw_cycle)
        return self._build_cycle_info(cycle_edges)

    def _find_two_cycle(self, scope_nodes: set[int]) -> tuple[tuple[int, int, int], ...] | None:
        """Return a 2-edge parallel cycle inside `scope_nodes`, if one exists."""
        for u in sorted(scope_nodes):
            neighbors = self.graph.adj[u]
            for v in sorted(neighbors):
                if u < v and v in scope_nodes:
                    edge_keys = sorted(int(k) for k in neighbors[v].keys())
                    if len(edge_keys) >= 2:
                        k1, k2 = edge_keys[0], edge_keys[1]
                        return ((u, v, k1), (v, u, k2))
        return None

    def _build_cycle_info(self, cycle_edges: tuple[tuple[int, int, int], ...]) -> CycleInfo:
        """Build CycleInfo including the full connected component containing the cycle."""
        anchor = cycle_edges[0][0]
        comp_nodes = tuple(sorted(int(n) for n in nx.node_connected_component(self.graph, anchor)))
        comp_set = set(comp_nodes)

        comp_move_ids = sorted(
            int(k)
            for u, v, k in self.graph.edges(comp_nodes, keys=True)
            if u in comp_set and v in comp_set
        )
        # Deduplicate undirected edges preserving ascending order.
        unique_comp_move_ids = tuple(sorted(set(comp_move_ids)))

        seen_cells: list[int] = []
        for u, _, _ in cycle_edges:
            if u not in seen_cells:
                seen_cells.append(u)

        cycle_move_ids = tuple(k for _, _, k in cycle_edges)
        return CycleInfo(
            cycle_edges=cycle_edges,
            cycle_cells=tuple(seen_cells),
            cycle_move_ids=cycle_move_ids,
            component_cells=comp_nodes,
            component_move_ids=unique_comp_move_ids,
        )

    def resolve_component_cascade(
        self,
        trigger_move_id: int,
        trigger_cell: int,
        cycle_info: CycleInfo,
    ) -> CascadeResolutionResult:
        """Deterministically collapse all remaining moves in the cyclic component.

        Given the single-move outcome `(trigger_move_id -> trigger_cell)` selected
        by quantum measurement, removes the trigger edge and runs classical BFS
        across the remaining spanning tree rooted at `trigger_cell`.
        Unrelated disconnected components in `self.graph` remain completely intact.
        """
        if trigger_move_id not in self._move_endpoints:
            raise InvalidMoveError(f"Trigger move {trigger_move_id} is not active in the graph.")
        endpoints = self._move_endpoints[trigger_move_id]
        if trigger_cell not in endpoints:
            raise InvalidMoveError(
                f"Trigger cell {trigger_cell} is not an endpoint of move {trigger_move_id} {endpoints}."
            )
        if trigger_cell in self._collapsed_cells:
            raise InvalidMoveError(f"Trigger cell {trigger_cell} is already collapsed.")
        if trigger_move_id not in cycle_info.cycle_move_ids:
            raise InvalidMoveError(
                f"Trigger move {trigger_move_id} does not belong to detected cycle {cycle_info.cycle_move_ids}."
            )

        component_nodes = set(int(n) for n in nx.node_connected_component(self.graph, trigger_cell))
        if component_nodes & self._collapsed_cells:
            raise InvalidMoveError("Active component unexpectedly touches previously collapsed cells.")

        # Apply the quantum-measured trigger move collapse first.
        u, v = self._move_endpoints.pop(trigger_move_id)
        self.graph.remove_edge(u, v, key=trigger_move_id)
        self._collapsed_cells.add(trigger_cell)
        claimed_in_cascade: set[int] = {trigger_cell}
        cascade_assignments: dict[int, int] = {}

        # Classical BFS cascade over the spanning tree component \ {trigger_edge}.
        queue: deque[int] = deque([trigger_cell])
        while queue:
            occupied_cell = queue.popleft()
            incident_edges = sorted(
                ((int(src), int(nbr), int(key)) for src, nbr, key in self.graph.edges(occupied_cell, keys=True)),
                key=lambda item: item[2],
            )
            for src, neighbor, move_key in incident_edges:
                self.graph.remove_edge(src, neighbor, key=move_key)
                self._move_endpoints.pop(move_key, None)

                if neighbor in claimed_in_cascade or neighbor in self._collapsed_cells:
                    raise InvalidMoveError(
                        f"Cascade collision detected at cell {neighbor} while resolving move {move_key}."
                    )

                cascade_assignments[move_key] = neighbor
                claimed_in_cascade.add(neighbor)
                self._collapsed_cells.add(neighbor)
                queue.append(neighbor)

        # Ensure every edge in this connected component has been cleanly resolved.
        remaining_degrees = [self.graph.degree(node) for node in component_nodes]
        if any(deg != 0 for deg in remaining_degrees):
            raise InvalidMoveError(
                f"Incomplete cascade resolution in component {sorted(component_nodes)}; "
                "all component edges should be resolved."
            )

        all_assignments = {trigger_move_id: trigger_cell, **cascade_assignments}
        return CascadeResolutionResult(
            trigger_move_id=trigger_move_id,
            trigger_cell=trigger_cell,
            cycle_cells=cycle_info.cycle_cells,
            cycle_move_ids=cycle_info.cycle_move_ids,
            component_cells=cycle_info.component_cells,
            cascade_assignments=cascade_assignments,
            all_assignments=all_assignments,
        )
