"""Reusable board, Plotly graph, Matplotlib circuit, and collapse formatters."""

from __future__ import annotations

import base64
import html
import math
from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib
import matplotlib.figure
import networkx as nx
import numpy as np
import plotly.graph_objects as go
from qiskit import QuantumCircuit

from quantum_tic_tac_toe.graph_engine import CycleInfo
from quantum_tic_tac_toe.models import (
    NUM_CELLS,
    CellState,
    CollapseEvent,
    GameState,
    GameStatus,
    Player,
    QuantumMove,
)
from quantum_tic_tac_toe.quantum_analytics import (
    ActiveMoveProbabilityBreakdown,
    BeforeAfterCollapseComparison,
    QuantumStateDistribution,
    SamplingExperimentResult,
)

_SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

# 3x3 grid coordinates (x=col, y=2-row so cell 0 is top-left and cell 8 is bottom-right).
_GRID_POSITIONS: dict[int, tuple[float, float]] = {
    idx: (float(idx % 3), float(2 - (idx // 3))) for idx in range(NUM_CELLS)
}

_PLAYER_COLORS: dict[Player, str] = {
    Player.X: "#315B43",  # forest green
    Player.O: "#B9684F",  # terracotta
}

_WARM_PAPER_BG = "#FFF9EF"
_WARM_PLOT_BG = "#FBF3E6"
_WARM_TEXT_COLOR = "#493C30"
_WARM_SECONDARY_TEXT = "#8B7863"
_WARM_GRID_COLOR = "rgba(139, 120, 99, 0.20)"


def _apply_warm_plotly_theme(
    fig: go.Figure,
    *,
    title: str | dict[str, object],
    height: int,
    margin: dict[str, int],
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    xaxis_extra: dict[str, object] | None = None,
    yaxis_extra: dict[str, object] | None = None,
    extra_layout: dict[str, object] | None = None,
) -> go.Figure:
    """Apply consistent warm cozy board-game styling to a Plotly figure."""
    xaxis_cfg: dict[str, object] = {
        "gridcolor": _WARM_GRID_COLOR,
        "zerolinecolor": "rgba(139, 120, 99, 0.35)",
    }
    if xaxis_title is not None:
        xaxis_cfg["title"] = xaxis_title
    if xaxis_extra:
        xaxis_cfg.update(xaxis_extra)

    yaxis_cfg: dict[str, object] = {
        "gridcolor": _WARM_GRID_COLOR,
        "zerolinecolor": "rgba(139, 120, 99, 0.35)",
    }
    if yaxis_title is not None:
        yaxis_cfg["title"] = yaxis_title
    if yaxis_extra:
        yaxis_cfg.update(yaxis_extra)

    layout_kwargs: dict[str, object] = {
        "title": title,
        "xaxis": xaxis_cfg,
        "yaxis": yaxis_cfg,
        "plot_bgcolor": _WARM_PLOT_BG,
        "paper_bgcolor": _WARM_PAPER_BG,
        "font": {"color": _WARM_TEXT_COLOR},
        "margin": margin,
        "height": height,
    }
    if extra_layout:
        layout_kwargs.update(extra_layout)
    fig.update_layout(**layout_kwargs)
    return fig


CONNECTION_ACTIVE_ENTANGLEMENT: str = "active_entanglement"
CONNECTION_RESOLVED_COLLAPSED: str = "resolved_collapsed"
CONNECTION_WINNING: str = "winning_line"


@dataclass(frozen=True)
class CellDisplayInfo:
    """Presentation-ready summary of a single 3x3 board cell."""

    index: int
    status: str  # "collapsed" | "spooky" | "empty"
    primary_label: str
    subtitle: str
    move_ids: tuple[int, ...]
    is_collapsed: bool
    is_selectable: bool
    is_selected: bool
    owner: Player | None
    in_winning_line: bool


@dataclass(frozen=True)
class BoardConnection:
    """Visual connection between board cells derived strictly from GameState."""

    kind: str  # "active_entanglement" | "resolved_collapsed" | "winning_line"
    cells: tuple[int, ...]
    move_ids: tuple[int, ...]
    player: Player | None
    resolution_source: str  # "active_superposition" | "quantum_measurement" | "classical_bfs_cascade" | "winning_line"
    collapsed_cell: int | None = None
    curve_offset: float = 0.0
    label: str = ""


@dataclass(frozen=True)
class CollapseSummary:
    """Formatted explanation separating quantum measurement from BFS cascade."""

    trigger_move_id: int
    headline: str
    cycle_description: str
    trigger_description: str
    quantum_measurement_text: str
    cascade_items: tuple[str, ...]
    final_collapsed_marks: tuple[str, ...]
    markdown_summary: str


@dataclass(frozen=True)
class CircuitRenderResult:
    """Result of rendering a Qiskit circuit to a Matplotlib Figure."""

    figure: matplotlib.figure.Figure
    used_mpl_drawer: bool
    warning_message: str | None = None


def format_move_subscript(player: Player, move_id: int) -> str:
    """Format a mark such as X₁ or O₄ using Unicode subscript digits."""
    return f"{player.value}{str(move_id).translate(_SUBSCRIPTS)}"


def build_board_representation(
    state: GameState,
    selected_cells: Sequence[int] = (),
) -> list[CellDisplayInfo]:
    """Build structured display metadata for all 9 board cells."""
    if not isinstance(state, GameState):
        raise ValueError(f"Expected GameState instance, got {type(state).__name__}.")
    if len(state.cells) != NUM_CELLS:
        raise ValueError(f"Expected {NUM_CELLS} cells, got {len(state.cells)}.")

    selected_set = set(selected_cells)
    winning_cells: set[int] = set()
    winner_player = (
        Player.X
        if state.win_result.status is GameStatus.X_WIN
        else (Player.O if state.win_result.status is GameStatus.O_WIN else None)
    )
    if winner_player is not None:
        for line in state.win_result.winning_lines.get(winner_player, ()):
            winning_cells.update(line)

    board_info: list[CellDisplayInfo] = []
    for cell in state.cells:
        is_selected = cell.index in selected_set
        if cell.collapsed_mark is not None:
            mark = cell.collapsed_mark
            board_info.append(
                CellDisplayInfo(
                    index=cell.index,
                    status="collapsed",
                    primary_label=format_move_subscript(mark.player, mark.move_id),
                    subtitle=f"Collapsed (Move #{mark.move_id})",
                    move_ids=(mark.move_id,),
                    is_collapsed=True,
                    is_selectable=False,
                    is_selected=False,
                    owner=mark.player,
                    in_winning_line=cell.index in winning_cells,
                )
            )
        elif cell.spooky_marks:
            spooky_labels = ", ".join(
                format_move_subscript(m.player, m.move_id) for m in cell.spooky_marks
            )
            partner_hints = ", ".join(
                f"m{m.move_id}↔{m.partner_cell}" for m in cell.spooky_marks
            )
            board_info.append(
                CellDisplayInfo(
                    index=cell.index,
                    status="spooky",
                    primary_label=spooky_labels,
                    subtitle=f"Superposition ({partner_hints})",
                    move_ids=tuple(m.move_id for m in cell.spooky_marks),
                    is_collapsed=False,
                    is_selectable=not state.is_game_over,
                    is_selected=is_selected,
                    owner=None,
                    in_winning_line=False,
                )
            )
        else:
            board_info.append(
                CellDisplayInfo(
                    index=cell.index,
                    status="empty",
                    primary_label=f"Cell {cell.index}",
                    subtitle="Available",
                    move_ids=(),
                    is_collapsed=False,
                    is_selectable=not state.is_game_over,
                    is_selected=is_selected,
                    owner=None,
                    in_winning_line=False,
                )
            )
    return board_info


def resolve_tile_palette(
    cell_info: CellDisplayInfo,
    selected_cells: Sequence[int] = (),
) -> dict[str, str]:
    """Return consistent warm tile styling tokens shared by CSS and board SVG layers."""
    if cell_info.in_winning_line:
        return {
            "bg": "#CFE3D4",
            "fg": "#234633",
            "mark_color": "#234633",
            "box_shadow": "inset 0 0 0 3px #315B43",
        }
    if cell_info.is_collapsed:
        if cell_info.owner is Player.X:
            return {
                "bg": "#EAF2EC",
                "fg": "#315B43",
                "mark_color": "#315B43",
                "box_shadow": "inset 0 0 0 1px rgba(49, 91, 67, 0.30)",
            }
        return {
            "bg": "#F8EBE5",
            "fg": "#B9684F",
            "mark_color": "#B9684F",
            "box_shadow": "inset 0 0 0 1px rgba(185, 104, 79, 0.32)",
        }
    if cell_info.is_selected:
        order = (
            list(selected_cells).index(cell_info.index) + 1
            if cell_info.index in selected_cells
            else 1
        )
        if order == 1:
            return {
                "bg": "#E4F2E8",
                "fg": "#244231",
                "mark_color": "#4A3A70",
                "box_shadow": "inset 0 0 0 3px #315B43",
            }
        return {
            "bg": "#D2E8DA",
            "fg": "#1E3A2A",
            "mark_color": "#4A3A70",
            "box_shadow": "inset 0 0 0 3px #1F4531, inset 0 0 0 6px #D6C1A2",
        }
    if cell_info.status == "spooky":
        return {
            "bg": "#EDE8F6",
            "fg": "#5E4B8B",
            "mark_color": "#5E4B8B",
            "box_shadow": "inset 0 0 0 1.5px #B7A6D8",
        }
    return {
        "bg": "#FFF9EF",
        "fg": "#493C30",
        "mark_color": "#493C30",
        "box_shadow": "",
    }


def _svg_cell_center(cell_idx: int) -> tuple[float, float]:
    """Return the exact cell center in 300x300 SVG coordinates."""
    return (float((cell_idx % 3) * 100 + 50), float((cell_idx // 3) * 100 + 50))


def _inward_curve_sign(cell_a: int, cell_b: int) -> float:
    """Steer curves away from outer board edges toward the 3x3 center when possible."""
    x1, y1 = _svg_cell_center(cell_a)
    x2, y2 = _svg_cell_center(cell_b)
    mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy) or 1.0
    nx_vec, ny_vec = -dy / length, dx / length

    pos_dist = math.hypot((mx + 30.0 * nx_vec) - 150.0, (my + 30.0 * ny_vec) - 150.0)
    neg_dist = math.hypot((mx - 30.0 * nx_vec) - 150.0, (my - 30.0 * ny_vec) - 150.0)
    return 1.0 if pos_dist <= neg_dist else -1.0


def _board_pair_curve_offset(
    cell_a: int,
    cell_b: int,
    index_in_pair: int,
    total_in_pair: int,
) -> float:
    """Compute a non-overlapping curve offset in SVG units for moves sharing endpoints."""
    crosses = _crosses_intermediate_grid_node(cell_a, cell_b)
    inward = _inward_curve_sign(cell_a, cell_b)
    if total_in_pair <= 1:
        return inward * 34.0 if crosses else 0.0

    offset = 28.0 * (index_in_pair - (total_in_pair - 1) / 2.0)
    if crosses and abs(offset) < 12.0:
        return inward * 32.0
    return offset


def build_board_connections(state: GameState) -> list[BoardConnection]:
    """Derive active, collapsed, and winning board connections strictly from GameState."""
    if not isinstance(state, GameState):
        raise ValueError(f"Expected GameState instance, got {type(state).__name__}.")

    measured_move_ids: set[int] = {
        event.quantum_measurement.trigger_move_id for event in state.collapse_history
    }
    cascade_move_ids: set[int] = set()
    for event in state.collapse_history:
        cascade_move_ids.update(event.cascade_resolution.cascade_assignments.keys())

    # Group all two-cell quantum moves by unordered endpoints so parallel moves and
    # collinear jumps keep stable, distinct arcs before and after collapse.
    quantum_moves = [
        m for m in state.moves if not m.is_classical_forced and m.cell_a != m.cell_b
    ]
    pair_groups: dict[tuple[int, int], list[QuantumMove]] = {}
    for move in quantum_moves:
        pair = (min(move.cell_a, move.cell_b), max(move.cell_a, move.cell_b))
        pair_groups.setdefault(pair, []).append(move)

    resolved_conns: list[BoardConnection] = []
    active_conns: list[BoardConnection] = []

    for pair, group_moves in pair_groups.items():
        u, v = pair
        total = len(group_moves)
        for idx, move in enumerate(group_moves):
            offset = _board_pair_curve_offset(u, v, idx, total)
            mark_label = format_move_subscript(move.player, move.move_id)
            if move.move_id in state.active_move_ids and move.collapsed_cell is None:
                active_conns.append(
                    BoardConnection(
                        kind=CONNECTION_ACTIVE_ENTANGLEMENT,
                        cells=(move.cell_a, move.cell_b),
                        move_ids=(move.move_id,),
                        player=move.player,
                        resolution_source="active_superposition",
                        collapsed_cell=None,
                        curve_offset=offset,
                        label=f"{mark_label}: {move.cell_a}↔{move.cell_b} (Active)",
                    )
                )
            elif move.collapsed_cell is not None and move.move_id not in state.active_move_ids:
                if move.move_id in measured_move_ids:
                    res_source = "quantum_measurement"
                elif move.move_id in cascade_move_ids:
                    res_source = "classical_bfs_cascade"
                else:
                    res_source = "collapsed"
                resolved_conns.append(
                    BoardConnection(
                        kind=CONNECTION_RESOLVED_COLLAPSED,
                        cells=(move.cell_a, move.cell_b),
                        move_ids=(move.move_id,),
                        player=move.player,
                        resolution_source=res_source,
                        collapsed_cell=move.collapsed_cell,
                        curve_offset=offset,
                        label=f"{mark_label}: {move.cell_a}↔{move.cell_b} → #{move.collapsed_cell}",
                    )
                )

    winning_conns: list[BoardConnection] = []
    winner_player = (
        Player.X
        if state.win_result.status is GameStatus.X_WIN
        else (Player.O if state.win_result.status is GameStatus.O_WIN else None)
    )
    if winner_player is not None:
        for line in state.win_result.winning_lines.get(winner_player, ()):
            line_move_ids = tuple(
                state.cells[idx].collapsed_mark.move_id
                for idx in line
                if state.cells[idx].collapsed_mark is not None
            )
            winning_conns.append(
                BoardConnection(
                    kind=CONNECTION_WINNING,
                    cells=tuple(line),
                    move_ids=line_move_ids,
                    player=winner_player,
                    resolution_source="winning_line",
                    collapsed_cell=None,
                    curve_offset=0.0,
                    label=f"Player {winner_player.value} Win {tuple(line)}",
                )
            )

    # Order from lowest visual priority to highest so winning lines render cleanly on top.
    resolved_conns.sort(key=lambda c: c.move_ids)
    active_conns.sort(key=lambda c: c.move_ids)
    return [*resolved_conns, *active_conns, *winning_conns]


def _svg_segment_geometry(cell_a: int, cell_b: int, curve_offset: float) -> str:
    """Return SVG path `d` attribute connecting centers of cell_a and cell_b."""
    x1, y1 = _svg_cell_center(cell_a)
    x2, y2 = _svg_cell_center(cell_b)
    if abs(curve_offset) < 1e-6:
        return f"M {x1:.1f} {y1:.1f} L {x2:.1f} {y2:.1f}"

    mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy) or 1.0
    cx = max(16.0, min(284.0, mx + curve_offset * (-dy / length)))
    cy = max(16.0, min(284.0, my + curve_offset * (dx / length)))
    return f"M {x1:.1f} {y1:.1f} Q {cx:.1f} {cy:.1f} {x2:.1f} {y2:.1f}"


def build_board_svg_markup(
    board_info: Sequence[CellDisplayInfo],
    connections: Sequence[BoardConnection],
    selected_cells: Sequence[int] = (),
) -> str:
    """Build a 300x300 SVG backing layer with tile fills and game-state connections."""
    if len(board_info) != NUM_CELLS:
        raise ValueError(f"Expected {NUM_CELLS} CellDisplayInfo entries, got {len(board_info)}.")

    tile_rects: list[str] = []
    for cell_info in board_info:
        row, col = divmod(cell_info.index, 3)
        palette = resolve_tile_palette(cell_info, selected_cells)
        tile_rects.append(
            f'<rect x="{col * 100}" y="{row * 100}" width="100" height="100" '
            f'fill="{palette["bg"]}" />'
        )

    resolved_elems: list[str] = []
    active_elems: list[str] = []
    winning_elems: list[str] = []

    for conn in connections:
        moves_attr = html.escape(",".join(str(mid) for mid in conn.move_ids))
        source_attr = html.escape(conn.resolution_source)
        if conn.kind == CONNECTION_ACTIVE_ENTANGLEMENT and len(conn.cells) == 2:
            d_attr = _svg_segment_geometry(conn.cells[0], conn.cells[1], conn.curve_offset)
            x1, y1 = _svg_cell_center(conn.cells[0])
            x2, y2 = _svg_cell_center(conn.cells[1])
            active_elems.append(
                f'<path d="{d_attr}" fill="none" stroke="#7E97AD" stroke-width="2.6" '
                'stroke-dasharray="7 5" stroke-linecap="round" stroke-opacity="0.62" '
                f'data-kind="active_entanglement" data-move-ids="{moves_attr}" '
                f'data-source="{source_attr}" />'
                f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="4.0" fill="#7E97AD" fill-opacity="0.52" />'
                f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="4.0" fill="#7E97AD" fill-opacity="0.52" />'
            )
        elif conn.kind == CONNECTION_RESOLVED_COLLAPSED and len(conn.cells) == 2:
            d_attr = _svg_segment_geometry(conn.cells[0], conn.cells[1], conn.curve_offset)
            x1, y1 = _svg_cell_center(conn.cells[0])
            x2, y2 = _svg_cell_center(conn.cells[1])
            resolved_elems.append(
                f'<path d="{d_attr}" fill="none" stroke="#493C30" stroke-width="2.4" '
                'stroke-linecap="round" stroke-opacity="0.46" '
                f'data-kind="resolved_collapsed" data-move-ids="{moves_attr}" '
                f'data-source="{source_attr}" />'
                f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="3.4" fill="#493C30" fill-opacity="0.42" />'
                f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="3.4" fill="#493C30" fill-opacity="0.42" />'
            )
        elif conn.kind == CONNECTION_WINNING and len(conn.cells) == 3:
            x1, y1 = _svg_cell_center(conn.cells[0])
            xm, ym = _svg_cell_center(conn.cells[1])
            x2, y2 = _svg_cell_center(conn.cells[2])
            winning_elems.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                'stroke="#E4EFE7" stroke-width="11.0" stroke-linecap="round" stroke-opacity="0.65" />'
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                'stroke="#315B43" stroke-width="5.6" stroke-linecap="round" stroke-opacity="0.90" '
                f'data-kind="winning_line" data-move-ids="{moves_attr}" '
                f'data-source="{source_attr}" />'
                f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="6.2" fill="#315B43" fill-opacity="0.88" />'
                f'<circle cx="{xm:.1f}" cy="{ym:.1f}" r="6.2" fill="#315B43" fill-opacity="0.88" />'
                f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="6.2" fill="#315B43" fill-opacity="0.88" />'
            )

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 300" preserveAspectRatio="none">'
        f'<g id="qttt-tile-backdrops">{"".join(tile_rects)}</g>'
        f'<g id="qttt-resolved-connections">{"".join(resolved_elems)}</g>'
        f'<g id="qttt-active-connections">{"".join(active_elems)}</g>'
        f'<g id="qttt-winning-connections">{"".join(winning_elems)}</g>'
        "</svg>"
    )


def encode_svg_data_uri(svg_markup: str) -> str:
    """Encode an SVG string as a base64 data URI safe for CSS background-image."""
    encoded = base64.b64encode(svg_markup.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def build_move_graph_figure(
    graph: nx.MultiGraph,
    moves: Sequence[QuantumMove],
    cells: Sequence[CellState] | None = None,
    highlight_cycle: CycleInfo | Sequence[int] | None = None,
) -> go.Figure:
    """Create an interactive Plotly move-constraint graph over the 3x3 board.

    Explicitly labeled as a classical game-constraint topology showing which
    cells share candidate moves (NOT a physical visualization of quantum
    entanglement).
    """
    if not isinstance(graph, nx.MultiGraph):
        raise ValueError(f"Expected networkx.MultiGraph, got {type(graph).__name__}.")
    for node in range(NUM_CELLS):
        if node not in graph:
            raise ValueError(f"Graph must contain all board cell nodes 0..{NUM_CELLS - 1}; missing {node}.")
    if cells is not None and len(cells) != NUM_CELLS:
        raise ValueError(f"Expected {NUM_CELLS} CellState entries, got {len(cells)}.")

    highlighted_move_ids: set[int] = set()
    highlighted_cells: set[int] = set()
    if isinstance(highlight_cycle, CycleInfo):
        highlighted_move_ids = set(highlight_cycle.cycle_move_ids)
        highlighted_cells = set(highlight_cycle.cycle_cells)
    elif highlight_cycle is not None:
        highlighted_move_ids = {int(mid) for mid in highlight_cycle}

    fig = go.Figure()

    # Collect quantum moves grouped by unordered endpoint pair so parallel edges
    # and collinear grid edges receive non-overlapping quadratic Bezier arcs.
    quantum_moves = [m for m in moves if not m.is_classical_forced]
    pair_groups: dict[tuple[int, int], list[QuantumMove]] = {}
    for move in quantum_moves:
        pair = (min(move.cell_a, move.cell_b), max(move.cell_a, move.cell_b))
        pair_groups.setdefault(pair, []).append(move)

    active_edge_keys = {int(k) for _, _, k in graph.edges(keys=True)}
    legend_shown: set[str] = set()

    for pair, group_moves in pair_groups.items():
        u, v = pair
        count = len(group_moves)
        needs_detour = _crosses_intermediate_grid_node(u, v)

        for idx, move in enumerate(group_moves):
            is_highlighted = move.move_id in highlighted_move_ids
            is_active = move.move_id in active_edge_keys and move.collapsed_cell is None

            if is_highlighted:
                highlighted_cells.update((move.cell_a, move.cell_b))

            if count > 1:
                offset = 0.24 * (idx - (count - 1) / 2.0)
                if needs_detour and abs(offset) < 0.12:
                    offset = 0.24 if idx % 2 == 0 else -0.24
            else:
                offset = 0.28 if needs_detour else 0.0

            xs, ys, mid_x, mid_y = _curved_edge_points(u, v, offset=offset)

            if is_highlighted:
                color = "#B42318"
                width = 4.5
                dash = "solid" if is_active else "dashdot"
                category = "Highlighted Cycle"
                status_text = "Cycle (active)" if is_active else f"Collapsed cycle → cell {move.collapsed_cell}"
            elif is_active:
                color = _PLAYER_COLORS[move.player]
                width = 3.0
                dash = "solid"
                category = f"Active {move.player.value} Move"
                status_text = "Active superposition constraint"
            else:
                color = "#A89782"
                width = 1.6
                dash = "dot"
                category = "Collapsed Move (History)"
                status_text = f"Collapsed → cell {move.collapsed_cell}"

            show_legend = category not in legend_shown
            legend_shown.add(category)

            mark_label = format_move_subscript(move.player, move.move_id)
            hover_text = (
                f"Move #{move.move_id} ({move.player.value})<br>"
                f"Cells: {move.cell_a} ↔ {move.cell_b}<br>"
                f"Status: {status_text}"
            )

            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line={"color": color, "width": width, "dash": dash},
                    name=category,
                    legendgroup=category,
                    showlegend=show_legend,
                    hoverinfo="text",
                    text=hover_text,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[mid_x],
                    y=[mid_y],
                    mode="text",
                    text=[mark_label],
                    textfont={
                        "size": 12,
                        "color": "#991B1B" if is_highlighted else color,
                    },
                    hoverinfo="text",
                    hovertext=hover_text,
                    showlegend=False,
                )
            )

    # Render nodes for cells 0..8 on the 3x3 board layout.
    cell_lookup = {c.index: c for c in cells} if cells is not None else {}
    node_x: list[float] = []
    node_y: list[float] = []
    node_text: list[str] = []
    node_hover: list[str] = []
    node_fill: list[str] = []
    node_line_colors: list[str] = []
    node_line_widths: list[float] = []

    for idx in range(NUM_CELLS):
        px, py = _GRID_POSITIONS[idx]
        node_x.append(px)
        node_y.append(py)
        cell_obj = cell_lookup.get(idx)

        if cell_obj is not None and cell_obj.collapsed_mark is not None:
            cm = cell_obj.collapsed_mark
            node_text.append(f"{idx}: {format_move_subscript(cm.player, cm.move_id)}")
            node_fill.append("#E4EFE7" if cm.player is Player.X else "#F7E8E1")
            border_color = "#B42318" if idx in highlighted_cells else _PLAYER_COLORS[cm.player]
            node_hover.append(f"Cell {idx}: Collapsed to {cm.player.value} (Move #{cm.move_id})")
        elif cell_obj is not None and cell_obj.spooky_marks:
            spooky = ", ".join(format_move_subscript(m.player, m.move_id) for m in cell_obj.spooky_marks)
            node_text.append(f"{idx}: {spooky}")
            node_fill.append("#EDE8F6")
            border_color = "#B42318" if idx in highlighted_cells else "#7C6BA8"
            node_hover.append(f"Cell {idx}: Active spooky marks ({spooky})")
        else:
            deg = graph.degree(idx)
            node_text.append(f"Cell {idx}")
            node_fill.append("#FFF9EF" if deg == 0 else "#EDE8F6")
            border_color = "#B42318" if idx in highlighted_cells else ("#7C6BA8" if deg > 0 else "#D6C1A2")
            node_hover.append(f"Cell {idx}: {'Active (' + str(deg) + ' edge(s))' if deg else 'Empty'}")

        node_line_colors.append(border_color)
        node_line_widths.append(3.5 if idx in highlighted_cells else 2.0)

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            marker={
                "size": 44,
                "color": node_fill,
                "line": {"color": node_line_colors, "width": node_line_widths},
            },
            text=node_text,
            textposition="middle center",
            textfont={"size": 11, "color": _WARM_TEXT_COLOR},
            hoverinfo="text",
            hovertext=node_hover,
            name="Board Cells (0–8)",
            showlegend=False,
        )
    )

    annotations: list[dict[str, object]] = [
        {
            "text": "Game-constraint graph (classical move coupling for cycle detection — NOT physical quantum entanglement)",
            "xref": "paper",
            "yref": "paper",
            "x": 0.5,
            "y": -0.1,
            "showarrow": False,
            "font": {"size": 11, "color": _WARM_SECONDARY_TEXT},
        }
    ]
    if not quantum_moves:
        annotations.append(
            {
                "text": "No quantum moves played yet. Select two cells to create an edge.",
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 1.04,
                "showarrow": False,
                "font": {"size": 12, "color": _WARM_SECONDARY_TEXT},
            }
        )

    return _apply_warm_plotly_theme(
        fig,
        title={
            "text": "Move-Constraint Graph (Classical Topology)",
            "x": 0.5,
            "xanchor": "center",
        },
        height=430,
        margin={"l": 20, "r": 20, "t": 52, "b": 48},
        xaxis_extra={"visible": False, "range": [-0.55, 2.55], "fixedrange": True},
        yaxis_extra={"visible": False, "range": [-0.55, 2.55], "scaleanchor": "x", "fixedrange": True},
        extra_layout={
            "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0.0},
            "annotations": annotations,
        },
    )


def build_circuit_figure(
    circuit: QuantumCircuit | None,
    title: str | None = None,
    fold: int = 30,
) -> CircuitRenderResult:
    """Render a Qiskit QuantumCircuit via `draw(output="mpl")` with safe text fallback.

    Returns a `CircuitRenderResult` containing a Matplotlib `Figure`. Handles
    `None` or empty circuits gracefully, and falls back to rendering the Qiskit
    ASCII circuit diagram inside a Matplotlib Figure if optional `pylatexenc` is
    not installed. Raises `ValueError` for invalid non-circuit objects.
    """
    if circuit is None:
        return CircuitRenderResult(
            figure=_make_message_figure(
                title or "Quantum Circuit",
                "No quantum circuit is currently available.",
            ),
            used_mpl_drawer=False,
        )

    if not isinstance(circuit, QuantumCircuit):
        raise ValueError(f"Expected QuantumCircuit or None, got {type(circuit).__name__}.")

    if circuit.num_qubits == 0:
        return CircuitRenderResult(
            figure=_make_message_figure(
                title or "Quantum Circuit",
                "Quantum circuit contains 0 qubits.",
            ),
            used_mpl_drawer=False,
        )

    try:
        fig = circuit.draw(output="mpl", fold=fold, style="iqp")
        if not isinstance(fig, matplotlib.figure.Figure):
            raise TypeError(f"Expected Matplotlib Figure from circuit.draw, got {type(fig).__name__}.")
        fig.patch.set_facecolor(_WARM_PAPER_BG)
        if title:
            fig.suptitle(title, fontsize=11, fontweight="bold", color=_WARM_TEXT_COLOR)
        return CircuitRenderResult(figure=fig, used_mpl_drawer=True)
    except Exception as exc:
        # Graceful fallback (e.g., MissingOptionalLibraryError when pylatexenc is absent)
        text_diagram = str(circuit.draw(output="text", fold=fold if fold > 0 else -1))
        fig = _make_text_circuit_figure(title or "Quantum Circuit (Text Fallback)", text_diagram)
        return CircuitRenderResult(
            figure=fig,
            used_mpl_drawer=False,
            warning_message=(
                f"Matplotlib circuit drawer unavailable ({exc}); displaying text circuit fallback."
            ),
        )


def build_circuit_register_summary(circuit: QuantumCircuit | None) -> str:
    """Summarize board vs. move ancilla registers in a QuantumCircuit."""
    if circuit is None:
        return "Circuit not initialized (0 qubits)."
    if not isinstance(circuit, QuantumCircuit):
        raise ValueError(f"Expected QuantumCircuit or None, got {type(circuit).__name__}.")
    if circuit.num_qubits == 0:
        return "Circuit not initialized (0 qubits)."
    reg_parts = [f"`{reg.name}[0..{len(reg) - 1}]` ({len(reg)} qubits)" for reg in circuit.qregs if len(reg) > 0]
    creg_parts = [f"`{reg.name}[0..{len(reg) - 1}]` ({len(reg)} cbits)" for reg in circuit.cregs if len(reg) > 0]
    summary = f"Total Qubits: {circuit.num_qubits} • Registers: " + ", ".join(reg_parts)
    if creg_parts:
        summary += " • Classical: " + ", ".join(creg_parts)
    return summary


def build_circuit_text(circuit: QuantumCircuit | None) -> str:
    """Return an ASCII representation of a QuantumCircuit or an informative placeholder."""
    if circuit is None:
        return "No quantum circuit available."
    if not isinstance(circuit, QuantumCircuit):
        raise ValueError(f"Expected QuantumCircuit or None, got {type(circuit).__name__}.")
    if circuit.num_qubits == 0:
        return "Quantum circuit has 0 qubits."
    return str(circuit.draw(output="text"))


def format_collapse_event(
    event: CollapseEvent,
    moves: Sequence[QuantumMove] = (),
) -> CollapseSummary:
    """Format a CollapseEvent, explicitly separating quantum measurement from BFS cascade."""
    if not isinstance(event, CollapseEvent):
        raise ValueError(f"Expected CollapseEvent instance, got {type(event).__name__}.")

    move_lookup = {m.move_id: m for m in moves}
    qm = event.quantum_measurement
    cr = event.cascade_resolution

    trigger_move = move_lookup.get(event.trigger_move_id)
    if trigger_move is not None:
        trigger_desc = (
            f"Move #{trigger_move.move_id} (Player {trigger_move.player.value}: "
            f"Cell {trigger_move.cell_a} ↔ Cell {trigger_move.cell_b}, "
            f"Ancilla move[{qm.ancilla_index}])"
        )
    else:
        trigger_desc = f"Move #{event.trigger_move_id} (Ancilla move[{qm.ancilla_index}])"

    cycle_cells_str = " — ".join(str(c) for c in cr.cycle_cells)
    cycle_moves_str = ", ".join(f"#{mid}" for mid in cr.cycle_move_ids)
    cycle_desc = f"Cells [{cycle_cells_str}] via moves ({cycle_moves_str})"
    headline = f"Cycle detected on {cycle_desc}; triggered by Move #{event.trigger_move_id}"

    quantum_text = (
        f"Actual Quantum Measurement (Qiskit StatevectorSampler, shots={qm.shots}): "
        f"Ancilla move[{qm.ancilla_index}] collapsed to |{qm.sampled_bit}⟩ → "
        f"Move #{qm.trigger_move_id} assigned to Cell {qm.collapsed_cell}."
    )

    cascade_lines: list[str] = []
    for move_id in sorted(cr.cascade_assignments):
        cell_idx = cr.cascade_assignments[move_id]
        move = move_lookup.get(move_id)
        if move is not None:
            cascade_lines.append(
                f"Move #{move_id} ({move.player.value}, {move.cell_a}↔{move.cell_b}) "
                f"→ classically forced to Cell {cell_idx}"
            )
        else:
            cascade_lines.append(f"Move #{move_id} → classically forced to Cell {cell_idx}")

    if not cascade_lines:
        cascade_lines.append("No additional cascade moves required.")

    final_marks: list[str] = []
    for move_id, cell_idx in sorted(event.assignments.items(), key=lambda item: item[1]):
        move = move_lookup.get(move_id)
        if move is not None:
            label = format_move_subscript(move.player, move_id)
            final_marks.append(f"Cell {cell_idx}: {label}")
        else:
            final_marks.append(f"Cell {cell_idx}: Move #{move_id}")

    cascade_block = "\n".join(f"  - {line}" for line in cascade_lines)
    marks_block = ", ".join(final_marks)
    markdown = (
        f"**{headline}**\n"
        f"- **Triggering Move:** {trigger_desc}\n"
        f"- **Quantum Measurement (Probabilistic):** {quantum_text}\n"
        f"- **Deterministic Classical BFS Cascade:**\n{cascade_block}\n"
        f"- **Final Collapsed Marks:** {marks_block}"
    )

    return CollapseSummary(
        trigger_move_id=event.trigger_move_id,
        headline=headline,
        cycle_description=cycle_desc,
        trigger_description=trigger_desc,
        quantum_measurement_text=quantum_text,
        cascade_items=tuple(cascade_lines),
        final_collapsed_marks=tuple(final_marks),
        markdown_summary=markdown,
    )


def format_collapse_history(
    collapse_history: Sequence[CollapseEvent],
    moves: Sequence[QuantumMove] = (),
) -> list[CollapseSummary]:
    """Format all collapse events in chronological order."""
    return [format_collapse_event(event, moves=moves) for event in collapse_history]


def _crosses_intermediate_grid_node(u: int, v: int) -> bool:
    """Return True when a straight segment between grid cells u and v passes through another cell."""
    x1, y1 = _GRID_POSITIONS[u]
    x2, y2 = _GRID_POSITIONS[v]
    dx = abs(int(round(x2 - x1)))
    dy = abs(int(round(y2 - y1)))
    return (dx == 2 and dy == 0) or (dx == 0 and dy == 2) or (dx == 2 and dy == 2)


def _curved_edge_points(
    u: int,
    v: int,
    offset: float,
    steps: int = 21,
) -> tuple[list[float], list[float], float, float]:
    """Generate quadratic Bezier curve points and midpoint between cell nodes u and v."""
    x1, y1 = _GRID_POSITIONS[u]
    x2, y2 = _GRID_POSITIONS[v]
    mx = 0.5 * (x1 + x2)
    my = 0.5 * (y1 + y2)

    dx = x2 - x1
    dy = y2 - y1
    length = float(np.hypot(dx, dy)) or 1.0
    nx_vec = -dy / length
    ny_vec = dx / length

    cx = mx + offset * nx_vec
    cy = my + offset * ny_vec

    ts = np.linspace(0.0, 1.0, steps)
    xs = [float((1 - t) ** 2 * x1 + 2 * (1 - t) * t * cx + t**2 * x2) for t in ts]
    ys = [float((1 - t) ** 2 * y1 + 2 * (1 - t) * t * cy + t**2 * y2) for t in ts]

    # Exact Bezier midpoint at t=0.5
    mid_x = 0.25 * x1 + 0.5 * cx + 0.25 * x2
    mid_y = 0.25 * y1 + 0.5 * cy + 0.25 * y2
    return xs, ys, float(mid_x), float(mid_y)


def _make_message_figure(title: str, message: str) -> matplotlib.figure.Figure:
    """Create a clean Matplotlib Figure displaying a centered informational message."""
    fig = matplotlib.figure.Figure(figsize=(7.5, 2.6), dpi=110, facecolor=_WARM_PAPER_BG)
    ax = fig.add_subplot(111)
    ax.set_facecolor(_WARM_PAPER_BG)
    ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", color="#315B43")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=10, color=_WARM_SECONDARY_TEXT)
    fig.tight_layout()
    return fig


def _make_text_circuit_figure(title: str, text_diagram: str) -> matplotlib.figure.Figure:
    """Render Qiskit's ASCII text diagram inside a Matplotlib Figure when MPL drawer is unavailable."""
    lines = text_diagram.splitlines() or ["(empty circuit)"]
    max_cols = max(len(line) for line in lines)
    width = max(7.5, min(16.0, max_cols * 0.11 + 1.0))
    height = max(2.8, min(12.0, len(lines) * 0.28 + 1.0))

    fig = matplotlib.figure.Figure(figsize=(width, height), dpi=110, facecolor=_WARM_PAPER_BG)
    ax = fig.add_subplot(111)
    ax.set_facecolor(_WARM_PAPER_BG)
    ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", color="#315B43")
    ax.text(
        0.02,
        0.95,
        text_diagram,
        ha="left",
        va="top",
        family="monospace",
        fontsize=8.5,
        color=_WARM_TEXT_COLOR,
        transform=ax.transAxes,
    )
    fig.tight_layout()
    return fig


def build_state_probability_chart(
    distribution: QuantumStateDistribution | None,
    max_bars: int = 12,
) -> go.Figure:
    """Plot the most probable basis states derived from squared Statevector magnitudes."""
    if max_bars < 1:
        raise ValueError(f"max_bars must be >= 1, got {max_bars}.")

    fig = go.Figure()
    if distribution is None:
        return _apply_warm_plotly_theme(
            fig,
            title="Quantum State Probabilities",
            height=340,
            margin={"l": 20, "r": 20, "t": 50, "b": 20},
            xaxis_extra={"visible": False},
            yaxis_extra={"visible": False},
            extra_layout={
                "annotations": [
                    {
                        "text": "Quantum circuit not initialized.",
                        "xref": "paper",
                        "yref": "paper",
                        "x": 0.5,
                        "y": 0.5,
                        "showarrow": False,
                        "font": {"color": _WARM_SECONDARY_TEXT},
                    }
                ]
            },
        )

    if not isinstance(distribution, QuantumStateDistribution):
        raise ValueError(f"Expected QuantumStateDistribution or None, got {type(distribution).__name__}.")

    entries = distribution.all_basis_states[:max_bars]
    labels: list[str] = []
    probs: list[float] = []
    hover_texts: list[str] = []

    for entry in entries:
        cells_str = (
            ",".join(str(c) for c in entry.occupied_cells) if entry.occupied_cells else "∅"
        )
        anc_str = (
            " ".join(f"m{a}={b}" for a, b in entry.ancilla_bits) if entry.ancilla_bits else "none"
        )
        labels.append(f"Cells {{{cells_str}}} | Anc [{anc_str}]")
        probs.append(entry.probability)
        hover_texts.append(
            f"Basis |{entry.full_bitstring}⟩<br>"
            f"Board |1⟩ cells: {{{cells_str}}}<br>"
            f"Move ancillas: {anc_str}<br>"
            f"Amplitude: {entry.amplitude_real:+.4f}{entry.amplitude_imag:+.4f}i<br>"
            f"Probability |α|²: {entry.probability:.6f}"
        )

    fig.add_trace(
        go.Bar(
            x=labels,
            y=probs,
            text=[f"{p:.3f}" for p in probs],
            textposition="outside",
            marker_color="#315B43",
            hoverinfo="text",
            hovertext=hover_texts,
            name="Basis State Probability",
        )
    )

    return _apply_warm_plotly_theme(
        fig,
        title=(
            f"Statevector Basis Probabilities (Top {len(entries)} of {distribution.nonzero_basis_count} non-zero) "
            f"• ∑|αᵢ|² = {distribution.normalization_sum:.6f}"
        ),
        xaxis_title="Board |1⟩ Cells | Move Ancilla Bits",
        yaxis_title="Probability |α|²",
        yaxis_extra={"range": [0, max(1.08, max(probs, default=1.0) * 1.18)]},
        margin={"l": 45, "r": 20, "t": 55, "b": 85},
        height=370,
    )


def build_cell_occupancy_chart(distribution: QuantumStateDistribution | None) -> go.Figure:
    """Plot marginal occupancy probability P(cell[i] = |1⟩) across cells 0..8."""
    fig = go.Figure()
    if distribution is None:
        return _apply_warm_plotly_theme(
            fig,
            title="Board Qubit Occupancy Probabilities",
            height=300,
            margin={"l": 20, "r": 20, "t": 50, "b": 20},
            xaxis_extra={"visible": False},
            yaxis_extra={"visible": False},
            extra_layout={
                "annotations": [
                    {
                        "text": "Quantum circuit not initialized.",
                        "xref": "paper",
                        "yref": "paper",
                        "x": 0.5,
                        "y": 0.5,
                        "showarrow": False,
                        "font": {"color": _WARM_SECONDARY_TEXT},
                    }
                ]
            },
        )

    if not isinstance(distribution, QuantumStateDistribution):
        raise ValueError(f"Expected QuantumStateDistribution or None, got {type(distribution).__name__}.")

    cells = [f"cell[{i}]" for i in range(NUM_CELLS)]
    probs = [distribution.cell_occupancy_probs[i] for i in range(NUM_CELLS)]

    fig.add_trace(
        go.Bar(
            x=cells,
            y=probs,
            text=[f"{p:.2f}" for p in probs],
            textposition="outside",
            marker_color="#B9684F",
            name="P(cell = |1⟩)",
        )
    )
    return _apply_warm_plotly_theme(
        fig,
        title="Board Qubit Marginal Probabilities P(cell[i] = |1⟩)",
        xaxis_title="Board Register Qubit",
        yaxis_title="Marginal Probability",
        yaxis_extra={"range": [0, 1.15]},
        margin={"l": 45, "r": 20, "t": 50, "b": 45},
        height=310,
    )


def build_move_assignment_chart(breakdown: ActiveMoveProbabilityBreakdown) -> go.Figure:
    """Plot statevector-derived ancilla marginals and board-pair probabilities for an active move."""
    if not isinstance(breakdown, ActiveMoveProbabilityBreakdown):
        raise ValueError(
            f"Expected ActiveMoveProbabilityBreakdown, got {type(breakdown).__name__}."
        )

    labels = [
        f"anc=0 (Cell {breakdown.cell_a})",
        f"anc=1 (Cell {breakdown.cell_b})",
        f"Board ({breakdown.cell_a},{breakdown.cell_b})=10",
        f"Board ({breakdown.cell_a},{breakdown.cell_b})=01",
        f"Board ({breakdown.cell_a},{breakdown.cell_b})=00",
        f"Board ({breakdown.cell_a},{breakdown.cell_b})=11",
    ]
    values = [
        breakdown.ancilla_prob_0,
        breakdown.ancilla_prob_1,
        breakdown.board_pair_probs["10"],
        breakdown.board_pair_probs["01"],
        breakdown.board_pair_probs["00"],
        breakdown.board_pair_probs["11"],
    ]
    colors = ["#315B43", "#B9684F", "#4D7C5F", "#C8826B", "#7C6BA8", "#7C6BA8"]

    note = (
        "Overlapping moves introduce mod-2 board parity correlations (00 / 11 non-zero)."
        if breakdown.has_board_parity_correlation
        else "No overlapping parity collisions on these two board qubits."
    )

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                text=[f"{v:.3f}" for v in values],
                textposition="outside",
                marker_color=colors,
            )
        ]
    )
    return _apply_warm_plotly_theme(
        fig,
        title=f"Move #{breakdown.move_id} (anc[{breakdown.ancilla_index}]): Derived Marginals",
        yaxis_title="Probability",
        yaxis_extra={"range": [0, 1.15]},
        margin={"l": 45, "r": 20, "t": 50, "b": 80},
        height=340,
        extra_layout={
            "annotations": [
                {
                    "text": note,
                    "xref": "paper",
                    "yref": "paper",
                    "x": 0.5,
                    "y": -0.24,
                    "showarrow": False,
                    "font": {"size": 11, "color": _WARM_SECONDARY_TEXT},
                }
            ]
        },
    )


def build_before_after_trigger_chart(comparison: BeforeAfterCollapseComparison) -> go.Figure:
    """Plot trigger ancilla marginal distribution before measurement vs. 1-shot sampled bit."""
    if not isinstance(comparison, BeforeAfterCollapseComparison):
        raise ValueError(
            f"Expected BeforeAfterCollapseComparison, got {type(comparison).__name__}."
        )

    outcomes = [
        f"|0⟩ → Cell {comparison.cell_a}",
        f"|1⟩ → Cell {comparison.cell_b}",
    ]
    pre_probs = [comparison.pre_trigger_prob_0, comparison.pre_trigger_prob_1]
    shot_indicator = [1.0 if comparison.sampled_bit == 0 else 0.0, 1.0 if comparison.sampled_bit == 1 else 0.0]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Before Measurement (Statevector Marginal)",
                x=outcomes,
                y=pre_probs,
                text=[f"{p:.3f}" for p in pre_probs],
                textposition="outside",
                marker_color="#315B43",
            ),
            go.Bar(
                name="After 1-Shot Sample (shots=1)",
                x=outcomes,
                y=shot_indicator,
                text=[f"{s:.0f}" for s in shot_indicator],
                textposition="outside",
                marker_color="#B9684F",
            ),
        ]
    )
    return _apply_warm_plotly_theme(
        fig,
        title=(
            f"Trigger Move #{comparison.trigger_move_id} (move[{comparison.ancilla_index}]): "
            "Before vs. 1-Shot Measurement"
        ),
        yaxis_title="Probability / Shot Outcome",
        yaxis_extra={"range": [0, 1.18]},
        margin={"l": 45, "r": 20, "t": 72, "b": 45},
        height=320,
        extra_layout={
            "barmode": "group",
            "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        },
    )


def build_experiment_counts_chart(result: SamplingExperimentResult) -> go.Figure:
    """Plot measured outcome counts from a multi-shot StatevectorSampler experiment."""
    if not isinstance(result, SamplingExperimentResult):
        raise ValueError(f"Expected SamplingExperimentResult, got {type(result).__name__}.")

    labels = [f"|0⟩ → Cell {result.cell_a}", f"|1⟩ → Cell {result.cell_b}"]
    counts = [result.counts["0"], result.counts["1"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=counts,
                text=[str(c) for c in counts],
                textposition="outside",
                marker_color=["#315B43", "#B9684F"],
            )
        ]
    )
    return _apply_warm_plotly_theme(
        fig,
        title=f"Measured Outcome Counts (Move #{result.move_id}, {result.shots} shots)",
        yaxis_title="Shot Count",
        yaxis_extra={"range": [0, max(counts, default=1) * 1.18]},
        margin={"l": 45, "r": 20, "t": 50, "b": 45},
        height=320,
    )


def build_experiment_comparison_chart(result: SamplingExperimentResult) -> go.Figure:
    """Plot theoretical marginal probabilities vs. empirical sampling probabilities."""
    if not isinstance(result, SamplingExperimentResult):
        raise ValueError(f"Expected SamplingExperimentResult, got {type(result).__name__}.")

    labels = [f"|0⟩ → Cell {result.cell_a}", f"|1⟩ → Cell {result.cell_b}"]
    theo = [result.theoretical_probs["0"], result.theoretical_probs["1"]]
    emp = [result.empirical_probs["0"], result.empirical_probs["1"]]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Theoretical Marginal (Statevector)",
                x=labels,
                y=theo,
                text=[f"{v:.4f}" for v in theo],
                textposition="outside",
                marker_color="#315B43",
            ),
            go.Bar(
                name=f"Empirical ({result.shots} shots)",
                x=labels,
                y=emp,
                text=[f"{v:.4f}" for v in emp],
                textposition="outside",
                marker_color="#B9684F",
                error_y={
                    "type": "constant",
                    "value": result.standard_error,
                    "visible": True,
                    "color": _WARM_TEXT_COLOR,
                },
            ),
        ]
    )
    return _apply_warm_plotly_theme(
        fig,
        title=(
            f"Theoretical vs. Empirical Probabilities "
            f"(Max |Δp| = {result.max_absolute_error:.4f}, 1σ = {result.standard_error:.4f})"
        ),
        yaxis_title="Probability",
        yaxis_extra={"range": [0, 1.18]},
        margin={"l": 45, "r": 20, "t": 72, "b": 45},
        height=330,
        extra_layout={
            "barmode": "group",
            "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        },
    )
