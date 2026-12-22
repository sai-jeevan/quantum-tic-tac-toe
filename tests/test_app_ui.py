"""Streamlit AppTest end-to-end UI tests for the Cozy Board-Game Quantum Tic-Tac-Toe app."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

NAV_EXPECTED_HEADERS: tuple[tuple[str, str], ...] = (
    ("circuit", "Quantum Circuit"),
    ("probabilities", "Quantum State Probabilities"),
    ("collapse", "Measurement & Collapse Log"),
    ("experiment", "Quantum Measurement Experiment Dashboard"),
    ("graph", "Move Graph"),
    ("separation", "Quantum vs. Classical Operation Separation"),
    ("history", "Game History"),
    ("guide", "Quantum Guide"),
)


def _find_button(at: AppTest, key: str, *, sidebar: bool = False):
    pool = at.sidebar.button if sidebar else at.button
    return pool(key=key)


def _assert_no_app_exceptions(at: AppTest) -> None:
    assert not at.exception, f"Streamlit AppTest raised exception(s): {[e.value for e in at.exception]}"


def _tile_state_css_text(at: AppTest) -> str:
    return "\n".join(md.value for md in at.markdown if ".st-key-cell_btn_" in md.value)


def _all_markdown_text(at: AppTest) -> str:
    return "\n".join(md.value for md in at.markdown)


def _assert_three_by_three_board_structure(at: AppTest) -> int:
    """Assert 9 unique cell buttons arranged in 3 rows x 3 columns and return first board col idx."""
    board_keys = [btn.key for btn in at.button if btn.key and btn.key.startswith("cell_btn_")]
    assert len(board_keys) == 9
    assert len(set(board_keys)) == 9
    assert board_keys == [f"cell_btn_{i}" for i in range(9)]

    first_board_col_idx = next(
        idx
        for idx, col in enumerate(at.columns)
        if len(col.button) == 1 and col.button[0].key == "cell_btn_0"
    )
    board_cols = at.columns[first_board_col_idx : first_board_col_idx + 9]
    assert len(board_cols) == 9
    for row_idx in range(3):
        row_cols = board_cols[row_idx * 3 : (row_idx + 1) * 3]
        assert len(row_cols) == 3
        for col_idx, col in enumerate(row_cols):
            expected_cell = row_idx * 3 + col_idx
            assert len(col.button) == 1
            assert col.button[0].key == f"cell_btn_{expected_cell}"
            assert len(col.markdown) == 0
    return first_board_col_idx


def test_welcome_screen_renders_on_launch_and_enter_game_opens_board() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    _assert_no_app_exceptions(at)
    assert not at.error

    assert at.session_state["screen"] == "welcome"
    assert any("Quantum Tic-Tac-Toe" in t.value for t in at.title)

    welcome_md = _all_markdown_text(at)
    assert "One board. Two players. Infinite possibilities." in welcome_md
    assert "Two players | 3×3 board | Quantum moves" in welcome_md
    assert "qttt-preview-grid" in welcome_md
    assert "Quantum Concepts on the Table" in welcome_md
    assert "Superposition" in welcome_md
    assert "Entanglement" in welcome_md
    assert "Measurement and Collapse" in welcome_md
    assert "How to Play" in welcome_md
    assert "Select two uncollapsed cells" in welcome_md
    assert "Submit your quantum move" in welcome_md
    assert "Discover how measurement and collapse resolve the board" in welcome_md
    assert len(at.columns) == 8  # 2 hero columns + 3 concept columns + 3 how-to-play columns
    assert any(
        "#F5EBDD" in md.value
        and "#FFF9EF" in md.value
        and "#D6C1A2" in md.value
        and "#315B43" in md.value
        and "#B9684F" in md.value
        and "#493C30" in md.value
        and "qtttGentleRise" in md.value
        and "prefers-reduced-motion: reduce" in md.value
        and "@media (max-width: 768px)" in md.value
        for md in at.markdown
    )

    # Playable board buttons should not render until Enter Game is clicked
    assert [btn.key for btn in at.button if btn.key and btn.key.startswith("cell_btn_")] == []
    enter_btn = _find_button(at, "enter_game_btn")
    assert not enter_btn.disabled
    assert enter_btn.label == "Enter Game"

    # Clicking Enter Game navigates into the two-column game screen
    enter_btn.click().run()
    _assert_no_app_exceptions(at)
    assert at.session_state["screen"] == "game"
    assert len(at.tabs) == 0  # navigation must use rounded card buttons, not a horizontal tab bar

    first_col_idx = _assert_three_by_three_board_structure(at)
    assert first_col_idx > 0
    assert list(at.session_state["selected_cells"]) == []
    assert _tile_state_css_text(at) == ""

    for idx in range(9):
        btn = _find_button(at, f"cell_btn_{idx}")
        assert not btn.disabled
        assert f"#{idx}" in btn.label
        assert "Available" in btn.label

    game_md = _all_markdown_text(at)
    assert "Slot 1: Empty" in game_md
    assert "Slot 2: Empty" in game_md
    assert "Select 2 uncollapsed cells on the board." in game_md
    assert "**Player X Selection:** `None`" in game_md

    submit_btn = _find_button(at, "submit_quantum_btn")
    clear_btn = _find_button(at, "clear_sel_btn")
    restart_btn = _find_button(at, "inline_restart_btn")
    assert submit_btn.disabled
    assert clear_btn.disabled
    assert not restart_btn.disabled

    # Verify all 8 rounded navigation menu items exist
    for view_key, _ in NAV_EXPECTED_HEADERS:
        nav_btn = _find_button(at, f"nav_btn_{view_key}")
        assert not nav_btn.disabled

    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Game Status"] == "In Progress"
    assert metric_values["Current Turn"] == "Player X"
    assert metric_values["Next Move #"] == "#1"
    assert metric_values["Active Quantum Moves"] == "0"
    assert metric_values["Collapsed Cells"] == "0 / 9"


def test_board_stability_slots_distinct_selection_collapse_and_restart() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    _find_button(at, "enter_game_btn").click().run()
    _assert_no_app_exceptions(at)

    initial_board_col_idx = _assert_three_by_three_board_structure(at)

    # First cell selection: Slot 1 updates, distinct 1st highlight, Submit stays disabled, board stays stable
    _find_button(at, "cell_btn_0").click().run()
    _assert_no_app_exceptions(at)
    assert _assert_three_by_three_board_structure(at) == initial_board_col_idx
    assert list(at.session_state["selected_cells"]) == [0]

    btn0 = _find_button(at, "cell_btn_0")
    assert "1st • #0" in btn0.label
    assert "Selected" in btn0.label
    assert "Available" not in btn0.label

    css_after_first = _tile_state_css_text(at)
    assert ".st-key-cell_btn_0 button" in css_after_first
    assert "#E4F2E8" in css_after_first
    assert "#315B43" in css_after_first
    assert ".st-key-cell_btn_4 button" not in css_after_first

    md_after_first = _all_markdown_text(at)
    assert "Slot 1: Cell #0" in md_after_first
    assert "Slot 2: Empty" in md_after_first
    assert "**Player X Selection:** `Cell 0`" in md_after_first
    assert _find_button(at, "submit_quantum_btn").disabled
    assert not _find_button(at, "clear_sel_btn").disabled

    # Second cell selection: Slot 2 updates, highlighted differently from 1st cell, Submit becomes enabled
    _find_button(at, "cell_btn_4").click().run()
    _assert_no_app_exceptions(at)
    assert _assert_three_by_three_board_structure(at) == initial_board_col_idx
    assert list(at.session_state["selected_cells"]) == [0, 4]

    btn4 = _find_button(at, "cell_btn_4")
    assert "2nd • #4" in btn4.label
    assert "Selected" in btn4.label

    css_after_second = _tile_state_css_text(at)
    assert "#E4F2E8" in css_after_second  # 1st cell pale green
    assert "#D2E8DA" in css_after_second  # 2nd cell distinct highlight
    assert "#1F4531" in css_after_second

    md_after_second = _all_markdown_text(at)
    assert "Slot 1: Cell #0" in md_after_second
    assert "Slot 2: Cell #4" in md_after_second
    assert "**Player X Selection:** `Cell 0 ↔ Cell 4`" in md_after_second
    assert not _find_button(at, "submit_quantum_btn").disabled

    # Clear selection resets slots and highlights
    _find_button(at, "clear_sel_btn").click().run()
    _assert_no_app_exceptions(at)
    assert list(at.session_state["selected_cells"]) == []
    assert _tile_state_css_text(at) == ""
    assert _find_button(at, "submit_quantum_btn").disabled
    assert "Slot 1: Empty" in _all_markdown_text(at)
    assert "Slot 2: Empty" in _all_markdown_text(at)

    # Submit Move #1 on (0, 4) -> lavender quantum cells and Player O turn; board position unchanged
    _find_button(at, "cell_btn_0").click().run()
    _find_button(at, "cell_btn_4").click().run()
    _find_button(at, "submit_quantum_btn").click().run()
    _assert_no_app_exceptions(at)
    assert _assert_three_by_three_board_structure(at) == initial_board_col_idx
    assert list(at.session_state["selected_cells"]) == []

    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Current Turn"] == "Player O"
    assert metric_values["Active Quantum Moves"] == "1"
    assert metric_values["Collapsed Cells"] == "0 / 9"
    assert "Quantum" in _find_button(at, "cell_btn_0").label
    assert "Quantum" in _find_button(at, "cell_btn_4").label
    css_move1 = _tile_state_css_text(at)
    assert "#EDE8F6" in css_move1  # soft lavender active quantum accent

    # Submit Move #2 on (0, 4) -> forms 2-cycle and collapses one cell to X and one to O
    _find_button(at, "cell_btn_0").click().run()
    _find_button(at, "cell_btn_4").click().run()
    _find_button(at, "submit_quantum_btn").click().run()
    _assert_no_app_exceptions(at)

    engine = at.session_state["engine"]
    assert engine.state.active_move_ids == set()
    assert engine.state.collapsed_cells == {0, 4}
    assert len(engine.state.collapse_history) == 1
    mark0 = engine.state.cells[0].collapsed_mark
    mark4 = engine.state.cells[4].collapsed_mark
    assert mark0 is not None and mark4 is not None
    assert {mark0.player.value, mark4.player.value} == {"X", "O"}

    collapsed_css = _tile_state_css_text(at)
    assert "#EAF2EC" in collapsed_css  # forest green collapsed X tile
    assert "#F8EBE5" in collapsed_css  # terracotta collapsed O tile
    assert "#315B43" in collapsed_css
    assert "#B9684F" in collapsed_css
    assert _find_button(at, "cell_btn_0").disabled
    assert _find_button(at, "cell_btn_4").disabled

    # Restart cleanly resets engine and restores empty warm-cream board
    _find_button(at, "sidebar_restart_btn", sidebar=True).click().run()
    _assert_no_app_exceptions(at)
    assert at.session_state["screen"] == "game"
    assert list(at.session_state["selected_cells"]) == []
    assert len(at.session_state["engine"].state.history) == 0
    assert at.session_state["engine"].state.collapsed_cells == set()
    assert _tile_state_css_text(at) == ""
    for idx in range(9):
        reset_btn = _find_button(at, f"cell_btn_{idx}")
        assert not reset_btn.disabled
        assert "Available" in reset_btn.label


def test_navigation_cards_welcome_return_and_experiment_preserve_game_state() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    _find_button(at, "enter_game_btn").click().run()

    # Play one quantum move on (1, 7) and partially select cell 2
    _find_button(at, "cell_btn_1").click().run()
    _find_button(at, "cell_btn_7").click().run()
    _find_button(at, "submit_quantum_btn").click().run()
    _find_button(at, "cell_btn_2").click().run()
    _assert_no_app_exceptions(at)

    expected_history_len = len(at.session_state["engine"].state.history)
    expected_active_moves = set(at.session_state["engine"].state.active_move_ids)
    expected_selected = list(at.session_state["selected_cells"])
    assert expected_history_len == 1
    assert expected_active_moves == {1}
    assert expected_selected == [2]

    # Switch through every rounded navigation menu item and verify view & state preservation
    for view_key, expected_subheader in NAV_EXPECTED_HEADERS:
        _find_button(at, f"nav_btn_{view_key}").click().run()
        _assert_no_app_exceptions(at)
        assert at.session_state["active_view"] == view_key
        assert any(expected_subheader in s.value for s in at.subheader)
        assert len(at.session_state["engine"].state.history) == expected_history_len
        assert at.session_state["engine"].state.active_move_ids == expected_active_moves
        assert list(at.session_state["selected_cells"]) == expected_selected

    # Run Experiment Mode inside the Experiment Dashboard without altering game state
    _find_button(at, "nav_btn_experiment").click().run()
    _find_button(at, "run_exp_btn").click().run()
    _assert_no_app_exceptions(at)
    assert len(at.session_state["engine"].state.history) == expected_history_len
    assert at.session_state["engine"].state.active_move_ids == expected_active_moves
    assert list(at.session_state["selected_cells"]) == expected_selected
    assert "Quantum" in _find_button(at, "cell_btn_1").label
    assert "Quantum" in _find_button(at, "cell_btn_7").label

    # Return to Welcome Screen and re-enter game without losing state
    _find_button(at, "sidebar_welcome_btn", sidebar=True).click().run()
    _assert_no_app_exceptions(at)
    assert at.session_state["screen"] == "welcome"
    assert any(
        "Match in progress" in cap.value and f"Turn {expected_history_len} played" in cap.value
        for cap in at.caption
    )
    assert len(at.session_state["engine"].state.history) == expected_history_len

    _find_button(at, "enter_game_btn").click().run()
    _assert_no_app_exceptions(at)
    assert at.session_state["screen"] == "game"
    assert len(at.session_state["engine"].state.history) == expected_history_len
    assert at.session_state["engine"].state.active_move_ids == expected_active_moves
    assert list(at.session_state["selected_cells"]) == expected_selected
    assert "Quantum" in _find_button(at, "cell_btn_1").label
    assert "1st • #2" in _find_button(at, "cell_btn_2").label
