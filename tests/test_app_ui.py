"""Streamlit AppTest end-to-end UI rendering and interaction tests for app.py."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _find_button(at: AppTest, key: str, *, sidebar: bool = False):
    pool = at.sidebar.button if sidebar else at.button
    return pool(key=key)


def _assert_no_app_exceptions(at: AppTest) -> None:
    assert not at.exception, f"Streamlit AppTest raised exception(s): {[e.value for e in at.exception]}"


def _tile_state_css_text(at: AppTest) -> str:
    return "\n".join(md.value for md in at.markdown if ".st-key-cell_btn_" in md.value)


def _all_markdown_text(at: AppTest) -> str:
    return "\n".join(md.value for md in at.markdown)


def test_board_renders_as_three_by_three_grid_immediately_on_launch() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    _assert_no_app_exceptions(at)
    assert not at.error

    assert any("Quantum Tic-Tac-Toe" in title.value for title in at.title)
    assert any("qttt-board-flag" in md.value for md in at.markdown)

    # Exactly 9 playable cell buttons with unique keys arranged consecutively in 3 rows of 3 columns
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

    assert list(at.session_state["selected_cells"]) == []
    assert _tile_state_css_text(at) == ""

    for idx in range(9):
        btn = _find_button(at, f"cell_btn_{idx}")
        assert btn.key == f"cell_btn_{idx}"
        assert not btn.disabled
        assert f"#{idx}" in btn.label
        assert "Available" in btn.label
        assert "Selected" not in btn.label
        assert "✓" not in btn.label

    # Move controls below the board: Submit & Clear disabled until cells are selected
    submit_btn = _find_button(at, "submit_quantum_btn")
    clear_btn = _find_button(at, "clear_sel_btn")
    inline_restart_btn = _find_button(at, "inline_restart_btn")
    sidebar_restart_btn = _find_button(at, "sidebar_restart_btn", sidebar=True)
    assert submit_btn.key == "submit_quantum_btn" and submit_btn.disabled
    assert clear_btn.key == "clear_sel_btn" and clear_btn.disabled
    assert inline_restart_btn.key == "inline_restart_btn" and not inline_restart_btn.disabled
    assert sidebar_restart_btn.key == "sidebar_restart_btn" and not sidebar_restart_btn.disabled
    assert "**Player X Selection:** `None`" in _all_markdown_text(at)

    # Current player, metrics, and initial game engine state
    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Game Status"] == "In Progress"
    assert metric_values["Current Turn"] == "Player X"
    assert metric_values["Next Move #"] == "#1"
    assert metric_values["Active Quantum Moves"] == "0"
    assert metric_values["Collapsed Cells"] == "0 / 9"

    engine = at.session_state["engine"]
    assert engine.state.collapsed_cells == set()
    assert engine.state.active_move_ids == set()


def test_selecting_cells_visual_state_clear_collapse_and_restart() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    _assert_no_app_exceptions(at)

    # Player X selects cell 0 -> reflected in session_state, tile label, selection readout, and CSS highlight
    _find_button(at, "cell_btn_0").click().run()
    _assert_no_app_exceptions(at)
    assert list(at.session_state["selected_cells"]) == [0]

    btn0 = _find_button(at, "cell_btn_0")
    btn4 = _find_button(at, "cell_btn_4")
    assert not btn0.disabled
    assert "✓" in btn0.label
    assert "#0" in btn0.label
    assert "Selected" in btn0.label
    assert "Available" not in btn0.label
    assert "Available" in btn4.label
    assert "Selected" not in btn4.label

    css_after_one = _tile_state_css_text(at)
    assert ".st-key-cell_btn_0 button" in css_after_one
    assert "#BAE6FD" in css_after_one
    assert ".st-key-cell_btn_4 button" not in css_after_one
    assert "**Player X Selection:** `Cell 0`" in _all_markdown_text(at)
    assert _find_button(at, "submit_quantum_btn").disabled
    assert not _find_button(at, "clear_sel_btn").disabled

    # Player X selects cell 4 -> both cells highlighted and Submit Quantum Move enabled
    _find_button(at, "cell_btn_4").click().run()
    _assert_no_app_exceptions(at)
    assert list(at.session_state["selected_cells"]) == [0, 4]

    btn4 = _find_button(at, "cell_btn_4")
    assert "✓" in btn4.label
    assert "#4" in btn4.label
    assert "Selected" in btn4.label
    assert "Available" not in btn4.label

    css_after_two = _tile_state_css_text(at)
    assert ".st-key-cell_btn_0 button" in css_after_two
    assert ".st-key-cell_btn_4 button" in css_after_two
    assert "**Player X Selection:** `Cell 0 ↔ Cell 4`" in _all_markdown_text(at)
    assert not _find_button(at, "submit_quantum_btn").disabled
    assert not _find_button(at, "clear_sel_btn").disabled

    # Clear Selection resets selected_cells, tile labels, CSS highlights, and disables controls
    _find_button(at, "clear_sel_btn").click().run()
    _assert_no_app_exceptions(at)
    assert list(at.session_state["selected_cells"]) == []
    assert "Available" in _find_button(at, "cell_btn_0").label
    assert "Available" in _find_button(at, "cell_btn_4").label
    assert "Selected" not in _find_button(at, "cell_btn_0").label
    assert "Selected" not in _find_button(at, "cell_btn_4").label
    assert _tile_state_css_text(at) == ""
    assert "**Player X Selection:** `None`" in _all_markdown_text(at)
    assert _find_button(at, "submit_quantum_btn").disabled
    assert _find_button(at, "clear_sel_btn").disabled

    # Re-select cells 0 and 4 and submit quantum move #1
    _find_button(at, "cell_btn_0").click().run()
    _find_button(at, "cell_btn_4").click().run()
    assert list(at.session_state["selected_cells"]) == [0, 4]
    _find_button(at, "submit_quantum_btn").click().run()
    _assert_no_app_exceptions(at)

    assert list(at.session_state["selected_cells"]) == []
    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Current Turn"] == "Player O"
    assert metric_values["Next Move #"] == "#2"
    assert metric_values["Active Quantum Moves"] == "1"
    assert metric_values["Collapsed Cells"] == "0 / 9"

    engine = at.session_state["engine"]
    assert engine.state.active_move_ids == {1}
    assert len(engine.state.history) == 1
    assert engine.state.collapsed_cells == set()

    quantum_btn0 = _find_button(at, "cell_btn_0")
    quantum_btn4 = _find_button(at, "cell_btn_4")
    assert not quantum_btn0.disabled
    assert not quantum_btn4.disabled
    assert "Quantum" in quantum_btn0.label
    assert "Quantum" in quantum_btn4.label
    assert "Selected" not in quantum_btn0.label
    assert "Selected" not in quantum_btn4.label
    css_after_move1 = _tile_state_css_text(at)
    assert ".st-key-cell_btn_0 button" in css_after_move1
    assert ".st-key-cell_btn_4 button" in css_after_move1
    assert "#ECFEFF" in css_after_move1
    assert _find_button(at, "submit_quantum_btn").disabled
    assert _find_button(at, "clear_sel_btn").disabled

    # Player O selects same cells 0 and 4 -> forms a 2-cycle and collapses!
    _find_button(at, "cell_btn_0").click().run()
    _find_button(at, "cell_btn_4").click().run()
    assert list(at.session_state["selected_cells"]) == [0, 4]
    assert "Selected" in _find_button(at, "cell_btn_0").label
    assert "Selected" in _find_button(at, "cell_btn_4").label
    _find_button(at, "submit_quantum_btn").click().run()
    _assert_no_app_exceptions(at)

    assert list(at.session_state["selected_cells"]) == []
    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Current Turn"] == "Player X"
    assert metric_values["Active Quantum Moves"] == "0"
    assert metric_values["Collapsed Cells"] == "2 / 9"

    engine = at.session_state["engine"]
    assert engine.state.active_move_ids == set()
    assert engine.state.collapsed_cells == {0, 4}
    assert len(engine.state.collapse_history) == 1
    mark0 = engine.state.cells[0].collapsed_mark
    mark4 = engine.state.cells[4].collapsed_mark
    assert mark0 is not None and mark4 is not None
    assert {mark0.player.value, mark4.player.value} == {"X", "O"}

    collapsed_btn0 = _find_button(at, "cell_btn_0")
    collapsed_btn4 = _find_button(at, "cell_btn_4")
    assert collapsed_btn0.disabled
    assert collapsed_btn4.disabled
    assert f"**{mark0.player.value}**" in collapsed_btn0.label
    assert f"**{mark4.player.value}**" in collapsed_btn4.label
    assert "Available" not in collapsed_btn0.label and "Quantum" not in collapsed_btn0.label
    assert "Available" not in collapsed_btn4.label and "Quantum" not in collapsed_btn4.label
    for idx in (1, 2, 3, 5, 6, 7, 8):
        open_btn = _find_button(at, f"cell_btn_{idx}")
        assert not open_btn.disabled
        assert "Available" in open_btn.label

    # Restart cleanly resets board, session_state, and restores empty available tiles
    _find_button(at, "sidebar_restart_btn", sidebar=True).click().run()
    _assert_no_app_exceptions(at)
    assert list(at.session_state["selected_cells"]) == []

    engine = at.session_state["engine"]
    assert engine.state.collapsed_cells == set()
    assert engine.state.active_move_ids == set()
    assert len(engine.state.history) == 0
    assert len(engine.state.collapse_history) == 0

    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Current Turn"] == "Player X"
    assert metric_values["Next Move #"] == "#1"
    assert metric_values["Active Quantum Moves"] == "0"
    assert metric_values["Collapsed Cells"] == "0 / 9"
    assert _tile_state_css_text(at) == ""
    assert _find_button(at, "submit_quantum_btn").disabled
    assert _find_button(at, "clear_sel_btn").disabled

    for idx in range(9):
        reset_btn = _find_button(at, f"cell_btn_{idx}")
        assert reset_btn.key == f"cell_btn_{idx}"
        assert not reset_btn.disabled
        assert f"#{idx}" in reset_btn.label
        assert "Available" in reset_btn.label
        assert "Selected" not in reset_btn.label
        assert "Quantum" not in reset_btn.label


def test_experiment_mode_does_not_alter_board_or_game_state() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    _find_button(at, "cell_btn_1").click().run()
    _find_button(at, "cell_btn_7").click().run()
    _find_button(at, "submit_quantum_btn").click().run()
    _assert_no_app_exceptions(at)

    before_metrics = {m.label: m.value for m in at.metric}
    before_history_len = len(at.session_state["engine"].state.history)
    before_selected = list(at.session_state["selected_cells"])
    assert before_metrics["Current Turn"] == "Player O"
    assert before_metrics["Active Quantum Moves"] == "1"

    _find_button(at, "run_exp_btn", sidebar=True).click().run()
    _assert_no_app_exceptions(at)

    after_metrics = {m.label: m.value for m in at.metric}
    assert after_metrics["Current Turn"] == before_metrics["Current Turn"]
    assert after_metrics["Active Quantum Moves"] == before_metrics["Active Quantum Moves"]
    assert after_metrics["Next Move #"] == before_metrics["Next Move #"]
    assert after_metrics["Collapsed Cells"] == before_metrics["Collapsed Cells"]
    assert len(at.session_state["engine"].state.history) == before_history_len
    assert list(at.session_state["selected_cells"]) == before_selected
    assert "Quantum" in _find_button(at, "cell_btn_1").label
    assert "Quantum" in _find_button(at, "cell_btn_7").label
    assert not _find_button(at, "cell_btn_1").disabled
    assert not _find_button(at, "cell_btn_7").disabled
