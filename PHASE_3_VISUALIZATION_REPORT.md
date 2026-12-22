# Phase 3: Advanced Quantum Visualization and Experiment Dashboard Report

**Project Directory:** `j:\Tic-Tac-Toe`  
**Date:** 2026-12-22  
**Status:** Implementation Complete — Local `pytest` and `streamlit` Execution Pending Working Shell Runner

---

## 1. Features Implemented

1. **Quantum State Probability Visualization (`qttt/quantum_analytics.py`, `qttt/visualization.py`, `app.py`)**
   - Computes exact pure statevectors via `QuantumCircuitEngine.compute_statevector()` (`Statevector.from_instruction`).
   - Computes basis-state probabilities directly from squared amplitude magnitudes ($|\alpha_i|^2$) and displays the exact normalization sum ($\sum_i |\alpha_i|^2 = 1$).
   - Clearly separates board qubits (`cell[0..8]`) from move ancilla qubits (`move[0..k-1]`) in chart labels and expandable probability tables.
   - Limits the default visualization to the top 12 most probable basis states, with an optional toggle to display all non-zero basis states (`<= 512`).
   - Computes statevector-derived marginal probabilities for any selected active move (`anc[k] = 0/1`) and its target board-qubit pair `(cell_a, cell_b)` (`00`, `01`, `10`, `11`), explicitly highlighting mod-2 parity correlations when overlapping moves share cells rather than assuming 50/50 board marginals.
2. **Before and After Measurement Visualization (`build_before_after_collapse_comparison`)**
   - Reconstructs the exact pre-measurement circuit preceding a collapse event and extracts the trigger ancilla's marginal probability distribution `P(|0⟩ -> cell_a)` and `P(|1⟩ -> cell_b)`.
   - Displays the two candidate trigger outcomes alongside the actual 1-shot sampled bit (`shots=1`) and selected cell assignment.
   - Explicitly notes that `StatevectorSampler` does not perform mid-circuit measurement collapse and that the post-collapse circuit is classically reconstructed using `QuantumCircuitEngine.build_circuit()` and `X` gates for collapsed assignments.
3. **Improved Quantum Circuit Visualization (`build_circuit_figure`, `build_circuit_register_summary`)**
   - Uses Qiskit's `circuit.draw(output="mpl", fold=..., style="iqp")` with selectable line-folding (`24`, `32`, `48`, or `-1` no-fold) to keep up to 18-qubit circuits readable.
   - Clearly summarizes board vs. move ancilla registers (`cell[0..8]` vs. `move[...]`), provides an always-available ASCII fallback expander, and falls back gracefully to an ASCII-in-Matplotlib figure when `pylatexenc` is absent or when circuits are uninitialized/empty.
4. **Quantum Measurement Experiment Mode & Statistics (`run_sampling_experiment`, Sidebar & Experiment Dashboard)**
   - Separate sidebar section allowing users to select any active move, pick `100`, `500`, `1000`, or `5000` shots, optionally fix an experiment seed, and run repeated sampling with Qiskit 2.x `StatevectorSampler`.
   - Clones the active circuit before adding terminal measurements so `engine.state`, `graph_engine`, and `engine.current_circuit` are never modified.
   - Renders Plotly outcome-count and theoretical-vs-empirical comparison charts, absolute errors $|\Delta p|$, total shots, theoretical and empirical normalization checks, binomial standard error $\sigma = \sqrt{p(1-p)/N}$, and an explanation of statistical sampling variation.
5. **Quantum vs. Classical Separation & Interactive Educational Guide**
   - Dedicated **Quantum vs. Classical** tab explicitly dividing quantum operations (circuit preparation, superposition, statevector Born probabilities, trigger sampling) from classical operations (NetworkX cycle detection, BFS cascade, board updates, winner/draw detection, post-collapse circuit reconstruction).
   - Dedicated **Quantum Guide** tab with concise, circuit-accurate explanations of qubits, superposition, Hadamard (`H`), CNOT (`CX`), measurement, the Born rule, and quantum measurement vs. classical BFS cascade.

---

## 2. Architecture Changes

- **Preserved untouched core modules:** `qttt/models.py`, `qttt/graph_engine.py`, `qttt/quantum_engine.py`, and `qttt/game_engine.py` were **not** modified.
- **New module:** `qttt/quantum_analytics.py` isolates all statevector probability extraction, active-move marginal analysis, pre/post-collapse comparison reconstruction, and non-destructive multi-shot `StatevectorSampler` experiment execution.
- **Extended visualization module:** `qttt/visualization.py` gained register summaries, `fold`/`style="iqp"` support on `build_circuit_figure`, and Plotly figure builders (`build_state_probability_chart`, `build_cell_occupancy_chart`, `build_move_assignment_chart`, `build_before_after_trigger_chart`, `build_experiment_counts_chart`, `build_experiment_comparison_chart`).
- **Enhanced Streamlit UI:** `app.py` adds sidebar Experiment Mode, per-turn statevector/collapse caching in `st.session_state` to keep board selections responsive, Before/After measurement panels, and a 7-tab right workspace.

---

## 3. Quantum Calculations Used

1. **Basis-State Probabilities:**
   $$P(x) = |\alpha_x|^2 = \operatorname{Re}(\alpha_x \alpha_x^*), \qquad \sum_{x=0}^{2^n-1} P(x) = 1$$
2. **Board & Ancilla Marginals:**
   $$P(q_j = b) = \sum_{x:\,x_j = b} P(x)$$
   computed vectorially over the non-zero basis subset (`probs > 1e-12`, at most $2^9 = 512$ states).
3. **Active Move Board-Pair Joint Marginal:**
   $$P(q_a = b_a, q_b = b_b) = \sum_{x:\,x_a=b_a,\,x_b=b_b} P(x)$$
   identifying overlapping-move parity collisions whenever $P(00) + P(11) > 0$.
4. **Experiment Statistics:**
   $$\hat{p}_b = \frac{N_b}{N}, \qquad |\Delta p_b| = |\hat{p}_b - p_b|, \qquad \sigma = \sqrt{\frac{p_0 p_1}{N}}$$

---

## 4. Experiment Methodology

1. Clone `engine.current_circuit` without modifying game state.
2. Compute exact theoretical ancilla marginals $(p_0, p_1)$ from `QuantumCircuitEngine.compute_statevector()`.
3. Append a 1-bit `ClassicalRegister("collapse_bit")` measuring `move[target_move.ancilla_index]` via `QuantumCircuitEngine.build_measurement_circuit()`.
4. Run `StatevectorSampler(default_shots=shots, seed=seed).run([qc_exp], shots=shots)` for `shots ∈ {100, 500, 1000, 5000}`.
5. Extract `BitArray.get_counts()`, validate `count_0 + count_1 == shots`, and return `SamplingExperimentResult` without touching `engine.state`.

---

## 5. Test Cases Added

- **`tests/test_quantum_analytics.py`:**
  - `test_probability_extraction_normalization_and_top_k`
  - `test_marginal_probabilities_and_overlapping_board_parity_correlation`
  - `test_before_and_after_collapse_comparison_consistency`
  - `test_sampling_experiment_shots_counts_statistics_and_game_isolation` (parametrized over `100, 500, 1000, 5000`)
  - `test_empty_uninitialized_and_invalid_analytics_inputs`
- **`tests/test_visualization.py`:**
  - `test_phase3_probability_and_experiment_charts_and_error_handling`

---

## 6. Known Limitations

1. **Circuit Reconstruction After Collapse:** Because `StatevectorSampler` does not support mid-circuit measurement or conditional feedforward, the post-collapse circuit is classically reconstructed from `GameEngine` assignments (`X` gates) rather than produced by in-circuit projection.
2. **Pre-Collapse Reconstruction:** `build_before_after_collapse_comparison` reconstructs the pre-measurement circuit from `GameState.moves` and `collapse_history` rather than storing live `QuantumCircuit` objects inside `TurnSnapshot`, preserving Stage 1 `models.py` immutability.
3. **Optional `pylatexenc` Dependency:** Native Qiskit MPL rendering requires `pylatexenc`; without it, `build_circuit_figure` falls back cleanly to rendering Qiskit's ASCII diagram in Matplotlib.
4. **Shell Verification Blocker in Current Environment:** In this tool environment, `run_command` fails with `exec: "j:\\Tic-Tac-Toe\\powershell": executable file not found in %PATH%`, preventing automated execution of `pytest` and `streamlit` from inside this session.
