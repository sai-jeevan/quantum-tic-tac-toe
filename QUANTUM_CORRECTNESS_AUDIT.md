# Phase 2: Quantum Mathematical Correctness Audit — Quantum Tic-Tac-Toe

**Project:** `j:\Tic-Tac-Toe`  
**Audit Scope:** `qttt/quantum_engine.py`, `qttt/graph_engine.py`, `qttt/game_engine.py`, `qttt/models.py`, and `tests/`  
**Audit Date:** 2026-12-22

---

## 1. Executive Summary

The quantum simulation in `qttt/quantum_engine.py` uses **9 board qubits** (`cell[0..8]`) and **up to 9 move ancilla qubits** (`move[0..8]`) with `H`, `X`, and `CX` gates, evaluated with Qiskit 2.x `StatevectorSampler` (`shots=1`).

- **Single-move circuit:** **Mathematically exact**. Produces the intended Bell-like entangled state $\frac{1}{\sqrt{2}}\big(|0\rangle_a|10\rangle_{AB} + |1\rangle_a|01\rangle_{AB}\big)$ with unit norm, zero relative phase error, and exact 50/50 branch probabilities.
- **Overlapping moves & cycles:** **Mathematically sound as an $\mathbb{F}_2$-parity circuit**, with unit norm, commutativity across move order, and exact tensor-product independence across disconnected components. However, because each active move uses an independent `H(ancilla)`, the unconstrained quantum circuit allows cell-collision states when multiple moves share a cell (for a 3-cycle, only $2/8 = 25\%$ of computational basis states satisfy one-mark-per-cell occupancy).
- **Measurement & Collapse:** `StatevectorSampler(..., shots=1)` performs an unbiased quantum coin flip on **only** the cycle-closing trigger ancilla (`0 -> cell_a`, `1 -> cell_b`), and **classical BFS cascade** (`EntanglementGraphEngine`) deterministically resolves the remaining spanning tree under the game rule of one mark per cell.
- **Overall Scientific Verdict:** **`Educational approximation`** (specifically: the single-move circuit, multi-move $\mathbb{F}_2$ parity algebra, and trigger-ancilla Born sampling are **mathematically correct under the stated single-ancilla + classical-BFS-cascade assumptions**, while multi-move cycle collapse relies on imposed classical graph constraints rather than projective measurement onto a collision-free multi-qubit wavefunction).

---

## 2. Existing Quantum Architecture

1. **Qubit Registers (`QuantumCircuitEngine.build_circuit`)**:
   - `cell = QuantumRegister(9, "cell")`: qubits `0..8` corresponding to board cells `0..8`.
   - `move = QuantumRegister(num_ancillas, "move")`: dynamic size `0..9` (`ancilla_index` `0..8`), strictly excluding forced classical 9th moves (`is_classical_forced=True`, `ancilla_index=None`).
   - Total register footprint: $9 \le n \le 18$ qubits ($2^{18} = 262{,}144$ complex amplitudes).
2. **State Preparation Split**:
   - **Collapsed cells & moves:** Initialized classically via `X` on `cell[idx]` (setting $|1\rangle$) and `X` on `move[anc]` when `collapsed_cell == cell_b`, separated by `qc.barrier()`.
   - **Active quantum moves:** Each uncollapsed move appends `H(anc)`, `X(cell[a])`, `CX(anc, cell[a])`, `CX(anc, cell[b])`.
3. **Measurement (`build_measurement_circuit`, `measure_trigger_move`)**:
   - Clones the unmeasured circuit, attaches a 1-bit `ClassicalRegister(1, "collapse_bit")`, and appends a single terminal `measure(move[trigger.ancilla_index], collapse_bit[0])`.
   - Executes `StatevectorSampler(default_shots=1, seed=...).run([qc_meas], shots=1)` and extracts `pub_result.data.collapse_bit.get_bitstrings()[0]`.
4. **Classical Graph Engine (`EntanglementGraphEngine`)**:
   - Maintains an undirected `networkx.MultiGraph` explicitly documented as classical move-incidence constraints (not physical quantum entanglement).

---

## 3. Mathematical Derivation of the Single-Move Circuit

Consider an active move on empty distinct cells $A$ and $B$ using ancilla $a$. Starting from $|0\rangle_a |00\rangle_{AB}$ (all other board/ancilla qubits factorize cleanly in $|0\rangle$):

1. **Initial State:**
   $$|\psi_0\rangle = |0\rangle_a |00\rangle_{AB}$$
2. **Hadamard on ancilla ($H_a$):**
   $$|\psi_1\rangle = (H_a \otimes I_{AB})|\psi_0\rangle = \frac{1}{\sqrt{2}}\big(|0\rangle_a + |1\rangle_a\big)|00\rangle_{AB}$$
3. **Pauli-X on first target cell ($X_A$):**
   $$|\psi_2\rangle = (I_a \otimes X_A \otimes I_B)|\psi_1\rangle = \frac{1}{\sqrt{2}}|0\rangle_a|10\rangle_{AB} + \frac{1}{\sqrt{2}}|1\rangle_a|10\rangle_{AB}$$
   *(Note: Pauli-$X$ is mathematically indispensable here because $\{H, CX\}$ acting on $|0\dots 0\rangle$ always keeps nonzero amplitude on $|0\dots 0\rangle$, whereas the target state requires zero $|00\rangle_{AB}$ amplitude.)*
4. **First CNOT ($\text{CNOT}_{a \to A}$):**
   $$|\psi_3\rangle = \frac{1}{\sqrt{2}}|0\rangle_a|10\rangle_{AB} + \frac{1}{\sqrt{2}}|1\rangle_a|00\rangle_{AB}$$
5. **Second CNOT ($\text{CNOT}_{a \to B}$):**
   $$|\psi_4\rangle = \frac{1}{\sqrt{2}}\Big(|0\rangle_a|10\rangle_{AB} + |1\rangle_a|01\rangle_{AB}\Big)$$

**Checks:**
- **Norm:** $\left|\frac{1}{\sqrt{2}}\right|^2 + \left|\frac{1}{\sqrt{2}}\right|^2 = 1$.
- **Relative phase:** Both coefficients are $+1/\sqrt{2} \in \mathbb{R}_{>0}$ ($\Delta\phi = 0$).
- **Probabilities:** $P(a=0, q_A=1, q_B=0) = 0.5$, $P(a=1, q_A=0, q_B=1) = 0.5$, $P(q_A=q_B) = 0$.
- **Qubit ordering:** In Qiskit's little-endian convention for `QuantumCircuit(board_reg, anc_reg)`, `board[A]` is bit $A$, `board[B]` is bit $B$, and `anc[0]` is bit $9$, matching indices $2^A$ and $2^9 + 2^B$ exactly.

---

## 4. Statevector Analysis of Overlapping Moves

In general, move $k$ on $(A_k, B_k)$ acts on any board computational basis vector $|x\rangle$ as:
$$U_k |0\rangle_{a_k}|x\rangle_{\text{board}} = \frac{1}{\sqrt{2}}\Big(|0\rangle_{a_k}|x \oplus e_{A_k}\rangle_{\text{board}} + |1\rangle_{a_k}|x \oplus e_{B_k}\rangle_{\text{board}}\Big)$$
Because all board-register actions are classical bit-flips in the $Z$-basis, $U_k$ actions commute across distinct ancillas — move ordering produces **zero phase kickback or order bias**.

### Case A: Two Moves Sharing Cell 1 — Move 1 `(0, 1)`, Move 2 `(1, 2)`
$$|\Psi_{12}\rangle = \frac{1}{2}\Big(|00\rangle_{a_1 a_0}|011\rangle_{q_2 q_1 q_0} + |10\rangle_{a_1 a_0}|101\rangle_{q_2 q_1 q_0} + |01\rangle_{a_1 a_0}|000\rangle_{q_2 q_1 q_0} + |11\rangle_{a_1 a_0}|110\rangle_{q_2 q_1 q_0}\Big)$$
- Normalization: $4 \times (1/2)^2 = 1$.
- Note $|01\rangle_{a_1 a_0}|000\rangle_{q_2 q_1 q_0}$: when both moves select cell `1` ($a_0=1, a_1=0$), `q_1` flips twice ($0 \oplus 1 \oplus 1 = 0$), encoding mod-2 occupancy parity $q_1 = \text{NOT}(a_0 \oplus a_1)$.
- Board marginals: $P(q_0=1) = P(q_1=1) = P(q_2=1) = 0.5$. Ancilla marginals: $P(a_1 a_0) = 0.25$ for each pair.

### Case B: Three-Move Cycle — Move 1 `(0, 1)`, Move 2 `(1, 2)`, Move 3 `(2, 0)`
Board bits satisfy the exact $\mathbb{F}_2$ affine system:
$$q_0 = \bar{a}_0 \oplus a_2, \qquad q_1 = a_0 \oplus \bar{a}_1, \qquad q_2 = a_1 \oplus \bar{a}_2$$
All $2^3 = 8$ computational basis kets have exact amplitude $+1/\sqrt{8}$ (norm squared $= 8 \cdot \frac{1}{8} = 1$):

| $(a_2, a_1, a_0)$ | $(q_2, q_1, q_0)$ | Amplitude | Physical Game Meaning |
|---|---|---|---|
| `(0, 0, 0)` | `(1, 1, 1)` | $+1/\sqrt{8}$ | Valid orientation A: $m_1\to 0, m_2\to 1, m_3\to 2$ |
| `(0, 0, 1)` | `(1, 0, 0)` | $+1/\sqrt{8}$ | Collision at cell 1 ($m_1, m_2$) |
| `(0, 1, 0)` | `(0, 0, 1)` | $+1/\sqrt{8}$ | Collision at cell 2 ($m_2, m_3$) |
| `(0, 1, 1)` | `(0, 1, 0)` | $+1/\sqrt{8}$ | Collision at cell 2 ($m_2, m_3$) |
| `(1, 0, 0)` | `(0, 1, 0)` | $+1/\sqrt{8}$ | Collision at cell 0 ($m_1, m_3$) |
| `(1, 0, 1)` | `(0, 0, 1)` | $+1/\sqrt{8}$ | Collision at cell 1 ($m_1, m_2$) |
| `(1, 1, 0)` | `(1, 0, 0)` | $+1/\sqrt{8}$ | Collision at cell 0 ($m_1, m_3$) |
| `(1, 1, 1)` | `(1, 1, 1)` | $+1/\sqrt{8}$ | Valid orientation B: $m_1\to 1, m_2\to 2, m_3\to 0$ |

- **Parity conservation:** Summing mod 2 gives $q_0 \oplus q_1 \oplus q_2 = 1$ identically across all 8 states; even-parity board states (`000, 011, 101, 110`) have probability $0$, while odd-parity states (`111, 100, 010, 001`) each occur with probability $2/8 = 0.25$.
- **Collision analysis:** Only $2/8 = 25\%$ of joint states represent valid 1-to-1 cycle matchings (`|111⟩`), confirming why measuring all three ancillas simultaneously would collide $75\%$ of the time.

### Case C: Disconnected Components
For disjoint cell sets $V_A \cap V_B = \emptyset$ and distinct ancilla subsets, $U = U_A \otimes U_B$, so $|\Psi\rangle = |\Psi_A\rangle \otimes |\Psi_B\rangle$ and $P(x_A, x_B) = P(x_A)P(x_B)$ identically (verified analytically in `test_disconnected_components_factorize_as_exact_tensor_product`).

---

## 5. Measurement Analysis (`StatevectorSampler`)

- **Measured qubit:** `build_measurement_circuit` measures **only** `move[trigger_move.ancilla_index]` into `ClassicalRegister(1, "collapse_bit")`.
- **Classical-bit interpretation & mapping:** Because `collapse_bit` is 1 bit wide, `get_bitstrings()[0]` is `"0"` or `"1"` with zero multi-bit endianness ambiguity; `0 -> trigger_move.cell_a`, `1 -> trigger_move.cell_b`.
- **Statevector agreement:** Tracing out all other qubits leaves $\rho_{a_{\text{trigger}}} = \frac{1}{2}|0\rangle\langle 0| + \frac{1}{2}|1\rangle\langle 1|$, so the Born probability of `0` and `1` is `0.5` each.
- **Fixed-seed reproducibility:** Passing `seed` into `StatevectorSampler(default_shots=1, seed=effective_seed)` guarantees deterministic repeatable outcomes; `GameEngine._next_collapse_seed()` derives independent child seeds via `np.random.default_rng(sampler_seed)` so consecutive collapses in a seeded game do not reuse identical RNG streams.
- **Qiskit 2.x Compatibility Issues Identified:**
  1. `qiskit.primitives.StatevectorSampler` (`BaseSamplerV2`) rejects mid-circuit `measure`, `reset`, and `if_else` dynamic control flow because it constructs a global pure statevector prior to sampling. The implementation correctly avoids all mid-circuit measurements (enforced by `_assert_no_measurements`) and rebuilds a static circuit after collapse.
  2. `circuit.draw(output="mpl")` requires optional `pylatexenc`; `visualization.py` safely falls back to an ASCII-in-Matplotlib figure if absent.

---

## 6. Partial-Collapse Analysis

When move $m_{\text{trigger}}$ closes a cycle in `EntanglementGraphEngine`:
1. **Quantum step (stochastic):** `StatevectorSampler(..., shots=1)` measures $a_{\text{trigger}}$, sampling `cell_a` or `cell_b` with probability $1/2$.
2. **Classical step (deterministic):** Removing $e_{\text{trigger}}$ from the unicyclic connected component $C_{\text{comp}}$ yields a spanning tree $T = C_{\text{comp}} \setminus \{e_{\text{trigger}}\}$ rooted at `trigger_cell`. Deterministic BFS assigns every edge in the cycle and attached tree branches away from the root to unique cells.
3. **Component isolation:** Edges and cells outside $C_{\text{comp}}$ are untouched in `EntanglementGraphEngine`, `GameState`, and `QuantumCircuitEngine.build_circuit()`, keeping unrelated active components' reduced statevectors invariant.

**Is the cascade physically justified by the circuit or an imposed classical rule?**
It is an **imposed classical game rule**. In the unconstrained `H + X + CX` circuit, measuring $a_{\text{trigger}} = 0$ does **not** project the remaining ancillas in $C_{\text{comp}}$ onto the single collision-free BFS branch — rather, the remaining active ancillas in the circuit remain in equal superposition $\frac{1}{\sqrt{2^{L-1}}}\sum |a_{\neq \text{trigger}}\rangle$ until classical BFS assigns them and `build_circuit()` freezes their post-collapse basis states via `X` gates.

---

## 7. Physical Correctness Assessment

- **Faithful quantum behavior:**
  - Single-move anti-correlated superposition and entanglement between move ancilla and two board qubits.
  - Genuine Born-rule single-shot quantum sampling of the cycle-closing trigger ancilla via Qiskit `StatevectorSampler`.
  - Exact tensor-product factorization across disconnected components and zero spurious correlations.
  - Explicit separation in code, data structures (`CollapseEvent`), and UI between stochastic quantum measurement and deterministic classical BFS propagation.
- **Approximations / Abstractions:**
  - Mutual-exclusion ("one mark per cell") is enforced **classically** via `EntanglementGraphEngine` + BFS cascade + post-collapse `X`-gate circuit reconstruction rather than via multi-qubit projective post-selection, multi-controlled/GHZ cycle-entangling gates, or a constrained $W$/Dicke subspace encoding.
  - Rebuilding the circuit after collapse with `X` gates models classical memory of past measurement outcomes because `StatevectorSampler` does not support mid-circuit measurement and classical feedforward.

---

## 8. Bugs Discovered

- **No mathematical or logical bugs discovered** in `qttt/quantum_engine.py`, `qttt/graph_engine.py`, `qttt/game_engine.py`, or `qttt/models.py`.
- All gate placements, CNOT directions, Qiskit little-endian index mappings, single-bit register decoding, statevector norms, and partial-collapse isolations are mathematically consistent.

---

## 9. Corrections Made

- **Core modules (`models.py`, `graph_engine.py`, `quantum_engine.py`, `game_engine.py`):** **No code modifications required.**
- **Additional analytical tests added to [test_quantum_engine.py](file:///j:/Tic-Tac-Toe/tests/test_quantum_engine.py):**
  1. `test_analytical_single_move_amplitudes_phase_and_normalization` — Closed-form verification of exact complex amplitudes $+1/\sqrt{2}$ at indices $2^A$ and $2^9 + 2^B$, zero phase leakage, and $\|\psi\|^2 = 1$.
  2. `test_analytical_three_cycle_parity_marginals_and_order_invariance` — Closed-form $\mathbb{F}_2$ parity proof ($q_0 \oplus q_1 \oplus q_2 = 1$), exact odd/even board probability split (`0.25` vs `0.0`), unbiased 50/50 ancilla marginals, and full statevector order invariance under `[m3, m1, m2]`.
  3. `test_disconnected_components_factorize_as_exact_tensor_product` — Proves $P(x_A, x_B) = P(x_A)P(x_B)$ across independent components.
  4. `test_partial_collapse_leaves_unrelated_component_reduced_state_invariant` — Confirms collapsing `{0, 1, 2}` leaves an unrelated component `{6, 8}`'s reduced statevector invariant.
  5. `test_sampler_empirical_distribution_consistent_with_statevector_born_rule` — Verifies 40 fixed-seed `shots=1` `StatevectorSampler` draws against the analytical Born probability `0.5` and `0 -> cell_a`, `1 -> cell_b` mapping.

---

## 10. Additional Tests and Exact Execution Results

- **Attempted command:** `python -m pytest tests/ -v`
- **Status:** **Could not execute in this tool environment**
- **Observed error:**
  ```text
  Command failed to run: exec: "j:\\Tic-Tac-Toe\\powershell": executable file not found in %PATH%.
  ```
- Because the shell runner in this session could not spawn `powershell`, `0` tests were executed here (no observed pass/fail counts can be reported for the post-audit suite until you execute `python -m pytest tests/ -v` locally; there are now **49** test cases defined across `tests/`, including the **5** newly added analytical quantum tests in `tests/test_quantum_engine.py`).

---

## 11. Known Limitations

1. **Unconstrained Circuit Subspace:** Overlapping moves accumulate mod-2 XOR parity on shared board qubits rather than projecting onto the $\le 1$-mark-per-cell Hamming-weight subspace, allowing collision states with nonzero amplitude in the raw multi-move circuit (e.g., $75\%$ of states in a 3-cycle).
2. **Post-Collapse Circuit Reconstruction:** Required because Qiskit 2.x `StatevectorSampler` prohibits mid-circuit measurements and dynamic `if_test` control flow.
3. **Classical BFS Cascade Coupling:** Only the trigger move is measured quantum mechanically; remaining cyclic component moves are fixed by classical graph constraints.
4. **Max Qubit Footprint:** Up to $9 + 9 = 18$ qubits ($2^{18}$ amplitudes), fast locally in `StatevectorSampler`, though not generalizable to arbitrary $N \times N$ boards without classical/tensor truncation.

---

## 12. Final Verdict

**Verdict: `Educational approximation`** *(with single-move amplitudes, $\mathbb{F}_2$ parity algebra, and trigger-ancilla 1-shot sampling **Correct under stated assumptions**)*

- The single-move circuit, overlapping-move statevector algebra, Qiskit 2.x `StatevectorSampler` single-shot measurement, and post-collapse component isolation are mathematically exact for the implemented circuit model.
- As a physical model of multi-move Quantum Tic-Tac-Toe, it is a scientifically honest **educational approximation**: quantum superposition and Born-rule measurement drive the trigger decision on cycle closure, while classical graph cascade (`EntanglementGraphEngine`) enforces the non-collision rule across remaining component edges — and the codebase accurately documents that boundary without misrepresenting the graph as physical quantum entanglement.
