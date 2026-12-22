# ⚛️ Quantum Tic-Tac-Toe

An interactive educational implementation of Quantum Tic-Tac-Toe using **Qiskit 2.x, Python, Streamlit, and NetworkX**.

This project explores quantum superposition, multi-qubit coupling (`H`, `X`, and `CX` gates), quantum measurement, probabilistic outcomes, and graph-based cycle detection through a playable 3×3 Tic-Tac-Toe game.

🚀 Live Demo: https://quantum-tic-tac-toe-ju7cp6a2cg5k7vn2kxjkmg.streamlit.app/

## Features

- Interactive 3×3 Quantum Tic-Tac-Toe board rendered as a connected tile grid.
- Quantum moves connecting two distinct uncollapsed cell locations.
- Qiskit 2.x circuit construction using Hadamard (`H`), Pauli-X (`X`), and controlled-X (`CX`) gates over 9 board qubits (`cell[0..8]`) and up to 9 move ancillas (`move[0..8]`).
- Exact `Statevector` probability and marginal-distribution analysis.
- NetworkX `MultiGraph` move-constraint tracking and cycle detection (including 2-cycles).
- One-shot trigger-ancilla quantum measurement using Qiskit `StatevectorSampler`.
- Deterministic classical BFS cascade for resolving remaining moves in a cyclic component without disturbing unrelated active components.
- Forced classical ninth move (without allocating a quantum ancilla) when only one uncollapsed cell remains.
- Simultaneous-win tie-breaker awarding victory to the winning line with the smallest maximum `move_id`.
- Interactive Quantum Circuit, State Probabilities, Before/After Collapse, Experiment Dashboard (`100`, `500`, `1000`, `5000` shots), Move Graph, and Game History views.
- Automated unit, quantum-math, game-engine, visualization, and Streamlit UI tests.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11+ | Main programming language (tested with Python 3.12) |
| Qiskit 2.x | Quantum circuit construction, `Statevector`, and `StatevectorSampler` |
| NumPy | Numerical calculations and reproducible seeding |
| NetworkX | Classical move-constraint graph and cycle detection |
| Streamlit | Interactive web application |
| Plotly | Interactive probability, experiment, and constraint-graph charts |
| Matplotlib | Quantum circuit diagram rendering (`output="mpl"`) |
| Pytest | Automated test suite |

## How the Game Works

### 1. Quantum Moves

Instead of placing a classical mark immediately, the active player selects two distinct uncollapsed cells ($A$ and $B$).

A dedicated `move` ancilla qubit is placed into superposition with a Hadamard gate (`H`) and coupled to the two `cell` qubits via `X` and `CX` operations (`H(anc)`, `X(A)`, `CX(anc, A)`, `CX(anc, B)`), producing the correlated two-cell state:

$$
|\psi\rangle = \frac{|0\rangle_{\text{anc}}|10\rangle_{AB} + |1\rangle_{\text{anc}}|01\rangle_{AB}}{\sqrt{2}}
$$

- Basis branch $|0\rangle_{\text{anc}}|10\rangle_{AB}$ represents placing the mark in Cell $A$.
- Basis branch $|1\rangle_{\text{anc}}|01\rangle_{AB}$ represents placing the mark in Cell $B$.

### 2. Cycle Detection

Each active quantum move is represented as an undirected edge `(cell_a, cell_b, key=move_id)` in a NetworkX `MultiGraph` whose nodes are board cells `0..8`.

After every quantum move, the engine checks the active connected component for cycles (including parallel-edge 2-cycles). This graph tracks **classical move-incidence constraints** for cycle detection; it is not a physical visualization of quantum entanglement.

### 3. Quantum Measurement

When a newly played move closes a cycle, that trigger move's ancilla qubit is measured using Qiskit's `StatevectorSampler` with `shots=1`.

The sampled bit selects the collapsed cell for the trigger move (`0` → `cell_a`, `1` → `cell_b`).

### 4. Classical BFS Cascade & Circuit Reconstruction

Once the trigger measurement fixes the trigger cell, all remaining moves in that cyclic component are resolved deterministically using Breadth-First Search (BFS) over the component so every move claims a unique cell.

This BFS cascade is an explicit classical game-resolution rule rather than a quantum measurement process. Afterward, the Qiskit circuit is reconstructed deterministically from collapsed cell states while preserving any unrelated active quantum components.

### 5. Forced Classical Move & Win Conditions

- **Forced 9th Move:** When only one uncollapsed cell remains, the active player claims it classically without creating a quantum ancilla.
- **Win & Draw Detection:** All eight standard 3-in-a-row lines are evaluated after every collapse and forced move using collapsed classical cell marks only.
- **Simultaneous-Win Tie-Breaker:** If a single collapse produces winning lines for both Player X and Player O simultaneously, the player whose winning line has the **smallest maximum `move_id`** wins (`1.0` vs `0.5`).

## Application Sections

The Streamlit application provides:

- **Interactive 3×3 Quantum Board** (with move submission, clear selection, forced 9th move, and restart controls)
- **Quantum Circuit** (Matplotlib diagram with text fallback and register summary)
- **Quantum State Probabilities** (exact squared-amplitude basis and marginal probabilities)
- **Measurement & Collapse Log** (before/after measurement view vs. deterministic BFS cascade)
- **Experiment Dashboard** (sidebar-launched multi-shot sampling on active moves without altering game state)
- **Move Graph** (NetworkX constraint graph highlighting active edges, collapsed moves, and cycles)
- **Quantum vs Classical** (explicit boundary between Qiskit simulation and classical graph/rule engine)
- **Game History** (chronological turn and collapse log)
- **Quantum Guide** (interactive educational explanations tied to the implemented gates)

## Installation

Clone the repository *(replace `YOUR_USERNAME` with your GitHub username)*:

```bash
git clone https://github.com/YOUR_USERNAME/quantum-tic-tac-toe.git
cd quantum-tic-tac-toe
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Run Tests

Run the complete test suite:

```bash
python -m pytest tests/ -v
```

Run UI tests only:

```bash
python -m pytest tests/test_app_ui.py -v
```

## Quantum Computing Concepts Demonstrated

- Qubit initialization and multi-register circuit layout (`cell` and `move` registers)
- Hadamard (`H`), Pauli-X (`X`), and controlled-X (`CX`) gates
- Quantum superposition and multi-qubit correlated states
- Exact `Statevector` simulation and Born-rule probability amplitudes
- Single-shot and multi-shot quantum measurement via `StatevectorSampler`
- Marginal probabilities and statistical sampling variation vs. theoretical distributions

## Scientific Scope and Limitations

This is an educational quantum game simulator combining Qiskit quantum-state simulation with classical graph algorithms and explicit game-resolution rules:

- Only the cycle-closing trigger move's ancilla undergoes Born-rule sampling (`shots=1`); remaining component assignments come from deterministic classical BFS.
- Post-collapse circuits are reconstructed from resulting classical assignments and active components rather than performing a full physical mid-circuit projection across all branches.
- The NetworkX Move Graph visualizes move-sharing constraints and cycles, not physical quantum entanglement.
- Experiment Mode samples an active move repeatedly without mutating live gameplay state.

## Future Improvements

- Support for additional quantum game variants.
- More advanced quantum-state visualizations.
- Comparison with alternative quantum simulation methods.
- Exportable experiment reports.
- Deployment as an interactive web application.

## Author

**JEEVAN SAI A**

Computer Science and Engineering Student

---

*An educational exploration of quantum computing through interactive game development.*
