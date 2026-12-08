# MARL Lab — Interactive Learning Environment

An interactive Streamlit application for *The Role of Exploration Symmetry in
Independent Multi-Agent Q-Learning*. It lets a viewer watch two **actual**
project Q-learning agents interact, learn, and respond to the four exploration
conditions — and replay verified runs from the Main and Pilot experiments.

## Run locally

From the repository root:

```bash
pip install -r apps/marl_lab/requirements.txt
streamlit run apps/marl_lab/streamlit_app.py
```

Or from the app directory (picks up the bundled dark theme in
`apps/marl_lab/.streamlit/config.toml`):

```bash
cd apps/marl_lab
streamlit run streamlit_app.py
```

Then open http://localhost:8501.

## What it does

| Tab | Purpose |
|---|---|
| **1 · Live Training** | Runs the real `QLearningAgent` + matrix-game environment with the project's own seeding (`_derive_agent_seeds`), epsilon schedules (`_epsilon_for_episode`), metrics (`calculate_episode_metrics`) and policy snapshots (`greedy_policy_snapshot`). The **GAME ARENA — LIVE INTERACTION** panel (`marl_lab/arena.py`) plays an animated SVG scene per round — prisoners in cells, a hawk/dove contest over a carcass, or two hunters and their prey — driven entirely by the recorded joint action, rewards, state transition and Q-cell updates (decide → reveal → outcome → learn, ~5.4 s CSS timeline per round). Step round/episode, run batches, or Play (one animated round per tick). Shows the payoff matrix, Memory-One state, per-agent ε, Q-table heatmaps (inspectable at any completed episode, with the last-updated cell highlighted), exploration-vs-exploitation flags recorded from the agents' real RNG draws, an optional factual decision explanation, and learning analytics. |
| **2 · Experiment Replay** | Loads verified artifacts: `results/analysis/main_20261201_052719/` (Main) and `results/analysis/pilot_corrected_metrics_20261201/` (Pilot, falling back to `pilot_20261129_233842`). Round-level replay stream-filters the selected run out of `results/raw/main_batch_20261201_052719_raw_csvs.zip` (or the LFS pilot CSV). Main also exposes the ε=0 evaluation log, final episode-500 `.npy` Q-tables (labelled as final-only), and greedy policy snapshots (decisions only). |
| **3 · Comparison Lab** | Side-by-side condition summaries with seed-level CIs, per-seed welfare, and all four planned ε schedules — making the asymmetric_a ↔ asymmetric_b role reversal visible. |
| **4 · Game Theory** | Strategic class, action meanings, payoff matrix, best responses, pure/mixed Nash equilibria and maximum social welfare computed by `src/game_theory/`. Stage-game equilibria are reference points, not convergence targets. |

## Data-integrity rules implemented

- MAIN EXPERIMENT, PILOT EXPERIMENT and LIVE DEMONSTRATION are labelled
  separately and never pooled.
- Round-level replay shows only recorded rows — no interpolation.
- Q-tables are shown for live runs (recorded every episode) and, for Main
  replay, only as **final episode-500** `.npy` artifacts; intermediate
  Q-tables are stated as unavailable.
- Policy snapshots display recorded greedy decisions only.
- Pilot lacks snapshots/evaluation/Q-tables; the UI says so explicitly.

## Tests

```bash
python -m pytest apps/marl_lab/tests -q   # app tests (includes one real-data scan ~20 s)
python -m pytest tests -q               # existing research test suite
```

## Structure

```
apps/marl_lab/
  streamlit_app.py      # UI entry point
  marl_lab/
    config.py           # official config access + game/condition metadata
    engine.py           # LiveRun: real agents/env, step-wise, RNG-recorded ε flags
    replay.py           # verified artifact loaders (episode metrics, round scans, Q-tables)
    charts.py           # Plotly figure builders (no Streamlit dependency)
    gameinfo.py         # game-theory panel via src.game_theory
  tests/                # pytest suite for engine, replay, charts
  .streamlit/config.toml
  requirements.txt
  DEPLOYMENT.md
  RESEARCH_INTEGRATION_NOTE.md
```
