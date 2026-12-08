# MARL Lab — Game-Theoretic Multi-Agent Reinforcement Learning

**The Role of Exploration Symmetry in Independent Multi-Agent Q-Learning**

An interactive research project studying how different exploration strategies affect two independent Q-learning agents across three classic game-theoretic environments: Prisoner's Dilemma, Stag Hunt, and Hawk-Dove.

## What this repo contains

- **Source code** — clean, modular Python implementation of independent tabular Q-learning agents, matrix-game environments, exploration schedules, experiment runner, metrics, and game-theory analysis tools (`source/src/`).
- **Interactive UI** — a Streamlit dashboard (`MARL Lab`) where you can watch two real Q-learning agents learn round-by-round, inspect Q-table heatmaps, replay verified experiment runs, and explore game-theory reference panels (`source/apps/marl_lab/`).
- **Experiment results** — key aggregate figures from the main experiment (`results/figures/`).
- **UI screenshots** — preview images of the Streamlit interface (`ui/`).
- **Documentation** — methodology, game explanations, and findings summary (`docs/`).

## Quick start

### Run the Streamlit UI locally

```bash
# Clone the repository
git clone https://github.com/Emmy-Elsawy/marl-lab-showcas.git
cd marl-lab-showcase

# Create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Launch the app
streamlit run source/apps/marl_lab/streamlit_app.py
```

Then open http://localhost:8501.

### Run the test suite

```bash
pytest source/apps/marl_lab/tests -q
pytest source/src/ -q
```

## Project overview

### Research question

How does the distribution and schedule of exploration between two independent Q-learning agents affect their learning performance and strategic behavior across different game structures?

### The three games

| Game | Strategic Structure | Main Behavior |
|------|---------------------|---------------|
| Prisoner's Dilemma | Social Dilemma | Cooperation vs. Defection |
| Stag Hunt | Coordination Game | Coordinating on Stag or Hare |
| Hawk-Dove | Anti-coordination Game | Choosing different actions |

### Exploration strategies compared

| Strategy | Description | Settings |
|----------|-------------|----------|
| Symmetric | Both agents use the same exploration rate | Agent 1: 0.30, Agent 2: 0.30 |
| Asymmetric | Agents use different rates, same average | Agent 1: 0.50, Agent 2: 0.10 (and role reversal) |
| Decaying | Both agents start high and decay over time | Start: 0.55 → End: 0.05 |

### Evaluation metrics

- Individual Reward
- Social Welfare
- Cooperation Rate (Prisoner's Dilemma)
- Coordination Rate (Stag Hunt)
- Anti-coordination Rate (Hawk-Dove)
- Learning Stability
- Payoff Inequality

## UI Preview

| Tab | Screenshot |
|-----|------------|
| Live Training | ![Live Training](ui/live-training.png) |
| Experiment Replay | ![Experiment Replay](ui/experiment-replay.png) |
| Comparison Lab | ![Comparison Lab](ui/comparison-lab.png) |
| Game Theory | ![Game Theory](ui/game-theory.png) |

## Deploy the UI

See [demo.md](demo.md) for instructions on deploying MARL Lab to Streamlit Community Cloud (free, supports private repositories).

## Repository structure

```
marl-lab-showcase/
├── README.md
├── demo.md
├── paper.md
├── LICENSE
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── ui/                          # UI screenshots
├── results/figures/             # Key experiment figures
├── docs/
│   ├── methodology.md
│   ├── games-explained.md
│   └── findings.md
├── source/
│   ├── src/                     # Core source code
│   │   ├── agents/
│   │   ├── environments/
│   │   ├── experiments/
│   │   ├── exploration/
│   │   ├── game_theory/
│   │   └── training/
│   ├── apps/marl_lab/           # Streamlit UI
│   └── configs/                 # Game & experiment configs
└── .github/workflows/ci.yml     # CI: tests on push
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

## Citation

If you use this project in your research, please cite:

```
@misc{marl-lab-showcase,
  author = Abdelrahman M. El-Essawi [0009-0008-3183-5103], Emmy El-Sawy [0009-0002-3435-3093],
  title = {MARL Lab: Game-Theoretic Multi-Agent Reinforcement Learning},
  year = {2026},
  url = {https://github.com/<your-username>/marl-lab-showcase}
}
```
