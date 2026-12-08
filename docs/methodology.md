# Methodology

## Experimental Design

This is a comparative experimental study using Independent Tabular Q-Learning. Two independent learning agents interact in repeated two-player matrix games. We compare three exploration configurations under controlled conditions.

### Agents

- Two independent Q-Learning agents.
- Each agent maintains its own Q-table (5×2 for the matrix games used).
- Epsilon-Greedy action selection with private random number generator streams.
- Q-table initialization and updates follow the standard Q-learning update rule.

### Environments

Three repeated two-player matrix games:

1. **Prisoner's Dilemma** — Social dilemma; cooperation and defection.
2. **Stag Hunt** — Coordination game; coordinating on Stag or Hare.
3. **Hawk-Dove** — Anti-coordination game; choosing different actions.

Each game defines its own payoff matrix and reward structure. State transitions use a Memory-One representation (the previous joint action informs the current state).

### Exploration Strategies

| Strategy | Agent 1 | Agent 2 | Notes |
|----------|---------|---------|-------|
| Symmetric | 0.30 | 0.30 | Both agents use the same rate |
| Asymmetric | 0.50 | 0.10 | Role reversal also tested |
| Asymmetric (reversed) | 0.10 | 0.50 | Roles swapped |
| Decaying | 0.55 → 0.05 | 0.55 → 0.05 | Linear decay over training |

### Controlled Conditions

To make the comparison fair:

- Same payoff matrices across all exploration configurations.
- Consistent learning parameters between experiments.
- Controlled random seeds.
- Matched average exploration rate for asymmetric vs. symmetric comparisons.
- Learned policies evaluated without additional exploration (ε = 0).
- Raw and processed results stored separately.
- Results reported honestly, including limitations.

### Evaluation Metrics

- **Individual Reward:** Average reward earned by each agent.
- **Social Welfare:** Total reward of both agents.
- **Cooperation Rate:** Cooperation behavior in Prisoner's Dilemma.
- **Coordination Rate:** Mutual Stag decisions in Stag Hunt.
- **Anti-coordination Rate:** Different actions in Hawk-Dove.
- **Learning Stability:** Changes and variations in performance during training.
- **Payoff Inequality:** Difference between the rewards of the two agents.

Multiple random seeds are used and statistical results are reported to make comparisons more reliable.

## Reproducibility

All experiments are seeded. The Streamlit UI reproduces the exact seeding, epsilon schedules, metrics, and policy snapshots used in the experiment pipeline, enabling viewers to inspect individual verified runs behind the aggregate figures.
