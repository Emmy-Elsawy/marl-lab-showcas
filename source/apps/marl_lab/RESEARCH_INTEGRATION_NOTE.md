# Research Integration Note — MARL Lab

## What the interface demonstrates

MARL Lab is an **interactive demonstration and inspection tool**, not a new
algorithm and not a new experiment. It shows, live, how two independent
tabular Q-learning agents (5×2 Q-tables, Memory-One state representation)
learn inside the project's three repeated matrix games under the four
epsilon schedules studied in the paper (symmetric 0.30/0.30, asymmetric
0.50/0.10, role-reversed 0.10/0.50, linear decay 0.55→0.05).

It also replays the verified Main Experiment (`main_20261201_052719`) and
Pilot artifacts documented in `docs/PAPER_EVIDENCE_BANK.md`, keeping the
datasets strictly separated and labelled.

## Existing project components it reuses

- `src.agents.q_learning_agent.QLearningAgent` — the real agents, including
  their private `numpy.random.Generator` streams.
- `src.environments.*` — `BaseMatrixGame` and the three game subclasses.
- `src.experiments.experiment_runner` — `_derive_agent_seeds`,
  `_seed_random_generators`, `_epsilon_for_episode` (official epsilon
  schedules).
- `src.training.train_episode` semantics — the live engine steps rounds
  with the identical action/update order; verified bit-for-bit against
  `train_episode` in tests.
- `src.experiments.metrics.calculate_episode_metrics`,
  `src.training.policy_snapshots.greedy_policy_snapshot` /
  `snapshots_to_policy_change_frequency`.
- `src.game_theory.*` — payoff matrices, best responses, Nash solvers,
  welfare calculator for the reference panel.
- Verified artifacts under `results/analysis/`, `results/raw/`,
  `results/q_tables/` (paths per `docs/PAPER_EVIDENCE_BANK.md`).

The only addition is `RecordingRNG`, a transparent wrapper around each
agent's RNG that records the exploration draw `choose_action` already
performs — the explore/exploit flag comes from the real selection process,
not from inference.

## How it visualizes the learning process

- Per-round game environment: Memory-One state, joint action, payoffs,
  social welfare.
- Per-agent panels: current ε, greedy policy, live-updating Q-table heatmaps
  (inspectable at any completed episode for live runs), and
  exploration/exploitation labels.
- Episode analytics: rewards, welfare, game-specific behaviour rates,
  reward variability, ε schedules, and policy-change frequency.
- Replay mode: actual logged round records, ε=0 evaluation episodes, final
  Q-tables, and greedy policy snapshots — each labelled with its provenance
  and availability limits.

## What it can and cannot establish scientifically

**Can:**
- Make the mechanism of independent Q-learning tangible (Q-updates,
  Memory-One state chaining, ε-greedy exploration vs. exploitation).
- Let readers inspect individual verified runs behind the aggregate figures.
- Support reproducibility: live demonstrations are seeded exactly like
  experiment runs.

**Cannot:**
- It is *not* a new learning algorithm, training protocol, or statistical
  analysis. Live demonstrations are single seeded runs, not the 240-run
  experiment, and are explicitly labelled as such.
- It does not perform or display hypothesis tests; the paper's inferential
  claims still rest on the documented analyses (and their noted gaps).
- Visual proximity of curves is not evidence of significance.

## Suitability for the paper

Appropriate as a **supplementary demonstration / reproducibility tool**
(e.g., a companion repository link or a screenshot figure showing the
interface), provided it is described as an inspection tool built on the
existing pipeline. It is **not** suitable as a paper figure purporting to
present new results, and it should not be cited as an algorithmic
contribution.
