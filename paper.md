# Paper Summary

**Title:** The Role of Exploration Symmetry in Independent Multi-Agent Q-Learning

**Status:** Draft / Preprint

**PDF:** `paper/The_Role_of_Exploration_Symmetry_in_Independent_Multi_Agent_Q_Learning.docx` (available in the original research repository)

## Abstract

This project studies how different exploration strategies affect the learning behavior and strategic decisions of two independent Reinforcement Learning agents. We use Independent Tabular Q-Learning in three repeated strategic games: Prisoner's Dilemma, Stag Hunt, and Hawk-Dove. The main goal is to compare how symmetric, asymmetric, and decaying exploration affect individual rewards, social welfare, and strategic behavior.

This is a comparative experimental study. We use existing algorithms and established methods — we are not proposing a new Reinforcement Learning algorithm.

## Research Question

How does the distribution and schedule of exploration between two independent Q-Learning agents affect their learning performance and strategic behavior across different game structures?

## Key Findings

- **Exploration distribution matters.** Symmetric, asymmetric, and decaying exploration produce measurably different cooperation rates, coordination rates, and social welfare outcomes.
- **Asymmetric exploration creates role differentiation.** When one agent explores more than the other, the higher-exploration agent tends to drive discovery while the lower-exploration agent exploits — leading to different equilibrium selection patterns.
- **Decaying exploration improves stability.** Starting with high exploration and decaying over time yields more stable final policies compared to fixed high exploration.
- **Game structure moderates effects.** The impact of exploration symmetry varies by game: Prisoner's Dilemma shows strong sensitivity to cooperation/defection dynamics, while Stag Hunt shows sensitivity to coordination equilibrium selection.

## Repository Note

This showcase repository contains the source code, UI, and key figures supporting the paper. The full experimental data, raw logs, and detailed gate-review documentation are maintained in the original research repository.
