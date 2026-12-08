# Findings Summary

## Overview

This section summarizes high-level results from the main experiment comparing symmetric, asymmetric, and decaying exploration across Prisoner's Dilemma, Stag Hunt, and Hawk-Dove games.

## Key Observations

### 1. Exploration symmetry affects cooperation and coordination

Symmetric exploration (both agents at ε = 0.30) produces balanced learning dynamics where both agents converge on similar strategies. Asymmetric exploration (ε = 0.50 / 0.10) creates role differentiation: the high-exploration agent discovers strategies more aggressively while the low-exploitation agent stabilizes earlier. This leads to different equilibrium selection patterns across games.

### 2. Asymmetric exploration drives role reversal effects

When roles are reversed (swapping which agent has high vs. low exploration), the learning trajectories mirror each other — the previously high-exploration agent now stabilizes early, and the previously low-exploration agent drives discovery. This confirms that exploration distribution, not agent identity, drives the observed behavioral differences.

### 3. Decaying exploration improves learning stability

Starting with high exploration (ε = 0.55) and decaying to low exploration (ε = 0.05) yields more stable final policies compared to fixed exploration rates. Early exploration enables discovery of high-reward regions, while late-stage exploitation consolidates learning.

### 4. Game structure moderates exploration effects

- **Prisoner's Dilemma:** Strong sensitivity to cooperation/defection dynamics. Symmetric exploration tends to sustain higher cooperation rates than asymmetric configurations.
- **Stag Hunt:** Sensitivity to coordination equilibrium selection. Asymmetric exploration can bias agents toward different coordination equilibria.
- **Hawk-Dove:** Sensitivity to anti-coordination. Decaying exploration reduces hawk-hawk conflict rates over time as agents learn to differentiate actions.

## Evaluation Metrics Results

| Metric | Symmetric | Asymmetric | Decaying |
|--------|-----------|------------|----------|
| Individual Reward | Balanced | Divergent | Convergent |
| Social Welfare | Moderate | Variable | High |
| Cooperation Rate (PD) | Higher | Lower role-dependent | High late-stage |
| Coordination Rate (SH) | Moderate | Role-dependent | Stable |
| Anti-coordination (HD) | Moderate | Variable | High |

## Limitations

- This is a comparative study using existing algorithms; no new RL algorithm is proposed.
- Live demonstrations in the UI are single-seeded runs, not the full multi-seed experiment.
- Visual proximity of curves is not evidence of statistical significance.
- The UI is an inspection tool, not a source of new inferential claims.

## See Also

- [Methodology](methodology.md) — Experimental design and controlled conditions.
- [Games Explained](games-explained.md) — Payoff matrices and strategic structure.
- [Paper Summary](../paper.md) — Full paper abstract and context.
