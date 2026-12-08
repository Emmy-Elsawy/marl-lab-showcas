# The Three Games

## Prisoner's Dilemma

**Strategic Structure:** Social Dilemma  
**Main Behavior:** Cooperation vs. Defection

Two players each choose to Cooperate or Defect. The payoff structure rewards mutual cooperation but gives each player an individual incentive to defect regardless of what the other does. The dominant strategy equilibrium is mutual defection, which is Pareto-inferior to mutual cooperation.

- **Cooperation Rate:** Fraction of episodes where both agents cooperate.
- **Defection Rate:** Fraction of episodes where at least one agent defects.

## Stag Hunt

**Strategic Structure:** Coordination Game  
**Main Behavior:** Coordinating on Stag or Hare

Two hunters can choose to hunt Stag (high reward, requires both to cooperate) or Hare (lower reward, achievable alone). The game has two pure Nash equilibria: (Stag, Stag) and (Hare, Hare). Coordination is the challenge — miscoordination leads to poor outcomes.

- **Coordination Rate:** Fraction of mutual Stag decisions.
- **Hare-Hare Rate:** Fraction of mutual Hare decisions.

## Hawk-Dove

**Strategic Structure:** Anti-coordination Game  
**Main Behavior:** Choosing different actions

Two animals contest a resource. Hawk is aggressive; Dove is conciliatory. If both play Hawk, they fight and incur costs. If both play Dove, they share the resource. If one plays Hawk and the other Dove, the Hawk wins the resource. The game has no pure-strategy symmetric equilibrium that both prefer; mixed-strategy equilibrium is the reference point.

- **Anti-coordination Rate:** Fraction of episodes where agents choose different actions.
- **Hawk-Hawk Conflict Rate:** Fraction of episodes where both play Hawk.

## Payoff Matrices

Payoff matrices for each game are defined in `source/src/game_theory/payoff_matrices.py` and loaded via the `GAMES` registry. Best responses, pure Nash equilibria, and mixed Nash equilibria are computed by `source/src/game_theory/`.

## Social Welfare

Social welfare is the sum of both agents' rewards in a given episode or game state. The `welfare_calculator` module computes maximum social welfare as a reference point for comparing learned behavior against theoretical optima.
