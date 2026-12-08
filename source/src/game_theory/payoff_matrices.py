"""Approved payoff matrices and game validation.

Rows represent Player 1 actions; columns represent Player 2 actions.
Each cell stores (Player 1 payoff, Player 2 payoff).
"""

import math
from numbers import Real


GAMES = {
    "Prisoner's Dilemma": {
        "player1_actions": ["Cooperate", "Defect"],
        "player2_actions": ["Cooperate", "Defect"],
        "payoffs": [
            [(3, 3), (0, 5)],
            [(5, 0), (1, 1)],
        ],
    },
    "Stag Hunt": {
        "player1_actions": ["Stag", "Hare"],
        "player2_actions": ["Stag", "Hare"],
        "payoffs": [
            [(4, 4), (0, 3)],
            [(3, 0), (3, 3)],
        ],
    },
    "Hawk-Dove": {
        "player1_actions": ["Hawk", "Dove"],
        "player2_actions": ["Hawk", "Dove"],
        "payoffs": [
            [(-1, -1), (4, 0)],
            [(0, 4), (2, 2)],
        ],
    },
}


def _is_finite_payoff(value):
    """Return whether value is a finite real number, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return False

    try:
        return math.isfinite(value)
    except (OverflowError, TypeError):
        return False


def validate_game(game_name, game):
    """Validate a two-player, two-action payoff matrix.

    Raises:
        ValueError: If the game definition is missing, malformed, or contains
            invalid actions or payoffs.
    """
    if not isinstance(game_name, str) or not game_name.strip():
        raise ValueError("game_name must be a non-empty string.")

    if not isinstance(game, dict):
        raise ValueError(f"{game_name}: game definition must be a dictionary.")

    actions1 = game.get("player1_actions")
    actions2 = game.get("player2_actions")
    payoffs = game.get("payoffs")

    for player_label, actions in (
        ("Player 1", actions1),
        ("Player 2", actions2),
    ):
        if not isinstance(actions, (list, tuple)):
            raise ValueError(
                f"{game_name}: {player_label} actions must be a list or tuple."
            )
        if len(actions) != 2:
            raise ValueError(
                f"{game_name}: {player_label} must have exactly two actions."
            )
        if any(not isinstance(action, str) or not action.strip() for action in actions):
            raise ValueError(
                f"{game_name}: {player_label} action names must be non-empty strings."
            )
        if len(set(actions)) != len(actions):
            raise ValueError(
                f"{game_name}: {player_label} actions must be unique."
            )

    if not isinstance(payoffs, (list, tuple)):
        raise ValueError(f"{game_name}: payoffs must be a list or tuple.")
    if len(payoffs) != len(actions1):
        raise ValueError(
            f"{game_name}: payoff row count does not match Player 1 actions."
        )

    for row_index, row in enumerate(payoffs):
        if not isinstance(row, (list, tuple)):
            raise ValueError(
                f"{game_name}: payoff row {row_index} must be a list or tuple."
            )
        if len(row) != len(actions2):
            raise ValueError(
                f"{game_name}: payoff column count does not match Player 2 actions."
            )

        for column_index, cell in enumerate(row):
            if not isinstance(cell, (list, tuple)) or len(cell) != 2:
                raise ValueError(
                    f"{game_name}: payoff at ({row_index}, {column_index}) "
                    "must contain exactly two values."
                )
            if not all(_is_finite_payoff(value) for value in cell):
                raise ValueError(
                    f"{game_name}: payoff at ({row_index}, {column_index}) "
                    "must contain two finite real numbers."
                )

    return True


# Compatibility wrappers: nash_solver.py contains the canonical implementations.
def pure_nash_equilibria(game):
    """Return pure Nash equilibria using the canonical Nash solver."""
    from .nash_solver import calculate_pure_nash

    return calculate_pure_nash(game)


def mixed_nash_2x2(game):
    """Return the interior mixed equilibrium using the canonical solver."""
    from .nash_solver import calculate_mixed_nash_2x2

    return calculate_mixed_nash_2x2(game)


if __name__ == "__main__":
    for name, game in GAMES.items():
        validate_game(name, game)
        print(name)
        print("  Pure Nash:", pure_nash_equilibria(game))
        print("  Mixed Nash:", mixed_nash_2x2(game))