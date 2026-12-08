"""Game-theory reference panel data, computed from src.game_theory."""
from __future__ import annotations

from typing import Any

from src.game_theory.best_response import calculate_best_responses
from src.game_theory.nash_solver import calculate_mixed_nash_2x2, calculate_pure_nash
from src.game_theory.payoff_matrices import GAMES as PAYOFF_GAMES, validate_game
from src.game_theory.welfare_calculator import (
    calculate_social_welfare,
    highest_welfare_outcomes,
)

from .config import GAMES


def game_theory_summary(game_key: str) -> dict[str, Any]:
    """Equilibrium/welfare summary for a canonical game key."""
    matrix_key = GAMES[game_key]["matrix_key"]
    game = PAYOFF_GAMES[matrix_key]
    validate_game(matrix_key, game)

    br1, br2 = calculate_best_responses(game)
    pure = calculate_pure_nash(game)
    mixed = calculate_mixed_nash_2x2(game)
    welfare = calculate_social_welfare(game)
    max_welfare, best_outcomes = highest_welfare_outcomes(game)

    return {
        "matrix_key": matrix_key,
        "classification": GAMES[game_key]["classification"],
        "player1_actions": game["player1_actions"],
        "player2_actions": game["player2_actions"],
        "payoffs": game["payoffs"],
        "best_responses_p1": br1,
        "best_responses_p2": br2,
        "pure_nash": pure,
        "mixed_nash": mixed,
        "max_social_welfare": max_welfare,
        "max_welfare_outcomes": best_outcomes,
    }
