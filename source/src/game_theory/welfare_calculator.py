"""Social-welfare calculations for two-player, two-action games."""

from .payoff_matrices import validate_game


def calculate_social_welfare(game):
    """Return combined player payoff for every action pair."""
    validate_game("game", game)

    return {
        (action1, action2): sum(game["payoffs"][i][j])
        for i, action1 in enumerate(game["player1_actions"])
        for j, action2 in enumerate(game["player2_actions"])
    }


def highest_welfare_outcomes(game):
    """Return the highest social welfare and all outcomes that achieve it."""
    welfare = calculate_social_welfare(game)
    maximum = max(welfare.values())
    outcomes = [
        actions
        for actions, value in welfare.items()
        if value == maximum
    ]

    return maximum, outcomes