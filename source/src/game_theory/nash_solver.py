"""Canonical pure and mixed Nash equilibrium calculations."""

from math import isfinite
from numbers import Real

from .best_response import calculate_best_responses
from .payoff_matrices import validate_game


def _normalized_payoffs(game):
    """Scale payoffs by their largest absolute value to avoid overflow."""
    payoffs = game["payoffs"]
    scale = max(abs(value) for row in payoffs for outcome in row for value in outcome)

    if scale == 0:
        return payoffs, 0

    normalized = [
        [tuple(value / scale for value in outcome) for outcome in row]
        for row in payoffs
    ]
    return normalized, scale


def calculate_pure_nash(game):
    """Return pure Nash equilibria as (Player 1 action, Player 2 action) pairs."""
    validate_game("game", game)

    actions1 = game["player1_actions"]
    actions2 = game["player2_actions"]
    player1_responses, player2_responses = calculate_best_responses(game)

    equilibria = []

    for action1 in actions1:
        for action2 in actions2:
            if (
                action1 in player1_responses[action2]
                and action2 in player2_responses[action1]
            ):
                equilibria.append((action1, action2))

    return equilibria


def calculate_mixed_nash_2x2(game):
    """Return the interior mixed equilibrium, or None if there is none.

    Payoffs are normalized before solving so finite values near the floating-
    point limit cannot overflow while calculating the probability ratios.
    """
    validate_game("game", game)
    payoffs, scale = _normalized_payoffs(game)

    if scale == 0:
        return None

    # Player 1's payoffs
    a11 = payoffs[0][0][0]
    a12 = payoffs[0][1][0]
    a21 = payoffs[1][0][0]
    a22 = payoffs[1][1][0]

    # Player 2's payoffs
    b11 = payoffs[0][0][1]
    b12 = payoffs[0][1][1]
    b21 = payoffs[1][0][1]
    b22 = payoffs[1][1][1]

    denominator_p1 = b11 - b12 - b21 + b22
    denominator_p2 = a11 - a12 - a21 + a22

    if denominator_p1 == 0 or denominator_p2 == 0:
        return None

    # Probability each player chooses their first listed action.
    p = (b22 - b21) / denominator_p1
    q = (a22 - a12) / denominator_p2

    if not (isfinite(p) and isfinite(q) and 0 < p < 1 and 0 < q < 1):
        return None

    actions1 = game["player1_actions"]
    actions2 = game["player2_actions"]

    return {
        "player1": {
            actions1[0]: p,
            actions1[1]: 1 - p,
        },
        "player2": {
            actions2[0]: q,
            actions2[1]: 1 - q,
        },
    }


def verify_mixed_nash_2x2(game, equilibrium, tolerance=1e-9):
    """Check valid mixed strategies using relative payoff-indifference tolerance.

    The tolerance for payoff indifference is relative to the largest absolute
    payoff in the game, making verification stable for very large or small
    finite payoff values.
    """
    validate_game("game", game)

    try:
        valid_tolerance = (
            not isinstance(tolerance, bool)
            and isinstance(tolerance, Real)
            and isfinite(tolerance)
            and tolerance >= 0
        )
    except (OverflowError, TypeError):
        valid_tolerance = False

    if not valid_tolerance:
        raise ValueError("tolerance must be a finite, non-negative number")

    if not isinstance(equilibrium, dict):
        return False

    actions1 = game["player1_actions"]
    actions2 = game["player2_actions"]

    distribution1 = equilibrium.get("player1")
    distribution2 = equilibrium.get("player2")

    def valid_distribution(distribution, actions):
        if not isinstance(distribution, dict):
            return False
        if set(distribution) != set(actions):
            return False

        probabilities = [distribution[action] for action in actions]

        for probability in probabilities:
            if (
                isinstance(probability, bool)
                or not isinstance(probability, Real)
                or not isfinite(probability)
                or not 0 <= probability <= 1
            ):
                return False

        return abs(sum(probabilities) - 1) <= tolerance

    if not valid_distribution(distribution1, actions1):
        return False
    if not valid_distribution(distribution2, actions2):
        return False

    payoffs, scale = _normalized_payoffs(game)
    if scale == 0:
        return True

    p = distribution1[actions1[0]]
    q = distribution2[actions2[0]]

    # Player 1's expected payoff from each action against Player 2's mix.
    p1_first = q * payoffs[0][0][0] + (1 - q) * payoffs[0][1][0]
    p1_second = q * payoffs[1][0][0] + (1 - q) * payoffs[1][1][0]

    # Player 2's expected payoff from each action against Player 1's mix.
    p2_first = p * payoffs[0][0][1] + (1 - p) * payoffs[1][0][1]
    p2_second = p * payoffs[0][1][1] + (1 - p) * payoffs[1][1][1]

    return (
        abs(p1_first - p1_second) <= tolerance
        and abs(p2_first - p2_second) <= tolerance
    )
