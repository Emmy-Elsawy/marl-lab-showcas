"""Best-response calculations for two-player, two-action games."""

from .payoff_matrices import validate_game


def calculate_best_responses(game):
    """Return each player's best actions against every opponent action.

    The first returned dictionary maps each Player 2 action to Player 1's
    best responses. The second maps each Player 1 action to Player 2's
    best responses. Ties return all best actions.
    """
    validate_game("game", game)

    payoffs = game["payoffs"]
    actions1 = game["player1_actions"]
    actions2 = game["player2_actions"]

    player1_responses = {}
    player2_responses = {}

    # For each Player 2 action, find Player 1's highest-paying rows.
    for j, action2 in enumerate(actions2):
        values = [payoffs[i][j][0] for i in range(2)]
        best_value = max(values)
        player1_responses[action2] = [
            actions1[i]
            for i, value in enumerate(values)
            if value == best_value
        ]

    # For each Player 1 action, find Player 2's highest-paying columns.
    for i, action1 in enumerate(actions1):
        values = [payoffs[i][j][1] for j in range(2)]
        best_value = max(values)
        player2_responses[action1] = [
            actions2[j]
            for j, value in enumerate(values)
            if value == best_value
        ]

    return player1_responses, player2_responses