from numbers import Integral

from src.game_theory.payoff_matrices import GAMES, validate_game


class BaseMatrixGame:
    """Shared repeated-game API; matrix rows are P1 and columns are P2."""

    game_name = None

    def __init__(self):
        if self.game_name not in GAMES:
            raise ValueError(f"Unknown payoff matrix: {self.game_name!r}")
        self.game = GAMES[self.game_name]
        validate_game(self.game_name, self.game)
        self.current_state = 0
        self.round_count = 0

    def reset(self):
        self.current_state = 0
        self.round_count = 0
        return self.current_state

    def _get_next_state(self, action_1, action_2):
        return 1 + 2 * action_1 + action_2

    @staticmethod
    def _validate_action(action):
        if isinstance(action, bool) or not isinstance(action, Integral) or action not in (0, 1):
            raise ValueError("Actions must be integer 0 or 1")

    def step(self, actions):
        if not isinstance(actions, dict) or set(actions) != {"agent_1", "agent_2"}:
            raise ValueError("Actions must contain exactly 'agent_1' and 'agent_2'")
        action_1 = actions["agent_1"]
        action_2 = actions["agent_2"]
        self._validate_action(action_1)
        self._validate_action(action_2)

        next_state = self._get_next_state(action_1, action_2)
        rewards = self._calculate_rewards(action_1, action_2)
        self.current_state = next_state
        self.round_count += 1
        info = {
            "action_1": int(action_1),
            "action_2": int(action_2),
            "action_name_1": self.get_action_name(action_1, player=1),
            "action_name_2": self.get_action_name(action_2, player=2),
        }
        return next_state, rewards, False, info

    def _calculate_rewards(self, action_1, action_2):
        payoff_1, payoff_2 = self.game["payoffs"][action_1][action_2]
        return {"agent_1": payoff_1, "agent_2": payoff_2}

    def get_action_name(self, action, player=1):
        self._validate_action(action)
        if player == 1:
            actions = self.game["player1_actions"]
        elif player == 2:
            actions = self.game["player2_actions"]
        else:
            raise ValueError("player must be 1 or 2")
        return actions[action]
