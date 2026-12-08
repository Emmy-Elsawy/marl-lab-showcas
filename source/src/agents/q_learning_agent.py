
import numpy as np


class QLearningAgent:

    N_STATES = 5
    N_ACTIONS = 2

    def __init__(self, alpha, gamma, seed=None):

        # Validate learning parameters
        if (
            isinstance(alpha, (bool, np.bool_))
            or not isinstance(alpha, (int, float, np.integer, np.floating))
            or not np.isfinite(alpha)
            or not 0 < alpha <= 1
        ):
            raise ValueError("Alpha must be between 0 and 1.")

        if (
            isinstance(gamma, (bool, np.bool_))
            or not isinstance(gamma, (int, float, np.integer, np.floating))
            or not np.isfinite(gamma)
            or not 0 <= gamma <= 1
        ):
            raise ValueError("Gamma must be between 0 and 1.")

        self.alpha = alpha
        self.gamma = gamma

        # Independent random generator
        self.rng = np.random.default_rng(seed)

        # Initialize Q-Table
        self.q_table = np.zeros(
            (self.N_STATES, self.N_ACTIONS),
            dtype=np.float64
        )

    @staticmethod
    def _validate_state(state):

        if (
            isinstance(state, (bool, np.bool_))
            or not isinstance(state, (int, np.integer))
            or not 0 <= state < 5
        ):
            raise ValueError(
                "State must be an integer between 0 and 4."
            )

    @staticmethod
    def _validate_action(action):

        if (
            isinstance(action, (bool, np.bool_))
            or not isinstance(action, (int, np.integer))
            or not 0 <= action < 2
        ):
            raise ValueError(
                "Action must be either 0 or 1."
            )

    def choose_action(self, state, epsilon):

        # Validate state
        self._validate_state(state)

        # Validate epsilon
        if (
            isinstance(epsilon, (bool, np.bool_))
            or not isinstance(epsilon, (int, float, np.integer, np.floating))
            or not np.isfinite(epsilon)
            or not 0 <= epsilon <= 1
        ):
            raise ValueError(
                "Epsilon must be between 0 and 1."
            )

        # Exploration
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.N_ACTIONS))

        # Exploitation
        q_values = self.q_table[state]

        best_actions = np.flatnonzero(
            q_values == np.max(q_values)
        )

        # Random tie-breaking
        return int(self.rng.choice(best_actions))

    def update(self, state, action, reward, next_state, done):

        # Validate inputs
        self._validate_state(state)
        self._validate_action(action)
        self._validate_state(next_state)

        if (
            isinstance(reward, (bool, np.bool_))
            or not isinstance(reward, (int, float, np.integer, np.floating))
            or not np.isfinite(reward)
        ):
            raise ValueError("Reward must be a finite number.")

        if not isinstance(done, (bool, np.bool_)):
            raise ValueError("Done must be a boolean.")

        # Get current Q-value
        current_q = self.q_table[state, action]

        # Calculate target
        if done:
            target = reward

        else:
            max_next_q = np.max(self.q_table[next_state])

            target = reward + self.gamma * max_next_q

        # Calculate Temporal Difference Error
        td_error = target - current_q

        # Update Q-value
        self.q_table[state, action] = (
            current_q + self.alpha * td_error
        )
