"""Symmetric constant epsilon-greedy exploration."""


def get_symmetric_epsilons(epsilon=0.30):
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be between 0 and 1")
    return float(epsilon), float(epsilon)
