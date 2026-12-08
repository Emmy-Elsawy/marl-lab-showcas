"""Linear epsilon decay for both agents across training episodes."""


def get_decaying_epsilons(
    episode,
    total_episodes,
    start_epsilon=0.55,
    end_epsilon=0.05,
):
    """Return (epsilon_1, epsilon_2) for a zero-based episode index.

    The first and last planned episodes use the exact configured endpoints.
    Episode indices beyond the schedule remain at the final epsilon.
    """
    if isinstance(total_episodes, bool) or not isinstance(total_episodes, int) or total_episodes < 1:
        raise ValueError("total_episodes must be a positive integer")
    if isinstance(episode, bool) or not isinstance(episode, int) or episode < 0:
        raise ValueError("episode must be a non-negative integer")
    for name, value in (("start_epsilon", start_epsilon), ("end_epsilon", end_epsilon)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")

    if total_episodes == 1:
        epsilon = float(start_epsilon)
    elif episode >= total_episodes - 1:
        epsilon = float(end_epsilon)
    else:
        progress = episode / (total_episodes - 1)
        epsilon = start_epsilon + progress * (end_epsilon - start_epsilon)
    return float(epsilon), float(epsilon)
