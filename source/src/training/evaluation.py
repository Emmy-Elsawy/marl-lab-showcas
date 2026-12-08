from typing import Any


def evaluate_episode(
    env: Any,
    agent_1: Any,
    agent_2: Any,
    n_rounds: int,
    *,
    game: str = "",
    configuration: str = "",
    seed: int | None = None,
    episode: int = 1,
) -> list[dict[str, Any]]:

    if (
        isinstance(n_rounds, bool)
        or not isinstance(n_rounds, int)
        or n_rounds < 1
    ):
        raise ValueError("n_rounds must be a positive integer.")

    state = env.reset()
    records = []

    epsilon_1 = 0.0
    epsilon_2 = 0.0

    for round_number in range(1, n_rounds + 1):

        action_1 = agent_1.choose_action(state, epsilon_1)
        action_2 = agent_2.choose_action(state, epsilon_2)

        next_state, rewards, env_done, info = env.step({
            "agent_1": action_1,
            "agent_2": action_2
        })

        reward_1 = rewards["agent_1"]
        reward_2 = rewards["agent_2"]

        done = env_done or round_number == n_rounds

        records.append({
            "game": game,
            "strategy": configuration,
            "configuration": configuration,
            "seed": seed,
            "episode": episode,
            "round": round_number,
            "state": state,
            "action_1": action_1,
            "action_2": action_2,
            "reward_1": reward_1,
            "reward_2": reward_2,
            "epsilon_1": epsilon_1,
            "epsilon_2": epsilon_2,
            "done": done
        })

        state = next_state

        if env_done:
            break

    return records