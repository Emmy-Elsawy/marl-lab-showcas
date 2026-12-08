from typing import Any


def train_episode(
    env: Any,
    agent_1: Any,
    agent_2: Any,
    epsilon_1: float,
    epsilon_2: float,
    n_rounds: int,
    *,
    game: str = "",
    configuration: str = "",
    seed: int | None = None,
    episode: int = 1,
) -> list[dict[str, Any]]:
    if (
        isinstance(n_rounds,bool)
        or not isinstance(n_rounds,int)
        or n_rounds < 1
    ):
        raise ValueError("n_rounds must be a positive integer.")

    state = env.reset()
    records = []

    for round_number in range (1 , n_rounds+1) :

        action_1 = agent_1.choose_action(state,epsilon_1)
        action_2 = agent_2.choose_action(state,epsilon_2)

        next_state , rewards , env_done , info = env.step({
            "agent_1" : action_1 ,
            "agent_2" : action_2
        })

        reward_1 = rewards["agent_1"]
        reward_2 = rewards["agent_2"]

        done = env_done or round_number == n_rounds


        agent_1.update(
            state,
            action_1,
            reward_1,
            next_state,
            done
        )

        agent_2.update(
            state,
            action_2,
            reward_2,
            next_state,
            done
        )
        records.append({
            "game": game,
            "strategy": configuration,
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

        if env_done :
            break
    return records