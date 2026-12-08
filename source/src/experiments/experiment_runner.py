"""Initial experiment runner for P4.

The runner orchestrates the agreed P1/P2 training API without implementing
agent learning or environment transition logic itself.
"""
from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from .logger import CSVLogger

_REQUIRED_EPISODE_FIELDS = {
    "state",
    "action_1",
    "action_2",
    "reward_1",
    "reward_2",
    "epsilon_1",
    "epsilon_2",
    "done",
}
_MAX_AGENT_SEED = (1 << 32) - 1


def _seed_random_generators(seed: int) -> None:
    """Seed Python and NumPy's legacy global RNG for non-agent code."""
    random.seed(seed)
    try:
        import numpy as np  # type: ignore
    except ImportError:
        return
    np.random.seed(seed)


def _derive_agent_seeds(run_seed: int) -> tuple[int, int]:
    """Derive distinct, reproducible uint32 seeds for the two agents."""
    seed_stream = random.Random(run_seed)
    agent_1_seed = seed_stream.getrandbits(32)
    agent_2_seed = seed_stream.getrandbits(32)
    if agent_2_seed == agent_1_seed:
        agent_2_seed = (agent_2_seed + 1) & _MAX_AGENT_SEED
    return agent_1_seed, agent_2_seed


def _epsilon_for_episode(spec: Any, episode_index: int, n_episodes: int) -> float:
    """Resolve a fixed epsilon or a linearly decaying {start, end} schedule."""
    if isinstance(spec, Mapping):
        if "start" not in spec or "end" not in spec:
            raise ValueError("Epsilon schedule mappings must contain 'start' and 'end'.")
        start = float(spec["start"])
        end = float(spec["end"])
        schedule = spec.get("schedule", "linear")
        if schedule != "linear":
            raise ValueError(f"Unsupported epsilon schedule: {schedule!r}.")
        fraction = episode_index / (n_episodes - 1) if n_episodes > 1 else 0.0
        value = start + (end - start) * fraction
    else:
        value = float(spec)

    if not 0.0 <= value <= 1.0:
        raise ValueError(f"Epsilon must be between 0 and 1; got {value}.")
    return value


class ExperimentRunner:
    """Run configured game/condition/seed combinations and save raw round logs.

    Factory contracts:
      * env_factory(game_name) -> a fresh game environment
      * agent_factory(seed) -> a fresh agent whose private RNG is initialized
        with the supplied seed (for P1, pass it to QLearningAgent(seed=seed))
      * train_episode(env, agent_1, agent_2, epsilon_1, epsilon_2, n_rounds)
        -> iterable of round-level mappings using the agreed P1/P2 fields

    The run seed is deterministically split into distinct per-agent seeds.
    P1-provided round numbers are preserved; if absent, the runner uses 1-based
    round numbering. Episode numbering is always 1-based.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        env_factory: Callable[[str], Any],
        agent_factory: Callable[[int], Any],
        train_episode: Callable[..., Iterable[Mapping[str, Any]]],
        output_dir: str | Path = "results/raw",
    ) -> None:
        self.config = config
        self.env_factory = env_factory
        self.agent_factory = agent_factory
        self.train_episode = train_episode
        self.output_dir = Path(output_dir)

    def run(
        self,
        *,
        seeds: Iterable[int] | None = None,
        episodes: int | None = None,
        n_rounds: int | None = None,
        games: Iterable[str] | None = None,
        conditions: Iterable[str] | None = None,
        output_path: str | Path | None = None,
        episode_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Execute selected runs and return a summary of the generated CSV."""
        learning = self.config.get("learning", {})
        episodes = learning.get("n_episodes") if episodes is None else episodes
        n_rounds = (
            learning.get("n_rounds_per_episode") if n_rounds is None else n_rounds
        )
        if not isinstance(episodes, int) or isinstance(episodes, bool) or episodes < 1:
            raise ValueError("Set a positive 'episodes' value or learning.n_episodes.")
        if not isinstance(n_rounds, int) or isinstance(n_rounds, bool) or n_rounds < 1:
            raise ValueError("Set a positive 'n_rounds' value or learning.n_rounds_per_episode.")

        selected_seeds = list(
            self.config.get("seeds", {}).get("pilot", []) if seeds is None else seeds
        )
        if not selected_seeds:
            raise ValueError("At least one random seed is required.")
        if any(not isinstance(seed, int) or isinstance(seed, bool) for seed in selected_seeds):
            raise ValueError("All random seeds must be integers.")

        selected_games = list(self.config.get("games", []) if games is None else games)
        if not selected_games:
            raise ValueError("At least one game is required.")

        all_conditions = self.config.get("experiment", {}).get("conditions", {})
        selected_condition_names = list(all_conditions if conditions is None else conditions)
        if not selected_condition_names:
            raise ValueError("At least one exploration condition is required.")
        unknown = set(selected_condition_names) - set(all_conditions)
        if unknown:
            raise ValueError(f"Unknown exploration conditions: {sorted(unknown)}")

        for condition_name in selected_condition_names:
            epsilon = all_conditions[condition_name].get("epsilon", {})
            if not {"agent_1", "agent_2"} <= set(epsilon):
                raise ValueError(
                    f"Condition '{condition_name}' must define agent_1 and agent_2 epsilon."
                )

        if output_path is None:
            output_path = CSVLogger.timestamped_path(self.output_dir, "experiment_runs")
        output_path = Path(output_path)
        logger = CSVLogger(output_path)

        total_records = 0
        run_count = 0
        for game_name in selected_games:
            for condition_name in selected_condition_names:
                epsilon_config = all_conditions[condition_name]["epsilon"]
                for seed in selected_seeds:
                    _seed_random_generators(seed)
                    env = self.env_factory(game_name)
                    agent_1_seed, agent_2_seed = _derive_agent_seeds(seed)
                    agent_1 = self.agent_factory(agent_1_seed)
                    agent_2 = self.agent_factory(agent_2_seed)
                    run_count += 1

                    for episode_index in range(episodes):
                        epsilon_1 = _epsilon_for_episode(
                            epsilon_config["agent_1"], episode_index, episodes
                        )
                        epsilon_2 = _epsilon_for_episode(
                            epsilon_config["agent_2"], episode_index, episodes
                        )
                        episode_log = self.train_episode(
                            env,
                            agent_1,
                            agent_2,
                            epsilon_1,
                            epsilon_2,
                            n_rounds,
                        )
                        if episode_log is None:
                            raise TypeError("train_episode must return round-level log records.")

                        episode_rows = list(episode_log)
                        if not episode_rows:
                            raise ValueError(
                                "train_episode returned no records for "
                                f"{game_name}/{condition_name}/seed={seed}/episode={episode_index + 1}."
                            )

                        records_to_write = []
                        for round_index, row in enumerate(episode_rows):
                            if not isinstance(row, Mapping):
                                raise TypeError("Each train_episode record must be a mapping.")
                            missing = _REQUIRED_EPISODE_FIELDS - row.keys()
                            if missing:
                                raise ValueError(
                                    "train_episode record is missing required fields: "
                                    f"{sorted(missing)}"
                                )
                            # Prefer P1's round value. Fall back to a 1-based index
                            # for compatible training adapters that omit the field.
                            p1_round = row.get("round")
                            round_number = round_index + 1 if p1_round is None else p1_round
                            records_to_write.append(
                                {
                                    "game": game_name,
                                    "configuration": condition_name,
                                    "seed": seed,
                                    "episode": episode_index + 1,
                                    "round": round_number,
                                    "state": row["state"],
                                    "action_1": row["action_1"],
                                    "action_2": row["action_2"],
                                    "reward_1": row["reward_1"],
                                    "reward_2": row["reward_2"],
                                    "epsilon_1": row["epsilon_1"],
                                    "epsilon_2": row["epsilon_2"],
                                    "done": row["done"],
                                }
                            )
                        logger.log_many(records_to_write)
                        total_records += len(records_to_write)

                        if episode_callback is not None:
                            episode_callback({
                                "game": game_name,
                                "configuration": condition_name,
                                "seed": seed,
                                "episode": episode_index + 1,
                                "episodes": episodes,
                                "n_rounds": n_rounds,
                                "epsilon_1": epsilon_1,
                                "epsilon_2": epsilon_2,
                                "agent_1": agent_1,
                                "agent_2": agent_2,
                                "env": env,
                            })

        return {
            "output_path": str(output_path),
            "games": selected_games,
            "conditions": selected_condition_names,
            "seeds": selected_seeds,
            "episodes_per_run": episodes,
            "rounds_per_episode_requested": n_rounds,
            "runs": run_count,
            "records_written": total_records,
        }
