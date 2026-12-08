"""Live training engine for MARL Lab.

Wraps the *actual* project classes — ``QLearningAgent``, the matrix-game
environments, the experiment runner's seed derivation and epsilon schedules,
and ``calculate_episode_metrics`` — so demonstrations use the same code paths
as the research experiments.  Nothing here re-implements Q-learning.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.agents.q_learning_agent import QLearningAgent
from src.environments import HawkDove, PrisonersDilemma, StagHunt
from src.experiments.experiment_runner import (
    _derive_agent_seeds,
    _epsilon_for_episode,
    _seed_random_generators,
)
from src.experiments.metrics import calculate_episode_metrics
from src.training.policy_snapshots import greedy_policy_snapshot

from .config import GAMES, condition_specs

ENV_CLASSES = {
    "prisoners_dilemma": PrisonersDilemma,
    "stag_hunt": StagHunt,
    "hawk_dove": HawkDove,
}

# Matches src/training/policy_snapshots.py: snapshots every five episodes.
POLICY_SNAPSHOT_INTERVAL = 5


def _official_learning() -> dict[str, Any]:
    from .config import load_official_config

    return load_official_config()["learning"]


class RecordingRNG:
    """Transparent wrapper around a numpy Generator that logs random() draws.

    ``QLearningAgent.choose_action`` calls ``self.rng.random()`` exactly once
    per decision as the epsilon-greedy exploration draw.  Recording that value
    lets us report exploration vs. exploitation *from the actual selection
    process* without changing the random stream or the agent's behaviour.
    """

    def __init__(self, generator: np.random.Generator) -> None:
        self._generator = generator
        self.random_draws: list[float] = []

    def random(self, *args: Any, **kwargs: Any) -> Any:
        value = self._generator.random(*args, **kwargs)
        self.random_draws.append(float(value))
        return value

    def integers(self, *args: Any, **kwargs: Any) -> Any:
        return self._generator.integers(*args, **kwargs)

    def choice(self, *args: Any, **kwargs: Any) -> Any:
        return self._generator.choice(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._generator, name)


class LiveRun:
    """One live demonstration run: game x exploration condition x seed."""

    def __init__(
        self,
        game: str,
        condition: str,
        seed: int,
        *,
        alpha: float | None = None,
        gamma: float | None = None,
        n_episodes: int | None = None,
        n_rounds: int | None = None,
    ) -> None:
        if game not in GAMES:
            raise ValueError(f"Unknown game: {game!r}")
        if condition not in condition_specs():
            raise ValueError(f"Unknown exploration condition: {condition!r}")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")

        learning = _official_learning()
        self.alpha = float(learning["alpha"] if alpha is None else alpha)
        self.gamma = float(learning["gamma"] if gamma is None else gamma)
        self.n_episodes = int(
            learning["n_episodes"] if n_episodes is None else n_episodes
        )
        self.n_rounds = int(
            learning["n_rounds_per_episode"]
            if n_rounds is None
            else n_rounds
        )
        for name, value in (("alpha", self.alpha), ("gamma", self.gamma)):
            if not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")
        if self.n_episodes < 1 or self.n_rounds < 1:
            raise ValueError("n_episodes and n_rounds must be positive")

        self.game = game
        self.condition = condition
        self.seed = int(seed)
        self.epsilon_specs = condition_specs()[condition]["epsilon"]

        self.env = ENV_CLASSES[game]()
        _seed_random_generators(self.seed)
        agent_1_seed, agent_2_seed = _derive_agent_seeds(self.seed)
        self.agent_1 = QLearningAgent(self.alpha, self.gamma, seed=agent_1_seed)
        self.agent_2 = QLearningAgent(self.alpha, self.gamma, seed=agent_2_seed)
        self.rng_1 = RecordingRNG(self.agent_1.rng)
        self.rng_2 = RecordingRNG(self.agent_2.rng)
        self.agent_1.rng = self.rng_1
        self.agent_2.rng = self.rng_2

        self.state = self.env.reset()
        self.episode_records: list[dict[str, Any]] = []
        self.round_in_episode = 0
        self.current_episode = 0  # zero-based index of episode in progress
        self.episode_index = -1  # zero-based index of last completed episode
        self.completed_episodes = 0
        self.finished = False

        # History for analytics (episode-level, small).
        self.episode_metrics: list[dict[str, Any]] = []
        self.policy_snapshots: list[dict[tuple[str, int], int]] = []
        self.q_table_history: list[tuple[np.ndarray, np.ndarray]] = []
        self.last_record: dict[str, Any] | None = None
        self.last_exploration: tuple[bool | None, bool | None] = (None, None)

    # ------------------------------------------------------------------ #

    def epsilon_for_episode(self, episode_index: int) -> tuple[float, float]:
        """Epsilons for a zero-based episode index via the official schedule."""
        e1 = _epsilon_for_episode(
            self.epsilon_specs["agent_1"], episode_index, self.n_episodes
        )
        e2 = _epsilon_for_episode(
            self.epsilon_specs["agent_2"], episode_index, self.n_episodes
        )
        return float(e1), float(e2)

    def greedy_actions(self, state: int) -> tuple[int, int]:
        """Deterministic greedy actions (lowest-index tie-break) for a state."""
        a1 = int(np.argmax(self.agent_1.q_table[state]))
        a2 = int(np.argmax(self.agent_2.q_table[state]))
        return a1, a2

    def epsilon_now(self) -> tuple[float, float]:
        return self.epsilon_for_episode(self.current_episode)

    # ------------------------------------------------------------- rounds #

    def _choose_with_flag(self, agent: QLearningAgent, rng: RecordingRNG,
                          state: int, epsilon: float) -> tuple[int, bool | None]:
        rng.random_draws.clear()
        action = agent.choose_action(state, epsilon)
        if rng.random_draws:
            exploratory = bool(rng.random_draws[0] < epsilon)
        else:
            exploratory = None
        return int(action), exploratory

    def step_round(self) -> dict[str, Any]:
        """Execute one round exactly as ``train_episode`` does."""
        if self.finished:
            raise RuntimeError("Run finished; call reset() first.")
        if self.round_in_episode == 0:
            # train_episode calls env.reset() at the start of every episode.
            self.state = self.env.reset()

        epsilon_1, epsilon_2 = self.epsilon_for_episode(self.current_episode)
        action_1, exp_1 = self._choose_with_flag(
            self.agent_1, self.rng_1, self.state, epsilon_1
        )
        action_2, exp_2 = self._choose_with_flag(
            self.agent_2, self.rng_2, self.state, epsilon_2
        )
        self.last_exploration = (exp_1, exp_2)

        next_state, rewards, env_done, info = self.env.step(
            {"agent_1": action_1, "agent_2": action_2}
        )
        self.round_in_episode += 1
        done = bool(env_done or self.round_in_episode == self.n_rounds)

        # Snapshot the single Q-cell each agent is about to update so the UI
        # can show the real before -> after transition.
        q_before_1 = float(self.agent_1.q_table[self.state, action_1])
        q_before_2 = float(self.agent_2.q_table[self.state, action_2])

        # Same update order/semantics as src.training.train_episode.
        self.agent_1.update(
            self.state, action_1, rewards["agent_1"], next_state, done
        )
        self.agent_2.update(
            self.state, action_2, rewards["agent_2"], next_state, done
        )

        record = {
            "game": self.game,
            "configuration": self.condition,
            "seed": self.seed,
            "episode": self.current_episode + 1,
            "round": self.round_in_episode,
            "state": int(self.state),
            "action_1": action_1,
            "action_2": action_2,
            "reward_1": float(rewards["agent_1"]),
            "reward_2": float(rewards["agent_2"]),
            "epsilon_1": epsilon_1,
            "epsilon_2": epsilon_2,
            "exploratory_1": exp_1,
            "exploratory_2": exp_2,
            "done": done,
            "action_name_1": info["action_name_1"],
            "action_name_2": info["action_name_2"],
            "next_state": int(next_state),
            "q_before_1": q_before_1,
            "q_after_1": float(self.agent_1.q_table[self.state, action_1]),
            "q_before_2": q_before_2,
            "q_after_2": float(self.agent_2.q_table[self.state, action_2]),
        }
        self.episode_records.append(record)
        self.last_record = record
        self.state = next_state

        if done:
            self._finish_episode()
        return record

    def step_episode(self) -> None:
        """Run rounds until the current episode completes (or run finishes)."""
        before = self.completed_episodes
        while not self.finished and self.completed_episodes == before:
            self.step_round()

    def episode_in_progress(self) -> bool:
        # _finish_episode clears episode_records, so a non-empty list always
        # means a partially completed episode.
        return bool(self.episode_records)

    def run_episodes(self, count: int) -> int:
        """Run up to ``count`` episodes; returns episodes completed.

        If called mid-episode, the in-progress episode is completed first and
        counts toward ``count``.
        """
        target = min(count, self.n_episodes - self.completed_episodes)
        done = 0
        while done < target and not self.finished:
            before = self.completed_episodes
            while not self.finished and self.completed_episodes == before:
                self.step_round()
            if self.completed_episodes > before:
                done += 1
        return done

    def _finish_episode(self) -> None:
        """Record episode metrics, snapshot policy, archive Q-tables."""
        records = list(self.episode_records)
        metrics = calculate_episode_metrics(records, game=self.game)
        metrics["episode"] = self.current_episode + 1
        metrics["epsilon_1"] = float(records[-1]["epsilon_1"])
        metrics["epsilon_2"] = float(records[-1]["epsilon_2"])
        self.episode_metrics.append(metrics)
        self.episode_index = self.current_episode
        self.completed_episodes += 1
        self.current_episode += 1
        self.q_table_history.append(
            (
                self.agent_1.q_table.copy(),
                self.agent_2.q_table.copy(),
            )
        )
        if self.completed_episodes % POLICY_SNAPSHOT_INTERVAL == 0:
            self.policy_snapshots.append(greedy_policy_snapshot(self.agent_1, self.agent_2))
        if self.completed_episodes >= self.n_episodes:
            self.finished = True
        self.episode_records = []
        self.round_in_episode = 0

    # ------------------------------------------------------------------ #

    def reset(self) -> None:
        """Rebuild agents/env with the same seed and settings (fresh run)."""
        self.__init__(
            self.game,
            self.condition,
            self.seed,
            alpha=self.alpha,
            gamma=self.gamma,
            n_episodes=self.n_episodes,
            n_rounds=self.n_rounds,
        )

    # ---------------------------------------------------------- reporting #

    def q_tables(self) -> tuple[np.ndarray, np.ndarray]:
        return self.agent_1.q_table.copy(), self.agent_2.q_table.copy()

    def description(self) -> str:
        return (
            f"{GAMES[self.game]['display']} · {self.condition} · "
            f"seed {self.seed} · α={self.alpha} γ={self.gamma} · "
            f"{self.n_episodes} episodes × {self.n_rounds} rounds"
        )
