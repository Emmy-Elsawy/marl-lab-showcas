"""Episode-level evaluation metrics for two independent agents."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from statistics import mean, pstdev
from typing import Any

from src.game_theory.payoff_matrices import GAMES


_CANONICAL_GAME_NAMES = {
    "prisoners_dilemma": "Prisoner's Dilemma",
    "prisoner_s_dilemma": "Prisoner's Dilemma",
    "stag_hunt": "Stag Hunt",
    "hawk_dove": "Hawk-Dove",
}


def _canonical_game_name(game: Any) -> str | None:
    """Return the approved payoff-matrix key for a config/env game name."""
    if not isinstance(game, str):
        return None
    key = (
        game.strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("'", "")
    )
    return _CANONICAL_GAME_NAMES.get(key)


def _action_index(game_name: str, player: int, label: str) -> int:
    """Resolve an approved action label to its integer encoding for a player."""
    actions = GAMES[game_name].get(f"player{player}_actions")
    if actions is None or label not in actions:
        raise ValueError(
            f"{label!r} is not a valid action for player {player} in {game_name}."
        )
    return actions.index(label)


def _binary_complement(action: Any) -> int:
    """Return the other action for a binary 0/1 override."""
    normalized = _normalize_action(action)
    if isinstance(normalized, bool) or normalized not in (0, 1):
        raise ValueError("Action overrides must be integer 0 or 1.")
    return 1 - normalized


def _numeric_values(rows: list[Mapping[str, Any]], key: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(key)
        if value is not None and value != "":
            values.append(float(value))
    return values


def _rate(condition_count: int, total: int) -> float | None:
    return condition_count / total if total else None


def _normalize_action(value: Any) -> Any:
    """Convert numeric string actions to integers."""
    if isinstance(value, str):
        value = value.strip()
        try:
            return int(value)
        except ValueError:
            return value
    return value


def calculate_episode_metrics(
    records: Iterable[Mapping[str, Any]],
    *,
    game: str,
    cooperation_action: Any = None,
    stag_action: Any = None,
) -> dict[str, Any]:
    """Calculate episode metrics from round-level records.

    Game-specific rates are resolved from the approved payoff-matrix action
    labels so environment names and config names are handled consistently.
    ``cooperation_action`` and ``stag_action`` remain as backward-compatible
    overrides for binary games; when omitted, labels such as ``Cooperate``,
    ``Stag``, and ``Hawk`` are looked up per player.
    """
    rows = list(records)
    if not rows:
        raise ValueError("At least one round record is required.")

    rewards_1 = _numeric_values(rows, "reward_1")
    rewards_2 = _numeric_values(rows, "reward_2")
    if len(rewards_1) != len(rows) or len(rewards_2) != len(rows):
        raise ValueError("Each record must contain reward_1 and reward_2 values.")

    actions_1 = [_normalize_action(row.get("action_1")) for row in rows]
    actions_2 = [_normalize_action(row.get("action_2")) for row in rows]
    valid_actions = [
        (a1, a2)
        for a1, a2 in zip(actions_1, actions_2)
        if a1 in (0, 1) and a2 in (0, 1)
    ]
    joint_counts = Counter(valid_actions)
    n = len(valid_actions)
    canonical_game = _canonical_game_name(game)

    result = {
        "game": game,
        "rounds": len(rows),
        "average_reward_agent_1": mean(rewards_1),
        "average_reward_agent_2": mean(rewards_2),
        "average_social_welfare": mean(
            [r1 + r2 for r1, r2 in zip(rewards_1, rewards_2)]
        )
        if len(rewards_1) == len(rewards_2)
        else None,
        "total_reward_agent_1": sum(rewards_1),
        "total_reward_agent_2": sum(rewards_2),
        "payoff_inequality_abs_mean": abs(mean(rewards_1) - mean(rewards_2)),
        "action_1_frequencies": dict(Counter(actions_1)),
        "action_2_frequencies": dict(Counter(actions_2)),
        "cooperation_rate": None,
        "any_defection_rate": None,
        "coordination_rate": None,
        "stag_success_rate": None,
        "hare_hare_rate": None,
        "anti_coordination_rate": None,
        "hawk_hawk_conflict_rate": None,
    }

    if canonical_game == "Prisoner's Dilemma":
        if cooperation_action is None:
            cooperate_1 = _action_index(canonical_game, 1, "Cooperate")
            cooperate_2 = _action_index(canonical_game, 2, "Cooperate")
            defect_1 = _action_index(canonical_game, 1, "Defect")
            defect_2 = _action_index(canonical_game, 2, "Defect")
        else:
            cooperate = _normalize_action(cooperation_action)
            defect = _binary_complement(cooperate)
            cooperate_1 = cooperate_2 = cooperate
            defect_1 = defect_2 = defect

        mutual_cooperation = joint_counts[(cooperate_1, cooperate_2)]
        any_defection = sum(
            count
            for (a1, a2), count in joint_counts.items()
            if a1 == defect_1 or a2 == defect_2
        )
        result["cooperation_rate"] = _rate(mutual_cooperation, n)
        result["any_defection_rate"] = _rate(any_defection, n)

    elif canonical_game == "Stag Hunt":
        if stag_action is None:
            stag_1 = _action_index(canonical_game, 1, "Stag")
            stag_2 = _action_index(canonical_game, 2, "Stag")
            hare_1 = _action_index(canonical_game, 1, "Hare")
            hare_2 = _action_index(canonical_game, 2, "Hare")
        else:
            stag = _normalize_action(stag_action)
            hare = _binary_complement(stag)
            stag_1 = stag_2 = stag
            hare_1 = hare_2 = hare

        stag_stag = joint_counts[(stag_1, stag_2)]
        hare_hare = joint_counts[(hare_1, hare_2)]
        result["coordination_rate"] = _rate(stag_stag + hare_hare, n)
        result["stag_success_rate"] = _rate(stag_stag, n)
        result["hare_hare_rate"] = _rate(hare_hare, n)

    elif canonical_game == "Hawk-Dove":
        hawk_1 = _action_index(canonical_game, 1, "Hawk")
        hawk_2 = _action_index(canonical_game, 2, "Hawk")
        dove_1 = _action_index(canonical_game, 1, "Dove")
        dove_2 = _action_index(canonical_game, 2, "Dove")

        anti_coordination = (
            joint_counts[(hawk_1, dove_2)] + joint_counts[(dove_1, hawk_2)]
        )
        hawk_hawk_conflict = joint_counts[(hawk_1, hawk_2)]
        result["anti_coordination_rate"] = _rate(anti_coordination, n)
        result["hawk_hawk_conflict_rate"] = _rate(hawk_hawk_conflict, n)

    return result


def calculate_policy_change_frequency(
    policy_snapshots: Iterable[Mapping[Any, Any]],
) -> float | None:
    """Return the mean fraction of policy entries that change between snapshots.

    Each snapshot must be a mapping, typically keyed by ``(agent, state)`` with
    values as action IDs. The exact snapshot construction is intentionally left
    to the caller because the team must agree on the policy-change definition
    before using this for Learning Stability.
    """
    raw_snapshots = list(policy_snapshots)
    if not raw_snapshots:
        raise ValueError("policy_snapshots cannot be empty.")
    if any(not isinstance(snapshot, Mapping) for snapshot in raw_snapshots):
        raise TypeError("Every policy snapshot must be a mapping.")

    snapshots = [dict(snapshot) for snapshot in raw_snapshots]
    if len(snapshots) < 2:
        return None

    changes = 0
    comparisons = 0
    for previous, current in zip(snapshots, snapshots[1:]):
        for key in set(previous) | set(current):
            comparisons += 1
            if previous.get(key) != current.get(key):
                changes += 1

    return changes / comparisons if comparisons else None


def calculate_learning_stability(
    episode_values: Iterable[float],
    window_size: int = 5,
    policy_snapshots: Iterable[Mapping[Any, Any]] | None = None,
) -> dict[str, Any]:
    """Summarize episode-performance variability and optional policy change.

    Reward variability is reported for the full episode series, fixed
    non-overlapping windows, and rolling means. ``policy_snapshots`` are passed
    through to :func:`calculate_policy_change_frequency`; their construction is
    a team-agreed definition and is not inferred here.
    """
    values = [float(value) for value in episode_values]
    if not values:
        raise ValueError("episode_values cannot be empty.")
    if (
        isinstance(window_size, bool)
        or not isinstance(window_size, int)
        or window_size < 1
    ):
        raise ValueError("window_size must be a positive integer.")

    windows = [
        values[i : i + window_size]
        for i in range(0, len(values), window_size)
    ]
    window_means = [mean(window) for window in windows]
    window_stds = [
        pstdev(window) if len(window) > 1 else 0.0 for window in windows
    ]
    rolling_means = [
        mean(values[i : i + window_size])
        for i in range(len(values) - window_size + 1)
    ] if len(values) >= window_size else [mean(values)]

    result = {
        "episode_count": len(values),
        "episode_reward_mean": mean(values),
        "episode_reward_std": pstdev(values) if len(values) > 1 else 0.0,
        "window_size": window_size,
        "window_count": len(windows),
        "window_reward_std_mean": mean(window_stds),
        "window_reward_std_max": max(window_stds),
        "window_mean_std": pstdev(window_means) if len(window_means) > 1 else 0.0,
        "rolling_mean_std": pstdev(rolling_means) if len(rolling_means) > 1 else 0.0,
    }

    if policy_snapshots is not None:
        snapshots = list(policy_snapshots)
        result["policy_snapshot_count"] = len(snapshots)
        result["policy_change_frequency"] = calculate_policy_change_frequency(
            snapshots
        )

    return result
