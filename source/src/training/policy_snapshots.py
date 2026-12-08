"""Greedy policy snapshots for Learning Stability policy-change frequency.

The agreed P1/P2 definition captures the greedy policy for both agents across
all five Memory-One states every five completed training episodes. Each snapshot
therefore contains 2 agents × 5 states = 10 action decisions.

Tie-breaking is deterministic: when Q-values are equal, the lowest action index
is selected. This avoids consuming agent RNG and keeps snapshots reproducible.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.experiments.metrics import calculate_policy_change_frequency

N_STATES = 5
N_ACTIONS = 2
DECISIONS_PER_SNAPSHOT = N_STATES * 2


def _validate_agent(agent: Any, agent_name: str) -> np.ndarray:
    q_table = getattr(agent, "q_table", None)
    if not isinstance(q_table, np.ndarray):
        raise TypeError(f"{agent_name} must expose a NumPy q_table.")
    if q_table.shape != (N_STATES, N_ACTIONS):
        raise ValueError(f"{agent_name} q_table must have shape ({N_STATES}, {N_ACTIONS}).")
    if not np.issubdtype(q_table.dtype, np.number) or np.issubdtype(q_table.dtype, np.complexfloating):
        raise ValueError(f"{agent_name} q_table must contain real numeric values.")
    if not np.isfinite(q_table).all():
        raise ValueError(f"{agent_name} q_table must contain finite values.")
    return q_table


def greedy_policy_snapshot(agent_1: Any, agent_2: Any) -> dict[tuple[str, int], int]:
    """Return the deterministic greedy policy for both agents.

    Keys are ``("agent_1"|"agent_2", state)`` and values are action indices.
    """
    snapshot: dict[tuple[str, int], int] = {}
    for agent_name, agent in (("agent_1", agent_1), ("agent_2", agent_2)):
        q_table = _validate_agent(agent, agent_name)
        for state in range(N_STATES):
            snapshot[(agent_name, state)] = int(np.argmax(q_table[state]))
    if len(snapshot) != DECISIONS_PER_SNAPSHOT:
        raise AssertionError("Policy snapshot must contain 10 decisions.")
    return snapshot


def snapshots_to_policy_change_frequency(
    snapshots: list[dict[tuple[str, int], int]],
) -> float | None:
    """Compute mean fraction of changed policy entries between snapshots."""
    return calculate_policy_change_frequency(snapshots)
