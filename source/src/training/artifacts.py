import json
import math
import re
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np


def _validate_run_name(run_name: str) -> str:
    """Validate the run name before using it in file paths."""

    if (
        not isinstance(run_name, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name)
        or run_name in {".", ".."}
    ):
        raise ValueError("Invalid run name.")

    return run_name


def _validate_q_table(agent: Any, agent_name: str) -> np.ndarray:
    """Validate an agent's Q-table."""

    q_table = getattr(agent, "q_table", None)

    if not isinstance(q_table, np.ndarray):
        raise ValueError(
            f"{agent_name} must have a NumPy Q-Table."
        )

    if q_table.shape != (5, 2):
        raise ValueError(
            f"{agent_name} Q-Table must have shape (5, 2)."
        )

    if (
        not np.issubdtype(q_table.dtype, np.number)
        or np.issubdtype(q_table.dtype, np.complexfloating)
        or not np.isfinite(q_table).all()
    ):
        raise ValueError(
            f"{agent_name} Q-Table must contain finite real numeric values."
        )

    return q_table


def save_q_tables(
    agent_1: Any,
    agent_2: Any,
    output_dir: str | Path,
    run_name: str,
) -> dict[str, str]:
    """Save both agents' Q-tables as separate NumPy files."""

    run_name = _validate_run_name(run_name)

    q_table_1 = _validate_q_table(agent_1, "Agent 1")
    q_table_2 = _validate_q_table(agent_2, "Agent 2")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    paths = {
        "agent_1": output_path / f"{run_name}_agent_1_q_table.npy",
        "agent_2": output_path / f"{run_name}_agent_2_q_table.npy",
    }

    if any(path.exists() for path in paths.values()):
        raise FileExistsError(
            "Q-Table files already exist. Use a different run name."
        )

    with paths["agent_1"].open("wb") as file:
        np.save(file, q_table_1, allow_pickle=False)

    with paths["agent_2"].open("wb") as file:
        np.save(file, q_table_2, allow_pickle=False)

    return {
        key: str(path)
        for key, path in paths.items()
    }


def build_training_summary(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a summary from one training or evaluation episode."""

    if not isinstance(records, list) or not records:
        raise ValueError("records must be a non-empty list.")

    required_fields = {
        "game",
        "strategy",
        "seed",
        "episode",
        "round",
        "action_1",
        "action_2",
        "reward_1",
        "reward_2",
        "epsilon_1",
        "epsilon_2",
        "done",
    }

    for index, record in enumerate(records):

        if not isinstance(record, dict):
            raise ValueError("Every record must be a dictionary.")

        if not required_fields.issubset(record):
            raise ValueError("A record is missing required fields.")

        # Validate sequential round numbers.
        round_number = record["round"]

        if (
            isinstance(round_number, bool)
            or not isinstance(round_number, int)
            or round_number != index + 1
        ):
            raise ValueError(
                "Round numbers must be sequential integers."
            )

        # Validate actions.
        for action_key in ("action_1", "action_2"):

            action = record[action_key]

            if (
                isinstance(action, bool)
                or not isinstance(action, int)
                or action not in (0, 1)
            ):
                raise ValueError("Actions must be either 0 or 1.")

        # Validate rewards.
        for reward_key in ("reward_1", "reward_2"):

            reward = record[reward_key]

            if (
                isinstance(reward, bool)
                or not isinstance(reward, Real)
                or not math.isfinite(reward)
            ):
                raise ValueError("Rewards must be finite numbers.")

        # Validate exploration rates.
        for epsilon_key in ("epsilon_1", "epsilon_2"):

            epsilon = record[epsilon_key]

            if (
                isinstance(epsilon, bool)
                or not isinstance(epsilon, Real)
                or not math.isfinite(epsilon)
                or not 0 <= epsilon <= 1
            ):
                raise ValueError(
                    "Epsilon values must be between 0 and 1."
                )

        # Validate episode termination.
        if not isinstance(record["done"], bool):
            raise ValueError("Done must be a boolean value.")

        if record["done"] != (index == len(records) - 1):
            raise ValueError(
                "Only the final record must have done=True."
            )

    # Check that all records belong to the same episode.
    first_record = records[0]

    metadata_fields = (
        "game",
        "strategy",
        "seed",
        "episode",
        "epsilon_1",
        "epsilon_2",
    )

    for record in records[1:]:

        for field in metadata_fields:

            if record[field] != first_record[field]:
                raise ValueError(
                    f"Inconsistent episode metadata: {field}."
                )

    # Calculate total rewards.
    total_reward_1 = sum(
        float(record["reward_1"])
        for record in records
    )

    total_reward_2 = sum(
        float(record["reward_2"])
        for record in records
    )

    rounds_completed = len(records)

    # Count actions for each agent.
    action_counts_1 = {
        str(action): sum(
            record["action_1"] == action
            for record in records
        )
        for action in (0, 1)
    }

    action_counts_2 = {
        str(action): sum(
            record["action_2"] == action
            for record in records
        )
        for action in (0, 1)
    }

    # Build the final summary.
    return {
        "game": first_record["game"],
        "strategy": first_record["strategy"],
        "seed": first_record["seed"],
        "episode": first_record["episode"],
        "rounds_completed": rounds_completed,
        "epsilon_1": float(first_record["epsilon_1"]),
        "epsilon_2": float(first_record["epsilon_2"]),

        "agent_1": {
            "total_reward": total_reward_1,
            "average_reward": total_reward_1 / rounds_completed,
            "action_counts": action_counts_1,
        },

        "agent_2": {
            "total_reward": total_reward_2,
            "average_reward": total_reward_2 / rounds_completed,
            "action_counts": action_counts_2,
        },
    }


def save_training_summary(
    summary: dict[str, Any],
    output_dir: str | Path,
    run_name: str,
) -> str:
    """Save the training summary as a JSON file."""

    run_name = _validate_run_name(run_name)

    if not isinstance(summary, dict):
        raise ValueError("summary must be a dictionary.")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    file_path = output_path / f"{run_name}_training_summary.json"

    content = json.dumps(
        summary,
        indent=4,
        ensure_ascii=False,
        allow_nan=False,
    )

    # Use exclusive creation to prevent accidental overwriting.
    with file_path.open("x", encoding="utf-8") as file:
        file.write(content + "\n")

    return str(file_path)