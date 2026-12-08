"""Experiment configuration access for MARL Lab.

The official research configuration lives in
``configs/experiments/experiment_config.yaml`` and is loaded through the
project's own ``src.experiments.config.load_config`` validator.  MARL Lab
never mutates it; user-selected demonstration settings live separately in the
Streamlit session.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO_ROOT / "configs" / "experiments" / "experiment_config.yaml"

# Canonical game keys used in config/raw data -> (env class name, display name,
# payoff-matrix key in src.game_theory.payoff_matrices.GAMES)
GAMES = {
    "prisoners_dilemma": {
        "env_class": "PrisonersDilemma",
        "display": "Prisoner's Dilemma",
        "matrix_key": "Prisoner's Dilemma",
        "classification": "Social dilemma",
    },
    "stag_hunt": {
        "env_class": "StagHunt",
        "display": "Stag Hunt",
        "matrix_key": "Stag Hunt",
        "classification": "Coordination game",
    },
    "hawk_dove": {
        "env_class": "HawkDove",
        "display": "Hawk-Dove",
        "matrix_key": "Hawk-Dove",
        "classification": "Anti-coordination game",
    },
}

CONDITION_ORDER = ["symmetric", "asymmetric_a", "asymmetric_b", "decaying"]

CONDITION_LABELS = {
    "symmetric": "Symmetric (ε=0.30 / 0.30)",
    "asymmetric_a": "Asymmetric A (ε=0.50 / 0.10)",
    "asymmetric_b": "Asymmetric B — role reversal (ε=0.10 / 0.50)",
    "decaying": "Linear decay (0.55 → 0.05 both)",
}

CONDITION_DESCRIPTIONS = {
    "symmetric": "Both agents explore at a fixed rate of 0.30.",
    "asymmetric_a": "Agent 1 explores more (0.50) than Agent 2 (0.10).",
    "asymmetric_b": "Role reversal of A: Agent 1 explores less (0.10), Agent 2 more (0.50).",
    "decaying": "Both agents decay linearly from 0.55 to 0.05 across episodes.",
}

# Memory-One state encoding produced by BaseMatrixGame._get_next_state:
# state 0 = episode start; states 1..4 encode the previous joint action.
STATE_LABELS = {
    0: "Start (no previous joint action)",
    1: "prev = (A1:0, A2:0)",
    2: "prev = (A1:0, A2:1)",
    3: "prev = (A1:1, A2:0)",
    4: "prev = (A1:1, A2:1)",
}


def state_to_joint_action(state: int) -> tuple[int, int] | None:
    """Decode a Memory-One state (1..4) back to the previous joint action."""
    if state == 0:
        return None
    return ((state - 1) // 2, (state - 1) % 2)


@lru_cache(maxsize=1)
def load_official_config() -> dict[str, Any]:
    """Load and validate the frozen experiment configuration."""
    # Reuse the project's own loader/validator.
    from src.experiments.config import load_config

    return load_config(CONFIG_PATH)


def official_defaults() -> dict[str, Any]:
    """Return the official hyperparameters shown as defaults in the UI."""
    cfg = load_official_config()
    learning = cfg["learning"]
    return {
        "alpha": float(learning["alpha"]),
        "gamma": float(learning["gamma"]),
        "n_episodes": int(learning["n_episodes"]),
        "n_rounds": int(learning["n_rounds_per_episode"]),
        "games": list(cfg["games"]),
        "seeds_main": list(cfg["seeds"]["main"]),
        "seeds_pilot": list(cfg["seeds"]["pilot"]),
    }


def condition_specs() -> dict[str, dict[str, Any]]:
    """Return the official epsilon specifications per condition."""
    return load_official_config()["experiment"]["conditions"]
