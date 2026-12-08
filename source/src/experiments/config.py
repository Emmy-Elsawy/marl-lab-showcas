"""Load and validate experiment configuration files."""
from pathlib import Path
from typing import Any
import yaml


REQUIRED_TOP_LEVEL = {"project", "games", "experiment", "learning", "seeds", "output"}
REQUIRED_CONDITIONS = {"symmetric", "asymmetric_a", "asymmetric_b", "decaying"}


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML configuration and perform lightweight schema validation."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping.")

    missing = REQUIRED_TOP_LEVEL - config.keys()
    if missing:
        raise ValueError(f"Missing top-level configuration sections: {sorted(missing)}")

    games = config["games"]
    if not isinstance(games, list) or not games:
        raise ValueError("'games' must be a non-empty list.")

    conditions = config["experiment"].get("conditions", {})
    missing_conditions = REQUIRED_CONDITIONS - conditions.keys()
    if missing_conditions:
        raise ValueError(f"Missing exploration conditions: {sorted(missing_conditions)}")

    for name, condition in conditions.items():
        epsilons = condition.get("epsilon")
        if not isinstance(epsilons, dict) or not {"agent_1", "agent_2"} <= epsilons.keys():
            raise ValueError(f"Condition '{name}' must define epsilon for agent_1 and agent_2.")
        for agent, value in epsilons.items():
            if isinstance(value, (int, float)) and not 0 <= value <= 1:
                raise ValueError(f"{name}.{agent} epsilon must be between 0 and 1.")

    return config
