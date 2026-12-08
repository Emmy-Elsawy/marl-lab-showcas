"""CSV logging for round-level experiment records."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Any


ROUND_COLUMNS = [
    "game",
    "configuration",
    "seed",
    "episode",
    "round",
    "state",
    "action_1",
    "action_2",
    "reward_1",
    "reward_2",
    "epsilon_1",
    "epsilon_2",
    "done",
]


class CSVLogger:
    """Write round records to CSV without silently overwriting existing data.

    A new file is created by default. Set overwrite=True only when deliberately
    replacing a file (not recommended for raw experiment data).
    """

    def __init__(
        self,
        file_path: str | Path,
        columns: Iterable[str] = ROUND_COLUMNS,
        overwrite: bool = False,
    ) -> None:
        self.file_path = Path(file_path)
        self.columns = list(columns)
        self.file_path.parent.mkdir(parents=True, exist_ok=True)

        if self.file_path.exists() and not overwrite:
            raise FileExistsError(
                f"{self.file_path} already exists. Choose a new filename to preserve raw data."
            )

        with self.file_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.columns)
            writer.writeheader()

    def log(self, record: Mapping[str, Any]) -> None:
        """Append one round record; unknown keys are ignored, missing keys are blank."""
        row = {column: record.get(column, "") for column in self.columns}
        with self.file_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.columns)
            writer.writerow(row)

    def log_many(self, records: Iterable[Mapping[str, Any]]) -> None:
        """Append multiple round records."""
        with self.file_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.columns)
            for record in records:
                writer.writerow({column: record.get(column, "") for column in self.columns})

    @staticmethod
    def timestamped_path(directory: str | Path, stem: str) -> Path:
        """Return a UTC timestamped CSV path to help avoid accidental overwrites."""
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return Path(directory) / f"{stem}_{timestamp}.csv"
