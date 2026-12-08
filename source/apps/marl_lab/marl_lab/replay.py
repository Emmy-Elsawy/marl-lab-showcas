"""Replay data loaders for MARL Lab — Experiment Replay mode.

Loads *verified* artifacts produced by the research pipeline:

- ``main_20261201_052719`` — the official Main Experiment (240 runs,
  seeds 0-19, 500 episodes x 100 rounds).  Episode-level metrics come from
  ``results/analysis/main_20261201_052719/``; round-level records are
  stream-filtered from ``results/raw/main_batch_20261201_052719_raw_csvs.zip``
  so the 792 MB member is never fully materialised.
- ``pilot_20261129_233842`` / ``pilot_corrected_metrics_20261201`` —
  historical Pilot data (60 runs, seeds 0-4).  Episode metrics prefer the
  corrected-metrics reprocessing; round-level records come from
  ``results/raw/pilot_full_20261129_233842.csv`` (Git LFS).

Pilot and Main datasets are never pooled: every loader is dataset-scoped and
the UI labels results MAIN EXPERIMENT / PILOT EXPERIMENT / LIVE DEMONSTRATION.
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import REPO_ROOT

MAIN_ANALYSIS = REPO_ROOT / "results" / "analysis" / "main_20261201_052719"
MAIN_RAW_ZIP = REPO_ROOT / "results" / "raw" / "main_batch_20261201_052719_raw_csvs.zip"
MAIN_QTABLE_DIR = REPO_ROOT / "results" / "q_tables" / "main_20261201_052719"
PILOT_ANALYSIS = REPO_ROOT / "results" / "analysis" / "pilot_corrected_metrics_20261201"
PILOT_ANALYSIS_ALT = REPO_ROOT / "results" / "analysis" / "pilot_20261129_233842"
PILOT_RAW_CSV = REPO_ROOT / "results" / "raw" / "pilot_full_20261129_233842.csv"

MAIN_TRAINING_MEMBER = "main_full_reproducible_20261201_052719.csv"
MAIN_EVAL_MEMBER = "main_evaluation_20261201_052719.csv"
MAIN_SNAPSHOT_MEMBER = "policy_snapshots_20261201_052719.csv"

ROUND_COLUMNS = [
    "game", "configuration", "seed", "episode", "round", "state",
    "action_1", "action_2", "reward_1", "reward_2",
    "epsilon_1", "epsilon_2", "done",
]

LFS_POINTER_PREFIX = b"version https://git-lfs"


class ReplayDataError(RuntimeError):
    """Raised when a required replay artifact is missing or unreadable."""


def _require(path: Path, description: str) -> Path:
    if not path.exists():
        raise ReplayDataError(f"Missing {description}: {path}")
    return path


def _is_lfs_pointer(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX
    except OSError:
        return False


def dataset_status() -> dict[str, dict[str, Any]]:
    """Report which replay artifacts are present for each dataset."""
    def check(path: Path) -> str:
        if not path.exists():
            return "missing"
        if _is_lfs_pointer(path):
            return "lfs-pointer"
        return "ok"

    main_ep = MAIN_ANALYSIS / "episode_metrics.csv"
    pilot_ep = PILOT_ANALYSIS / "episode_metrics.csv"
    if not pilot_ep.exists():
        pilot_ep = PILOT_ANALYSIS_ALT / "episode_metrics.csv"
    return {
        "main": {
            "label": "MAIN EXPERIMENT",
            "episode_metrics": str(main_ep.relative_to(REPO_ROOT)),
            "episode_metrics_status": check(main_ep),
            "run_summary": check(MAIN_ANALYSIS / "run_summary.csv"),
            "condition_summary": check(MAIN_ANALYSIS / "condition_summary.csv"),
            "evaluation_metrics": check(MAIN_ANALYSIS / "evaluation_episode_metrics.csv"),
            "raw_zip": check(MAIN_RAW_ZIP),
            "q_tables": check(MAIN_QTABLE_DIR),
        },
        "pilot": {
            "label": "PILOT EXPERIMENT",
            "episode_metrics": str(pilot_ep.relative_to(REPO_ROOT)),
            "episode_metrics_status": check(pilot_ep),
            "run_summary": check(PILOT_ANALYSIS / "run_summary.csv"),
            "raw_csv": check(PILOT_RAW_CSV),
        },
    }


# ------------------------------------------------------------- episode level


def load_episode_metrics(
    dataset: str,
    *,
    game: str | None = None,
    condition: str | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Load episode-level metrics for one dataset, optionally filtered."""
    if dataset == "main":
        path = _require(MAIN_ANALYSIS / "episode_metrics.csv", "Main episode metrics")
    elif dataset == "pilot":
        path = PILOT_ANALYSIS / "episode_metrics.csv"
        if not path.exists():
            path = PILOT_ANALYSIS_ALT / "episode_metrics.csv"
        _require(path, "Pilot episode metrics")
    else:
        raise ValueError(f"Unknown dataset {dataset!r}; expected 'main' or 'pilot'.")

    df = pd.read_csv(path)
    if game is not None:
        df = df[df["game"] == game]
    if condition is not None:
        df = df[df["configuration"] == condition]
    if seed is not None:
        df = df[df["seed"] == seed]
    return df.reset_index(drop=True)


def load_run_summaries(dataset: str) -> pd.DataFrame:
    """Per-run summary table (includes policy_change_frequency for Main)."""
    if dataset == "main":
        path = _require(MAIN_ANALYSIS / "run_summary.csv", "Main run summary")
    elif dataset == "pilot":
        path = PILOT_ANALYSIS / "run_summary.csv"
        if not path.exists():
            path = PILOT_ANALYSIS_ALT / "run_summary.csv"
        _require(path, "Pilot run summary")
    else:
        raise ValueError(f"Unknown dataset {dataset!r}.")
    return pd.read_csv(path)


def load_condition_summaries(dataset: str) -> pd.DataFrame:
    """Per game x condition seed-aggregated summaries with CIs."""
    if dataset == "main":
        path = _require(MAIN_ANALYSIS / "condition_summary.csv", "Main condition summary")
    elif dataset == "pilot":
        path = PILOT_ANALYSIS / "condition_summary.csv"
        if not path.exists():
            path = PILOT_ANALYSIS_ALT / "condition_summary.csv"
        _require(path, "Pilot condition summary")
    else:
        raise ValueError(f"Unknown dataset {dataset!r}.")
    return pd.read_csv(path)


def load_evaluation_metrics() -> pd.DataFrame:
    """Frozen-policy (epsilon=0) evaluation episode metrics — Main only."""
    path = _require(
        MAIN_ANALYSIS / "evaluation_episode_metrics.csv",
        "Main evaluation metrics",
    )
    return pd.read_csv(path)


# ---------------------------------------------------------------- round level


def _filter_rounds(
    stream: Any,
    game: str,
    condition: str,
    seed: int,
    *,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Stream a round-level CSV and keep one run's rows."""
    chunks = []
    for chunk in pd.read_csv(stream, chunksize=400_000, usecols=ROUND_COLUMNS):
        mask = (
            (chunk["game"] == game)
            & (chunk["configuration"] == condition)
            & (chunk["seed"] == seed)
        )
        part = chunk.loc[mask]
        if not part.empty:
            chunks.append(part)
            if max_rows is not None and sum(len(c) for c in chunks) >= max_rows:
                break
    if not chunks:
        return pd.DataFrame(columns=ROUND_COLUMNS)
    return pd.concat(chunks, ignore_index=True)


def scan_main_rounds(game: str, condition: str, seed: int) -> pd.DataFrame:
    """Extract one Main run's 50,000 round records from the raw zip.

    This streams the 792 MB CSV member inside the zip and keeps only the
    selected run — roughly 15-30 s on a typical machine.  Callers should cache
    the result (e.g. ``st.cache_data``).
    """
    _require(MAIN_RAW_ZIP, "Main raw round log zip")
    with zipfile.ZipFile(MAIN_RAW_ZIP) as zf:
        with zf.open(MAIN_TRAINING_MEMBER) as fh:
            return _filter_rounds(fh, game, condition, seed)


def scan_main_evaluation_rounds(game: str, condition: str, seed: int) -> pd.DataFrame:
    """Extract one Main run's frozen-policy evaluation rounds (10 x 100)."""
    _require(MAIN_RAW_ZIP, "Main raw round log zip")
    with zipfile.ZipFile(MAIN_RAW_ZIP) as zf:
        with zf.open(MAIN_EVAL_MEMBER) as fh:
            return _filter_rounds(fh, game, condition, seed)


def scan_pilot_rounds(game: str, condition: str, seed: int) -> pd.DataFrame:
    """Extract one Pilot run's round records from the raw CSV (Git LFS)."""
    _require(PILOT_RAW_CSV, "Pilot raw round log")
    if _is_lfs_pointer(PILOT_RAW_CSV):
        raise ReplayDataError(
            "Pilot raw round log is a Git LFS pointer in this checkout; "
            "run `git lfs pull` to download the real CSV."
        )
    with PILOT_RAW_CSV.open("rb") as fh:
        return _filter_rounds(fh, game, condition, seed)


def load_main_policy_snapshots(
    game: str, condition: str, seed: int
) -> pd.DataFrame:
    """Greedy policy snapshots (every 5 episodes) for one Main run.

    Long format: one row per (snapshot_episode, agent, state) decision.
    Snapshots record *decisions only* — they are not Q-table histories.
    """
    _require(MAIN_RAW_ZIP, "Main raw round log zip")
    with zipfile.ZipFile(MAIN_RAW_ZIP) as zf:
        with zf.open(MAIN_SNAPSHOT_MEMBER) as fh:
            df = pd.read_csv(fh)
    mask = (
        (df["game"] == game)
        & (df["configuration"] == condition)
        & (df["seed"] == seed)
    )
    return df.loc[mask].reset_index(drop=True)


# ------------------------------------------------------------- final Q-tables


def load_main_final_q_tables(
    game: str, condition: str, seed: int
) -> dict[str, np.ndarray] | None:
    """Load the *final* (episode-500) Q-tables for one Main run.

    These are end-of-training artifacts only.  They are NOT intermediate
    snapshots and must be labelled as such wherever displayed.
    """
    if not MAIN_QTABLE_DIR.exists():
        return None
    run_name = f"{game}_{condition}_seed_{seed}"
    out: dict[str, np.ndarray] = {}
    for agent in ("agent_1", "agent_2"):
        path = MAIN_QTABLE_DIR / f"{run_name}_{agent}_q_table.npy"
        if not path.exists():
            return None
        out[agent] = np.load(path, allow_pickle=False)
    return out


def available_seeds(dataset: str) -> list[int]:
    """Seeds present in a dataset's run summaries."""
    df = load_run_summaries(dataset)
    return sorted(int(s) for s in df["seed"].unique())


def available_games(dataset: str) -> list[str]:
    df = load_run_summaries(dataset)
    return sorted(df["game"].unique().tolist())


def available_conditions(dataset: str) -> list[str]:
    df = load_run_summaries(dataset)
    return sorted(df["configuration"].unique().tolist())
