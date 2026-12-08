"""Tests for MARL Lab replay loaders (verified Main/Pilot artifacts)."""
import numpy as np
import pandas as pd
import pytest

from marl_lab import replay


def test_dataset_status_both_present():
    status = replay.dataset_status()
    assert set(status) == {"main", "pilot"}
    assert status["main"]["episode_metrics_status"] == "ok"
    assert status["main"]["raw_zip"] == "ok"
    assert status["main"]["q_tables"] == "ok"


def test_main_episode_metrics_shape_and_filter():
    df = replay.load_episode_metrics("main")
    assert len(df) == 120_000  # 240 runs x 500 episodes
    sub = replay.load_episode_metrics(
        "main", game="prisoners_dilemma", condition="symmetric", seed=0
    )
    assert len(sub) == 500
    assert sub["episode"].min() == 1 and sub["episode"].max() == 500


def test_pilot_main_never_pooled():
    main = replay.load_episode_metrics("main")
    pilot = replay.load_episode_metrics("pilot")
    # Pilot: 60 runs x 500 episodes; seeds only 0-4.
    assert len(pilot) == 30_000
    assert set(pilot["seed"].unique()) <= {0, 1, 2, 3, 4}
    # Main has seeds 0-19 — datasets are disjoint by construction.
    assert set(main["seed"].unique()) == set(range(20))
    assert not pilot.equals(main)


def test_run_and_condition_summaries():
    runs = replay.load_run_summaries("main")
    assert len(runs) == 240
    assert "policy_change_frequency" in runs.columns
    cond = replay.load_condition_summaries("main")
    assert len(cond) == 12  # 3 games x 4 conditions
    pruns = replay.load_run_summaries("pilot")
    assert len(pruns) == 60


def test_evaluation_metrics_main_only():
    ev = replay.load_evaluation_metrics()
    assert len(ev) == 2400  # 240 runs x 10 eval episodes
    assert (ev["epsilon_1"] == 0.0).all() and (ev["epsilon_2"] == 0.0).all()


def test_filter_rounds_synthetic(tmp_path):
    # Build a tiny CSV exercising _filter_rounds' stream filtering.
    rows = []
    for seed in (0, 1):
        for ep in (1, 2):
            for rd in range(1, 4):
                rows.append({
                    "game": "prisoners_dilemma", "configuration": "symmetric",
                    "seed": seed, "episode": ep, "round": rd, "state": 0,
                    "action_1": 0, "action_2": 1, "reward_1": 0, "reward_2": 5,
                    "epsilon_1": 0.3, "epsilon_2": 0.3, "done": rd == 3,
                })
    path = tmp_path / "tiny.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    with path.open("rb") as fh:
        df = replay._filter_rounds(fh, "prisoners_dilemma", "symmetric", 1)
    assert len(df) == 6  # seed 1 only: 2 episodes x 3 rounds
    assert set(df["seed"]) == {1}
    with path.open("rb") as fh:
        empty = replay._filter_rounds(fh, "prisoners_dilemma", "decaying", 0)
    assert empty.empty


def test_scan_main_rounds_real_run():
    """Integration: extract one real run from the verified raw zip."""
    pytest.importorskip("zipfile")
    df = replay.scan_main_rounds("prisoners_dilemma", "symmetric", 0)
    assert len(df) == 50_000  # 500 episodes x 100 rounds
    assert set(df["game"]) == {"prisoners_dilemma"}
    assert set(df["configuration"]) == {"symmetric"}
    assert set(df["seed"]) == {0}
    assert df["episode"].min() == 1 and df["episode"].max() == 500
    # Rewards must be consistent with the payoff matrix.
    from src.game_theory.payoff_matrices import GAMES as PAYOFF_GAMES
    payoffs = PAYOFF_GAMES["Prisoner's Dilemma"]["payoffs"]
    sample = df.head(200)
    for _, row in sample.iterrows():
        assert payoffs[int(row["action_1"])][int(row["action_2"])] == (
            row["reward_1"], row["reward_2"])


def test_main_policy_snapshots_and_final_qtables():
    snaps = replay.load_main_policy_snapshots("prisoners_dilemma", "symmetric", 0)
    assert len(snaps) > 0
    assert set(snaps["snapshot_episode"]) <= set(range(5, 501, 5))
    qts = replay.load_main_final_q_tables("prisoners_dilemma", "symmetric", 0)
    assert qts is not None
    assert qts["agent_1"].shape == (5, 2)
    assert qts["agent_2"].shape == (5, 2)
    assert np.isfinite(qts["agent_1"]).all()


def test_unknown_dataset_rejected():
    with pytest.raises(ValueError):
        replay.load_episode_metrics("bogus")
