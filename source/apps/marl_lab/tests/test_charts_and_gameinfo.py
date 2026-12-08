"""Tests for MARL Lab chart builders and game-theory panel."""
import numpy as np
import pandas as pd
import pytest

from marl_lab import charts, config, gameinfo


def test_q_table_heatmap_shape_and_markers():
    q = np.arange(10, dtype=float).reshape(5, 2)
    fig = charts.q_table_heatmap(q, title="t")
    assert fig.data[0].z.shape == (5, 2)
    # One star annotation per state marking the greedy action.
    stars = [a for a in fig.layout.annotations if a.text == "★"]
    assert len(stars) == 5
    # Greedy marker for row 0 (values 0,1 → action 1 at x=1).
    assert stars[0].x == 1
    with pytest.raises(ValueError):
        charts.q_table_heatmap(np.zeros((4, 2)), title="bad")


def test_payoff_matrix_figure_uses_real_payoffs():
    fig = charts.payoff_matrix_figure("prisoners_dilemma")
    z = np.array(fig.data[0].z)
    assert z.shape == (2, 2)
    # Welfare shading: (C,C)=6 max for PD.
    assert z.max() == 6
    fig2 = charts.payoff_matrix_figure("hawk_dove", highlight=(0, 1))
    assert len(fig2.layout.annotations) >= 1


def test_epsilon_schedule_values():
    fig = charts.epsilon_schedule_figure("asymmetric_a", 100)
    e1 = np.array(fig.data[0].y)
    e2 = np.array(fig.data[1].y)
    assert np.allclose(e1, 0.50) and np.allclose(e2, 0.10)

    fig = charts.epsilon_schedule_figure("decaying", 500)
    e1 = np.array(fig.data[0].y)
    assert e1[0] == pytest.approx(0.55)
    assert e1[-1] == pytest.approx(0.05)
    assert e1[250] == pytest.approx(0.30, abs=0.01)

    fig = charts.epsilon_schedule_figure("asymmetric_b", 100)
    assert np.allclose(np.array(fig.data[0].y), 0.10)
    assert np.allclose(np.array(fig.data[1].y), 0.50)


def test_behavior_metrics_per_game():
    assert [c for c, _ in charts.game_behavior_metrics("prisoners_dilemma")] == [
        "cooperation_rate", "any_defection_rate"]
    assert "stag_success_rate" in [c for c, _ in charts.game_behavior_metrics("stag_hunt")]
    assert "hawk_hawk_conflict_rate" in [c for c, _ in charts.game_behavior_metrics("hawk_dove")]


def test_reward_curves_and_variability():
    df = pd.DataFrame({
        "episode": range(1, 21),
        "average_reward_agent_1": np.linspace(0, 1, 20),
        "average_reward_agent_2": np.linspace(1, 0, 20),
        "average_social_welfare": np.ones(20) * 2,
    })
    fig = charts.reward_curves(df)
    assert len(fig.data) == 3
    var = charts.reward_variability_figure(df, title="v")
    assert len(var.data) == 3


def test_comparison_bars_with_ci():
    df = pd.DataFrame([
        {"configuration": "symmetric", "mean_x": 1.0,
         "ci95_lower_x": 0.9, "ci95_upper_x": 1.1},
        {"configuration": "asymmetric_a", "mean_x": 2.0,
         "ci95_lower_x": 1.8, "ci95_upper_x": 2.2},
    ])
    fig = charts.comparison_bars(df, "x", title="t")
    assert len(fig.data) == 2
    with pytest.raises(ValueError):
        charts.comparison_bars(df, "missing_metric", title="t")


def test_game_theory_summary_matches_known_equilibria():
    pd_summary = gameinfo.game_theory_summary("prisoners_dilemma")
    assert pd_summary["pure_nash"] == [("Defect", "Defect")]
    assert pd_summary["mixed_nash"] is None
    assert pd_summary["max_social_welfare"] == 6

    sh = gameinfo.game_theory_summary("stag_hunt")
    assert set(sh["pure_nash"]) == {("Stag", "Stag"), ("Hare", "Hare")}
    assert sh["mixed_nash"]["player1"]["Stag"] == pytest.approx(0.75)

    hd = gameinfo.game_theory_summary("hawk_dove")
    assert set(hd["pure_nash"]) == {("Hawk", "Dove"), ("Dove", "Hawk")}
    assert hd["mixed_nash"]["player1"]["Hawk"] == pytest.approx(2 / 3, abs=1e-6)


def test_state_labels_cover_all_states():
    assert set(config.STATE_LABELS) == {0, 1, 2, 3, 4}
    assert config.state_to_joint_action(0) is None
    assert config.state_to_joint_action(1) == (0, 0)
    assert config.state_to_joint_action(4) == (1, 1)
