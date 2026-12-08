"""Plotly figure builders for MARL Lab.

All functions return ``plotly.graph_objects.Figure`` objects and are kept
free of Streamlit imports so they can be unit-tested directly.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import GAMES, STATE_LABELS, condition_specs, state_to_joint_action

DARK_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font_color="#e6e6e6",
    margin=dict(l=40, r=20, t=40, b=30),
)

AGENT_COLORS = {"agent_1": "#4C9BE8", "agent_2": "#F2A65A"}


def q_table_heatmap(
    q_table: np.ndarray,
    *,
    title: str,
    action_names: list[str] | None = None,
    highlight_cell: tuple[int, int] | None = None,
) -> go.Figure:
    """5x2 Q-table heatmap with greedy-action markers.

    ``highlight_cell`` = (state_index, action_index) draws a diamond marker
    on the cell that was just updated by ``agent.update``.
    """
    q = np.asarray(q_table, dtype=float)
    if q.shape != (5, 2):
        raise ValueError(f"Q-table must have shape (5, 2); got {q.shape}")
    if action_names is None:
        action_names = ["Action 0", "Action 1"]
    x_labels = [f"{i}: {n}" for i, n in enumerate(action_names)]
    y_labels = [f"s{s} — {STATE_LABELS.get(s, '')}" for s in range(5)]

    fig = go.Figure(
        go.Heatmap(
            z=q,
            x=x_labels,
            y=y_labels,
            colorscale="RdBu_r",
            zmid=0.0,
            text=np.round(q, 3),
            texttemplate="%{text}",
            textfont={"size": 11},
            colorbar=dict(title="Q", thickness=12),
            hovertemplate="state %{y}<br>%{x}<br>Q=%{z:.4f}<extra></extra>",
        )
    )
    # Mark greedy action per state with a star annotation layer.
    for s in range(5):
        greedy = int(np.argmax(q[s]))
        fig.add_annotation(
            x=greedy, y=s, text="★", showarrow=False,
            font={"size": 16, "color": "#FFD700"},
        )
    if highlight_cell is not None:
        hs, ha = int(highlight_cell[0]), int(highlight_cell[1])
        if 0 <= hs < 5 and 0 <= ha < len(action_names):
            fig.add_trace(
                go.Scatter(
                    x=[x_labels[ha]], y=[y_labels[hs]], mode="markers",
                    marker=dict(symbol="diamond-open", size=24,
                                color="rgba(0,0,0,0)",
                                line=dict(color="#FFD700", width=3)),
                    hoverinfo="skip", showlegend=False, name="updated",
                )
            )
    fig.update_layout(
        title=title, height=330, **DARK_LAYOUT,
        xaxis=dict(side="top", title="action"),
        yaxis=dict(autorange="reversed", title="state"),
    )
    return fig


def payoff_matrix_figure(game_key: str, highlight: tuple[int, int] | None = None) -> go.Figure:
    """2x2 payoff matrix; rows = Agent 1 actions, cols = Agent 2 actions.

    Cell text shows the (Agent 1, Agent 2) payoff pair; cell shading shows
    social welfare (sum of payoffs).  Axis ticks carry only the action names
    so labels never overlap on laptop-width screens.
    """
    game = GAMES[game_key]["matrix_key"]
    from src.game_theory.payoff_matrices import GAMES as PAYOFF_GAMES

    spec = PAYOFF_GAMES[game]
    names1 = spec["player1_actions"]
    names2 = spec["player2_actions"]
    payoffs = spec["payoffs"]

    welfare = np.array([[p[0] + p[1] for p in row] for row in payoffs])
    fig = go.Figure(
        go.Heatmap(
            z=welfare,
            x=names2,
            y=names1,
            colorscale=[[0, "#123a3a"], [1, "#2E8B74"]],
            showscale=True,
            colorbar=dict(title="welfare", thickness=10, len=0.8),
            text=[
                [f"({payoffs[i][j][0]}, {payoffs[i][j][1]})"
                 for j in range(2)]
                for i in range(2)
            ],
            texttemplate="%{text}",
            textfont={"size": 13, "color": "#e6e6e6"},
            xgap=6,
            ygap=6,
            hovertemplate=(
                "Agent 1: %{y}<br>Agent 2: %{x}<br>"
                "payoffs shown in cell · welfare %{z}<extra></extra>"
            ),
        )
    )
    if highlight is not None:
        i, j = highlight
        fig.add_annotation(
            x=j, y=i, text="●", showarrow=False,
            font={"size": 20, "color": "#FF5252"},
        )
    # Axis titles sit at opposite edges (x bottom, y left) so the title,
    # tick labels and colorbar can never overlap.
    fig.update_layout(
        title=dict(text="Payoff matrix — cell = (r₁, r₂) · shading = welfare",
                   font={"size": 13}),
        height=280,
        **DARK_LAYOUT,
        xaxis=dict(title="Agent 2 action", side="bottom", tickfont={"size": 12}),
        yaxis=dict(autorange="reversed", title="Agent 1 action", tickfont={"size": 12}),
    )
    return fig


def reward_curves(
    df: pd.DataFrame,
    *,
    x: str = "episode",
    metrics: list[str] | None = None,
    title: str = "Episode metrics",
) -> go.Figure:
    """Multi-line episode metric chart from an episode_metrics DataFrame."""
    if metrics is None:
        metrics = [
            "average_reward_agent_1",
            "average_reward_agent_2",
            "average_social_welfare",
        ]
    fig = go.Figure()
    labels = {
        "average_reward_agent_1": "Agent 1 mean reward",
        "average_reward_agent_2": "Agent 2 mean reward",
        "average_social_welfare": "Social welfare",
        "cooperation_rate": "Mutual cooperation rate",
        "any_defection_rate": "Any-defection rate",
        "coordination_rate": "Coordination rate (Stag-Stag + Hare-Hare)",
        "stag_success_rate": "Stag-Stag rate",
        "hare_hare_rate": "Hare-Hare rate",
        "anti_coordination_rate": "Anti-coordination rate (Hawk-Dove / Dove-Hawk)",
        "hawk_hawk_conflict_rate": "Hawk-Hawk conflict rate",
        "epsilon_1": "ε agent 1",
        "epsilon_2": "ε agent 2",
    }
    for col in metrics:
        if col not in df.columns:
            continue
        sub = df[[x, col]].dropna()
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub[x], y=sub[col], mode="lines",
                name=labels.get(col, col),
                line=dict(width=1.4),
                hovertemplate=f"{labels.get(col, col)}: %{{y:.3f}}<extra></extra>",
            )
        )
    fig.update_layout(title=title, height=380, **DARK_LAYOUT, hovermode="x unified")
    return fig


def epsilon_schedule_figure(
    condition: str, n_episodes: int, *, title: str | None = None
) -> go.Figure:
    """Planned epsilon schedule for both agents over episodes."""
    specs = condition_specs()[condition]["epsilon"]
    from src.experiments.experiment_runner import _epsilon_for_episode

    eps = [
        _epsilon_for_episode(specs["agent_1"], i, n_episodes)
        for i in range(n_episodes)
    ]
    eps2 = [
        _epsilon_for_episode(specs["agent_2"], i, n_episodes)
        for i in range(n_episodes)
    ]
    episodes = list(range(n_episodes))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=episodes, y=eps, name="ε agent 1", line=dict(color=AGENT_COLORS["agent_1"], width=2)))
    fig.add_trace(go.Scatter(x=episodes, y=eps2, name="ε agent 2", line=dict(color=AGENT_COLORS["agent_2"], width=2)))
    fig.update_layout(
        title=title or f"Planned ε schedule — {condition}",
        xaxis_title="episode", yaxis_title="ε", height=300, **DARK_LAYOUT,
    )
    return fig


def game_behavior_metrics(game_key: str) -> list[tuple[str, str]]:
    """(column, label) pairs for the game-specific behaviour metrics."""
    if game_key == "prisoners_dilemma":
        return [
            ("cooperation_rate", "Mutual cooperation (C,C)"),
            ("any_defection_rate", "Any defection"),
        ]
    if game_key == "stag_hunt":
        return [
            ("coordination_rate", "Coordination (SS + HH)"),
            ("stag_success_rate", "Stag-Stag"),
            ("hare_hare_rate", "Hare-Hare"),
        ]
    return [
        ("anti_coordination_rate", "Anti-coordination (HD + DH)"),
        ("hawk_hawk_conflict_rate", "Hawk-Hawk conflict"),
    ]


def behavior_figure(df: pd.DataFrame, game_key: str, *, title: str) -> go.Figure:
    """Game-specific behaviour-rate chart for an episode_metrics frame."""
    cols = game_behavior_metrics(game_key)
    present = [(c, l) for c, l in cols if c in df.columns]
    if not present:
        return go.Figure().update_layout(title=title, **DARK_LAYOUT)
    fig = make_subplots(rows=1, cols=len(present), subplot_titles=[l for _, l in present])
    for idx, (col, label) in enumerate(present, start=1):
        sub = df[["episode", col]].dropna()
        fig.add_trace(
            go.Scatter(x=sub["episode"], y=sub[col], mode="lines",
                       name=label, line=dict(width=1.4)),
            row=1, col=idx,
        )
        fig.update_yaxes(range=[0, 1], row=1, col=idx)
    fig.update_layout(title=title, height=340, **DARK_LAYOUT, showlegend=False)
    return fig


def reward_variability_figure(df: pd.DataFrame, *, title: str) -> go.Figure:
    """Rolling std of per-episode mean rewards (window=10)."""
    fig = go.Figure()
    for col, color, name in (
        ("average_reward_agent_1", AGENT_COLORS["agent_1"], "Agent 1"),
        ("average_reward_agent_2", AGENT_COLORS["agent_2"], "Agent 2"),
        ("average_social_welfare", "#7FD1A8", "Social welfare"),
    ):
        if col not in df.columns:
            continue
        s = df.set_index("episode")[col].rolling(10, min_periods=2).std().reset_index()
        fig.add_trace(
            go.Scatter(x=s["episode"], y=s[col], mode="lines", name=name,
                       line=dict(color=color, width=1.4),
                       hovertemplate=f"{name} σ: %{{y:.3f}}<extra></extra>"),
        )
    fig.update_layout(title=title, height=320, **DARK_LAYOUT)
    return fig


def comparison_bars(
    condition_df: pd.DataFrame,
    metric: str,
    *,
    title: str,
) -> go.Figure:
    """Mean ± CI95 bars across seeds for one game (one bar per condition)."""
    mean_col = f"mean_{metric}"
    lo_col = f"ci95_lower_{metric}"
    hi_col = f"ci95_upper_{metric}"
    if mean_col not in condition_df.columns:
        raise ValueError(f"Condition summary lacks {mean_col}")
    fig = go.Figure()
    for _, row in condition_df.iterrows():
        cond = row["configuration"]
        mean = row[mean_col]
        err_hi = err_lo = None
        if lo_col in condition_df.columns and hi_col in condition_df.columns:
            err_lo = np.array([max(0.0, mean - row[lo_col])])
            err_hi = np.array([max(0.0, row[hi_col] - mean)])
        fig.add_trace(
            go.Bar(
                x=[cond], y=[mean], name=cond,
                error_y=dict(type="data", array=err_hi, arrayminus=err_lo,
                             color="#aaa"),
                marker_color="#4C9BE8",
                hovertemplate=f"{cond}: {mean:.3f}<extra></extra>",
            )
        )
    fig.update_layout(title=title, height=340, **DARK_LAYOUT, showlegend=False,
                      yaxis_title=metric.replace("_", " "))
    return fig


def snapshot_policy_grid(
    snapshots: pd.DataFrame, game_key: str
) -> go.Figure:
    """Greedy policy heatmap from long-format policy snapshot rows.

    Rows: snapshot_episode x agent x state -> action.  Displays the *latest*
    snapshot's decisions only.
    """
    if snapshots.empty:
        raise ValueError("No policy snapshots available for this run.")
    latest_ep = int(snapshots["snapshot_episode"].max())
    sub = snapshots[snapshots["snapshot_episode"] == latest_ep]
    pivot = sub.pivot_table(
        index=["agent", "state"], columns=None, values="action", aggfunc="first"
    )
    z = np.zeros((2, 5), dtype=int)
    for agent_idx, agent in enumerate(("agent_1", "agent_2")):
        for state in range(5):
            key = (agent, state)
            if key in pivot.index:
                value = pivot.loc[key]
                if isinstance(value, pd.Series):
                    value = value.iloc[0]
                z[agent_idx, state] = int(value)
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[f"s{s}" for s in range(5)],
            y=["Agent 1", "Agent 2"],
            colorscale=[[0, "#2b2b2b"], [1, "#4C9BE8"]],
            zmin=0, zmax=1,
            text=z, texttemplate="%{text}", textfont={"size": 14, "color": "#fff"},
            colorbar=dict(title="greedy action", thickness=10),
        )
    )
    fig.update_layout(
        title=f"Greedy policy at snapshot episode {latest_ep} "
        "(decisions recorded every 5 episodes)",
        height=240, **DARK_LAYOUT,
        xaxis_title="state", yaxis_title="agent",
    )
    return fig


def round_timeline(df: pd.DataFrame, *, title: str) -> go.Figure:
    """Per-round rewards/actions strip for a replayed episode."""
    if df.empty:
        raise ValueError("No round records to display.")
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        subplot_titles=["Agent 1 reward", "Agent 2 reward", "Joint action (A1×2+A2)"],
        vertical_spacing=0.08,
    )
    fig.add_trace(
        go.Scatter(x=df["round"], y=df["reward_1"], mode="lines",
                   name="r₁", line=dict(color=AGENT_COLORS["agent_1"], width=1)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["round"], y=df["reward_2"], mode="lines",
                   name="r₂", line=dict(color=AGENT_COLORS["agent_2"], width=1)),
        row=2, col=1,
    )
    joint = df["action_1"] * 2 + df["action_2"]
    fig.add_trace(
        go.Scatter(x=df["round"], y=joint, mode="lines",
                   name="joint action", line=dict(color="#7FD1A8", width=1)),
        row=3, col=1,
    )
    fig.update_layout(title=title, height=520, **DARK_LAYOUT, showlegend=False)
    fig.update_yaxes(range=[-0.5, 3.5], row=3, col=1)
    fig.update_xaxes(title_text="round", row=3, col=1)
    return fig
