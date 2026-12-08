"""MARL Lab — Interactive Learning Environment.

Run from the repository root:

    streamlit run apps/marl_lab/streamlit_app.py

The app reuses the research code in ``src/`` (QLearningAgent, matrix-game
environments, experiment-runner seeding/epsilon schedules, metrics and
policy snapshots) for LIVE TRAINING, and reads the verified Main/Pilot
artifacts for EXPERIMENT REPLAY.  See apps/marl_lab/README.md.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

# Make ``src`` (repo root) and the ``marl_lab`` package importable regardless
# of launch directory.
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parents[1]
for _p in (str(REPO_ROOT), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from marl_lab import arena, charts, config, engine as engine_mod, gameinfo, replay

# Identical figures rendered on different tabs would otherwise share an
# auto-generated element ID; give every chart a unique, deterministic key.
_plotly_chart = st.plotly_chart
_pc_counter = iter(range(10_000))


def _pc(fig, *args, **kwargs):
    kwargs.setdefault("key", f"marl_lab_chart_{next(_pc_counter)}")
    return _plotly_chart(fig, *args, **kwargs)


st.plotly_chart = _pc

st.set_page_config(
    page_title="MARL Lab — Interactive Learning Environment",
    page_icon="🧪",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("MARL Lab — Interactive Learning Environment")
st.caption(
    "*The Role of Exploration Symmetry in Independent Multi-Agent Q-Learning* — "
    "two independent tabular Q-learning agents (5×2 Q-tables, Memory-One states) "
    "interacting in repeated 2×2 matrix games."
)

with st.expander("About the three result labels", expanded=False):
    st.markdown(
        """
        - **LIVE DEMONSTRATION** — agents trained in your browser session using the
          real project code. Demonstration runs are *not* part of the official
          240-run Main Experiment.
        - **MAIN EXPERIMENT** — verified artifacts of `main_20261201_052719`
          (3 games × 4 conditions × 20 seeds × 500 episodes × 100 rounds).
        - **PILOT EXPERIMENT** — historical pilot data (seeds 0–4, 60 runs).
          Pilot and Main data are never pooled.
        """
    )

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _episode_metrics_cached(dataset: str) -> pd.DataFrame:
    return replay.load_episode_metrics(dataset)


@st.cache_data(show_spinner=False)
def _run_summaries_cached(dataset: str) -> pd.DataFrame:
    return replay.load_run_summaries(dataset)


@st.cache_data(show_spinner=False)
def _condition_summaries_cached(dataset: str) -> pd.DataFrame:
    return replay.load_condition_summaries(dataset)


@st.cache_data(show_spinner=False)
def _eval_metrics_cached() -> pd.DataFrame:
    return replay.load_evaluation_metrics()


@st.cache_data(show_spinner="Scanning raw round log (may take ~30 s)…")
def _main_rounds_cached(game: str, condition: str, seed: int) -> pd.DataFrame:
    return replay.scan_main_rounds(game, condition, seed)


@st.cache_data(show_spinner="Scanning raw round log…")
def _main_eval_rounds_cached(game: str, condition: str, seed: int) -> pd.DataFrame:
    return replay.scan_main_evaluation_rounds(game, condition, seed)


@st.cache_data(show_spinner="Scanning pilot raw log…")
def _pilot_rounds_cached(game: str, condition: str, seed: int) -> pd.DataFrame:
    return replay.scan_pilot_rounds(game, condition, seed)


@st.cache_data(show_spinner="Loading policy snapshots…")
def _main_snapshots_cached(game: str, condition: str, seed: int) -> pd.DataFrame:
    return replay.load_main_policy_snapshots(game, condition, seed)


def _dataset_guard(dataset: str) -> bool:
    """Return True if the dataset's core files are usable; else show warnings."""
    status = replay.dataset_status()[dataset]
    problems = []
    for key in ("episode_metrics_status", "run_summary"):
        if status.get(key) == "missing":
            problems.append(f"{key} missing")
        elif status.get(key) == "lfs-pointer":
            problems.append(f"{key} is a Git LFS pointer (run `git lfs pull`)")
    if status.get("raw_csv") == "lfs-pointer":
        st.warning(
            "Pilot raw round log is a Git LFS pointer in this checkout — "
            "round-level replay unavailable until `git lfs pull` is run. "
            "Episode-level metrics still work."
        )
    elif status.get("raw_csv") == "missing":
        st.warning("Pilot raw round log not found — round-level replay unavailable.")
    for p in problems:
        if "episode" in p or "run_summary" in p:
            st.error(f"{dataset.upper()} dataset problem: {p}")
            return False
    return True


def _fmt(x, digits=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{digits}f}"


# ---------------------------------------------------------------------------
# Tab 1 — Live Training
# ---------------------------------------------------------------------------


def _live_engine() -> engine_mod.LiveRun:
    """Return the session's LiveRun, rebuilding when settings change."""
    params = st.session_state["live_params"]
    key = tuple(params.values())
    existing = st.session_state.get("live_engine")
    if existing is None or st.session_state.get("live_key") != key:
        try:
            run = engine_mod.LiveRun(
                game=params["game"],
                condition=params["condition"],
                seed=int(params["seed"]),
                alpha=float(params["alpha"]),
                gamma=float(params["gamma"]),
                n_episodes=int(params["episodes"]),
                n_rounds=int(params["rounds"]),
            )
        except ValueError as exc:
            st.error(f"Invalid demonstration settings: {exc}")
            st.stop()
        st.session_state["live_engine"] = run
        st.session_state["live_key"] = key
        st.session_state["live_version"] = st.session_state.get("live_version", 0) + 1
        st.session_state["live_playing"] = False
        if existing is not None:
            st.info("Settings changed — started a new LIVE DEMONSTRATION run.")
    return st.session_state["live_engine"]


def tab_live() -> None:
    official = config.official_defaults()
    specs = config.condition_specs()

    with st.expander("Run configuration — LIVE DEMONSTRATION", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            game = st.selectbox(
                "Game", list(config.GAMES),
                format_func=lambda g: config.GAMES[g]["display"],
                key="lv_game",
            )
            condition = st.selectbox(
                "Exploration condition", config.CONDITION_ORDER,
                format_func=lambda c: config.CONDITION_LABELS[c],
                key="lv_condition",
            )
            st.caption(config.CONDITION_DESCRIPTIONS[condition])
        with c2:
            seed = st.number_input("Random seed", 0, 10_000, 0, key="lv_seed")
            st.caption("Official Main seeds: 0–19 · Pilot seeds: 0–4")
        with c3:
            alpha = st.number_input(
                "Learning rate α", 0.001, 1.0, float(official["alpha"]),
                step=0.01, format="%.3f", key="lv_alpha",
            )
            gamma = st.number_input(
                "Discount γ", 0.0, 1.0, float(official["gamma"]),
                step=0.01, format="%.3f", key="lv_gamma",
            )
        with c4:
            episodes = st.number_input(
                "Episodes", 1, 2000, int(official["n_episodes"]), key="lv_episodes",
            )
            rounds = st.number_input(
                "Rounds / episode", 1, 1000, int(official["n_rounds"]), key="lv_rounds",
            )
            speed = st.select_slider(
                "Playback speed (rounds/s during Play — each round animates)",
                options=[0.5, 1, 2, 5, 10, 25], value=5.0, key="lv_speed",
            )

        is_official = (
            game in official["games"]
            and alpha == official["alpha"] and gamma == official["gamma"]
            and episodes == official["n_episodes"]
            and rounds == official["n_rounds"]
        )
        if is_official:
            st.success(
                "Official Main Experiment hyperparameters "
                f"(α={official['alpha']}, γ={official['gamma']}, "
                f"{official['n_episodes']} ep × {official['n_rounds']} rounds)."
            )
        else:
            st.info(
                "Demonstration settings differ from the official experiment "
                f"(α={official['alpha']}, γ={official['gamma']}, "
                f"{official['n_episodes']} ep × {official['n_rounds']} rounds)."
            )

    st.session_state["live_params"] = {
        "game": game, "condition": condition, "seed": int(seed),
        "alpha": float(alpha), "gamma": float(gamma),
        "episodes": int(episodes), "rounds": int(rounds),
    }

    # ---- transport controls -------------------------------------------------
    engine = _live_engine()
    t1, t2, t3, t4, t5, t6, t7 = st.columns(7)
    with t1:
        if st.button("⏮ Reset", use_container_width=True):
            engine.reset()
            st.session_state["live_version"] = st.session_state.get("live_version", 0) + 1
            st.session_state["live_playing"] = False
            st.session_state.pop("live_next_due", None)
            st.rerun()
    with t2:
        if st.button("Step round", use_container_width=True, disabled=engine.finished):
            try:
                engine.step_round()
            except RuntimeError:
                pass
            st.rerun()
    with t3:
        if st.button("Step episode", use_container_width=True, disabled=engine.finished):
            engine.step_episode()
            st.rerun()
    with t4:
        if st.button("Run 10 ep", use_container_width=True, disabled=engine.finished):
            engine.run_episodes(10)
            st.rerun()
    with t5:
        if st.button("Run 50 ep", use_container_width=True, disabled=engine.finished):
            engine.run_episodes(50)
            st.rerun()
    with t6:
        if st.button("Run 100 ep", use_container_width=True, disabled=engine.finished):
            engine.run_episodes(100)
            st.rerun()
    with t7:
        playing = st.session_state.get("live_playing", False)
        if playing:
            if st.button("⏸ Pause", use_container_width=True):
                st.session_state["live_playing"] = False
                st.session_state.pop("live_next_due", None)
                st.rerun()
        else:
            if st.button("▶ Play", use_container_width=True, disabled=engine.finished):
                st.session_state["live_playing"] = True
                st.session_state["live_next_due"] = time.time()
                st.rerun()

    # NOTE: Play/Pause only toggles ``live_playing`` here.  The actual
    # round-advance happens at the END of tab_live (after every panel has
    # rendered) so each round gets its own animation frame — see below.

    # ---- status ---------------------------------------------------------------
    eps1, eps2 = engine.epsilon_now()
    eps_episode = min(engine.current_episode + 1, engine.n_episodes)
    if engine.finished:
        progress = f"{engine.n_episodes}/{engine.n_episodes} episodes completed"
    else:
        progress = (
            f"{engine.completed_episodes}/{engine.n_episodes} episodes completed · "
            f"episode {engine.current_episode + 1}, "
            f"round {engine.round_in_episode}/{engine.n_rounds}"
        )
    st.markdown(
        f"**LIVE DEMONSTRATION** — `{engine.description()}` · "
        f"{progress} · ε(ep {eps_episode}) = ({eps1:.3f}, {eps2:.3f})"
        + (" · ✅ finished" if engine.finished else "")
    )

    # ---- GAME ARENA — LIVE INTERACTION ---------------------------------------
    # Animated scene driven by the real LiveRun record of the latest round.
    # ``tick`` changes every round so the embedded scene restarts its
    # decide → reveal → outcome → learn timeline for each new record.
    st.subheader("GAME ARENA — LIVE INTERACTION")
    arena_tick = (
        engine.completed_episodes * 10_000
        + engine.current_episode * 1_000
        + engine.round_in_episode
    )
    arena_view = arena.arena_view(engine, tick=arena_tick)
    st.components.v1.html(
        arena.render_arena(arena_view), height=700, scrolling=False
    )

    if st.checkbox(
        "Show decision explanation", key="lv_explain", value=False
    ):
        with st.expander("What the agents actually did this round", expanded=True):
            for line in arena.decision_explanation(arena_view):
                st.markdown(f"- {line}")

    last = engine.last_record
    gkey = engine.game
    payoff_fig = charts.payoff_matrix_figure(
        gkey, highlight=(last["action_1"], last["action_2"]) if last else None
    )
    info = gameinfo.game_theory_summary(gkey)

    # Q-table history inspector (placed above the agent panels).  Defaults to
    # the latest completed-episode snapshot and keeps tracking it while the
    # user hasn't manually picked an older one; older snapshots stay selectable.
    q_hist = engine.q_table_history
    q_key = f"lv_q_idx_v{st.session_state.get('live_version', 0)}"
    q_idx = None
    if q_hist:
        n_hist = len(q_hist)
        stored = st.session_state.get(q_key)
        last_len = st.session_state.get("lv_q_hist_len", 0)
        # Track the newest snapshot only while the selection is untouched or
        # was already on the previous latest; a manual older pick is preserved.
        if stored is None or (last_len > 0 and stored == last_len - 1 and n_hist > last_len):
            st.session_state[q_key] = n_hist - 1
        elif stored is not None and stored >= n_hist:
            st.session_state[q_key] = n_hist - 1
        q_idx = st.selectbox(
            "Inspect Q-tables as of episode",
            options=list(range(n_hist)),
            format_func=lambda i: f"after episode {i + 1}",
            key=q_key,
        )
        st.session_state["lv_q_hist_len"] = n_hist
        st.caption(
            f"Showing the recorded snapshot at the **end of episode {q_idx + 1}**. "
            "The live Q-table keeps updating from real `agent.update` calls during "
            "the episode in progress — pick an earlier episode to compare history."
        )
    else:
        st.session_state["lv_q_hist_len"] = 0

    # ---- game environment + agents --------------------------------------------
    env_col, a1_col, a2_col = st.columns([1.1, 1, 1])
    with env_col:
        st.subheader("Game environment")
        st.plotly_chart(payoff_fig, use_container_width=True)
        st.caption(
            "Rows = Agent 1 actions, columns = Agent 2 actions. "
            "Cell shading = social welfare (r₁ + r₂); ● marks the latest joint action."
        )
        if last:
            st.markdown(
                f"**State** `{config.STATE_LABELS.get(last['state'], last['state'])}`\n\n"
                f"**Joint action:** ({last['action_name_1']}, {last['action_name_2']})\n\n"
                f"**Rewards:** A1 = {last['reward_1']:.0f} · "
                f"A2 = {last['reward_2']:.0f} · "
                f"**welfare = {last['reward_1'] + last['reward_2']:.0f}**"
            )
        else:
            st.markdown("Press **Step round** or **Play** to begin.")

    agent_names = info["player1_actions"], info["player2_actions"]

    def _agent_panel(col, agent_num, eps, last_rec, expl, q_hist_idx):
        """One bordered agent card: identity, latest decision, live Q-table."""
        is_a1 = agent_num == 1
        name_key = "action_name_1" if is_a1 else "action_name_2"
        rew_key = "reward_1" if is_a1 else "reward_2"
        color = charts.AGENT_COLORS["agent_1" if is_a1 else "agent_2"]
        with col:
            with st.container(border=True):
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:8px'>"
                    f"<span style='width:10px;height:10px;border-radius:50%;"
                    f"background:{color};display:inline-block'></span>"
                    f"<b>AGENT {agent_num}</b></div>",
                    unsafe_allow_html=True,
                )
                st.caption(f"ε = {eps:.3f} · state s{engine.state}")
                if last_rec is not None:
                    aname = last_rec[name_key]
                    reward = last_rec[rew_key]
                    if expl is True:
                        sel = "explore"
                    elif expl is False:
                        sel = "greedy"
                    else:
                        sel = "—"
                    m1, m2 = st.columns(2)
                    with m1:
                        st.metric("Action", aname, delta=sel, delta_color="off")
                    with m2:
                        st.metric("Reward", f"{reward:.0f}")
                    # Greedy action for the *current* state (deterministic argmax).
                    g1, g2 = engine.greedy_actions(engine.state)
                    greedy = g1 if is_a1 else g2
                    gname = agent_names[0 if is_a1 else 1][greedy]
                    st.caption(
                        f"Greedy action for s{engine.state}: **{gname}** · "
                        "Q-values update only from real env.step → agent.update calls."
                    )
                else:
                    st.metric("Action", "—")
                    st.metric("Reward", "—")
                    st.caption("Waiting for the first round.")

                if q_hist_idx is not None and engine.q_table_history:
                    q1, q2 = engine.q_table_history[q_hist_idx]
                    q = q1 if is_a1 else q2
                    fig_title = (
                        f"Q-table — SNAPSHOT end of episode {q_hist_idx + 1} "
                        "(★ = greedy policy then)"
                    )
                    highlight = None
                else:
                    q1, q2 = engine.q_tables()
                    q = q1 if is_a1 else q2
                    fig_title = (
                        f"Q-table — LIVE Agent {agent_num} "
                        "(◆ = cell updated last round)"
                    )
                    highlight = (
                        (int(last["state"]),
                         int(last["action_1" if is_a1 else "action_2"]))
                        if last is not None else None
                    )
                st.plotly_chart(
                    charts.q_table_heatmap(
                        q, title=fig_title,
                        action_names=agent_names[0 if is_a1 else 1],
                        highlight_cell=highlight,
                    ),
                    use_container_width=True,
                )

    exp1, exp2 = engine.last_exploration
    _agent_panel(a1_col, 1, eps1, last, exp1, q_idx)
    _agent_panel(a2_col, 2, eps2, last, exp2, q_idx)

    # ---- analytics ------------------------------------------------------------
    st.subheader("Learning analytics")
    if engine.episode_metrics:
        mdf = pd.DataFrame(engine.episode_metrics)
        avail = [c for c in mdf.columns if c.startswith(("average_", "cooperation", "any_", "coordination", "stag_", "hare_", "anti_", "hawk_", "epsilon"))]
        chosen = st.multiselect(
            "Metrics to display",
            options=avail,
            default=["average_reward_agent_1", "average_reward_agent_2", "average_social_welfare"],
            key="lv_metrics",
        )
        if chosen:
            st.plotly_chart(
                charts.reward_curves(mdf, metrics=chosen, title="LIVE DEMONSTRATION — episode metrics"),
                use_container_width=True,
            )
        gcol1, gcol2 = st.columns(2)
        with gcol1:
            st.plotly_chart(
                charts.behavior_figure(mdf, gkey, title=f"{config.GAMES[gkey]['display']} — behaviour rates"),
                use_container_width=True,
            )
        with gcol2:
            st.plotly_chart(
                charts.reward_variability_figure(mdf, title="Reward variability (rolling σ, window=10)"),
                use_container_width=True,
            )
        e1, e2 = st.columns(2)
        with e1:
            st.plotly_chart(
                charts.epsilon_schedule_figure(condition, engine.n_episodes,
                                               title="Planned ε schedule"),
                use_container_width=True,
            )
        with e2:
            if "epsilon_1" in mdf.columns:
                st.plotly_chart(
                    charts.reward_curves(mdf[["episode", "epsilon_1", "epsilon_2"]],
                                         metrics=["epsilon_1", "epsilon_2"],
                                         title="Recorded ε per episode"),
                    use_container_width=True,
                )
        if len(engine.policy_snapshots) >= 2:
            from src.training.policy_snapshots import snapshots_to_policy_change_frequency

            pcf = snapshots_to_policy_change_frequency(engine.policy_snapshots)
            st.caption(
                f"Greedy-policy change frequency (every 5 episodes, "
                f"{len(engine.policy_snapshots)} snapshots): **{_fmt(pcf)}** "
                "— mean fraction of the 10 policy decisions that changed "
                "between consecutive snapshots."
            )
        elif engine.policy_snapshots:
            st.caption("Policy snapshots recorded every 5 episodes; need ≥2 for change frequency.")
    else:
        st.info("No completed episodes yet — step or play to generate metrics.")

    # ---- Play advancement -----------------------------------------------------
    # Runs LAST so every round gets a fully rendered frame (and therefore a
    # fresh arena animation).  One env round per tick; pacing is wall-clock
    # via ``live_next_due``.  If rendering falls behind the schedule we rebase
    # rather than burst multiple rounds into one frame.
    if st.session_state.get("live_playing"):
        if engine.finished:
            st.session_state["live_playing"] = False
            st.session_state.pop("live_next_due", None)
        else:
            interval = 1.0 / float(speed)
            due = st.session_state.get("live_next_due")
            if due is None:
                due = time.time()
            wait = due - time.time()
            if wait > 0:
                time.sleep(wait)
            try:
                engine.step_round()
            except RuntimeError:
                pass
            nxt = due + interval
            if nxt < time.time():
                nxt = time.time()
            st.session_state["live_next_due"] = nxt
            if engine.finished:
                st.session_state["live_playing"] = False
                st.session_state.pop("live_next_due", None)
            st.rerun()


# ---------------------------------------------------------------------------
# Tab 2 — Experiment Replay
# ---------------------------------------------------------------------------


def _round_replay_section(df: pd.DataFrame, label: str) -> None:
    if df.empty:
        st.warning("No round records found for this run.")
        return
    episodes = sorted(df["episode"].unique().tolist())
    ep = st.selectbox("Episode to inspect", episodes, key=f"rep_ep_{label}")
    sub = df[df["episode"] == ep].sort_values("round")
    st.plotly_chart(
        charts.round_timeline(sub, title=f"{label} — episode {ep} round-level record"),
        use_container_width=True,
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Mean reward A1", _fmt(sub["reward_1"].mean()))
    m2.metric("Mean reward A2", _fmt(sub["reward_2"].mean()))
    m3.metric("Mean welfare", _fmt((sub["reward_1"] + sub["reward_2"]).mean()))
    with st.expander(f"Raw round records — episode {ep} ({len(sub)} rows)"):
        st.dataframe(sub.reset_index(drop=True), use_container_width=True, height=300)


def tab_replay() -> None:
    st.header("Experiment Replay")
    st.caption(
        "Inspect verified artifacts from completed experiments. Round-level "
        "records are the actual logged actions/rewards — nothing is "
        "interpolated. Historical Q-tables exist only as final episode-500 "
        "snapshots for Main runs; intermediate Q-tables were not recorded."
    )

    datasets = {
        "main": "MAIN EXPERIMENT — main_20261201_052719 (240 runs, seeds 0–19)",
        "pilot": "PILOT EXPERIMENT — pilot_20261129_233842 / corrected metrics (60 runs, seeds 0–4)",
    }
    dataset = st.radio(
        "Dataset", options=list(datasets),
        format_func=lambda d: datasets[d], horizontal=True, key="rep_dataset",
    )
    badge = "MAIN EXPERIMENT" if dataset == "main" else "PILOT EXPERIMENT"
    st.markdown(f"### {badge}")
    if not _dataset_guard(dataset):
        st.stop()

    runs = _run_summaries_cached(dataset)
    games = sorted(runs["game"].unique())
    conds = sorted(runs["configuration"].unique())
    seeds = sorted(int(s) for s in runs["seed"].unique())

    f1, f2, f3 = st.columns(3)
    with f1:
        rgame = st.selectbox("Game", games, format_func=lambda g: config.GAMES.get(g, {}).get("display", g), key="rep_game")
    with f2:
        rcond = st.selectbox("Condition", conds, format_func=lambda c: config.CONDITION_LABELS.get(c, c), key="rep_cond")
    with f3:
        rseed = st.selectbox("Seed", seeds, key="rep_seed")

    ep_df = _episode_metrics_cached(dataset)
    ep_df = ep_df[
        (ep_df["game"] == rgame) & (ep_df["configuration"] == rcond) & (ep_df["seed"] == rseed)
    ].sort_values("episode")
    if ep_df.empty:
        st.error("No episode metrics for this selection.")
        st.stop()

    max_ep = int(ep_df["episode"].max())
    ep_range = st.slider("Episode range", 1, max_ep, (1, max_ep), key="rep_ep_range")
    view = ep_df[(ep_df["episode"] >= ep_range[0]) & (ep_df["episode"] <= ep_range[1])]

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            charts.reward_curves(view, title=f"{badge} — agent rewards (seed {rseed})"),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            charts.reward_curves(
                view, metrics=["average_social_welfare"],
                title=f"{badge} — social welfare",
            ),
            use_container_width=True,
        )
    st.plotly_chart(
        charts.behavior_figure(view, rgame, title=f"{badge} — {config.GAMES[rgame]['display']} behaviour rates"),
        use_container_width=True,
    )
    st.plotly_chart(
        charts.reward_variability_figure(view, title=f"{badge} — reward variability"),
        use_container_width=True,
    )

    # Run-level summary
    run_row = runs[
        (runs["game"] == rgame) & (runs["configuration"] == rcond) & (runs["seed"] == rseed)
    ]
    if not run_row.empty:
        row = run_row.iloc[0]
        cols = st.columns(4)
        cols[0].metric("Mean r₁", _fmt(row.get("mean_average_reward_agent_1")))
        cols[1].metric("Mean r₂", _fmt(row.get("mean_average_reward_agent_2")))
        cols[2].metric("Mean welfare", _fmt(row.get("mean_average_social_welfare")))
        pcf = row.get("policy_change_frequency")
        cols[3].metric(
            "Policy-change freq.",
            _fmt(pcf) if pd.notna(pcf) else "unavailable",
        )
        if dataset == "pilot":
            st.caption("Pilot runs have no policy snapshots — change frequency unavailable.")

    # Epsilon schedule (recorded values in the metrics table)
    if {"epsilon_1", "epsilon_2"} <= set(ep_df.columns):
        st.plotly_chart(
            charts.reward_curves(
                ep_df[["episode", "epsilon_1", "epsilon_2"]],
                metrics=["epsilon_1", "epsilon_2"],
                title=f"{badge} — recorded ε per episode",
            ),
            use_container_width=True,
        )

    # ---- round-level replay ---------------------------------------------------
    st.subheader("Round-level replay")
    if dataset == "main":
        st.caption(
            "Loads this run's 50,000 round records from the verified raw zip "
            "(~15–30 s first time; cached afterwards)."
        )
        if st.button("Load training round records", key="rep_load_main"):
            st.session_state["rep_rounds"] = ((dataset, rgame, rcond, rseed), _main_rounds_cached(rgame, rcond, rseed))
        cached = st.session_state.get("rep_rounds")
        df = cached[1] if cached and cached[0] == (dataset, rgame, rcond, rseed) else None
        if df is not None and not df.empty:
            _round_replay_section(df, badge)

        st.markdown("**Frozen-policy evaluation (ε = 0, 10 episodes × 100 rounds)**")
        ev = _eval_metrics_cached()
        ev = ev[
            (ev["game"] == rgame) & (ev["configuration"] == rcond) & (ev["seed"] == rseed)
        ].sort_values("episode")
        if not ev.empty:
            st.plotly_chart(
                charts.reward_curves(ev, title=f"{badge} — evaluation rewards (ε=0)"),
                use_container_width=True,
            )
            if st.button("Load evaluation round records", key="rep_load_eval"):
                st.session_state["rep_eval"] = ((dataset, rgame, rcond, rseed), _main_eval_rounds_cached(rgame, rcond, rseed))
            edf_cached = st.session_state.get("rep_eval")
            edf = edf_cached[1] if edf_cached and edf_cached[0] == (dataset, rgame, rcond, rseed) else None
            if edf is not None and not edf.empty:
                _round_replay_section(edf, f"{badge} EVAL")

        # Final Q-tables — explicitly labelled
        st.markdown("**Final Q-tables (episode 500 only)**")
        st.caption(
            "These `.npy` artifacts are end-of-training snapshots. Intermediate "
            "per-episode Q-tables were not recorded for the Main Experiment, so "
            "they cannot be shown for earlier episodes."
        )
        qts = replay.load_main_final_q_tables(rgame, rcond, rseed)
        if qts:
            qa, qb = st.columns(2)
            with qa:
                st.plotly_chart(
                    charts.q_table_heatmap(qts["agent_1"], title="Agent 1 — FINAL Q-table (ep 500)"),
                    use_container_width=True,
                )
            with qb:
                st.plotly_chart(
                    charts.q_table_heatmap(qts["agent_2"], title="Agent 2 — FINAL Q-table (ep 500)"),
                    use_container_width=True,
                )
        else:
            st.info("Final Q-table artifacts not found for this run.")

        # Policy snapshots
        st.markdown("**Greedy policy snapshots (every 5 episodes)**")
        st.caption(
            "Snapshots record the greedy *decisions* (10 per snapshot) only — "
            "not Q-values. Shown is the latest recorded snapshot."
        )
        try:
            snaps = _main_snapshots_cached(rgame, rcond, rseed)
            if not snaps.empty:
                st.plotly_chart(
                    charts.snapshot_policy_grid(snaps, rgame), use_container_width=True
                )
                st.caption(f"{len(snaps['snapshot_episode'].unique())} snapshots available for this run.")
            else:
                st.info("No policy snapshots for this run.")
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Policy snapshots unavailable: {exc}")
    else:
        st.caption(
            "Pilot round records stream from `results/raw/pilot_full_20261129_233842.csv` "
            "(Git LFS). Pilot runs have no policy snapshots, no ε=0 evaluation, "
            "and no saved Q-tables — those metrics are unavailable by design."
        )
        if st.button("Load pilot round records", key="rep_load_pilot"):
            st.session_state["rep_rounds"] = ((dataset, rgame, rcond, rseed), _pilot_rounds_cached(rgame, rcond, rseed))
        cached = st.session_state.get("rep_rounds")
        df = cached[1] if cached and cached[0] == (dataset, rgame, rcond, rseed) else None
        if df is not None and not df.empty:
            _round_replay_section(df, badge)


# ---------------------------------------------------------------------------
# Tab 3 — Comparison Laboratory
# ---------------------------------------------------------------------------


def tab_comparison() -> None:
    st.header("Comparison Laboratory")
    st.caption(
        "Compare the four exploration conditions at the planned average ε = 0.30. "
        "Asymmetric A vs B is a *role reversal*: the same two ε values swap agents. "
        "Differences show how exploration allocation changes the learning interaction — "
        "not which condition is universally better."
    )

    dataset = st.radio(
        "Dataset",
        options=["main", "pilot"],
        format_func=lambda d: "MAIN EXPERIMENT" if d == "main" else "PILOT EXPERIMENT",
        horizontal=True, key="cmp_dataset",
    )
    if not _dataset_guard(dataset):
        st.stop()

    cs = _condition_summaries_cached(dataset)
    runs = _run_summaries_cached(dataset)
    game = st.selectbox(
        "Game", sorted(cs["game"].unique()),
        format_func=lambda g: config.GAMES.get(g, {}).get("display", g), key="cmp_game",
    )
    sub = cs[cs["game"] == game].sort_values("configuration")

    metric_options = {
        "mean_average_reward_agent_1": "Mean reward — Agent 1",
        "mean_average_reward_agent_2": "Mean reward — Agent 2",
        "mean_average_social_welfare": "Mean social welfare",
        "mean_cooperation_rate": "Cooperation rate (PD)",
        "mean_coordination_rate": "Coordination rate (SH)",
        "mean_stag_success_rate": "Stag-Stag rate (SH)",
        "mean_hare_hare_rate": "Hare-Hare rate (SH)",
        "mean_anti_coordination_rate": "Anti-coordination rate (HD)",
        "mean_hawk_hawk_conflict_rate": "Hawk-Hawk conflict rate (HD)",
        "mean_episode_reward_std": "Episode reward variability",
        "mean_policy_change_frequency": "Policy-change frequency",
    }
    avail_metrics = [m for m in metric_options if m in sub.columns and sub[m].notna().any()]
    chosen = st.multiselect(
        "Metrics", avail_metrics,
        default=[m for m in ("mean_average_reward_agent_1", "mean_average_reward_agent_2",
                             "mean_average_social_welfare") if m in avail_metrics],
        format_func=lambda m: metric_options[m], key="cmp_metrics",
    )

    if chosen:
        cols = st.columns(min(len(chosen), 3))
        for i, metric in enumerate(chosen):
            with cols[i % len(cols)]:
                try:
                    st.plotly_chart(
                        charts.comparison_bars(
                            sub, metric,
                            title=f"{config.GAMES.get(game, {}).get('display', game)} — {metric_options[metric]}",
                        ),
                        use_container_width=True,
                    )
                except ValueError as exc:
                    st.info(str(exc))

    # Per-seed detail for reward metrics
    st.markdown("**Per-seed run means** (each point = one seed's mean episode reward)")
    run_sub = runs[runs["game"] == game]
    if not run_sub.empty:
        fig = go.Figure()
        palette = {"symmetric": "#4C9BE8", "asymmetric_a": "#F2A65A",
                   "asymmetric_b": "#7FD1A8", "decaying": "#C77DBA"}
        for cond in sorted(run_sub["configuration"].unique()):
            cdf = run_sub[run_sub["configuration"] == cond].sort_values("seed")
            fig.add_trace(go.Scatter(
                x=cdf["seed"], y=cdf["mean_average_social_welfare"], mode="markers",
                name=config.CONDITION_LABELS.get(cond, cond),
                marker=dict(color=palette.get(cond, "#888"), size=8),
                hovertemplate=f"{cond} seed %{{x}}: %{{y:.3f}}<extra></extra>",
            ))
        fig.update_layout(
            title="Social welfare per seed by condition",
            xaxis_title="seed", yaxis_title="mean welfare", height=340, **charts.DARK_LAYOUT,
        )
        st.plotly_chart(fig, use_container_width=True)

    # Epsilon schedules
    st.markdown("**Planned ε schedules** (all four conditions)")
    n_ep = int(config.official_defaults()["n_episodes"])
    eps_fig = go.Figure()
    styles = {"symmetric": ("#4C9BE8", "ε₁=ε₂=0.30"),
              "asymmetric_a": ("#F2A65A", "A: ε₁=0.50, ε₂=0.10"),
              "asymmetric_b": ("#7FD1A8", "B: ε₁=0.10, ε₂=0.50"),
              "decaying": ("#C77DBA", "decay 0.55→0.05")}
    for cond in config.CONDITION_ORDER:
        e1 = [engine_mod._epsilon_for_episode(
            config.condition_specs()[cond]["epsilon"]["agent_1"], i, n_ep) for i in range(n_ep)]
        e2 = [engine_mod._epsilon_for_episode(
            config.condition_specs()[cond]["epsilon"]["agent_2"], i, n_ep) for i in range(n_ep)]
        color, _ = styles[cond]
        eps_fig.add_trace(go.Scatter(x=list(range(n_ep)), y=e1, name=f"{cond} ε₁", line=dict(color=color, dash="solid", width=1.5)))
        eps_fig.add_trace(go.Scatter(x=list(range(n_ep)), y=e2, name=f"{cond} ε₂", line=dict(color=color, dash="dot", width=1.5)))
    eps_fig.update_layout(
        title="ε per agent per episode — solid = agent 1, dotted = agent 2",
        xaxis_title="episode", yaxis_title="ε", height=380, **charts.DARK_LAYOUT,
    )
    st.plotly_chart(eps_fig, use_container_width=True)
    st.caption(
        "Note the role reversal: `asymmetric_a` and `asymmetric_b` swap which "
        "agent explores more while keeping the same planned average ε = 0.30."
    )


# ---------------------------------------------------------------------------
# Tab 4 — Game Theory
# ---------------------------------------------------------------------------


def tab_game_theory() -> None:
    st.header("Game-Theory Reference")
    st.caption(
        "Stage-game equilibria are *theoretical reference points* — they are not "
        "automatic convergence targets for independent Q-learning in the repeated "
        "game, where policies co-evolve under exploration noise."
    )
    game = st.selectbox(
        "Game", list(config.GAMES),
        format_func=lambda g: config.GAMES[g]["display"], key="gt_game",
    )
    info = gameinfo.game_theory_summary(game)
    meta = config.GAMES[game]

    st.markdown(f"### {meta['display']} — {meta['classification']}")
    a1 = info["player1_actions"]
    a2 = info["player2_actions"]
    st.markdown(
        f"**Agent 1 actions:** {a1[0]} (0), {a1[1]} (1)  \n"
        f"**Agent 2 actions:** {a2[0]} (0), {a2[1]} (1)"
    )
    st.plotly_chart(charts.payoff_matrix_figure(game), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Best responses**")
        for opp, brs in info["best_responses_p1"].items():
            st.markdown(f"- P1 vs P2={opp}: {', '.join(brs)}")
        for opp, brs in info["best_responses_p2"].items():
            st.markdown(f"- P2 vs P1={opp}: {', '.join(brs)}")
    with c2:
        st.markdown("**Pure Nash equilibria**")
        if info["pure_nash"]:
            for p1, p2 in info["pure_nash"]:
                st.markdown(f"- ({p1}, {p2})")
        else:
            st.markdown("None")
        st.markdown("**Mixed Nash equilibrium**")
        if info["mixed_nash"]:
            m = info["mixed_nash"]
            st.markdown(
                "- P1: " + ", ".join(f"{k} w.p. {v:.3f}" for k, v in m["player1"].items())
                + "\n- P2: " + ", ".join(f"{k} w.p. {v:.3f}" for k, v in m["player2"].items())
            )
        else:
            st.markdown("None (interior)")
    with c3:
        st.markdown("**Maximum social welfare**")
        st.metric("Welfare", _fmt(info["max_social_welfare"]))
        for o1, o2 in info["max_welfare_outcomes"]:
            st.markdown(f"- ({o1}, {o2})")

    st.caption(
        "Equilibrium analysis uses `src.game_theory/` (best_response, nash_solver, "
        "welfare_calculator) — the same code that produced the paper's "
        "game-theoretic reference values."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

tab_live_, tab_replay_, tab_cmp_, tab_gt_ = st.tabs(
    ["1 · Live Training", "2 · Experiment Replay", "3 · Comparison Lab", "4 · Game Theory"]
)
with tab_live_:
    tab_live()
with tab_replay_:
    tab_replay()
with tab_cmp_:
    tab_comparison()
with tab_gt_:
    tab_game_theory()

st.divider()
st.caption(
    "MARL Lab · educational demonstration · not part of the official 240-run "
    "Main Experiment results. Built on `src/` — see apps/marl_lab/README.md."
)
