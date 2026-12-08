"""Tests for the MARL Lab animated Game Arena.

The arena must never fabricate anything: outcome keys come from the recorded
joint action, displayed payoffs equal the real environment rewards, the visual
state only advances when ``env.step`` actually succeeds, and reset clears the
previous round's visual state.
"""
import numpy as np
import pytest

from marl_lab import arena, config
from marl_lab.engine import LiveRun
from src.environments import HawkDove, PrisonersDilemma, StagHunt
from src.game_theory.payoff_matrices import GAMES as PAYOFF_GAMES

GAME_KEYS = ["prisoners_dilemma", "hawk_dove", "stag_hunt"]
ENV_CLASSES = {
    "prisoners_dilemma": PrisonersDilemma,
    "hawk_dove": HawkDove,
    "stag_hunt": StagHunt,
}

# Canonical visual outcome key for every joint action, per game.
EXPECTED_KEYS = {
    "prisoners_dilemma": {
        (0, 0): "cooperate_cooperate",
        (0, 1): "cooperate_defect",
        (1, 0): "defect_cooperate",
        (1, 1): "defect_defect",
    },
    "hawk_dove": {
        (0, 0): "hawk_hawk",
        (0, 1): "hawk_dove",
        (1, 0): "dove_hawk",
        (1, 1): "dove_dove",
    },
    "stag_hunt": {
        (0, 0): "stag_stag",
        (0, 1): "stag_hare",
        (1, 0): "hare_stag",
        (1, 1): "hare_hare",
    },
}


def make_run(game="prisoners_dilemma", **kwargs):
    params = dict(game=game, condition="symmetric", seed=0,
                  n_episodes=2, n_rounds=10)
    params.update(kwargs)
    return LiveRun(**params)


# ---------------------------------------------------------------- outcome keys


def test_outcome_key_for_every_action_pair():
    for game in GAME_KEYS:
        for (a1, a2), expected in EXPECTED_KEYS[game].items():
            assert arena.outcome_key(game, a1, a2) == expected


def test_outcome_payoffs_match_matrix():
    for game in GAME_KEYS:
        matrix_key = config.GAMES[game]["matrix_key"]
        payoffs = PAYOFF_GAMES[matrix_key]["payoffs"]
        for a1 in (0, 1):
            for a2 in (0, 1):
                assert arena.expected_payoffs(game, a1, a2) == (
                    float(payoffs[a1][a2][0]), float(payoffs[a1][a2][1]))
                key = arena.outcome_key(game, a1, a2)
                assert arena.outcome_payoffs(game, key) == (
                    float(payoffs[a1][a2][0]), float(payoffs[a1][a2][1]))


def test_outcome_payoffs_match_real_environment():
    """Displayed payoff must equal what env.step actually returns."""
    for game in GAME_KEYS:
        env = ENV_CLASSES[game]()
        for a1 in (0, 1):
            for a2 in (0, 1):
                env.reset()
                _ns, rewards, _done, _info = env.step(
                    {"agent_1": a1, "agent_2": a2})
                r1, r2 = arena.expected_payoffs(game, a1, a2)
                assert rewards["agent_1"] == r1
                assert rewards["agent_2"] == r2


def test_recorded_rewards_match_outcome_key_payoffs():
    """Over real rounds, the arena's payoff for the outcome key equals the
    rewards the engine recorded."""
    for game in GAME_KEYS:
        run = make_run(game=game, n_episodes=1, n_rounds=25)
        seen = set()
        for _ in range(25):
            rec = run.step_round()
            key = arena.outcome_key(game, rec["action_1"], rec["action_2"])
            r1, r2 = arena.outcome_payoffs(game, key)
            assert rec["reward_1"] == r1
            assert rec["reward_2"] == r2
            seen.add(key)
        # sanity: the run actually exercised the outcome mapping
        assert len(seen) >= 1


# ------------------------------------------------------- simultaneous choice


def test_joint_action_evaluated_together():
    """Both actions are recorded before rewards exist — the pair, not two
    independent evaluations, determines the outcome."""
    run = make_run(n_episodes=1, n_rounds=5)
    for _ in range(5):
        rec = run.step_round()
        # The record carries BOTH actions and BOTH rewards from one env.step.
        assert set(("action_1", "action_2", "reward_1", "reward_2")) <= set(rec)
        key = arena.outcome_key("prisoners_dilemma",
                                rec["action_1"], rec["action_2"])
        r1, r2 = arena.outcome_payoffs("prisoners_dilemma", key)
        assert (rec["reward_1"], rec["reward_2"]) == (r1, r2)


def test_record_carries_q_update_evidence():
    run = make_run(n_episodes=1, n_rounds=3)
    rec = run.step_round()
    s, a1, a2 = rec["state"], rec["action_1"], rec["action_2"]
    # q_after must equal the live table cell right after this single update.
    assert rec["q_after_1"] == pytest.approx(
        run.agent_1.q_table[s, a1])
    assert rec["q_after_2"] == pytest.approx(
        run.agent_2.q_table[s, a2])
    assert rec["next_state"] == 1 + 2 * a1 + a2


# ------------------------------------------------------------- arena view


def test_idle_view_before_first_round():
    run = make_run()
    view = arena.arena_view(run, tick=0)
    assert view["idle"] is True
    assert view["record"] is None
    assert view["outcome"] is None
    html = arena.render_arena(view)
    assert "GAME ARENA" in html
    assert "WELFARE" not in html  # no invented outcome


def test_view_advances_only_on_successful_step():
    run = make_run(n_episodes=1, n_rounds=1)
    v0 = arena.arena_view(run, tick=0)
    assert v0["idle"]
    rec = run.step_round()
    v1 = arena.arena_view(run, tick=1)
    assert v1["idle"] is False
    assert v1["record"] is rec
    assert v1["outcome"] == EXPECTED_KEYS[run.game][
        (rec["action_1"], rec["action_2"])]
    html = arena.render_arena(v1)
    assert f"out-{v1['outcome']}" in html
    # env step for round 2 cannot succeed — run is finished.
    with pytest.raises(RuntimeError):
        run.step_round()
    v2 = arena.arena_view(run, tick=2)
    assert v2["record"] is rec  # visual state did not advance


def test_reset_clears_visual_state():
    run = make_run(n_episodes=1, n_rounds=5)
    run.step_round()
    assert arena.arena_view(run)["idle"] is False
    run.reset()
    view = arena.arena_view(run, tick=99)
    assert view["idle"] is True
    assert view["record"] is None
    assert run.last_record is None
    html = arena.render_arena(view)
    assert "WELFARE" not in html


def test_render_shows_real_record_values():
    run = make_run(game="hawk_dove", n_episodes=1, n_rounds=10)
    rec = None
    for _ in range(10):
        rec = run.step_round()
        if rec["action_1"] == 0 and rec["action_2"] == 1:
            break
    view = arena.arena_view(run, tick=7)
    html = arena.render_arena(view)
    key = view["outcome"]
    # scene carries the outcome class and the recorded rewards verbatim
    assert f"out-{key}" in html
    assert f"A1 {rec['reward_1']:+.0f}" in html
    assert f"A2 {rec['reward_2']:+.0f}" in html
    assert f"WELFARE {rec['reward_1'] + rec['reward_2']:+.0f}" in html
    assert rec["action_name_1"] in html and rec["action_name_2"] in html


# ------------------------------------------------------- explanation honesty


def test_explanation_uses_only_recorded_fields():
    run = make_run(n_episodes=1, n_rounds=3)
    rec = run.step_round()
    view = arena.arena_view(run)
    lines = arena.decision_explanation(view)
    assert any(rec["action_name_1"] in l for l in lines)
    assert any("Q" in l and "→" in l for l in lines)
    # every numeric claim traces back to the record
    assert f"r₁={rec['reward_1']:.0f}" in lines[3]


def test_explanation_handles_missing_fields_replay_style():
    """Historical replay rows lack exploration/Q fields — the explanation must
    say 'not recorded' rather than invent them."""
    minimal = {
        "game": "prisoners_dilemma",
        "state": 0, "action_1": 0, "action_2": 1,
        "action_name_1": "Cooperate", "action_name_2": "Defect",
        "reward_1": 0.0, "reward_2": 5.0,
        # no exploratory_*, no q_*, no next_state — like pilot raw rows
    }
    view = {"game": "prisoners_dilemma", "record": minimal}
    lines = arena.decision_explanation(view)
    assert any("not recorded" in l for l in lines)
    assert any("—" in l for l in lines)
    # and the payoff claim still matches the real matrix
    assert "r₁=0" in lines[3] and "r₂=5" in lines[3]
