"""Tests for the MARL Lab live engine (real project classes)."""
import numpy as np
import pytest

from marl_lab import engine as engine_mod
from marl_lab.engine import LiveRun, RecordingRNG
from src.agents.q_learning_agent import QLearningAgent
from src.game_theory.payoff_matrices import GAMES as PAYOFF_GAMES


def make_run(**kwargs):
    params = dict(game="prisoners_dilemma", condition="symmetric", seed=0,
                  n_episodes=3, n_rounds=10)
    params.update(kwargs)
    return LiveRun(**params)


def test_agent_initialization():
    run = make_run()
    assert isinstance(run.agent_1, QLearningAgent)
    assert isinstance(run.agent_2, QLearningAgent)
    assert run.agent_1.q_table.shape == (5, 2)
    assert run.agent_2.q_table.shape == (5, 2)
    assert run.agent_1.alpha == run.alpha == 0.10
    assert run.agent_1.gamma == run.gamma == 0.95


def test_q_tables_independent():
    run = make_run()
    assert run.agent_1.q_table is not run.agent_2.q_table
    run.agent_1.q_table[0, 0] = 99.0
    assert run.agent_2.q_table[0, 0] == 0.0


def test_invalid_params_rejected():
    with pytest.raises(ValueError):
        LiveRun("not_a_game", "symmetric", 0)
    with pytest.raises(ValueError):
        LiveRun("prisoners_dilemma", "not_a_condition", 0)
    with pytest.raises(ValueError):
        LiveRun("prisoners_dilemma", "symmetric", 0, alpha=0.0)
    with pytest.raises(ValueError):
        LiveRun("prisoners_dilemma", "symmetric", 0, gamma=1.5)
    with pytest.raises(ValueError):
        LiveRun("prisoners_dilemma", "symmetric", 0, n_episodes=0)
    with pytest.raises(ValueError):
        LiveRun("prisoners_dilemma", "symmetric", 0, n_rounds=0)
    with pytest.raises(ValueError):
        LiveRun("prisoners_dilemma", "symmetric", "x")


def test_correct_payoff_calculation():
    run = make_run(game="stag_hunt")
    matrix_key = "Stag Hunt"
    payoffs = PAYOFF_GAMES[matrix_key]["payoffs"]
    # Force deterministic actions by checking whatever the agents choose:
    # rewards must equal the matrix entry for the chosen joint action.
    for _ in range(20):
        rec = run.step_round()
        expected = payoffs[rec["action_1"]][rec["action_2"]]
        assert rec["reward_1"] == expected[0]
        assert rec["reward_2"] == expected[1]


def test_state_transition_memory_one():
    run = make_run()
    rec = run.step_round()
    a1, a2 = rec["action_1"], rec["action_2"]
    expected_next = 1 + 2 * a1 + a2
    assert run.state == expected_next
    assert run.last_record["state"] == 0  # episode starts at state 0


def test_episode_boundaries_and_reset():
    run = make_run(n_episodes=2, n_rounds=5)
    run.run_episodes(1)
    assert run.completed_episodes == 1
    assert run.current_episode == 1
    # Second episode starts at state 0 again.
    rec = run.step_round()
    assert rec["episode"] == 2 and rec["state"] == 0 and rec["round"] == 1
    run.run_episodes(1)
    assert run.completed_episodes == 2 and run.finished
    with pytest.raises(RuntimeError):
        run.step_round()
    run.reset()
    assert run.completed_episodes == 0 and not run.finished
    assert run.agent_1.q_table.shape == (5, 2)
    assert np.allclose(run.agent_1.q_table, 0.0)


def test_epsilon_condition_assignments():
    cases = {
        "symmetric": [(0.30, 0.30)] * 3,
        "asymmetric_a": [(0.50, 0.10)] * 3,
        "asymmetric_b": [(0.10, 0.50)] * 3,
        "decaying": [(0.55, 0.55), (0.30, 0.30), (0.05, 0.05)],
    }
    for cond, expected in cases.items():
        run = make_run(condition=cond, n_episodes=3, n_rounds=5)
        for i, exp in enumerate(expected):
            e1, e2 = run.epsilon_for_episode(i)
            assert e1 == pytest.approx(exp[0])
            assert e2 == pytest.approx(exp[1])


def test_reproducibility_same_seed():
    r1 = make_run(seed=7, n_episodes=1, n_rounds=10)
    r2 = make_run(seed=7, n_episodes=1, n_rounds=10)
    seq1 = [r1.step_round() for _ in range(10)]
    seq2 = [r2.step_round() for _ in range(10)]
    for a, b in zip(seq1, seq2):
        assert (a["action_1"], a["action_2"], a["state"], a["reward_1"]) == (
            b["action_1"], b["action_2"], b["state"], b["reward_1"])
    assert np.allclose(r1.agent_1.q_table, r2.agent_1.q_table)


def test_different_seeds_diverge():
    r1 = make_run(seed=1, n_episodes=1, n_rounds=10)
    r2 = make_run(seed=2, n_episodes=1, n_rounds=10)
    seq1 = [(r["action_1"], r["action_2"]) for r in (r1.step_round() for _ in range(10))]
    seq2 = [(r["action_1"], r["action_2"]) for r in (r2.step_round() for _ in range(10))]
    assert seq1 != seq2


def test_exploration_flags_from_real_rng(monkeypatch):
    # Force epsilon extremes by patching the condition specs the engine reads.
    def fake_specs():
        return {
            "symmetric": {"epsilon": {"agent_1": 1.0, "agent_2": 0.0}},
            "asymmetric_a": {"epsilon": {"agent_1": 1.0, "agent_2": 0.0}},
            "asymmetric_b": {"epsilon": {"agent_1": 1.0, "agent_2": 0.0}},
            "decaying": {"epsilon": {"agent_1": 1.0, "agent_2": 0.0}},
        }

    monkeypatch.setattr(engine_mod, "condition_specs", fake_specs)
    run = make_run(n_episodes=1, n_rounds=5)
    for _ in range(5):
        rec = run.step_round()
        assert rec["exploratory_1"] is True   # eps=1.0 → always explore
        assert rec["exploratory_2"] is False  # eps=0.0 → always exploit


def test_exploration_rate_approx_symmetric():
    run = make_run(n_episodes=5, n_rounds=100)  # eps=0.30 both
    run.run_episodes(5)
    # Re-run capturing flags is not stored per episode; do a dedicated run.
    run2 = make_run(n_episodes=1, n_rounds=2000)
    flags1, flags2 = [], []
    for _ in range(2000):
        rec = run2.step_round()
        flags1.append(rec["exploratory_1"])
        flags2.append(rec["exploratory_2"])
    rate1 = np.mean([f is True for f in flags1])
    rate2 = np.mean([f is True for f in flags2])
    assert 0.24 < rate1 < 0.36
    assert 0.24 < rate2 < 0.36


def test_matches_train_episode_records():
    """Live engine must reproduce src.training.train_episode exactly."""
    from src.training.train_episode import train_episode
    from src.experiments.experiment_runner import (
        _derive_agent_seeds, _seed_random_generators,
    )
    from src.environments import PrisonersDilemma

    seed = 3
    _seed_random_generators(seed)
    a1s, a2s = _derive_agent_seeds(seed)
    env = PrisonersDilemma()
    ag1 = QLearningAgent(0.1, 0.95, seed=a1s)
    ag2 = QLearningAgent(0.1, 0.95, seed=a2s)
    ref = train_episode(env, ag1, ag2, 0.3, 0.3, 10,
                        game="prisoners_dilemma", configuration="symmetric",
                        seed=seed, episode=1)

    run = make_run(seed=seed, n_episodes=1, n_rounds=10)
    live = [run.step_round() for _ in range(10)]
    for got, exp in zip(live, ref):
        assert got["state"] == exp["state"]
        assert got["action_1"] == exp["action_1"]
        assert got["action_2"] == exp["action_2"]
        assert got["reward_1"] == exp["reward_1"]
        assert got["reward_2"] == exp["reward_2"]
        assert got["done"] == exp["done"]
    assert np.allclose(run.agent_1.q_table, ag1.q_table)
    assert np.allclose(run.agent_2.q_table, ag2.q_table)


def test_metrics_and_snapshots_recorded():
    run = make_run(n_episodes=6, n_rounds=10)
    run.run_episodes(6)
    assert len(run.episode_metrics) == 6
    assert run.episode_metrics[0]["episode"] == 1
    assert "average_reward_agent_1" in run.episode_metrics[0]
    assert len(run.q_table_history) == 6
    # Snapshots every 5 episodes → exactly 1 after 6 episodes.
    assert len(run.policy_snapshots) == 1
    snap = run.policy_snapshots[0]
    assert len(snap) == 10  # 2 agents x 5 states


def test_initial_state_counters():
    """Fresh LiveRun must show a genuine pre-training state."""
    run = make_run()
    assert run.completed_episodes == 0
    assert run.current_episode == 0
    assert run.round_in_episode == 0
    assert run.last_record is None
    assert run.last_exploration == (None, None)
    assert run.episode_records == []
    assert run.episode_metrics == []
    assert run.q_table_history == []
    assert run.policy_snapshots == []
    assert run.state == 0
    assert not run.finished
    assert np.allclose(run.agent_1.q_table, 0.0)
    assert np.allclose(run.agent_2.q_table, 0.0)


def test_counters_after_one_round_and_one_episode():
    run = make_run(n_episodes=2, n_rounds=3)
    rec = run.step_round()
    assert rec["episode"] == 1 and rec["round"] == 1
    assert run.round_in_episode == 1
    assert run.current_episode == 0
    assert run.completed_episodes == 0
    assert run.last_record is rec
    # Complete episode 1 (2 more rounds).
    run.step_episode()
    assert run.completed_episodes == 1
    assert run.current_episode == 1
    assert run.round_in_episode == 0
    assert len(run.episode_metrics) == 1
    assert run.episode_metrics[0]["episode"] == 1
    # First round of episode 2 starts from Memory-One state 0.
    rec2 = run.step_round()
    assert rec2["episode"] == 2 and rec2["state"] == 0 and rec2["round"] == 1
    assert run.round_in_episode == 1


def test_reset_returns_genuine_initial_state():
    run = make_run(n_episodes=2, n_rounds=5)
    run.run_episodes(1)
    run.step_round()  # mid-episode-2 state with a live last_record
    assert run.last_record is not None
    run.reset()
    assert run.completed_episodes == 0
    assert run.current_episode == 0
    assert run.round_in_episode == 0
    assert run.last_record is None
    assert run.last_exploration == (None, None)
    assert run.episode_records == []
    assert run.episode_metrics == []
    assert run.q_table_history == []
    assert run.policy_snapshots == []
    assert run.state == 0
    assert not run.finished
    assert np.allclose(run.agent_1.q_table, 0.0)
    assert np.allclose(run.agent_2.q_table, 0.0)
    # And the reset run is reproducible: same seed → same first actions.
    again = make_run(n_episodes=2, n_rounds=5)
    assert run.step_round()["action_1"] == again.step_round()["action_1"]


def test_recording_rng_transparency():
    gen = np.random.default_rng(42)
    rec = RecordingRNG(gen)
    gen2 = np.random.default_rng(42)
    for _ in range(5):
        a = rec.random()
        b = gen2.random()
        assert a == b
    assert len(rec.random_draws) == 5
