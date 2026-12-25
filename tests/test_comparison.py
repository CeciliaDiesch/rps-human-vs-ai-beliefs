import numpy as np

from rps_beliefs.comparison import (bic, ev_from_bot_probs, run_model, simulate_wsls, softmax_log_likelihood,
                                    wsls_fit)
from rps_beliefs.fitting import log_likelihood
from rps_beliefs.models import simulate_player


def test_ev_from_bot_probs():
    np.testing.assert_allclose(ev_from_bot_probs(np.array([0.8, 0.1, 0.1])), [0, -0.7, 0.7])


def test_run_model_q_learning():
    ev, _ = run_model("q_learning", 0.5, np.array([1, 2, 1]), 0.8, np.array([0, 0, 1]))
    np.testing.assert_allclose(ev, [[0, 0, 0], [0.5, 0, 0], [-0.25, 0, 0]])


def test_run_model_reacting():
    ev, _ = run_model("reacting", None, np.array([1, 1]), 0.8, np.array([0, 2]))
    np.testing.assert_allclose(ev, [[0, 0, 0], [-0.7, 0.7, 0]])


def test_run_model_markov():
    ev, _ = run_model("markov", None, np.array([0, 0, 1]), 0.8, np.array([0, 0, 0]))
    np.testing.assert_allclose(ev, [[0, 0, 0], [0, 0, 0], [0, -0.25, 0.25]])


def test_softmax_log_likelihood():
    ll = softmax_log_likelihood(np.array([0, 0]), np.zeros((2, 3)), 1, np.log(2))
    np.testing.assert_allclose(ll, -np.log(6))


def test_wsls_fit():
    ll, p = wsls_fit(np.array([0, 0, 1, 1]), np.array([1, 2, 0, 0]))
    np.testing.assert_allclose(p, [0, 0.5, np.nan], equal_nan=True)
    np.testing.assert_allclose(ll, -np.log(24))


def test_bic():
    np.testing.assert_allclose(bic(-160, 2, 150), 2 * np.log(150) + 320)


def test_bayes_matches_log_likelihood():
    rng = np.random.default_rng(1)
    bot_moves = rng.integers(0, 3, 50)
    choices = simulate_player(50, bot_moves, 0.2, 0.5, 3, 0.8, rng)
    ev, _ = run_model("bayes", 0.2, bot_moves, 0.8, choices)
    ll_new = softmax_log_likelihood(choices, ev, 3, 0.5)
    np.testing.assert_allclose(ll_new, log_likelihood(choices, bot_moves, 0.2, 3, 0.5, 0.8))


def test_simulate_wsls_extremes():
    rng = np.random.default_rng(0)
    bot_moves = rng.integers(0, 3, 30)
    choices = simulate_wsls(np.array([0.0, 0.0, 0.0]), bot_moves, rng)
    assert np.all(choices == choices[0])          # never switches
    choices = simulate_wsls(np.array([1.0, 1.0, 1.0]), bot_moves, rng)
    assert np.all(np.diff(choices) != 0)          # always switches
