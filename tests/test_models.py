import numpy as np

from rps_beliefs.models import play_vs_markov, update_belief, predict_capped, update_belief_capped, ideal_choices_capped
from rps_beliefs.bots import markov_table, outcome


def test_predict_capped():
    # max_run = 2, h = 0.2; column 0 = age 1, column 1 = age 2
    b = np.zeros((3, 2))
    b[0, 0] = 1                                 # rock, age 1
    pred = predict_capped(b, 0.2, 2)
    assert np.allclose(pred, [[0, 0.8], [0.1, 0], [0.1, 0]])
    b = np.zeros((3, 2))
    b[0, 1] = 1                                 # rock, age 2 = max_run: forced switch
    pred = predict_capped(b, 0.2, 2)
    assert np.allclose(pred, [[0, 0], [0.5, 0], [0.5, 0]])
    b = np.zeros((3, 2))
    b[:, 1] = 1/3                               # start of ideal_choices_capped
    pred = predict_capped(b, 0.2, 2)
    assert np.allclose(pred, [[1/3, 0], [1/3, 0], [1/3, 0]])   # uniform at age 1


def test_update_belief_capped():
    b = np.zeros((3, 2))
    b[0, 0] = 1                                 # rock, age 1
    b_new = update_belief_capped(b, 0, 0.2, 0.8, 2)   # bot plays rock
    # prediction * likelihood: 0.8 * 0.8 = 0.64, 0.1 * 0.1 = 0.01 twice; sum 0.66
    assert np.allclose(b_new, [[0, 0.64 / 0.66], [0.01 / 0.66, 0], [0.01 / 0.66, 0]])


def test_ideal_choices_capped():
    # bot plays rock three times; max_run = 2, h = 0.2, q = 0.8
    # round 0: tie -> rock; round 1: rock likely -> paper;
    # round 2: a rock phase of age 2 must switch, scissors and paper equally likely -> scissors
    ideal = ideal_choices_capped(np.array([0, 0, 0]), 0.2, 0.8, 2)
    assert ideal.tolist() == [0, 2, 1]


def test_update_belief_hand_values():
    b = np.array([1/3, 1/3, 1/3])
    b = update_belief(b, 0, 0.06, 0.7)  # rock
    b = update_belief(b, 0, 0.06, 0.7)  # rock
    assert round(b[0], 3) == 0.903
    b = update_belief(b, 1, 0.06, 0.7)  # scissors
    assert round(b[0], 3) == 0.670


def test_play_vs_markov_learns_from_round_1():
    n = 150
    rng = np.random.default_rng(1)
    _, _, trans = play_vs_markov(n, 0.1, 3, 0.5, 0.8, rng)
    assert trans.sum() == n - 1  # round 0 is not counted


def test_markov_table_matches_play_vs_markov():
    rng = np.random.default_rng(1)
    choices, bot_moves, trans = play_vs_markov(150, 0.1, 3, 0.5, 0.8, rng)
    outcomes = [outcome(choices[t], bot_moves[t]) for t in range(150)]  # one outcome per round, from the person's view
    assert np.array_equal(markov_table(choices, outcomes), trans)
