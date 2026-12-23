import numpy as np

from rps_beliefs.bots import markov_bot_move, markov_learn, outcome


def update_belief(b: np.ndarray, bot_move: int, h: float, q: float) -> np.ndarray:
    """Bayesian update of the belief about the favorite gesture after one bot gesture.

    b is the current belief with shape (3,), h the assumed switch rate and q the probability of playing
    the favorite. Returns the new belief with shape (3,).
    """
    b_prime = b * (1 - h) + (1 - b) * h / 2
    like = np.full(3, (1 - q) / 2)
    like[bot_move] = q
    b_new = b_prime * like / np.sum(b_prime * like)
    return b_new


def choice_probs(b: np.ndarray, h: float, beta: float, kappa: float, last_choice: int, q: float) -> np.ndarray:
    """Compute the probabilities of choosing rock, scissors or paper from the belief b.

    Softmax over expected value with inverse temperature beta, plus stickiness kappa for last_choice.
    Returns the probabilities with shape (3,).
    """

    b_prime_bot = b * (1 - h) + (1 - b) * h / 2
    p = q * b_prime_bot + (1 - q) / 2 * (1 - b_prime_bot)
    ev = np.zeros(3)
    for g in range(3):
        ev[g] = p[(g+1) % 3] - p[(g+2) % 3]
    stick = np.zeros(3)
    stick[last_choice] = 1

    z = beta * ev + kappa * stick
    x = np.exp(z - np.max(z))
    return x/np.sum(x)


def simulate_player(n: int, bot_moves: np.ndarray, h_obs: float, kappa: float, beta: float, q: float, rng: np.random.Generator) -> np.ndarray:
    """Simulate a person's choices against a given sequence of bot moves.

    bot_moves has shape (n,), h_obs is the switch rate the person assumes. Returns the choices with shape (n,).
    """
    b = np.array([1/3, 1/3, 1/3])
    choices = np.zeros(n, dtype=int)
    last_choice = 0
    for t in range(n):
        kappa_t = kappa if t > 0 else 0
        probs = choice_probs(b, h_obs, beta, kappa_t, last_choice, q)
        choices[t] = rng.choice(3, p=probs)
        b = update_belief(b, bot_moves[t], h_obs, q)
        last_choice = choices[t]
    return choices


def ideal_choices(bot_moves: np.ndarray, h: float, q: float) -> np.ndarray:
    """Return the ideal choice per round, the gesture with the highest expected value.

    bot_moves has shape (n,). Returns the ideal choices with shape (n,).
    """
    b = np.array([1/3, 1/3, 1/3])
    ideal = np.zeros(len(bot_moves), dtype=int)
    for t in range(len(bot_moves)):
        probs = choice_probs(b, h, 1, 0, 0, q)
        ideal[t] = np.argmax(probs)
        b = update_belief(b, bot_moves[t], h, q)
    return ideal


def predict_capped(b: np.ndarray, h: float, max_run: int) -> np.ndarray:
    """Predict the belief for the next round under the rule with a maximum phase length.

    b has shape (3, max_run): row = favorite gesture, column = phase age r - 1. The favorite stays with
    probability 1 - h (age + 1) or switches to each other gesture with s_r / 2 (age 1), where s_r = h
    for r < max_run and s_r = 1 at r = max_run. Returns the predicted belief with shape (3, max_run).
    """
    s = np.full(max_run, h)  # switch probability per age
    s[max_run - 1] = 1       # forced switch at the last age
    new = np.zeros((3, max_run))
    for g in range(3):
        for r in range(max_run - 1):
            new[g, r + 1] = b[g, r] * (1 - h)
        for other in range(3):
            if other != g:
                new[g, 0] += np.sum(b[other] * s) / 2
    return new


def update_belief_capped(b: np.ndarray, bot_move: int, h: float, q: float, max_run: int) -> np.ndarray:
    """Bayesian update of the belief about (favorite, phase age) after one bot gesture.

    b has shape (3, max_run) as in predict_capped. The prediction is multiplied by the likelihood q for
    the row of bot_move and (1 - q) / 2 for the other rows, then normalized. Returns the new belief with
    shape (3, max_run).
    """
    pred = predict_capped(b, h, max_run)
    like = np.full((3, max_run), (1 - q) / 2)
    like[bot_move, :] = q
    b_new = pred * like
    return b_new / np.sum(b_new)


def ideal_choices_capped(bot_moves: np.ndarray, h: float, q: float, max_run: int) -> np.ndarray:
    """Return the ideal choice per round for an observer who knows the rule with a maximum phase length.

    bot_moves has shape (n,). Returns the ideal choices with shape (n,).
    """
    b = np.zeros((3, max_run))
    b[:, max_run - 1] = 1/3  # all at the last age: the prediction for round 0 is uniform at age 1
    ideal = np.zeros(len(bot_moves), dtype=int)
    for t in range(len(bot_moves)):
        pred = predict_capped(b, h, max_run)
        p_fav = pred.sum(axis=1)  # probability of each favorite, summed over ages
        probs = choice_probs(p_fav, 0, 1, 0, 0, q)  # h = 0: prediction is already done
        ideal[t] = np.argmax(probs)
        b = update_belief_capped(b, bot_moves[t], h, q, max_run)
    return ideal


def play_vs_markov(n: int, h_obs: float, beta: float, kappa: float, q: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a person playing against the bot that uses last gesture and last outcome.

    Returns the choices and bot moves, each with shape (n,), and the bot's count table trans with shape
    (3, 3, 3) = [last gesture, last outcome, next gesture].
    """
    bot_moves = np.zeros(n, dtype=int)
    trans = np.zeros((3, 3, 3))
    b = np.array([1/3, 1/3, 1/3])
    choices = np.zeros(n, dtype=int)
    last_choice = 0
    last_outcome = 0
    for t in range(n):
        kappa_t = kappa if t > 0 else 0
        bot_moves[t] = markov_bot_move(trans, last_choice, last_outcome, rng)
        probs = choice_probs(b, h_obs, beta, kappa_t, last_choice, q)
        choices[t] = rng.choice(3, p=probs)
        b = update_belief(b, bot_moves[t], h_obs, q)
        if t > 0:
            markov_learn(trans, last_choice, last_outcome, choices[t])
        last_choice = choices[t]
        last_outcome = outcome(choices[t], bot_moves[t])
    return choices, bot_moves, trans
