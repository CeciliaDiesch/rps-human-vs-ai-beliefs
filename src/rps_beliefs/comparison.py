import numpy as np

from rps_beliefs.analysis import streak_lengths, switch_probs
from rps_beliefs.bots import outcome
from rps_beliefs.models import predict_capped, update_belief, update_belief_capped

# Models of the model comparison (plan_auswertung.md, step 4) and their number of free parameters.
MODELS = ["random", "bayes", "bayes_capped", "wsls", "q_learning", "reacting", "markov"]
N_PARAMS = {"random": 0, "bayes": 3, "bayes_capped": 2, "wsls": 3, "q_learning": 3, "reacting": 2, "markov": 2}
H_BOT = 0.20   # the bot's rule, known to the model "bayes_capped"
MAX_RUN = 7


def ev_from_bot_probs(p: np.ndarray) -> np.ndarray:
    """Expected value of each own gesture, P(win) - P(loss), from the bot's gesture probabilities p, shape (3,)."""
    ev = np.zeros(3)
    for g in range(3):
        ev[g] = p[(g + 1) % 3] - p[(g + 2) % 3]
    return ev


def softmax_probs(ev: np.ndarray, beta: float, kappa: float, last_choice: int) -> np.ndarray:
    """Choice probabilities from the expected values ev, shape (3,), with stickiness kappa for last_choice."""
    z = beta * ev
    z[last_choice] += kappa
    x = np.exp(z - np.max(z))
    return x / np.sum(x)


def run_model(model: str, theta: float | None, bot_moves: np.ndarray, q: float, choices: np.ndarray | None = None,
              beta: float = 0.0, kappa: float = 0.0, rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute a softmax model's expected values round by round, for given choices or while simulating them.

    model is "bayes" (theta = h), "bayes_capped", "q_learning" (theta = learning rate alpha), "reacting" or
    "markov"; theta is None for models without it. With choices (shape (n,)) the model only follows them;
    with choices None it draws each choice with beta, kappa and rng. Returns the expected values with shape
    (n, 3) and the choices with shape (n,). Round 0 has no last choice, so kappa does not act there.
    """
    n = len(bot_moves)
    simulate = choices is None
    if simulate:
        choices = np.zeros(n, dtype=int)
    ev = np.zeros((n, 3))
    b = np.full(3, 1 / 3)                      # bayes: belief about the favorite
    b_capped = np.zeros((3, MAX_RUN))          # bayes_capped: belief about (favorite, phase age)
    b_capped[:, MAX_RUN - 1] = 1 / 3           # as in ideal_choices_capped
    values = np.zeros(3)                       # q_learning: value of each own gesture, start 0
    counts = np.ones((3, 3))                   # markov: [last bot gesture, next bot gesture], start 1

    for t in range(n):
        if model == "bayes":
            b_pred = b * (1 - theta) + (1 - b) * theta / 2
            ev[t] = ev_from_bot_probs(q * b_pred + (1 - q) / 2 * (1 - b_pred))
        elif model == "bayes_capped":
            p_fav = predict_capped(b_capped, H_BOT, MAX_RUN).sum(axis=1)
            ev[t] = ev_from_bot_probs(q * p_fav + (1 - q) / 2 * (1 - p_fav))
        elif model == "q_learning":
            ev[t] = values
        elif model == "reacting" and t > 0:
            p = np.full(3, (1 - q) / 2)
            p[(choices[t - 1] + 2) % 3] = q    # the bot counters the person's last gesture
            ev[t] = ev_from_bot_probs(p)
        elif model == "markov" and t > 0:
            ev[t] = ev_from_bot_probs(counts[bot_moves[t - 1]] / np.sum(counts[bot_moves[t - 1]]))

        if simulate:
            if t == 0:
                probs = softmax_probs(ev[t], beta, 0, 0)
            else:
                probs = softmax_probs(ev[t], beta, kappa, choices[t - 1])
            choices[t] = rng.choice(3, p=probs)

        # learn from round t
        if model == "bayes":
            b = update_belief(b, bot_moves[t], theta, q)
        elif model == "bayes_capped":
            b_capped = update_belief_capped(b_capped, bot_moves[t], H_BOT, q, MAX_RUN)
        elif model == "q_learning":
            reward = [1, -1, 0][outcome(choices[t], bot_moves[t])]   # win, loss, draw
            values[choices[t]] += theta * (reward - values[choices[t]])
        elif model == "markov" and t > 0:
            counts[bot_moves[t - 1], bot_moves[t]] += 1
    return ev, choices


def softmax_log_likelihood(choices: np.ndarray, ev: np.ndarray, beta: float, kappa: float) -> float:
    """Summed log-likelihood of the choices, shape (n,), under the softmax over ev, shape (n, 3)."""
    z = beta * ev
    z[np.arange(1, len(choices)), choices[:-1]] += kappa   # no stickiness in round 0
    z_max = np.max(z, axis=1)
    log_norm = z_max + np.log(np.sum(np.exp(z - z_max[:, None]), axis=1))
    return float(np.sum(z[np.arange(len(choices)), choices] - log_norm))


def fit_softmax_model(model: str, choices: np.ndarray, bot_moves: np.ndarray, q: float, theta_grid: list,
                      beta_grid: np.ndarray, kappa_grid: np.ndarray) -> tuple[float, dict]:
    """Grid search for one softmax model; theta_grid is [None] for models without theta.

    Returns the best log-likelihood and the best parameters as a dict with theta, beta and kappa.
    """
    best_ll = -np.inf
    best = {}
    for theta in theta_grid:
        ev, _ = run_model(model, theta, bot_moves, q, choices)
        for beta in beta_grid:
            for kappa in kappa_grid:
                ll = softmax_log_likelihood(choices, ev, beta, kappa)
                if ll > best_ll:
                    best_ll = ll
                    best = {"theta": theta, "beta": beta, "kappa": kappa}
    return best_ll, best


def wsls_fit(choices: np.ndarray, bot_moves: np.ndarray) -> tuple[float, np.ndarray]:
    """Fit win-stay/lose-shift: switch probability after win, loss and draw; a switch goes to each other gesture with 1/2.

    The best probabilities are the observed switch rates (switch_probs), so no grid is needed. Round 0 has
    probability 1/3. Returns the log-likelihood and the probabilities with shape (3,), nan for an outcome
    that never occurred.
    """
    p = switch_probs(choices, bot_moves)
    outcomes, _ = streak_lengths(choices, bot_moves)
    n_outcome = np.bincount(outcomes[:-1], minlength=3)
    ll = np.log(1 / 3)
    for o in range(3):
        n_switch = round(np.nan_to_num(p[o]) * n_outcome[o])
        n_stay = n_outcome[o] - n_switch
        if n_switch > 0:
            ll += n_switch * np.log(p[o] / 2)
        if n_stay > 0:
            ll += n_stay * np.log(1 - p[o])
    return float(ll), p


def simulate_wsls(p_switch: np.ndarray, bot_moves: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate a win-stay/lose-shift player with switch probabilities p_switch, shape (3,) [win, loss, draw]."""
    n = len(bot_moves)
    choices = np.zeros(n, dtype=int)
    choices[0] = rng.integers(0, 3)
    for t in range(1, n):
        last = choices[t - 1]
        if rng.random() < p_switch[outcome(last, bot_moves[t - 1])]:
            choices[t] = (last + rng.integers(1, 3)) % 3
        else:
            choices[t] = last
    return choices


def bic(ll: float, k: int, n: int) -> float:
    """Bayesian information criterion k * ln(n) - 2 * ll; smaller is better."""
    return k * np.log(n) - 2 * ll


def fit_all_models(choices: np.ndarray, bot_moves: np.ndarray, q: float, h_grid: np.ndarray, alpha_grid: np.ndarray,
                   beta_grid: np.ndarray, kappa_grid: np.ndarray, capped: bool) -> dict[str, tuple[float, float, dict]]:
    """Fit every model of MODELS to one block; "bayes_capped" only if capped is True (blocks A and B).

    Returns a dict model -> (log-likelihood, BIC, best parameters).
    """
    n = len(choices)
    results = {"random": (n * np.log(1 / 3), {})}
    ll, p = wsls_fit(choices, bot_moves)
    results["wsls"] = (ll, {"p_win": p[0], "p_loss": p[1], "p_draw": p[2]})
    results["bayes"] = fit_softmax_model("bayes", choices, bot_moves, q, list(h_grid), beta_grid, kappa_grid)
    if capped:
        results["bayes_capped"] = fit_softmax_model("bayes_capped", choices, bot_moves, q, [None], beta_grid, kappa_grid)
    results["q_learning"] = fit_softmax_model("q_learning", choices, bot_moves, q, list(alpha_grid), beta_grid, kappa_grid)
    results["reacting"] = fit_softmax_model("reacting", choices, bot_moves, q, [None], beta_grid, kappa_grid)
    results["markov"] = fit_softmax_model("markov", choices, bot_moves, q, [None], beta_grid, kappa_grid)

    out = {}
    for model in MODELS:
        if model in results:
            ll, params = results[model]
            out[model] = (ll, bic(ll, N_PARAMS[model], n), params)
    return out
