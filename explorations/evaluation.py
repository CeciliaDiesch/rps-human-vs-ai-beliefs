# %% Setup
# Evaluation of the exported study data (plan_auswertung.md, steps 1-3).
# First run in web/: python manage.py export_csv. All outputs go to localdata/results/ (never into the repo).
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import rps_beliefs

from rps_beliefs.analysis import (classify_switches, load_trials, phase_ages, streak_lengths, switch_probs,
                                  switch_probs_age)
from rps_beliefs.comparison import MODELS, fit_all_models, run_model, simulate_wsls
from rps_beliefs.fitting import fit_model
from rps_beliefs.models import ideal_choices_capped, simulate_player
from rps_beliefs.study import BLOCK_INFO, BLOCK_ORDER, load_bot_lists

np.set_printoptions(precision=3, suppress=True)

ROOT = Path(rps_beliefs.__file__).parents[2]
EXPORT_DIR = ROOT / "localdata" / "export"
RESULTS_DIR = ROOT / "localdata" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

Q = 0.8          # bot plays its favorite with probability q
H_BOT = 0.20     # bot's switch rate per round
MAX_RUN = 7      # forced switch after 7 rounds of the same favorite
K = 2            # window for classify_switches
N_RANDOM = 1000  # simulations of the random player
TRUE_SWITCHES = 36  # favorite switches in lists X and Y

H_GRID = np.linspace(0.05, 0.5, 10)  # same grids as the recovery test
BETA_GRID = np.linspace(0.5, 10, 10)
KAPPA_GRID = np.linspace(-1.5, 2, 8)
ALPHA_GRID = np.linspace(0.1, 1.0, 10)  # learning rate of the Q-learning model
N_RECOVERY = 60  # simulated players per model in the model recovery (step 5)

CATEGORIES = ["too_early", "on_time", "too_late", "without_cause", "on_time_wrong", "too_late_wrong"]
OUTCOMES = ["win", "loss", "draw"]
PERSON_COLOR = "#257de0"
COMPARISON_COLOR = "#f47230"


def category_shares(choices: np.ndarray, recs: np.ndarray, k: int) -> np.ndarray:
    """Share of the person's switches in each of the 6 categories of classify_switches, shape (6,)."""
    _, category = classify_switches(choices, recs, k)
    if len(category) == 0:
        return np.full(6, np.nan)
    return np.bincount(category, minlength=6) / len(category)


def profile_values(choices: np.ndarray, bot_moves: np.ndarray, recs: np.ndarray | None,
                   ages: np.ndarray | None) -> dict[str, float]:
    """All numbers of one profile row except the fit; recs and ages are None in block C."""
    wins = bot_moves == (choices + 1) % 3
    outcomes, _ = streak_lengths(choices, bot_moves)
    n_outcome = np.bincount(outcomes[:-1], minlength=3)  # the last round has no next round
    probs = switch_probs(choices, bot_moves)

    row = {"win_rate": wins.mean(), "win_rate_1_75": wins[:75].mean(), "win_rate_76_150": wins[75:].mean(),
           "switch_rate": np.mean(np.diff(choices) != 0), "n_switches": np.sum(np.diff(choices) != 0)}
    for i in range(3):
        row[f"p_switch_{OUTCOMES[i]}"] = probs[i]
        row[f"n_{OUTCOMES[i]}"] = n_outcome[i]
    if recs is not None:
        shares = category_shares(choices, recs, K)
        for i in range(6):
            row[CATEGORIES[i]] = shares[i]
        probs_age, count_age = switch_probs_age(choices, ages, MAX_RUN)
        for r in range(MAX_RUN):
            row[f"p_switch_age{r + 1}"] = probs_age[r]
            row[f"n_age{r + 1}"] = int(count_age[r])
    return row


def random_profile(bot_moves: np.ndarray, recs: np.ndarray, ages: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    """Mean profile of N_RANDOM players who pick each gesture with probability 1/3 in every round."""
    rows = []
    for _ in range(N_RANDOM):
        choices = rng.integers(0, 3, len(bot_moves))
        rows.append(profile_values(choices, bot_moves, recs, ages))
    mean_row = {}
    for name in rows[0]:
        mean_row[name] = np.nanmean([row[name] for row in rows])
    return mean_row


# %% Read export
data = load_trials(EXPORT_DIR / "trials.csv")  # {(code, block): (choices, bot_moves)}

rt_ms = {}     # {(code, block): list of rt_ms}
timeouts = {}  # {(code, block): list of timeouts}
with open(EXPORT_DIR / "trials.csv", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        key = (row["participant"], row["block"])
        rt_ms.setdefault(key, []).append(int(row["rt_ms"]))
        timeouts.setdefault(key, []).append(int(row["timeouts"]))

with open(EXPORT_DIR / "blocks.csv", newline="", encoding="utf-8") as f:
    block_rows = list(csv.DictReader(f))  # one row per participant and block, in played order

codes = sorted({row["code"] for row in block_rows})
print(codes, sorted(data))

# %% Ideal observer and random player for lists X and Y
lists = load_bot_lists()
list_info = {}  # {list name: (bot_moves, recs, ages)}
for list_name in ["X", "Y"]:
    bot_moves = np.array(lists[list_name]["moves"])
    recs = ideal_choices_capped(bot_moves, H_BOT, Q, MAX_RUN)
    ages = phase_ages(np.array(lists[list_name]["fav"]))
    list_info[list_name] = (bot_moves, recs, ages)

rng = np.random.default_rng(0)
ideal_rows = {}
random_rows = {}
for block in ["A", "B"]:
    bot_moves, recs, ages = list_info[BLOCK_INFO[block][1]]
    ideal_rows[block] = profile_values(recs, bot_moves, recs, ages)
    random_rows[block] = random_profile(bot_moves, recs, ages, rng)
    print(block, f"ideal win rate {ideal_rows[block]['win_rate']:.3f},",
          f"random: on time {random_rows[block]['on_time']:.2f}, without cause {random_rows[block]['without_cause']:.2f}")

# %% Profile table (profiles.csv), takes about 10 s per block for the fit
profiles = []
for row in block_rows:
    code, block = row["code"], row["block"]
    if (code, block) not in data:
        continue  # block not played (dropout)
    choices, bot_moves = data[(code, block)]
    list_name = BLOCK_INFO[block][1]
    if list_name is None:
        values = profile_values(choices, bot_moves, None, None)
    else:
        _, recs, ages = list_info[list_name]
        values = profile_values(choices, bot_moves, recs, ages)
    h_fit, beta_fit, kappa_fit, _, _, _, _ = fit_model(choices, bot_moves, Q, H_GRID, BETA_GRID, KAPPA_GRID)
    profile = {"code": code, "variant": row["variant"], "block": block, "block_pos": row["block_pos"],
               "label": row["label"]}
    profile.update(values)
    profile.update({"h": h_fit, "beta": beta_fit, "kappa": kappa_fit,  # in block C not interpretable
                    "rt_median": np.median(rt_ms[(code, block)]), "timeouts": np.sum(timeouts[(code, block)])})
    profiles.append(profile)
    print(code, block, f"win {values['win_rate']:.2f}, h={h_fit:.2f} beta={beta_fit:.2f} kappa={kappa_fit:.2f}")

for block in ["A", "B"]:
    for name, comparison in [("ideal", ideal_rows), ("random", random_rows)]:
        profile = {"code": name, "variant": "", "block": block, "block_pos": "", "label": BLOCK_INFO[block][0]}
        profile.update(comparison[block])
        profiles.append(profile)

# union of all column names, in the order they first appear
fieldnames = []
for profile in profiles:
    for name in profile:
        if name not in fieldnames:
            fieldnames.append(name)
with open(RESULTS_DIR / "profiles.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for profile in profiles:
        writer.writerow({name: round(value, 3) if isinstance(value, float) else value
                         for name, value in profile.items()})
print("saved", RESULTS_DIR / "profiles.csv")

# %% Categories with k = 2, 3 and 4 (categories_k.csv), only blocks A and B
rng = np.random.default_rng(0)
category_rows = []
for block in ["A", "B"]:
    bot_moves, recs, ages = list_info[BLOCK_INFO[block][1]]
    players = [(code, data[(code, block)][0]) for code in codes if (code, block) in data]
    players.append(("ideal", recs))
    for k in [2, 3, 4]:
        for name, choices in players:
            category_rows.append([name, block, k] + list(np.round(category_shares(choices, recs, k), 3)))
        random_shares = [category_shares(rng.integers(0, 3, len(bot_moves)), recs, k) for _ in range(N_RANDOM)]
        category_rows.append(["random", block, k] + list(np.round(np.nanmean(random_shares, axis=0), 3)))

with open(RESULTS_DIR / "categories_k.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["code", "block", "k"] + CATEGORIES)
    writer.writerows(category_rows)
print("saved", RESULTS_DIR / "categories_k.csv")

# %% One page per person (Pxx.png) and the answers from blocks.csv
reasons = ["after_loss", "after_losses", "opponent_changed", "not_figured_out", "opponent_reacted",
           "variety", "intuition", "dont_remember"]
for code in codes:
    rows = [row for row in block_rows if row["code"] == code]  # in played order
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    fig.suptitle(f"{code} (variant {rows[0]['variant']})")
    for col, row in enumerate(rows):
        block = row["block"]
        axes[0, col].set_title(f"Part {row['block_pos']}: {row['label']} (block {block})")
        if (code, block) not in data:
            continue
        choices, bot_moves = data[(code, block)]

        # 1. win rate over time, moving mean over 30 rounds
        wins = (bot_moves == (choices + 1) % 3).astype(float)
        moving = np.convolve(wins, np.ones(30) / 30, mode="valid")
        ax = axes[0, col]
        ax.plot(np.arange(30, len(wins) + 1), moving, color=PERSON_COLOR, lw=2, label="person")
        ax.axhline(1 / 3, color="gray", lw=1, ls="--", label="1/3 (chance)")
        ax.set_ylim(0, 1)
        ax.set_xlabel("round (end of 30-round window)")
        ax.set_ylabel("win rate")
        ax.legend(loc="upper left", frameon=False)

        # 2. P(switch) after win, loss, draw with case counts, ideal observer as marker
        ax = axes[1, col]
        probs = switch_probs(choices, bot_moves)
        outcomes, _ = streak_lengths(choices, bot_moves)
        n_outcome = np.bincount(outcomes[:-1], minlength=3)
        ax.bar(range(3), probs, color=PERSON_COLOR, width=0.6, label="person")
        if block in ideal_rows:
            ideal_probs = [ideal_rows[block][f"p_switch_{o}"] for o in OUTCOMES]
            ax.plot(range(3), ideal_probs, "D", color=COMPARISON_COLOR, ms=8, label="ideal observer")
        ax.set_xticks(range(3), [f"after {OUTCOMES[i]}\nn = {n_outcome[i]}" for i in range(3)])
        ax.set_ylim(0, 1.2)
        ax.set_ylabel("P(switch)")
        ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=2)

        # 3. categories of switches (k = 2) against the random player, only A and B
        ax = axes[2, col]
        if block not in random_rows:
            ax.axis("off")
            ax.text(0.5, 0.5, "categories only for A and B", ha="center", va="center", color="gray")
            continue
        _, recs, _ = list_info[BLOCK_INFO[block][1]]
        shares = category_shares(choices, recs, K)
        random_shares = [random_rows[block][c] for c in CATEGORIES]
        x = np.arange(6)
        ax.bar(x - 0.2, shares, width=0.38, color=PERSON_COLOR, label="person")
        ax.bar(x + 0.2, random_shares, width=0.38, color=COMPARISON_COLOR, label="random player")
        ax.set_xticks(x, [c.replace("_", "\n") for c in CATEGORIES], fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel(f"share of switches (k = {K})")
        ax.legend(loc="upper right", frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{code}.png", dpi=120)
    plt.show()

    for row in rows:
        ticked = [r for r in reasons if row[r] == "True"]
        if row["reason_other"]:
            ticked.append(f"other: {row['reason_other']}")
        estimate = row["favorite_switches"] or "-"
        true_value = f" (true: {TRUE_SWITCHES})" if row["block"] in ["A", "B"] else ""
        print(f"--- {code} part {row['block_pos']}: {row['label']} (block {row['block']})")
        print(f"note: {row['note']}")
        print(f"opponent guess: {row['opponent_guess']}")
        print(f"responsiveness 1-5: {row['responsiveness']}")
        print(f"noticed: {row['noticed']}")
        print(f"reasons: {', '.join(ticked) or '-'}")
        print(f"favorite: {row['favorite']}, estimated switches: {estimate}{true_value}")
    print(f"KI 2 vs KI 1: {rows[0]['ki2_vs_ki1']}")
    print(f"AI image: {rows[0]['ai_image']}")


# %% Model recovery on simulated players (step 5), takes a few minutes
# Generating parameters are drawn from these ranges (our choice, typical values from the earlier recovery test).
def draw_player(model: str, bot_moves: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate one player of the given model with randomly drawn parameters; returns the choices."""
    beta = rng.uniform(1, 6)
    kappa = rng.uniform(-0.5, 1)
    if model == "random":
        return rng.integers(0, 3, len(bot_moves))
    if model == "wsls":
        p_switch = np.array([rng.uniform(0, 0.5), rng.uniform(0.4, 1), rng.uniform(0.3, 0.9)])
        return simulate_wsls(p_switch, bot_moves, rng)
    if model == "bayes":
        theta = rng.uniform(0.1, 0.4)
    elif model == "q_learning":
        theta = rng.uniform(0.1, 0.8)
    else:
        theta = None
    _, choices = run_model(model, theta, bot_moves, Q, None, beta, kappa, rng)
    return choices


rng = np.random.default_rng(5)
confusion = np.zeros((len(MODELS), len(MODELS)), dtype=int)  # row = generated by, column = won by (lowest BIC)
for i, model in enumerate(MODELS):
    for rep in range(N_RECOVERY):
        bot_moves = list_info["Y" if rep % 2 == 0 else "X"][0]
        choices = draw_player(model, bot_moves, rng)
        fits = fit_all_models(choices, bot_moves, Q, H_GRID, ALPHA_GRID, BETA_GRID, KAPPA_GRID, capped=True)
        winner = min(fits, key=lambda m: fits[m][1])
        confusion[i, MODELS.index(winner)] += 1
    print(model, confusion[i])

with open(RESULTS_DIR / "model_recovery.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["generated_by"] + MODELS)
    for i, model in enumerate(MODELS):
        writer.writerow([model] + list(confusion[i]))
print("share recovered:", np.round(np.diag(confusion) / N_RECOVERY, 2))
print("saved", RESULTS_DIR / "model_recovery.csv")

# %% Model comparison per participant and block (bic.csv): BIC distance of each model to the best
# Distances below about 2 are not interpreted. "bayes_capped" only in A and B.
bic_rows = []
bic_values = {}  # {(code, block): {model: BIC}}, used in the block comparison
for row in block_rows:
    code, block = row["code"], row["block"]
    if (code, block) not in data:
        continue
    choices, bot_moves = data[(code, block)]
    fits = fit_all_models(choices, bot_moves, Q, H_GRID, ALPHA_GRID, BETA_GRID, KAPPA_GRID, capped=block != "C")
    best_bic = min(fit[1] for fit in fits.values())
    bic_values[(code, block)] = {m: fits[m][1] for m in fits}
    out = {"code": code, "variant": row["variant"], "block": block, "label": row["label"],
           "best": min(fits, key=lambda m: fits[m][1])}
    for model in MODELS:
        out[f"dbic_{model}"] = round(float(fits[model][1] - best_bic), 2) if model in fits else ""
    bic_rows.append(out)
    print(code, block, out["best"], {m: out[f"dbic_{m}"] for m in MODELS})

with open(RESULTS_DIR / "bic.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(bic_rows[0]))
    writer.writeheader()
    writer.writerows(bic_rows)
print("saved", RESULTS_DIR / "bic.csv")

# %% Block comparisons (step 6): B - A and C - B per participant, with the chance range of B - A
# Chance range: the Bayes model is fitted to A and B together (one parameter set), then played 1000 times
# against Y (A) and X (B); the 5th and 95th percentile of the simulated B - A show what chance alone gives.
MEASURES = ["win_rate", "switch_rate", "p_switch_win", "p_switch_loss", "p_switch_draw"]
profile_by_key = {(p["code"], p["block"]): p for p in profiles}
rng = np.random.default_rng(6)
comparison_rows = []
chance = {}  # {code: {measure: (p5, p95)}}
for code in codes:
    if not all((code, block) in data for block in ["A", "B", "C"]):
        continue  # dropout: no comparison
    _, _, _, ll_a, _, _, _ = fit_model(*data[(code, "A")], Q, H_GRID, BETA_GRID, KAPPA_GRID)
    _, _, _, ll_b, _, _, _ = fit_model(*data[(code, "B")], Q, H_GRID, BETA_GRID, KAPPA_GRID)
    i, j, k = np.unravel_index(np.argmax(ll_a + ll_b), ll_a.shape)
    h_ab, beta_ab, kappa_ab = H_GRID[i], BETA_GRID[j], KAPPA_GRID[k]

    differences = {m: [] for m in MEASURES}
    for _ in range(N_RANDOM):
        sim = {}
        for block in ["A", "B"]:
            bot_moves, recs, ages = list_info[BLOCK_INFO[block][1]]
            choices = simulate_player(len(bot_moves), bot_moves, h_ab, kappa_ab, beta_ab, Q, rng)
            sim[block] = profile_values(choices, bot_moves, None, None)
        for m in MEASURES:
            differences[m].append(sim["B"][m] - sim["A"][m])
    chance[code] = {m: np.nanpercentile(differences[m], [5, 95]) for m in MEASURES}

    out = {"code": code, "variant": profile_by_key[(code, "A")]["variant"],
           "fit_AB": f"h={h_ab:.2f} beta={beta_ab:.2f} kappa={kappa_ab:.2f}"}
    for m in MEASURES + ["h", "beta", "kappa"]:
        a, b, c = (profile_by_key[(code, block)][m] for block in ["A", "B", "C"])
        out[f"{m}_B-A"] = round(b - a, 3)
        if m in chance[code]:
            out[f"{m}_B-A_chance"] = f"[{chance[code][m][0]:.2f}, {chance[code][m][1]:.2f}]"
        out[f"{m}_C-B"] = round(c - b, 3)
    comparison_rows.append(out)

with open(RESULTS_DIR / "block_comparison.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(comparison_rows[0]))
    writer.writeheader()
    writer.writerows(comparison_rows)
print("saved", RESULTS_DIR / "block_comparison.csv")

# %% H3: P(switch | win) in B minus A per participant, with supporting hints (h3.csv)
# Predicted: positive. Supporting hints are only descriptive. Participants who did not believe in a human
# in A (opponent_guess) are looked at separately, not removed. Variant = order of A and B.
answers = {(row["code"], row["block"]): row for row in block_rows}
h3_rows = []
for out in comparison_rows:
    code = out["code"]
    pa, pb = profile_by_key[(code, "A")], profile_by_key[(code, "B")]
    qa, qb = answers[(code, "A")], answers[(code, "B")]
    h3 = {"code": code, "variant": out["variant"], "opponent_guess_A": qa["opponent_guess"],
          "p_switch_win_A": round(pa["p_switch_win"], 3), "n_win_A": pa["n_win"],
          "p_switch_win_B": round(pb["p_switch_win"], 3), "n_win_B": pb["n_win"],
          "B-A": out["p_switch_win_B-A"], "chance_5_95": out["p_switch_win_B-A_chance"],
          "not_figured_out_A": qa["not_figured_out"], "not_figured_out_B": qb["not_figured_out"],
          "responsiveness_A": qa["responsiveness"], "responsiveness_B": qb["responsiveness"],
          # higher = "reacting" fits comparatively better
          "bic_bayes-reacting_A": round(bic_values[(code, "A")]["bayes"] - bic_values[(code, "A")]["reacting"], 2),
          "bic_bayes-reacting_B": round(bic_values[(code, "B")]["bayes"] - bic_values[(code, "B")]["reacting"], 2)}
    h3_rows.append(h3)
    print(f"{code} (variant {h3['variant']}): P(switch | win) A {h3['p_switch_win_A']:.2f} (n = {h3['n_win_A']}), "
          f"B {h3['p_switch_win_B']:.2f} (n = {h3['n_win_B']}), B - A {h3['B-A']:+.2f}, chance {h3['chance_5_95']}")

with open(RESULTS_DIR / "h3.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(h3_rows[0]))
    writer.writeheader()
    writer.writerows(h3_rows)
print("saved", RESULTS_DIR / "h3.csv")
