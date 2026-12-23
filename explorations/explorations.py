# %% Setup
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import rps_beliefs

from rps_beliefs.analysis import classify_switches, load_trials, streak_lengths, switch_probs, switch_probs_streak
from rps_beliefs.bots import simulate_bot
from rps_beliefs.fitting import fit_model
from rps_beliefs.models import choice_probs, ideal_choices, ideal_choices_capped, play_vs_markov, simulate_player, update_belief
from rps_beliefs.study import BLOCK_INFO, BLOCK_ORDER, load_bot_lists

np.set_printoptions(precision=3, suppress=True)

# %% Test profile of 2 simulated players
h = 0.10
n = 150
q = 0.8
rng = np.random.default_rng(1)
fav, bot_moves = simulate_bot(n, h, rng, q)
choices_player_1 = simulate_player(n, bot_moves, 0.1, 0.5, 3, q, rng)
choices_player_2 = simulate_player(n, bot_moves, 0.3, -0.5, 3, q, rng)
choices_ideal = ideal_choices(bot_moves, h, q)
idx_switches_1, category_1 = classify_switches(choices_player_1, choices_ideal, 2)
category_counts_1 = np.bincount(category_1, minlength=6)
idx_switches_2, category_2 = classify_switches(choices_player_2, choices_ideal, 2)
category_counts_2 = np.bincount(category_2, minlength=6)
switch_probs_player_1 = switch_probs(choices_player_1, bot_moves)
switch_probs_player_2 = switch_probs(choices_player_2, bot_moves)
switch_probs_ideal = switch_probs(choices_ideal, bot_moves)
switch_probs_streak_player_1, count_player_1 = switch_probs_streak(choices_player_1, bot_moves)
switch_probs_streak_player_2, count_player_2 = switch_probs_streak(choices_player_2, bot_moves)
switch_probs_streak_ideal, count_ideal = switch_probs_streak(choices_ideal, bot_moves)
print(f"{idx_switches_1, category_1=}")
print(f"{category_counts_1=}")
print(f"{idx_switches_2, category_2=}")
print(f"{category_counts_2=}")
print(f"{switch_probs_player_1=}")
print(f"{switch_probs_player_2=}")
print(f"{switch_probs_ideal=}")
print(f"{switch_probs_streak_ideal=}")
print(f"{switch_probs_streak_player_1=} ")
print(f"{switch_probs_streak_player_2=} ")
print(f"{count_player_1=}")
print(f"{count_player_2=}")
print(f"Win rate player 1: {np.mean(bot_moves == (choices_player_1 + 1) % 3):.2f}")
print(f"Win rate player 2: {np.mean(bot_moves == (choices_player_2 + 1) % 3):.2f}")
print(f"Win rate ideal: {np.mean(bot_moves == (choices_ideal + 1) % 3):.2f}")

# %% Profile table
names = ["too early", "on time", "too late", "without cause", "on time, wrong", "too late, wrong"]
print(f"{'':22}{'Player 1':>12}{'Player 2':>12}{'ideal':>8}")
print(f"{'Total switches':22}{len(idx_switches_1):>12}{len(idx_switches_2):>12}{np.sum(np.diff(choices_ideal) != 0):>8}")
for i in range(6):
    print(f"{names[i]:22}{category_counts_1[i]:>12}{category_counts_2[i]:>12}{'–':>8}")
outcome_names = ["after win", "after loss", "after draw"]
for i in range(3):
    print(f"{outcome_names[i]:22}{switch_probs_player_1[i]:>12.2f}{switch_probs_player_2[i]:>12.2f}{switch_probs_ideal[i]:>8.2f}")

# %% Test play_vs_markov: win rates
rng = np.random.default_rng(1)
player_wins = np.zeros(50)
bot_wins = np.zeros(50)
for rep in range(50):                                        # 50 games
    choices, bot_moves, _ = play_vs_markov(150, 0.1, 3, 0.5, 0.8, rng)
    player_wins[rep] = np.mean(bot_moves == (choices + 1) % 3)   # person beats bot
    bot_wins[rep] = np.mean(choices == (bot_moves + 1) % 3)      # bot beats person
print(f"{player_wins.mean()=:.3f}, {bot_wins.mean()=:.3f}")   # expected: about 0.235 and 0.524

# %% Test switch_probs_streak
choices = np.array([0, 0, 0, 2, 1, 0, 0, 0])
bot_moves = np.array([1, 1, 1, 1, 0, 0, 2, 2])
# switch_probs_by_streak, count = switch_probs_streak(choices, bot_moves)
# print(f"{switch_probs_by_streak=}")
choices, bot_moves, trans = play_vs_markov(150, 0.1, 3, 0.5, 0.8, rng)
print(f"{np.sum(trans)}")

# %% Test streak_lengths
choices = np.array([0, 0, 0, 2, 1, 0, 0, 0])
bot_moves = np.array([1, 1, 1, 1, 0, 0, 2, 2])
outcomes, streak_len = streak_lengths(choices, bot_moves)
print(f"{streak_len=}")

# %% Test switch_probs: simulated player vs ideal player
h = 0.10
n = 150
q = 0.8
rng = np.random.default_rng(5)
fav, bot_moves = simulate_bot(n, h, rng, q)

h_obs = 0.10
beta = 3
kappa = 0.5
choices_simulated_player = simulate_player(n, bot_moves, h_obs, kappa, beta, q, rng)
switch_probs_player = switch_probs(choices_simulated_player, bot_moves)
switch_probs_streak_player, count_player = switch_probs_streak(choices_simulated_player, bot_moves)
choices_ideal = ideal_choices(bot_moves, h_obs, q)
switch_probs_ideal = switch_probs(choices_ideal, bot_moves)
switch_probs_streak_ideal, count_ideal = switch_probs_streak(choices_ideal, bot_moves)
print(f"{switch_probs_player=}")
print(f"{switch_probs_ideal=}")
print(f"{switch_probs_streak_ideal=}")
print(f"{switch_probs_streak_player=} ")

# %% Test switch_probs
choices = np.array([0, 0, 2, 2, 2, 1, 1])
bot_moves = np.array([1, 2, 0, 2, 1, 1, 0])
print(f"{switch_probs(choices, bot_moves)=}")   # expected: [0, 1, 0]

choices = np.array([0, 2, 2, 2])
bot_moves = np.array([2, 1, 1, 0])
print(f"{switch_probs(choices, bot_moves)=}")   # expected: [nan, 0.333, nan]

# %% 20 simulated players for the recovery test (bot with maximum phase length, 23.12.)
h = 0.20    # probability that the bot's favorite gesture changes
max_run = 7 # forced change after max_run rounds of the same favorite
n = 150
q = 0.8
rng = np.random.default_rng(1)
h_grid = np.linspace(0.05, 0.5, 10)      # 10 values from 0.05 to 0.5, step 0.05
beta_grid = np.linspace(0.5, 10, 10)
kappa_grid = np.linspace(-1.5, 2, 8)
true_vals = np.zeros((20, 3))    # true h, β, κ per person
fit_vals = np.zeros((20, 3))     # estimated h, β, κ

for player in range(20):
    fav, bot_moves = simulate_bot(n, h, rng, q, max_run=max_run)
    h_obs = rng.uniform(0.10, 0.40)   # well inside the h grid, no outliers at the grid edge
    beta = rng.uniform(1, 8)
    kappa = rng.uniform(-1, 1)
    choices = simulate_player(n, bot_moves, h_obs, kappa, beta, q, rng)
    h_fit, beta_fit, kappa_fit, ll_grid, i, j, k = fit_model(choices, bot_moves, q, h_grid, beta_grid, kappa_grid)
    true_vals[player] = [h_obs, beta, kappa]
    fit_vals[player] = [h_fit, beta_fit, kappa_fit]
    print(f"max_ll_combination for player(h_true ={h_obs}, beta_true={beta},kappa_true={kappa}): h={h_fit}, beta={beta_fit}, kappa={kappa_fit}")

for p, name in enumerate(["h", "β", "κ"]):
    r = np.corrcoef(true_vals[:, p], fit_vals[:, p])[0, 1]
    mean_abs = np.mean(np.abs(fit_vals[:, p] - true_vals[:, p]))
    print(f"{name}: correlation true/estimated = {r:.2f}, mean absolute error = {mean_abs:.3f}")

# %% Recovery plot
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
names = ["h", "β", "κ"]
for p in range(3):
    ax = axes[p]
    ax.plot(true_vals[:, p], fit_vals[:, p], "o")                 # one point per person
    lo = min(true_vals[:, p].min(), fit_vals[:, p].min())
    hi = max(true_vals[:, p].max(), fit_vals[:, p].max())
    ax.plot([lo, hi], [lo, hi], "--", color="gray")              # diagonal: estimated = true
    ax.set_xlabel(f"true {names[p]}")
    ax.set_ylabel(f"estimated {names[p]}")
fig.tight_layout()
plt.show()

# %% Which constant h fits the bot with maximum phase length?
# Observer with constant h (update_belief): how well does it predict the next bot gesture,
# and how often does its ideal choice win? Averaged over many simulated lists.
h, max_run, n, q = 0.20, 7, 150, 0.8
n_lists = 500
h_grid = np.linspace(0.05, 0.5, 10)
ll_per_round = np.zeros((n_lists, len(h_grid)))   # mean log-likelihood of a bot gesture
win_rate = np.zeros((n_lists, len(h_grid)))
rng = np.random.default_rng(2)
for l in range(n_lists):
    fav, bot_moves = simulate_bot(n, h, rng, q, max_run=max_run)
    for i, h_c in enumerate(h_grid):
        b = np.array([1/3, 1/3, 1/3])
        ll = 0
        for t in range(n):
            b_prime = b * (1 - h_c) + (1 - b) * h_c / 2           # predicted favorite, as in choice_probs
            p_bot = q * b_prime + (1 - q) / 2 * (1 - b_prime)     # predicted bot gesture
            ll += np.log(p_bot[bot_moves[t]])
            b = update_belief(b, bot_moves[t], h_c, q)
        ll_per_round[l, i] = ll / n
        choices = ideal_choices(bot_moves, h_c, q)
        win_rate[l, i] = np.mean(bot_moves == (choices + 1) % 3)

mean_ll = ll_per_round.mean(axis=0)
mean_win = win_rate.mean(axis=0)
print("h grid:          ", h_grid)
print("mean ll / round: ", mean_ll)
print("mean win rate:   ", mean_win)
print(f"best h by log-likelihood: {h_grid[np.argmax(mean_ll)]:.2f}, best h by win rate: {h_grid[np.argmax(mean_win)]:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, values, label in [(axes[0], mean_ll, "mean log-likelihood per bot gesture"), (axes[1], mean_win, "mean win rate of ideal choice")]:
    ax.plot(h_grid, values, "o-", color="black")
    ax.axvline(0.20, color="gray", linestyle="--", label="h = 0.20 (bot parameter)")
    ax.axvline(0.25, color="gray", linestyle=":", label="0.25 (effective rate)")
    ax.set_xlabel("constant h of the observer")
    ax.set_ylabel(label)
    ax.legend()
fig.suptitle(f"Bot with h = {h}, max_run = {max_run}, {n_lists} lists of {n} rounds")
fig.tight_layout()
plt.show()

# %% Choice test
b = np.array([0.903, 0.048, 0.048])
h = 0.06
last_choice = 1
q = 0.7
for beta in [0.5, 2, 10]:
    for kappa in [0, 1]:
        print(f"{beta=}, {kappa=}: {choice_probs(b, h, beta, kappa, last_choice, q)}")

# %% Test player
h = 0.10    # probability that the bot's favorite gesture changes
n = 150      # number of rounds
q = 0.8
rng = np.random.default_rng(1)
fav, bot_moves = simulate_bot(n, h, rng, q)

h_obs = 0.15
beta = 3
kappa = 0.5
choices = simulate_player(n, bot_moves, h_obs, kappa, beta, q, rng)

h_grid = np.linspace(0.01, 0.4, 15)      # 15 values from 0.01 to 0.4
beta_grid = np.linspace(0.5, 10, 15)
kappa_grid = np.linspace(-1, 2, 9)
h_fit, beta_fit, kappa_fit, ll_grid, i, j, k = fit_model(choices, bot_moves, q, h_grid, beta_grid, kappa_grid)
print(f"max_ll_combination: h={h_fit}, beta={beta_fit}, kappa={kappa_fit}")

# %% Heatmap
fig, ax = plt.subplots()
im = ax.imshow(ll_grid[:, :, k], origin="lower", aspect="auto",
               extent=[beta_grid[0], beta_grid[-1], h_grid[0], h_grid[-1]], vmin=ll_grid.max() - 10)   # real values on the axes
fig.colorbar(im, ax=ax, label="Log-Likelihood")
ax.set_xlabel("β")
ax.set_ylabel("h")
plt.show()

# %% Ideal player
rng = np.random.default_rng(1)
n = 100

for h in [0, 0.04, 0.06, 0.1]:
    for q in [0.6, 0.7, 0.8]:
        rates = np.zeros(50)
        for rep in range(50):                       # 50 repetitions
            fav, bot_moves = simulate_bot(n, h, rng, q)
            choices = ideal_choices(bot_moves, h, q)
            wins = np.sum(bot_moves == (choices + 1) % 3)
            rates[rep] = wins / n
        print(f"{h=}, {q=}: {rates.mean():.3f}")


# %% Beliefs plot
h = 0.10
q = 0.8
n = 150
rng = np.random.default_rng(1)
fav, moves = simulate_bot(n, h, rng, q)

b = np.array([1/3, 1/3, 1/3])
beliefs = np.zeros((n, 3))
for t in range(n):
    b = update_belief(b, moves[t], h, q)    # ideal observer with the true h
    beliefs[t] = b

n_favorite_changes = (np.diff(fav) != 0).sum()
print(f"Number of favorite gesture changes: {n_favorite_changes}")

fig, (ax, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 8))
ax.plot(moves, ".", label="Played gestures")
ax.plot(fav, "-", label="Favorite gestures")
ax.set_ylabel("Gesture")
ax.set_yticks([0, 1, 2], ["Rock", "Scissors", "Paper"])
ax.legend()

ax2.plot(beliefs[:, 0], "-", color="black", label="Belief rock")
ax2.plot(beliefs[:, 1], "-", color="silver", label="Belief scissors")
ax2.plot(beliefs[:, 2], "-", color="green", label="Belief paper")
ax2.set_xlabel("Round")
ax2.set_ylabel("Belief")
ax2.legend()

fig.tight_layout()
plt.show()
# %% Leak comparison
h = 0.06    # probability that the bot's favorite gesture changes
n = 30      # number of rounds
q = 0.7
L = np.zeros((2, n))            # row 0: observer with h=0, row 1: with h=0.06
L_simple = np.zeros(n)
L_simple_0 = 0
for t in range(n):
    L_simple_0 = (1 - 0.09) * L_simple_0 + 1.54
    L_simple[t] = L_simple_0

moves_stone = np.zeros(n, dtype=int)

for i, h_obs in enumerate([0, 0.06]):
    b = np.array([1/3, 1/3, 1/3])   # reset the belief for each h_obs
    for t in range(n):              # each pass takes the move at position t and the belief of the previous step; b is updated and its log-odds are stored in L
        b = update_belief(b, moves_stone[t], h_obs, q)
        L[i, t] = np.log(b[0]/b[1])

fig, ax = plt.subplots(figsize=(10, 8))
ax.plot(L[0], "-", color="black", label="Log-odds rock/scissors h=0 ")
ax.plot(L[1], "-", color="silver", label="Log-odds rock/scissors h=0.06")
ax.plot(L_simple, "--", color="red", label="L_simple")

ax.axhline(0, color="gray", linestyle="--")
ax.set_xlabel("Round")
ax.set_ylabel("Log-odds rock/scissors")
ax.legend()

fig.tight_layout()
plt.show()


# %% Choose lists X and Y for the web app (rule with maximum phase length, 23.12.)
# runs several minutes; overwrites bot_lists.json
n, h, q, max_run = 150, 0.20, 0.8, 7
n_seeds = 10000
start = 30   # first rounds checked for an even start
wins = np.zeros(n_seeds, dtype=int)
n_switches = np.zeros(n_seeds, dtype=int)
fav_shares = np.zeros((n_seeds, 3))
longest_moves = np.zeros(n_seeds, dtype=int)
longest_start = np.zeros(n_seeds, dtype=int)
max_share_start = np.zeros(n_seeds)
for seed in range(n_seeds):
    fav, bot_moves = simulate_bot(n, h, np.random.default_rng(seed), q, max_run=max_run)
    choices = ideal_choices_capped(bot_moves, h, q, max_run)
    wins[seed] = np.sum(bot_moves == (choices + 1) % 3)
    n_switches[seed] = np.sum(fav[1:] != fav[:-1])
    fav_shares[seed] = np.bincount(fav, minlength=3) / n
    run = 1   # length of the current run of equal bot moves
    for t in range(1, n):
        if bot_moves[t] == bot_moves[t - 1]:
            run += 1
        else:
            run = 1
        longest_moves[seed] = max(longest_moves[seed], run)
        if t < start:
            longest_start[seed] = max(longest_start[seed], run)
    max_share_start[seed] = np.bincount(bot_moves[:start], minlength=3).max() / start

# win rate near the median 0.53, switches near the median 37 (effective rate about 0.25),
# each favorite about 1/3 of the rounds, at most max_run equal bot moves in a row
ok = ((np.abs(wins / n - 0.53) <= 0.01) & (np.abs(n_switches - 37) <= 1)
      & np.all(np.abs(fav_shares - 1/3) <= 0.05, axis=1) & (longest_moves <= max_run))
candidates = np.flatnonzero(ok)
spread = np.sum((fav_shares - 1/3) ** 2, axis=1)   # how far the favorite shares are from 1/3

for seed in candidates[np.lexsort((spread[candidates], n_switches[candidates], wins[candidates]))]:
    print(f"{seed=}, wins={wins[seed]}, switches={n_switches[seed]}, spread={spread[seed]:.5f}, "
          f"longest run first {start}={longest_start[seed]}, max share first {start}={max_share_start[seed]:.2f}")

# Chosen after test play (23.12.), X and Y with the same wins (79) and switches (36):
# - the most even pair overall (1019, 8654) was rejected: in 8654 many phases end exactly at max_run early on
# - the most even pair with 79 wins and 36 switches (186, 7566): 186 felt good as X; 7566 was rejected
#   because it starts with too many equal moves (6 rock in a row, max share 0.57 in the first 30 rounds)
# - Y = the most even remaining list in that group with at most 4 equal moves in a row and a max share
#   of at most 0.47 (the value of 186) in the first 30 rounds
seed_x, seed_y = 186, 3230
print(f"{seed_x=}, {seed_y=}")

bot_lists = {}
for name, seed in [("X", seed_x), ("Y", seed_y)]:
    fav, bot_moves = simulate_bot(n, h, np.random.default_rng(seed), q, max_run=max_run)
    bot_lists[name] = {"seed": int(seed), "fav": fav.tolist(), "moves": bot_moves.tolist()}
with open(Path(rps_beliefs.__file__).parent / "bot_lists.json", "w") as f:
    json.dump(bot_lists, f)

# %% Read exported trials (run simulate_participants and export_csv in web/ first)
export_path = Path(rps_beliefs.__file__).parents[2] / "localdata" / "export" / "trials.csv"
data = load_trials(export_path)
print(sorted(data))

# %% Check export against simulation
# same settings as web/study/management/commands/simulate_participants.py: code, i, variant, h_obs, kappa, beta
sims = [("P01", 1, 1, 0.1, 0.5, 3), ("P02", 2, 2, 0.3, -0.5, 3)]
q = 0.8
lists = load_bot_lists()
for code, i, variant, h_obs, kappa, beta in sims:
    order = BLOCK_ORDER[variant]
    for pos in range(1, 4):
        block = order[pos - 1]
        rng = np.random.default_rng([i, pos])
        list_name = BLOCK_INFO[block][1]
        if list_name is None:
            choices, bot_moves, _ = play_vs_markov(150, h_obs=h_obs, beta=beta, kappa=kappa, q=q, rng=rng)
        else:
            bot_moves = np.array(lists[list_name]["moves"])
            choices = simulate_player(150, bot_moves, h_obs=h_obs, kappa=kappa, beta=beta, q=q, rng=rng)
        exported_choices, exported_bot_moves = data[(code, block)]
        same = np.array_equal(choices, exported_choices) and np.array_equal(bot_moves, exported_bot_moves)
        print(code, block, same)

# %% Run analysis on export
h_grid = np.linspace(0.05, 0.5, 10)      # same grid as the recovery test, contains 0.25 and 0.30
beta_grid = np.linspace(0.5, 10, 10)
kappa_grid = np.linspace(-1.5, 2, 8)
for key in sorted(data):
    code, block = key
    choices, bot_moves = data[key]
    probs = switch_probs(choices, bot_moves)
    outcomes, streak_len = streak_lengths(choices, bot_moves)
    h_fit, beta_fit, kappa_fit, _, _, _, _ = fit_model(choices, bot_moves, q, h_grid, beta_grid, kappa_grid)
    print(f"{code} {block}: switch_probs={probs}, longest streak={max(streak_len)}, "
          f"fit h={h_fit:.2f} beta={beta_fit:.2f} kappa={kappa_fit:.2f}")
    if block != "C":   # classify_switches only for the list blocks
        recs = ideal_choices_capped(bot_moves, 0.20, q, 7)
        idx, category = classify_switches(choices, recs, 2)
        print("    switches per category 0-5:", np.bincount(category, minlength=6))
