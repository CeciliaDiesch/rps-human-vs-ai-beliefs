# Rock-paper-scissors: human vs. AI beliefs

A small pilot project on **what makes people switch strategy** in a changing environment, and whether this depends on **who they believe their opponent is**.

Participants play rock-paper-scissors against an opponent with a hidden favorite gesture that changes at random times, but never lasts longer than 7 rounds. A Bayesian observer model serves as the normative reference, and a softmax choice model will be fitted to the participants' choices.

**Status:** simulation, model, fitting, switch analysis and the learning bot are implemented and tested in part. The web app (Django) runs locally with the full session (consent, three blocks with notes, questionnaires, debriefing) and CSV export, tested with simulated participants; hosting is still open. The evaluation (profiles per participant, model comparison, block comparisons) is complete and tested on simulated participants. No participant data have been collected yet.

## Experimental design (planned)

| Block | Opponent announced as | Actual opponent |
|---|---|---|
| A | Human | Pre-generated sequence (hidden favorite gesture, hazard rate *h*, maximum phase length) |
| B | AI 1 | Different pre-generated sequence with identical statistics |
| C | AI 2 | Learning bot that counters the participant's own patterns |

Each block has 150 rounds. The order of A and B alternates between participants; C always comes last.

The blocks are designed so that A → B mainly changes the believed identity of the opponent, and B → C mainly changes its actual policy. Both comparisons are not fully clean (see [Limitations](#limitations)).

Block A involves deception: the participant is told they play against a human. All participants give consent at the start and are debriefed at the end of the session.

The experiment is conducted in German.

## Main hypothesis

People switch more often after a win when they believe they play against an AI (B) than when they believe they play against a human (A), because against an AI they may feel "studied" and try not to be figured out. Main measure: P(switch | win) in B minus A, per participant. Counter-hypothesis: people attribute intentions to a human rather than to an AI, and therefore switch more often against a human as a precaution.

An earlier hypothesis (switching more often than the ideal observer after losses) was dropped: with the sequences X and Y, the ideal observer itself switches after 96–97 % of losses.

## Model

**Opponent (blocks A and B).** In each round, the opponent plays its favorite gesture with probability *q* = 0.8 and each of the other two gestures with probability (1 − *q*)/2. Between rounds, the favorite gesture switches to one of the other two (each with probability 1/2) with hazard rate *h* = 0.20. After *R* = 7 rounds of the same favorite, the switch is forced. A phase lasts 3.9 rounds on average, which gives an effective switch rate of about 0.25.

The maximum phase length was added after test play: with a constant *h* = 0.10, phases of up to 27 rounds occurred, which felt boring, easy to see through and implausible for a human opponent.

**Learning bot (block C).** The bot counts how often the participant played each gesture after a given combination of their last gesture and last outcome (win, loss, draw). It predicts the most frequent next gesture (ties broken at random) and plays the gesture that beats it.

**Ideal observer (knows the rule).** The normative reference tracks the favorite gesture *g* together with its phase age *r* = 1, …, *R*. The belief is a 3 × *R* array. Before each round it is propagated with

```math
P\big((g, r+1) \mid (g, r)\big) = 1 - h \quad (r < R), \qquad
P\big((g', 1) \mid (g, r)\big) = \frac{s_r}{2} \quad (g' \neq g), \qquad
s_r = \begin{cases} h & r < R \\ 1 & r = R \end{cases}
```

and then multiplied by the likelihood of the observed gesture (as in Step 2 below) and normalized. In round 0 the favorite is uniform with age 1. The ideal choice is the gesture with the highest expected value under the predicted favorite. This observer defines the reference for the switch classification.

**Person model (Bayesian observer with constant *h*).** Participants are not told the rule, so the model fitted to their choices assumes a constant hazard rate *h* without a maximum. The belief *b* over the three possible favorite gestures is updated after each round in two steps:

**Step 1, prediction** (the favorite gesture may have switched):

```math
b'_i = b_i\,(1-h) + (1-b_i)\,\frac{h}{2}
```

**Step 2, update** with the observed gesture *g* (Bayes' rule):

```math
b_i^{\text{new}} \propto b'_i \cdot P(g \mid i), \qquad
P(g \mid i) =
\begin{cases}
q & \text{if } g = i \\
(1-q)/2 & \text{if } g \neq i
\end{cases}
```

In log-odds, this update behaves approximately like a leaky evidence accumulator, with a leak set by *h*.

**Choice rule.** From the predicted gesture probabilities, the expected value of each choice is EV = P(win) − P(lose). Choices follow a softmax with inverse temperature β and a stickiness term κ for repeating one's last choice:

```math
P(c) \propto \exp\big(\beta\,\mathrm{EV}_c + \kappa\,[c = c_{t-1}]\big)
```

**Fitting.** The parameters (*h*, β, κ) are estimated by maximum likelihood on a grid, with *q* fixed to its true value. Parameter recovery on simulated players checks which parameters can be identified with the planned number of rounds. A participant's estimated *h* is compared with the range 0.25–0.30, where an observer with constant *h* predicts the opponent best (see [Preliminary simulation results](#preliminary-simulation-results)).

**Model comparison.** All models except win-stay/lose-shift use the same softmax with β and κ; they differ only in how the expected value of each gesture is formed. Models are compared per participant and block by BIC = *k* ln(*n*) − 2 LL (*k* free parameters, *n* = 150 rounds, LL the log-likelihood of the best parameters on a grid; smaller is better). Differences below about 2 are not interpreted.

| Model | Idea | Free parameters |
|---|---|---|
| Random | guesses in every round | 0 |
| Bayes | constant *h* (person model above) | *h*, β, κ |
| Bayes with maximum | knows *h* = 0.20 and the maximum of 7 rounds (only A and B) | β, κ |
| Win-stay/lose-shift | switch probability depends on the last outcome, target gesture 50/50 | 3 probabilities |
| Q-learning | learns the value of its own gestures (win 1, draw 0, loss −1), start 0 | α, β, κ |
| Reacting opponent | assumes the opponent counters its own last gesture (with *q* = 0.8) | β, κ |
| Markov player | counts which opponent gesture follows which, start 1 per cell | β, κ |

Win-stay/lose-shift has no κ, because its switch probabilities already contain the tendency to repeat; its best probabilities are the observed switch rates. In round 0, κ has no effect.

**Opponent sequences X and Y.** Both sequences are generated once from fixed seeds and are the same for all participants (X always as "AI 1", Y always as "human"). From 10,000 simulated sequences of 150 rounds, candidates had to meet these criteria: win rate of the ideal observer 0.53 ± 0.01 (the median), 36–38 switches of the favorite (median 37), each favorite in 1/3 ± 0.05 of the rounds, and at most 7 equal played gestures in a row. X and Y were required to have the same number of wins and switches. The final pair (seeds 186 and 3230; 79 wins and 36 switches each) was chosen after test play: the most even pair was rejected because many phases ended exactly at the maximum early on, and a first choice for Y was rejected because it started with too many equal gestures. Y was then required to have at most 4 equal gestures in a row and a most frequent gesture of at most 47 % in the first 30 rounds.

## Code

The functions live in `src/rps_beliefs/`. `explorations/explorations.py` is organized in cells (`# %%`) that can be run one by one in VS Code:

| Module | Function | Purpose |
|---|---|---|
| `bots` | `simulate_bot` | Generates the opponent's favorite gestures and played gestures, optionally with a maximum phase length |
| `bots` | `outcome` | Result of one round from the participant's view |
| `bots` | `markov_bot_move` | Learning bot's move: counters the participant's most frequent next gesture |
| `bots` | `markov_learn` | Updates the learning bot's count table with the participant's choice |
| `bots` | `markov_table` | Rebuilds the learning bot's count table from the rounds played so far (used by the web app) |
| `models` | `update_belief` | Bayesian belief update over the favorite gesture |
| `models` | `choice_probs` | Softmax choice probabilities with β and κ |
| `models` | `simulate_player` | Simulates a player's choices against a given opponent sequence |
| `models` | `ideal_choices` | Ideal choice per round for an observer with constant *h* |
| `models` | `predict_capped` | Prediction step of the ideal observer that knows the maximum phase length |
| `models` | `update_belief_capped` | Belief update over (favorite, phase age) |
| `models` | `ideal_choices_capped` | Ideal choice per round for the observer that knows the rule |
| `models` | `play_vs_markov` | Simulates a player against the learning bot |
| `fitting` | `log_likelihood` | Log-likelihood of a sequence of choices given (*h*, β, κ) |
| `fitting` | `fit_model` | Grid search for the maximum-likelihood parameters |
| `analysis` | `classify_switches` | Assigns each switch to one of six categories relative to the ideal observer |
| `analysis` | `switch_probs` | Switch probability after a win, loss or draw |
| `analysis` | `streak_lengths` | Outcome and streak length of each round |
| `analysis` | `switch_probs_streak` | Switch probability and case count by outcome and streak length |
| `analysis` | `phase_ages` | Age of the opponent's current phase in each round |
| `analysis` | `switch_probs_age` | Switch probability and case count by the opponent's phase age |
| `analysis` | `load_trials` | Reads the exported trials into choices and opponent gestures per participant and block |
| `comparison` | `run_model` | Expected values of a softmax model round by round, for given choices or while simulating |
| `comparison` | `softmax_log_likelihood` | Log-likelihood of choices under the softmax over given expected values |
| `comparison` | `fit_softmax_model` | Grid search for one softmax model of the model comparison |
| `comparison` | `wsls_fit`, `simulate_wsls` | Fits and simulates win-stay/lose-shift |
| `comparison` | `fit_all_models` | Fits all models to one block and returns log-likelihood, BIC and parameters |

`explorations/evaluation.py` is the evaluation of the exported data (cells, run after `python manage.py export_csv` in `web/`). It writes to `localdata/results/`: a profile table per participant and block with the ideal observer and a random player as comparison (`profiles.csv`, `categories_k.csv`), one figure per participant, a model recovery on simulated players (`model_recovery.csv`), the BIC distances per block (`bic.csv`), the block comparisons B − A and C − B with a chance range (`block_comparison.csv`) and the table for the main hypothesis (`h3.csv`).

Further cells simulate players, plot beliefs and log-odds, compare the observer with a simple leaky accumulator, compute win rates of an ideal player, and run parameter recovery. The cells are working notes from development, not a finished analysis pipeline.

The web app lives in `web/` (Django, SQLite) and imports the package directly. Participant data are stored locally and are not part of this repository.

## Setup

The project uses [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run python explorations/explorations.py
uv run pytest
```

## Preliminary simulation results

- With *q* = 0.8, *h* = 0.20 and a maximum phase length of 7, the ideal observer wins about 54 % of rounds (median 0.53, 5th–95th percentile 0.46–0.61; 10,000 sequences). A sequence has about 37.5 switches of the favorite (5th–95th percentile 32–44).
- An observer with constant *h* predicts the opponent's gestures best at *h* = 0.25–0.30 (mean log-likelihood per gesture −1.006 at 0.25 and −1.005 at 0.30, maximum on a grid with step 0.05), not at the parameter 0.20. From *h* = 0.30 on, its ideal choice is always the counter to the opponent's last gesture, which wins about as often as the observer that knows the rule.
- Parameter recovery (20 simulated players, true *h* 0.10–0.40, 150 rounds against sequences with the maximum): correlation of true and estimated values 0.73 for *h*, 0.76 for β and 0.80 for κ.
- With the sequences X and Y, the ideal observer that knows the rule wins 52.7 % of rounds and switches after 5 % of wins, 96–97 % of losses and 70–71 % of draws. With the earlier rule (*h* = 0.10, no maximum), the ideal player never switched after a win, and switched after about 70 % of losses and about 40 % of draws.
- The ideal observer's recommendation changes 61–63 times per block, so many switches fit it by chance with a window of *k* = 2 rounds: a random player has 26–27 % of its switches "on time" and 32–33 % "without cause". The switch categories are therefore always shown next to a random player and the ideal observer.
- Model recovery (60 simulated players per model against X and Y, parameters drawn from typical ranges): the generating model had the lowest BIC in 70 % (Bayes), 98 % (Bayes with maximum), 83 % (win-stay/lose-shift), 97 % (Q-learning), 88 % (Markov player) and 100 % (random, reacting opponent) of cases. Bayes with constant *h* was most often mistaken for Bayes with maximum (23 %).
- Against a simulated Bayesian player, the learning bot wins about 52 % of rounds (player: about 24 %).

## Limitations

- This is an informal pilot with a few participants. It can show tendencies and individual profiles, not reliable group differences.
- A and B differ not only in the announced identity but also in the opponent images and in the pre-generated sequence (chosen so that an ideal player wins equally often against both). In addition, only before the "human" opponent a waiting indicator is shown ("Dein Gegner macht sich bereit, bitte kurz warten.", 22 s) to make the announcement more plausible.
- In the pilot, the author sits in the room with every participant and pretends to play on a phone during the "human" block (part of the deception, resolved in the debriefing). This differs between A and B and would be missing if participants later take part online.
- The sequences X and Y were finally chosen after test play by the author, partly by subjective impression of the first rounds.
- Participants do not know that phases last at most 7 rounds. The fitted person model assumes a constant *h*, so it is misspecified for a participant who learns the maximum; its estimated *h* is therefore compared with a range (0.25–0.30), not with the parameter 0.20.
- B and C differ not only in the opponent's policy but also in the label ("AI 1" vs. "AI 2"). C always comes last, so practice or fatigue effects cannot be separated from the change of opponent.
- With 150 rounds, the hazard rate *h* that a participant assumes can only be estimated moderately well, partly because *h* and β can compensate for each other. This is strongest above *h* ≈ 0.30: there, the ideal choice no longer changes with *h* (it is always the counter to the opponent's last gesture), so a larger *h* can be traded for a larger β. In simulations, a true *h* of 0.25–0.30 was sometimes estimated at the upper grid edge (0.50) together with a high β. Estimates near or above 0.30 should therefore only be read roughly.
- The switch classification relative to the ideal observer only applies to blocks A and B, since the learning bot in C has no fixed *h*.
- The questionnaire asks whether the participant noticed anything about the opponent's behavior, "for example a particular strategy". The word "strategy" makes clear that the opponent's play is meant, but it may suggest that the opponent plays deliberately, also in blocks A and B.
- The estimated number of switches of the favorite gesture is asked only at the end of the session, after all three blocks, so it relies on memory (supported by the notes written after each block).

## Next steps

- Put the web app online (hosting)
- Run a pilot with a few participants
- Apply the evaluation and the model comparison to the pilot data

## Related work

- Behrens, T. E. J., Woolrich, M. W., Walton, M. E., & Rushworth, M. F. S. (2007). Learning the value of information in an uncertain world. *Nature Neuroscience*, 10, 1214–1221.
- Glaze, C. M., Kable, J. W., & Gold, J. I. (2015). Normative evidence accumulation in unpredictable environments. *eLife*, 4, e08825.
- Gallagher, H. L., Jack, A. I., Roepstorff, A., & Frith, C. D. (2002). Imaging the intentional stance in a competitive game. *NeuroImage*, 16, 814–821.
- Abu-Akel, A. M., Apperly, I. A., Wood, S. J., & Hansen, P. C. (2020). Re-imaging the intentional stance. *Proceedings of the Royal Society B*, 287, 20200244.
- Brockbank, E., & Vul, E. (2021). Humans fail to outwit adaptive rock, paper, scissors opponents. *Proceedings of the Annual Meeting of the Cognitive Science Society*, 43.

## Author

Cecilia Diesch

## License

[MIT](LICENSE)
