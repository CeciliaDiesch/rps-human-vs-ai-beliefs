import numpy as np
from django.core.management.base import BaseCommand
from django.db import transaction

from rps_beliefs.bots import outcome
from rps_beliefs.models import play_vs_markov, simulate_player
from rps_beliefs.study import BLOCK_INFO, BLOCK_ORDER, load_bot_lists, next_participant
from study.models import (BlockQuestionnaire, FavoriteQuestionnaire, FinalQuestionnaire,
                          Note, Participant, Trial)

N_TRIALS = 150
Q = 0.8


def save_trials(p: Participant, block: str, pos: int, choices: np.ndarray, bot_moves: np.ndarray,
                bot_favs: list[int] | None) -> None:
    """Save the simulated rounds of one block as Trial rows.

    choices and bot_moves have shape (N_TRIALS,); bot_favs holds the bot's favorite gesture per round, or is
    None in block C. rt_ms and first_choice are placeholders, as simulated players have no clicks.
    """
    label = BLOCK_INFO[block][0]
    for t in range(N_TRIALS):
        choice = int(choices[t])
        bot_move = int(bot_moves[t])
        if bot_favs is None:
            bot_favorite = None
        else:
            bot_favorite = bot_favs[t]
        Trial.objects.create(participant=p, block=block, block_pos=pos, label=label, trial=t,
                             bot_favorite=bot_favorite, bot_move=bot_move, choice=choice,
                             outcome=outcome(choice, bot_move), rt_ms=1000, first_choice=choice)


def simulate_participant(i: int, h_obs: float, kappa: float, beta: float) -> Participant:
    """Create one complete simulated participant with all blocks and placeholder answers.

    i is the participant number and sets the random seed [i, pos] of each block, so that every block can be
    simulated again later. Returns the new participant; nothing is saved if an error occurs.
    """
    lists = load_bot_lists()
    with transaction.atomic():
        code, variant = next_participant(Participant.objects.count())
        p = Participant.objects.create(code=code, variant=variant, consent=True)
        order = BLOCK_ORDER[variant]
        for pos in range(1, 4):
            block = order[pos - 1]
            rng = np.random.default_rng([i, pos])
            list_name = BLOCK_INFO[block][1]
            if list_name is None:
                # Block C: the bot moves come from play_vs_markov's own random draws, not from the app's
                # seed [p.id, t], so they differ from what the app would have played. Only for the export test.
                choices, bot_moves, _ = play_vs_markov(N_TRIALS, h_obs=h_obs, beta=beta, kappa=kappa, q=Q, rng=rng)
                save_trials(p, block, pos, choices, bot_moves, None)
            else:
                bot_moves = lists[list_name]["moves"]
                favs = lists[list_name]["fav"]
                choices = simulate_player(N_TRIALS, bot_moves, h_obs=h_obs, kappa=kappa, beta=beta, q=Q, rng=rng)
                save_trials(p, block, pos, choices, bot_moves, favs)

            Note.objects.create(participant=p, block_pos=pos, text="simulated")
            BlockQuestionnaire.objects.create(participant=p, block=block, opponent_guess="simulated",
                                              responsiveness=3, noticed="simulated")
            FavoriteQuestionnaire.objects.create(participant=p, block=block, favorite="no")
        FinalQuestionnaire.objects.create(participant=p, ki2_vs_ki1="simulated", ai_image="simulated")
    return p


class Command(BaseCommand):
    help = "Add 2 simulated participants with all blocks and placeholder answers (for testing only)."

    def handle(self, *args, **options):
        for i in range(1, 3):
            if i == 1:
                h_obs, kappa, beta = 0.1, 0.5, 3
            else:
                h_obs, kappa, beta = 0.3, -0.5, 3
            p = simulate_participant(i, h_obs, kappa, beta)
            self.stdout.write(f"{p.code} (variant {p.variant}): h_obs={h_obs}, kappa={kappa}, beta={beta}")
