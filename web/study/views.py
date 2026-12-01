import json

from django.db import IntegrityError, transaction
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST
import numpy as np

from rps_beliefs.bots import markov_bot_move, markov_table, outcome
from rps_beliefs.study import BLOCK_INFO, BLOCK_ORDER, load_bot_lists, next_participant, next_step
from .forms import BlockQuestionnaireForm, ConsentForm, FavoriteForm, FinalQuestionnaireForm, NoteForm

from .models import BlockQuestionnaire, FavoriteQuestionnaire, FinalQuestionnaire, Note, Participant, Trial

LISTS = load_bot_lists()
N_TRIALS = 150


def start(request: HttpRequest) -> HttpResponse:
    """Show the welcome page and create the participant once consent is given.

    A participant already known from the session is sent on to their next step, so a reload creates no second code.
    """
    if Participant.objects.filter(id=request.session.get("participant_id")).exists():
        return redirect("next")
    form = ConsentForm(request.POST or None)
    if form.is_valid():
        code, variant = next_participant(Participant.objects.count())
        p = Participant.objects.create(code=code, variant=variant, consent=True)
        request.session["participant_id"] = p.id
        return redirect("next")
    return render(request, "study/welcome.html", {"form": form})


def play(request: HttpRequest) -> HttpResponse:
    """Show the game page for the participant's current block.

    Score and next trial are counted from the saved trials, so a reload continues where it stopped.
    """
    p = get_object_or_404(Participant, id=request.session.get("participant_id"))
    step, pos = current_step(p)
    if step != "play":
        return redirect("next")
    block = BLOCK_ORDER[p.variant][pos - 1]
    label = BLOCK_INFO[block][0]
    trials = Trial.objects.filter(participant=p, block=block)
    context = {"label": label, "shown_trial": trials.count() + 1,
               "wins": trials.filter(outcome=0).count(), "losses": trials.filter(outcome=1).count(), "n_trials": N_TRIALS, "opponent_set": BLOCK_INFO[block][2], }
    return render(request, "study/play.html", context,)


@require_POST
def play_round(request: HttpRequest) -> JsonResponse:
    """Save one round and return the bot's move and the new score.

    The request body is JSON with shown_trial (1-based, as shown on the page), choice, first_choice, changes, rt_ms and timeouts.
    The trial is saved 0-based. Answers 400 for an invalid choice and 409 if shown_trial is not the next unsaved one.
    """
    p = get_object_or_404(Participant, id=request.session.get("participant_id"))
    step, pos = current_step(p)
    if step != "play":
        return JsonResponse({"error": "not in a block"}, status=409)
    block = BLOCK_ORDER[p.variant][pos - 1]
    label = BLOCK_INFO[block][0]
    data = json.loads(request.body)
    choice = data["choice"]
    first_choice = data["first_choice"]
    changes = data["changes"]
    shown_trial = data["shown_trial"]
    trials = Trial.objects.filter(participant=p, block=block)
    t = trials.count()
    if choice not in (0, 1, 2) or first_choice not in (0, 1, 2) or changes < 0:
        return JsonResponse({"error": "invalid choice"}, status=400)
    if shown_trial != t + 1 or t >= N_TRIALS:
        return JsonResponse({"error": "round out of sync"}, status=409)
    list_name = BLOCK_INFO[block][1]
    if list_name is None:
        history = trials.order_by("trial").values_list("choice", "outcome")
        past_choices = [row[0] for row in history]
        past_outcomes = [row[1] for row in history]
        trans = markov_table(past_choices, past_outcomes)
        if t > 0:
            last_choice, last_outcome = past_choices[t-1], past_outcomes[t-1]
        else:
            last_choice, last_outcome = 0, 0
        rng = np.random.default_rng([p.id, t])
        bot_move = markov_bot_move(trans, last_choice, last_outcome, rng)
        bot_favorite = None
    else:
        bot = LISTS[list_name]
        bot_move = bot["moves"][t]
        bot_favorite = bot["fav"][t]

    try:
        Trial.objects.create(participant=p, block=block, block_pos=pos, label=label, trial=t,
                             bot_favorite=bot_favorite, bot_move=bot_move, choice=choice, first_choice=first_choice, changes=changes, outcome=outcome(choice, bot_move),
                             rt_ms=data["rt_ms"], timeouts=data["timeouts"])
    except IntegrityError:
        return JsonResponse({"error": "already saved"}, status=409)
    return JsonResponse({"bot_move": bot_move,
                         "wins": trials.filter(outcome=0).count(),
                         "losses": trials.filter(outcome=1).count(),
                         "done": t + 1 == N_TRIALS})


@require_POST
def play_feedback(request: HttpRequest) -> JsonResponse:
    """Store the time from showing the result to pressing Weiter for the most recently saved round.

    The request body is JSON with shown_trial (1-based) and feedback_ms. Only an empty value is filled in.
    """
    p = get_object_or_404(Participant, id=request.session.get("participant_id"))
    data = json.loads(request.body)
    last = Trial.objects.filter(participant=p).order_by("-id").first()
    if last is not None and last.trial == data["shown_trial"] - 1 and last.feedback_ms is None:
        last.feedback_ms = data["feedback_ms"]
        last.save(update_fields=["feedback_ms"])
    return JsonResponse({"ok": True})


def current_step(p: Participant) -> tuple[str, int | None]:
    """Return the participant's next step, derived from the saved trials, notes, questionnaires and favorite answers.

    Same return value as next_step: (step, pos) with pos the block position 1-3 or None.
    """
    order = BLOCK_ORDER[p.variant]
    n_trials = {block: Trial.objects.filter(participant=p, block=block).count() for block in order}
    notes = set(Note.objects.filter(participant=p).values_list("block_pos", flat=True))
    questionnaires = set(BlockQuestionnaire.objects.filter(participant=p).values_list("block", flat=True))
    favorites = set(FavoriteQuestionnaire.objects.filter(participant=p).values_list("block", flat=True))
    final_done = FinalQuestionnaire.objects.filter(participant=p).exists()
    return next_step(order, n_trials, notes, questionnaires, favorites, final_done, N_TRIALS)


def next_page(request: HttpRequest) -> HttpResponse:
    """Redirect to the page of the participant's next step.

    A block without saved trials starts with the announcement page, otherwise the game continues directly.
    All other steps redirect by name, since the URL names equal the step names returned by next_step.
    """
    p = get_object_or_404(Participant, id=request.session.get("participant_id"))
    step, pos = current_step(p)
    if step == "play":
        block = BLOCK_ORDER[p.variant][pos - 1]
        if Trial.objects.filter(participant=p, block=block).exists():
            return redirect("play")
        return redirect("intro")
    return redirect(step)


def intro(request: HttpRequest) -> HttpResponse:
    """Show the announcement of the opponent before a block."""
    p = get_object_or_404(Participant, id=request.session.get("participant_id"))
    step, pos = current_step(p)
    if step != "play":
        return redirect("next")
    block = BLOCK_ORDER[p.variant][pos - 1]
    return render(request, "study/intro.html", {"pos": pos, "label": BLOCK_INFO[block][0]})


def note(request: HttpRequest) -> HttpResponse:
    """Show the note page after a block and save the note."""
    p = get_object_or_404(Participant, id=request.session.get("participant_id"))
    step, pos = current_step(p)
    if step != "note":
        return redirect("next")
    form = NoteForm(request.POST or None)
    if form.is_valid():
        new_note = form.save(commit=False)
        new_note.participant = p
        new_note.block_pos = pos
        new_note.save()
        return redirect("next")
    return render(request, "study/note.html", {"form": form, "pos": pos})


def questionnaire(request: HttpRequest) -> HttpResponse:
    """Show the questionnaire about one block and save the answers.

    The blocks are asked in the order they were played; the page shows only the block position, not the opponent's name.
    """
    p = get_object_or_404(Participant, id=request.session.get("participant_id"))
    step, pos = current_step(p)
    if step != "questionnaire":
        return redirect("next")
    block = BLOCK_ORDER[p.variant][pos - 1]
    form = BlockQuestionnaireForm(request.POST or None)
    if form.is_valid():
        answers = form.save(commit=False)
        answers.participant = p
        answers.block = block
        answers.save()
        return redirect("next")
    return render(request, "study/questionnaire.html", {"form": form, "pos": pos})


def favorite(request: HttpRequest) -> HttpResponse:
    """Show the questions about the opponent's favorite gesture for all three blocks and save the answers.

    One form per block in the order played, told apart by the prefix 1-3. The answers are saved only if all three forms are valid.
    """
    p = get_object_or_404(Participant, id=request.session.get("participant_id"))
    step, pos = current_step(p)
    if step != "favorite":
        return redirect("next")
    order = BLOCK_ORDER[p.variant]
    part_forms = [FavoriteForm(request.POST or None, prefix=str(part)) for part in range(1, 4)]
    valid = [form.is_valid() for form in part_forms]
    if all(valid):
        with transaction.atomic():
            for part, form in enumerate(part_forms, start=1):
                answers = form.save(commit=False)
                answers.participant = p
                answers.block = order[part - 1]
                answers.save()
        return redirect("next")
    return render(request, "study/favorite.html", {"part_forms": part_forms})


def final(request: HttpRequest) -> HttpResponse:
    """Show the two final questions and save the answers."""
    p = get_object_or_404(Participant, id=request.session.get("participant_id"))
    step, pos = current_step(p)
    if step != "final":
        return redirect("next")
    form = FinalQuestionnaireForm(request.POST or None)
    if form.is_valid():
        answers = form.save(commit=False)
        answers.participant = p
        answers.save()
        return redirect("next")
    return render(request, "study/final.html", {"form": form})


def debrief(request: HttpRequest) -> HttpResponse:
    """Show the debriefing page at the end of the session."""
    p = get_object_or_404(Participant, id=request.session.get("participant_id"))
    step, pos = current_step(p)
    if step != "debrief":
        return redirect("next")
    return render(request, "study/debrief.html")
