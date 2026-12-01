import json
from importlib.resources import files


BLOCK_INFO = {"A": ("Mensch", "Y", "human"), "B": ("KI 1", "X", "ai"), "C": ("KI 2", None, "ai")}
BLOCK_ORDER = {1: ["A", "B", "C"], 2: ["B", "A", "C"]}


def next_participant(n_existing: int) -> tuple[str, int]:
    """Return code and variant for the next participant.

    n_existing is the number of participants already stored. Variants alternate 1, 2, 1, ..."""
    n = n_existing + 1
    variant = 1 if n % 2 == 1 else 2
    return f"P{n:02d}", variant


def load_bot_lists() -> dict:
    """Load the bot lists bundled with the study package.

    Returns a dict with keys "X" and "Y", each holding seed, fav and moves (150 entries each)."""
    text = files("rps_beliefs").joinpath("bot_lists.json").read_text(encoding="utf-8")
    return json.loads(text)


def next_step(order: list[str], n_trials: dict[str, int], notes: set[int],
              questionnaires: set[str], favorites: set[str], final_done: bool, n: int) -> tuple[str, int | None]:
    """Return the next step of a participant from what is already saved.

    order is the block order of the variant, n_trials the number of saved trials per block,
    notes the block positions that have a note, questionnaires the blocks that have a questionnaire,
    favorites the blocks that have answers about the favorite gesture.
    Returns (step, pos) with step "play", "note", "questionnaire", "favorite", "final" or "debrief";
    pos is the block position 1-3, None for "favorite", "final" and "debrief".
    """
    for pos, block in enumerate(order, start=1):
        n_saved = n_trials.get(block, 0)
        if n_saved < n:
            return ("play", pos)
        if pos not in notes:
            return ("note", pos)
    for pos, block in enumerate(order, start=1):
        if block not in questionnaires:
            return ("questionnaire", pos)
    for block in order:
        if block not in favorites:
            return ("favorite", None)
    if not final_done:
        return ("final", None)
    return ("debrief", None)
