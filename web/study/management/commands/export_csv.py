import csv
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand

from rps_beliefs.study import BLOCK_INFO, BLOCK_ORDER
from study.models import (BlockQuestionnaire, FavoriteQuestionnaire, FinalQuestionnaire,
                          Note, Participant, Trial)


def write_model_csv(model, path: Path) -> None:
    """Write all saved objects of one model as a CSV file.

    model is a model class such as Trial. The header holds the field names without id; each row is one
    object, with the participant code in place of the participant.
    """
    names = []
    for field in model._meta.fields:
        if field.name != "id":
            names.append(field.name)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(names)
        for obj in model.objects.order_by("id"):
            values = []
            for name in names:
                values.append(getattr(obj, name))
            writer.writerow(values)


def answer_values(obj, names: list[str]) -> list:
    """Return the values of the given fields of one saved answer.

    obj is a model object or None if the answer is missing. Returns a list as long as names, with empty
    strings if obj is None.
    """
    values = []
    for name in names:
        if obj is None:
            values.append("")
        else:
            values.append(getattr(obj, name))
    return values


def write_blocks_csv(path: Path) -> None:
    """Write one row per participant and block with the note and all questionnaire answers.

    Rows follow the order in which each participant played the blocks. The note is matched to its block
    through BLOCK_ORDER; missing answers give empty cells. Only raw answers, nothing is computed.
    """
    bq_names = []
    for field in BlockQuestionnaire._meta.fields:
        if field.name not in ["id", "participant", "block"]:
            bq_names.append(field.name)
    fav_names = ["favorite", "favorite_switches"]
    fin_names = ["ki2_vs_ki1", "ai_image"]
    header = ["code", "variant", "block", "block_pos", "label", "note"] + bq_names + fav_names + fin_names

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for p in Participant.objects.order_by("id"):
            final = FinalQuestionnaire.objects.filter(participant=p).first()
            order = BLOCK_ORDER[p.variant]
            for pos in range(1, 4):
                block = order[pos - 1]
                label = BLOCK_INFO[block][0]
                note = Note.objects.filter(participant=p, block_pos=pos).first()
                bq = BlockQuestionnaire.objects.filter(participant=p, block=block).first()
                fav = FavoriteQuestionnaire.objects.filter(participant=p, block=block).first()

                row = [p.code, p.variant, block, pos, label] + answer_values(note, ["text"])
                row = row + answer_values(bq, bq_names) + answer_values(fav, fav_names) + answer_values(final, fin_names)
                writer.writerow(row)


class Command(BaseCommand):
    help = "Export the study data as CSV files to localdata/export/."

    def handle(self, *args, **options):
        export_dir = settings.BASE_DIR.parent / "localdata" / "export"
        export_dir.mkdir(parents=True, exist_ok=True)

        write_model_csv(Participant, export_dir / "participants.csv")
        write_model_csv(Trial, export_dir / "trials.csv")
        write_model_csv(Note, export_dir / "notes.csv")
        write_model_csv(BlockQuestionnaire, export_dir / "block_questionnaires.csv")
        write_model_csv(FavoriteQuestionnaire, export_dir / "favorite_questionnaires.csv")
        write_model_csv(FinalQuestionnaire, export_dir / "final_questionnaires.csv")
        write_blocks_csv(export_dir / "blocks.csv")

        self.stdout.write(f"Exported to {export_dir}")
