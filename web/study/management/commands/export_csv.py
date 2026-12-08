import csv
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand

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

        self.stdout.write(f"Exported to {export_dir}")
