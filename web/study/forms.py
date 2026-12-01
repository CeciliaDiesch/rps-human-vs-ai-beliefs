from django import forms
from .models import BlockQuestionnaire, FinalQuestionnaire, Note


class ConsentForm(forms.Form):
    """Consent checkbox on the welcome page; the form is only valid if the box is ticked."""
    consent = forms.BooleanField(
        required=True,
        label="Ich bin einverstanden, dass meine Spieldaten anonym für dieses Projekt gespeichert werden.",
        error_messages={"required": "Bitte bestätige die Einwilligung, um teilzunehmen."},
    )


class NoteForm(forms.ModelForm):
    """Free-text note after a block; the text must not be empty."""

    class Meta:
        model = Note
        fields = ["text"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["text"].required = True


class BlockQuestionnaireForm(forms.ModelForm):
    """Questions about the opponent of one block, shown once per block at the end of the session.

    opponent_guess, noticed and both ratings are required; the reasons for switching and reason_other are optional.
    """

    class Meta:
        model = BlockQuestionnaire
        exclude = ["participant", "block"]
        widgets = {
            "responsiveness": forms.RadioSelect(),
            "change_freq": forms.RadioSelect(),
            "reason_other": forms.TextInput(),
        }
        labels = {
            "opponent_guess": "Gegen wen hast du gespielt?",
            "responsiveness": "Wie sehr hat dein Gegner auf dich reagiert? (1 = gar nicht, 5 = sehr stark)",
            "noticed": "Ist dir am Verhalten deines Gegners etwas aufgefallen? Wenn ja, was?",
            "change_freq": "Hat sich das Verhalten deines Gegners im Lauf des Spiels verändert? Wenn ja, wie oft ungefähr?",
            "after_loss": "nach einer Niederlage",
            "after_losses": "nach mehreren Niederlagen hintereinander",
            "opponent_changed": "der Gegner schien anders zu spielen als vorher",
            "not_figured_out": "damit mein Gegner mich nicht durchschaut",
            "opponent_reacted": "der Gegner schien auf mich zu reagieren",
            "variety": "aus Abwechslung",
            "intuition": "Intuition, kein bestimmter Grund",
            "dont_remember": "weiß ich nicht mehr",
            "reason_other": "Sonstiges:",
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["opponent_guess"].required = True
        self.fields["noticed"].required = True
        self.fields["responsiveness"].choices = BlockQuestionnaire._meta.get_field("responsiveness").choices
        self.fields["change_freq"].choices = BlockQuestionnaire._meta.get_field("change_freq").choices


class FinalQuestionnaireForm(forms.ModelForm):
    """The two questions asked once at the very end of the session.

    Both answers are required.
    """

    class Meta:
        model = FinalQuestionnaire
        fields = ["ki2_vs_ki1", "ai_image"]
        labels = {
            "ki2_vs_ki1": "Hat sich KI 2 anders verhalten als KI 1? Wenn ja, wie?",
            "ai_image": "Was stellst du dir unter einer KI als Spielgegner vor?",
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["ki2_vs_ki1"].required = True
        self.fields["ai_image"].required = True
