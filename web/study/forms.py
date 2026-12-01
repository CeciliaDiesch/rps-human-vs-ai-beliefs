from django import forms
from .models import BlockQuestionnaire, FavoriteQuestionnaire, FinalQuestionnaire, Note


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

    opponent_guess, noticed and the rating is required; the reasons for switching and reason_other are optional.
    """

    class Meta:
        model = BlockQuestionnaire
        exclude = ["participant", "block"]
        widgets = {
            "responsiveness": forms.RadioSelect(),
            "reason_other": forms.TextInput(),
        }
        labels = {
            "opponent_guess": "Gegen wen hast du gespielt?",
            "responsiveness": "Wie sehr hat dein Gegner auf dich reagiert? (1 = gar nicht, 5 = sehr stark)",
            "noticed": "Ist dir am Verhalten deines Gegners etwas aufgefallen? Wenn ja, was?",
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


class FavoriteForm(forms.ModelForm):
    """Answers about the opponent's favorite gesture for one block.

    favorite is required; favorite_switches is required if favorite is "yes" and must stay empty otherwise.
    """

    class Meta:
        model = FavoriteQuestionnaire
        fields = ["favorite", "favorite_switches"]
        widgets = {"favorite": forms.RadioSelect(), "favorite_switches": forms.RadioSelect()}
        labels = {
            "favorite": "Hat dein Gegner in diesem Teil eine Zeit lang eine Geste bevorzugt?",
            "favorite_switches": "Wenn ja: Wie oft hat er die bevorzugte Geste ungefähr gewechselt?",
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["favorite"].choices = FavoriteQuestionnaire._meta.get_field("favorite").choices
        self.fields["favorite_switches"].choices = FavoriteQuestionnaire._meta.get_field("favorite_switches").choices

    def clean(self):
        cleaned = super().clean()
        favorite = cleaned.get("favorite")
        switches = cleaned.get("favorite_switches")
        if not switches and favorite == "yes":
            self.add_error("favorite_switches", "Bitte gib an, wie oft er ungefähr gewechselt hat.")
        if switches and favorite in ("no", "dont_know"):
            self.add_error("favorite_switches", "Bitte nur ausfüllen, wenn du „ja“ gewählt hast.")
        return cleaned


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
