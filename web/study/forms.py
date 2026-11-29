from django import forms
from .models import Note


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
