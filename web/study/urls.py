from django.urls import path

from . import views

urlpatterns = [
    path("start/", views.start, name="start"),
    path("play/", views.play, name="play"),
    path("play/round/", views.play_round, name="play_round"),
    path("play/feedback/", views.play_feedback, name="play_feedback"),
    path("next/", views.next_page, name="next"),
    path("intro/", views.intro, name="intro"),
    path("note/", views.note, name="note"),
    path("questionnaire/", views.questionnaire, name="questionnaire"),
    path("final/", views.final, name="final"),
    path("debrief/", views.debrief, name="debrief"),
    path("favorite/", views.favorite, name="favorite"),

]
