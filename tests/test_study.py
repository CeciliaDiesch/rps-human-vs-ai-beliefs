from rps_beliefs.study import next_participant, load_bot_lists, next_step


def test_next_participant():
    assert next_participant(0) == ("P01", 1)
    assert next_participant(1) == ("P02", 2)
    assert next_participant(9) == ("P10", 2)


def test_load_bot_lists():
    lists = load_bot_lists()
    assert lists["X"]["seed"] == 6080
    assert len(lists["Y"]["moves"]) == 150


def test_next_step():
    order = ["B", "A", "C"]
    full = {"B": 150, "A": 150, "C": 150}
    assert next_step(order, {}, set(), set(), set(), False, 150) == ("play", 1)
    assert next_step(order, {"B": 150, "A": 20}, {1}, set(), set(), False, 150) == ("play", 2)
    assert next_step(order, {"B": 150, "A": 150}, {1}, set(), set(), False, 150) == ("note", 2)
    assert next_step(order, full, {1, 2, 3}, {"B"}, set(), False, 150) == ("questionnaire", 2)
    assert next_step(order, full, {1, 2, 3}, {"B", "A", "C"}, {"B", "A", "C"}, True, 150) == ("debrief", None)
    assert next_step(order, full, {1, 2, 3}, {"B", "A", "C"}, set(), False, 150) == ("favorite", None)
    assert next_step(order, full, {1, 2, 3}, {"B", "A", "C"}, {"B", "A"}, False, 150) == ("favorite", None)
    assert next_step(order, full, {1, 2, 3}, {"B", "A", "C"}, {"B", "A", "C"}, False, 150) == ("final", None)
