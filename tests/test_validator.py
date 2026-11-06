from app.pipeline.common import EpisodeData, Ev
from app.pipeline.validator import cuts_on_boundaries, dedupe, validate_candidate


def make_ep():
    # Dialogue every 5 s: line i spans [5i, 5i+3]; an action at 2..4 overlaps nothing.
    evs = [Ev(f"E01-{i + 1:03d}", i + 1, "dialogue", "A", None, 5.0 * i, 5.0 * i + 3, f"line {i}") for i in range(30)]
    evs.append(Ev("E01-031", 31, "camera", None, None, 0.0, 150.0, "wide"))
    return {1: EpisodeData(1, "", "", 150.0, evs)}


def seg(a, b):
    return [{"episode": 1, "start_event_id": a, "end_event_id": b}]


def test_maps_ids_to_times_with_pad():
    show = make_ep()
    r = validate_candidate(seg("E01-001", "E01-007"), show, 20, 60, 0.3)  # 0 .. 33 (+0.3)
    assert r.ok
    s = r.segments[0]
    assert (s["start_s"], s["end_s"], r.duration_s) == (0.0, 33.3, 33.3)


def test_too_long_moves_end_back_to_dialogue_end():
    show = make_ep()
    r = validate_candidate(seg("E01-001", "E01-020"), show, 20, 60, 0.3)  # 0 .. 98
    assert r.ok
    s = r.segments[0]
    assert s["end_s"] <= 60.0 and r.duration_s >= 20
    assert s["end_event_id"] == "E01-012"  # line 11 ends at 58; line 12 would end at 63
    assert s["end_s"] == 58.3


def test_too_short_extends_to_next_dialogue_end():
    show = make_ep()
    r = validate_candidate(seg("E01-001", "E01-002"), show, 20, 60, 0.3)  # 0 .. 8
    assert r.ok
    assert r.segments[0]["end_event_id"] == "E01-005"  # ends at 23, first end >= 20
    assert r.duration_s == 23.3


def test_rejects_unknown_ids_and_reversed():
    show = make_ep()
    assert validate_candidate(seg("E01-999", "E01-005"), show, 20, 60, 0.3).reason.startswith("unknown event id")
    assert validate_candidate(seg("E01-010", "E01-002"), show, 20, 60, 0.3).reason == "end before start"
    assert not validate_candidate([{"episode": 9, "start_event_id": "x", "end_event_id": "y"}], show, 20, 60, 0.3).ok


def test_pad_never_enters_next_dialogue():
    evs = [Ev("E01-001", 1, "dialogue", "A", None, 0, 10, "a"),
           Ev("E01-002", 2, "dialogue", "B", None, 10, 25, "b"),
           Ev("E01-003", 3, "dialogue", "A", None, 25.1, 30, "c")]
    show = {1: EpisodeData(1, "", "", 40.0, evs)}
    r = validate_candidate(seg("E01-001", "E01-002"), show, 20, 60, 0.3)
    assert r.ok and r.segments[0]["end_s"] == 25.1
    assert cuts_on_boundaries(r.segments, show)


def test_start_inside_dialogue_moves_back():
    evs = [Ev("E01-001", 1, "dialogue", "A", None, 0, 10, "a"),
           Ev("E01-002", 2, "action", None, None, 5, 6, "slap"),
           Ev("E01-003", 3, "dialogue", "B", None, 20, 30, "b")]
    show = {1: EpisodeData(1, "", "", 40.0, evs)}
    r = validate_candidate(seg("E01-002", "E01-003"), show, 20, 60, 0.3)
    assert r.ok and r.segments[0]["start_s"] == 0
    assert r.segments[0]["start_event_id"] == "E01-001"


def test_dedupe_keeps_first():
    a = [{"episode": 1, "start_s": 0, "end_s": 40, "start_event_id": "", "end_event_id": ""}]
    b = [{"episode": 1, "start_s": 10, "end_s": 45, "start_event_id": "", "end_event_id": ""}]  # 30/35 overlap
    c = [{"episode": 1, "start_s": 35, "end_s": 70, "start_event_id": "", "end_event_id": ""}]  # 5/35
    d = [{"episode": 2, "start_s": 0, "end_s": 40, "start_event_id": "", "end_event_id": ""}]
    assert dedupe([(1, a), (2, b), (3, c), (4, d)]) == {2: 1}
