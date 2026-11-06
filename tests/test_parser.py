import re

from app.pipeline.parser import fmt_ts, parse_episode, parse_head, parse_ts
from tests.conftest import FIXTURES


def test_parse_ts_and_format():
    assert parse_ts("00:33.80") == 33.8
    assert parse_ts("02:18.00") == 138.0
    assert parse_ts("01:00:01.5") == 3601.5
    assert fmt_ts(33.8) == "00:33.8"
    assert fmt_ts(89.5) == "01:29.5"


def test_parse_head_strips_tags():
    assert parse_head("CAMERA") == ("camera", None, None)
    assert parse_head("SOUND FX") == ("sfx", None, None)
    assert parse_head("THE BEARDED STRANGER (O.S.) (Deep, Resonant)") == (
        "dialogue", "THE BEARDED STRANGER", "Deep, Resonant")
    assert parse_head("LADY JULIANA (Off-screen) (Shaken)") == ("dialogue", "LADY JULIANA", "Shaken")
    assert parse_head("GERALD") == ("dialogue", "GERALD", None)


def test_mini_episode():
    ep = parse_episode((FIXTURES / "mini_episode.txt").read_text())
    assert ep.number == 7
    assert ep.logline == "A test logline."
    assert ep.continuity == "Follows episode 6."
    ids = [e.event_id for e in ep.events]
    assert ids == ["E07-001", "E07-002", "E07-003", "E07-004", "E07-005", "E07-006"]  # broken event dropped
    assert any("end before start" in w for w in ep.warnings)
    stranger = ep.events[1]
    assert (stranger.kind, stranger.speaker, stranger.emotion, stranger.text) == (
        "dialogue", "THE BEARDED STRANGER", "Deep, Resonant", "Stop right there.")
    action = ep.events[3]
    assert action.text == "He slaps the goblet from her hand, and it shatters on the floor."  # wrapped text joined
    sfx = ep.events[4]
    assert (sfx.kind, sfx.start_s, sfx.text) == ("sfx", 8.0, "Glass shatters.")  # single-line form
    assert ep.duration_s == 90.0
    assert ep.events[0].scene == "SCENE 01: INT. HALL – NIGHT"


def test_all_sample_episodes_parse(sample_files):
    from app.pipeline.parser import parse_show

    episodes, warnings = parse_show(sample_files)
    assert len(episodes) == 50
    assert [e.number for e in episodes] == list(range(1, 51))
    assert warnings == []
    for ep in episodes:
        text = sample_files[ep.source_name]
        # event count matches the number of timing lines in the file
        assert len(ep.events) == len(re.findall(r"^Start: \(", text, re.M)), ep.source_name
        assert 70 <= ep.duration_s <= 201, (ep.source_name, ep.duration_s)
        assert all(e.end_s >= e.start_s for e in ep.events)
        assert all(e.text for e in ep.events)
    assert sum(len(e.events) for e in episodes) == 3727
