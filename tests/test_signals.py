from app.pipeline.common import EpisodeData, Ev
from app.pipeline.signals import MAX_TOTAL, signal_bonus


def ep(events):
    return {1: EpisodeData(number=1, logline="", continuity="", duration_s=100.0, events=events)}


def seg(a, b):
    return [{"episode": 1, "start_s": a, "end_s": b}]


def test_slap_in_opening_and_open_last_line():
    show = ep([
        Ev("E01-001", 1, "action", None, None, 10.0, 11.0, "Juliana slaps Gerald across the face."),
        Ev("E01-002", 2, "dialogue", "GERALD", "Furious", 11.5, 13.0, "How dare you!"),
        Ev("E01-003", 3, "dialogue", "JULIANA", "Cold", 30.0, 33.0, "Who are you really?"),
    ])
    out = signal_bonus(seg(10.0, 33.3), show)
    assert {"physical_in_hook", "shock_line_in_hook", "intense_emotion_in_hook", "open_last_line"} <= set(out["reasons"])
    assert out["bonus"] == MAX_TOTAL  # capped: signals stay a small nudge


def test_resolved_ending_is_negative_and_scale_applies():
    show = ep([
        Ev("E01-001", 1, "dialogue", "ANNA", None, 10.0, 12.0, "Good morning."),
        Ev("E01-002", 2, "action", None, None, 30.0, 32.0, "They embrace and she smiles."),
    ])
    assert signal_bonus(seg(10.0, 32.3), show)["bonus"] == -0.3
    assert signal_bonus(seg(10.0, 32.3), show, scale=0.0)["bonus"] == 0.0
