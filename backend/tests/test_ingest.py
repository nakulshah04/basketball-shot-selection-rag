import pandas as pd

from backend.data.ingest_nba_shots import canonicalize_shots, margins_from_play_by_play, parse_iso_clock
from backend.tests.test_build_corpus import RAW_SHOT


def test_parse_iso_clock():
    assert parse_iso_clock("PT11M43.00S") == 703.0
    assert parse_iso_clock("PT00M04.50S") == 4.5


def _actions():
    return pd.DataFrame([
        {"gameId": "0022400001", "actionNumber": 5, "clock": "PT01M20.00S", "period": 4, "personId": 2,
         "scoreHome": "100", "scoreAway": "98", "location": "h"},
        {"gameId": "0022400001", "actionNumber": 7, "clock": "PT01M05.00S", "period": 4, "personId": 1,
         "scoreHome": "", "scoreAway": "", "location": "v"},
    ])


def test_margin_is_before_the_shot_and_from_the_shooters_side():
    margins = margins_from_play_by_play(_actions())
    shot = margins[margins["actionNumber"] == 7].iloc[0]
    # visitors trail 98-100 before their shot
    assert shot["margin_before"] == -2


def test_canonicalize_joins_margin_and_game_clock():
    shots = canonicalize_shots(pd.DataFrame([RAW_SHOT]), "2024-25", margins_from_play_by_play(_actions()))
    row = shots.iloc[0]
    assert row["score_margin"] == -2
    assert row["game_clock_s"] == 65
    assert row["side"] == "left"
    assert pd.isna(row["shot_clock_s"])


def test_canonicalize_falls_back_to_clock_match():
    actions = _actions()
    actions.loc[1, "actionNumber"] = 99  # event numbers disagree
    shots = canonicalize_shots(pd.DataFrame([RAW_SHOT]), "2024-25", margins_from_play_by_play(actions))
    assert shots.iloc[0]["score_margin"] == -2
