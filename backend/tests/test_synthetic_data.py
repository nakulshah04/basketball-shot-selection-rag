from backend.data.generate_data import expected_points, generate
from backend.data.schema import SHOT_OPTIONS, add_buckets, validate


def test_fixture_follows_canonical_schema():
    frame = validate(generate(n=200, seed=3))
    assert set(frame["shot_family"]) <= set(SHOT_OPTIONS)
    assert frame["defender_distance_ft"].notna().all()


def test_planted_signal_changes_the_best_shot():
    best = lambda d, clock: max(SHOT_OPTIONS, key=lambda f: expected_points(f, d, clock))
    assert best(1.0, 15) == "LAYUP"  # tight defense: attack the rim
    assert best(8.0, 15) == "3PT"  # wide open: take the three
    assert best(1.0, 2) == "MIDRANGE"  # tight and late: pull up


def test_tight_defense_lowers_make_rate_in_generated_rows():
    frame = add_buckets(generate(n=6000, seed=5))
    tight = frame[frame["defender_bucket"] == "0-2 ft"]["made"].mean()
    open_ = frame[frame["defender_bucket"] == "6+ ft"]["made"].mean()
    assert open_ > tight
