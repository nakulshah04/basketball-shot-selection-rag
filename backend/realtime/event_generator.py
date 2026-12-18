import asyncio
import random

LOCATIONS = ["paint", "left wing", "right wing", "top of key", "left corner", "right corner", "left elbow"]


def generate_event(rng: random.Random | None = None) -> dict:
    rng = rng or random
    period = rng.choice([1, 2, 3, 4])
    return {
        "shot_clock": round(rng.uniform(1, 24), 1),
        "score_diff": rng.randint(-8, 8),
        "defender_distance_ft": round(rng.uniform(1.0, 10.0), 1),
        "location": rng.choice(LOCATIONS),
        "period": period,
        "game_clock": rng.randint(5, 720),
    }


async def random_event_stream(delay: float = 2):
    while True:
        yield generate_event()
        await asyncio.sleep(delay)


# kept for older imports
event_stream = random_event_stream
