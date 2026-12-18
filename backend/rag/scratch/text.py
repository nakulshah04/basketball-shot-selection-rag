import re

TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    """Lowercase word and number tokens. "Above the Break 3" -> [above, the, break, 3]."""
    return TOKEN.findall(text.lower())
