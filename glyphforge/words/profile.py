"""Word profile: what text goes into a portrait, in what order. Deterministic and offline.

Three tiers, highest first:

1. name: the person's name, kept as one phrase and repeated at a fixed interval;
2. keywords: the user's phrases (comma, semicolon or newline separated), each kept intact;
3. story: content words ranked from the story's sentences.

One short story is a single document, so TF-IDF has no corpus to weigh words against: every word has the same
document frequency. Story words are ranked instead by how often they occur, with a bonus for the first sentence,
after removing a fixed list of function words. Ties keep reading order.

Characters the bundled font cannot draw (emoji, CJK, ...) are removed; a unit left with no letter or digit is
dropped and listed in ``dropped``. The stream never repeats a unit within ``spacing`` positions unless there are
fewer distinct units than that.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache

from glyphforge.keywords.parser import parse_words
from glyphforge.svg.fonts import FONT_DIR

MIN_WORDS = 300
SPACING = 8
NAME_EVERY = 12
MAX_STORY_WORDS = 200

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before being below between both
    but by can could did do does doing down during each few for from further had has have having he her here hers
    herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on
    once only or other our ours ourselves out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up very was we were what when where which
    while who whom why will with would you your yours yourself yourselves also us one two""".split()
)


@lru_cache(maxsize=1)
def drawable() -> frozenset[str]:
    """Characters every bundled weight can draw."""
    from fontTools.ttLib import TTFont

    common: set[str] | None = None
    for path in sorted(FONT_DIR.glob("*.ttf")):
        chars = {chr(code) for code in TTFont(path)["cmap"].getBestCmap()}
        common = chars if common is None else common & chars
    return frozenset(common or ())


def clean_unit(text: str, uppercase: bool) -> str:
    """Normalize, drop undrawable characters, collapse spaces. Empty if no letter or digit is left."""
    text = unicodedata.normalize("NFKC", text)
    if uppercase:
        text = text.upper()
    ok = drawable()
    kept = "".join(ch if ch in ok else " " for ch in text)
    kept = re.sub(r"\s+", " ", kept).strip()
    return kept if any(ch.isalnum() for ch in kept) else ""


def story_words(story: str, limit: int = MAX_STORY_WORDS) -> list[str]:
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", story.strip()) if s.strip()]
    order: dict[str, int] = {}
    counts: Counter[str] = Counter()
    first: set[str] = set()
    for index, sentence in enumerate(sentences):
        for raw in re.findall(r"[^\W_]+(?:['’][^\W_]+)?", sentence):
            key = raw.lower()
            if key in STOPWORDS or len(key) < 2 or key.isdigit():
                continue
            order.setdefault(key, len(order))
            counts[key] += 1
            if index == 0:
                first.add(key)
    ranked = sorted(order, key=lambda k: (-(counts[k] + (1 if k in first else 0)), order[k]))
    return ranked[:limit]


@dataclass(frozen=True)
class WordProfile:
    name: list[str]
    keywords: list[str]
    story: list[str]
    stream: list[str]
    dropped: list[str] = field(default_factory=list)

    @property
    def sha256(self) -> str:
        return hashlib.sha256("\n".join(self.stream).encode("utf-8")).hexdigest()


def _units(raw: list[str], uppercase: bool, dropped: list[str]) -> list[str]:
    out: list[str] = []
    for item in raw:
        unit = clean_unit(item, uppercase)
        if not unit:
            dropped.append(item)
        elif unit not in out:
            out.append(unit)
    return out


def _stream(tiers: list[list[str]], name: list[str], length: int, spacing: int) -> list[str]:
    distinct = len({u for tier in tiers for u in tier} | set(name))
    gap = min(spacing, distinct)
    last: dict[str, int] = {}
    pointers = [0] * len(tiers)
    stream: list[str] = []
    turn = 0

    def free(unit: str, i: int) -> bool:
        return i - last.get(unit, -(10**9)) >= gap

    for i in range(length):
        pick = None
        if name and i % NAME_EVERY == 0 and free(name[0], i):
            pick = name[0]
        live = [t for t in range(len(tiers)) if tiers[t]]
        for step in range(len(live)):
            if pick is not None:
                break
            t = live[(turn + step) % len(live)]
            tier = tiers[t]
            for offset in range(len(tier)):
                unit = tier[(pointers[t] + offset) % len(tier)]
                if free(unit, i):
                    pick = unit
                    pointers[t] = (pointers[t] + offset + 1) % len(tier)
                    break
        if pick is None:  # least recently used unit of any tier
            pool = name + [u for tier in tiers for u in tier]
            pick = min(pool, key=lambda u: (last.get(u, -(10**9)), pool.index(u)))
        else:
            turn += 1
        stream.append(pick)
        last[pick] = i
    return stream


def top_keywords(profile: WordProfile, count: int) -> list[str]:
    """The first ``count`` keywords that are not made only of words of the name (which is drawn on its own)."""

    def plain(unit: str) -> set[str]:
        words = ("".join(ch for ch in word.casefold() if ch.isalnum()) for word in unit.split())
        return {word for word in words if word}

    name = {word for unit in profile.name for word in plain(unit)}
    return [unit for unit in profile.keywords if not plain(unit) <= name][:count]


def main_words(profile: WordProfile, count: int) -> list[str]:
    """What is drawn large: the first keywords or, when only a story was given, its highest ranked words."""
    return top_keywords(profile if profile.keywords else replace(profile, keywords=profile.story), count)


def build_profile(
    name: str = "",
    keywords: str = "",
    story: str = "",
    min_words: int = MIN_WORDS,
    spacing: int = SPACING,
    uppercase: bool = True,
) -> WordProfile:
    dropped: list[str] = []
    name_units = _units([name] if name.strip() else [], uppercase, dropped)
    keyword_units = [u for u in _units(parse_words(keywords), uppercase, dropped) if u not in name_units]
    story_units = [
        u for u in _units(story_words(story), uppercase, dropped) if u not in name_units and u not in keyword_units
    ]
    if not (name_units or keyword_units or story_units):
        raise ValueError("no drawable words: give a name, keywords or a story with letters the font can draw")
    tiers = [t for t in (keyword_units, story_units) if t] or [name_units]
    stream = _stream(tiers, name_units if tiers[0] is not name_units else [], max(min_words, 1), spacing)
    return WordProfile(name_units, keyword_units, story_units, stream, dropped)
