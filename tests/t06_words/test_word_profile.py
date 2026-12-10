"""Word profile: deterministic, minimum length, spacing rule, intact phrases, undrawable text removed."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from glyphforge.words.profile import MIN_WORDS, SPACING, build_profile, drawable

ROOT = Path(__file__).resolve().parents[2]
STORY = (
    "Nina grew up in North Carolina and played piano in church. She trained as a classical pianist. "
    "Later she sang jazz, blues and protest songs, and the piano stayed at the centre of every song."
)


def repeats_too_close(stream: list[str], spacing: int) -> list[tuple[int, str]]:
    gap = min(spacing, len(set(stream)))
    last: dict[str, int] = {}
    bad = []
    for i, unit in enumerate(stream):
        if unit in last and i - last[unit] < gap:
            bad.append((i, unit))
        last[unit] = i
    return bad


def test_empty_text_is_refused():
    with pytest.raises(ValueError, match="no drawable words"):
        build_profile()
    with pytest.raises(ValueError):
        build_profile(keywords=" , ;\n ")


def test_one_word():
    profile = build_profile(keywords="hope")
    assert profile.stream == ["HOPE"] * MIN_WORDS


def test_five_thousand_word_story():
    words = [f"word{i % 997}x" for i in range(5000)]
    story = ". ".join(" ".join(words[i : i + 10]) for i in range(0, 5000, 10)) + "."
    profile = build_profile(name="Ada Lovelace", story=story)
    assert len(profile.stream) >= MIN_WORDS
    assert len(profile.story) == 200
    assert not repeats_too_close(profile.stream, SPACING)


def test_emoji_and_cjk_are_removed_not_drawn():
    profile = build_profile(keywords="❤️, 東京, Tokyo 🗼, café")
    assert profile.keywords == ["TOKYO", "CAFÉ"]
    assert profile.dropped == ["❤️", "東京"]
    assert all(ch in drawable() or ch == " " for unit in profile.stream for ch in unit)
    with pytest.raises(ValueError):
        build_profile(keywords="😀, 漢字")


def test_user_phrase_stays_intact():
    profile = build_profile(name="Nina Simone", keywords="Feeling good, high priestess of soul", story=STORY)
    assert "FEELING GOOD" in profile.stream
    assert "HIGH PRIESTESS OF SOUL" in profile.stream
    assert "NINA SIMONE" in profile.stream
    assert "FEELING" not in profile.stream and "SIMONE" not in profile.stream


def test_tiers_and_spacing():
    profile = build_profile(name="Nina Simone", keywords="soul, jazz, voice", story=STORY)
    assert profile.stream[0] == "NINA SIMONE"
    assert profile.story[0] == "PIANO"  # most frequent content word; function words are not ranked
    assert not set(profile.story) & {"THE", "AND", "SHE"}
    assert len(profile.stream) >= MIN_WORDS
    assert not repeats_too_close(profile.stream, SPACING)


def test_same_input_same_stream_in_a_fresh_process():
    code = (
        "from glyphforge.words.profile import build_profile;"
        f"print(build_profile(name='Nina Simone', keywords='soul, jazz', story={STORY!r}).sha256)"
    )
    shas = set()
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(ROOT)}
        shas.add(
            subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
        )
    assert len(shas) == 1
    assert shas.pop().strip() == build_profile(name="Nina Simone", keywords="soul, jazz", story=STORY).sha256
