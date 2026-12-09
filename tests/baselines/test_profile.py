

from glyphforge.baselines.lanes.profiles import profile_from_mapping, profile_from_prompt


def test_profile_parsing_from_prompt_and_json_shape():
    prompt_profile = profile_from_prompt("Michael Jordan, MVP, Champion")
    assert prompt_profile.subject_name == "Michael Jordan"
    assert "MVP" in prompt_profile.hero_words

    profile = profile_from_mapping({"subject": "A", "hero_words": ["Hero"], "region_words": {"skin_or_warm": ["Warm"]}})
    assert profile.words_for_region("skin_or_warm")[0] == "Warm"
