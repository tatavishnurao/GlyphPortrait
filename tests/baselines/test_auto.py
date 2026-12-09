from pathlib import Path


from glyphforge.baselines.lanes.auto import (
    CANONICAL_OUTPUTS,
    generate_candidate_specs,
    run_auto_search,
    score_candidate,
)
from glyphforge.baselines.lanes.config import MicrographyStyleConfig, PipelineConfig
from glyphforge.baselines.lanes.profiles import profile_from_prompt


def test_auto_candidate_generation_is_deterministic():
    style = MicrographyStyleConfig()

    specs_a = generate_candidate_specs(style, candidate_count=6, seed=123)
    specs_b = generate_candidate_specs(style, candidate_count=6, seed=123)
    specs_c = generate_candidate_specs(style, candidate_count=6, seed=124)

    assert specs_a == specs_b
    assert specs_a != specs_c
    assert specs_a[0].lane_spacing_px == style.lane_spacing_px


def test_auto_scoring_penalizes_source_leakage():
    base = {
        "text_coverage_subject": 0.35,
        "lane_coverage_subject": 0.35,
        "face_feature_coverage": 0.20,
        "microtext_to_lane_ratio": 6.5,
        "source_pixel_leakage": 0.0,
        "background_cleanliness": 1.0,
        "short_lane_ratio": 0.0,
        "lane_count": 70,
    }

    leaked = {**base, "source_pixel_leakage": 0.25}

    assert score_candidate(base) > score_candidate(leaked)


def test_auto_scoring_penalizes_high_microtext_ratio():
    base = {
        "text_coverage_subject": 0.35,
        "lane_coverage_subject": 0.35,
        "face_feature_coverage": 0.20,
        "microtext_to_lane_ratio": 6.5,
        "source_pixel_leakage": 0.0,
        "background_cleanliness": 1.0,
        "short_lane_ratio": 0.0,
        "lane_count": 70,
    }

    noisy = {**base, "microtext_to_lane_ratio": 20.0}

    assert score_candidate(base) > score_candidate(noisy)


def test_auto_scoring_rewards_feature_and_text_coverage():
    weak = {
        "text_coverage_subject": 0.20,
        "lane_coverage_subject": 0.20,
        "face_feature_coverage": 0.05,
        "microtext_to_lane_ratio": 6.5,
        "source_pixel_leakage": 0.0,
        "background_cleanliness": 1.0,
        "short_lane_ratio": 0.0,
        "lane_count": 70,
    }
    strong = {**weak, "text_coverage_subject": 0.34, "lane_coverage_subject": 0.34, "face_feature_coverage": 0.24}

    assert score_candidate(strong) > score_candidate(weak)


def test_auto_scoring_rewards_anchor_visibility():
    weak = {
        "text_coverage_subject": 0.32,
        "lane_coverage_subject": 0.32,
        "face_feature_coverage": 0.20,
        "anchor_visibility_score": 0.10,
        "low_body_anchor_ratio": 0.50,
        "word_repetition_ratio": 0.20,
        "microtext_to_lane_ratio": 6.5,
        "source_pixel_leakage": 0.0,
        "background_cleanliness": 1.0,
        "short_lane_ratio": 0.0,
        "lane_count": 70,
    }
    strong = {**weak, "anchor_visibility_score": 0.76, "low_body_anchor_ratio": 0.02}

    assert score_candidate(strong) > score_candidate(weak)


def test_auto_search_picks_highest_scoring_candidate(tmp_path: Path):
    profile = profile_from_prompt("Vishnu, AI Infra, Rust")
    config = PipelineConfig(style=MicrographyStyleConfig(), output_dir=tmp_path / "out")
    scores = [
        {"text_coverage_subject": 0.12, "face_feature_coverage": 0.04},
        {"text_coverage_subject": 0.33, "face_feature_coverage": 0.28},
        {"text_coverage_subject": 0.26, "face_feature_coverage": 0.08},
    ]
    calls: list[Path] = []

    def fake_runner(input_path, profile, candidate_dir, candidate_config, mask_path):
        index = len(calls)
        calls.append(candidate_dir)
        candidate_dir.mkdir(parents=True, exist_ok=True)
        for name in CANONICAL_OUTPUTS:
            (candidate_dir / name).write_text(f"candidate={index}\n", encoding="utf-8")
        return {
            "lane_count": 50,
            "lane_coverage_subject": scores[index]["text_coverage_subject"],
            "text_coverage_subject": scores[index]["text_coverage_subject"],
            "face_feature_coverage": scores[index]["face_feature_coverage"],
            "anchor_visibility_score": 0.55,
            "microtext_to_lane_ratio": 6.0,
            "source_pixel_leakage": 0.0,
            "background_cleanliness": 1.0,
            "short_lane_ratio": 0.0,
            "low_body_anchor_ratio": 0.0,
            "word_repetition_ratio": 0.14,
        }

    metrics = run_auto_search(
        tmp_path / "person.png",
        profile,
        tmp_path / "out",
        config,
        candidate_count=3,
        seed=7,
        runner=fake_runner,
    )

    assert metrics["face_feature_coverage"] == 0.28
    assert (tmp_path / "out" / "current_best.svg").read_text(encoding="utf-8") == "candidate=1\n"
    summary = (tmp_path / "out" / "candidate_search.json").read_text(encoding="utf-8")
    assert "top_candidates" in summary
    assert "anchor_visibility_score" in summary
