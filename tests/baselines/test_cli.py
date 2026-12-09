



def test_semantic_micrography_cli_accepts_auto_args():
    from scripts.render_semantic_micrography import build_parser

    args = build_parser().parse_args(
        [
            "--input",
            "person.png",
            "--prompt",
            "Person, Builder",
            "--out-dir",
            "out",
            "--auto",
            "--candidate-count",
            "7",
            "--seed",
            "99",
            "--debug-candidates",
        ]
    )

    assert args.auto is True
    assert args.candidate_count == 7
    assert args.seed == 99
    assert args.debug_candidates is True
