"""The report page: numbers from the result files only, losses shown like wins, nothing loaded from outside."""

import copy
import json
import re

import pytest
from PIL import Image

from glyphforge.gate.freeze import DECIDING, LEGIBILITY, verdict
from glyphforge.report.__main__ import main

KEYS = (*DECIDING, "target_ssim", LEGIBILITY)
CONTROL = (12.0, 0.7, 0.9, 0.5, 0.95)
# face MAE (lower is better), edge, blur, SSIM, OCR at 4x
ENGINE = {
    "clear_win": (6.0, 0.9, 0.96, 0.7, 0.99),
    "narrow_win": (11.9, 0.702, 0.901, 0.7, 0.99),
    "wins_two": (13.5, 0.8, 0.95, 0.7, 0.99),
    "loses_all": (20.0, 0.5, 0.8, 0.4, 0.90),
    "broken": None,
}


def summary(engine, rows):
    return {"engine": engine, "tag": "t", "image_set": "public", "gated": True, "wash": 0.0, "per_image": rows}


@pytest.fixture
def case(tmp_path):
    """A small repo root with result files, a manifest, photos and renders. ``case.run()`` builds the page."""

    class Case:
        root = tmp_path
        engine = summary(
            "streamlines",
            [
                {"id": i, **dict(zip(KEYS, v))} if v else {"id": i, "error": "MaskQualityError: <no> subject"}
                for i, v in ENGINE.items()
            ],
        )
        control = summary("masked-halftone", [{"id": i, **dict(zip(KEYS, CONTROL))} for i in ENGINE])
        readability = {
            "readable": 4,
            "photos": 5,
            "passed": True,
            "per_image": {i: {"readable": i != "broken"} for i in ENGINE},
        }
        licences = {i: "cleared" for i in ENGINE}
        renders = tmp_path / "renders"
        readability_file = "readability.json"
        identified = True  # the readability file says which engine and tag it scored

        def run(self, *extra, readability=True, renders=True):
            data = tmp_path / "data" / "eval"
            data.mkdir(parents=True, exist_ok=True)
            images = [{"id": i, "file": f"{i}.jpg", "licence_status": s} for i, s in self.licences.items()]
            (data / "manifest.json").write_text(json.dumps({"images": images}))
            for i in ENGINE:
                Image.new("RGB", (40, 50), "gray").save(data / f"{i}.jpg")
                if i != "broken":
                    (self.renders / i).mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (40, 50), "white").save(self.renders / i / "portrait.png")
            for name in ("engine", "control"):
                (tmp_path / f"{name}.json").write_text(json.dumps(getattr(self, name)))
            run_id = {"engine": self.engine.get("engine"), "tag": self.engine.get("tag")} if self.identified else {}
            (tmp_path / self.readability_file).write_text(json.dumps({**run_id, **self.readability}))
            args = ["--engine", str(tmp_path / "engine.json"), "--control", str(tmp_path / "control.json")]
            args += ["--readability", str(tmp_path / self.readability_file)] if readability else []
            args += ["--renders", str(self.renders)] if renders else []
            out = tmp_path / "report.html"
            out.unlink(missing_ok=True)
            code = main([*args, *extra, "--out", str(out)], root=tmp_path)
            assert out.exists() == (code == 0)
            return out.read_text(encoding="utf-8") if code == 0 else code

    return Case()


def section(page, name, n=1):
    return re.search(rf'<section id="c{n}-{name}">(.*?)</section>', page, re.S).group(1)


def text(html):
    return " ".join(re.sub(r"<[^>]+>", " ", html).split())


def rows(html):
    """Photo id -> the text of each cell, for the per-photo tables."""
    found = re.findall(r'<tr data-photo="([^"]+)">(.*?)</tr>', html, re.S)
    return {i: [text(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)] for i, r in found}


def conditions(page):
    found = re.findall(r'<tr data-key="([^"]+)">(.*?)</tr>', section(page, "verdict"), re.S)
    return {k: [text(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)] for k, r in found}


def test_values_and_result_equal_the_gate(case):
    page = case.run()
    gate = verdict(case.engine, case.control)
    table = conditions(page)
    for key, m in gate["metrics"].items():
        digits = 2 if key == "target_face_mae" else 4
        assert table[key][1:4] == [
            f"{m['engine_mean']:.{digits}f}",
            f"{m['baseline_mean']:.{digits}f}",
            f"{m['wins']} of {m['photos']}",
        ]
    for key in DECIDING:
        assert table[key][4].startswith("pass" if gate["metrics"][key]["passed"] else "fail")
    assert table["target_ssim"][4] == "reported only"
    assert table[LEGIBILITY][1] == f"{gate['legibility']['engine_mean']:.4f}"
    assert table[LEGIBILITY][4] == ("pass" if gate["legibility"]["passed"] else "fail")
    # The photo the engine could not render fails every metric, and the table says why.
    assert "not scored: broken" in table["target_edge"][4]


def test_failing_set_says_fail_and_passing_set_says_pass(case):
    assert "Win rule: FAIL" in text(section(case.run(), "verdict"))
    for row, control in zip(case.engine["per_image"], case.control["per_image"]):
        row.pop("error", None)
        row.update(zip(KEYS, ENGINE["clear_win"]))
        assert control[LEGIBILITY] == 0.95
    page = case.run()
    assert verdict(case.engine, case.control)["passed"]
    assert "Win rule: PASS" in text(section(page, "verdict"))
    assert rows(section(page, "lost")) == {}
    assert "0 of 5" in text(section(page, "lost"))


def test_marks_follow_the_direction_of_each_metric_and_a_tie_is_not_a_win(case):
    case.engine["per_image"][0]["target_edge"] = 0.7
    table = rows(section(case.run(), "photos"))
    assert [table["clear_win"][i] for i in (3, 6, 9)] == ["won", "tie", "won"]
    assert [table["wins_two"][i] for i in (3, 6, 9)] == ["lost", "won", "won"]
    assert table["clear_win"][-1] == "2 of 3"


def test_values_that_round_alike_are_printed_with_enough_digits(case):
    case.engine["per_image"][0]["target_edge"] = 0.70001
    assert rows(section(case.run(), "photos"))["clear_win"][4:7] == ["0.70001", "0.70000", "won"]


def test_barely_winning_photo_is_the_smallest_lead(case):
    page = case.run()
    assert list(rows(section(page, "barely"))) == ["narrow_win"]
    case.engine["per_image"][0].update(zip(KEYS, (11.99, 0.7001, 0.9001, 0.7, 0.99)))
    assert list(rows(section(case.run(), "barely"))) == ["clear_win"]
    assert "smallest lead" in text(section(page, "barely"))


def test_no_photo_with_a_win_on_all_three_is_stated(case):
    for row in case.engine["per_image"]:
        if "error" not in row:
            row["target_edge"] = 0.1
    barely = section(case.run(), "barely")
    assert rows(barely) == {} and "No photo" in text(barely)


def test_failures_use_the_same_rows_as_the_main_table(case):
    page = case.run()
    everything, lost = rows(section(page, "photos")), rows(section(page, "lost"))
    assert list(everything) == list(ENGINE)
    assert set(lost) == {"wins_two", "loses_all", "broken"}
    assert all(lost[i] == everything[i] for i in lost)
    assert "3 of 5" in text(section(page, "lost")) and "1 with an error" in text(section(page, "lost"))
    assert "MaskQualityError: &lt;no&gt; subject" in lost["broken"][0]
    head = r"<thead>.*?</thead>"
    heads = [re.search(head, section(page, s), re.S).group() for s in ("photos", "barely", "lost")]
    assert len(set(heads)) == 1


def test_control_error_is_not_a_win(case):
    case.control["per_image"][0] = {"id": "clear_win", "error": "ValueError: x"}
    lost = rows(section(case.run(), "lost"))
    assert "clear_win" in lost and lost["clear_win"][-1] == "0 of 3"
    assert "halftone error: ValueError: x" in lost["clear_win"][0]


@pytest.mark.parametrize("where", ["engine", "control"])
def test_different_photos_are_refused(case, where, capsys):
    getattr(case, where)["per_image"].pop(0)
    assert case.run() == 2
    assert "covers different photos: clear_win" in capsys.readouterr().err


@pytest.mark.parametrize("key", [*DECIDING, LEGIBILITY])
@pytest.mark.parametrize("value", ["absent", None, float("nan")])
def test_a_missing_metric_is_refused(case, key, value, capsys):
    row = case.engine["per_image"][1]
    if value == "absent":
        del row[key]
    else:
        row[key] = value
    assert case.run() == 2
    err = capsys.readouterr().err
    assert key in err and "narrow_win" in err


def test_other_unusable_inputs_are_refused(case, capsys):
    assert case.run("--engine", str(case.root / "gone.json")) == 2  # two engines, one control
    good = copy.deepcopy(case.engine)
    case.engine["wash"] = 0.3
    assert case.run() == 2
    case.engine = {**good, "image_set": "holdout"}
    assert case.run() == 2
    case.engine = {**good, "per_image": good["per_image"] + good["per_image"][:1]}
    assert case.run() == 2
    case.engine, case.control = case.control, good
    assert case.run() == 2
    assert capsys.readouterr().err.count("error:") == 5


def test_a_missing_file_is_refused(case, capsys):
    case.run()
    gone = str(case.root / "gone.json")
    out = case.root / "none.html"
    assert main(["--engine", gone, "--control", str(case.root / "control.json"), "--out", str(out)], case.root) == 2
    assert "gone.json" in capsys.readouterr().err and not out.exists()


def test_readability_shown_missing_or_mismatched(case, capsys):
    page = case.run()
    assert "1x readability rule: PASS (4 of 5 photos)" in text(section(page, "verdict"))
    table = rows(section(page, "photos"))
    assert table["clear_win"][12] == "yes" and table["broken"][12] == "no"

    page = case.run(readability=False)
    assert "1x readability rule: not measured" in text(section(page, "verdict"))
    assert rows(section(page, "photos"))["clear_win"][12] == "not measured"

    case.readability["readable"] = 5
    assert case.run() == 2
    case.readability.update(readable=4, photos=4)
    del case.readability["per_image"]["broken"]
    assert case.run() == 2
    assert "covers different photos: broken" in capsys.readouterr().err


def test_readability_wording(case):
    page = text(case.run())
    assert "machine-readable at 1x when located" in page
    assert "cannot detect a word that is too dim" in page
    assert "at a glance" not in page.lower()


def test_gate_status_label(case):
    assert "ungated style" not in case.run()
    case.engine["gated"] = False
    assert "ungated style" in text(section(case.run(), "verdict"))
    del case.engine["gated"]
    assert "gate status not recorded" in text(section(case.run(), "verdict"))


def test_set_name_and_sealed_line(case):
    page = case.run()
    assert "Set: public" in text(section(page, "verdict")) and "no sealed evaluation" in page
    case.engine["image_set"] = case.control["image_set"] = "sealed"
    sealed = case.root / "data" / "sealed"
    sealed.mkdir(parents=True)
    (sealed / "manifest.json").write_text('{"images": []}')
    page = case.run()
    assert "Set: sealed" in text(section(page, "verdict")) and "no sealed evaluation" not in page
    assert "data:image" not in page  # no licence on record


def test_only_cleared_photos_are_embedded(case):
    case.licences["wins_two"] = "pending_owner_check"
    del case.licences["loses_all"]
    (case.root / "renders" / "wins_two").mkdir(parents=True)
    (case.root / "renders" / "wins_two" / "portrait.png").write_text("must not be opened")
    page = case.run()
    shown = re.findall(r'<figure data-photo="([^"]+)">', page)
    assert shown == ["clear_win", "narrow_win"]
    assert page.count("data:image") == 4
    table = rows(section(page, "photos"))
    assert "image not shown" in table["wins_two"][0] and "pending_owner_check" in table["wins_two"][0]
    assert "image not shown" in table["loses_all"][0] and table["loses_all"][1] == "20.00"
    assert "image not shown" in table["broken"][0]
    assert "image not shown" not in table["clear_win"][0]


def test_a_manifest_entry_without_a_file_is_refused(case, capsys):
    case.run()
    manifest = case.root / "data" / "eval" / "manifest.json"
    manifest.write_text(json.dumps({"images": [{"id": "clear_win", "licence_status": "cleared"}]}))
    args = ["--engine", str(case.root / "engine.json"), "--control", str(case.root / "control.json")]
    args += ["--renders", str(case.renders), "--out", str(case.root / "none.html")]
    assert main(args, case.root) == 2
    assert "manifest.json names no file for clear_win" in capsys.readouterr().err


def test_page_without_renders_has_no_images(case):
    page = case.run(renders=False)
    assert "data:image" not in page and len(rows(section(page, "photos"))) == 5


def test_page_loads_nothing_and_slider_works_from_the_keyboard(case):
    page = case.run()
    assert not re.search(r"https?:|<link|<iframe|@import|<script[^>]*\bsrc", page, re.I)
    assert all(src.startswith("data:image/") for src in re.findall(r'\bsrc="([^"]*)"', page))
    assert not re.search(r"url\(", page)
    assert "default-src 'none'" in page
    sliders = re.findall(r"<input[^>]*>", page)
    assert len(sliders) == 4 and all('type="range"' in s and "aria-label=" in s for s in sliders)
    assert "prefers-color-scheme: dark" in page and 'name="viewport"' in page
    assert page.count("<!-- interpretation -->") == 1


def test_a_changed_number_changes_its_cell(case):
    assert rows(section(case.run(), "photos"))["wins_two"][1] == "13.50"
    before = conditions(case.run())["target_face_mae"]
    case.engine["per_image"][2]["target_face_mae"] = 9.25
    page = case.run()
    assert rows(section(page, "photos"))["wins_two"][1:4] == ["9.25", "12.00", "won"]
    assert conditions(page)["target_face_mae"][1:4] != before[1:4]
    assert "wins_two" not in rows(section(page, "lost"))


def test_text_from_the_files_is_escaped_and_local_folders_are_not_printed(case):
    case.engine["tag"] = "<b>tag</b>"
    case.engine["per_image"][4]["error"] = "FileNotFoundError: '/home/someone/x/photo.jpg'"
    page = case.run()
    assert "<b>tag" not in page and "&lt;b&gt;tag" in page
    assert "/home/someone" not in page and "photo.jpg" in page
    assert str(case.root) not in page


def test_several_comparisons_each_have_a_title(case):
    case.run()
    second = {**case.engine, "tag": "no-names", "gated": False}
    (case.root / "second.json").write_text(json.dumps(second))
    page = case.run(
        "--engine",
        str(case.root / "second.json"),
        "--control",
        str(case.root / "control.json"),
        readability=False,
        renders=False,
    )
    titles = [text(t) for t in re.findall(r"<h2>(.*?)</h2>", page, re.S)]
    assert "no-names" not in titles[0] and "no-names" in titles[1]
    assert "ungated style" in text(section(page, "verdict", 2))
    assert "ungated style" not in text(section(page, "verdict", 1))


NAMED, UNNAMED, UNKNOWN = {"options": "--names"}, {"options": ""}, {"options": "commit 1 plus a fix"}


@pytest.mark.parametrize(
    "engine, control",
    [
        (NAMED, UNNAMED),
        (UNNAMED, NAMED),
        ({"names": True}, UNNAMED),
        (NAMED, {"names": False}),
        ({"names": True}, {"names": False}),
        ({"options": "--names --mode body"}, UNNAMED),
    ],
)
def test_named_against_unnamed_is_refused(case, engine, control, capsys):
    case.engine.update(engine)
    case.control.update(control)
    assert case.run() == 2
    assert "engine.json and control.json differ in names" in capsys.readouterr().err


@pytest.mark.parametrize(
    "engine, control, line",
    [
        (NAMED, {"names": True}, "Names in the words: engine yes, halftone yes."),
        (UNNAMED, {"names": False}, "Names in the words: engine no, halftone no."),
        (UNKNOWN, NAMED, "Names in the words: engine unknown, halftone yes."),
        ({}, {}, "Names in the words: engine unknown, halftone unknown."),
    ],
)
def test_use_of_names_is_stated_and_unknown_is_said(case, engine, control, line):
    case.engine.update(engine)
    case.control.update(control)
    assert line in text(section(case.run(), "verdict"))


def test_readability_of_another_run_is_refused(case, capsys):
    for other in ({"tag": "other"}, {"engine": "lanes"}):
        good, case.readability = case.readability, {**case.readability, **other}
        assert case.run() == 2
        assert "is not for streamlines, t" in capsys.readouterr().err
        case.readability = good


def test_old_readability_file_is_matched_by_its_name(case, capsys):
    case.identified = False
    for name in ("readability.json", "readability_streamlines_other.json", "readability_lanes_t.json"):
        case.readability_file = name
        assert case.run() == 2
        assert "is not for streamlines, t" in capsys.readouterr().err
    case.readability_file = "readability_streamlines_t.json"
    assert "PASS (4 of 5 photos)" in case.run().replace("<strong>", "").replace("</strong>", "")


def test_stored_readability_result_is_not_trusted(case, capsys):
    rows_ = case.readability["per_image"]
    for photo in ("clear_win", "narrow_win"):
        rows_[photo]["readable"] = False
    case.readability["readable"] = 2  # 2 of 5 is not a majority, but the file says it passed
    assert case.run() == 2
    assert "does not match its rows" in capsys.readouterr().err
    case.readability["passed"] = False
    assert "1x readability rule: FAIL (2 of 5 photos)" in text(section(case.run(), "verdict"))
    rows_["clear_win"]["readable"] = "no"
    assert case.run() == 2


def test_a_failed_render_cannot_be_readable(case, capsys):
    case.readability["per_image"]["broken"]["readable"] = True
    case.readability["readable"] = 5
    assert case.run() == 2
    assert "does not match its rows" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["engine", "control", "readability", "manifest"])
@pytest.mark.parametrize(
    "content",
    [
        "{",
        "[]",
        "null",
        "3",
        '{"per_image": 3}',
        '{"per_image": ["a"]}',
        '{"per_image": [{"id": 3}]}',
        '{"images": {}}',
    ],
)
def test_wrongly_shaped_json_is_one_clear_error(case, name, content, capsys):
    assert isinstance(case.run(), str)
    file = case.root / "data" / "eval" / "manifest.json" if name == "manifest" else case.root / f"{name}.json"
    file.write_text(content)
    capsys.readouterr()
    paths = [str(case.root / f"{n}.json") for n in ("engine", "control", "readability")]
    out = case.root / "bad.html"
    args = ["--engine", paths[0], "--control", paths[1], "--readability", paths[2], "--out", str(out)]
    assert main(args, case.root) == 2 and not out.exists()
    err = capsys.readouterr().err
    assert err.startswith("error: ") and err.count("\n") == 1 and file.name in err


@pytest.mark.parametrize(
    "path, kept",
    [
        ("/home/someone/x/photo.jpg", "photo.jpg"),
        ("'/mnt/c/Users/Some One/x/photo.jpg'", "photo.jpg"),
        (r"C:\Users\someone\photo.jpg", "photo.jpg"),
        (r"'C:\\Users\\someone\\photo.jpg'", "photo.jpg"),
        ("C:/Users/someone/photo.jpg", "photo.jpg"),
        (r"\\server\someone\photo.jpg", "photo.jpg"),
        ("~/someone/photo.jpg", "photo.jpg"),
        ("data/eval/words.txt", "data/eval/words.txt"),
        ("won / lost, 0.40/0.99", "won / lost, 0.40/0.99"),
    ],
)
def test_full_paths_are_cut_to_the_file_name(case, path, kept):
    message = f"see {path} now"
    case.engine["note"] = case.engine["command"] = case.control["note"] = message
    case.engine["per_image"][4]["error"] = case.control["per_image"][4]["error"] = message
    page = case.run().replace("&#x27;", "'").replace("'", "")
    assert page.count(f"see {kept} now") == 6  # two notes, and two errors in each of two tables
    for folder in ("someone", "Some One", "Users", "server"):
        assert folder not in page


def test_unusable_gate_flag_is_not_silent(case):
    case.engine["gated"] = "false"
    assert "gate status not recorded" in text(section(case.run(), "verdict"))


def test_holdout_placeholder_names_are_counted_from_the_names_file(case, tmp_path):
    assert "Unknown Sitter" not in case.run()
    case.engine["image_set"] = case.control["image_set"] = "holdout"
    holdout = tmp_path / "data" / "holdout"
    holdout.mkdir(parents=True)
    (holdout / "manifest.json").write_text('{"images": []}')
    for count in (2, 3):
        names = {i: "Unknown Sitter" if n < count else "Ada Example" for n, i in enumerate(ENGINE)}
        (holdout / "names.json").write_text(json.dumps(names))
        page = text(section(case.run(), "verdict"))
        assert f"{count} of 5 names in data/holdout/names.json are the placeholder &quot;Unknown Sitter&quot;" in page
        assert "Set: holdout" in page and "is decided on" not in page
    (holdout / "names.json").unlink()
    assert case.run() == 2


def test_readability_script_records_engine_and_tag(tmp_path, monkeypatch):
    from scripts import readability

    data = tmp_path / "data" / "eval"
    (data / "results").mkdir(parents=True)
    (data / "names.json").write_text('{"a": "Ada Example"}')
    (data / "manifest.json").write_text('{"images": [{"id": "a", "file": "a.jpg"}]}')
    monkeypatch.setattr(readability, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["readability.py", "--tag", "x1"])
    readability.main()
    saved = json.loads((data / "results" / "readability_streamlines_x1.json").read_text())
    assert (saved["engine"], saved["tag"]) == ("streamlines", "x1")
    assert (saved["readable"], saved["photos"], saved["passed"]) == (0, 1, False)


def test_arms_with_another_word_order_or_no_wash_field_are_refused(case, capsys):
    case.control["start_word"] = 5
    assert case.run() == 2
    assert "differ in start_word" in capsys.readouterr().err
    case.engine["start_word"] = 5
    assert "<html" in case.run()
    del case.engine["wash"]
    assert case.run() == 2
    assert "washed" in capsys.readouterr().err


def test_arms_or_readability_of_another_photo_set_are_refused(case, capsys):
    case.control["image_set"] = "holdout"
    assert case.run() == 2
    assert "differ in image_set" in capsys.readouterr().err
    case.control["image_set"] = "public"
    case.readability = {**case.readability, "image_set": "holdout"}
    assert case.run() == 2
    assert "readability.json is not for" in capsys.readouterr().err


def test_the_smallest_lead_is_measured_against_the_usual_gap_of_each_metric(case):
    """clear_win: small in face error for that metric, although the number itself is larger than an edge gap."""
    case.engine["per_image"][0].update(zip(KEYS, (11.94, 0.75, 0.95, 0.7, 0.99)))
    case.engine["per_image"][1].update(zip(KEYS, (9.0, 0.74, 0.94, 0.7, 0.99)))
    assert list(rows(section(case.run(), "barely"))) == ["clear_win"]


def test_reading_of_all_words_at_normal_size_is_reported_for_both_arms(case):
    assert "All words at normal size (1x): not measured" in text(case.run())
    for n, (a, b) in enumerate(zip(case.engine["per_image"], case.control["per_image"])):
        a["ocr_word_recovery_z1"], b["ocr_word_recovery_z1"] = 0.01 * n, 0.7
    assert "OCR reads 2.0% in the engine and 70.0% in the halftone" in text(case.run())
