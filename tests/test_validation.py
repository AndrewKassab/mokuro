from copy import deepcopy

import pytest

from mokuro.utils import load_json
from mokuro.validation import apply_corrections, list_corrections

MODEL = "test-model"


@pytest.fixture
def page(test_data_root):
    """Three blocks of real OCR output. Block 2 has mistakes: ツドの下なら should be ベッドの下なら."""
    return load_json(test_data_root / "validation/page.json")


def _correction(block=2, line=0, original="ツドの下なら", corrected="ベッドの下なら"):
    return {"block": block, "line": line, "original": original, "corrected": corrected}


def test_applies_corrections_and_keeps_original(page):
    corrections = [_correction(), _correction(line=1, original="やつされずに", corrected="ジャマされずに")]

    result = apply_corrections(page, corrections, MODEL)

    assert result["blocks"][2]["lines"] == ["ベッドの下なら", "ジャマされずに", "ゆっくり．．．"]
    assert result["blocks"][2]["lines_ocr"] == ["ツドの下なら", "やつされずに", "ゆっくり．．．"]
    assert result["ai_validation"] == {"model": MODEL}


def test_coordinates_are_unchanged(page):
    result = apply_corrections(page, [_correction()], MODEL)

    for blk, original_blk in zip(result["blocks"], page["blocks"], strict=True):
        assert blk["box"] == original_blk["box"]
        assert blk["lines_coords"] == original_blk["lines_coords"]
        assert len(blk["lines"]) == len(blk["lines_coords"])


def test_changes_nothing_else(page):
    original_page = deepcopy(page)

    result = apply_corrections(page, [_correction()], MODEL)

    assert page == original_page

    # undoing the expected changes has to give back the original page
    result["blocks"][2]["lines"] = result["blocks"][2].pop("lines_ocr")
    result.pop("ai_validation")
    assert result == original_page


@pytest.mark.parametrize("corrections", [[], [_correction(corrected="ツドの下なら")]], ids=["empty", "no_op"])
def test_page_without_changes_is_still_marked(page, corrections):
    result = apply_corrections(page, corrections, MODEL)

    assert result == {**page, "ai_validation": {"model": MODEL}}


@pytest.mark.parametrize(
    "bad_correction",
    [
        pytest.param(_correction(block=99), id="no_such_block"),
        pytest.param(_correction(line=99), id="no_such_line"),
        # in Python, these negative indices would select the right line, so the original text matches
        pytest.param(_correction(block=-1), id="negative_block"),
        pytest.param(_correction(line=-3), id="negative_line"),
        pytest.param(_correction(original="違うテキスト"), id="original_mismatch"),
        pytest.param(_correction(corrected=""), id="empty"),
        pytest.param(_correction(corrected="　"), id="only_whitespace"),
        pytest.param(_correction(corrected="ベッドの\n下なら"), id="multiple_lines"),
        pytest.param(_correction(corrected="ベッドの\r下なら"), id="carriage_return"),
    ],
)
def test_skips_bad_correction_but_applies_others(page, bad_correction):
    good_correction = _correction(block=0, original="すごいのハッ", corrected="すごいのハッケン！！")

    result = apply_corrections(page, [bad_correction, good_correction], MODEL)

    assert result["blocks"][0]["lines"] == ["すごいのハッケン！！"]
    assert result["blocks"][2] == page["blocks"][2]


def test_only_first_correction_of_a_line_is_applied(page):
    result = apply_corrections(page, [_correction(), _correction(corrected="ヘッドの下なら")], MODEL)

    assert result["blocks"][2]["lines"][0] == "ベッドの下なら"


def test_list_corrections_gives_each_changed_line(page):
    corrections = [
        _correction(block=0, original="すごいのハッ", corrected="すごいのハッケン！！"),
        _correction(line=1, original="やつされずに", corrected="ジャマされずに"),
    ]

    result = apply_corrections(page, corrections, MODEL)

    # block 2 has three lines, but only its middle one was changed
    assert list_corrections(result) == [
        {
            "block": 0,
            "line": 0,
            "ocr": "すごいのハッ",
            "corrected": "すごいのハッケン！！",
            "line_coords": page["blocks"][0]["lines_coords"][0],
        },
        {
            "block": 2,
            "line": 1,
            "ocr": "やつされずに",
            "corrected": "ジャマされずに",
            "line_coords": page["blocks"][2]["lines_coords"][1],
        },
    ]


def test_list_corrections_of_uncorrected_page_is_empty(page):
    assert list_corrections(page) == []
    assert list_corrections(apply_corrections(page, [], MODEL)) == []
