from copy import deepcopy

import cv2
import numpy as np
import pytest
from loguru import logger

from mokuro import MokuroGenerator
from mokuro.utils import dump_json, load_json
from mokuro.volume import VolumeCollection

MODEL = "test-model"
OCR_TEXT = "ツドの下なら"
CORRECTED_TEXT = "ベッドの下なら"


class FakeOcr:
    """Stands in for MangaPageOcr. Returns the same page for every image, or fails on chosen pages."""

    def __init__(self, page, events, fail_on=()):
        self.page = page
        self.events = events
        self.fail_on = fail_on

    def __call__(self, img_path):
        self.events.append(("ocr", img_path.name))
        if img_path.name in self.fail_on:
            raise RuntimeError("OCR error")
        return deepcopy(self.page)


class FakeCorrector:
    """Stands in for the AI. Returns the same correction for every page, or fails on chosen pages."""

    model = MODEL

    def __init__(self, events, fail_on=()):
        self.events = events
        self.fail_on = fail_on
        self.img_paths = []
        self.contexts = []

    def __call__(self, img_path, page, previous_pages):
        self.events.append(("validate", img_path.name))
        self.img_paths.append(img_path)
        self.contexts.append(deepcopy(previous_pages))
        if img_path.name in self.fail_on:
            raise RuntimeError("API error")
        return [{"block": 0, "line": 0, "original": OCR_TEXT, "corrected": CORRECTED_TEXT}]


@pytest.fixture
def page():
    """The smallest useful OCR result: one block with one line."""
    return {
        "version": "test",
        "img_width": 100,
        "img_height": 100,
        "blocks": [
            {
                "box": [10, 10, 30, 90],
                "vertical": True,
                "font_size": 20,
                "lines_coords": [[[10, 10], [30, 10], [30, 90], [10, 90]]],
                "lines": [OCR_TEXT],
            }
        ],
    }


@pytest.fixture
def volume_dir(tmp_path):
    path = tmp_path / "title" / "vol1"
    path.mkdir(parents=True)
    # the fake OCR and AI never open the images, but the review page shows them
    for name in ("1.jpg", "2.jpg"):
        _write_image(path / name)
    return path


def _write_image(path):
    cv2.imwrite(str(path), np.full((100, 100, 3), 255, np.uint8))


def _process(volume_dir, page, events, corrector=None, ocr_fail_on=(), **kwargs):
    vc = VolumeCollection()
    vc.add_path_in(volume_dir)
    mg = MokuroGenerator(corrector=corrector)
    mg.mpocr = FakeOcr(page, events, fail_on=ocr_fail_on)
    mg.process_volume(next(iter(vc)), **kwargs)


def _saved_page(volume_dir, name):
    return load_json(volume_dir.parent / "_ocr/vol1" / name)


def _report(volume_dir):
    return load_json(volume_dir.parent / "_ocr/vol1.ai_corrections.json")


def _report_entry(page, img_name):
    return {
        "page": img_name,
        "block": 0,
        "line": 0,
        "ocr": OCR_TEXT,
        "corrected": CORRECTED_TEXT,
        "line_coords": page["blocks"][0]["lines_coords"][0],
        "model": MODEL,
    }


def _mokuro_texts(volume_dir):
    """The text of each page in the .mokuro file."""
    return [page["blocks"][0]["lines"][0] for page in load_json(volume_dir.parent / "vol1.mokuro")["pages"]]


def test_each_page_is_validated_before_the_next_is_ocred(volume_dir, page):
    events = []

    _process(volume_dir, page, events, FakeCorrector(events))

    assert events == [("ocr", "1.jpg"), ("validate", "1.jpg"), ("ocr", "2.jpg"), ("validate", "2.jpg")]
    assert _saved_page(volume_dir, "1.json")["blocks"][0]["lines"] == [CORRECTED_TEXT]
    assert _mokuro_texts(volume_dir) == [CORRECTED_TEXT, CORRECTED_TEXT]


def test_corrected_pages_are_passed_as_context(volume_dir, page):
    corrector = FakeCorrector([])

    _process(volume_dir, page, [], corrector)

    assert corrector.contexts == [[], [_saved_page(volume_dir, "1.json")]]
    assert corrector.contexts[1][0]["blocks"][0]["lines"] == [CORRECTED_TEXT]


def test_corrector_gets_full_image_paths(volume_dir, page):
    # the real corrector opens the image, so a path relative to the volume wouldn't work
    corrector = FakeCorrector([])

    _process(volume_dir, page, [], corrector)

    assert corrector.img_paths == [volume_dir / "1.jpg", volume_dir / "2.jpg"]


def test_resumed_run_passes_already_validated_pages_as_context(volume_dir, page):
    _process(volume_dir, page, [], FakeCorrector([], fail_on=["2.jpg"]), ignore_errors=True)

    corrector = FakeCorrector([])
    _process(volume_dir, page, [], corrector)

    assert corrector.contexts == [[_saved_page(volume_dir, "1.json")]]


def test_without_corrector_nothing_is_validated(volume_dir, page):
    _process(volume_dir, page, [])

    assert _saved_page(volume_dir, "1.json") == page


def test_cached_pages_are_validated_once(volume_dir, page):
    _process(volume_dir, page, [])

    events = []
    _process(volume_dir, page, events, FakeCorrector(events))
    assert events == [("validate", "1.jpg"), ("validate", "2.jpg")]
    assert _mokuro_texts(volume_dir) == [CORRECTED_TEXT, CORRECTED_TEXT]

    events.clear()
    _process(volume_dir, page, events, FakeCorrector(events))
    assert events == []


def test_no_cache_validates_again(volume_dir, page):
    _process(volume_dir, page, [], FakeCorrector([]))

    events = []
    _process(volume_dir, page, events, FakeCorrector(events), no_cache=True)

    assert events == [("ocr", "1.jpg"), ("validate", "1.jpg"), ("ocr", "2.jpg"), ("validate", "2.jpg")]


def test_page_without_text_is_not_sent(volume_dir, page):
    page["blocks"] = []
    events = []

    _process(volume_dir, page, events, FakeCorrector(events))

    assert events == [("ocr", "1.jpg"), ("ocr", "2.jpg")]
    assert _saved_page(volume_dir, "1.json")["ai_validation"] == {"model": MODEL}


def test_failed_page_is_skipped_and_retried_with_ignore_errors(volume_dir, page):
    _process(volume_dir, page, [], FakeCorrector([], fail_on=["1.jpg"]), ignore_errors=True)

    assert _saved_page(volume_dir, "1.json") == page
    assert _mokuro_texts(volume_dir) == [OCR_TEXT, CORRECTED_TEXT]

    events = []
    _process(volume_dir, page, events, FakeCorrector(events))
    assert events == [("validate", "1.jpg")]


def test_failed_page_raises_but_keeps_ocr(volume_dir, page):
    with pytest.raises(RuntimeError, match="API error"):
        _process(volume_dir, page, [], FakeCorrector([], fail_on=["1.jpg"]))

    assert _saved_page(volume_dir, "1.json") == page


def test_corrections_report_lists_each_correction(volume_dir, page):
    _process(volume_dir, page, [], FakeCorrector([]))

    assert _report(volume_dir) == {
        "volume": "vol1",
        "pages": 2,
        "pages_checked": 2,
        "corrections": [_report_entry(page, "1.jpg"), _report_entry(page, "2.jpg")],
    }
    # the report sits beside the page cache, so it's not read as a page
    assert _mokuro_texts(volume_dir) == [CORRECTED_TEXT, CORRECTED_TEXT]


def test_corrections_report_counts_failed_page_as_unchecked_and_includes_earlier_runs(volume_dir, page):
    _process(volume_dir, page, [], FakeCorrector([], fail_on=["2.jpg"]), ignore_errors=True)

    report = _report(volume_dir)
    assert report["pages_checked"] == 1
    assert report["corrections"] == [_report_entry(page, "1.jpg")]

    _process(volume_dir, page, [], FakeCorrector([]))

    report = _report(volume_dir)
    assert report["pages_checked"] == 2
    assert report["corrections"] == [_report_entry(page, "1.jpg"), _report_entry(page, "2.jpg")]


def test_review_page_shows_each_correction(volume_dir, page):
    _process(volume_dir, page, [], FakeCorrector([]))

    page_html = (volume_dir.parent / "_ocr/vol1.ai_corrections.html").read_text(encoding="utf-8")
    assert "2 corrections on 2/2 checked pages" in page_html
    assert "#2 · 2.jpg" in page_html


def test_failed_review_page_is_logged_with_ignore_errors_and_raised_without(volume_dir, page):
    # a directory in the page's place makes writing it fail
    (volume_dir.parent / "_ocr/vol1.ai_corrections.html").mkdir(parents=True)

    _process(volume_dir, page, [], FakeCorrector([]), ignore_errors=True)
    assert _report(volume_dir)["pages_checked"] == 2

    with pytest.raises(IsADirectoryError):
        _process(volume_dir, page, [], FakeCorrector([]))


def test_without_corrector_there_is_no_corrections_report(volume_dir, page):
    _process(volume_dir, page, [])

    assert not (volume_dir.parent / "_ocr/vol1.ai_corrections.json").exists()
    assert not (volume_dir.parent / "_ocr/vol1.ai_corrections.html").exists()


def _logged(volume_dir, page, corrector, **kwargs):
    messages = []
    handler_id = logger.add(lambda message: messages.append(message.record["message"]), level="INFO")
    try:
        _process(volume_dir, page, [], corrector, **kwargs)
    finally:
        logger.remove(handler_id)
    return messages


def test_each_correction_is_logged(volume_dir, page):
    messages = _logged(volume_dir, page, FakeCorrector([]))

    assert [m for m in messages if CORRECTED_TEXT in m] == [
        f"1.jpg: corrected {OCR_TEXT} → {CORRECTED_TEXT}",
        f"2.jpg: corrected {OCR_TEXT} → {CORRECTED_TEXT}",
    ]
    assert any(m.startswith("2 AI corrections on 2/2 checked pages, listed in ") for m in messages)


def test_corrections_already_logged_are_not_logged_again(volume_dir, page):
    _process(volume_dir, page, [], FakeCorrector([]))

    messages = _logged(volume_dir, page, FakeCorrector([]))

    assert not [m for m in messages if "corrected" in m]


def test_corrections_report_counts_page_that_failed_ocr(volume_dir, page):
    # a page without OCR results has no page file, but it still wasn't checked
    _process(volume_dir, page, [], FakeCorrector([]), ocr_fail_on=["2.jpg"], ignore_errors=True)

    report = _report(volume_dir)
    assert report["pages"] == 2
    assert report["pages_checked"] == 1


def test_corrections_report_and_log_use_paths_within_volume(tmp_path, page):
    volume_dir = tmp_path / "title" / "vol1"
    for chapter in ("ch1", "ch2"):
        (volume_dir / chapter).mkdir(parents=True)
        _write_image(volume_dir / chapter / "1.jpg")

    messages = _logged(volume_dir, page, FakeCorrector([]))

    assert [c["page"] for c in _report(volume_dir)["corrections"]] == ["ch1/1.jpg", "ch2/1.jpg"]
    assert [m.split(":")[0] for m in messages if "corrected" in m] == ["ch1/1.jpg", "ch2/1.jpg"]


def test_corrections_report_skips_unreadable_page_with_ignore_errors(volume_dir, page):
    _process(volume_dir, page, [], FakeCorrector([]))
    # only the report reads line coordinates, so this page breaks the report but not the .mokuro file
    broken = _saved_page(volume_dir, "1.json")
    broken["blocks"][0]["lines_coords"] = []
    dump_json(broken, volume_dir.parent / "_ocr/vol1/1.json")

    _process(volume_dir, page, [], FakeCorrector([]), ignore_errors=True)

    report = _report(volume_dir)
    assert report["pages_checked"] == 1
    assert [c["page"] for c in report["corrections"]] == ["2.jpg"]

    with pytest.raises(IndexError):
        _process(volume_dir, page, [], FakeCorrector([]))


def test_mokuro_file_is_written_even_if_report_fails(volume_dir, page):
    # a directory in the report's place makes writing it fail
    (volume_dir.parent / "_ocr/vol1.ai_corrections.json").mkdir(parents=True)

    with pytest.raises(IsADirectoryError):
        _process(volume_dir, page, [], FakeCorrector([]))

    assert _mokuro_texts(volume_dir) == [CORRECTED_TEXT, CORRECTED_TEXT]
