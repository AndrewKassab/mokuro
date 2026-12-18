from copy import deepcopy

import pytest

from mokuro import MokuroGenerator
from mokuro.utils import load_json
from mokuro.volume import VolumeCollection

MODEL = "test-model"
OCR_TEXT = "ツドの下なら"
CORRECTED_TEXT = "ベッドの下なら"


class FakeOcr:
    """Stands in for MangaPageOcr. Returns the same page for every image."""

    def __init__(self, page, events):
        self.page = page
        self.events = events

    def __call__(self, img_path):
        self.events.append(("ocr", img_path.name))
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
    # the fakes never open the images, so empty files are enough
    for name in ("1.jpg", "2.jpg"):
        (path / name).touch()
    return path


def _process(volume_dir, page, events, corrector=None, **kwargs):
    vc = VolumeCollection()
    vc.add_path_in(volume_dir)
    mg = MokuroGenerator(corrector=corrector)
    mg.mpocr = FakeOcr(page, events)
    mg.process_volume(next(iter(vc)), **kwargs)


def _saved_page(volume_dir, name):
    return load_json(volume_dir.parent / "_ocr/vol1" / name)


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
