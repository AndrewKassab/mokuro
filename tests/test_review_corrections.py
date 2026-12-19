import base64
import re
import shutil

import cv2
import numpy as np
import pytest

from mokuro.utils import dump_json
from tests.review_corrections import CROP_PADDING, PAGE_HEIGHT, _crop, _highlight_differences, _page_with_boxes, review

LINE_COORDS = [[100, 50], [130, 50], [130, 250], [100, 250]]


def _report(corrections):
    return {"volume": "vol1", "pages": 2, "pages_checked": 2, "corrections": corrections}


def _correction(
    page="1.jpg", ocr="ツドの下なら", corrected="ベッドの下なら", line_coords=LINE_COORDS, model="test-model"
):
    return {
        "page": page,
        "block": 2,
        "line": 0,
        "ocr": ocr,
        "corrected": corrected,
        "line_coords": line_coords,
        "model": model,
    }


@pytest.fixture
def volume_dir(tmp_path):
    path = tmp_path / "title" / "vol1"
    path.mkdir(parents=True)
    for name in ("1.jpg", "2.jpg"):
        cv2.imwrite(str(path / name), np.full((400, 300, 3), 255, np.uint8))
    return path


def _write_report(volume_dir, corrections, volume="vol1"):
    path_ocr = volume_dir.parent / "_ocr"
    path_ocr.mkdir(exist_ok=True)
    dump_json({**_report(corrections), "volume": volume}, path_ocr / "vol1.ai_corrections.json")


def _read_review(volume_dir):
    return (volume_dir.parent / "_ocr/vol1.ai_corrections.html").read_text(encoding="utf-8")


def _image_sizes(page_html):
    """Height and width of each embedded image, in order."""
    sizes = []
    for data in re.findall(r'src="data:image/jpeg;base64,([^"]+)"', page_html):
        img = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)
        sizes.append(img.shape[:2])
    return sizes


def test_review_shows_each_correction_with_line_crop_and_page(volume_dir):
    _write_report(volume_dir, [_correction(), _correction(page="2.jpg", ocr="あっ", corrected="あっ！")])

    review(volume_dir)

    page_html = _read_review(volume_dir)
    assert "2 corrections on 2/2 checked pages" in page_html
    assert "#1 · 1.jpg · block 2, line 0" in page_html
    assert "#2 · 2.jpg · block 2, line 0" in page_html
    crop_size = (200 + 2 * CROP_PADDING, 30 + 2 * CROP_PADDING)
    assert _image_sizes(page_html) == [crop_size, (400, 300), crop_size, (400, 300)]
    # the 240 px tall crop is enlarged until its longest side is the display size
    assert page_html.count('width="93" height="320"') == 2


def test_review_of_zipped_volume(volume_dir):
    _write_report(volume_dir, [_correction()])
    shutil.make_archive(str(volume_dir), "zip", volume_dir)
    shutil.rmtree(volume_dir)

    review(volume_dir.with_suffix(".zip"))

    assert len(_image_sizes(_read_review(volume_dir))) == 2


def test_review_without_corrections(volume_dir):
    _write_report(volume_dir, [])

    review(volume_dir)

    assert "No corrections." in _read_review(volume_dir)


def test_review_without_report_explains_what_to_run(volume_dir):
    with pytest.raises(FileNotFoundError, match="--validate_ocr"):
        review(volume_dir)


def test_differences_are_marked():
    ocr_html, corrected_html = _highlight_differences("ツドの下なら", "ベッドの下なら")

    assert ocr_html == "<mark>ツ</mark>ドの下なら"
    assert corrected_html == "<mark>ベッ</mark>ドの下なら"


def test_text_is_escaped():
    ocr_html, corrected_html = _highlight_differences("<b>", "<b>!")

    assert ocr_html == "&lt;b&gt;"
    assert corrected_html == "&lt;b&gt;<mark>!</mark>"


def test_crop_stays_inside_the_image():
    img = np.zeros((100, 80, 3), np.uint8)

    assert _crop(img, [[0, 0], [10, 0], [10, 90], [0, 90]]).shape[:2] == (100, 10 + CROP_PADDING)


def test_tall_page_is_shrunk_with_box_drawn():
    img = np.zeros((PAGE_HEIGHT * 2, 800, 3), np.uint8)

    page = _page_with_boxes(img, [(1, LINE_COORDS)])

    assert page.shape[:2] == (PAGE_HEIGHT, 400)
    assert page.any()
    assert not img.any()


def test_page_with_several_corrections_is_embedded_once(volume_dir):
    _write_report(volume_dir, [_correction(), _correction(ocr="あっ", corrected="あっ！")])

    review(volume_dir)

    page_html = _read_review(volume_dir)
    crop_size = (200 + 2 * CROP_PADDING, 30 + 2 * CROP_PADDING)
    assert _image_sizes(page_html) == [crop_size, crop_size, (400, 300)]
    assert "Full page: 1.jpg (#1, #2)" in page_html


def test_line_outside_the_image_gets_a_placeholder(volume_dir):
    # e.g. the images were resized after OCR
    outside = [[400, 50], [420, 50], [420, 250], [400, 250]]
    _write_report(volume_dir, [_correction(line_coords=outside), _correction(page="2.jpg")])

    review(volume_dir)

    page_html = _read_review(volume_dir)
    assert "outside the image" in page_html
    assert "#2 · 2.jpg" in page_html


def test_names_are_escaped(volume_dir):
    cv2.imwrite(str(volume_dir / "a&b.jpg"), np.full((400, 300, 3), 255, np.uint8))
    _write_report(volume_dir, [_correction(page="a&b.jpg", model="<m>")], volume="<vol>")

    review(volume_dir)

    page_html = _read_review(volume_dir)
    assert "<vol>" not in page_html
    assert "&lt;vol&gt;" in page_html
    assert "<m>" not in page_html
    assert "a&b.jpg" not in page_html
    assert 'alt="a&amp;b.jpg"' in page_html


def test_small_crop_is_enlarged_at_most_twice(volume_dir):
    _write_report(volume_dir, [_correction(line_coords=[[100, 100], [110, 100], [110, 110], [100, 110]])])

    review(volume_dir)

    size = 2 * (10 + 2 * CROP_PADDING)
    assert f'width="{size}" height="{size}"' in _read_review(volume_dir)


def test_review_writes_to_chosen_path(volume_dir, tmp_path):
    _write_report(volume_dir, [])
    path_out = tmp_path / "review.html"

    review(volume_dir, path_out=path_out)

    assert "No corrections." in path_out.read_text(encoding="utf-8")
    assert not (volume_dir.parent / "_ocr/vol1.ai_corrections.html").exists()


@pytest.mark.parametrize(
    "line_coords",
    [
        pytest.param([[400, 10], [420, 10], [420, 50], [400, 50]], id="past_right_edge"),
        # past the left edge by more than the padding, where slicing would wrap around
        pytest.param([[-100, 10], [-50, 10], [-50, 50], [-100, 50]], id="past_left_edge"),
    ],
)
def test_crop_outside_the_image_is_none(line_coords):
    assert _crop(np.zeros((100, 300, 3), np.uint8), line_coords) is None
