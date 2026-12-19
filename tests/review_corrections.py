"""Turn a volume's AI corrections report into an HTML page for checking each correction by eye.

    python tests/review_corrections.py /path/to/manga/vol1

Run it on a volume processed with --validate_ocr. It writes _ocr/<volume>.ai_corrections.html beside the report.
Images are embedded, so the page can be opened or moved anywhere.
"""

import base64
import html
from difflib import SequenceMatcher
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import fire
import numpy as np

from mokuro.utils import imread, load_json
from mokuro.volume import Volume

CROP_PADDING = 20
CROP_DISPLAY_SIZE = 320  # longest side on screen; line crops are only a few dozen pixels wide
PAGE_HEIGHT = 1200

STYLE = """
body { font-family: sans-serif; margin: 2em auto; max-width: 1100px; color: #222; }
.summary { position: sticky; top: 0; background: #fff; padding: .5em 0; border-bottom: 1px solid #ccc; }
.correction { display: flex; gap: 2em; padding: 1.5em 0; border-bottom: 1px solid #eee; }
.crop { border: 1px solid #ccc; align-self: flex-start; }
.texts { flex: 1; }
.label { color: #777; font-size: .85em; }
.meta { margin-bottom: .8em; }
.text { font-size: 1.6em; margin: .1em 0 .6em; }
.ocr mark { background: #fcc; }
.corrected mark { background: #cfc; }
.page { max-width: 100%; margin-top: .5em; }
.missing { width: 160px; padding: 1em; color: #a00; }
.full-page { padding: .8em 0 1.5em; border-bottom: 1px solid #ccc; }
.verdict label { margin-right: 1em; }
"""

SCRIPT = """
function tally() {
    const count = (v) => document.querySelectorAll(`input[value="${v}"]:checked`).length;
    document.getElementById("tally").textContent =
        `${count("right")} right, ${count("wrong")} wrong, ${count("unsure")} unsure`;
}
document.addEventListener("change", tally);
tally();
"""


def review(volume_path, path_out=None):
    """
    Args:
        volume_path: The volume, as passed to mokuro: a directory, zip or cbz file.
        path_out: Where to write the HTML page. Defaults to _ocr/<volume>.ai_corrections.html.
    """
    volume = Volume(Path(volume_path).expanduser().absolute())
    if not volume.path_ai_corrections.is_file():
        raise FileNotFoundError(
            f"No corrections report at {volume.path_ai_corrections}. Run mokuro --validate_ocr first."
        )
    report = load_json(volume.path_ai_corrections)
    path_out = Path(path_out) if path_out else volume.path_ai_corrections.with_suffix(".html")

    with TemporaryDirectory() as tmp_dir:
        volume.unzip(Path(tmp_dir))
        page_html = build_review_html(report, volume.path_in)

    path_out.write_text(page_html, encoding="utf-8")
    print(f"{len(report['corrections'])} corrections written to {path_out}")


def build_review_html(report, path_images):
    # grouped by page, so each page image is read and embedded once, however many corrections it has
    pages = {}
    for number, correction in enumerate(report["corrections"], 1):
        pages.setdefault(correction["page"], []).append((number, correction))
    sections = [_page_html(page, numbered, path_images) for page, numbered in pages.items()]
    models = ", ".join(sorted({c["model"] for c in report["corrections"]})) or "none"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AI corrections: {html.escape(report["volume"])}</title>
<style>{STYLE}</style>
</head>
<body>
<h1>AI corrections: {html.escape(report["volume"])}</h1>
<div class="summary">
{len(report["corrections"])} corrections on {report["pages_checked"]}/{report["pages"]} checked pages.
Model: {html.escape(models)}. Your verdicts: <strong id="tally"></strong>
</div>
{"".join(sections) or "<p>No corrections.</p>"}
<script>{SCRIPT}</script>
</body>
</html>
"""


def _page_html(page, numbered, path_images):
    img = imread(path_images / page)
    rows = "".join(_correction_html(number, correction, img) for number, correction in numbered)
    numbers = ", ".join(f"#{number}" for number, _ in numbered)
    page_img = _page_with_boxes(img, [(number, correction["line_coords"]) for number, correction in numbered])
    return f"""{rows}
<details class="full-page">
<summary>Full page: {html.escape(page)} ({numbers})</summary>
<img class="page" src="{_jpeg_data_url(page_img)}" alt="{html.escape(page)}">
</details>
"""


def _correction_html(number, correction, img):
    ocr_html, corrected_html = _highlight_differences(correction["ocr"], correction["corrected"])
    page = html.escape(correction["page"])
    crop = _crop(img, correction["line_coords"])
    if crop is None:
        crop_html = '<div class="crop missing">This line\'s box is outside the image.</div>'
    else:
        # enlarged up to 2x, never shrunk past the display size, keeping the aspect ratio
        scale = min(2, CROP_DISPLAY_SIZE / max(crop.shape[:2]))
        width, height = round(crop.shape[1] * scale), round(crop.shape[0] * scale)
        crop_html = (
            f'<img class="crop" src="{_jpeg_data_url(crop)}" width="{width}" height="{height}" alt="line {number}">'
        )
    return f"""
<div class="correction">
{crop_html}
<div class="texts">
<div class="label meta">#{number} · {page} · block {correction["block"]}, line {correction["line"]}</div>
<div class="label">OCR</div>
<div class="text ocr">{ocr_html}</div>
<div class="label">AI correction</div>
<div class="text corrected">{corrected_html}</div>
<div class="verdict">
<label><input type="radio" name="verdict{number}" value="right"> Right</label>
<label><input type="radio" name="verdict{number}" value="wrong"> Wrong</label>
<label><input type="radio" name="verdict{number}" value="unsure"> Unsure</label>
</div>
</div>
</div>
"""


def _highlight_differences(ocr, corrected):
    """Escape both texts, marking the characters that differ."""
    ocr_parts, corrected_parts = [], []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, ocr, corrected, autojunk=False).get_opcodes():
        old, new = html.escape(ocr[i1:i2]), html.escape(corrected[j1:j2])
        if tag == "equal":
            ocr_parts.append(old)
            corrected_parts.append(new)
        else:
            ocr_parts.append(f"<mark>{old}</mark>" if old else "")
            corrected_parts.append(f"<mark>{new}</mark>" if new else "")
    return "".join(ocr_parts), "".join(corrected_parts)


def _crop(img, line_coords):
    """The line with some padding, or None if its box lies outside the image."""
    pts = np.array(line_coords)
    h, w = img.shape[:2]
    x1, y1 = np.maximum(pts.min(axis=0).astype(int) - CROP_PADDING, 0)
    x2, y2 = np.minimum(pts.max(axis=0).astype(int) + CROP_PADDING, [w, h])
    # an empty or reversed range means the box is outside the image; a negative end would make slicing wrap around
    if x2 <= x1 or y2 <= y1:
        return None
    return img[y1:y2, x1:x2]


def _page_with_boxes(img, numbered_coords):
    """The page with each line boxed and labeled with its correction number."""
    img = img.copy()
    for number, line_coords in numbered_coords:
        pts = np.array(line_coords, dtype=np.int32)
        cv2.polylines(img, [pts], isClosed=True, color=(0, 0, 255), thickness=3)
        x, y = pts.min(axis=0)
        cv2.putText(img, f"#{number}", (int(x), max(int(y) - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    if img.shape[0] > PAGE_HEIGHT:
        scale = PAGE_HEIGHT / img.shape[0]
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def _jpeg_data_url(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Could not encode image as JPEG")
    return f"data:image/jpeg;base64,{base64.b64encode(buf).decode()}"


if __name__ == "__main__":
    fire.Fire(review)
