import base64
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from mokuro.openai_corrector import OpenAICorrector

MODEL = "test-model"
CORRECTION = {"block": 1, "line": 0, "original": "ツドの下なら", "corrected": "ベッドの下なら"}


@pytest.fixture
def page():
    """Only the fields the corrector reads: two blocks, the second with a mistake."""
    return {"blocks": [{"lines": ["すごいのハッ"]}, {"lines": ["ツドの下なら", "ゆっくり．．．"]}]}


class FakeClient:
    """Stands in for openai.OpenAI. Records each request and answers with a prepared response."""

    def __init__(self, response):
        self.requests = []
        self.responses = SimpleNamespace(create=self._create)
        self._response = response

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self._response


def _response(corrections=(), status="completed", refusal=None):
    content = SimpleNamespace(type="refusal", refusal=refusal) if refusal else SimpleNamespace(type="output_text")
    return SimpleNamespace(
        status=status,
        incomplete_details=SimpleNamespace(reason="max_output_tokens") if status == "incomplete" else None,
        output=[SimpleNamespace(type="reasoning"), SimpleNamespace(type="message", content=[content])],
        output_text=json.dumps({"corrections": list(corrections)}, ensure_ascii=False),
        usage=SimpleNamespace(input_tokens=1000, output_tokens=50),
    )


def _text_page(*lines):
    return {"blocks": [{"lines": list(lines)}] if lines else []}


@pytest.fixture
def img_path(tmp_path):
    # AVIF isn't accepted by the API as is, so it shows that images are re-encoded
    path = tmp_path / "001.avif"
    Image.new("RGB", (40, 60), "white").save(path)
    return path


def _sent_content(client):
    return client.requests[0]["input"][0]["content"]


def test_corrector_sends_page_text_and_image_and_returns_corrections(page, img_path):
    client = FakeClient(_response([CORRECTION]))

    corrections = OpenAICorrector(model=MODEL, client=client)(img_path, page, [])

    assert corrections == [CORRECTION]
    request = client.requests[0]
    assert request["model"] == MODEL
    assert request["text"]["format"]["strict"] is True
    text, image = _sent_content(client)
    assert "block 1, line 0: ツドの下なら" in text["text"]
    assert "previous pages" not in text["text"]

    header, data = image["image_url"].split(",")
    assert header == "data:image/jpeg;base64"
    decoded = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (60, 40, 3)


def test_corrector_sends_text_of_last_previous_pages_with_text(page, img_path):
    client = FakeClient(_response())
    previous_pages = [_text_page("一ページ"), _text_page("二ページ"), _text_page(), _text_page("三ページ")]

    OpenAICorrector(model=MODEL, client=client, context_pages=2)(img_path, page, previous_pages)

    text = _sent_content(client)[0]["text"]
    assert "一ページ" not in text
    assert "二ページ" in text
    assert "三ページ" in text


def test_corrector_without_context_sends_no_previous_pages(page, img_path):
    client = FakeClient(_response())

    OpenAICorrector(model=MODEL, client=client, context_pages=0)(img_path, page, [_text_page("一ページ")])

    assert "一ページ" not in _sent_content(client)[0]["text"]


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(_response(refusal="I can't help with that."), id="refusal"),
        pytest.param(_response(status="incomplete"), id="incomplete"),
    ],
)
def test_corrector_raises_on_unusable_reply(page, img_path, response):
    with pytest.raises(RuntimeError):
        OpenAICorrector(model=MODEL, client=FakeClient(response))(img_path, page, [])
