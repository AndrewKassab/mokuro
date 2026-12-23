import base64
import json
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from mokuro.openai_corrector import CORRECTIONS_SCHEMA, INSTRUCTIONS, OpenAICorrector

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


USAGE = SimpleNamespace(input_tokens=1000, output_tokens=50)


def _response(corrections=(), status="completed", refusal=None, usage=USAGE):
    """Shaped like the SDK's Response. The tests run without openai installed, so its real types can't be used.

    As in the SDK, a reasoning item has content=None, output_text is joined from the output_text items only,
    incomplete_details is set only for incomplete replies, and error only for failed ones.
    """
    if refusal:
        content = SimpleNamespace(type="refusal", refusal=refusal)
    else:
        content = SimpleNamespace(type="output_text", text=json.dumps({"corrections": list(corrections)}))
    output = [SimpleNamespace(type="reasoning", content=None), SimpleNamespace(type="message", content=[content])]
    return SimpleNamespace(
        status=status,
        incomplete_details=SimpleNamespace(reason="max_output_tokens") if status == "incomplete" else None,
        error=SimpleNamespace(code="server_error", message="The server had an error") if status == "failed" else None,
        output=output,
        output_text="".join(c.text for item in output for c in item.content or [] if c.type == "output_text"),
        usage=usage,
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
    assert request["instructions"] == INSTRUCTIONS
    assert request["text"]["format"] == {
        "type": "json_schema",
        "name": "corrections",
        "schema": CORRECTIONS_SCHEMA,
        "strict": True,
    }
    # the model's own default applies unless an effort is chosen
    assert "reasoning" not in request
    text, image = _sent_content(client)
    assert "block 1, line 0: ツドの下なら" in text["text"]
    assert "previous pages" not in text["text"]

    # small manga text needs the full resolution
    assert image["detail"] == "high"
    header, data = image["image_url"].split(",")
    assert header == "data:image/jpeg;base64"
    decoded = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (60, 40, 3)


def test_corrector_sends_chosen_reasoning_effort(page, img_path):
    client = FakeClient(_response())

    OpenAICorrector(model=MODEL, client=client, reasoning_effort="low")(img_path, page, [])

    assert client.requests[0]["reasoning"] == {"effort": "low"}


def test_corrector_sends_text_of_last_previous_pages_with_text(page, img_path):
    client = FakeClient(_response())
    previous_pages = [_text_page("一ページ"), _text_page("二ページ"), _text_page(), _text_page("三ページ")]

    OpenAICorrector(model=MODEL, client=client, context_pages=2)(img_path, page, previous_pages)

    text = _sent_content(client)[0]["text"]
    assert "一ページ" not in text
    # a blank line between pages, so the model can tell where one ends
    assert "二ページ\n\n三ページ" in text


def test_corrector_without_context_sends_no_previous_pages(page, img_path):
    client = FakeClient(_response())

    OpenAICorrector(model=MODEL, client=client, context_pages=0)(img_path, page, [_text_page("一ページ")])

    assert "一ページ" not in _sent_content(client)[0]["text"]


@pytest.mark.parametrize(
    "response,reason",
    [
        pytest.param(_response(refusal="I can't help with that."), "I can't help with that.", id="refusal"),
        pytest.param(_response(status="incomplete"), "max_output_tokens", id="incomplete"),
        pytest.param(_response(status="failed"), "The server had an error", id="failed"),
    ],
)
def test_corrector_raises_with_reason_on_unusable_reply(page, img_path, response, reason):
    with pytest.raises(RuntimeError, match=reason):
        OpenAICorrector(model=MODEL, client=FakeClient(response))(img_path, page, [])


def test_corrector_works_when_reply_has_no_usage(page, img_path):
    # the API has already billed the request, so a missing usage report must not fail the page
    client = FakeClient(_response([CORRECTION], usage=None))

    assert OpenAICorrector(model=MODEL, client=client)(img_path, page, []) == [CORRECTION]


def test_corrector_without_openai_package_raises_import_error(monkeypatch):
    # run() catches ImportError to tell the user to install mokuro[ai]
    monkeypatch.setitem(sys.modules, "openai", None)

    with pytest.raises(ImportError):
        OpenAICorrector(model=MODEL)
