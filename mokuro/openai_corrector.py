import base64
import json

import cv2
from loguru import logger

from mokuro.utils import imread

INSTRUCTIONS = """\
You check OCR results for a Japanese manga page. You get the page image and the OCR text of each line,
grouped into numbered text blocks, with numbered lines in each block.

Return a correction only for a line whose text the image clearly shows to be different.
- The image always wins. Text from previous pages helps only to choose between readings that fit what's visible,
  for example a character's name.
- If the line's box cut off part of the text, complete it, but never add text from another place on the page.
- Never add, remove, split or merge lines. Each correction replaces the text of exactly one existing line.
- Copy "original" exactly as given.
- Keep the OCR's punctuation style: ellipses as ．．．, full-width ！ and ？.
- If everything is correct, return an empty list."""

CORRECTIONS_SCHEMA = {
    "type": "object",
    "properties": {
        "corrections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "block": {"type": "integer"},
                    "line": {"type": "integer"},
                    "original": {"type": "string"},
                    "corrected": {"type": "string"},
                },
                "required": ["block", "line", "original", "corrected"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["corrections"],
    "additionalProperties": False,
}


class OpenAICorrector:
    """Asks an OpenAI vision model for corrections to one page's OCR results."""

    def __init__(self, model="gpt-5.6-sol", context_pages=3, reasoning_effort=None, client=None):
        if client is None:
            from openai import OpenAI  # optional dependency, installed with mokuro[ai]

            client = OpenAI()
        self.client = client
        self.model = model
        self.context_pages = context_pages
        self.reasoning_effort = reasoning_effort

    def __call__(self, img_path, page, previous_pages):
        # unset, so the model's own default applies; reasoning is most of the cost of a page
        options = {"reasoning": {"effort": self.reasoning_effort}} if self.reasoning_effort else {}
        response = self.client.responses.create(
            **options,
            model=self.model,
            instructions=INSTRUCTIONS,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": self._prompt(page, previous_pages)},
                        {"type": "input_image", "image_url": _jpeg_data_url(img_path), "detail": "high"},
                    ],
                }
            ],
            text={
                "format": {"type": "json_schema", "name": "corrections", "schema": CORRECTIONS_SCHEMA, "strict": True}
            },
        )

        # raising leaves the page unvalidated, so it's retried on the next run
        for item in response.output:
            for content in getattr(item, "content", None) or []:
                if content.type == "refusal":
                    raise RuntimeError(f"{self.model} refused to validate {img_path}: {content.refusal}")
        if response.status != "completed":
            # failed replies explain themselves in error, incomplete ones in incomplete_details
            reason = response.error or response.incomplete_details
            raise RuntimeError(f"{self.model} gave no usable reply for {img_path} ({response.status}): {reason}")

        # the request is already billed, so a missing usage report must not fail the page
        usage = response.usage
        if usage is not None:
            logger.debug(f"{img_path.name}: {usage.input_tokens} input tokens, {usage.output_tokens} output tokens")
        return json.loads(response.output_text)["corrections"]

    def _prompt(self, page, previous_pages):
        parts = []
        context = [p for p in previous_pages if p["blocks"]][-self.context_pages :] if self.context_pages else []
        if context:
            text = "\n\n".join("\n".join(line for blk in p["blocks"] for line in blk["lines"]) for p in context)
            parts.append(f"Text of previous pages, for context only:\n{text}")

        lines = [
            f"block {blk_idx}, line {line_idx}: {line}"
            for blk_idx, blk in enumerate(page["blocks"])
            for line_idx, line in enumerate(blk["lines"])
        ]
        parts.append("OCR results for this page:\n" + "\n".join(lines))
        return "\n\n".join(parts)


def _jpeg_data_url(img_path):
    # re-encoded, so every format mokuro reads (AVIF, WebP, ...) is accepted by the API
    ok, buf = cv2.imencode(".jpg", imread(img_path), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError(f"Could not encode {img_path} as JPEG")
    return f"data:image/jpeg;base64,{base64.b64encode(buf).decode()}"
