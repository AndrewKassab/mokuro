from copy import deepcopy

from loguru import logger


def apply_corrections(page, corrections, model):
    """Return a copy of the page with valid corrections applied and the page marked as validated.

    Corrections come from a model, so each one is checked, and skipped if it can't be trusted.
    Only the text of existing lines changes, which keeps lines aligned with lines_coords.
    """
    result = deepcopy(page)
    corrected_lines = set()

    for correction in corrections:
        blk_idx, line_idx = correction["block"], correction["line"]
        problem = _find_problem(page, correction)
        if problem is None and (blk_idx, line_idx) in corrected_lines:
            problem = "line was already corrected"

        if problem is not None:
            logger.warning(f"Skipping correction ({problem}): {correction}")
            continue

        if correction["corrected"] == correction["original"]:
            continue

        blk = result["blocks"][blk_idx]
        blk.setdefault("lines_ocr", list(blk["lines"]))
        blk["lines"][line_idx] = correction["corrected"]
        corrected_lines.add((blk_idx, line_idx))

    result["ai_validation"] = {"model": model}
    return result


def _find_problem(page, correction):
    blk_idx, line_idx = correction["block"], correction["line"]
    corrected = correction["corrected"]

    # checked explicitly, because negative indices would silently select a different line
    if not 0 <= blk_idx < len(page["blocks"]):
        return "no such block"
    if not 0 <= line_idx < len(page["blocks"][blk_idx]["lines"]):
        return "no such line"
    if correction["original"] != page["blocks"][blk_idx]["lines"][line_idx]:
        return "original text doesn't match"
    if not corrected.strip():
        return "corrected text is empty"
    if "\n" in corrected or "\r" in corrected:
        return "corrected text has multiple lines"
    return None
