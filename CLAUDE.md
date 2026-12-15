# Project

mokuro is a Python CLI that runs text detection and OCR on Japanese manga, so learners can read it with selectable text and a pop-up dictionary. It writes one `.mokuro` file (JSON with text, coordinates and metadata) per volume, which is opened with the images in a separate web reader (mokuro-reader). It can also write legacy HTML, which is deprecated but still on by default.

# Code Style

Python 3.10+. CI runs `ruff check .` and `ruff format --diff .`, and both must pass.

- Formatting is ruff's: 4-space indent, 120-character lines, double quotes. Don't hand-format against it.
- Use absolute imports (`from mokuro.utils import load_json`).
- Use `pathlib.Path`, not `os.path`. Path variables start with `path_` or end with `_path` (`path_in`, `json_path`).
- Pass `encoding="utf-8"` when reading or writing text; content is Japanese. Use `load_json`/`dump_json` from `mokuro/utils.py` for JSON.
- Use f-strings.
- Log with `loguru`'s `logger`. Keep `print` for interactive CLI output in `run.py`.
- Type hints are light: used on `run()` and some parameters, with no return annotations. Match the surrounding code; don't add them to code you aren't changing.
- Keep comments and docstrings sparse: explain why, not what. Parameters of `run()` are CLI flags (via `fire`), so document each one in its docstring.
- Per-page and per-volume work respects `ignore_errors`: log and continue when set, otherwise re-raise.
- Tests use pytest with plain `assert`, fixtures and `parametrize`. Private helpers start with `_`.
- JS and CSS in `mokuro/legacy/` use 4-space indent. Legacy HTML output is deprecated, so don't add features there.
- Don't edit `comic_text_detector/`; it's a git submodule and excluded from ruff.
