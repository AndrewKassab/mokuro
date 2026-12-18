import pytest

import mokuro.run
from mokuro.run import run

MODEL = "test-model"


class FakeGenerator:
    """Stands in for MokuroGenerator. Keeps the arguments it was created with and does no OCR."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def process_volume(self, volume, **kwargs):
        pass


class FakeCorrector:
    """Stands in for OpenAICorrector, so no OpenAI client is created."""

    def __init__(self, model):
        self.model = model


class MissingOpenAICorrector:
    """Fails like OpenAICorrector does when the openai package isn't installed."""

    def __init__(self, model):
        raise ImportError("No module named 'openai'")


@pytest.fixture
def generators(monkeypatch):
    """Every generator run() creates. Empty if it stopped before processing."""
    created = []

    def create(**kwargs):
        created.append(FakeGenerator(**kwargs))
        return created[-1]

    monkeypatch.setattr(mokuro.run, "MokuroGenerator", create)
    return created


@pytest.fixture
def volume_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(mokuro.run, "OpenAICorrector", FakeCorrector)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    path = tmp_path / "vol1"
    path.mkdir()
    (path / "1.jpg").touch()
    return path


def _run(volume_dir, **kwargs):
    run(str(volume_dir), disable_confirmation=True, legacy_html=False, **kwargs)


def test_validate_ocr_passes_corrector_with_chosen_model(volume_dir, generators):
    _run(volume_dir, validate_ocr=True, validation_model=MODEL)

    (generator,) = generators
    assert generator.kwargs["corrector"].model == MODEL


def test_without_validate_ocr_there_is_no_corrector(volume_dir, generators):
    _run(volume_dir)

    (generator,) = generators
    assert generator.kwargs["corrector"] is None


@pytest.mark.parametrize(
    "run_kwargs,has_api_key,corrector_cls",
    [
        pytest.param({"disable_ocr": True}, True, FakeCorrector, id="with_disable_ocr"),
        pytest.param({}, False, FakeCorrector, id="no_api_key"),
        pytest.param({}, True, MissingOpenAICorrector, id="no_openai_package"),
    ],
)
def test_validate_ocr_setup_problem_stops_before_processing(
    volume_dir, generators, monkeypatch, run_kwargs, has_api_key, corrector_cls
):
    if not has_api_key:
        monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setattr(mokuro.run, "OpenAICorrector", corrector_cls)

    _run(volume_dir, validate_ocr=True, **run_kwargs)

    assert generators == []
