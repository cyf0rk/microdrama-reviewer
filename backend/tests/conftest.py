import pytest

from reviewer import model


@pytest.fixture(autouse=True)
def clean_model_state():
    model.USAGE.reset()
    model.FAKE_QUEUE.clear()
    model.FAKE_CALLS.clear()
    yield


@pytest.fixture(autouse=True)
def isolated_ledger(tmp_path, monkeypatch):
    # no test may touch the real spend ledger
    from reviewer import budget

    monkeypatch.setattr(budget, "LEDGER", tmp_path / "ledger" / "spend.json")
    monkeypatch.setattr(budget, "GEMINI_LEDGER", tmp_path / "ledger" / "spend_gemini.json")
    monkeypatch.delenv("MAX_SPEND_USD", raising=False)
    monkeypatch.delenv("MAX_GEMINI_USD", raising=False)
