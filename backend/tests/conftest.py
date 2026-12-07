import pytest

from reviewer import model


@pytest.fixture(autouse=True)
def clean_model_state():
    model.USAGE.reset()
    model.FAKE_QUEUE.clear()
    model.FAKE_CALLS.clear()
    yield
