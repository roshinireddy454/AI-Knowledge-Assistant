import pytest

from app.core.rate_limit import limiter


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    """The rate limiter's counters live on one process-wide Limiter instance,
    shared by every test in this session (not reset by creating a new
    TestClient). Without this, requests from earlier tests would count
    toward later tests' limits and eventually cause flaky 429s."""
    limiter.reset()
    yield
