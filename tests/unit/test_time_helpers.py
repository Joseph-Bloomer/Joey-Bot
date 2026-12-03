"""utcnow_naive must behave exactly like the deprecated datetime.utcnow()."""

import warnings
from datetime import datetime, timedelta

from utils.time_helpers import utcnow_naive


def _legacy_utcnow():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return datetime.utcnow()  # noqa: DTZ003 - reference value for the comparison


def test_returns_naive_datetime():
    assert utcnow_naive().tzinfo is None


def test_matches_legacy_utcnow():
    before = _legacy_utcnow()
    value = utcnow_naive()
    after = _legacy_utcnow()
    assert before <= value <= after
    assert after - before < timedelta(seconds=1)


def test_comparable_with_stored_naive_values():
    # Stored timestamps are naive; comparing aware vs naive would raise TypeError.
    stored = _legacy_utcnow() - timedelta(days=1)
    assert utcnow_naive() > stored
    assert datetime.fromisoformat(utcnow_naive().isoformat()).tzinfo is None
