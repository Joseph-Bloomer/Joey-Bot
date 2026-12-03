"""Time helpers."""

from datetime import UTC, datetime


def utcnow_naive() -> datetime:
    """Current UTC time as a naive datetime.

    Drop-in replacement for the deprecated ``datetime.utcnow()``: same value, same
    naive type, so it compares and serialises exactly like the timestamps already
    stored in SQLite and Qdrant.
    """
    return datetime.now(UTC).replace(tzinfo=None)
