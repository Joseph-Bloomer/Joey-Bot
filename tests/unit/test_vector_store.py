"""VectorStore point-id helpers: call Qdrant correctly, wrap failures in VectorStoreError."""

from unittest.mock import MagicMock

import pytest

from app.data.vector_store import VectorStore, VectorStoreError

POINT = "12345678-1234-5678-1234-567812345678"


@pytest.fixture
def store():
    vs = VectorStore(persist_dir="unused", collection_name="memories")
    vs._client = MagicMock()  # skip lazy init: no Qdrant on disk
    return vs


def test_set_payload_by_point_id(store):
    store.set_payload_by_point_id(POINT, {"consolidated": True})
    store._client.set_payload.assert_called_once_with(
        collection_name="memories", payload={"consolidated": True}, points=[POINT])


def test_delete_by_point_id(store):
    store.delete_by_point_id(POINT)
    kwargs = store._client.delete.call_args.kwargs
    assert kwargs["collection_name"] == "memories"
    assert kwargs["points_selector"].points == [POINT]


@pytest.mark.parametrize("exc", [ValueError("no such point"), RuntimeError("locked")])
def test_failures_become_vector_store_error(store, exc):
    store._client.set_payload.side_effect = exc
    store._client.delete.side_effect = exc
    with pytest.raises(VectorStoreError):
        store.set_payload_by_point_id(POINT, {})
    with pytest.raises(VectorStoreError):
        store.delete_by_point_id(POINT)
