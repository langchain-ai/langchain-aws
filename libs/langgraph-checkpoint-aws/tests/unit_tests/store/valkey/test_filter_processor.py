"""Unit tests for ValkeyStore filter comparison operators."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

pytest.importorskip("valkey")
pytest.importorskip("meteorjson")
fakeredis = pytest.importorskip("fakeredis")

from langgraph.store.memory import InMemoryStore  # noqa: E402

from langgraph_checkpoint_aws.store.valkey import (  # noqa: E402
    AsyncValkeyStore,
    ValkeyStore,
)
from langgraph_checkpoint_aws.store.valkey.document_utils import (  # noqa: E402
    FilterProcessor,
)
from langgraph_checkpoint_aws.store.valkey.search.adapters import (  # noqa: E402
    DocumentAdapter,
)

ITEMS = [
    ("a", {"score": 1, "color": "red"}),
    ("b", {"score": 5, "color": "red"}),
    ("c", {"score": 3, "color": "blue"}),
]

FILTERS = [
    {"color": "red"},
    {"score": {"$eq": 3}},
    {"score": {"$ne": 1}},
    {"score": {"$gt": 2}},
    {"score": {"$gte": 3}},
    {"score": {"$lt": 3}},
    {"score": {"$lte": 3}},
    {"score": {"$gt": 1, "$lte": 3}},
    {"score": {"$gte": 3.0}, "color": "red"},
]


def _reference_keys(filter_dict: dict[str, Any]) -> list[str]:
    """Return InMemoryStore matching keys for a filter."""
    reference = InMemoryStore()
    for key, value in ITEMS:
        reference.put(("docs",), key, value)
    return sorted(item.key for item in reference.search(("docs",), filter=filter_dict))


@pytest.mark.parametrize("filter_dict", FILTERS)
def test_filter_processor_matches_in_memory_store(
    filter_dict: dict[str, Any],
) -> None:
    """FilterProcessor comparison operators match InMemoryStore semantics."""
    matched = [
        key for key, value in ITEMS if FilterProcessor.apply_filters(value, filter_dict)
    ]
    assert matched == _reference_keys(filter_dict)


@pytest.mark.parametrize(
    ("filter_dict", "expected"),
    [
        ({"color": "red"}, ["a", "b"]),
        ({"score": {"$gt": 2}}, ["b", "c"]),
        ({"score": {"$ne": 1}}, ["b", "c"]),
        ({"score": {"$gte": 3.0}, "color": "red"}, ["b"]),
    ],
)
def test_valkey_store_search_comparison_operators(
    filter_dict: dict[str, Any], expected: list[str]
) -> None:
    """Sync ValkeyStore.search honors comparison operators with fakeredis."""
    store = ValkeyStore(fakeredis.FakeRedis())
    for key, value in ITEMS:
        store.put(("docs",), key, value)

    keys = sorted(item.key for item in store.search(("docs",), filter=filter_dict))
    assert keys == expected
    assert keys == _reference_keys(filter_dict)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filter_dict", "expected"),
    [
        ({"color": "red"}, ["a", "b"]),
        ({"score": {"$gt": 2}}, ["b", "c"]),
        ({"score": {"$ne": 1}}, ["b", "c"]),
        ({"score": {"$gte": 3.0}, "color": "red"}, ["b"]),
    ],
)
async def test_async_valkey_store_asearch_comparison_operators(
    filter_dict: dict[str, Any], expected: list[str]
) -> None:
    """AsyncValkeyStore.asearch honors comparison operators with fakeredis."""
    store = AsyncValkeyStore(fakeredis.FakeRedis())
    for key, value in ITEMS:
        await store.aput(("docs",), key, value)

    keys = sorted(
        item.key for item in await store.asearch(("docs",), filter=filter_dict)
    )
    assert keys == expected
    assert keys == _reference_keys(filter_dict)


def test_vector_search_doc_post_filter_applies_comparison_operators() -> None:
    """Vector search result post-filtering honors comparison operators."""
    store = Mock()
    store._build_key.return_value = "langgraph:docs:a"
    doc_data = {
        "value": '{"score": 1, "color": "red"}',
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
    }
    client_adapter = Mock()
    client_adapter.get_document.return_value = doc_data
    doc = SimpleNamespace(id="langgraph:docs/a", score="0.9")

    item = DocumentAdapter.parse_vector_search_doc_sync(
        doc, client_adapter, store, apply_filters={"score": {"$gt": 2}}
    )
    assert item is None

    matched = DocumentAdapter.parse_vector_search_doc_sync(
        doc, client_adapter, store, apply_filters={"score": {"$lt": 2}}
    )
    assert matched is not None
    assert matched.key == "a"


@pytest.mark.asyncio
async def test_async_vector_search_doc_post_filter_comparison_operators() -> None:
    """Async vector search result post-filter honors comparison operators."""
    store = Mock()
    store._build_key.return_value = "langgraph:docs:a"
    doc_data = {
        "value": '{"score": 1, "color": "red"}',
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
    }
    client_adapter = Mock()
    client_adapter.get_document = AsyncMock(return_value=doc_data)
    doc = SimpleNamespace(id="langgraph:docs/a", score="0.9")

    item = await DocumentAdapter.parse_vector_search_doc_async(
        doc, client_adapter, store, apply_filters={"score": {"$gt": 2}}
    )
    assert item is None

    matched = await DocumentAdapter.parse_vector_search_doc_async(
        doc, client_adapter, store, apply_filters={"score": {"$lte": 1}}
    )
    assert matched is not None
    assert matched.key == "a"
