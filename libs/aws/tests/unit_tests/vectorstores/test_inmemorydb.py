import struct
from unittest.mock import Mock, patch

import pytest

from langchain_aws.vectorstores.inmemorydb.base import InMemoryVectorStore


@pytest.mark.parametrize(
    ("distance_threshold", "uses_range_query"),
    [(0.0, True), (0.5, True), (None, False)],
)
def test_prepare_query_selects_query_type_by_distance_threshold(
    distance_threshold: float | None, uses_range_query: bool
) -> None:
    store = object.__new__(InMemoryVectorStore)
    store._schema = Mock(
        content_key="content",
        metadata_keys=[],
        vector_dtype="float32",
    )
    range_query = Mock()
    vector_query = Mock()

    with (
        patch(
            "langchain_aws.vectorstores.inmemorydb.base._array_to_buffer",
            return_value=b"encoded-query",
        ),
        patch.object(store, "_prepare_range_query", return_value=range_query) as range,
        patch.object(store, "_prepare_vector_query", return_value=vector_query) as knn,
    ):
        query, params = store._prepare_query(
            [0.1, 0.2],
            k=3,
            distance_threshold=distance_threshold,
            with_metadata=False,
        )

    expected_params: dict[str, bytes | float] = {"vector": b"encoded-query"}
    if uses_range_query:
        assert distance_threshold is not None
        expected_params["distance_threshold"] = distance_threshold
        assert query is range_query
        range.assert_called_once_with(3, filter=None, return_fields=["content"])
        knn.assert_not_called()
    else:
        assert query is vector_query
        range.assert_not_called()
        knn.assert_called_once_with(3, filter=None, return_fields=["content"])
    assert params == expected_params


@pytest.fixture
def store_for_writes() -> InMemoryVectorStore:
    store = object.__new__(InMemoryVectorStore)
    store.client = Mock()
    store.key_prefix = "doc"
    store._embeddings = Mock()
    store._schema = Mock(
        content_key="content", content_vector_key="vector", vector_dtype="float32"
    )
    return store


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("with_metadata", [False, True])
async def test_add_texts_from_generator(
    store_for_writes: InMemoryVectorStore, use_async: bool, with_metadata: bool
) -> None:
    store = store_for_writes
    texts = ["first", "second"]
    metadata = [{"page": 1}, {"page": 2}] if with_metadata else None
    ids = ["a", "b"]
    source = (text for text in texts)
    with (
        patch.object(store, "_create_index_if_not_exist"),
        patch.object(
            store._embeddings, "embed_documents", return_value=[[1.0], [2.0]]
        ) as embed,
    ):
        if use_async:
            keys = await store.aadd_texts(source, metadatas=metadata, ids=ids)
        else:
            keys = store.add_texts(source, metadatas=metadata, ids=ids)

    embed.assert_called_once_with(texts)
    assert keys == ["doc:a", "doc:b"]
    writes = store.client.pipeline.return_value.hset.call_args_list
    assert len(writes) == len(texts)
    for i, write in enumerate(writes):
        assert write.args == (keys[i],)
        assert write.kwargs["mapping"] == {
            "content": texts[i],
            "vector": struct.pack("f", i + 1),
            **(metadata[i] if metadata else {}),
        }


def test_add_texts_rejects_mismatched_generator_metadata(
    store_for_writes: InMemoryVectorStore,
) -> None:
    with pytest.raises(ValueError, match="Number of metadatas must match"):
        store_for_writes.add_texts(iter(["first", "second"]), metadatas=[{"page": 1}])
