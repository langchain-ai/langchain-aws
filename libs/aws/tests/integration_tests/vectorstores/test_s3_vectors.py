import os
import uuid

import pytest
from langchain_core.documents import Document

from langchain_aws.embeddings import BedrockEmbeddings
from langchain_aws.vectorstores.s3_vectors import AmazonS3Vectors

vector_bucket_name = os.getenv("INTEGRATION_TEST_S3_VECTORS_VECTOR_BUCKET_NAME", "")


@pytest.mark.skipif(not vector_bucket_name, reason="S3 vector bucket name not set")
def test_amazon_s3_vectors_from_texts() -> None:
    embedding = BedrockEmbeddings()
    vector_store = AmazonS3Vectors.from_texts(
        ["hello", "developer", "wife"],
        vector_bucket_name=vector_bucket_name,
        index_name=uuid.uuid4().hex,
        embedding=embedding,
    )
    try:
        result = vector_store.similarity_search("hey")
        assert len(result) == 3
    finally:
        vector_store.delete()


@pytest.mark.skipif(not vector_bucket_name, reason="S3 vector bucket name not set")
def test_amazon_s3_vectors_documents() -> None:
    embedding = BedrockEmbeddings()
    vector_store = AmazonS3Vectors(
        vector_bucket_name=vector_bucket_name,
        index_name=uuid.uuid4().hex,
        embedding=embedding,
    )
    try:
        vector_store.add_documents(
            [
                Document("Star Wars", id="key1", metadata={"genre": "scifi"}),
                Document("Jurassic Park", id="key2", metadata={"genre": "scifi"}),
                Document("Finding Nemo", id="key3", metadata={"genre": "family"}),
            ]
        )
        result_get_by_ids = vector_store.get_by_ids(["key1", "key2"])
        assert result_get_by_ids == [
            Document("Star Wars", id="key1", metadata={"genre": "scifi"}),
            Document("Jurassic Park", id="key2", metadata={"genre": "scifi"}),
        ]

        result_search = vector_store.similarity_search_with_score(
            "adventures in space", filter={"genre": {"$eq": "family"}}
        )
        assert len(result_search) == 1
        assert result_search[0][0] == Document(
            "Finding Nemo", id="key3", metadata={"genre": "family"}
        )
    finally:
        vector_store.delete()


@pytest.mark.skipif(not vector_bucket_name, reason="S3 vector bucket name not set")
def test_amazon_s3_vectors_hybrid_and_full_text_search() -> None:
    vector_store = AmazonS3Vectors.from_texts(
        [
            "Reset the controller after error code E1234.",
            "Let the device cool down before use.",
            "Firmware updates improve battery life.",
        ],
        vector_bucket_name=vector_bucket_name,
        index_name=uuid.uuid4().hex,
        embedding=BedrockEmbeddings(),
        non_filterable_metadata_keys=["_page_content"],
        text_search_configurations=[{"metadataKey": "_page_content", "language": "en"}],
    )
    try:
        full_text = vector_store.full_text_search_with_score("E1234")
        assert len(full_text) == 1
        assert "E1234" in full_text[0][0].page_content
        assert full_text[0][1] > 0

        hybrid = vector_store.hybrid_search_with_score("how to fix error E1234", k=3)
        assert "E1234" in hybrid[0][0].page_content
        assert hybrid[0][1] >= hybrid[-1][1]

        retriever = vector_store.as_retriever(search_type="hybrid")
        assert "E1234" in retriever.invoke("error E1234")[0].page_content
    finally:
        vector_store.delete()
