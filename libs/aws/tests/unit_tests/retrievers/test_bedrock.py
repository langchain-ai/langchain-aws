# type: ignore
from typing import Any, List
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from langchain_aws.retrievers import AmazonKnowledgeBasesRetriever
from langchain_aws.retrievers.bedrock import (
    ManagedSearchConfig,
    RetrievalConfig,
    SearchFilter,
    VectorSearchConfig,
)


@pytest.fixture
def mock_client():
    return MagicMock()


@pytest.fixture
def mock_retriever_config():
    return RetrievalConfig(
        vectorSearchConfiguration=VectorSearchConfig(
            numberOfResults=5,
            filter=SearchFilter(in_={"key": "key", "value": ["value1", "value2"]}),
        ),
    )


@pytest.fixture
def mock_retriever_config_dict():
    return {
        "vectorSearchConfiguration": {
            "numberOfResults": 5,
            "filter": {"in": {"key": "key", "value": ["value1", "value2"]}},
        }
    }


@pytest.fixture
def amazon_retriever(mock_client, mock_retriever_config):
    return AmazonKnowledgeBasesRetriever(
        knowledge_base_id="test_kb_id",
        retrieval_config=mock_retriever_config,
        client=mock_client,
    )


@pytest.fixture
def amazon_retriever_no_retrieval_config(mock_client, mock_retriever_config):
    return AmazonKnowledgeBasesRetriever(
        knowledge_base_id="test_kb_id",
        client=mock_client,
    )


@pytest.fixture
def amazon_retriever_retrieval_config_dict(mock_client, mock_retriever_config_dict):
    return AmazonKnowledgeBasesRetriever(
        knowledge_base_id="test_kb_id",
        retrieval_config=mock_retriever_config_dict,
        client=mock_client,
    )


def test_retriever_invoke(amazon_retriever, mock_client):
    query = "test query"
    mock_client.retrieve.return_value = {
        "retrievalResults": [
            {"content": {"text": "result1"}, "metadata": {"key": "value1"}},
            {
                "content": {"text": "result2"},
                "metadata": {"key": "value2"},
                "score": 1,
                "location": "testLocation",
            },
            {"content": {"text": "result3"}},
        ]
    }
    documents = amazon_retriever.invoke(query, run_manager=None)

    mock_client.retrieve.assert_called_once_with(
        retrievalQuery={"text": "test query"},
        knowledgeBaseId="test_kb_id",
        retrievalConfiguration={
            "vectorSearchConfiguration": {
                "numberOfResults": 5,
                # Expecting to be called with correct "in" operator instead of "in_"
                "filter": {"in": {"key": "key", "value": ["value1", "value2"]}},
            }
        },
    )
    assert len(documents) == 3
    assert isinstance(documents[0], Document)
    assert documents[0].page_content == "result1"
    assert documents[0].metadata == {
        "score": 0,
        "source_metadata": {"key": "value1"},
        "type": "TEXT",
    }
    assert documents[1].page_content == "result2"
    assert documents[1].metadata == {
        "score": 1,
        "source_metadata": {"key": "value2"},
        "location": "testLocation",
        "type": "TEXT",
    }
    assert documents[2].page_content == "result3"
    assert documents[2].metadata == {"score": 0, "type": "TEXT"}


def test_retriever_invoke_with_score(amazon_retriever, mock_client):
    query = "test query"
    mock_client.retrieve.return_value = {
        "retrievalResults": [
            {"content": {"text": "result1"}, "metadata": {"key": "value1"}},
            {
                "content": {"text": "result2"},
                "metadata": {"key": "value2"},
                "score": 1,
                "location": "testLocation",
                "type": "TEXT",
            },
            {"content": {"text": "result3"}},
        ]
    }

    amazon_retriever.min_score_confidence = 0.6
    documents = amazon_retriever.invoke(query, run_manager=None)

    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert documents[0].page_content == "result2"
    assert documents[0].metadata == {
        "score": 1,
        "source_metadata": {"key": "value2"},
        "location": "testLocation",
        "type": "TEXT",
    }


def test_retriever_retrieval_config_dict_invoke(
    amazon_retriever_retrieval_config_dict, mock_client
):
    documents = set_return_value_and_query(
        mock_client, amazon_retriever_retrieval_config_dict
    )
    validate_query_response_no_cutoff(documents)
    mock_client.retrieve.assert_called_once_with(
        retrievalQuery={"text": "test query"},
        knowledgeBaseId="test_kb_id",
        retrievalConfiguration={
            "vectorSearchConfiguration": {
                "numberOfResults": 5,
                # Expecting to be called with correct "in" operator instead of "in_"
                "filter": {"in": {"key": "key", "value": ["value1", "value2"]}},
            }
        },
    )


def test_retriever_retrieval_config_dict_invoke_with_score(
    amazon_retriever_retrieval_config_dict, mock_client
):
    amazon_retriever_retrieval_config_dict.min_score_confidence = 0.6
    documents = set_return_value_and_query(
        mock_client, amazon_retriever_retrieval_config_dict
    )
    validate_query_response_with_cutoff(documents)


def test_retriever_no_retrieval_config_invoke(
    amazon_retriever_no_retrieval_config, mock_client
):
    documents = set_return_value_and_query(
        mock_client, amazon_retriever_no_retrieval_config
    )
    validate_query_response_no_cutoff(documents)
    mock_client.retrieve.assert_called_once_with(
        retrievalQuery={"text": "test query"},
        knowledgeBaseId="test_kb_id",
    )


def test_retriever_no_retrieval_config_invoke_with_score(
    amazon_retriever_no_retrieval_config, mock_client
):
    amazon_retriever_no_retrieval_config.min_score_confidence = 0.6
    documents = set_return_value_and_query(
        mock_client, amazon_retriever_no_retrieval_config
    )
    validate_query_response_with_cutoff(documents)


@pytest.mark.parametrize(
    "search_results,expected_documents",
    [
        (
            [
                {
                    "content": {"text": "result"},
                    "metadata": {"key": "value1"},
                    "score": 1,
                    "location": "testLocation",
                },
                {
                    "content": {"text": "result"},
                    "metadata": {"key": "value1"},
                    "score": 0.5,
                    "location": "testLocation",
                },
            ],
            [
                Document(
                    page_content="result",
                    metadata={
                        "score": 1,
                        "location": "testLocation",
                        "source_metadata": {"key": "value1"},
                        "type": "TEXT",
                    },
                ),
                Document(
                    page_content="result",
                    metadata={
                        "score": 0.5,
                        "location": "testLocation",
                        "source_metadata": {"key": "value1"},
                        "type": "TEXT",
                    },
                ),
            ],
        ),
        # text type
        (
            [
                {
                    "content": {"text": "result", "type": "TEXT"},
                    "metadata": {"key": "value1"},
                    "score": 1,
                    "location": "testLocation",
                },
                {
                    "content": {"text": "result", "type": "TEXT"},
                    "metadata": {"key": "value1"},
                    "score": 0.5,
                    "location": "testLocation",
                },
            ],
            [
                Document(
                    page_content="result",
                    metadata={
                        "score": 1,
                        "location": "testLocation",
                        "source_metadata": {"key": "value1"},
                        "type": "TEXT",
                    },
                ),
                Document(
                    page_content="result",
                    metadata={
                        "score": 0.5,
                        "location": "testLocation",
                        "source_metadata": {"key": "value1"},
                        "type": "TEXT",
                    },
                ),
            ],
        ),
        # image type
        (
            [
                {
                    "content": {"byteContent": "bytecontent", "type": "IMAGE"},
                    "metadata": {"key": "value1"},
                    "score": 1,
                    "location": "testLocation",
                },
                {
                    "content": {"byteContent": "bytecontent", "type": "IMAGE"},
                    "metadata": {"key": "value1"},
                    "score": 0.5,
                    "location": "testLocation",
                },
            ],
            [
                Document(
                    page_content="bytecontent",
                    metadata={
                        "score": 1,
                        "location": "testLocation",
                        "source_metadata": {"key": "value1"},
                        "type": "IMAGE",
                    },
                ),
                Document(
                    page_content="bytecontent",
                    metadata={
                        "score": 0.5,
                        "location": "testLocation",
                        "source_metadata": {"key": "value1"},
                        "type": "IMAGE",
                    },
                ),
            ],
        ),
        # row type
        (
            [
                {
                    "content": {
                        "row": [
                            {"columnName": "someName1", "columnValue": "someValue1"},
                            {"columnName": "someName2", "columnValue": "someValue2"},
                        ],
                        "type": "ROW",
                    },
                    "score": 1,
                    "metadata": {"key": "value1"},
                    "location": "testLocation",
                },
                {
                    "content": {
                        "row": [
                            {"columnName": "someName1", "columnValue": "someValue1"},
                            {"columnName": "someName2", "columnValue": "someValue2"},
                        ],
                        "type": "ROW",
                    },
                    "score": 0.5,
                    "metadata": {"key": "value1"},
                    "location": "testLocation",
                },
            ],
            [
                Document(
                    page_content='[{"columnName": "someName1", "columnValue": "someValue1"}, '  # noqa: E501
                    '{"columnName": "someName2", "columnValue": "someValue2"}]',
                    metadata={
                        "score": 1,
                        "location": "testLocation",
                        "source_metadata": {"key": "value1"},
                        "type": "ROW",
                    },
                ),
                Document(
                    page_content='[{"columnName": "someName1", "columnValue": "someValue1"}, '  # noqa: E501
                    '{"columnName": "someName2", "columnValue": "someValue2"}]',
                    metadata={
                        "score": 0.5,
                        "location": "testLocation",
                        "source_metadata": {"key": "value1"},
                        "type": "ROW",
                    },
                ),
            ],
        ),
        # audio type
        (
            [
                {
                    "content": {
                        "audio": {
                            "s3Uri": "s3://b/1.mp3",
                            "transcription": "spoken text",
                        },
                        "type": "AUDIO",
                    },
                    "metadata": {"key": "value1"},
                    "score": 1,
                    "location": "testLocation",
                },
            ],
            [
                Document(
                    page_content="spoken text",
                    metadata={
                        "score": 1,
                        "location": "testLocation",
                        "source_metadata": {"key": "value1"},
                        "type": "AUDIO",
                        "segment_uri": "s3://b/1.mp3",
                    },
                ),
            ],
        ),
        # video type
        (
            [
                {
                    "content": {
                        "video": {"s3Uri": "s3://b/1.mp4", "summary": "video summary"},
                        "type": "VIDEO",
                    },
                    "metadata": {"key": "value1"},
                    "score": 1,
                    "location": "testLocation",
                },
            ],
            [
                Document(
                    page_content="video summary",
                    metadata={
                        "score": 1,
                        "location": "testLocation",
                        "source_metadata": {"key": "value1"},
                        "type": "VIDEO",
                        "segment_uri": "s3://b/1.mp4",
                    },
                ),
            ],
        ),
    ],
)
def test_retriever_with_multi_modal_types_then_get_valid_documents(
    mock_client, amazon_retriever, search_results, expected_documents
):
    query = "test query"
    mock_client.retrieve.return_value = {"retrievalResults": search_results}
    documents = amazon_retriever.invoke(query, run_manager=None)
    assert documents == expected_documents


@pytest.mark.parametrize(
    "search_result_input,expected_output",
    [
        # VALID INPUTS
        # no type
        ({"content": {"text": "result"}}, "result"),
        # text type
        ({"content": {"text": "result", "type": "TEXT"}}, "result"),
        # image type
        ({"content": {"byteContent": "bytecontent", "type": "IMAGE"}}, "bytecontent"),
        # row type
        (
            {
                "content": {
                    "row": [
                        {"columnName": "someName1", "columnValue": "someValue1"},
                        {"columnName": "someName2", "columnValue": "someValue2"},
                    ],
                    "type": "ROW",
                }
            },
            '[{"columnName": "someName1", "columnValue": "someValue1"}, '
            '{"columnName": "someName2", "columnValue": "someValue2"}]',
        ),
        # audio type
        (
            {"content": {"audio": {"transcription": "spoken text"}, "type": "AUDIO"}},
            "spoken text",
        ),
        # video type
        (
            {"content": {"video": {"summary": "video summary"}, "type": "VIDEO"}},
            "video summary",
        ),
        # VALID INPUTS w/ metadata
        # no type
        ({"content": {"text": "result"}, "metadata": {"key": "value1"}}, "result"),
        # text type
        (
            {
                "content": {"text": "result", "type": "TEXT"},
                "metadata": {"key": "value1"},
            },
            "result",
        ),
        # image type
        (
            {
                "content": {"byteContent": "bytecontent", "type": "IMAGE"},
                "metadata": {"key": "value1"},
            },
            "bytecontent",
        ),
        # row type
        (
            {
                "content": {
                    "row": [
                        {"columnName": "someName1", "columnValue": "someValue1"},
                        {"columnName": "someName2", "columnValue": "someValue2"},
                    ],
                    "metadata": {"key": "value1"},
                    "type": "ROW",
                }
            },
            '[{"columnName": "someName1", "columnValue": "someValue1"}, '
            '{"columnName": "someName2", "columnValue": "someValue2"}]',
        ),
        # invalid type
        ({"content": {"invalid": "invalid", "type": "INVALID"}}, None),
        # EMPTY VALUES
        # no type
        ({"content": {"text": ""}}, ""),
        # text type
        ({"content": {"text": "", "type": "TEXT"}}, ""),
        # image type
        ({"content": {"byteContent": "", "type": "IMAGE"}}, ""),
        # row type
        ({"content": {"row": [], "type": "ROW"}}, "[]"),
        # NONE VALUES
        ({"content": {"text": None}}, None),
        # text type
        ({"content": {"text": None, "type": "TEXT"}}, None),
        # image type
        ({"content": {"byteContent": None, "type": "IMAGE"}}, None),
        # row type
        ({"content": {"row": None, "type": "ROW"}}, "[]"),
        # audio type, no transcription
        ({"content": {"audio": {"s3Uri": "s3://b/1.mp3"}, "type": "AUDIO"}}, None),
        ({"content": {"audio": None, "type": "AUDIO"}}, None),
        # video type, no summary
        ({"content": {"video": {"s3Uri": "s3://b/1.mp4"}, "type": "VIDEO"}}, None),
        ({"content": {"video": None, "type": "VIDEO"}}, None),
        # WRONG CONTENT
        # text
        ({"content": {"text": "result", "type": "IMAGE"}}, None),
        ({"content": {"text": "result", "type": "ROW"}}, "[]"),
        # byteContent
        ({"content": {"byteContent": "result"}}, None),
        ({"content": {"byteContent": "result", "type": "TEXT"}}, None),
        ({"content": {"byteContent": "result", "type": "ROW"}}, "[]"),
        # row
        (
            {
                "content": {
                    "row": [
                        {"columnName": "someName1", "columnValue": "someValue1"},
                        {"columnName": "someName2", "columnValue": "someValue2"},
                    ]
                }
            },
            None,
        ),
        (
            {
                "content": {
                    "row": [
                        {"columnName": "someName1", "columnValue": "someValue1"},
                        {"columnName": "someName2", "columnValue": "someValue2"},
                    ],
                    "type": "TEXT",
                }
            },
            None,
        ),
        (
            {
                "content": {
                    "row": [
                        {"columnName": "someName1", "columnValue": "someValue1"},
                        {"columnName": "someName2", "columnValue": "someValue2"},
                    ],
                    "type": "IMAGE",
                }
            },
            None,
        ),
    ],
)
def test_when_get_content_from_result_then_get_expected_content(
    search_result_input, expected_output
):
    assert (
        AmazonKnowledgeBasesRetriever._get_content_from_result(search_result_input)
        == expected_output
    )


@pytest.mark.parametrize(
    "search_result_input",
    [
        # empty content
        ({"content": {}}),
        # None content
        ({"content": None}),
        # empty dict
        ({}),
        # None search result
        None,
    ],
)
def test_when_get_content_from_result_with_invalid_content_then_raise_error(
    search_result_input,
):
    with pytest.raises(ValueError):
        AmazonKnowledgeBasesRetriever._get_content_from_result(search_result_input)


def set_return_value_and_query(
    client: Any, retriever: AmazonKnowledgeBasesRetriever
) -> List[Document]:
    query = "test query"
    client.retrieve.return_value = {
        "retrievalResults": [
            {"content": {"text": "result1"}, "metadata": {"key": "value1"}},
            {
                "content": {"text": "result2"},
                "metadata": {"key": "value2"},
                "score": 1,
                "location": "testLocation",
            },
            {"content": {"text": "result3"}},
        ]
    }
    return retriever.invoke(query, run_manager=None)


def validate_query_response_no_cutoff(documents: List[Document]):
    assert len(documents) == 3
    assert isinstance(documents[0], Document)
    assert documents[0].page_content == "result1"
    assert documents[0].metadata == {
        "score": 0,
        "source_metadata": {"key": "value1"},
        "type": "TEXT",
    }
    assert documents[1].page_content == "result2"
    assert documents[1].metadata == {
        "score": 1,
        "source_metadata": {"key": "value2"},
        "location": "testLocation",
        "type": "TEXT",
    }
    assert documents[2].page_content == "result3"
    assert documents[2].metadata == {"score": 0, "type": "TEXT"}


def validate_query_response_with_cutoff(documents: List[Document]):
    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert documents[0].page_content == "result2"
    assert documents[0].metadata == {
        "score": 1,
        "source_metadata": {"key": "value2"},
        "location": "testLocation",
        "type": "TEXT",
    }


def test_guardrail_config(mock_client):
    retriever = AmazonKnowledgeBasesRetriever(
        knowledge_base_id="test_kb_id",
        client=mock_client,
        guardrail_config={
            "guardrailId": "test-guardrail-id",
            "guardrailVersion": "test-guardrail-version",
        },
    )

    mock_client.retrieve.return_value = {
        "retrievalResults": [
            {"content": {"text": "result1"}, "metadata": {"key": "value1"}},
        ]
    }

    retriever.invoke("test query")

    mock_client.retrieve.assert_called_once_with(
        retrievalQuery={"text": "test query"},
        knowledgeBaseId="test_kb_id",
        guardrailConfiguration={
            "guardrailId": "test-guardrail-id",
            "guardrailVersion": "test-guardrail-version",
        },
    )


def test_guardrail_config_validation(mock_client):
    retriever = AmazonKnowledgeBasesRetriever(
        knowledge_base_id="test_kb_id",
        client=mock_client,
        guardrail_config={
            "guardrailVersion": "test-guardrail-version",
        },
    )

    with pytest.raises(TypeError) as excinfo:
        retriever.invoke("test query")

    assert (
        "Guardrail configuration must be a dictionary with both 'guardrailId'"
        in str(excinfo.value)
    )


def test_guardrail_config_with_retrieval_config(mock_client, mock_retriever_config):
    retriever = AmazonKnowledgeBasesRetriever(
        knowledge_base_id="test_kb_id",
        client=mock_client,
        guardrail_config={
            "guardrailId": "test-guardrail-id",
            "guardrailVersion": "test-guardrail-version",
        },
        retrieval_config=mock_retriever_config,
    )

    mock_client.retrieve.return_value = {
        "retrievalResults": [
            {"content": {"text": "result1"}, "metadata": {"key": "value1"}},
        ]
    }

    retriever.invoke("test query")

    mock_client.retrieve.assert_called_once_with(
        retrievalQuery={"text": "test query"},
        knowledgeBaseId="test_kb_id",
        guardrailConfiguration={
            "guardrailId": "test-guardrail-id",
            "guardrailVersion": "test-guardrail-version",
        },
        retrievalConfiguration={
            "vectorSearchConfiguration": {
                "numberOfResults": 5,
                "filter": {"in": {"key": "key", "value": ["value1", "value2"]}},
            }
        },
    )


@pytest.fixture
def mock_managed_retriever_config():
    return RetrievalConfig(
        managedSearchConfiguration=ManagedSearchConfig(
            numberOfResults=5,
            filter=SearchFilter(equals={"key": "category", "value": "finance"}),
        ),
    )


@pytest.fixture
def amazon_retriever_managed(mock_client, mock_managed_retriever_config):
    return AmazonKnowledgeBasesRetriever(
        knowledge_base_id="test_managed_kb_id",
        retrieval_config=mock_managed_retriever_config,
        client=mock_client,
    )


def test_retriever_managed_kb_invoke(amazon_retriever_managed, mock_client):
    """Test retrieval with managedSearchConfiguration for managed KBs."""
    query = "test query"
    mock_client.retrieve.return_value = {
        "retrievalResults": [
            {"content": {"text": "managed result1"}, "metadata": {"key": "value1"}},
            {
                "content": {"text": "managed result2"},
                "metadata": {"key": "value2"},
                "score": 0.95,
                "location": "s3://bucket/doc.pdf",
            },
        ]
    }
    documents = amazon_retriever_managed.invoke(query, run_manager=None)

    mock_client.retrieve.assert_called_once_with(
        retrievalQuery={"text": "test query"},
        knowledgeBaseId="test_managed_kb_id",
        retrievalConfiguration={
            "managedSearchConfiguration": {
                "numberOfResults": 5,
                "filter": {"equals": {"key": "category", "value": "finance"}},
            }
        },
    )
    assert len(documents) == 2
    assert documents[0].page_content == "managed result1"
    assert documents[1].page_content == "managed result2"
    assert documents[1].metadata["score"] == 0.95


def test_retriever_managed_kb_dict_config(mock_client):
    """Test managed KB retrieval using dict-based config."""
    retriever = AmazonKnowledgeBasesRetriever(
        knowledge_base_id="test_managed_kb_id",
        retrieval_config={
            "managedSearchConfiguration": {
                "numberOfResults": 10,
                "rerankingModelType": "MANAGED",
            }
        },
        client=mock_client,
    )

    mock_client.retrieve.return_value = {
        "retrievalResults": [
            {"content": {"text": "result1"}, "score": 0.9},
        ]
    }

    retriever.invoke("test query")

    mock_client.retrieve.assert_called_once_with(
        retrievalQuery={"text": "test query"},
        knowledgeBaseId="test_managed_kb_id",
        retrievalConfiguration={
            "managedSearchConfiguration": {
                "numberOfResults": 10,
                "rerankingModelType": "MANAGED",
            }
        },
    )


def test_retriever_managed_kb_with_reranking(mock_client):
    """Test managed KB retrieval with reranking configuration."""
    retriever = AmazonKnowledgeBasesRetriever(
        knowledge_base_id="test_managed_kb_id",
        retrieval_config={
            "managedSearchConfiguration": {
                "numberOfResults": 5,
                "rerankingConfiguration": {
                    "type": "BEDROCK_RERANKING_MODEL",
                },
            }
        },
        client=mock_client,
    )

    mock_client.retrieve.return_value = {
        "retrievalResults": [
            {"content": {"text": "reranked result"}, "score": 0.98},
        ]
    }

    documents = retriever.invoke("test query")

    mock_client.retrieve.assert_called_once_with(
        retrievalQuery={"text": "test query"},
        knowledgeBaseId="test_managed_kb_id",
        retrievalConfiguration={
            "managedSearchConfiguration": {
                "numberOfResults": 5,
                "rerankingConfiguration": {
                    "type": "BEDROCK_RERANKING_MODEL",
                },
            }
        },
    )
    assert len(documents) == 1
    assert documents[0].page_content == "reranked result"


def test_retriever_managed_kb_with_score_filter(mock_client):
    """Test managed KB retrieval with min_score_confidence filtering."""
    retriever = AmazonKnowledgeBasesRetriever(
        knowledge_base_id="test_managed_kb_id",
        retrieval_config={"managedSearchConfiguration": {"numberOfResults": 5}},
        min_score_confidence=0.8,
        client=mock_client,
    )

    mock_client.retrieve.return_value = {
        "retrievalResults": [
            {"content": {"text": "high score"}, "score": 0.95},
            {"content": {"text": "low score"}, "score": 0.5},
        ]
    }

    documents = retriever.invoke("test query")

    assert len(documents) == 1
    assert documents[0].page_content == "high score"


@patch("langchain_aws.retrievers.bedrock.create_aws_client")
def test_user_agent_extra_in_config(mock_create_client):
    """Test that user_agent_extra is properly set in the Config when creating client."""
    mock_client = MagicMock()
    mock_create_client.return_value = mock_client

    AmazonKnowledgeBasesRetriever(
        knowledge_base_id="test_kb_id",
    )

    # Verify create_aws_client was called
    mock_create_client.assert_called_once()
    call_args = mock_create_client.call_args

    # Check that config parameter contains user_agent_extra
    config = call_args.kwargs["config"]
    assert hasattr(config, "user_agent_extra")
    assert config.user_agent_extra.startswith("langchain/")


@patch("langchain_aws.retrievers.bedrock.create_aws_client")
def test_custom_config_preserves_user_agent_extra(mock_create_client):
    """Test that custom config doesn't override user_agent_extra."""
    from botocore.client import Config

    mock_client = MagicMock()
    mock_create_client.return_value = mock_client

    custom_config = Config(region_name="us-west-2")

    AmazonKnowledgeBasesRetriever(
        knowledge_base_id="test_kb_id",
        config=custom_config,
    )

    # Verify create_aws_client was called with the custom config
    mock_create_client.assert_called_once()
    call_args = mock_create_client.call_args

    # The custom config should be passed through
    assert call_args.kwargs["config"] == custom_config


@patch("langchain_aws.retrievers.bedrock.create_aws_client")
def test_agentic_retrieve_helper(mock_create_client):
    """Test agentic_retrieve() standalone helper returns results."""
    from langchain_aws.retrievers.bedrock import agentic_retrieve

    mock_client = MagicMock()
    mock_create_client.return_value = mock_client
    mock_client.agentic_retrieve_stream.return_value = {
        "stream": [
            {
                "result": {
                    "results": [{"content": {"text": "agentic result"}, "score": 0.9}]
                }
            }
        ]
    }

    result = agentic_retrieve(
        knowledge_base_id="test-kb",
        query="test query",
        region_name="us-west-2",
    )

    assert "results" in result
    assert len(result["results"]) == 1
    assert result["results"][0]["content"]["text"] == "agentic result"
    mock_client.agentic_retrieve_stream.assert_called_once()
