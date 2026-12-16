import json
from typing import Any, Dict, List, Literal, Optional, Union

import langchain_core
from botocore.client import Config
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.utils import secret_from_env
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from typing_extensions import Annotated

from langchain_aws.utils import create_aws_client

FilterValue = Union[Dict[str, Any], List[Any], int, float, str, bool, None]
Filter = Dict[str, FilterValue]


class SearchFilter(BaseModel):
    """Filter configuration for retrieval."""

    andAll: Optional[List["SearchFilter"]] = None
    orAll: Optional[List["SearchFilter"]] = None
    equals: Optional[Filter] = None
    greaterThan: Optional[Filter] = None
    greaterThanOrEquals: Optional[Filter] = None
    in_: Optional[Filter] = Field(None, alias="in")
    lessThan: Optional[Filter] = None
    lessThanOrEquals: Optional[Filter] = None
    listContains: Optional[Filter] = None
    notEquals: Optional[Filter] = None
    notIn: Optional[Filter] = Field(None, alias="notIn")
    startsWith: Optional[Filter] = None
    stringContains: Optional[Filter] = None

    model_config = ConfigDict(
        populate_by_name=True,
    )


class VectorSearchConfig(BaseModel, extra="allow"):  # type: ignore[call-arg]
    """Configuration for vector search (legacy VECTOR-type knowledge bases)."""

    numberOfResults: int = 4
    filter: Optional[SearchFilter] = None
    overrideSearchType: Optional[Literal["HYBRID", "SEMANTIC"]] = None


class ManagedSearchConfig(BaseModel, extra="allow"):  # type: ignore[call-arg]
    """Configuration for managed search (MANAGED-type knowledge bases).

    Managed knowledge bases handle embedding and vector storage automatically.
    Use this configuration when querying a knowledge base created with
    type=MANAGED.
    """

    numberOfResults: int = 4
    filter: Optional[SearchFilter] = None
    rerankingModelType: Optional[Literal["CUSTOM", "MANAGED", "NONE"]] = None
    rerankingConfiguration: Optional[Dict[str, Any]] = None


class RetrievalConfig(BaseModel, extra="allow"):  # type: ignore[call-arg]
    """Configuration for retrieval.

    Provide either managedSearchConfiguration (for MANAGED-type KBs) or
    vectorSearchConfiguration (for VECTOR-type KBs), but not both.
    """

    vectorSearchConfiguration: Optional[VectorSearchConfig] = None
    managedSearchConfiguration: Optional[ManagedSearchConfig] = None
    nextToken: Optional[str] = None


class AmazonKnowledgeBasesRetriever(BaseRetriever):
    """`Amazon Bedrock Knowledge Bases` retrieval.

    See https://aws.amazon.com/bedrock/knowledge-bases for more info.

    Attributes:
        knowledge_base_id: Knowledge Base ID.
        region_name: The aws region e.g., `'us-west-2'`.
            Fallback to `AWS_REGION`/`AWS_DEFAULT_REGION` env variable or region
            specified in `~/.aws/config`.
        credentials_profile_name: The name of the profile in the `~/.aws/credentials`
            or `~/.aws/config` files, which has either access keys or role information
            specified. If not specified, the default credential profile or, if on an
            EC2 instance, credentials from IMDS will be used.
        aws_access_key_id: AWS access key id. If provided, ``aws_secret_access_key``
            must also be provided. If not specified, the default credential profile or,
            if on an EC2 instance, credentials from IMDS will be used. See:
            https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html
            If not provided, will be read from `AWS_ACCESS_KEY_ID` environment
            variable.
        aws_secret_access_key: AWS `secret_access_key`. If provided,
            ``aws_access_key_id`` must also be provided. If not specified, the default
            credential profile or, if on an EC2 instance, credentials from IMDS will be
            used.
            See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html
            If not provided, will be read from `AWS_SECRET_ACCESS_KEY` environment
            variable.
        aws_session_token: AWS session token. If provided, `aws_access_key_id` and
            `aws_secret_access_key` must also be provided. Not required unless using
            temporary credentials.
            See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html
            If not provided, will be read from `AWS_SESSION_TOKEN` environment
            variable.
        endpoint_url: Needed if you don't want to default to `'us-east-1'` endpoint.
        config: An optional `botocore.config.Config` instance to pass to the client.
        client: boto3 client for bedrock agent runtime.
        guardrail_config: Configuration information for a guardrail that you want
            to use in the request.
        retrieval_config: Optional configuration for retrieval specified as a
            Python object (RetrievalConfig) or as a dictionary.
        min_score_confidence: Minimum score confidence threshold for filtering results
            (0.0 to 1.0).

    Example:
        .. code-block:: python

            from langchain_aws.retrievers import AmazonKnowledgeBasesRetriever

            # For managed knowledge bases (recommended for new KBs):
            retriever = AmazonKnowledgeBasesRetriever(
                knowledge_base_id="<knowledge-base-id>",
                retrieval_config={
                    "managedSearchConfiguration": {
                        "numberOfResults": 4
                    }
                },
            )

            # For legacy vector-type knowledge bases:
            retriever = AmazonKnowledgeBasesRetriever(
                knowledge_base_id="<knowledge-base-id>",
                retrieval_config={
                    "vectorSearchConfiguration": {
                        "numberOfResults": 4
                    }
                },
            )

    """

    knowledge_base_id: str
    region_name: Optional[str] = None
    credentials_profile_name: Optional[str] = None
    aws_access_key_id: Optional[SecretStr] = Field(
        default_factory=secret_from_env("AWS_ACCESS_KEY_ID", default=None)
    )
    aws_secret_access_key: Optional[SecretStr] = Field(
        default_factory=secret_from_env("AWS_SECRET_ACCESS_KEY", default=None)
    )
    aws_session_token: Optional[SecretStr] = Field(
        default_factory=secret_from_env("AWS_SESSION_TOKEN", default=None)
    )
    endpoint_url: Optional[str] = None
    config: Any = None
    client: Any = None
    guardrail_config: Optional[Dict[str, Any]] = Field(default=None, alias="guardrails")
    retrieval_config: Optional[Union[RetrievalConfig, Dict[str, Any]]] = None
    min_score_confidence: Annotated[
        Optional[float], Field(ge=0.0, le=1.0, default=None)
    ]

    @model_validator(mode="before")
    @classmethod
    def create_client(cls, values: Dict[str, Any]) -> Any:
        if "guardrail_config" in values and "guardrails" not in values:
            values["guardrails"] = values.pop("guardrail_config")
        if values.get("client") is None:
            values["client"] = create_aws_client(
                region_name=values.get("region_name"),
                credentials_profile_name=values.get("credentials_profile_name"),
                aws_access_key_id=values.get("aws_access_key_id"),
                aws_secret_access_key=values.get("aws_secret_access_key"),
                aws_session_token=values.get("aws_session_token"),
                endpoint_url=values.get("endpoint_url"),
                config=values.get("config")
                or Config(
                    connect_timeout=120,
                    read_timeout=120,
                    retries={"max_attempts": 0},
                    user_agent_extra=f"langchain/{langchain_core.__version__}",
                ),
                service_name="bedrock-agent-runtime",
            )

        return values

    def _filter_by_score_confidence(self, docs: List[Document]) -> List[Document]:
        """Filter out the records that have a score confidence less than the required threshold."""  # noqa: E501
        if not self.min_score_confidence:
            return docs
        filtered_docs = [
            item
            for item in docs
            if (
                item.metadata.get("score") is not None
                and item.metadata.get("score", 0.0) >= self.min_score_confidence
            )
        ]
        return filtered_docs

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        """Get relevant document from a KnowledgeBase

        Parameters:
            query: The user's query.
            run_manager: The callback handler to use.

        Returns:
            A list of relevant documents.

        """
        retrieve_request: Dict[str, Any] = self._get_retrieve_request(query)
        response = self.client.retrieve(**retrieve_request)
        results = response["retrievalResults"]
        documents: List[Document] = (
            AmazonKnowledgeBasesRetriever._retrieval_results_to_documents(results)
        )

        return self._filter_by_score_confidence(docs=documents)

    def _get_retrieve_request(self, query: str) -> Dict[str, Any]:
        """Build a Retrieve request."""
        request: Dict[str, Any] = {
            "retrievalQuery": {"text": query.strip()},
            "knowledgeBaseId": self.knowledge_base_id,
        }
        if self.guardrail_config:
            if not (
                self.guardrail_config.get("guardrailId")
                and self.guardrail_config.get("guardrailVersion")
            ):
                raise TypeError(
                    "Guardrail configuration must be a dictionary with both "
                    "'guardrailId' and 'guardrailVersion' keys."
                )
            request["guardrailConfiguration"] = self.guardrail_config
        if self.retrieval_config:
            if isinstance(self.retrieval_config, dict):
                request["retrievalConfiguration"] = self.retrieval_config
            else:
                request["retrievalConfiguration"] = self.retrieval_config.model_dump(
                    exclude_none=True, by_alias=True
                )
        return request

    @staticmethod
    def _retrieval_results_to_documents(
        results: List[Dict[str, Any]],
    ) -> List[Document]:
        """Convert the Retrieve API results to LangChain Documents

        Parameters:
            results: Retrieve API results list.

        Returns:
            A list of LangChain Documents.
        """
        documents = []
        for result in results:
            content = AmazonKnowledgeBasesRetriever._get_content_from_result(result)
            result["type"] = result.get("content", {}).get("type", "TEXT")
            raw_content = result.pop("content")
            segment = raw_content.get("audio") or raw_content.get("video")
            if segment:
                result["segment_uri"] = segment.get("s3Uri")
            if "score" not in result:
                result["score"] = 0
            if "metadata" in result:
                result["source_metadata"] = result.pop("metadata")
            documents.append(
                Document(
                    page_content=content or "",
                    metadata=result,
                )
            )
        return documents

    @staticmethod
    def _get_content_from_result(result: Dict[str, Any]) -> Optional[str]:
        """Convert the content from one Retrieve API result to string

        Parameters:
            result: Retrieve API search result.

        Returns:
            A string representation of the content attribute.

        """
        if not result:
            raise ValueError("Invalid search result")
        content: dict | None = result.get("content", None)
        if not content:
            raise ValueError(
                "Invalid search result, content is missing from the result"
            )
        if not content.get("type"):
            return content.get("text")
        if content["type"] == "TEXT":
            return content.get("text")
        elif content["type"] == "IMAGE":
            return content.get("byteContent")
        elif content["type"] == "ROW":
            row: Optional[List[dict]] = content.get("row", [])
            return json.dumps(row if row else [])
        elif content["type"] == "AUDIO":
            return (content.get("audio") or {}).get("transcription")
        elif content["type"] == "VIDEO":
            return (content.get("video") or {}).get("summary")
        else:
            # future proofing this class to prevent code breaks if new types
            # are introduced
            return None


def agentic_retrieve(
    knowledge_base_id: str,
    query: str,
    *,
    generate_response: bool = False,
    number_of_results: int = 4,
    region_name: Optional[str] = None,
    credentials_profile_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute AgenticRetrieveStream for intelligent multi-step retrieval.

    This is a standalone helper (not a LangChain retriever) because the agentic API
    is streaming and doesn't fit the synchronous retriever interface. Use this for
    complex queries that benefit from query decomposition and managed reranking.

    Only works with MANAGED knowledge bases. Requires boto3 >= 1.43.32.

    Args:
        knowledge_base_id: The managed knowledge base ID.
        query: The user query.
        generate_response: Whether to generate a cited answer (default False).
        number_of_results: Max results per retrieval iteration.
        region_name: AWS region.
        credentials_profile_name: AWS credentials profile.

    Returns:
        Dict with 'results' (list of retrieval results) and optionally
        'generatedResponse' with 'answer' and 'citations'.

    Example:
        .. code-block:: python

            from langchain_aws.retrievers.bedrock import agentic_retrieve

            result = agentic_retrieve(
                knowledge_base_id="ABCDEFGHIJ",
                query="Compare pricing models across AWS compute services",
                generate_response=True,
            )
            print(result["generatedResponse"]["answer"])
    """
    client = create_aws_client(
        service_name="bedrock-agent-runtime",
        region_name=region_name,
        credentials_profile_name=credentials_profile_name,
    )

    request = {
        "messages": [{"content": {"text": query}, "role": "user"}],
        "retrievers": [
            {
                "configuration": {
                    "knowledgeBase": {
                        "knowledgeBaseId": knowledge_base_id,
                        "retrievalOverrides": {"maxNumberOfResults": number_of_results},
                    }
                }
            }
        ],
        "agenticRetrieveConfiguration": {
            "foundationModelType": "MANAGED",
            "rerankingModelType": "MANAGED",
        },
        "generateResponse": generate_response,
    }

    response = client.agentic_retrieve_stream(**request)

    results = []
    generated_answer = ""
    citations = []

    for event in response.get("stream", []):
        if "result" in event:
            result_event = event["result"]
            results = result_event.get("results", [])
            if "generatedResponse" in result_event:
                gen_resp = result_event["generatedResponse"]
                generated_answer = gen_resp.get("answer", "")
                citations = gen_resp.get("citations", [])
        elif "responseEvent" in event:
            generated_answer += event["responseEvent"].get("text", "")

    output: Dict[str, Any] = {"results": results}
    if generate_response and generated_answer:
        output["generatedResponse"] = {
            "answer": generated_answer,
            "citations": citations,
        }
    return output
