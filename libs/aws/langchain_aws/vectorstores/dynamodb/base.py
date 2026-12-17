"""Amazon DynamoDB vector store for LangChain.

Documents live as items in a DynamoDB table; a DynamoDB vector index over an
embedding attribute serves approximate nearest neighbor search. One database
serves both the application's operational data and its retrieval corpus, with
no separate vector database to run.
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
import uuid
from decimal import Decimal
from typing import Any, Callable, Iterable, List, Literal, Optional, Sequence

from boto3.dynamodb.types import TypeDeserializer, TypeSerializer
from botocore.exceptions import ClientError
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from langchain_aws.utils import create_aws_client

logger = logging.getLogger(__name__)

# Service maximum for SearchVectors TopK, verified against the live API:
# "Provided TopK value ... must be between 1 and 100 inclusive".
_MAX_TOP_K = 100

_PK_ATTR = "id"
_VECTOR_ATTR = "embedding"
_CONTENT_ATTR = "page_content"
_METADATA_ATTR = "metadata"

# Attribute names this store owns; a partition attribute must not collide.
_RESERVED_ATTRS = frozenset({_PK_ATTR, _VECTOR_ATTR, _CONTENT_ATTR, _METADATA_ATTR})


def _to_dynamodb_compatible(value: Any) -> Any:
    """Recursively convert floats to Decimal for DynamoDB serialization.

    boto3's TypeSerializer rejects Python floats; DynamoDB numbers are
    Decimal. Applied to user metadata before writing.
    """
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, dict):
        return {k: _to_dynamodb_compatible(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_dynamodb_compatible(v) for v in value]
    return value


def _from_dynamodb_types(value: Any) -> Any:
    """Recursively convert Decimals back to int/float for user metadata."""
    if isinstance(value, Decimal):
        as_int = int(value)
        return as_int if value == as_int else float(value)
    if isinstance(value, dict):
        return {k: _from_dynamodb_types(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_dynamodb_types(v) for v in value]
    return value


def _cosine_relevance_score_fn(distance: float) -> float:
    """Cosine distance (0 == identical) to relevance score in [0, 1]."""
    return 1.0 - distance / 2.0


def _euclidean_relevance_score_fn(distance: float) -> float:
    """Euclidean distance to a monotonically decreasing relevance score."""
    return 1.0 / (1.0 + distance)


class DynamoDBVectorStore(VectorStore):
    """Amazon DynamoDB vector store using a DynamoDB vector index.

    Documents are stored as regular DynamoDB items and searched via the
    table's vector index (approximate nearest neighbor). Like a global
    secondary index, the vector index is eventually consistent: a search
    issued immediately after ``add_texts`` may not include the just-written
    documents until the index catches up.

    To use, provide a table name and an embedding function. The table and
    vector index are created on first write if they don't exist.

    Pass ``partition_attribute`` to scope searches. The index is then created
    with a ``SearchSchema`` partition key on that document metadata field, and
    each search examines only one value of it rather than the whole corpus,
    which is how the index scales search throughput. The partition value is
    supplied per search via ``filter={partition_attribute: value}``, or once
    via ``default_partition_value``.

    Limitations: inline filter attributes are not yet supported, so ``filter``
    accepts only the partition key (any other key is rejected rather than
    silently ignored), and maximal marginal relevance (MMR) search is not
    implemented. SearchVectors returns at most the top 100 matches per query.
    ``Dimensions``, ``DistanceFunction``, ``SearchSchema`` and the projection
    are all fixed when the index is created; this store validates the first
    three against an existing index rather than proceeding with a mismatch.

    Example:
        ```python
        from langchain_aws.embeddings import BedrockEmbeddings
        from langchain_aws.vectorstores.dynamodb import DynamoDBVectorStore

        vector_store = DynamoDBVectorStore.from_texts(
            ["hello", "developer", "wife"],
            embedding=BedrockEmbeddings(model_id="amazon.titan-embed-text-v2:0"),
            table_name="my-documents",
        )
        docs = vector_store.similarity_search("greeting", k=2)
        ```
    """

    def __init__(
        self,
        *,
        table_name: str,
        embedding: Embeddings,
        index_name: str = "documents-vector-index",
        distance_function: Literal["COSINE", "EUCLIDEAN", "DOT_PRODUCT"] = "COSINE",
        partition_attribute: Optional[str] = None,
        default_partition_value: Optional[str] = None,
        create_table_if_not_exist: bool = True,
        relevance_score_fn: Optional[Callable[[float], float]] = None,
        region_name: Optional[str] = None,
        credentials_profile_name: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        config: Any = None,
        client: Any = None,
        **kwargs: Any,
    ):
        """Create a DynamoDBVectorStore.

        Args:
            table_name: Name of the DynamoDB table holding the documents.
            embedding: Embedding function used for documents and queries.
            index_name: Name of the vector index on the table.
            distance_function: Distance function for the vector index.
                One of "COSINE" (default), "EUCLIDEAN", "DOT_PRODUCT".
            partition_attribute: Name of a document metadata field to use as
                the vector index partition key. When set, the index is created
                with a ``SearchSchema`` HASH element on this attribute and each
                search is scoped to a single value of it, which lets the index
                scale search throughput horizontally instead of examining the
                whole corpus. Prefer low-to-medium cardinality values such as
                a collection, category or tenant. This is part of the index
                schema and cannot be changed after the index is created.
                Every search must then supply the value, via
                ``filter={partition_attribute: value}`` or
                ``default_partition_value``.
            default_partition_value: Value to use for ``partition_attribute``
                when a document's metadata omits it and when a search supplies
                no ``filter``. Only valid together with
                ``partition_attribute``.
            create_table_if_not_exist: Create the table and vector index on
                first use if they don't exist. Default is True.
            relevance_score_fn: Override for the relevance score conversion
                used by ``similarity_search_with_relevance_scores``.
            region_name: AWS region name.
            credentials_profile_name: Name of an AWS credentials profile.
            endpoint_url: Custom endpoint URL for the DynamoDB service.
            config: An optional ``botocore.config.Config`` for the client.
            client: Pre-configured boto3 DynamoDB client.
            kwargs: Additional keyword arguments.
        """
        self.table_name = table_name
        self.index_name = index_name
        self.distance_function = distance_function
        self.partition_attribute = partition_attribute
        self.default_partition_value = default_partition_value
        if default_partition_value is not None and partition_attribute is None:
            raise ValueError(
                "default_partition_value requires partition_attribute: without "
                "a SearchSchema partition key there is nothing to scope "
                "searches by."
            )
        if partition_attribute is not None and partition_attribute in _RESERVED_ATTRS:
            raise ValueError(
                f"partition_attribute '{partition_attribute}' collides with an "
                f"attribute this store manages ({', '.join(sorted(_RESERVED_ATTRS))})"
                ". Choose a different metadata field name."
            )
        self.create_table_if_not_exist = create_table_if_not_exist
        self.relevance_score_fn = relevance_score_fn
        self._embedding = embedding
        self._serializer = TypeSerializer()
        self._deserializer = TypeDeserializer()
        self.client = client
        if client is None:
            self.client = create_aws_client(
                "dynamodb",
                region_name=region_name,
                credentials_profile_name=credentials_profile_name,
                endpoint_url=endpoint_url,
                config=config,
            )

    @property
    def embeddings(self) -> Embeddings:
        """The embedding function used for documents and queries."""
        return self._embedding

    # ------------------------------------------------------------------
    # Provisioning
    # ------------------------------------------------------------------

    def _get_table_vector_indexes(self) -> Optional[list[dict]]:
        """Return the table's vector indexes, or None if the table is absent."""
        try:
            resp = self.client.describe_table(TableName=self.table_name)
        except ClientError as e:
            if e.response["Error"]["Code"] == "ResourceNotFoundException":
                return None
            raise
        return resp["Table"].get("VectorIndexes", [])

    def _create_table(self, *, dimensions: int) -> None:
        """Create the table with the vector index and wait until ACTIVE."""
        attribute_definitions = [{"AttributeName": _PK_ATTR, "AttributeType": "S"}]
        if self.partition_attribute is not None:
            attribute_definitions.append(
                {"AttributeName": self.partition_attribute, "AttributeType": "S"}
            )
        self.client.create_table(
            TableName=self.table_name,
            BillingMode="PAY_PER_REQUEST",
            AttributeDefinitions=attribute_definitions,
            KeySchema=[{"AttributeName": _PK_ATTR, "KeyType": "HASH"}],
            VectorIndexes=[self._vector_index_spec(dimensions)],
        )
        waiter = self.client.get_waiter("table_exists")
        waiter.wait(TableName=self.table_name)
        self._wait_for_vector_index()

    def _validate_existing_search_schema(self, index: dict) -> None:
        """Check the existing index's partition key matches configuration.

        SearchSchema is immutable after index creation, so a mismatch cannot be
        reconciled at runtime. Both directions are silent failures if allowed
        through: an index with a HASH element rejects searches that omit
        SearchConditionExpression, and an index without one has no partition to
        scope by, so a configured store would send a condition the index cannot
        satisfy.
        """
        existing_hash = next(
            (
                el.get("AttributeName")
                for el in index.get("SearchSchema") or []
                if el.get("SearchSchemaElementType") == "HASH"
            ),
            None,
        )
        if existing_hash == self.partition_attribute:
            return
        if existing_hash is None:
            raise ValueError(
                f"Vector index '{self.index_name}' was created without a "
                "SearchSchema partition key but this store is configured with "
                f"partition_attribute='{self.partition_attribute}'. The search "
                "schema cannot be changed after creation. Drop "
                "partition_attribute, or create a separate index (a table "
                "supports multiple vector indexes) with the partition key."
            )
        if self.partition_attribute is None:
            raise ValueError(
                f"Vector index '{self.index_name}' has a SearchSchema "
                f"partition key on '{existing_hash}', so every search must "
                "supply its value, but this store is configured without a "
                f"partition_attribute. Construct the store with "
                f"partition_attribute='{existing_hash}'."
            )
        raise ValueError(
            f"Vector index '{self.index_name}' has a SearchSchema partition "
            f"key on '{existing_hash}' but this store is configured for "
            f"'{self.partition_attribute}'. The search schema cannot be "
            f"changed after creation. Use "
            f"partition_attribute='{existing_hash}' or a different index."
        )

    def _partition_value_for_write(self, metadata: dict) -> Optional[str]:
        """Resolve the partition value for a document being written."""
        if self.partition_attribute is None:
            return None
        value = metadata.get(self.partition_attribute, self.default_partition_value)
        if value is None:
            raise ValueError(
                f"Document metadata is missing '{self.partition_attribute}', "
                "which is the vector index partition key. An item written "
                "without it cannot be reached by any search. Supply it in the "
                "document metadata or set default_partition_value."
            )
        return str(value)

    def _search_kwargs(self, filter: Optional[dict]) -> dict:
        """Build the per-request kwargs for a SearchVectors call.

        Two things ride here. The projection expression bounds what comes back
        to exactly the attributes ``_item_to_document`` reads, which matters
        because SearchVectors responses are capped at 16 MB with no pagination,
        so a high TopK over large items can approach that limit. Unlike the
        index projection, which is immutable, this is a per-request choice.

        The partition condition is required whenever the index declares a
        SearchSchema HASH element.
        """
        kwargs: dict = {
            "ProjectionExpression": "#id, #c, #m",
            "ExpressionAttributeNames": {
                "#id": _PK_ATTR,
                "#c": _CONTENT_ATTR,
                "#m": _METADATA_ATTR,
            },
        }

        if self.partition_attribute is None:
            if filter is not None:
                raise ValueError(
                    "DynamoDBVectorStore does not support metadata filtering "
                    "unless the index declares a SearchSchema. Construct the "
                    "store with partition_attribute=<field> to scope searches, "
                    "or remove the 'filter' argument (silently ignoring it "
                    "would return unfiltered results)."
                )
            return kwargs

        if filter is None:
            value = self.default_partition_value
        else:
            unknown = set(filter) - {self.partition_attribute}
            if unknown:
                raise ValueError(
                    f"Unsupported filter keys {sorted(unknown)}: only "
                    f"'{self.partition_attribute}' (the vector index partition "
                    "key) can be filtered on. Inline filter attributes are not "
                    "yet supported by this store."
                )
            value = filter.get(self.partition_attribute, self.default_partition_value)

        if value is None:
            raise ValueError(
                f"This index is partitioned on '{self.partition_attribute}', so "
                "every search must supply its value. Pass "
                f"filter={{'{self.partition_attribute}': <value>}} or set "
                "default_partition_value on the store."
            )
        kwargs["SearchConditionExpression"] = "#pk = :pk"
        kwargs["ExpressionAttributeNames"]["#pk"] = self.partition_attribute
        kwargs["ExpressionAttributeValues"] = {":pk": {"S": str(value)}}
        return kwargs

    def _create_vector_index(self, *, dimensions: int) -> None:
        """Retrofit the vector index onto an existing table."""
        update_params: dict = {
            "TableName": self.table_name,
            "VectorIndexUpdates": [{"Create": self._vector_index_spec(dimensions)}],
        }
        if self.partition_attribute is not None:
            update_params["AttributeDefinitions"] = [
                {"AttributeName": self.partition_attribute, "AttributeType": "S"}
            ]
        self.client.update_table(**update_params)
        self._wait_for_vector_index()

    def _vector_index_spec(self, dimensions: int) -> dict:
        # Without a SearchSchema HASH element the index spans the whole table,
        # so every search examines the entire corpus and cannot scale
        # horizontally. With one, each search is scoped to a single partition
        # value and SearchConditionExpression becomes mandatory.
        spec: dict = {
            "IndexName": self.index_name,
            "VectorAttribute": {"AttributeName": _VECTOR_ATTR},
            "Projection": {"ProjectionType": "ALL"},
            "Dimensions": dimensions,
            "DistanceFunction": self.distance_function,
        }
        if self.partition_attribute is not None:
            spec["SearchSchema"] = [
                {
                    "AttributeName": self.partition_attribute,
                    "SearchSchemaElementType": "HASH",
                }
            ]
        return spec

    def _wait_for_vector_index(self, timeout: int = 600) -> None:
        """Poll describe_table until the vector index reports ACTIVE."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            indexes = self._get_table_vector_indexes() or []
            for idx in indexes:
                if idx.get("IndexName") == self.index_name:
                    # ACTIVE alone is not "ready": while Backfilling is true,
                    # SearchVectors returns an error. Require explicit ACTIVE
                    # and Backfilling false/absent; never assume a missing
                    # status means ready.
                    if idx.get("IndexStatus") == "ACTIVE" and not idx.get(
                        "Backfilling", False
                    ):
                        return
            time.sleep(5)
        raise TimeoutError(
            f"Vector index '{self.index_name}' on table '{self.table_name}' "
            f"did not become ACTIVE within {timeout}s."
        )

    def _ensure_provisioned(self, *, dimensions: int) -> None:
        """Create the table and/or vector index if configured to do so."""
        indexes = self._get_table_vector_indexes()
        if indexes is None:
            if not self.create_table_if_not_exist:
                raise ValueError(
                    f"DynamoDB table '{self.table_name}' does not exist and "
                    "create_table_if_not_exist is False."
                )
            self._create_table(dimensions=dimensions)
            return
        for idx in indexes:
            if idx.get("IndexName") == self.index_name:
                existing_dims = idx.get("Dimensions")
                if existing_dims is not None and existing_dims != dimensions:
                    raise ValueError(
                        f"Vector index '{self.index_name}' has Dimensions="
                        f"{existing_dims} but the embedding model returned "
                        f"{dimensions}-dimensional vectors. Use a matching "
                        "embedding model or a different index."
                    )
                # The service scores using the index's DistanceFunction, which
                # is immutable after creation. Relevance conversion keys off
                # self.distance_function, so a mismatch silently returns
                # wrongly-scaled scores rather than failing.
                existing_fn = idx.get("DistanceFunction")
                if existing_fn is not None and existing_fn != self.distance_function:
                    raise ValueError(
                        f"Vector index '{self.index_name}' has DistanceFunction="
                        f"{existing_fn} but this store is configured for "
                        f"{self.distance_function}. The index metric cannot be "
                        "changed after creation, and searches would be scored "
                        f"by {existing_fn} while relevance scores were computed "
                        f"for {self.distance_function}. Construct the store with "
                        f"distance_function='{existing_fn}' or use a different "
                        "index."
                    )
                self._validate_existing_search_schema(idx)
                return
        if not self.create_table_if_not_exist:
            raise ValueError(
                f"Vector index '{self.index_name}' does not exist on table "
                f"'{self.table_name}' and create_table_if_not_exist is False."
            )
        self._create_vector_index(dimensions=dimensions)

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: Optional[List[dict]] = None,
        *,
        ids: Optional[List[str]] = None,
        batch_size: int = 25,
        **kwargs: Any,
    ) -> List[str]:
        """Embed texts and write them as DynamoDB items.

        Args:
            texts: Iterable of strings to add.
            metadatas: Optional list of metadata dicts, one per text.
            ids: Optional list of item IDs; generated when omitted.
            batch_size: Items per BatchWriteItem call (service max is 25).
            kwargs: Additional keyword arguments.

        Returns:
            List of IDs of the added texts.
        """
        texts_list = list(texts)
        if metadatas is not None and len(metadatas) != len(texts_list):
            raise ValueError("Number of metadatas must match number of texts")
        if ids is not None:
            if len(ids) != len(texts_list):
                raise ValueError("Number of ids must match number of texts")
            if len(set(ids)) != len(ids):
                raise ValueError(
                    "ids must be unique: BatchWriteItem rejects a batch "
                    "containing duplicate keys"
                )
        if not texts_list:
            return []
        if batch_size < 1 or batch_size > 25:
            raise ValueError("batch_size must be between 1 and 25 (service limit)")

        vectors = self._embedding.embed_documents(texts_list)
        dims = len(vectors[0])
        if any(len(v) != dims for v in vectors):
            raise ValueError("Embedding model returned vectors of unequal length")
        if dims < 1 or dims > 4096:
            raise ValueError(
                f"Embedding dimension {dims} outside the supported range "
                "1..4096 for DynamoDB vector indexes"
            )
        self._ensure_provisioned(dimensions=dims)

        result_ids = list(ids) if ids else [uuid.uuid4().hex for _ in texts_list]
        requests = []
        for text, metadata, vec, id_ in zip(
            texts_list,
            metadatas or [{}] * len(texts_list),
            vectors,
            result_ids,
        ):
            item = {
                _PK_ATTR: {"S": id_},
                _CONTENT_ATTR: {"S": text},
                _METADATA_ATTR: self._serializer.serialize(
                    _to_dynamodb_compatible(
                        json.loads(json.dumps(metadata, default=str))
                    )
                ),
                _VECTOR_ATTR: {"L": [{"N": str(v)} for v in vec]},
            }
            # A SearchSchema element must name a top-level attribute, so the
            # partition field is promoted out of the metadata map. It stays in
            # metadata too, so Documents round-trip unchanged.
            partition_value = self._partition_value_for_write(metadata or {})
            if partition_value is not None:
                assert self.partition_attribute is not None
                item[self.partition_attribute] = {"S": partition_value}
            requests.append({"PutRequest": {"Item": item}})

        for i in range(0, len(requests), batch_size):
            batch = requests[i : i + batch_size]
            resp = self.client.batch_write_item(RequestItems={self.table_name: batch})
            # Retry unprocessed items rather than silently dropping documents.
            unprocessed = resp.get("UnprocessedItems", {}).get(self.table_name)
            attempts = 0
            while unprocessed:
                attempts += 1
                if attempts > 8:
                    raise RuntimeError(
                        f"BatchWriteItem left {len(unprocessed)} unprocessed "
                        f"items after {attempts} retries."
                    )
                delay = min(2**attempts * 0.05, 2.0)
                time.sleep(random.uniform(0, delay))
                resp = self.client.batch_write_item(
                    RequestItems={self.table_name: unprocessed}
                )
                unprocessed = resp.get("UnprocessedItems", {}).get(self.table_name)
        return result_ids

    def delete(self, ids: Optional[list[str]] = None, **kwargs: Any) -> Optional[bool]:
        """Delete documents by ID.

        Args:
            ids: List of document IDs to delete. Required; deleting the whole
                table is deliberately not supported through this API.
            kwargs: Additional keyword arguments.

        Returns:
            True when the delete requests were issued.
        """
        if not ids:
            raise ValueError(
                "ids is required; DynamoDBVectorStore does not delete the "
                "table. Use the AWS API to delete the table itself."
            )
        unique_ids = list(dict.fromkeys(ids))
        for i in range(0, len(unique_ids), 25):
            requests = [
                {"DeleteRequest": {"Key": {_PK_ATTR: {"S": id_}}}}
                for id_ in unique_ids[i : i + 25]
            ]
            resp = self.client.batch_write_item(
                RequestItems={self.table_name: requests}
            )
            unprocessed = resp.get("UnprocessedItems", {}).get(self.table_name)
            attempts = 0
            while unprocessed:
                attempts += 1
                if attempts > 8:
                    raise RuntimeError(
                        f"BatchWriteItem left {len(unprocessed)} unprocessed "
                        f"deletes after {attempts} retries."
                    )
                delay = min(2**attempts * 0.05, 2.0)
                time.sleep(random.uniform(0, delay))
                resp = self.client.batch_write_item(
                    RequestItems={self.table_name: unprocessed}
                )
                unprocessed = resp.get("UnprocessedItems", {}).get(self.table_name)
        return True

    def get_by_ids(self, ids: Sequence[str], /) -> list[Document]:
        """Get documents by their IDs.

        Args:
            ids: Sequence of document IDs.

        Returns:
            List of ``Document`` objects; IDs that don't exist are skipped.
        """
        docs: list[Document] = []
        # De-dupe while preserving order: the base contract requires
        # tolerating duplicate ids (returning fewer documents), and
        # BatchGetItem rejects duplicate keys within one request.
        unique_ids = list(dict.fromkeys(ids))
        for i in range(0, len(unique_ids), 100):
            chunk = unique_ids[i : i + 100]
            found = {
                item[_PK_ATTR]["S"]: item
                for item in self._batch_get_items(
                    [{_PK_ATTR: {"S": id_}} for id_ in chunk]
                )
            }
            for id_ in chunk:
                if id_ in found:
                    docs.append(self._item_to_document(found[id_]))
        return docs

    def _batch_get_items(self, keys: list[dict]) -> list[dict]:
        """Fetch items with BatchGetItem, retrying keys it leaves unprocessed.

        BatchGetItem returns a partial result whenever it is throttled or the
        response would exceed 16 MB, listing the keys it skipped under
        `UnprocessedKeys`. Those keys must be requested again; treating them as
        missing silently drops documents that exist.

        Args:
            keys: Primary keys to fetch, at most 100.

        Returns:
            The items found, in no particular order.

        Raises:
            RuntimeError: If keys are still unprocessed after the retries.
        """
        items: list[dict] = []
        request: dict = {self.table_name: {"Keys": keys}}
        attempts = 0
        while True:
            resp = self.client.batch_get_item(RequestItems=request)
            items.extend(resp.get("Responses", {}).get(self.table_name, []))
            unprocessed = resp.get("UnprocessedKeys", {}).get(self.table_name)
            if not unprocessed or not unprocessed.get("Keys"):
                return items
            attempts += 1
            if attempts > 8:
                raise RuntimeError(
                    f"BatchGetItem left {len(unprocessed['Keys'])} unprocessed "
                    f"keys after {attempts} retries."
                )
            delay = min(2**attempts * 0.05, 2.0)
            time.sleep(random.uniform(0, delay))
            # Resend the service's own entry: it carries the original
            # projection and consistency settings.
            request = {self.table_name: unprocessed}

    # ------------------------------------------------------------------
    # Search path
    # ------------------------------------------------------------------

    def similarity_search(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> list[Document]:
        """Return the documents most similar to the query text.

        Args:
            query: Input text.
            k: Number of documents to return (service max is 100).
            kwargs: Additional keyword arguments.

        Returns:
            List of ``Document`` objects most similar to the query.
        """
        return [
            doc for doc, _ in self.similarity_search_with_score(query, k=k, **kwargs)
        ]

    def similarity_search_with_score(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> list[tuple[Document, float]]:
        """Similarity search returning (document, score) tuples.

        The score is the raw ``Score`` returned by the vector index for the
        configured ``distance_function``: for COSINE and EUCLIDEAN it is a
        distance (lower is closer); for DOT_PRODUCT it is a similarity
        (higher is more similar, and may be negative). Results are always
        ordered most-similar first.

        Args:
            query: Input text.
            k: Number of documents to return (service max is 100).
            kwargs: Additional keyword arguments.

        Returns:
            List of tuples of (document, distance).
        """
        query_vector = self._embedding.embed_query(query)
        return self.similarity_search_with_score_by_vector(query_vector, k=k, **kwargs)

    def similarity_search_by_vector(
        self, embedding: list[float], k: int = 4, **kwargs: Any
    ) -> list[Document]:
        """Return the documents most similar to the given embedding."""
        return [
            doc
            for doc, _ in self.similarity_search_with_score_by_vector(
                embedding, k=k, **kwargs
            )
        ]

    def similarity_search_with_score_by_vector(
        self, embedding: list[float], k: int = 4, **kwargs: Any
    ) -> list[tuple[Document, float]]:
        """Similarity search by vector returning (document, score) tuples.

        See ``similarity_search_with_score`` for the score semantics.
        """
        if kwargs.get("filter") is not None and self.partition_attribute is None:
            raise ValueError(
                "DynamoDBVectorStore does not support metadata filtering: the "
                "vector index is created without a filterable SearchSchema. "
                "Construct the store with partition_attribute=<field> to scope "
                "searches by a partition key, or remove the 'filter' argument "
                "(silently ignoring it would return unfiltered results)."
            )
        if k < 1 or k > _MAX_TOP_K:
            raise ValueError(
                f"k must be between 1 and {_MAX_TOP_K} (SearchVectors TopK limit)"
            )
        resp = self.client.search_vectors(
            TableName=self.table_name,
            IndexName=self.index_name,
            SearchVector=[{"N": str(v)} for v in embedding],
            TopK=k,
            **self._search_kwargs(kwargs.get("filter")),
        )
        results = []
        for r in resp.get("SearchResults", []):
            doc = self._item_to_document(r["Item"])
            results.append((doc, float(r["Score"])))
        return results

    def _select_relevance_score_fn(self) -> Callable[[float], float]:
        """Distance-to-relevance conversion for the configured metric."""
        if self.relevance_score_fn:
            return self.relevance_score_fn
        if self.distance_function == "EUCLIDEAN":
            return _euclidean_relevance_score_fn
        if self.distance_function == "DOT_PRODUCT":
            # For DOT_PRODUCT the service Score is already higher == more
            # similar (and can be negative/unbounded). Squash monotonically
            # into (0, 1) so relevance ordering is preserved and LangChain's
            # [0, 1] range expectations hold.
            return lambda score: 1.0 / (1.0 + math.exp(-score))
        return _cosine_relevance_score_fn

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_texts(  # type: ignore[override]
        cls,
        texts: list[str],
        embedding: Embeddings,
        metadatas: Optional[list[dict]] = None,
        *,
        ids: Optional[list[str]] = None,
        table_name: str,
        **kwargs: Any,
    ) -> DynamoDBVectorStore:
        """Create a store, provision the table/index, and add the texts.

        Args:
            texts: Texts to add.
            embedding: Embedding function.
            metadatas: Optional list of metadata dicts.
            ids: Optional list of IDs.
            table_name: Name of the DynamoDB table.
            kwargs: Passed through to the constructor.

        Returns:
            An initialized ``DynamoDBVectorStore`` containing the texts.
        """
        store = cls(table_name=table_name, embedding=embedding, **kwargs)
        store.add_texts(texts, metadatas=metadatas, ids=ids)
        return store

    def _item_to_document(self, item: dict[str, Any]) -> Document:
        metadata = item.get(_METADATA_ATTR)
        return Document(
            id=item[_PK_ATTR]["S"],
            page_content=item.get(_CONTENT_ATTR, {}).get("S", ""),
            metadata=_from_dynamodb_types(self._deserializer.deserialize(metadata))
            if metadata
            else {},
        )
