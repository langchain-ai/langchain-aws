from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever


class AmazonS3VectorsRetriever(VectorStoreRetriever):
    """AmazonS3VectorsRetriever is a retriever for Amazon S3 Vectors.

    Besides `"similarity"`, it supports `search_type="hybrid"` (full-text plus
    vector search, fused with RRF) and `search_type="full_text"` (BM25 only). Both
    need full-text search configured on the index; see
    `AmazonS3Vectors(text_search_configurations=...)`.

    Examples:
        ```python
        from langchain_aws.vectorstores import AmazonS3Vectors

        vector_store = AmazonS3Vectors(...)
        retriever = vector_store.as_retriever()
        hybrid = vector_store.as_retriever(
            search_type="hybrid", search_kwargs={"k": 5}
        )
        ```
    """

    allowed_search_types = [
        "similarity",
        "hybrid",
        "full_text",
    ]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun, **kwargs: Any
    ) -> list[Document]:
        kwargs_ = self.search_kwargs | kwargs
        if self.search_type == "hybrid":
            return self.vectorstore.hybrid_search(query, **kwargs_)  # type: ignore[attr-defined]
        if self.search_type == "full_text":
            return self.vectorstore.full_text_search(query, **kwargs_)  # type: ignore[attr-defined]
        return super()._get_relevant_documents(query, run_manager=run_manager, **kwargs)

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: AsyncCallbackManagerForRetrieverRun,
        **kwargs: Any,
    ) -> list[Document]:
        kwargs_ = self.search_kwargs | kwargs
        if self.search_type == "hybrid":
            return await self.vectorstore.ahybrid_search(query, **kwargs_)  # type: ignore[attr-defined]
        if self.search_type == "full_text":
            return await self.vectorstore.afull_text_search(query, **kwargs_)  # type: ignore[attr-defined]
        return await super()._aget_relevant_documents(
            query, run_manager=run_manager, **kwargs
        )
