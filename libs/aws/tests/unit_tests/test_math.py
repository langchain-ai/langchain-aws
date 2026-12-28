"""Unit tests for math utilities."""

import pytest

from langchain_aws.utilities.math import cosine_similarity_top_k


def test_cosine_similarity_top_k_respects_zero_threshold() -> None:
    idxs, scores = cosine_similarity_top_k(
        [[1.0, 0.0]],
        [[1.0, 0.0], [-1.0, 0.0]],
        top_k=5,
        score_threshold=0.0,
    )

    assert idxs == [(0, 0)]
    assert scores == pytest.approx([1.0])


def test_cosine_similarity_top_k_returns_empty_when_all_filtered() -> None:
    idxs, scores = cosine_similarity_top_k(
        [[1.0, 0.0]],
        [[0.0, 1.0], [-1.0, 0.0]],
        top_k=2,
        score_threshold=0.9,
    )

    assert idxs == []
    assert scores == []


def test_cosine_similarity_top_k_returns_empty_when_all_negative_at_zero() -> None:
    idxs, scores = cosine_similarity_top_k(
        [[1.0, 0.0]],
        [[-1.0, 0.0]],
        top_k=2,
        score_threshold=0.0,
    )

    assert idxs == []
    assert scores == []


@pytest.mark.parametrize("top_k", [0, -1])
def test_cosine_similarity_top_k_non_positive_top_k_returns_empty(top_k: int) -> None:
    idxs, scores = cosine_similarity_top_k(
        [[1.0, 0.0], [0.0, 1.0]],
        [[1.0, 0.0], [0.0, 1.0]],
        top_k=top_k,
    )

    assert idxs == []
    assert scores == []


def test_cosine_similarity_top_k_none_uses_matrix_size() -> None:
    idxs, scores = cosine_similarity_top_k(
        [[1.0, 0.0], [1.0, 0.0]],
        [[1.0, 0.0], [1.0, 0.0]],
        top_k=None,
    )

    assert len(idxs) == 4
    assert scores == pytest.approx([1.0, 1.0, 1.0, 1.0])


def test_cosine_similarity_top_k_default_threshold_allows_negative() -> None:
    idxs, scores = cosine_similarity_top_k(
        [[1.0, 0.0]],
        [[-1.0, 0.0]],
        top_k=1,
        score_threshold=None,
    )

    assert idxs == [(0, 0)]
    assert scores == pytest.approx([-1.0])
