from unittest.mock import MagicMock

import pytest

from langchain_aws.llms.sagemaker_endpoint import LineIterator


def test_line_iterator_returns_final_record_without_newline() -> None:
    # Bound reads after EOF: a regression should fail instead of spinning forever.
    stream = MagicMock()
    stream.__iter__.side_effect = lambda: stream
    stream.__next__.side_effect = [
        {"PayloadPart": {"Bytes": b'{"outputs":["first"]}\n{"outputs":'}},
        {"PayloadPart": {"Bytes": b'["last"]}'}},
        StopIteration,
        StopIteration,
        AssertionError("repeated reads after EOF"),
    ]

    lines = LineIterator(stream)
    assert next(lines) == b'{"outputs":["first"]}'
    assert next(lines) == b'{"outputs":["last"]}'
    with pytest.raises(StopIteration):
        next(lines)


@pytest.mark.parametrize("payload", [b"", b"complete\n"])
def test_line_iterator_does_not_add_an_empty_record(payload: bytes) -> None:
    lines = LineIterator([{"PayloadPart": {"Bytes": payload}}])
    assert list(lines) == ([b"complete"] if payload else [])
