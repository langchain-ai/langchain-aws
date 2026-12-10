import pytest

from langchain_aws.llms.sagemaker_endpoint import (
    enforce_stop_tokens as sagemaker_enforce_stop_tokens,
)
from langchain_aws.utils import enforce_stop_tokens


@pytest.mark.parametrize("func", [enforce_stop_tokens, sagemaker_enforce_stop_tokens])
def test_enforce_stop_tokens(func) -> None:  # type: ignore[no-untyped-def]
    assert func("Hello. World STOP tail", ["STOP"]) == "Hello. World "
    # Stop words are literals, not regular expressions.
    assert func("Hello. World", ["."]) == "Hello"
    assert func("a (b) c", ["(b"]) == "a "
    assert func("What? Yes", ["?"]) == "What"
    assert func("one two", ["x", "two"]) == "one "
    # No stop words means the text is returned untouched.
    assert func("Hello", []) == "Hello"
