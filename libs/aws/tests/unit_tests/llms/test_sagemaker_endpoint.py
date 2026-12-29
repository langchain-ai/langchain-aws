"""Test SagemakerEndpoint LLM."""

import json
from typing import Any, Dict
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError
from langchain_core.callbacks import BaseCallbackHandler

from langchain_aws.llms.sagemaker_endpoint import LLMContentHandler, SagemakerEndpoint


class DefaultHandler(LLMContentHandler):
    content_type = "application/json"
    accepts = "application/json"

    def transform_input(self, prompt: str, model_kwargs: Dict) -> bytes:
        return json.dumps({"inputs": prompt, **model_kwargs}).encode("utf-8")

    def transform_output(self, output: Any) -> str:
        return json.loads(output.read().decode())[0]["generated_text"]


@pytest.mark.parametrize("method", ["invoke", "stream"])
def test_endpoint_error_is_reported_to_callbacks_once(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """langchain-core reports a failed call to on_llm_error; the model must not."""
    error = ClientError(
        {"Error": {"Code": "ModelError", "Message": "Received server error (500)"}},
        "InvokeEndpoint",
    )
    client = Mock()
    client.invoke_endpoint.side_effect = error
    client.invoke_endpoint_with_response_stream.side_effect = error
    handler = BaseCallbackHandler()
    on_llm_error = Mock()
    monkeypatch.setattr(handler, "on_llm_error", on_llm_error)
    llm = SagemakerEndpoint(
        endpoint_name="test-endpoint",
        region_name="us-east-1",
        content_handler=DefaultHandler(),
        client=client,
    )

    with pytest.raises(ClientError):
        if method == "invoke":
            llm.invoke("Hello", config={"callbacks": [handler]})
        else:
            list(llm.stream("Hello", config={"callbacks": [handler]}))

    on_llm_error.assert_called_once()
    assert on_llm_error.call_args.args[0] is error
