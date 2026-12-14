"""Tests for `langsmith_gateway` headers on ChatBedrockConverse requests."""

import json
from typing import Any
from unittest import mock

import boto3
import pytest
from botocore.awsrequest import AWSResponse
from botocore.compat import HTTPHeaders
from langchain_core.load import dumpd
from langchain_core.utils._gateway import langsmith_gateway

from langchain_aws import ChatBedrockConverse

_REAL_SESSION = boto3.Session


@pytest.fixture
def real_boto3(
    mock_boto3_client: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Build real botocore clients so the outgoing request can be inspected."""
    monkeypatch.setattr("boto3.Session", _REAL_SESSION)
    # Keep botocore's credential lookup off the network and local AWS config.
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.delenv("AWS_PROFILE", raising=False)


_CONVERSE_RESPONSE = {
    "output": {"message": {"role": "assistant", "content": [{"text": "hello"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    "metrics": {"latencyMs": 1},
}


class _Raw:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def stream(self, **kwargs: Any) -> Any:
        yield self._body


def _capture(client: Any, body: dict) -> list[Any]:
    """Record outgoing requests on `client` and answer them with `body`."""
    requests: list[Any] = []

    def send(request: Any, **kwargs: Any) -> AWSResponse:
        requests.append(request)
        return AWSResponse(
            request.url,
            200,
            HTTPHeaders.from_dict({"content-type": "application/json"}),
            _Raw(json.dumps(body).encode()),
        )

    # The least specific event runs last, after every header handler.
    client.meta.events.register("before-send", send)
    return requests


def _model(**kwargs: Any) -> ChatBedrockConverse:
    return ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-east-1",
        **kwargs,
    )


@pytest.mark.usefixtures("real_boto3")
def test_gateway_headers_sent_on_requests() -> None:
    with langsmith_gateway(
        api_key="gateway-key",
        base_url="https://gateway.test",
        headers={"X-Service-Key": "service-secret"},
    ):
        llm = _model(default_headers={"x-service-key": "model", "X-Custom": "kept"})
    runtime = _capture(llm.client, _CONVERSE_RESPONSE)
    control = _capture(llm.bedrock_client, {"modelSummaries": []})

    llm.invoke("hello")
    llm.bedrock_client.list_foundation_models()

    assert len(runtime) == 1
    request = runtime[0]
    assert request.url.startswith("https://gateway.test/bedrock/")
    assert request.headers["X-Service-Key"] == "service-secret"
    assert request.headers["X-Custom"] == "kept"
    # Bearer auth from the gateway key is untouched.
    assert request.headers["Authorization"] == b"Bearer gateway-key"

    assert len(control) == 1
    assert control[0].url.startswith("https://gateway.test/bedrock/")
    assert control[0].headers["X-Service-Key"] == "service-secret"


@pytest.mark.usefixtures("real_boto3")
def test_gateway_headers_absent_outside_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "provider-key")
    llm = _model()
    requests = _capture(llm.client, _CONVERSE_RESPONSE)

    llm.invoke("hello")

    assert len(requests) == 1
    assert "X-Service-Key" not in requests[0].headers
    assert llm._langsmith_gateway_headers == {}


def test_gateway_headers_not_added_to_provided_client() -> None:
    client = mock.Mock()
    with langsmith_gateway(
        api_key="gateway-key",
        base_url="https://gateway.test",
        headers={"X-Service-Key": "service-secret"},
    ):
        _model(client=client, bedrock_client=mock.Mock())

    client.meta.events.register.assert_not_called()


def test_gateway_headers_not_serialized() -> None:
    with langsmith_gateway(
        api_key="gateway-key",
        base_url="https://gateway.test",
        headers={"X-Service-Key": "service-secret"},
    ):
        llm = _model()

    assert llm._langsmith_gateway_headers == {"X-Service-Key": "service-secret"}
    assert "service-secret" not in json.dumps(dumpd(llm))
    assert "service-secret" not in repr(llm)
    assert "service-secret" not in str(llm.model_dump())
