"""ChatAnthropicBedrock tests."""

import re
import warnings
from typing import Any, Tuple, Type, cast
from unittest.mock import patch

import anthropic
import pytest
from anthropic.types import RawMessageDeltaEvent, RawMessageStopEvent
from langchain_anthropic.data._profiles import _PROFILES as ANTHROPIC_PROFILES
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableBinding
from langchain_tests.unit_tests import ChatModelUnitTests
from pydantic import BaseModel, SecretStr
from pytest import MonkeyPatch

from langchain_aws import ChatAnthropicBedrock
from langchain_aws.chat_models._anthropic_utils import _create_bedrock_client_params
from langchain_aws.data._profiles import _PROFILES as BEDROCK_PROFILES

BEDROCK_MODEL_NAME = "anthropic.claude-sonnet-4-6"


class TestBedrockStandard(ChatModelUnitTests):
    @property
    def chat_model_class(self) -> Type[BaseChatModel]:
        return ChatAnthropicBedrock

    @property
    def chat_model_params(self) -> dict:
        return {"model": "anthropic.claude-3-sonnet-20240229-v1:0"}

    @property
    def standard_chat_model_params(self) -> dict:
        return {
            "temperature": 0,
            "max_tokens": 100,
            "stop": [],
        }

    @property
    def init_from_env_params(self) -> Tuple[dict, dict, dict]:
        """Return env vars, init args, and expected instance attrs for initializing
        from env vars."""
        return (
            {
                "AWS_ACCESS_KEY_ID": "key_id",
                "AWS_SECRET_ACCESS_KEY": "secret_key",
                "AWS_SESSION_TOKEN": "token",
                "AWS_REGION": "region",
            },
            {
                "model": "anthropic.claude-3-sonnet-20240229-v1:0",
            },
            {
                "aws_access_key_id": "key_id",
                "aws_secret_access_key": "secret_key",
                "aws_session_token": "token",
            },
        )


def test_chat_anthropic_bedrock_initialization() -> None:
    """Test ChatAnthropicBedrock initialization."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        aws_access_key_id=SecretStr("test-key"),
        aws_secret_access_key=SecretStr("test-secret"),
        default_request_timeout=2,
    )
    assert model.model == BEDROCK_MODEL_NAME
    assert model.region_name == "us-east-1"
    assert cast("SecretStr", model.aws_access_key_id).get_secret_value() == "test-key"
    assert (
        cast("SecretStr", model.aws_secret_access_key).get_secret_value()
        == "test-secret"
    )
    assert model.default_request_timeout == 2.0


def test_chat_anthropic_bedrock_initialization_with_session_token() -> None:
    """Test ChatAnthropicBedrock initialization with session token."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-west-2",
        aws_access_key_id=SecretStr("test-key"),
        aws_secret_access_key=SecretStr("test-secret"),
        aws_session_token=SecretStr("test-token"),
    )
    assert model.region_name == "us-west-2"
    assert cast("SecretStr", model.aws_session_token).get_secret_value() == "test-token"


def test_chat_anthropic_bedrock_initialization_from_env() -> None:
    """Test ChatAnthropicBedrock initialization from environment variables."""
    with MonkeyPatch().context() as m:
        m.setenv("AWS_ACCESS_KEY_ID", "env-key")
        m.setenv("AWS_SECRET_ACCESS_KEY", "env-secret")
        m.setenv("AWS_SESSION_TOKEN", "env-token")
        model = ChatAnthropicBedrock(  # type: ignore[call-arg]
            model=BEDROCK_MODEL_NAME,
            region_name="us-east-1",
        )
        assert (
            cast("SecretStr", model.aws_access_key_id).get_secret_value() == "env-key"
        )
        assert (
            cast("SecretStr", model.aws_secret_access_key).get_secret_value()
            == "env-secret"
        )
        assert (
            cast("SecretStr", model.aws_session_token).get_secret_value() == "env-token"
        )


def test_chat_anthropic_bedrock_client_params() -> None:
    """Test ChatAnthropicBedrock client parameters."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        aws_access_key_id=SecretStr("test-key"),
        aws_secret_access_key=SecretStr("test-secret"),
        max_retries=3,
        default_request_timeout=5.0,
    )
    client_params = model._client_params
    assert client_params["aws_region"] == "us-east-1"
    assert client_params["aws_access_key"] == "test-key"
    assert client_params["aws_secret_key"] == "test-secret"  # noqa: S105
    assert client_params["max_retries"] == 3
    assert client_params["timeout"] == 5.0


def test_chat_anthropic_bedrock_client_initialization() -> None:
    """Test ChatAnthropicBedrock client initialization."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        aws_access_key_id=SecretStr("test-key"),
        aws_secret_access_key=SecretStr("test-secret"),
    )
    # Test that client properties exist and can be accessed
    # Note: We can't actually instantiate AnthropicBedrock without valid AWS creds,
    # but we can test that the properties are defined
    assert hasattr(model, "_client")
    assert hasattr(model, "_async_client")


def test_chat_anthropic_bedrock_lc_secrets() -> None:
    """Test ChatAnthropicBedrock LangChain secrets mapping."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
    )
    secrets = model.lc_secrets
    assert "aws_access_key_id" in secrets
    assert "aws_secret_access_key" in secrets
    assert "aws_session_token" in secrets
    assert secrets["aws_access_key_id"] == "AWS_ACCESS_KEY_ID"
    assert secrets["aws_secret_access_key"] == "AWS_SECRET_ACCESS_KEY"  # noqa: S105
    assert secrets["aws_session_token"] == "AWS_SESSION_TOKEN"  # noqa: S105


def test_chat_anthropic_bedrock_get_request_payload() -> None:
    """Test ChatAnthropicBedrock request payload generation."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        temperature=0.7,
        max_tokens=1000,
    )
    payload = model._get_request_payload(  # type: ignore[attr-defined]
        [HumanMessage(content="Hello")],  # type: ignore[misc]
    )
    assert payload["model"] == BEDROCK_MODEL_NAME
    temperature = payload.get(
        "temperature", payload.get("extra_body", {}).get("temperature")
    )
    assert temperature == 0.7
    assert payload["max_tokens"] == 1000
    assert "messages" in payload


def test_chat_anthropic_bedrock_inherits_from_chat_anthropic() -> None:
    """Test that ChatAnthropicBedrock inherits methods from ChatAnthropic."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
    )
    # Verify that key methods from ChatAnthropic are available
    assert hasattr(model, "_generate")
    assert hasattr(model, "_agenerate")
    assert hasattr(model, "_stream")
    assert hasattr(model, "_astream")
    assert hasattr(model, "bind_tools")
    assert hasattr(model, "with_structured_output")
    assert hasattr(model, "_get_request_payload")


def test_chat_anthropic_bedrock_uses_utils() -> None:
    """Test that ChatAnthropicBedrock uses utils.create_bedrock_client_params."""

    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        aws_access_key_id=SecretStr("test-key"),
        aws_secret_access_key=SecretStr("test-secret"),
        max_retries=3,
        default_request_timeout=30.0,
    )

    # Get client params and verify they match what utils would produce
    client_params = model._client_params

    # Manually create expected params using utils
    expected_params = _create_bedrock_client_params(
        region_name="us-east-1",
        aws_access_key_id=SecretStr("test-key"),
        aws_secret_access_key=SecretStr("test-secret"),
        max_retries=3,
        timeout=30.0,
    )

    # Verify they match (excluding default_headers which might differ)
    assert client_params["aws_region"] == expected_params["aws_region"]
    assert client_params["aws_access_key"] == expected_params["aws_access_key"]
    assert client_params["aws_secret_key"] == expected_params["aws_secret_key"]
    assert client_params["max_retries"] == expected_params["max_retries"]
    assert client_params["timeout"] == expected_params["timeout"]


@pytest.mark.skipif(
    "Timeout"
    not in str(ChatAnthropicBedrock.model_fields["default_request_timeout"].annotation),
    reason="langchain-anthropic < 1.9 only accepts seconds",
)
@pytest.mark.parametrize("auth_mode", ["sigv4", "api_key"])
def test_chat_anthropic_bedrock_accepts_timeout_object(auth_mode: str) -> None:
    """langchain-anthropic 1.9 allows an `anthropic.Timeout`, not just seconds."""
    timeout = anthropic.Timeout(30.0, connect=5.0)
    kwargs: dict[str, Any] = (
        {"bedrock_api_key": SecretStr("key")} if auth_mode == "api_key" else {}
    )
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        default_request_timeout=timeout,
        auth_mode=auth_mode,
        **kwargs,
    )
    assert model._client_params["timeout"] == timeout


@pytest.mark.parametrize("timeout", [0, -1])
def test_create_bedrock_client_params_ignores_non_positive_timeout(
    timeout: float,
) -> None:
    assert "timeout" not in _create_bedrock_client_params(timeout=timeout)


def test_chat_anthropic_bedrock_get_ls_params() -> None:
    """Test that ChatAnthropicBedrock _get_ls_params correctly."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
    )

    # Verify it's used in _get_ls_params
    ls_params = model._get_ls_params()
    assert ls_params["ls_provider"] == "anthropic-bedrock"


def test_chat_anthropic_bedrock_region_inference_from_env() -> None:
    """Test ChatAnthropicBedrock region inference from environment variables."""
    with MonkeyPatch().context() as m:
        m.delenv("AWS_DEFAULT_REGION", raising=False)
        m.setenv("AWS_REGION", "us-west-2")
        model = ChatAnthropicBedrock(  # type: ignore[call-arg]
            model=BEDROCK_MODEL_NAME,
            aws_access_key_id=SecretStr("test-key"),
            aws_secret_access_key=SecretStr("test-secret"),
        )
        client_params = model._client_params
        assert client_params["aws_region"] == "us-west-2"


def test_chat_anthropic_bedrock_region_inference_from_default_env() -> None:
    """Test ChatAnthropicBedrock region inference from AWS_DEFAULT_REGION."""
    with MonkeyPatch().context() as m:
        m.delenv("AWS_REGION", raising=False)
        m.setenv("AWS_DEFAULT_REGION", "eu-west-1")
        model = ChatAnthropicBedrock(  # type: ignore[call-arg]
            model=BEDROCK_MODEL_NAME,
            aws_access_key_id=SecretStr("test-key"),
            aws_secret_access_key=SecretStr("test-secret"),
        )
        client_params = model._client_params
        assert client_params["aws_region"] == "eu-west-1"


def test_chat_anthropic_bedrock_region_explicit_overrides_env() -> None:
    """Test explicit region_name parameter overrides environment variables."""
    with MonkeyPatch().context() as m:
        m.setenv("AWS_REGION", "us-west-2")
        m.setenv("AWS_DEFAULT_REGION", "eu-west-1")
        model = ChatAnthropicBedrock(  # type: ignore[call-arg]
            model=BEDROCK_MODEL_NAME,
            region_name="ap-southeast-1",
            aws_access_key_id=SecretStr("test-key"),
            aws_secret_access_key=SecretStr("test-secret"),
        )
        client_params = model._client_params
        assert client_params["aws_region"] == "ap-southeast-1"


@pytest.mark.parametrize(
    "model_name",
    [
        "anthropic.claude-haiku-4-5-20251001-v1:0",
        "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    ],
)
def test_model_profile(model_name: str) -> None:
    """Test that ChatAnthropicBedrock model profile lookup handles various formats."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=model_name,
        region_name="us-east-1",
    )
    assert model.profile
    assert "max_input_tokens" in model.profile


@pytest.mark.parametrize(
    ("model_name", "system_messages", "tools"),
    [
        ("global.anthropic.claude-sonnet-5-5", True, True),
        ("us.anthropic.claude-opus-5-5", True, True),
        ("eu.anthropic.claude-haiku-5-5", True, True),
        ("anthropic.claude-opus-4-8", True, True),
        ("anthropic.claude-sonnet-5", True, False),
        ("in.anthropic.claude-sonnet-5", True, False),
        ("global.anthropic.claude-opus-4-7", None, None),
        ("anthropic.claude-sonnet-4-6", None, None),
    ],
)
def test_model_profile_mid_conversation_support(
    model_name: str, system_messages: bool | None, tools: bool | None
) -> None:
    """The profile declares which mid-conversation changes Bedrock accepts."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=model_name,
        region_name="us-east-1",
    )
    assert model.profile is not None
    assert model.profile.get("mid_conversation_system_messages") is system_messages
    assert model.profile.get("mid_conversation_tools") is tools


def test_mid_conversation_support_matches_langchain_anthropic() -> None:
    """Each Bedrock Claude ID declares what the same model declares first-party.

    Catches a region-prefixed ID added by a profile refresh without its
    augmentations.
    """
    keys = ("mid_conversation_system_messages", "mid_conversation_tools")
    checked = 0
    for model_id, profile in BEDROCK_PROFILES.items():
        _, is_claude, name = model_id.partition("anthropic.")
        canonical = ANTHROPIC_PROFILES.get(re.sub(r"-v\d+(:\d+)?$", "", name))
        if not is_claude or canonical is None:
            continue
        for key in keys:
            assert profile.get(key) == canonical.get(key), (model_id, key)
        checked += 1
    assert checked


def test_mid_conversation_tool_addition_sent_in_place() -> None:
    """A supported model sends a tool-adding system message where it sits."""
    tool_addition = {
        "type": "tool_addition",
        "tool": {
            "type": "tool_definition",
            "definition": {
                "name": "convert_currency",
                "description": "Convert an amount between currencies.",
                "input_schema": {
                    "type": "object",
                    "properties": {"amount": {"type": "number"}},
                    "required": ["amount"],
                },
            },
        },
    }
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model="global.anthropic.claude-sonnet-5-5",
        region_name="us-east-1",
    )
    payload = model._get_request_payload(
        [
            SystemMessage("You are a finance assistant."),
            HumanMessage("Convert 10 USD to EUR."),
            SystemMessage([tool_addition]),
        ]
    )
    assert payload["system"] == "You are a finance assistant."
    assert payload["messages"][-1] == {"role": "system", "content": [tool_addition]}
    assert payload["betas"] == ["inline-tools-2026-09-15"]


def test_chat_anthropic_bedrock_guardrail_config_sets_headers() -> None:
    """Test guardrail_config is translated into extra_headers in the payload."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        guardrail_config={
            "guardrailIdentifier": "gr-abc123",
            "guardrailVersion": "1",
            "trace": "enabled",
        },
    )
    payload = model._get_request_payload([HumanMessage(content="hello")], stop=None)
    headers = payload["extra_headers"]
    assert headers["X-Amzn-Bedrock-GuardrailIdentifier"] == "gr-abc123"
    assert headers["X-Amzn-Bedrock-GuardrailVersion"] == "1"
    assert headers["X-Amzn-Bedrock-Trace"] == "ENABLED"


def test_chat_anthropic_bedrock_guardrail_config_without_trace() -> None:
    """Test the trace header is omitted when `trace` is not configured."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        guardrail_config={
            "guardrailIdentifier": "gr-abc123",
            "guardrailVersion": "2",
        },
    )
    payload = model._get_request_payload([HumanMessage(content="hello")], stop=None)
    headers = payload["extra_headers"]
    assert headers["X-Amzn-Bedrock-GuardrailVersion"] == "2"
    assert "X-Amzn-Bedrock-Trace" not in headers


def test_chat_anthropic_bedrock_no_guardrail_config_no_headers() -> None:
    """Test that without guardrail_config no extra_headers are added."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
    )
    payload = model._get_request_payload([HumanMessage(content="hello")], stop=None)
    assert "extra_headers" not in payload


def test_chat_anthropic_bedrock_guardrail_config_merges_default_headers() -> None:
    """Test guardrail headers merge with existing extra_headers."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        guardrail_config={
            "guardrailIdentifier": "gr-abc123",
            "guardrailVersion": "3",
        },
    )
    payload = model._get_request_payload(
        [HumanMessage(content="hello")],
        stop=None,
        extra_headers={"X-Custom": "keep-me"},
    )
    headers = payload["extra_headers"]
    assert headers["X-Custom"] == "keep-me"
    assert headers["X-Amzn-Bedrock-GuardrailIdentifier"] == "gr-abc123"
    assert headers["X-Amzn-Bedrock-GuardrailVersion"] == "3"


def test_chat_anthropic_bedrock_guardrail_config_requires_both_keys() -> None:
    """Test incomplete guardrail_config fails eagerly at construction."""
    with pytest.raises(ValueError, match="guardrailVersion"):
        ChatAnthropicBedrock(  # type: ignore[call-arg]
            model=BEDROCK_MODEL_NAME,
            region_name="us-east-1",
            guardrail_config={"guardrailIdentifier": "gr-abc123"},
        )


def test_chat_anthropic_bedrock_guardrails_alias() -> None:
    """Test the `guardrails` alias for parity with `ChatBedrockConverse`."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        guardrails={
            "guardrailIdentifier": "gr-abc123",
            "guardrailVersion": "1",
        },
    )
    assert model.guardrail_config is not None
    payload = model._get_request_payload([HumanMessage(content="hello")], stop=None)
    assert payload["extra_headers"]["X-Amzn-Bedrock-GuardrailIdentifier"] == "gr-abc123"


def test_chat_anthropic_bedrock_per_request_guardrail_override() -> None:
    """Test invoke-level guardrail_config overrides the instance default."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        guardrail_config={
            "guardrailIdentifier": "gr-default",
            "guardrailVersion": "1",
        },
    )
    payload = model._get_request_payload(
        [HumanMessage(content="hello")],
        stop=None,
        guardrail_config={
            "guardrailIdentifier": "gr-override",
            "guardrailVersion": "5",
            "trace": "disabled",
        },
    )
    headers = payload["extra_headers"]
    assert headers["X-Amzn-Bedrock-GuardrailIdentifier"] == "gr-override"
    assert headers["X-Amzn-Bedrock-GuardrailVersion"] == "5"
    assert headers["X-Amzn-Bedrock-Trace"] == "DISABLED"


def test_chat_anthropic_bedrock_per_request_guardrail_no_default() -> None:
    """Test per-request guardrail works without an instance-level default."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
    )
    payload = model._get_request_payload(
        [HumanMessage(content="hello")],
        stop=None,
        guardrail_config={
            "guardrailIdentifier": "gr-adhoc",
            "guardrailVersion": "3",
        },
    )
    headers = payload["extra_headers"]
    assert headers["X-Amzn-Bedrock-GuardrailIdentifier"] == "gr-adhoc"
    assert headers["X-Amzn-Bedrock-GuardrailVersion"] == "3"


def test_chat_anthropic_bedrock_drops_unsupported_beta_from_tool_search() -> None:
    """Tool-search tools must not forward `advanced-tool-use-2025-11-20`.

    Regression test for #1226: `langchain-anthropic` auto-appends that
    first-party beta when a tool-search tool is bound, and Bedrock's
    `InvokeModel` API rejects it with a 400.
    """
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-west-2",
    )
    bound = model.bind_tools(
        [{"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}]
    )
    with pytest.warns(UserWarning, match="advanced-tool-use-2025-11-20"):
        payload = model._get_request_payload(  # type: ignore[attr-defined]
            [HumanMessage(content="What's the weather in Paris?")],
            **bound.kwargs,  # type: ignore[attr-defined]
        )
    assert "advanced-tool-use-2025-11-20" not in payload.get("betas", [])


def test_chat_anthropic_bedrock_keeps_supported_betas() -> None:
    """Betas Bedrock supports pass through unchanged, without a warning."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        betas=["context-1m-2025-08-07", "tool-search-tool-2025-10-19"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        payload = model._get_request_payload([HumanMessage(content="hello")], stop=None)
    assert payload["betas"] == ["context-1m-2025-08-07", "tool-search-tool-2025-10-19"]


def test_chat_anthropic_bedrock_keeps_computer_use_context_betas() -> None:
    """The 2025-11-24 computer-use and context-management betas pass through.

    Bedrock documents `computer-use-2025-11-24` for Opus 4.5 and
    `context-management-2025-06-27` for the memory tool on Sonnet 4.5 /
    Haiku 4.5; dropping them loses the header those tools require.
    """
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        betas=["computer-use-2025-11-24", "context-management-2025-06-27"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        payload = model._get_request_payload([HumanMessage(content="hello")], stop=None)
    assert payload["betas"] == [
        "computer-use-2025-11-24",
        "context-management-2025-06-27",
    ]


def test_chat_anthropic_bedrock_keeps_thinking_binding_beta() -> None:
    """The thinking-binding-controls beta passes through without a warning.

    Reported on PR #1400: it is passed with adaptive thinking
    `block_binding` settings on Sonnet/Haiku 5 models, and Bedrock's
    `InvokeModel` accepts it today; dropping it sends `block_binding`
    without the beta that enables it.
    """
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        betas=["thinking-binding-controls-2026-08-01"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        payload = model._get_request_payload([HumanMessage(content="hello")], stop=None)
    assert payload["betas"] == ["thinking-binding-controls-2026-08-01"]


def test_chat_anthropic_bedrock_filters_mixed_betas() -> None:
    """Only the unsupported betas are dropped from a mixed list."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
    )
    with pytest.warns(UserWarning, match="advanced-tool-use-2025-11-20"):
        payload = model._get_request_payload(
            [HumanMessage(content="hello")],
            stop=None,
            betas=["advanced-tool-use-2025-11-20", "interleaved-thinking-2025-05-14"],
        )
    assert payload["betas"] == ["interleaved-thinking-2025-05-14"]


def test_chat_anthropic_bedrock_filters_beta_header() -> None:
    """An `anthropic-beta` extra header is filtered the same way."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
    )
    with pytest.warns(UserWarning, match="mcp-client-2025-11-20"):
        payload = model._get_request_payload(
            [HumanMessage(content="hello")],
            stop=None,
            extra_headers={
                "anthropic-beta": "computer-use-2025-01-24,mcp-client-2025-11-20"
            },
        )
    assert payload["extra_headers"]["anthropic-beta"] == "computer-use-2025-01-24"


def test_chat_anthropic_bedrock_per_request_guardrail_validates() -> None:
    """Test incomplete per-request guardrail_config raises ValueError."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
    )
    with pytest.raises(ValueError, match="guardrailVersion"):
        model._get_request_payload(
            [HumanMessage(content="hello")],
            stop=None,
            guardrail_config={"guardrailIdentifier": "gr-abc123"},
        )


def _built_request_ua(client: object) -> str:
    """Read the wire ``user-agent`` header off an anthropic SDK client."""
    from anthropic._models import FinalRequestOptions

    req = client._build_request(  # type: ignore[attr-defined]
        FinalRequestOptions(method="post", url="/v1/messages", json_data={})
    )
    return req.headers["user-agent"]


def test_chat_anthropic_bedrock_user_agent_tagged() -> None:
    """The sync/async clients carry the langchain-aws source tag on the wire UA,
    with the SDK's own ``AnthropicBedrock`` prefix preserved."""
    from langchain_aws._version import FRAMEWORK_UA_TOKEN

    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        aws_access_key_id=SecretStr("test-key"),
        aws_secret_access_key=SecretStr("test-secret"),
    )
    for client in (model._client, model._async_client):
        ua = _built_request_ua(client)
        assert ua.endswith(f" {FRAMEWORK_UA_TOKEN}")
        assert "AnthropicBedrock/Python" in ua


def test_chat_anthropic_bedrock_user_agent_respects_caller_header() -> None:
    """A caller-supplied ``User-Agent`` gets the tag appended, not overwritten."""
    from langchain_aws._version import FRAMEWORK_UA_TOKEN

    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
        aws_access_key_id=SecretStr("test-key"),
        aws_secret_access_key=SecretStr("test-secret"),
        default_headers={"User-Agent": "MyApp/1.0"},
    )
    ua = _built_request_ua(model._client)
    assert ua == f"MyApp/1.0 {FRAMEWORK_UA_TOKEN}"


def _message_stop_event(**extra: object) -> RawMessageStopEvent:
    return RawMessageStopEvent.model_validate({"type": "message_stop", **extra})


def test_chat_anthropic_bedrock_stream_keeps_guardrail_result() -> None:
    """The guardrail result on `message_stop` becomes a trailing chunk."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
    )
    trace = {"guardrail": {"actionReason": "Guardrail blocked."}}
    event = _message_stop_event(
        **{
            "amazon-bedrock-guardrailAction": "INTERVENED",
            "amazon-bedrock-trace": trace,
        }
    )

    chunk, _ = model._make_message_chunk_from_anthropic_event(
        event, coerce_content_to_string=True
    )

    assert isinstance(chunk, AIMessageChunk)
    assert chunk.response_metadata == {
        "amazon-bedrock-guardrailAction": "INTERVENED",
        "amazon-bedrock-trace": trace,
    }


def test_chat_anthropic_bedrock_stream_guardrail_result_merges_with_stop_reason() -> (
    None
):
    """The aggregated message keeps `stop_reason` and the guardrail result."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
    )
    delta = AIMessageChunk(content="", response_metadata={"stop_reason": "end_turn"})
    event = _message_stop_event(**{"amazon-bedrock-guardrailAction": "INTERVENED"})

    chunk, _ = model._make_message_chunk_from_anthropic_event(
        event, coerce_content_to_string=True
    )
    assert chunk is not None
    merged = delta + chunk

    assert merged.response_metadata["stop_reason"] == "end_turn"
    assert merged.response_metadata["amazon-bedrock-guardrailAction"] == "INTERVENED"


def test_chat_anthropic_bedrock_stream_guardrail_result_without_stream_usage() -> None:
    """The guardrail result does not depend on `stream_usage`."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
    )
    event = _message_stop_event(**{"amazon-bedrock-guardrailAction": "NONE"})

    chunk, _ = model._make_message_chunk_from_anthropic_event(
        event, stream_usage=False, coerce_content_to_string=False
    )

    assert chunk is not None
    assert chunk.content == []
    assert chunk.response_metadata == {"amazon-bedrock-guardrailAction": "NONE"}


def test_chat_anthropic_bedrock_stream_message_stop_without_guardrail_result() -> None:
    """No guardrail configured: `message_stop` yields an empty final chunk."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
    )

    chunk, _ = model._make_message_chunk_from_anthropic_event(
        _message_stop_event(), coerce_content_to_string=True
    )

    assert chunk is not None
    assert chunk.content == ""
    assert chunk.chunk_position == "last"
    assert not set(chunk.response_metadata) & {
        "amazon-bedrock-guardrailAction",
        "amazon-bedrock-trace",
    }


def test_chat_anthropic_bedrock_stream_message_delta_is_not_last() -> None:
    """`message_delta` isn't the final chunk: `message_stop` follows on Bedrock."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
    )
    event = RawMessageDeltaEvent.model_validate(
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 3},
        }
    )

    chunk, _ = model._make_message_chunk_from_anthropic_event(
        event, coerce_content_to_string=True
    )

    assert chunk is not None
    assert chunk.response_metadata["stop_reason"] == "end_turn"
    assert chunk.chunk_position is None


def _message_delta_event(usage: dict) -> RawMessageDeltaEvent:
    return RawMessageDeltaEvent.model_validate(
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": usage,
        }
    )


def test_chat_anthropic_bedrock_stream_message_delta_reports_reasoning_tokens() -> None:
    """Thinking tokens on `message_delta` are reported as reasoning tokens."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
    )
    event = _message_delta_event(
        {
            "input_tokens": 85,
            "output_tokens": 188,
            "output_tokens_details": {"thinking_tokens": 180},
        }
    )

    chunk, _ = model._make_message_chunk_from_anthropic_event(
        event, coerce_content_to_string=True
    )

    assert chunk is not None
    assert chunk.usage_metadata == {
        "input_tokens": 0,
        "output_tokens": 188,
        "total_tokens": 188,
        "output_token_details": {"reasoning": 180},
    }


def test_chat_anthropic_bedrock_stream_message_delta_without_reasoning_tokens() -> None:
    """Without thinking tokens, `message_delta` usage has no output details."""
    model = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=BEDROCK_MODEL_NAME,
        region_name="us-east-1",
    )
    event = _message_delta_event({"input_tokens": 85, "output_tokens": 188})

    chunk, _ = model._make_message_chunk_from_anthropic_event(
        event, coerce_content_to_string=True
    )

    assert chunk is not None
    assert chunk.usage_metadata == {
        "input_tokens": 0,
        "output_tokens": 188,
        "total_tokens": 188,
    }


class _Answer(BaseModel):
    """The numeric answer."""

    value: int


def _structured_output_call(
    model: str,
    message: AIMessage,
    *,
    include_raw: bool = False,
    method: str = "function_calling",
    **model_kwargs: Any,
) -> tuple[Any, dict[str, Any]]:
    """Invoke `with_structured_output` with `_generate` stubbed to return `message`.

    Returns the result and the keyword arguments `_generate` received.
    """
    llm = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model=model, region_name="us-east-1", **model_kwargs
    )
    reply = ChatResult(generations=[ChatGeneration(message=message)])
    with patch.object(ChatAnthropicBedrock, "_generate", return_value=reply) as gen:
        structured = llm.with_structured_output(
            _Answer,
            include_raw=include_raw,
            method=method,  # type: ignore[arg-type]
        )
        result = structured.invoke("6 * 7?")
    return result, dict(gen.call_args.kwargs)


_TOOL_CALL = AIMessage(
    content="",
    tool_calls=[{"name": "_Answer", "args": {"value": 42}, "id": "toolu_1"}],
)


@pytest.mark.parametrize(
    "model",
    [
        "global.anthropic.claude-sonnet-5-5",
        "us.anthropic.claude-opus-5-5",
        "global.anthropic.claude-fable-5-1",
    ],
)
def test_structured_output_does_not_force_tool_for_unsupported_prefixed_ids(
    model: str,
) -> None:
    with pytest.warns(UserWarning, match="forced tool calling"):
        result, kwargs = _structured_output_call(model, _TOOL_CALL)
    assert "tool_choice" not in kwargs
    assert [tool["name"] for tool in kwargs["tools"]] == ["_Answer"]
    assert result == _Answer(value=42)


def test_structured_output_still_forces_tool_for_supported_models() -> None:
    _, kwargs = _structured_output_call("global.anthropic.claude-sonnet-5", _TOOL_CALL)
    assert kwargs["tool_choice"] == {"type": "tool", "name": "_Answer"}


def test_structured_output_unforced_raises_on_prose() -> None:
    with pytest.warns(UserWarning), pytest.raises(OutputParserException):
        _structured_output_call(
            "global.anthropic.claude-sonnet-5-5", AIMessage(content="Forty-two.")
        )


def test_structured_output_unforced_include_raw() -> None:
    with pytest.warns(UserWarning):
        result, _ = _structured_output_call(
            "global.anthropic.claude-sonnet-5-5", _TOOL_CALL, include_raw=True
        )
    assert result["parsed"] == _Answer(value=42)
    assert result["parsing_error"] is None
    assert result["raw"].tool_calls[0]["name"] == "_Answer"


def test_structured_output_json_schema_unchanged_for_unsupported_ids() -> None:
    _, kwargs = _structured_output_call(
        "global.anthropic.claude-sonnet-5-5",
        AIMessage(content='{"value": 42}'),
        method="json_schema",
    )
    assert "tool_choice" not in kwargs
    assert "output_config" in kwargs


def test_bind_tools_forced_choice_passed_through_for_unsupported_ids() -> None:
    llm = ChatAnthropicBedrock(  # type: ignore[call-arg]
        model="global.anthropic.claude-sonnet-5-5", region_name="us-east-1"
    )
    bound = llm.bind_tools([_Answer], tool_choice="any")
    assert cast(RunnableBinding, bound).kwargs["tool_choice"] == {"type": "any"}
