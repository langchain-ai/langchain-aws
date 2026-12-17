"""Anthropic Bedrock chat models."""

import os
import warnings
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from operator import itemgetter
from typing import Any, Literal, cast

import anthropic
from anthropic import (
    AnthropicBedrock,
    AnthropicBedrockMantle,
    AsyncAnthropicBedrock,
    AsyncAnthropicBedrockMantle,
)
from langchain_anthropic.chat_models import (
    AnthropicTool,
    ChatAnthropic,
    convert_to_anthropic_tool,
)
from langchain_core.language_models import (
    LanguageModelInput,
    ModelProfile,
    ModelProfileRegistry,
)
from langchain_core.language_models.chat_models import LangSmithParams
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.messages.ai import InputTokenDetails, UsageMetadata
from langchain_core.output_parsers.base import OutputParserLike
from langchain_core.output_parsers.openai_tools import (
    JsonOutputKeyToolsParser,
    PydanticToolsParser,
)
from langchain_core.runnables import Runnable, RunnableMap, RunnablePassthrough
from langchain_core.tools import BaseTool
from langchain_core.utils import secret_from_env
from langchain_core.utils.pydantic import is_basemodel_subclass
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from typing_extensions import Self

from langchain_aws._version import _add_langchain_aws_version, _tag_user_agent
from langchain_aws.chat_models._anthropic_utils import _create_bedrock_client_params
from langchain_aws.data._profiles import _PROFILES
from langchain_aws.utils import (
    _MANTLE_GUARDRAILS_ERR_MSG,
    MODEL_ID_GEO_PREFIXES,
    _check_no_mantle_guardrail_headers,
    forced_tool_choice_unsupported,
)

_MODEL_PROFILES = cast("ModelProfileRegistry", _PROFILES)

_GUARDRAIL_RESULT_KEYS = ("amazon-bedrock-guardrailAction", "amazon-bedrock-trace")
"""Guardrail result fields Bedrock adds to an `InvokeModel` response."""

_BEDROCK_SUPPORTED_BETAS: frozenset[str] = frozenset(
    {
        # Anthropic betas that Amazon Bedrock's `InvokeModel` API accepts,
        # per the AWS Bedrock documentation for Claude models. Betas added
        # automatically by `langchain-anthropic` for the first-party API
        # (e.g. `advanced-tool-use-2025-11-20`) are not necessarily in this
        # set; forwarding one makes Bedrock reject the whole request with
        # `400 {"message": "invalid beta flag"}`.
        "computer-use-2024-10-22",
        "computer-use-2025-01-24",
        "computer-use-2025-11-24",
        "context-1m-2025-08-07",
        "context-management-2025-06-27",
        "dev-full-thinking-2025-05-14",
        "effort-2025-11-24",
        "fine-grained-tool-streaming-2025-05-14",
        # Sent for models whose Bedrock profile declares mid-conversation
        # tool support (see `test_model_profile_mid_conversation_support`).
        "inline-tools-2026-09-15",
        "interleaved-thinking-2025-05-14",
        "mid-conversation-tool-changes-2026-07-01",
        "output-128k-2025-02-19",
        "prompt-caching-2024-07-31",
        "thinking-binding-controls-2026-08-01",
        "token-efficient-tools-2025-02-19",
        "tool-examples-2025-10-29",
        "tool-search-tool-2025-10-19",
    }
)
"""Betas supported by Bedrock's `InvokeModel` API for Claude models."""


def _filter_betas_for_bedrock(betas: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split `betas` into those Bedrock supports and those it rejects.

    Args:
        betas: Beta names collected for the request.

    Returns:
        A `(kept, dropped)` pair, each preserving the input order.
    """
    kept = [beta for beta in betas if beta in _BEDROCK_SUPPORTED_BETAS]
    dropped = [beta for beta in betas if beta not in _BEDROCK_SUPPORTED_BETAS]
    return kept, dropped


def _get_default_model_profile(model_name: str) -> ModelProfile:
    """Look up the default profile for a model ID."""
    default = _MODEL_PROFILES.get(model_name)
    if default is None:
        prefix, _, rest = model_name.partition(".")
        if rest and prefix.lower() in MODEL_ID_GEO_PREFIXES:
            default = _MODEL_PROFILES.get(rest)
    return (default or {}).copy()


def _guardrail_config_to_headers(
    guardrail_config: dict[str, Any] | None,
) -> dict[str, str]:
    """Translate a guardrail_config dict into Bedrock guardrail request headers.

    The native Bedrock ``InvokeModel`` / ``InvokeModelWithResponseStream`` APIs
    attach guardrails via HTTP headers instead of a request body field, so the
    Converse-style config is mapped onto those headers here.

    Args:
        guardrail_config: Dict with ``guardrailIdentifier``,
            ``guardrailVersion``, and optional ``trace``.

    Returns:
        Header dict; empty when no guardrail is configured.

    Raises:
        ValueError: If ``guardrail_config`` is missing
            ``guardrailIdentifier`` or ``guardrailVersion``.
    """
    if not guardrail_config:
        return {}
    identifier = guardrail_config.get("guardrailIdentifier")
    version = guardrail_config.get("guardrailVersion")
    if not identifier or not version:
        msg = (
            "guardrail_config requires both 'guardrailIdentifier' and "
            "'guardrailVersion'."
        )
        raise ValueError(msg)
    headers: dict[str, str] = {
        "X-Amzn-Bedrock-GuardrailIdentifier": str(identifier),
        "X-Amzn-Bedrock-GuardrailVersion": str(version),
    }
    if trace := guardrail_config.get("trace"):
        headers["X-Amzn-Bedrock-Trace"] = str(trace).upper()
    return headers


class ChatAnthropicBedrock(ChatAnthropic):
    """Anthropic Claude via AWS Bedrock.

    Uses the `AnthropicBedrock` clients in the `anthropic` SDK.

    See the [LangChain docs for `ChatAnthropic`](https://docs.langchain.com/oss/python/integrations/chat/anthropic)
    for tutorials, feature walkthroughs, and examples.

    See the [Claude Platform docs](https://platform.claude.com/docs/en/about-claude/models/overview)
    for a list of the latest models, their capabilities, and pricing.

    Example:
        ```python
        # pip install -U langchain-anthropic
        # export AWS_ACCESS_KEY_ID="your-access-key"
        # export AWS_SECRET_ACCESS_KEY="your-secret-key"
        # export AWS_REGION="us-east-1"  # or AWS_DEFAULT_REGION

        from langchain_anthropic import ChatAnthropicBedrock

        model = ChatAnthropicBedrock(
            model="us.anthropic.claude-sonnet-4-6",
            # other params...
        )
        ```

    Note:
        Any param which is not explicitly supported will be passed directly to
        [`AnthropicBedrock.messages.create(...)`](https://docs.anthropic.com/en/api/messages)
        each time the model is invoked.
    """

    model_config = ConfigDict(
        populate_by_name=True,
    )

    region_name: str | None = None
    """The aws region, e.g., `us-west-2`.

    Falls back to AWS_REGION or AWS_DEFAULT_REGION env variable or region specified in
    ~/.aws/config in case it is not provided here.
    """

    aws_access_key_id: SecretStr | None = Field(
        default_factory=secret_from_env("AWS_ACCESS_KEY_ID", default=None)
    )
    """AWS access key id.

    If provided, aws_secret_access_key must also be provided.
    If not specified, the default credential profile or, if on an EC2 instance,
    credentials from IMDS will be used.
    See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html

    If not provided, will be read from 'AWS_ACCESS_KEY_ID' environment variable.

    """

    aws_secret_access_key: SecretStr | None = Field(
        default_factory=secret_from_env("AWS_SECRET_ACCESS_KEY", default=None)
    )
    """AWS secret_access_key.

    If provided, aws_access_key_id must also be provided.
    If not specified, the default credential profile or, if on an EC2 instance,
    credentials from IMDS will be used.
    See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html

    If not provided, will be read from 'AWS_SECRET_ACCESS_KEY' environment variable.
    """

    aws_session_token: SecretStr | None = Field(
        default_factory=secret_from_env("AWS_SESSION_TOKEN", default=None)
    )
    """AWS session token.

    If provided, aws_access_key_id and aws_secret_access_key must
    also be provided. Not required unless using temporary credentials.
    See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html

    If not provided, will be read from 'AWS_SESSION_TOKEN' environment variable.
    """

    guardrail_config: dict[str, Any] | None = Field(default=None, alias="guardrails")
    """Configuration for an Amazon Bedrock Guardrail.

    The native Bedrock ``InvokeModel`` APIs used by the Anthropic SDK attach
    guardrails as HTTP request headers rather than a request body field, so
    this config is translated into ``X-Amzn-Bedrock-GuardrailIdentifier``,
    ``X-Amzn-Bedrock-GuardrailVersion`` and ``X-Amzn-Bedrock-Trace`` headers
    injected per-request via the SDK's ``extra_headers`` parameter.

    When set at construction, applies to every request as the default.
    Can be overridden per-request by passing ``guardrail_config=`` as an
    invoke kwarg (mirroring ``ChatBedrockConverse`` behaviour)::

        model.invoke("hello", guardrail_config={
            "guardrailIdentifier": "gr-other",
            "guardrailVersion": "2",
        })
    """

    @property
    def _llm_type(self) -> str:
        """Return type of chat model."""
        return "anthropic-bedrock-chat"

    @property
    def lc_secrets(self) -> dict[str, str]:
        """Return a mapping of secret keys to environment variables."""
        return {
            "aws_access_key_id": "AWS_ACCESS_KEY_ID",
            "aws_secret_access_key": "AWS_SECRET_ACCESS_KEY",
            "aws_session_token": "AWS_SESSION_TOKEN",
            "mcp_servers": "ANTHROPIC_MCP_SERVERS",
            "anthropic_api_key": "ANTHROPIC_API_KEY",
        }

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """Get the namespace of the LangChain object.

        Returns:
            `["langchain", "chat_models", "anthropic-bedrock"]`
        """
        return ["langchain", "chat_models", "anthropic_bedrock"]

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        """Override to inject additional Bedrock configs via ``extra_headers``."""

        req_guardrail = kwargs.pop("guardrail_config", None)
        guardrail = req_guardrail or self.guardrail_config

        payload = super()._get_request_payload(input_, stop=stop, **kwargs)

        # Bedrock's `InvokeModel` API rejects betas it does not support with
        # a 400, while `langchain-anthropic` auto-appends first-party betas
        # (e.g. `advanced-tool-use-2025-11-20` for tool-search tools) that
        # Bedrock does not accept. Keep only the supported allowlist.
        dropped_betas: list[str] = []
        if betas := payload.get("betas"):
            kept_betas, dropped = _filter_betas_for_bedrock(list(betas))
            dropped_betas.extend(dropped)
            if kept_betas:
                payload["betas"] = kept_betas
            else:
                del payload["betas"]
        extra_headers = payload.get("extra_headers") or {}
        if beta_header := extra_headers.get("anthropic-beta"):
            header_betas = [b.strip() for b in beta_header.split(",") if b.strip()]
            kept_header, dropped = _filter_betas_for_bedrock(header_betas)
            dropped_betas.extend(dropped)
            if kept_header:
                extra_headers["anthropic-beta"] = ",".join(kept_header)
                payload["extra_headers"] = extra_headers
            else:
                del extra_headers["anthropic-beta"]
                if extra_headers:
                    payload["extra_headers"] = extra_headers
                else:
                    payload.pop("extra_headers", None)
        if dropped_betas:
            warnings.warn(
                "Dropping beta(s) not supported by Amazon Bedrock's "
                f"InvokeModel API: {', '.join(sorted(set(dropped_betas)))}. "
                "See `_BEDROCK_SUPPORTED_BETAS` in langchain-aws for the "
                "supported allowlist.",
                stacklevel=2,
            )

        if guardrail:
            guardrail_headers = _guardrail_config_to_headers(guardrail)
            existing_extra = payload.get("extra_headers") or {}
            payload["extra_headers"] = {
                **existing_extra,
                **guardrail_headers,
            }

        return payload

    def with_structured_output(
        self,
        schema: dict | type,
        *,
        include_raw: bool = False,
        method: Literal["function_calling", "json_schema"] = "function_calling",
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict | BaseModel]:
        """Model wrapper that returns outputs formatted to match the given schema.

        Same as `ChatAnthropic.with_structured_output`, except that it also offers
        the schema tool without forcing it for Bedrock model IDs, such as
        `global.anthropic.claude-sonnet-5-5`, whose models reject forced tool use.
        Upstream only recognizes the unprefixed model names.

        Args:
            schema: The output schema (`dict`, `TypedDict`, or Pydantic `BaseModel`).
            include_raw: If `True`, return a dict with `'raw'`, `'parsed'`, and
                `'parsing_error'`.
            method: Structured output method (`'function_calling'` or
                `'json_schema'`).
            **kwargs: Additional keyword arguments forwarded to
                `ChatAnthropic.with_structured_output`.

        Returns:
            A `Runnable` producing output matching `schema`, or a dict with
            `'raw'`, `'parsed'`, and `'parsing_error'` when `include_raw` is `True`.
        """
        thinking_enabled = (self.thinking or {}).get("type") in ("enabled", "adaptive")
        if (
            method != "function_calling"
            or thinking_enabled
            or not forced_tool_choice_unsupported(self.model)
        ):
            return super().with_structured_output(
                schema, include_raw=include_raw, method=method, **kwargs
            )

        formatted_tool = cast(AnthropicTool, convert_to_anthropic_tool(schema))
        llm = self._get_llm_for_structured_output_when_thinking_is_enabled(
            schema, formatted_tool
        )
        output_parser: OutputParserLike
        if isinstance(schema, type) and is_basemodel_subclass(schema):
            output_parser = PydanticToolsParser(tools=[schema], first_tool_only=True)
        else:
            output_parser = JsonOutputKeyToolsParser(
                key_name=formatted_tool["name"], first_tool_only=True
            )
        if include_raw:
            parser_assign = RunnablePassthrough.assign(
                parsed=itemgetter("raw") | output_parser,
                parsing_error=lambda _: None,
            )
            parser_none = RunnablePassthrough.assign(parsed=lambda _: None)
            parser_with_fallback = parser_assign.with_fallbacks(
                [parser_none], exception_key="parsing_error"
            )
            return RunnableMap(raw=llm) | parser_with_fallback
        return llm | output_parser

    @cached_property
    def _client_params(self) -> dict[str, Any]:
        """Get client parameters for AnthropicBedrock."""
        region_name = (
            self.region_name
            or os.getenv("AWS_REGION")
            or os.getenv("AWS_DEFAULT_REGION")
            or None  # let boto3 resolve
        )
        return _create_bedrock_client_params(
            region_name=region_name,
            aws_access_key_id=self.aws_access_key_id,
            aws_secret_access_key=self.aws_secret_access_key,
            aws_session_token=self.aws_session_token,
            max_retries=self.max_retries,
            default_headers=self.default_headers,
            timeout=self.default_request_timeout,
        )

    @cached_property
    def _client(self) -> Any:  # type: ignore[type-arg]
        """Get synchronous AnthropicBedrock client."""
        client = AnthropicBedrock(**self._client_params)
        return client.with_options(
            default_headers=_tag_user_agent(
                self._client_params.get("default_headers"), client.user_agent
            )
        )

    @cached_property
    def _async_client(self) -> Any:  # type: ignore[type-arg]
        """Get asynchronous AnthropicBedrock client."""
        client = AsyncAnthropicBedrock(**self._client_params)
        return client.with_options(
            default_headers=_tag_user_agent(
                self._client_params.get("default_headers"), client.user_agent
            )
        )

    def _get_ls_params(
        self,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> LangSmithParams:
        """Get standard params for tracing."""
        params = self._get_invocation_params(stop=stop, **kwargs)
        ls_params = LangSmithParams(
            ls_provider="anthropic-bedrock",
            ls_model_name=params.get("model", self.model),
            ls_model_type="chat",
            ls_temperature=params.get("temperature", self.temperature),
        )
        if ls_max_tokens := params.get("max_tokens", self.max_tokens):
            ls_params["ls_max_tokens"] = ls_max_tokens
        if ls_stop := stop or params.get("stop", None):
            ls_params["ls_stop"] = ls_stop
        return ls_params

    @model_validator(mode="before")
    @classmethod
    def _set_anthropic_api_key(cls, values: dict[str, Any]) -> Any:
        if not values.get("anthropic_api_key"):
            values["anthropic_api_key"] = ""
        return values

    @model_validator(mode="after")
    def _set_model_profile(self) -> Self:
        """Set model profile if not overridden."""
        if self.profile is None:
            self.profile = _get_default_model_profile(self.model)
        if self.guardrail_config:
            _guardrail_config_to_headers(self.guardrail_config)
        _add_langchain_aws_version(self)
        return self

    def _make_message_chunk_from_anthropic_event(
        self,
        event: anthropic.types.RawMessageStreamEvent,
        *,
        stream_usage: bool = True,
        coerce_content_to_string: bool,
        block_start_event: anthropic.types.RawMessageStreamEvent | None = None,
    ) -> tuple[AIMessageChunk | None, anthropic.types.RawMessageStreamEvent | None]:
        """Override to capture Bedrock-specific stream metadata.

        Bedrock reports input_tokens on message_start (not message_delta),
        so we attach usage_metadata to the message_start chunk and zero out
        input_tokens on the message_delta chunk to avoid double-counting.

        When a guardrail is configured, Bedrock sends its result
        (`amazon-bedrock-guardrailAction` and `amazon-bedrock-trace`) on the
        final message_stop event, which `ChatAnthropic` ignores. We surface it as
        a trailing chunk so streamed responses carry the same `response_metadata`
        keys as `invoke`.
        """
        msg, block_start_event = super()._make_message_chunk_from_anthropic_event(
            event,
            stream_usage=stream_usage,
            coerce_content_to_string=coerce_content_to_string,
            block_start_event=block_start_event,
        )
        if event.type == "message_delta" and msg is not None:
            msg.chunk_position = None
        elif event.type == "message_stop":
            extra: dict[str, Any] = event.model_extra or {}
            guardrail_result = {
                key: extra[key] for key in _GUARDRAIL_RESULT_KEYS if key in extra
            }
            msg = AIMessageChunk(
                content="" if coerce_content_to_string else [],
                response_metadata=guardrail_result,
                chunk_position="last",
            )
            return msg, block_start_event
        if msg is None or not stream_usage:
            return msg, block_start_event

        if event.type == "message_start":
            usage = getattr(event.message, "usage", None)
            if usage is not None:
                input_token_details: dict = {
                    "cache_read": getattr(usage, "cache_read_input_tokens", None),
                    "cache_creation": getattr(
                        usage, "cache_creation_input_tokens", None
                    ),
                }
                input_tokens = (
                    (getattr(usage, "input_tokens", 0) or 0)
                    + (input_token_details["cache_read"] or 0)
                    + (input_token_details["cache_creation"] or 0)
                )
                msg.usage_metadata = UsageMetadata(
                    input_tokens=input_tokens,
                    output_tokens=0,
                    total_tokens=input_tokens,
                    input_token_details=InputTokenDetails(
                        **{
                            k: v
                            for k, v in input_token_details.items()
                            if v is not None
                        },
                    ),
                )
        elif event.type == "message_delta" and msg.usage_metadata is not None:
            output_tokens = msg.usage_metadata.get("output_tokens", 0)
            delta_usage = UsageMetadata(
                input_tokens=0,
                output_tokens=output_tokens,
                total_tokens=output_tokens,
            )
            # Keep reasoning (thinking) tokens reported by `ChatAnthropic`.
            if output_token_details := msg.usage_metadata.get("output_token_details"):
                delta_usage["output_token_details"] = output_token_details
            msg.usage_metadata = delta_usage

        return msg, block_start_event


_MANTLE_BASE_URL_TEMPLATE = "https://bedrock-mantle.{region}.api.aws/anthropic"


class ChatAnthropicMantle(ChatAnthropic):
    """Anthropic Claude via the Amazon Bedrock Mantle endpoint.

    Amazon Bedrock exposes the native Anthropic Messages API on the
    ``bedrock-mantle`` endpoint (``bedrock-mantle.{region}.api.aws/anthropic``).
    Because the wire format is the standard Anthropic Messages API, this
    integration is a thin subclass of
    [`ChatAnthropic`](https://docs.langchain.com/oss/python/integrations/chat/anthropic)
    (mirroring the ``AzureChatOpenAI`` pattern) that only resolves the Bedrock
    Mantle base URL and authentication; all chat behaviour (tool calling,
    structured output, streaming, tracing, thinking, multimodal) is inherited
    from ``ChatAnthropic`` and stays in sync with ``langchain-anthropic``.

    Uses the ``AnthropicBedrockMantle`` clients in the ``anthropic`` SDK, which
    support both authentication modes Mantle accepts:

    - **Amazon Bedrock API key** (bearer token), from ``bedrock_api_key`` or the
      ``AWS_BEARER_TOKEN_BEDROCK`` environment variable.
    - **AWS SigV4** with standard AWS credentials — explicit keys, a named
      profile, or the default credential chain (environment, instance profile,
      SSO, etc.).

    Note that if multiple credential sources are provided/available, the
    ``AnthropicBedrockMantle`` client resolves priority as follows:

    1. Explicit ``bedrock_api_key``
    2. Explicit ``aws_access_key_id``/``aws_secret_access_key``
    3. Explicit ``credentials_profile_name``
    4. ``AWS_BEARER_TOKEN_BEDROCK`` env variable
    5. Default AWS credential chain (SigV4)

    If you want to explicitly prioritize either API keys or SigV4, use
    ``auth_mode``. ``auth_mode="api_key"`` generally restores the
    key-over-credentials precedence used by ``ChatBedrockConverse`` and
    most of the other boto3-client based integrations.

    See the [Claude Platform docs](https://platform.claude.com/docs/en/about-claude/models/overview)
    for the latest models, their capabilities, and pricing.

    Example:
        ```python
        # pip install "langchain-aws[anthropic]"
        # export AWS_BEARER_TOKEN_BEDROCK="your-bedrock-api-key"
        # export AWS_REGION="us-east-1"

        from langchain_aws import ChatAnthropicMantle

        model = ChatAnthropicMantle(
            model="anthropic.claude-sonnet-5",
            region_name="us-east-1",
        )
        model.invoke("What is 2 + 2?")
        ```

    Note:
        This targets the ``bedrock-mantle`` endpoint. For Claude via
        ``bedrock-runtime`` with AWS SigV4 credentials and invocation logging,
        use ``ChatAnthropicBedrock`` instead.
    """

    model_config = ConfigDict(populate_by_name=True)

    region_name: str | None = None
    """AWS region for the Bedrock Mantle endpoint, e.g. ``us-east-1``.

    Falls back to the ``AWS_REGION`` or ``AWS_DEFAULT_REGION`` environment
    variable when not provided. Used to build the default ``base_url``.
    """

    bedrock_api_key: SecretStr | None = Field(
        default_factory=secret_from_env(
            ("AWS_BEARER_TOKEN_BEDROCK", "ANTHROPIC_AWS_API_KEY"), default=None
        )
    )
    """Amazon Bedrock API key used to authenticate to Mantle.

    If not provided, read from the ``AWS_BEARER_TOKEN_BEDROCK`` or
    ``ANTHROPIC_AWS_API_KEY`` environment variable (in that order). An
    explicitly passed key always selects bearer authentication; an
    environment-sourced key is outranked by explicitly passed SigV4
    credentials. See the class docstring for the full selection order.
    """

    aws_access_key_id: SecretStr | None = Field(
        default_factory=secret_from_env("AWS_ACCESS_KEY_ID", default=None)
    )
    """AWS access key id.

    If provided, aws_secret_access_key must also be provided.
    If not specified, the default credential profile or, if on an EC2 instance,
    credentials from IMDS will be used.
    See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html

    If not provided, will be read from 'AWS_ACCESS_KEY_ID' environment variable.

    """

    aws_secret_access_key: SecretStr | None = Field(
        default_factory=secret_from_env("AWS_SECRET_ACCESS_KEY", default=None)
    )
    """AWS secret_access_key.

    If provided, aws_access_key_id must also be provided.
    If not specified, the default credential profile or, if on an EC2 instance,
    credentials from IMDS will be used.
    See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html

    If not provided, will be read from 'AWS_SECRET_ACCESS_KEY' environment variable.
    """

    aws_session_token: SecretStr | None = Field(
        default_factory=secret_from_env("AWS_SESSION_TOKEN", default=None)
    )
    """AWS session token.

    If provided, aws_access_key_id and aws_secret_access_key must
    also be provided. Not required unless using temporary credentials.
    See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html

    If not provided, will be read from 'AWS_SESSION_TOKEN' environment variable.
    """

    credentials_profile_name: str | None = None
    """AWS profile name from ``~/.aws/credentials`` for SigV4 authentication."""

    auth_mode: Literal["auto", "api_key", "sigv4"] = "auto"
    """Which authentication mode to use with the Mantle request.

    - ``"auto"`` (default): Allow `AnthropicBedrockMantle` to decide the 
      credential source priority (see class docstring for details).
    - ``"api_key"``: always use bearer authentication. Raises if Bedrock
      API key is unavailable from either `bedrock_api_key`` or the environment.
    - ``"sigv4"``: always use AWS SigV4. Use this when the process environment 
      may carry ``AWS_BEARER_TOKEN_BEDROCK`` (e.g. shared containers) but requests 
      must be signed with the caller's AWS credentials.
    """

    @model_validator(mode="before")
    @classmethod
    def _resolve_gateway(cls, values: Any) -> Any:
        """Resolve explicit endpoints without inheriting LangSmith gateway routing."""
        if isinstance(values, dict) and not (
            values.get("base_url") or values.get("anthropic_api_url")
        ):
            values["base_url"] = os.getenv("ANTHROPIC_API_URL") or os.getenv(
                "ANTHROPIC_BASE_URL"
            )
        return values

    @model_validator(mode="before")
    @classmethod
    def _set_anthropic_api_key(cls, values: Any) -> Any:
        if isinstance(values, dict) and not values.get("anthropic_api_key"):
            values["anthropic_api_key"] = ""
        return values

    @model_validator(mode="before")
    @classmethod
    def _reject_guardrails(cls, values: Any) -> Any:
        # TODO: remove after Mantle adds guardrails support
        if isinstance(values, dict):
            if any(
                values.get(key) is not None
                for key in ("guardrail_config", "guardrails")
            ):
                raise ValueError(_MANTLE_GUARDRAILS_ERR_MSG)
            _check_no_mantle_guardrail_headers(values.get("default_headers"))
        return values

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        # TODO: remove after Mantle adds guardrails support
        if kwargs.get("guardrail_config") is not None:
            raise ValueError(_MANTLE_GUARDRAILS_ERR_MSG)
        _check_no_mantle_guardrail_headers(kwargs.get("extra_headers"))
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)

        if self.profile and self.profile.get("temperature") is False:
            extra_body = payload.get("extra_body") or {}
            ignored = []
            for key in ("temperature", "top_p", "top_k"):
                top_level = payload.pop(key, None)
                in_extra_body = extra_body.pop(key, None)
                if top_level is not None or in_extra_body is not None:
                    ignored.append(key)
            if "extra_body" in payload and not extra_body:
                del payload["extra_body"]
            if ignored:
                warnings.warn(
                    f"Model {self.model} does not support {' or '.join(ignored)}; "
                    f"ignoring the provided value{'s' if len(ignored) > 1 else ''}.",
                    stacklevel=2,
                )
        return payload

    def bind_tools(
        self,
        tools: Sequence[Mapping[str, Any] | type | Callable | BaseTool],
        *,
        tool_choice: dict[str, str] | str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        choice_type = (
            tool_choice.get("type") if isinstance(tool_choice, dict) else tool_choice
        )
        if choice_type not in (None, "auto", "none") and forced_tool_choice_unsupported(
            self.model
        ):
            if "ls_structured_output_format" not in kwargs:
                warnings.warn(
                    f"Model {self.model} does not support forced tool_choice; "
                    "using tool_choice 'auto' instead.",
                    stacklevel=2,
                )
            tool_choice = "auto"
        return super().bind_tools(tools, tool_choice=tool_choice, **kwargs)

    @model_validator(mode="after")
    def _validate_auth_mode(self) -> Self:
        if self.auth_mode == "api_key" and not self.bedrock_api_key:
            msg = (
                "auth_mode='api_key' requires a Bedrock API key. Set "
                "`bedrock_api_key`, or the AWS_BEARER_TOKEN_BEDROCK or "
                "ANTHROPIC_AWS_API_KEY environment variable."
            )
            raise ValueError(msg)
        if (
            self.auth_mode == "sigv4"
            and "bedrock_api_key" in self.model_fields_set
            and self.bedrock_api_key
        ):
            msg = (
                "auth_mode='sigv4' conflicts with an explicitly provided "
                "`bedrock_api_key`. Remove one of the two: a bearer key "
                "read from the environment is ignored under sigv4, but an "
                "explicit constructor argument is treated as a mistake."
            )
            raise ValueError(msg)
        return self

    @property
    def _client_params(self) -> dict[str, Any]:
        """Get client parameters for AnthropicBedrockMantle."""
        region_name = (
            self.region_name
            or os.getenv("AWS_REGION")
            or os.getenv("AWS_DEFAULT_REGION")
            or None  # SDK will resolve
        )
        client_params: dict[str, Any] = {
            "aws_region": region_name,
            "max_retries": self.max_retries,
            "default_headers": (self.default_headers or None),
        }
        if self.anthropic_api_url and "api.anthropic.com" not in self.anthropic_api_url:
            client_params["base_url"] = self.anthropic_api_url
        explicit_sigv4_credentials = (
            "credentials_profile_name" in self.model_fields_set
            and bool(self.credentials_profile_name)
        ) or (
            bool({"aws_access_key_id", "aws_secret_access_key"} & self.model_fields_set)
            and self.aws_access_key_id is not None
            and self.aws_secret_access_key is not None
        )
        if (
            self.bedrock_api_key
            and self.auth_mode != "sigv4"
            and (
                self.auth_mode == "api_key"
                or "bedrock_api_key" in self.model_fields_set
                or not explicit_sigv4_credentials
            )
        ):
            client_params["api_key"] = self.bedrock_api_key.get_secret_value()
        if self.auth_mode != "api_key":
            if self.aws_access_key_id:
                client_params["aws_access_key"] = (
                    self.aws_access_key_id.get_secret_value()
                )
            if self.aws_secret_access_key:
                client_params["aws_secret_key"] = (
                    self.aws_secret_access_key.get_secret_value()
                )
            if self.aws_session_token:
                client_params["aws_session_token"] = (
                    self.aws_session_token.get_secret_value()
                )
            if self.credentials_profile_name:
                client_params["aws_profile"] = self.credentials_profile_name
        timeout = self.default_request_timeout
        if isinstance(timeout, anthropic.Timeout) or (
            timeout is not None and timeout > 0
        ):
            client_params["timeout"] = timeout
        return client_params

    def _pin_client_auth_mode(self, client: Any) -> Any:
        if self.auth_mode == "sigv4":
            if not hasattr(client, "_use_sigv4"):
                msg = (
                    "Unable to set `_use_sigv4` on the AnthropicBedrockMantle client, "
                    "which may not longer expose it. Please pin `anthropic` to a "
                    "compatible version and file a bug report to the langchain-aws "
                    "repository."
                )
                raise RuntimeError(msg)
            if not client._use_sigv4:
                client._use_sigv4 = True
                client.api_key = None
        return client

    @cached_property
    def _client(self) -> Any:  # type: ignore[type-arg]
        """Get synchronous AnthropicBedrockMantle client."""
        client = AnthropicBedrockMantle(**self._client_params)
        client = client.with_options(
            default_headers=_tag_user_agent(
                self._client_params.get("default_headers"), client.user_agent
            )
        )
        return self._pin_client_auth_mode(client)

    @cached_property
    def _async_client(self) -> Any:  # type: ignore[type-arg]
        """Get asynchronous AnthropicBedrockMantle client."""
        client = AsyncAnthropicBedrockMantle(**self._client_params)
        client = client.with_options(
            default_headers=_tag_user_agent(
                self._client_params.get("default_headers"), client.user_agent
            )
        )
        return self._pin_client_auth_mode(client)

    @model_validator(mode="after")
    def _set_model_profile(self) -> Self:
        """Resolve the model profile and record the langchain-aws version."""
        if self.profile is None:
            self.profile = _get_default_model_profile(self.model)
        _add_langchain_aws_version(self)
        return self

    @property
    def _llm_type(self) -> str:
        """Return type of chat model."""
        return "anthropic-mantle-chat"

    @property
    def lc_secrets(self) -> dict[str, str]:
        """Return a mapping of secret field names to environment variables."""
        return {
            "bedrock_api_key": "AWS_BEARER_TOKEN_BEDROCK",
            "aws_access_key_id": "AWS_ACCESS_KEY_ID",
            "aws_secret_access_key": "AWS_SECRET_ACCESS_KEY",
            "aws_session_token": "AWS_SESSION_TOKEN",
        }

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """Return whether this class is LangChain-serializable.

        ``False`` because this partner class is not registered in
        ``langchain-core``'s deserialization allowlist, so a dumped instance
        cannot be round-tripped via ``langchain_core.load.load``. The
        ``ChatAnthropic`` base returns ``True``, so this override is required.
        """
        return False

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """Get the namespace of the LangChain object.

        Returns:
            `["langchain", "chat_models", "anthropic_mantle"]`
        """
        return ["langchain", "chat_models", "anthropic_mantle"]

    def _get_ls_params(
        self,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> LangSmithParams:
        """Get standard params for tracing."""
        params = self._get_invocation_params(stop=stop, **kwargs)
        ls_params = LangSmithParams(
            ls_provider="anthropic-mantle",
            ls_model_name=params.get("model", self.model),
            ls_model_type="chat",
            ls_temperature=params.get("temperature", self.temperature),
        )
        if ls_max_tokens := params.get("max_tokens", self.max_tokens):
            ls_params["ls_max_tokens"] = ls_max_tokens
        if ls_stop := stop or params.get("stop", None):
            ls_params["ls_stop"] = ls_stop
        return ls_params
