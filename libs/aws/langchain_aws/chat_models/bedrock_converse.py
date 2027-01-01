import base64
import copy
import functools
import hashlib
import json
import logging
import re
import warnings
from operator import itemgetter
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
)

from botocore.exceptions import ClientError
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.exceptions import ContextOverflowError, OutputParserException
from langchain_core.language_models import (
    BaseChatModel,
    LanguageModelInput,
    ModelProfile,
    ModelProfileRegistry,
)
from langchain_core.language_models.base import LangSmithParams
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    BaseMessageChunk,
    HumanMessage,
    HumanMessageChunk,
    SystemMessage,
    ToolCall,
    ToolMessage,
    is_data_content_block,
    merge_message_runs,
)
from langchain_core.messages import content as types
from langchain_core.messages.ai import (
    AIMessageChunk,
    InputTokenDetails,
    OutputTokenDetails,
    UsageMetadata,
)
from langchain_core.messages.tool import tool_call as create_tool_call
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.output_parsers.base import OutputParserLike
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import (
    AddableDict,
    Runnable,
    RunnableGenerator,
    RunnableLambda,
    RunnableMap,
    RunnablePassthrough,
)
from langchain_core.tools import BaseTool
from langchain_core.utils import get_pydantic_field_names, secret_from_env
from langchain_core.utils._gateway import _apply_gateway_config, _gateway_headers
from langchain_core.utils.function_calling import (
    convert_to_openai_function,
    convert_to_openai_tool,
)
from langchain_core.utils.json import parse_partial_json
from langchain_core.utils.pydantic import TypeBaseModel, is_basemodel_subclass
from langchain_core.utils.utils import _build_model_kwargs
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    model_validator,
)
from typing_extensions import Self

from langchain_aws._version import _add_langchain_aws_version
from langchain_aws.chat_models._compat import _convert_from_v1_to_converse
from langchain_aws.data._profiles import _PROFILES
from langchain_aws.function_calling import (
    ToolsOutputParser,
    _RepairingJsonOutputKeyToolsParser,
    _RepairingPydanticToolsParser,
)
from langchain_aws.tools.nova_tools import NovaSystemTool
from langchain_aws.utils import (
    MODEL_ID_GEO_PREFIXES,
    count_tokens_api_supported_for_model,
    create_aws_client,
    forced_tool_choice_unsupported,
    parse_model_provider,
    reasoning_effort_additional_fields,
    thinking_enabled_in_params,
    thinking_forced_tool_use_unsupported,
    thinking_in_params,
    trim_message_whitespace,
)

logger = logging.getLogger(__name__)

# Members of the Converse `ContentBlock` union, plus `json` from
# `ToolResultContentBlock` because this module builds tool result content with
# the same helper. Native Bedrock blocks reach us wrapped as `non_standard`
# whenever langchain-core has no matching content block type.
#
# Keep in sync with the botocore `bedrock-runtime` service model; a member
# missing here is silently dropped from assistant turns.
# `test__bedrock_content_block_keys_match_botocore` fails when the two drift.
_BEDROCK_CONTENT_BLOCK_KEYS = frozenset(
    {
        "audio",
        "cachePoint",
        "citationsContent",
        "document",
        "guardContent",
        "image",
        "json",
        "reasoningContent",
        "searchResult",
        "text",
        "toolAddition",
        "toolRemoval",
        "toolResult",
        "toolUse",
        "video",
    }
)

_MAX_CACHE_POINTS = 4
_MEDIA_BLOCK_KEYS = ("document", "image", "video", "audio")
_ANTHROPIC_CACHEABLE_DOCUMENT_FORMATS = frozenset({"pdf"})
_NOVA_CACHEABLE_DOCUMENT_FORMATS = frozenset({"xlsx", "txt", "csv"})
_MODEL_PROFILES = cast("ModelProfileRegistry", _PROFILES)


def _get_default_model_profile(model_name: str) -> ModelProfile:
    default = _MODEL_PROFILES.get(model_name) or {}
    return default.copy()


def _infer_region_name_from_client(client: Optional[Any]) -> Optional[str]:
    try:
        if (
            client is not None
            and hasattr(client, "meta")
            and hasattr(client.meta, "region_name")
        ):
            return client.meta.region_name
        else:
            return None
    except (AttributeError, TypeError):
        return None


_BM = TypeVar("_BM", bound=BaseModel)

EMPTY_CONTENT = "."

MIME_TO_FORMAT = {
    # Image formats
    "image/png": "png",
    "image/jpeg": "jpeg",
    "image/gif": "gif",
    "image/webp": "webp",
    # File formats
    "application/pdf": "pdf",
    "text/csv": "csv",
    "application/msword": "doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.ms-excel": "xls",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "text/html": "html",
    "text/plain": "txt",
    "text/markdown": "md",
    # Video formats
    "video/x-matroska": "mkv",
    "video/quicktime": "mov",
    "video/mp4": "mp4",
    "video/webm": "webm",
    "video/x-flv": "flv",
    "video/mpeg": "mpeg",
    "video/x-ms-wmv": "wmv",
    "video/3gpp": "three_gp",
}

_DictOrPydanticClass = Union[Dict[str, Any], Type[_BM], Type]


class ChatBedrockConverse(BaseChatModel):
    """Bedrock chat model integration built on the Bedrock converse API.

    This implementation will eventually replace the existing ChatBedrock implementation
    once the Bedrock converse API has feature parity with older Bedrock API.
    Specifically the converse API does not yet support custom Bedrock models.

    Setup:
        To use Amazon Bedrock make sure you've gone through all the steps described
        here: https://docs.aws.amazon.com/bedrock/latest/userguide/setting-up.html

        Once that's completed, install the LangChain integration:

        ```bash
        pip install -U langchain-aws
        ```

    Key init args — completion params:
        model: str
            Name of BedrockConverse model to use.
        temperature: float
            Sampling temperature.
        max_tokens: Optional[int]
            Max number of tokens to generate.

    Key init args — client params:
        region_name: Optional[str]
            AWS region to use, e.g. 'us-west-2'.
        base_url: Optional[str]
            Bedrock endpoint to use. Needed if you don't want to default to us-east-
            1 endpoint.
        credentials_profile_name: Optional[str]
            The name of the profile in the ~/.aws/credentials or ~/.aws/config files.

    See full list of supported init args and their descriptions in the params section.

    Instantiate:
        ```python
        from langchain_aws import ChatBedrockConverse

        model = ChatBedrockConverse(
            model="anthropic.claude-3-sonnet-20240229-v1:0",
            temperature=0,
            max_tokens=None,
            # other params...
        )
        ```

    Invoke:
        ```python
        messages = [
            ("system", "You are a helpful translator. Translate the user sentence to French."),
            ("human", "I love programming."),
        ]
        model.invoke(messages)
        ```

        ```python
        AIMessage(content=[{'type': 'text', 'text': "J'aime la programmation."}], response_metadata={'ResponseMetadata': {'RequestId': '9ef1e313-a4c1-4f79-b631-171f658d3c0e', 'HTTPStatusCode': 200, 'HTTPHeaders': {'date': 'Sat, 15 Jun 2024 01:19:24 GMT', 'content-type': 'application/json', 'content-length': '205', 'connection': 'keep-alive', 'x-amzn-requestid': '9ef1e313-a4c1-4f79-b631-171f658d3c0e'}, 'RetryAttempts': 0}, 'stopReason': 'end_turn', 'metrics': {'latencyMs': 609}}, id='run-754e152b-2b41-4784-9538-d40d71a5c3bc-0', usage_metadata={'input_tokens': 25, 'output_tokens': 11, 'total_tokens': 36})
        ```

    Stream:
        ```python
        for chunk in model.stream(messages):
            print(chunk)
        ```

        ```python
        AIMessageChunk(content=[], id='run-da3c2606-4792-440a-ac66-72e0d1f6d117')
        AIMessageChunk(content=[{'type': 'text', 'text': 'J', 'index': 0}], id='run-da3c2606-4792-440a-ac66-72e0d1f6d117')
        AIMessageChunk(content=[{'text': "'", 'index': 0}], id='run-da3c2606-4792-440a-ac66-72e0d1f6d117')
        AIMessageChunk(content=[{'text': 'a', 'index': 0}], id='run-da3c2606-4792-440a-ac66-72e0d1f6d117')
        AIMessageChunk(content=[{'text': 'ime', 'index': 0}], id='run-da3c2606-4792-440a-ac66-72e0d1f6d117')
        AIMessageChunk(content=[{'text': ' la', 'index': 0}], id='run-da3c2606-4792-440a-ac66-72e0d1f6d117')
        AIMessageChunk(content=[{'text': ' programm', 'index': 0}], id='run-da3c2606-4792-440a-ac66-72e0d1f6d117')
        AIMessageChunk(content=[{'text': 'ation', 'index': 0}], id='run-da3c2606-4792-440a-ac66-72e0d1f6d117')
        AIMessageChunk(content=[{'text': '.', 'index': 0}], id='run-da3c2606-4792-440a-ac66-72e0d1f6d117')
        AIMessageChunk(content=[{'index': 0}], id='run-da3c2606-4792-440a-ac66-72e0d1f6d117')
        AIMessageChunk(content=[], response_metadata={'stopReason': 'end_turn'}, id='run-da3c2606-4792-440a-ac66-72e0d1f6d117')
        AIMessageChunk(content=[], response_metadata={'metrics': {'latencyMs': 581}}, id='run-da3c2606-4792-440a-ac66-72e0d1f6d117', usage_metadata={'input_tokens': 25, 'output_tokens': 11, 'total_tokens': 36})
        ```

        ```python
        stream = model.stream(messages)
        full = next(stream)
        for chunk in stream:
            full += chunk
        full
        ```

        ```python
        AIMessageChunk(content=[{'type': 'text', 'text': "J'aime la programmation.", 'index': 0}], response_metadata={'stopReason': 'end_turn', 'metrics': {'latencyMs': 554}}, id='run-56a5a5e0-de86-412b-9835-624652dc3539', usage_metadata={'input_tokens': 25, 'output_tokens': 11, 'total_tokens': 36})
        ```

    Tool calling:
        ```python
        from pydantic import BaseModel, Field

        class GetWeather(BaseModel):
            '''Get the current weather in a given location'''

            location: str = Field(..., description="The city and state, e.g. San Francisco, CA")

        class GetPopulation(BaseModel):
            '''Get the current population in a given location'''

            location: str = Field(..., description="The city and state, e.g. San Francisco, CA")

        model_with_tools = model.bind_tools([GetWeather, GetPopulation])
        ai_msg = model_with_tools.invoke("Which city is hotter today and which is bigger: LA or NY?")
        ai_msg.tool_calls
        ```

        ```python
        [{'name': 'GetWeather',
          'args': {'location': 'Los Angeles, CA'},
          'id': 'tooluse_Mspi2igUTQygp-xbX6XGVw'},
         {'name': 'GetWeather',
          'args': {'location': 'New York, NY'},
          'id': 'tooluse_tOPHiDhvR2m0xF5_5tyqWg'},
         {'name': 'GetPopulation',
          'args': {'location': 'Los Angeles, CA'},
          'id': 'tooluse__gcY_klbSC-GqB-bF_pxNg'},
         {'name': 'GetPopulation',
          'args': {'location': 'New York, NY'},
          'id': 'tooluse_-1HSoGX0TQCSaIg7cdFy8Q'}]
        ```

        See `ChatBedrockConverse.bind_tools()` method for more.

    Structured output:
        ```python
        from typing import Optional

        from pydantic import BaseModel, Field

        class Joke(BaseModel):
            '''Joke to tell user.'''

            setup: str = Field(description="The setup of the joke")
            punchline: str = Field(description="The punchline to the joke")
            rating: Optional[int] = Field(description="How funny the joke is, from 1 to 10")

        structured_model = model.with_structured_output(Joke)
        structured_model.invoke("Tell me a joke about cats")
        ```

        ```python
        Joke(setup='What do you call a cat that gets all dressed up?', punchline='A purrfessional!', rating=7)
        ```

        Native JSON schema output (requires supported models, e.g. Claude 4.5+):
        ```python
        structured_model = model.with_structured_output(Joke, method="json_schema")
        structured_model.invoke("Tell me a joke about cats")
        ```

        ```python
        Joke(setup='Why was the cat sitting on the computer?', punchline='To keep an eye on the mouse!', rating=6)
        ```

        See `ChatBedrockConverse.with_structured_output()` for more.

    Extended thinking:
        Some models, such as Claude 3.7 Sonnet, support an extended thinking
        feature that outputs the step-by-step reasoning process that led to an
        answer.

        For models that support configurable reasoning effort (Claude Opus 5/Sonnet 5,
        Amazon Nova 2, gpt-oss), `reasoning_effort` is the recommended shorthand. It
        translates to the appropriate provider-specific request format:

        ```python
        from langchain_aws import ChatBedrockConverse

        model = ChatBedrockConverse(
            model="us.anthropic.claude-sonnet-5",
            region_name="us-west-2",
            reasoning_effort="high",
        )

        response = model.invoke("What is the cube root of 50.653?")
        ```

        For finer-grained control (e.g. a fixed thinking token budget on older
        Claude models), specify the `thinking` parameter directly via
        `additional_model_request_fields` when initializing
        `ChatBedrockConverse` as shown below.

        You will need to specify a token budget to use this feature. See usage example:

        ```python
        from langchain_aws import ChatBedrockConverse

        thinking_params= {
            "thinking": {
                "type": "enabled",
                "budget_tokens": 2000
            }
        }

        model = ChatBedrockConverse(
            model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            max_tokens=5000,
            region_name="us-west-2",
            additional_model_request_fields=thinking_params,
        )

        response = model.invoke("What is the cube root of 50.653?")
        print(response.content)
        ```

        ```python
        [
            {'type': 'reasoning_content', 'reasoning_content': {'type': 'text', 'text': 'I need to calculate the cube root of... ', 'signature': '...'}},
            {'type': 'text', 'text': 'The cube root of 50.653 is...'}
        ]
        ```

    Image input:
        ```python
        import base64
        import httpx
        from langchain_core.messages import HumanMessage

        image_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dd/Gfp-wisconsin-madison-the-nature-boardwalk.jpg/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"
        image_data = base64.b64encode(httpx.get(image_url).content).decode("utf-8")
        message = HumanMessage(
            content=[
                {"type": "text", "text": "describe the weather in this image"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": image_data},
                },
            ],
        )
        ai_msg = model.invoke([message])
        ai_msg.content
        ```

        ```python
        [{'type': 'text',
          'text': 'The image depicts a sunny day with a partly cloudy sky. The sky is a brilliant blue color with scattered white clouds drifting across. The lighting and cloud patterns suggest pleasant, mild weather conditions. The scene shows an open grassy field or meadow, indicating warm temperatures conducive for vegetation growth. Overall, the weather portrayed in this scenic outdoor image appears to be sunny with some clouds, likely representing a nice, comfortable day.'}]
        ```

    Token usage:
        ```python
        ai_msg = model.invoke(messages)
        ai_msg.usage_metadata
        ```

        ```python
        {'input_tokens': 25, 'output_tokens': 11, 'total_tokens': 36}
        ```

    Response metadata:
        ```python
        ai_msg = model.invoke(messages)
        ai_msg.response_metadata
        ```

        ```python
        {'ResponseMetadata': {'RequestId': '776a2a26-5946-45ae-859e-82dc5f12017c',
          'HTTPStatusCode': 200,
          'HTTPHeaders': {'date': 'Mon, 17 Jun 2024 01:37:05 GMT',
           'content-type': 'application/json',
           'content-length': '206',
           'connection': 'keep-alive',
           'x-amzn-requestid': '776a2a26-5946-45ae-859e-82dc5f12017c'},
          'RetryAttempts': 0},
         'stopReason': 'end_turn',
         'metrics': {'latencyMs': 1290}}
        ```

    """  # noqa: E501

    client: Any = Field(default=None, exclude=True)
    """The bedrock runtime client for making data plane API calls"""

    bedrock_client: Any = Field(default=None, exclude=True)
    """The bedrock client for making control plane API calls"""

    model_id: str = Field(alias="model")
    """ID of the model to call.

    e.g., `"anthropic.claude-3-sonnet-20240229-v1:0"`. This is equivalent to the
    modelID property in the list-foundation-models api. For custom and provisioned
    models, an ARN value is expected. See
    https://docs.aws.amazon.com/bedrock/latest/userguide/model-ids.html#model-ids-arns
    for a list of all supported built-in models.

    """

    base_model_id: Optional[str] = Field(default=None, alias="base_model")
    """An optional field to pass the base model id. If provided, this will be used over
    the value of model_id to identify the base model.

    """

    system: Optional[List[Union[str, Dict[str, Any]]]] = None
    """Optional list of system prompts for the LLM.

    Each entry can be either:
      - a simple string (for straightforward text-based system prompts), or
      - a dictionary matching the Converse API system message schema, allowing
        inclusion of additional fields like `guardContent`, `cachePoint`, etc.

    Example:
        system = [
            "a simple system prompt",
            {
                "text": "another system prompt",
                "guardContent": {"text": {"text": "string"}},
                "cachePoint": {"type": "default"}
            },
        ]

    String inputs will be internally converted to the appropriate message format,
    while dict entries will be passed through as-is. Any invalid formats will be
    rejected by the Converse API.
    """

    max_tokens: Optional[int] = None
    """Max tokens to generate."""

    stop_sequences: Optional[List[str]] = Field(default=None, alias="stop")
    """Stop generation if any of these substrings occurs."""

    temperature: Optional[float] = None
    """Sampling temperature. Must be 0 to 1."""

    top_p: Optional[float] = None
    """The percentage of most-likely candidates that are considered for the next token.

    Must be 0 to 1.

    For example, if you choose a value of 0.8 for topP, the model selects from
    the top 80% of the probability distribution of tokens that could be next in the
    sequence.

    """

    region_name: Optional[str] = None
    """The aws region, e.g., `us-west-2`.

    Falls back to AWS_REGION or AWS_DEFAULT_REGION env variable or region specified in
    ~/.aws/config in case it is not provided here.
    """

    credentials_profile_name: Optional[str] = Field(default=None, exclude=True)
    """The name of the profile in the ~/.aws/credentials or ~/.aws/config files.

    Profile should either have access keys or role information specified.
    If not specified, the default credential profile or, if on an EC2 instance,
    credentials from IMDS will be used.
    See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html

    """

    aws_access_key_id: Optional[SecretStr] = Field(
        default_factory=secret_from_env("AWS_ACCESS_KEY_ID", default=None)
    )
    """AWS access key id.

    If provided, aws_secret_access_key must also be provided.
    If not specified, the default credential profile or, if on an EC2 instance,
    credentials from IMDS will be used.
    See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html

    If not provided, will be read from 'AWS_ACCESS_KEY_ID' environment variable.

    """

    aws_secret_access_key: Optional[SecretStr] = Field(
        default_factory=secret_from_env("AWS_SECRET_ACCESS_KEY", default=None)
    )
    """AWS secret_access_key.

    If provided, aws_access_key_id must also be provided.
    If not specified, the default credential profile or, if on an EC2 instance,
    credentials from IMDS will be used.
    See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html

    If not provided, will be read from 'AWS_SECRET_ACCESS_KEY' environment variable.
    """

    aws_session_token: Optional[SecretStr] = Field(
        default_factory=secret_from_env("AWS_SESSION_TOKEN", default=None)
    )
    """AWS session token.

    If provided, aws_access_key_id and aws_secret_access_key must
    also be provided. Not required unless using temporary credentials.
    See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html

    If not provided, will be read from 'AWS_SESSION_TOKEN' environment variable.
    """

    bedrock_api_key: Optional[SecretStr] = Field(
        alias="api_key",
        default_factory=secret_from_env("AWS_BEARER_TOKEN_BEDROCK", default=None),
    )
    """Bedrock API key.

    Enables authentication using Bedrock API keys instead of standard AWS
    credentials. When provided, the key is set as the ``AWS_BEARER_TOKEN_BEDROCK``
    environment variable.

    .. warning::
        Because this sets a **process-wide environment variable**, using
        ``api_key`` is not compatible with multi-tenant deployments where
        different model instances in the same process need different API keys.
        Each new client creation overwrites the previous value. Use standard
        AWS credentials (IAM roles, profiles, etc.) for multi-tenant scenarios.

    See: https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys-use.html

    If not provided, will be read from ``AWS_BEARER_TOKEN_BEDROCK`` environment
    variable (if it exists).

    If both an API key and AWS credentials are present, the API key takes precedence.
    """

    provider: str = ""
    """The model provider, e.g., amazon, cohere, ai21, etc.

    When not supplied, provider is extracted from the first part of the model_id, e.g.
    'amazon' in 'amazon.titan-text-express-v1'. This value should be provided for model
    IDs that do not have the provider in them, like custom and provisioned models that
    have an ARN associated with them.

    """

    streaming: bool = False
    """Whether to stream the results or not."""

    endpoint_url: Optional[str] = Field(default=None, alias="base_url")
    """Bedrock endpoint URL.

    If `LANGSMITH_GATEWAY` is set, the Bedrock direct gateway endpoint is used as a
    fallback.
    """

    default_headers: Mapping[str, str] | None = None
    """Headers to pass to the Anthropic clients, will be used for every API call."""

    _langsmith_gateway_headers: dict[str, str] | None = PrivateAttr(default=None)
    """Headers from `langsmith_gateway`, sent by the client but never serialized."""

    config: Any = None
    """An optional botocore.config.Config instance to pass to the client."""

    timeout: Optional[int] = None
    """Request timeout in seconds. Sets both connect_timeout and read_timeout
    on the botocore Config. If ``config`` is also provided, these values are
    merged on top of it."""

    max_retries: Optional[int] = None
    """Maximum number of retry attempts. Sets retries.max_attempts on the
    botocore Config. If ``config`` is also provided, these values are merged
    on top of it."""

    guardrail_config: Optional[Dict[str, Any]] = Field(default=None, alias="guardrails")
    """Configuration information for a guardrail that you want to use in the request."""

    additional_model_request_fields: Optional[Dict[str, Any]] = None
    """Additional inference parameters that the model supports.

    Parameters beyond the base set of inference parameters that Converse
    supports in the additionalModelRequestFields field. Keys must match
    the exact format expected by the target model (e.g., inferenceConfig,
    not inference_config). Refer to the model's AWS documentation for
    supported parameters.

    """

    reasoning_effort: Optional[
        Literal["none", "low", "medium", "high", "xhigh", "max"]
    ] = None
    """Reasoning effort level for models that support configurable reasoning.

    Translated into the appropriate provider-specific request format based on the
    model family. Only applied to models whose profile declares supported
    ``reasoning_effort_levels``; unsupported values raise ``ValueError``.

    Explicit values already present in ``additional_model_request_fields`` take
    precedence. If the model has no known reasoning-effort translation, a warning
    is emitted and the value is ignored.
    """

    additional_model_response_field_paths: Optional[List[str]] = None
    """Additional model parameters field paths to return in the response.

    Converse returns the requested fields as a JSON Pointer object in the
    additionalModelResponseFields field. The following is example JSON for
    additionalModelResponseFieldPaths.

    """

    supports_tool_choice_values: Optional[Sequence[Literal["auto", "any", "tool"]]] = (
        None
    )
    """Which types of tool_choice values the model supports.

    Inferred if not specified. Inferred as ('auto', 'any', 'tool') if a 'claude-3'
    model is used, ('auto', 'any') if a 'mistral-large' model is used,
    ('auto') if a 'nova' model is used, empty otherwise.

    """

    performance_config: Optional[Mapping[str, Any]] = Field(
        default=None,
        description="""Performance configuration settings for latency optimization.

        Example:
            performance_config={'latency': 'optimized'}
        If not provided, defaults to standard latency.
        """,
    )

    service_tier: Optional[
        Literal["priority", "default", "flex", "reserved", "ultrafast"]
    ] = Field(
        default=None,
        description="""Service tier for model invocation.

        Specifies the processing tier type used for serving the request.
        Supported values are 'priority', 'default', 'flex', 'reserved', and
        'ultrafast'.

        - 'priority': Prioritized processing for lower latency
        - 'default': Standard processing tier
        - 'flex': Flexible processing tier with lower cost
        - 'reserved': Reserved capacity for consistent performance
        - 'ultrafast': Faster output for models that offer it, such as OpenAI's
          GPT-6 Astra, GPT-6.1 Sol, and GPT-6.2 Astra.

        If not provided, AWS uses the default tier.
        """,
    )

    output_config: Optional[Dict[str, Any]] = None
    """Output configuration for structured model responses.

    Configures native JSON schema output format via the Bedrock ``outputConfig``
    parameter. Only supported on select models (Claude 4.5+, select open-weight).
    See https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html
    """

    request_metadata: Optional[Dict[str, str]] = None
    """Key-Value pairs that you can use to filter invocation logs."""

    guard_last_turn_only: bool = False
    """Boolean flag for applying the guardrail to only the last turn."""

    raw_blocks: Optional[List[Dict[str, Any]]] = None
    """Raw Bedrock message blocks that can be passed in.

    LangChain will relay them unchanged, enabling any combination of content
    block types. This is useful for custom guardrail wrapping.

    """

    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
    )

    @property
    def model(self) -> str:
        """Same as model_id."""
        return self.model_id

    @classmethod
    def create_cache_point(cls, cache_type: str = "default") -> Dict[str, Any]:
        """Create a prompt caching configuration for Bedrock.
        Args:
            cache_type: Type of cache point. Default is "default".
        Returns:
            Dictionary containing prompt caching configuration.

        """
        return {"cachePoint": {"type": cache_type}}

    def _apply_cache_points(
        self,
        cache_control: Optional[Dict[str, Any]],
        system: List[Dict[str, Any]],
        bedrock_messages: List[Dict[str, Any]],
        params: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Apply cachePoints to system, messages, and tools in Converse API format.

        Args:
            cache_control: Cache control settings dict. Expected keys:
                - ``ttl`` (optional): Time-to-live for the cache
                  (e.g., ``"5m"``, ``"1h"``).
                The ``type`` key is ignored; the Converse API always uses
                ``"default"``.
                If None, no cache points are applied.
            system: The system message list in Converse API format.
            bedrock_messages: The messages list in Converse API format.
            params: The constructed API parameters dict. If provided and
                ``toolConfig.tools`` is present, a cachePoint block is
                appended to the tools array (unless one already exists).
        """
        if not cache_control:
            return

        base_model = self._get_base_model().lower()
        is_nova = "amazon.nova" in base_model
        is_anthropic = self.provider == "anthropic" or "anthropic" in base_model

        cache_point: Dict[str, Any] = {"type": "default"}
        ttl = cache_control.get("ttl")
        if ttl and ttl != "5m" and not is_nova:
            cache_point["ttl"] = ttl
        cache_block = {"cachePoint": cache_point}

        tools = (
            params.get("toolConfig", {}).get("tools") if params is not None else None
        )

        manual_count = _count_cache_points(system, bedrock_messages, tools)
        budget = _MAX_CACHE_POINTS - manual_count
        if budget <= 0:
            logger.debug(
                "Request already contains %d cachePoint blocks (Bedrock maximum "
                "is %d); skipping automatic cachePoint insertion for cache_control.",
                manual_count,
                _MAX_CACHE_POINTS,
            )
            return

        # Highest-value points first; the rest take any remaining budget.
        if budget and system and not any(_is_cache_point(b) for b in system):
            system.append(cache_block)
            budget -= 1

        if budget and bedrock_messages:
            last_content = bedrock_messages[-1].get("content")
            if isinstance(last_content, list):
                has_tool_block = is_nova and any(
                    isinstance(b, dict) and ("toolResult" in b or "toolUse" in b)
                    for b in last_content
                )
                if (
                    not has_tool_block
                    and not _ends_with_uncacheable_media(
                        last_content, is_anthropic=is_anthropic, is_nova=is_nova
                    )
                    and not any(_is_cache_point(b) for b in last_content)
                ):
                    last_content.append(cache_block)
                    budget -= 1

        if (
            budget
            and tools
            and not is_nova
            and not any(_is_cache_point(t) for t in tools)
        ):
            tools.append(cache_block)
            budget -= 1

        # End-of-history checkpoint for Claude's simplified cache management:
        # https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html#prompt-caching-simplified
        if (
            budget
            and is_anthropic
            and not is_nova
            and manual_count == 0
            and len(bedrock_messages) >= 2
        ):
            penultimate_content = bedrock_messages[-2].get("content")
            if (
                isinstance(penultimate_content, list)
                and not any(_is_cache_point(b) for b in penultimate_content)
                and not (
                    penultimate_content
                    and "reasoningContent" in penultimate_content[-1]
                )
                and not _ends_with_uncacheable_media(
                    penultimate_content, is_anthropic=True, is_nova=False
                )
            ):
                penultimate_content.append(cache_block)

    @model_validator(mode="before")
    @classmethod
    def _resolve_gateway(cls, values: Any) -> Any:
        """Apply LangSmith gateway settings to the Bedrock endpoint and API key."""
        if isinstance(values, dict):
            _apply_gateway_config(
                values,
                cls,
                base_url_field="endpoint_url",
                api_key_field="bedrock_api_key",
                provider_path="bedrock",
                api_key_env="AWS_BEARER_TOKEN_BEDROCK",
            )
        return values

    @model_validator(mode="before")
    @classmethod
    def build_extra(cls, values: dict[str, Any]) -> Any:
        """Build extra kwargs from additional params that were passed in."""
        model_kwargs = values.pop("model_kwargs", {})
        additional_model_request_fields = values.pop(
            "additional_model_request_fields", {}
        )
        if model_kwargs:
            if model_kwargs:
                warnings.warn(
                    "ChatBedrockConverse uses 'additional_model_request_fields' "
                    "instead of 'model_kwargs'. Your parameters have been automatically"
                    " converted.",
                    UserWarning,
                    stacklevel=2,
                )

        all_required_field_names = get_pydantic_field_names(cls)
        values = _build_model_kwargs(values, all_required_field_names)
        base_model_kwargs = values.pop("model_kwargs", {})

        if additional_model_request_fields or model_kwargs or base_model_kwargs:
            values["additional_model_request_fields"] = {
                **base_model_kwargs,
                **model_kwargs,
                **additional_model_request_fields,
            }
        return values

    @classmethod
    def _get_streaming_support(
        cls, provider: str, model_id_lower: str
    ) -> Union[bool, str]:
        """Determine streaming support for a given provider and model.

        Returns:
            True: Full streaming support
            "no_tools": Streaming supported but not with tools
            False: No streaming support

        """
        # Determine if the model supports plain-text streaming (ConverseStream)
        # Here we check based on the updated AWS documentation.
        if (
            # AI21 Jamba 1.5 models
            (provider == "ai21" and "jamba-1-5" in model_id_lower)
            or
            # Some Amazon Nova models and Amazon Ergo
            (
                provider == "amazon"
                and any(
                    x in model_id_lower
                    for x in [
                        "nova-lite",
                        "nova-micro",
                        "nova-pro",
                        "nova-premier",
                        "nova-2-lite",
                        "ergo",
                    ]
                )
            )
            or
            # Anthropic Claude 3 and newer models
            (
                provider == "anthropic"
                and any(
                    x in model_id_lower
                    for x in [
                        "claude-3",
                        "claude-sonnet-4",
                        "claude-opus-4",
                        "claude-haiku-4",
                        "claude-fable-5",
                        "claude-opus-5",
                        "claude-sonnet-5",
                        "claude-haiku-5",
                    ]
                )
            )
            or
            # OpenAI GPT models (gpt-oss and native GPT-5.x/6.x)
            (provider == "openai" and "gpt-" in model_id_lower)
            or
            # Cohere Command R models
            (provider == "cohere" and "command-r" in model_id_lower)
            or
            # DeepSeek-V3 models
            (provider == "deepseek" and "v3" in model_id_lower)
            or
            # Qwen3 models
            (provider == "qwen" and "qwen3" in model_id_lower)
            or
            # Kimi models
            (provider in ("moonshot", "moonshotai") and "kimi" in model_id_lower)
            or
            # xAI Grok models
            (provider == "xai" and "grok" in model_id_lower)
            or
            # Z.ai GLM models
            (provider == "zai" and "glm" in model_id_lower)
        ):
            return True
        elif (
            # AI21 Jamba-Instruct model
            (provider == "ai21" and "jamba-instruct" in model_id_lower)
            or
            # Amazon Titan Text models
            (provider == "amazon" and "titan-text" in model_id_lower)
            or
            # Anthropic older Claude models (Claude 2, Claude 2.1, Claude Instant)
            (
                provider == "anthropic"
                and any(x in model_id_lower for x in ["claude-v2", "claude-instant"])
            )
            or
            # Cohere Command (non-R) models
            (
                provider == "cohere"
                and "command" in model_id_lower
                and "command-r" not in model_id_lower
            )
            or
            # All Meta Llama models
            (provider == "meta")
            or
            # All Mistral models
            (provider == "mistral")
            or
            # DeepSeek-R1 models
            (provider == "deepseek" and "r1" in model_id_lower)
            or
            # Writer Palmyra models
            (provider == "writer" and "palmyra" in model_id_lower)
        ):
            return "no_tools"
        else:
            return False

    @model_validator(mode="before")
    @classmethod
    def set_disable_streaming(cls, values: Dict) -> Any:
        model_id = values.get("model_id", values.get("model"))
        if model_id is None:
            raise ValueError("Either model_id or model must be specified")

        # Extract provider from the model_id
        # (e.g., "amazon", "anthropic", "ai21", "meta", "mistral")
        if "provider" not in values or values["provider"] == "":
            if model_id.startswith("arn"):
                raise ValueError(
                    "Model provider should be supplied when passing a model ARN "
                    "as model_id."
                )
            values["provider"] = parse_model_provider(model_id)

        provider = values["provider"]

        base_model_value = values.get(
            "base_model_id", values.get("base_model", model_id)
        )
        if base_model_value is None:
            raise ValueError("base_model_id, base_model, or model_id must be specified")
        model_id_lower = base_model_value.lower()

        if "disable_streaming" not in values:
            values["disable_streaming"] = cls._resolve_disable_streaming(
                provider,
                model_id_lower,
                warn="application-inference-profile" not in model_id,
            )

        return values

    @classmethod
    def _resolve_disable_streaming(
        cls, provider: str, model_id_lower: str, *, warn: bool = True
    ) -> Union[bool, Literal["tool_calling"]]:
        streaming_support = cls._get_streaming_support(provider, model_id_lower)
        # Set the disable_streaming flag accordingly:
        # - If streaming is supported (plain streaming),
        #       we want streaming enabled (i.e. disable_streaming == False).
        # - If the model supports streaming only in non-tool mode ("no_tools"),
        #       then we must force disable streaming when tools are used.
        # - Otherwise, if streaming is not supported, we set disable_streaming to True.
        if not streaming_support:
            if warn:
                logger.warning(
                    "Streaming disabled for model '%s': provider '%s' is not "
                    "verified as streaming-capable with ChatBedrockConverse, "
                    "so calls will fall back to the non-streaming Converse "
                    "API. If this model does support streaming, pass "
                    "disable_streaming=False to override.",
                    model_id_lower,
                    provider,
                )
            return True
        if streaming_support == "no_tools":
            return "tool_calling"
        return False

    def _get_effective_config(self) -> Any:
        """Merge timeout/max_retries into botocore Config if set."""
        if self.timeout is None and self.max_retries is None:
            return self.config

        from botocore.config import Config

        override = Config(
            connect_timeout=self.timeout,
            read_timeout=self.timeout,
            retries=(
                {"max_attempts": self.max_retries}
                if self.max_retries is not None
                else None
            ),
        )

        if self.config is not None:
            return self.config.merge(override)
        return override

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """Validate that AWS credentials to and python package exists in environment."""

        effective_config = self._get_effective_config()
        if self._langsmith_gateway_headers is None:
            self._langsmith_gateway_headers = _gateway_headers()

        def _add_gateway_headers(request: Any, **kwargs: Any) -> None:
            # Registered on the service-wide event, which botocore runs after
            # the per-operation `default_headers` handler, so these win.
            for key, value in (self._langsmith_gateway_headers or {}).items():
                request.headers[key] = value

        # Skip creating new client if passed in constructor
        if self.client is None:
            self.client = create_aws_client(
                region_name=self.region_name,
                credentials_profile_name=self.credentials_profile_name,
                aws_access_key_id=self.aws_access_key_id,
                aws_secret_access_key=self.aws_secret_access_key,
                aws_session_token=self.aws_session_token,
                endpoint_url=self.endpoint_url,
                config=effective_config,
                service_name="bedrock-runtime",
                api_key=self.bedrock_api_key,
            )
            # Only clients built here point at the gateway endpoint, so only
            # they get the gateway headers.
            if self._langsmith_gateway_headers:
                self.client.meta.events.register(
                    "before-send.bedrock-runtime", _add_gateway_headers
                )

        # Create bedrock client for control plane API call
        if self.bedrock_client is None:
            bedrock_client_cfg = {}
            if inferred_region_name := _infer_region_name_from_client(self.client):
                bedrock_client_cfg["region_name"] = inferred_region_name

            self.bedrock_client = create_aws_client(
                region_name=self.region_name or bedrock_client_cfg.get("region_name"),
                credentials_profile_name=self.credentials_profile_name,
                aws_access_key_id=self.aws_access_key_id,
                aws_secret_access_key=self.aws_secret_access_key,
                aws_session_token=self.aws_session_token,
                endpoint_url=self.endpoint_url,
                config=effective_config,
                service_name="bedrock",
                api_key=self.bedrock_api_key,
            )
            if self._langsmith_gateway_headers:
                self.bedrock_client.meta.events.register(
                    "before-send.bedrock", _add_gateway_headers
                )

        if self.default_headers is not None:

            def _add_custom_headers(request: Any, **kwargs: Any) -> None:
                if self.default_headers is not None:
                    for key, value in self.default_headers.items():
                        request.headers[key] = value

            self.client.meta.events.register(
                "before-send.bedrock-runtime.Converse",
                _add_custom_headers,
            )
            self.client.meta.events.register(
                "before-send.bedrock-runtime.ConverseStream",
                _add_custom_headers,
            )

        # For AIPs, pull base model ID via GetInferenceProfile API call
        if (
            self.base_model_id is None
            and "application-inference-profile" in self.model_id
        ):
            response = self.bedrock_client.get_inference_profile(
                inferenceProfileIdentifier=self.model_id
            )
            if "models" in response and len(response["models"]) > 0:
                model_arn = response["models"][0]["modelArn"]
                # Format: arn:aws:bedrock:region::foundation-model/provider.model-name
                self.base_model_id = model_arn.split("/")[-1]

        # Handle streaming configuration for application inference profiles
        if "application-inference-profile" in self.model_id:
            self._configure_streaming_for_resolved_model()

        if not self.profile:
            self.profile = self._resolve_model_profile()

        if self.reasoning_effort is not None:
            effort_fields = self._reasoning_effort_fields(self.reasoning_effort)
            if effort_fields:
                # Explicit additional_model_request_fields keys win over the
                # reasoning_effort-derived defaults (e.g. an explicit `thinking`).
                self.additional_model_request_fields = {
                    **effort_fields,
                    **(self.additional_model_request_fields or {}),
                }

        # As of 12/03/24:
        # only claude-3/4, mistral-large, and nova models support tool choice:
        # https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolChoice.html
        if self.supports_tool_choice_values is None:
            base_model = self._get_base_model()
            if "claude" in base_model:
                # Tool choice not supported when thinking is enabled
                thinking_params = self.additional_model_request_fields or {}
                if forced_tool_choice_unsupported(base_model):
                    self.supports_tool_choice_values = ("auto",)
                elif thinking_forced_tool_use_unsupported(
                    base_model
                ) and thinking_in_params(thinking_params):
                    self.supports_tool_choice_values = ("auto",)
                else:
                    self.supports_tool_choice_values = ("auto", "any", "tool")
            elif "grok" in base_model:
                self.supports_tool_choice_values = ("auto", "any", "tool")
            elif base_model.startswith("zai.glm-"):
                self.supports_tool_choice_values = ("auto", "any", "tool")
            elif base_model.startswith("openai.gpt-") and "gpt-oss" not in base_model:
                self.supports_tool_choice_values = ("auto", "any", "tool")
            elif "llama4" in base_model:
                self.supports_tool_choice_values = ("auto",)
            elif "llama3" in base_model:
                if any(x in base_model for x in ("llama3-1", "llama3-3")):
                    self.supports_tool_choice_values = ("auto",)
                elif "llama3-2" in base_model:
                    if any(x in base_model for x in ("11b", "90b")):
                        self.supports_tool_choice_values = ("auto",)
                    else:
                        self.supports_tool_choice_values = ()
                else:
                    self.supports_tool_choice_values = ()
            elif "mistral-large" in base_model:
                self.supports_tool_choice_values = ("auto", "any")
            elif "nova" in base_model or base_model.startswith("amazon.ergo"):
                self.supports_tool_choice_values = ("auto", "any", "tool")
            elif "deepseek" in base_model and "r1-v1" not in base_model:
                if thinking_enabled_in_params(
                    base_model, self.additional_model_request_fields or {}
                ):
                    self.supports_tool_choice_values = ("auto",)
                else:
                    self.supports_tool_choice_values = ("auto", "any", "tool")
            else:
                self.supports_tool_choice_values = ()

        if self.guard_last_turn_only and not self.guardrail_config:
            raise ValueError(
                "`guard_last_turn_only=True` but no `guardrail_config` supplied. "
                "Provide a guardrail via `guardrail_config` or "
                "disable `guard_last_turn_only`."
            )

        # Validate reasoning configuration for Nova 2 models
        self._validate_nova_reasoning_config()

        _add_langchain_aws_version(self)
        return self

    @property
    def _mid_conversation_system_messages(self) -> bool:
        return bool((self.profile or {}).get("mid_conversation_system_messages"))

    def _resolve_model_profile(self) -> ModelProfile | None:
        """Return the default model profile for this model."""
        profile = _get_default_model_profile(
            self.model_id
        ) or _get_default_model_profile(self._get_base_model())
        # The data describes the APIs `ChatAnthropicBedrock`, `ChatAnthropicMantle`
        # and `ChatOpenAIMantle` call. Converse accepts an in-place system message
        # only for Claude, and has no content block for mid-conversation tool changes.
        if not (self.provider == "anthropic" or "anthropic" in self._get_base_model()):
            profile.pop("mid_conversation_system_messages", None)
        profile.pop("mid_conversation_tools", None)
        return profile

    def _reasoning_effort_fields(self, effort: str) -> Dict[str, Any]:
        """Validate `effort` against the model profile and translate to request
        fields.

        Translation is only attempted for models whose profile explicitly
        declares `reasoning_effort_levels`. This is the single source of
        truth for "does this specific model support configurable reasoning
        effort," rather than a broad model-family substring match (e.g. not
        every Claude model that matches `"claude" in base_model` supports
        `output_config.effort`).
        """
        base_model = self._get_base_model()
        levels = (self.profile or {}).get("reasoning_effort_levels") or ()
        if not levels:
            warnings.warn(
                f"reasoning_effort is not supported for model {base_model}; ignoring.",
                stacklevel=2,
            )
            return {}
        if effort not in levels:
            raise ValueError(
                f"reasoning_effort={effort!r} is not supported for model "
                f"{base_model}. Valid values: {list(levels)}"
            )
        fields = reasoning_effort_additional_fields(base_model, effort)
        if not fields:
            warnings.warn(
                f"reasoning_effort is not supported for model {base_model}; ignoring.",
                stacklevel=2,
            )
        return fields

    def _get_base_model(self) -> str:
        """Return base model id, stripping any regional prefix."""

        if self.base_model_id:
            return self.base_model_id

        # For regional model IDs (e.g., us.anthropic.claude-haiku-4-5-20251001-v1:0),
        # get the base model ID by removing the regional prefix
        prefix, _, rest = self.model_id.partition(".")
        if rest and prefix.lower() in MODEL_ID_GEO_PREFIXES:
            return rest

        return self.model_id

    def _inline_reasoning_tags_for_model(self) -> Optional[Tuple[str, str]]:
        """Inline-reasoning ``(open_tag, close_tag)`` for this model, or ``None``."""
        return _inline_reasoning_tags(self.provider, self._get_base_model().lower())

    def _configure_streaming_for_resolved_model(self) -> None:
        """Configure streaming support after resolving the base model for application inference profiles."""  # noqa: E501
        base_model = self._get_base_model()
        model_id_lower = base_model.lower()

        self.disable_streaming = self._resolve_disable_streaming(
            self.provider, model_id_lower
        )

    def _validate_nova_reasoning_config(self) -> None:
        """Validate reasoning configuration for Nova 2 models.

        Only applies to models starting with 'amazon.nova-2'.

        Checks that:
        - When reasoningConfig type is "enabled", maxReasoningEffort is present
        - maxReasoningEffort is one of: "low", "medium", "high"

        Raises:
            ValueError: If reasoning configuration is invalid
        """
        VALID_NOVA_2_REASONING_EFFORTS = ["low", "medium", "high"]

        # Only validate for Nova 2 models
        base_model = self._get_base_model().lower()
        if not base_model.startswith("amazon.nova-2"):
            return

        if not self.additional_model_request_fields:
            return

        reasoning_config = self.additional_model_request_fields.get("reasoningConfig")
        if not reasoning_config:
            return

        # Check if reasoning is enabled
        if reasoning_config.get("type") == "enabled":
            # Require maxReasoningEffort when enabled
            if "maxReasoningEffort" not in reasoning_config:
                raise ValueError(
                    "When reasoningConfig type is 'enabled', 'maxReasoningEffort' "
                    "must be specified. "
                    f"Valid values: {VALID_NOVA_2_REASONING_EFFORTS}"
                )

            # Validate effort level
            effort = reasoning_config["maxReasoningEffort"]

            if not isinstance(effort, str):
                raise ValueError(
                    f"Invalid maxReasoningEffort type: {type(effort).__name__}. "
                    f"Must be a string, one of: {VALID_NOVA_2_REASONING_EFFORTS}"
                )

            if effort not in VALID_NOVA_2_REASONING_EFFORTS:
                raise ValueError(
                    f"Invalid maxReasoningEffort: '{effort}'. "
                    f"Must be one of: {VALID_NOVA_2_REASONING_EFFORTS}"
                )

    def _apply_guard_last_turn_only(self, messages: List[Dict[str, Any]]) -> None:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                new_content = []
                has_guard_content = False
                for block in msg["content"]:
                    if "text" in block:
                        has_guard_content = True
                        new_content.append(
                            {"guardContent": {"text": {"text": block["text"]}}}
                        )
                    else:
                        new_content.append(block)
                if not has_guard_content:
                    new_content.append(
                        {"guardContent": {"text": {"text": "[tool_result]"}}}
                    )
                msg["content"] = new_content
                break

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Top Level call"""

        system: List[Dict[str, Any]]
        if self.raw_blocks is not None:
            logger.debug(f"Using raw blocks: {self.raw_blocks}")
            bedrock_messages, system = self.raw_blocks, []
        else:
            bedrock_messages, system = _messages_to_bedrock(
                messages,
                self.system,
                model_id=self._get_base_model(),
                provider=self.provider,
                mid_conversation_system_messages=self._mid_conversation_system_messages,
            )
            if self.guard_last_turn_only:
                logger.debug("Applying selective guardrail to only the last turn")
                self._apply_guard_last_turn_only(bedrock_messages)

        logger.debug(f"input message to bedrock: {bedrock_messages}")
        logger.debug(f"System message to bedrock: {system}")
        # Remove disable_streaming from kwargs as it's not a valid API parameter
        filtered_kwargs = {k: v for k, v in kwargs.items() if k != "disable_streaming"}
        additional_fields = filtered_kwargs.pop("additional_model_request_fields", None)
        reasoning_effort = filtered_kwargs.pop("reasoning_effort", None)
        if reasoning_effort is not None:
            effort_fields = self._reasoning_effort_fields(reasoning_effort)
            if effort_fields:
                additional_fields = {**effort_fields, **(additional_fields or {})}
        _apply_response_format(filtered_kwargs)
        cache_control = filtered_kwargs.pop("cache_control", None)
        params = self._converse_params(
            stop=stop,
            additionalModelRequestFields=additional_fields,
            **_snake_to_camel_keys(
                filtered_kwargs, excluded_keys={"inputSchema", "properties", "thinking"}
            ),
        )
        self._apply_cache_points(cache_control, system, bedrock_messages, params)

        # Check for tool blocks without toolConfig and handle conversion
        if params.get("toolConfig") is None and _has_tool_use_or_result_blocks(
            bedrock_messages
        ):
            logger.warning(
                "Tool messages (toolUse/toolResult) detected without toolConfig. "
                "Converting tool blocks to text format to avoid ValidationException."
            )
            warnings.warn(
                "Tool messages were passed without toolConfig, "
                "converting to text format",
                RuntimeWarning,
            )

            bedrock_messages = _convert_tool_blocks_to_text(bedrock_messages)
            logger.debug(f"converted input messages: {bedrock_messages}")

        logger.debug(f"Input params: {params}")
        logger.info("Using Bedrock Converse API to generate response")
        try:
            response = self.client.converse(
                messages=bedrock_messages, system=system, **params
            )
        except ClientError as e:
            _handle_bedrock_error(e)
        logger.debug(f"Response from Bedrock: {response}")
        response_message = _parse_response(
            response,
            inline_reasoning_tags=self._inline_reasoning_tags_for_model(),
        )
        response_message.response_metadata["model_provider"] = "bedrock_converse"
        response_message.response_metadata["model_name"] = (
            self.base_model_id or self.model_id
        )
        if "application-inference-profile" in self.model_id:
            response_message.response_metadata["inference_profile_id"] = self.model_id
        return ChatResult(generations=[ChatGeneration(message=response_message)])

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        system: List[Dict[str, Any]]
        if self.raw_blocks is not None:
            logger.debug(f"Using raw blocks: {self.raw_blocks}")
            bedrock_messages, system = self.raw_blocks, []
        else:
            bedrock_messages, system = _messages_to_bedrock(
                messages,
                self.system,
                model_id=self._get_base_model(),
                provider=self.provider,
                mid_conversation_system_messages=self._mid_conversation_system_messages,
            )
            if self.guard_last_turn_only:
                logger.debug("Applying selective guardrail to only the last turn")
                self._apply_guard_last_turn_only(bedrock_messages)

        # Remove disable_streaming from kwargs as it's not a valid API parameter
        filtered_kwargs = {k: v for k, v in kwargs.items() if k != "disable_streaming"}
        additional_fields = filtered_kwargs.pop("additional_model_request_fields", None)
        reasoning_effort = filtered_kwargs.pop("reasoning_effort", None)
        if reasoning_effort is not None:
            effort_fields = self._reasoning_effort_fields(reasoning_effort)
            if effort_fields:
                additional_fields = {**effort_fields, **(additional_fields or {})}
        _apply_response_format(filtered_kwargs)
        cache_control = filtered_kwargs.pop("cache_control", None)
        params = self._converse_params(
            stop=stop,
            additionalModelRequestFields=additional_fields,
            **_snake_to_camel_keys(
                filtered_kwargs, excluded_keys={"inputSchema", "properties", "thinking"}
            ),
        )
        self._apply_cache_points(cache_control, system, bedrock_messages, params)

        # Check for tool blocks without toolConfig and handle conversion
        if params.get("toolConfig") is None and _has_tool_use_or_result_blocks(
            bedrock_messages
        ):
            logger.warning(
                "Tool messages (toolUse/toolResult) detected without toolConfig. "
                "Converting tool blocks to text format to avoid ValidationException."
            )
            warnings.warn(
                "Tool messages were passed without toolConfig, "
                "converting to text format",
                RuntimeWarning,
            )

            bedrock_messages = _convert_tool_blocks_to_text(bedrock_messages)
            logger.debug(f"converted input messages: {bedrock_messages}")

        try:
            response = self.client.converse_stream(
                messages=bedrock_messages, system=system, **params
            )
        except ClientError as e:
            _handle_bedrock_error(e)
        added_model_name = False
        received_message_stop = False
        reasoning_tokens: Optional[int] = None
        stream = response["stream"]
        try:
            for event in stream:
                if "messageStop" in event:
                    received_message_stop = True
                    reasoning_tokens = _extract_thinking_tokens(
                        event["messageStop"].get("additionalModelResponseFields")
                    )
                if message_chunk := _parse_stream_event(
                    event, reasoning_tokens=reasoning_tokens
                ):
                    if (
                        hasattr(message_chunk, "usage_metadata")
                        and message_chunk.usage_metadata
                        and not added_model_name
                    ):
                        message_chunk.response_metadata["model_name"] = (
                            self.base_model_id or self.model_id
                        )
                        if "application-inference-profile" in self.model_id:
                            message_chunk.response_metadata["inference_profile_id"] = (
                                self.model_id
                            )
                        if metadata := response.get("ResponseMetadata"):
                            message_chunk.response_metadata["ResponseMetadata"] = (
                                metadata
                            )
                        added_model_name = True
                    message_chunk.response_metadata["model_provider"] = (
                        "bedrock_converse"
                    )
                    generation_chunk = ChatGenerationChunk(message=message_chunk)
                    if run_manager:
                        run_manager.on_llm_new_token(
                            generation_chunk.text, chunk=generation_chunk
                        )
                    yield generation_chunk
        except ClientError as e:
            # Bedrock can also report the overflow as an event after the stream opens.
            _raise_if_context_overflow(e)
            raise
        finally:
            if hasattr(stream, "close"):
                stream.close()

        if not received_message_stop:
            msg = "Incomplete Bedrock response stream: missing messageStop event."
            raise ConnectionError(msg)

    def _missing_structured_output_tool_message(self) -> str:
        admonition = (
            "ChatBedrockConverse structured output relies on forced tool calling, "
            "which is not supported for this model. This method will raise "
            "langchain_core.exceptions.OutputParserException if tool calls are not "
            "generated. Consider adjusting your prompt to ensure the tool is called."
        )
        base_model = self._get_base_model()
        if "claude" in base_model and thinking_forced_tool_use_unsupported(base_model):
            additional_context = (
                "For Claude 3/4 and Haiku 5 models, you can also support forced "
                "tool use by disabling `thinking`."
            )
            admonition = f"{admonition} {additional_context}"
        if "deepseek.v3" in base_model:
            additional_context = (
                "For DeepSeek V3 models, forced tool use is not available while "
                "`reasoning_effort` is set in `additional_model_request_fields`."
            )
            admonition = f"{admonition} {additional_context}"
        return admonition

    # TODO: Add async support once there are async bedrock.converse methods.

    def _resolve_tool_choice(
        self,
        tool_choice: Optional[Union[dict, str]],
    ) -> Optional[Dict[str, Dict[str, str]]]:
        """Validate and resolve tool_choice against model capabilities.

        When thinking is enabled and the requested tool_choice is not
        supported, downgrades to ``auto`` with a warning instead of
        raising, so that callers like LangGraph ``create_agent`` work
        transparently.

        Args:
            tool_choice: Requested tool_choice value.

        Returns:
            Formatted tool_choice dict, or ``None`` if not provided.

        Raises:
            ValueError: If tool_choice is unsupported and thinking is
                not enabled (no safe downgrade possible).
        """
        if not tool_choice:
            return None

        formatted = _format_tool_choice(tool_choice)
        tool_choice_type = list(formatted.keys())[0]
        supported = list(self.supports_tool_choice_values or [])

        if tool_choice_type in supported:
            return formatted

        # Thinking-enabled models: downgrade to auto instead of failing.
        if (
            thinking_enabled_in_params(
                self._get_base_model(), self.additional_model_request_fields or {}
            )
            and "auto" in supported
        ):
            warnings.warn(
                f"tool_choice={tool_choice!r} is not supported when thinking "
                f"is enabled. Downgrading to tool_choice='auto'. The model "
                f"will decide whether to call tools."
            )
            return _format_tool_choice("auto")

        # No safe downgrade — raise.
        base_model = self._get_base_model()
        if self.supports_tool_choice_values:
            msg = (
                f"Model {base_model} does not currently support "
                f"tool_choice of type {tool_choice_type}. "
                f"The following tool_choice types are supported: "
                f"{self.supports_tool_choice_values}."
            )
        else:
            msg = f"Model {base_model} does not currently support tool_choice."

        raise ValueError(
            f"{msg} Please see "
            "https://docs.aws.amazon.com/bedrock/latest/APIReference/"
            "API_runtime_ToolChoice.html for the latest documentation "
            "on models that support tool choice."
        )

    def bind_tools(
        self,
        tools: Sequence[
            Union[
                Dict[str, Any], TypeBaseModel, Callable, BaseTool, str, NovaSystemTool
            ]
        ],
        *,
        tool_choice: Optional[Union[dict, str, Literal["auto", "any"]]] = None,
        strict: Optional[bool] = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        # Separate system tools from custom tools
        system_tools: List[Dict[str, Any]] = []
        custom_tools: List[Any] = []

        for tool in tools:
            # Check if it's a NovaSystemTool instance
            if isinstance(tool, NovaSystemTool):
                system_tools.append(tool.to_bedrock_format())
            # Check if it's a system tool name string
            elif isinstance(tool, str) and tool in [
                "nova_grounding",
                "nova_code_interpreter",
            ]:
                system_tools.append({"systemTool": {"name": tool}})
            # Otherwise, it's a custom tool
            else:
                custom_tools.append(tool)

        # If we have system tools, disable streaming as AWS doesn't support it properly
        if system_tools:
            kwargs["disable_streaming"] = True

        resolved_tool_choice = self._resolve_tool_choice(tool_choice)
        if (
            system_tools
            and not custom_tools
            and resolved_tool_choice
            and "nova" in self._get_base_model().lower()
        ):
            tool_choice_type = list(resolved_tool_choice.keys())[0]
            if tool_choice_type in ("any", "tool"):
                warnings.warn(
                    f"tool_choice={tool_choice_type} is not supported when using only "
                    "systemTools. Downgrading to tool_choice='auto'."
                )
                resolved_tool_choice = _format_tool_choice("auto")

        if system_tools:
            bedrock_custom_tools: List[Any] = _format_tools(custom_tools)
            if strict is not None:
                for formatted_tool in bedrock_custom_tools:
                    if (
                        isinstance(formatted_tool, dict)
                        and "toolSpec" in formatted_tool
                    ):
                        formatted_tool["toolSpec"]["strict"] = strict  # type: ignore[assignment]
            all_tools: List[Any] = bedrock_custom_tools + system_tools
            tool_config: Dict[str, Any] = {"tools": all_tools}
            if resolved_tool_choice:
                tool_config["toolChoice"] = resolved_tool_choice
            return self.bind(toolConfig=tool_config, **kwargs)

        formatted_custom_tools: List[Any] = []
        for tool in custom_tools:
            if _is_cache_point(tool):
                formatted_custom_tools.append(tool)
            else:
                try:
                    formatted_custom_tools.append(
                        convert_to_openai_tool(tool, strict=strict)
                    )
                except Exception:
                    formatted = _format_tools([tool])[0]
                    if strict is not None and "toolSpec" in formatted:
                        formatted["toolSpec"]["strict"] = strict  # type: ignore[assignment]
                    formatted_custom_tools.append(formatted)

        return self.bind(
            tools=formatted_custom_tools,
            tool_choice=resolved_tool_choice,
            **kwargs,
        )

    def with_structured_output(
        self,
        schema: _DictOrPydanticClass,
        *,
        include_raw: bool = False,
        method: Literal[
            "function_calling", "json_schema", "prompt_prefill"
        ] = "function_calling",
        strict: Optional[bool] = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Union[Dict, BaseModel]]:
        if method != "function_calling" and strict is not None:
            warnings.warn(
                "The 'strict' parameter only applies to "
                "method='function_calling'; it is ignored for "
                f"method='{method}'.",
                stacklevel=2,
            )
        if method == "json_schema":
            return self._with_structured_output_json_schema(
                schema, include_raw=include_raw, **kwargs
            )
        if method == "prompt_prefill":
            return self._with_structured_output_prompt_prefill(
                schema, include_raw=include_raw, **kwargs
            )
        return self._with_structured_output_function_calling(
            schema, include_raw=include_raw, strict=strict, **kwargs
        )

    def _with_structured_output_function_calling(
        self,
        schema: _DictOrPydanticClass,
        *,
        include_raw: bool = False,
        strict: Optional[bool] = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Union[Dict, BaseModel]]:
        supports_tool_choice_values = self.supports_tool_choice_values or ()
        if "tool" in supports_tool_choice_values:
            tool_choice = convert_to_openai_function(schema)["name"]
        elif "any" in supports_tool_choice_values:
            tool_choice = "any"
        else:
            tool_choice = None
        try:
            llm = self.bind_tools(
                [schema],
                tool_choice=tool_choice,
                strict=strict,
                ls_structured_output_format={
                    "kwargs": {"method": "function_calling"},
                    "schema": convert_to_openai_tool(schema),
                },
            )
        except Exception:
            llm = self.bind_tools([schema], tool_choice=tool_choice, strict=strict)

        schema_properties = (
            convert_to_openai_tool(schema)["function"].get("parameters") or {}
        ).get("properties") or None

        if isinstance(schema, type) and is_basemodel_subclass(schema):
            if self.disable_streaming:
                output_parser: OutputParserLike = ToolsOutputParser(
                    first_tool_only=True,
                    pydantic_schemas=[schema],
                    schema_properties=schema_properties,
                )
            else:
                output_parser = _RepairingPydanticToolsParser(
                    tools=[schema],
                    first_tool_only=True,
                    schema_properties=schema_properties,
                )
        else:
            tool_name = convert_to_openai_tool(schema)["function"]["name"]
            if self.disable_streaming:
                output_parser = ToolsOutputParser(
                    first_tool_only=True,
                    args_only=True,
                    schema_properties=schema_properties,
                )
            else:
                output_parser = _RepairingJsonOutputKeyToolsParser(
                    key_name=tool_name,
                    first_tool_only=True,
                    schema_properties=schema_properties,
                )

        base_model = self._get_base_model()
        if tool_choice is None and (
            forced_tool_choice_unsupported(base_model)
            or thinking_forced_tool_use_unsupported(base_model)
        ):
            admonition = self._missing_structured_output_tool_message()
            warnings.warn(admonition)

            def require_tool(message: AIMessage) -> AIMessage:
                if not message.tool_calls:
                    raise OutputParserException(admonition)
                return message

            parser = RunnableLambda(require_tool) | output_parser
            if not include_raw:
                return llm | parser

            def parse_raw(message: AIMessage) -> AddableDict:
                try:
                    return AddableDict(
                        parsed=parser.invoke(message), parsing_error=None
                    )
                except Exception as error:
                    return AddableDict(parsed=None, parsing_error=error)

            def parse_stream(messages: Iterator[AIMessage]) -> Iterator[AddableDict]:
                raw = None
                for chunk in messages:
                    yield AddableDict(raw=chunk)
                    raw = (
                        raw + chunk
                        if isinstance(raw, AIMessageChunk)
                        and isinstance(chunk, AIMessageChunk)
                        else chunk
                    )
                if raw is not None:
                    yield parse_raw(raw)

            async def parse_astream(
                messages: AsyncIterator[AIMessage],
            ) -> AsyncIterator[AddableDict]:
                raw = None
                async for chunk in messages:
                    yield AddableDict(raw=chunk)
                    raw = (
                        raw + chunk
                        if isinstance(raw, AIMessageChunk)
                        and isinstance(chunk, AIMessageChunk)
                        else chunk
                    )
                if raw is not None:
                    yield parse_raw(raw)

            return llm | RunnableGenerator(parse_stream, parse_astream)

        if include_raw:
            parser_assign = RunnablePassthrough.assign(
                parsed=itemgetter("raw") | output_parser, parsing_error=lambda _: None
            )
            parser_none = RunnablePassthrough.assign(parsed=lambda _: None)
            parser_with_fallback = parser_assign.with_fallbacks(
                [parser_none], exception_key="parsing_error"
            )
            return RunnableMap(raw=llm) | parser_with_fallback
        else:
            return llm | output_parser

    def _with_structured_output_json_schema(
        self,
        schema: _DictOrPydanticClass,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Union[Dict, BaseModel]]:
        if isinstance(schema, type) and is_basemodel_subclass(schema):
            json_schema = schema.model_json_schema()
            schema_name = schema.__name__
            schema_description = schema.__doc__ or schema_name
        elif isinstance(schema, dict):
            json_schema = copy.deepcopy(schema)
            schema_name = str(schema.get("title", schema.get("name", "output_schema")))
            schema_description = str(schema.get("description", schema_name))
        else:
            msg = (
                f"Unsupported schema type: {type(schema)}. "
                "Expected a Pydantic model class or a dict."
            )
            raise ValueError(msg)

        # Bedrock structured outputs require additionalProperties: false on all
        # object-type schemas. Recursively ensure compliance.
        _set_additional_properties_false(json_schema)

        output_config = {
            "textFormat": {
                "type": "json_schema",
                "structure": {
                    "jsonSchema": {
                        "schema": json.dumps(json_schema, ensure_ascii=False),
                        "name": schema_name,
                        "description": schema_description,
                    }
                },
            }
        }

        try:
            llm = self.bind(
                output_config=output_config,
                ls_structured_output_format={
                    "kwargs": {"method": "json_schema"},
                    "schema": json_schema,
                },
                **kwargs,
            )
        except Exception:
            llm = self.bind(output_config=output_config, **kwargs)

        if isinstance(schema, type) and is_basemodel_subclass(schema):
            from langchain_core.output_parsers import PydanticOutputParser

            output_parser: OutputParserLike = PydanticOutputParser(
                pydantic_object=schema
            )
        else:
            from langchain_core.output_parsers import JsonOutputParser

            output_parser = JsonOutputParser()

        if include_raw:
            parser_assign = RunnablePassthrough.assign(
                parsed=itemgetter("raw") | output_parser, parsing_error=lambda _: None
            )
            parser_none = RunnablePassthrough.assign(parsed=lambda _: None)
            parser_with_fallback = parser_assign.with_fallbacks(
                [parser_none], exception_key="parsing_error"
            )
            return RunnableMap(raw=llm) | parser_with_fallback
        else:
            return llm | output_parser

    def _with_structured_output_prompt_prefill(
        self,
        schema: _DictOrPydanticClass,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Union[Dict, BaseModel]]:
        """Structured output via assistant-message prefill and a stop sequence.

        Targets models that lack native JSON-schema support or adequate
        performance in forced tool-calling mode (notably Amazon Nova). The
        system message is augmented with the JSON schema,
        an assistant turn is prefilled with ``\\`\\`\\`json`` to force the model to
        start a JSON code block, and ``stop=["\\`\\`\\`"]`` halts generation at the
        closing fence. The resulting text is parsed against ``schema``.
        """
        if isinstance(schema, type) and is_basemodel_subclass(schema):
            json_schema = dict(schema.model_json_schema().items())
        elif isinstance(schema, dict):
            json_schema = copy.deepcopy(schema)
        else:
            msg = (
                f"Unsupported schema type: {type(schema)}. "
                "Expected a Pydantic model class or a dict."
            )
            raise ValueError(msg)

        instructions = _prompt_prefill_instructions(json_schema)

        def _prepare(inp: LanguageModelInput) -> List[BaseMessage]:
            messages = self._convert_input(inp).to_messages()
            messages = _append_to_system_message(messages, instructions)
            return [*messages, AIMessage(content=_PROMPT_PREFILL_VALUE)]

        prepare = RunnableLambda(_prepare)

        user_stops = kwargs.pop("stop", None) or []
        existing_stops = self.stop_sequences or []
        merged_stops = list(set(existing_stops + user_stops + [_PROMPT_PREFILL_STOP]))

        try:
            llm = self.bind(
                stop=merged_stops,
                ls_structured_output_format={
                    "kwargs": {"method": "prompt_prefill"},
                    "schema": json_schema,
                },
                **kwargs,
            )
        except Exception:
            llm = self.bind(stop=merged_stops, **kwargs)

        if isinstance(schema, type) and is_basemodel_subclass(schema):
            from langchain_core.output_parsers import PydanticOutputParser

            output_parser: OutputParserLike = PydanticOutputParser(
                pydantic_object=schema
            )
        else:
            from langchain_core.output_parsers import JsonOutputParser

            output_parser = JsonOutputParser()

        if include_raw:
            parser_assign = RunnablePassthrough.assign(
                parsed=itemgetter("raw") | output_parser,
                parsing_error=lambda _: None,
            )
            parser_none = RunnablePassthrough.assign(parsed=lambda _: None)
            parser_with_fallback = parser_assign.with_fallbacks(
                [parser_none], exception_key="parsing_error"
            )
            return prepare | RunnableMap(raw=llm) | parser_with_fallback
        return prepare | llm | output_parser

    def _converse_params(
        self,
        *,
        stop: Optional[List[str]] = None,
        stopSequences: Optional[List[str]] = None,
        maxTokens: Optional[List[str]] = None,
        temperature: Optional[float] = None,
        topP: Optional[float] = None,
        tools: Optional[List] = None,
        toolChoice: Optional[dict] = None,
        modelId: Optional[str] = None,
        inferenceConfig: Optional[dict] = None,
        toolConfig: Optional[dict] = None,
        additionalModelRequestFields: Optional[dict] = None,
        additionalModelResponseFieldPaths: Optional[List[str]] = None,
        guardrailConfig: Optional[dict] = None,
        performanceConfig: Optional[Mapping[str, Any]] = None,
        serviceTier: Optional[
            Literal["priority", "default", "flex", "reserved", "ultrafast"]
        ] = None,
        requestMetadata: Optional[dict] = None,
        outputConfig: Optional[dict] = None,
        stream: Optional[bool] = True,
    ) -> Dict[str, Any]:
        if not inferenceConfig:
            # Check if we need to unset maxTokens for high reasoning effort
            final_additional_fields = (
                additionalModelRequestFields or self.additional_model_request_fields
            )
            should_unset_max_tokens = False

            if final_additional_fields:
                reasoning_config = final_additional_fields.get("reasoningConfig", {})
                if (
                    reasoning_config.get("type") == "enabled"
                    and reasoning_config.get("maxReasoningEffort") == "high"
                ):
                    should_unset_max_tokens = True

            resolved_temperature = (
                self.temperature if temperature is None else temperature
            )
            resolved_top_p = self.top_p if topP is None else topP

            # Some models (e.g. Claude Opus 4.7+) no longer accept ``temperature``
            # or ``topP`` and reject any request that includes them. When the model
            # profile reports temperature is unsupported, drop both rather than let
            # Bedrock fail the call with a validation error.
            if self.profile and self.profile.get("temperature") is False:
                ignored = []
                if resolved_temperature is not None:
                    ignored.append("temperature")
                if resolved_top_p is not None:
                    ignored.append("top_p")
                if ignored:
                    warnings.warn(
                        f"Model {self._get_base_model()} does not support "
                        f"{' or '.join(ignored)}; ignoring the provided "
                        f"value{'s' if len(ignored) > 1 else ''}.",
                        stacklevel=2,
                    )
                resolved_temperature = None
                resolved_top_p = None

            inferenceConfig = {
                "maxTokens": None
                if should_unset_max_tokens
                else (maxTokens or self.max_tokens),
                "temperature": resolved_temperature,
                "topP": resolved_top_p,
                "stopSequences": stop or stopSequences or self.stop_sequences,
            }
        if not toolConfig and tools:
            toolChoice = _format_tool_choice(toolChoice) if toolChoice else None
            toolConfig = {"tools": _format_tools(tools), "toolChoice": toolChoice}

        tier = serviceTier or self.service_tier

        # Merge additional_model_request_fields: invoke-level values override
        # constructor defaults. Values are passed through without key
        # transformation -- the user is responsible for providing keys in
        # the specific format that the target model expects.
        constructor_fields = self.additional_model_request_fields
        invoke_fields = additionalModelRequestFields

        if constructor_fields or invoke_fields:
            merged_additional_fields = {
                **(constructor_fields or {}),
                **(invoke_fields or {}),
            }
        else:
            merged_additional_fields = {}

        if tier == "ultrafast":
            merged_additional_fields.setdefault("service_tier", tier)
            tier = None

        return _drop_none(
            {
                "modelId": modelId or self.model_id,
                "inferenceConfig": inferenceConfig,
                "toolConfig": toolConfig,
                "additionalModelRequestFields": merged_additional_fields or None,
                "additionalModelResponseFieldPaths": (
                    additionalModelResponseFieldPaths
                    or self.additional_model_response_field_paths
                ),
                "guardrailConfig": _snake_to_camel_keys(
                    guardrailConfig or self.guardrail_config
                ),
                "performanceConfig": performanceConfig or self.performance_config,
                "serviceTier": {"type": tier} if tier else None,
                "requestMetadata": requestMetadata or self.request_metadata,
                "outputConfig": outputConfig or self.output_config,
            }
        )

    def _get_invocation_params(
        self, stop: Optional[List[str]] = None, **kwargs: Any
    ) -> Dict[str, Any]:
        """Get the parameters used to invoke the model, for tracing purposes."""
        return {
            "model": self.base_model_id or self.model_id,
            **super()._get_invocation_params(stop=stop, **kwargs),
        }

    def _get_ls_params(
        self, stop: Optional[List[str]] = None, **kwargs: Any
    ) -> LangSmithParams:
        """Get standard params for tracing."""
        params = self._get_invocation_params(stop=stop, **kwargs)
        ls_params = LangSmithParams(
            ls_provider="amazon_bedrock",
            ls_model_name=params.get("model") or self.base_model_id or self.model_id,
            ls_model_type="chat",
            ls_temperature=params.get("temperature", self.temperature),
        )
        if ls_max_tokens := params.get("max_tokens", self.max_tokens):
            ls_params["ls_max_tokens"] = ls_max_tokens
        if ls_stop := stop or params.get("stop", None):
            ls_params["ls_stop"] = ls_stop
        ls_params["ls_invocation_params"] = {}  # type: ignore
        if self.provider is not None:
            ls_params["ls_invocation_params"]["provider"] = self.provider  # type: ignore
        if self.region_name is not None:
            ls_params["ls_invocation_params"]["region_name"] = self.region_name  # type: ignore
        elif inferred_region_name := _infer_region_name_from_client(self.client):
            ls_params["ls_invocation_params"]["region_name"] = (  # type: ignore
                inferred_region_name
            )
        return ls_params

    @property
    def _llm_type(self) -> str:
        """Return type of chat model."""
        return "amazon_bedrock_converse_chat"

    @classmethod
    def is_lc_serializable(cls) -> bool:
        return True

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        return ["langchain_aws", "chat_models"]

    @property
    def lc_secrets(self) -> Dict[str, str]:
        return {
            "aws_access_key_id": "AWS_ACCESS_KEY_ID",
            "aws_secret_access_key": "AWS_SECRET_ACCESS_KEY",
            "aws_session_token": "AWS_SESSION_TOKEN",
            "bedrock_api_key": "AWS_BEARER_TOKEN_BEDROCK",
        }

    def get_num_tokens_from_messages(
        self,
        messages: list[BaseMessage],
        tools: Optional[Sequence] = None,
    ) -> int:
        """
        Get the number of tokens in the messages using AWS Bedrock count_tokens API.

        This method uses AWS Bedrock's count_tokens API which provides accurate
        token counting for supported models before inference. Falls back to the base
        implementation for unsupported models.

        Args:
            messages: The message inputs to tokenize.
            tools: Tool schemas (ignored, unsupported by count_tokens API).

        Returns:
            The number of input tokens in the messages.
        """
        model_id = self._get_base_model()
        # Check if the model supports count_tokens API
        if not count_tokens_api_supported_for_model(model_id):
            return super().get_num_tokens_from_messages(messages, tools=tools)

        if tools is not None:
            warnings.warn(
                "Tool schemas are not yet supported by AWS Bedrock count_tokens API. "
                "Ignoring tools parameter.",
                stacklevel=2,
            )

        try:
            bedrock_messages, system = (
                (self.raw_blocks, [])
                if self.raw_blocks
                else _messages_to_bedrock(
                    messages,
                    self.system,
                    model_id=self._get_base_model(),
                    provider=self.provider,
                    mid_conversation_system_messages=self._mid_conversation_system_messages,
                )
            )

            input_data = {"converse": {"messages": bedrock_messages}}
            if system:
                input_data["converse"]["system"] = system

            response = self.client.count_tokens(modelId=model_id, input=input_data)
            return response["inputTokens"]

        except Exception as e:
            logger.warning(f"count_tokens API failed: {e}. Using fallback.")
            return super().get_num_tokens_from_messages(messages, tools=tools)


_base_wso_doc = BaseChatModel.with_structured_output.__doc__ or ""
_method_doc = """\
    method: The method for structured output generation. Supported
        options are ``"function_calling"``, ``"json_schema"``, and
        ``"prompt_prefill"``.

        - ``"function_calling"`` (default): Uses forced tool calling to
          generate structured output.
        - ``"json_schema"``: Uses Bedrock's native ``outputConfig``
          with ``textFormat`` to constrain model output to a JSON schema.
          Only supported on select models (e.g., Claude 4.5 and later,
          select open-weight models). See the `Bedrock structured output
          documentation
          <https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html>`_
          for the latest supported models.
        - ``"prompt_prefill"``: Augments the system message with the JSON
          schema, prefills an assistant turn with a ``\\`\\`\\`json`` fence
          and stops generation at the closing fence. Useful for models
          without native JSON-schema (Amazon Nova).

"""
ChatBedrockConverse.with_structured_output.__doc__ = _base_wso_doc.replace(
    "Raises:", _method_doc + "Raises:", 1
)


_PROMPT_PREFILL_VALUE = "```json"
_PROMPT_PREFILL_STOP = "```"

_PROMPT_PREFILL_INSTRUCTIONS = """You MUST respond with a single JSON object matching the schema provided. For this schema you'll be provided with all the "properties" and their types, as well as the required properties.

As an example, for the schema {{"properties": {{"foo": {{"title": "Foo", "description": "a list of strings", "type": "array", "items": {{"type": "string"}}}}}}, "required": ["foo"]}}
the object {{"foo": ["bar", "baz"]}} is a well-formatted instance of the schema. The object {{"properties": {{"foo": ["bar", "baz"]}}}} is NOT well-formatted.

Do not include any preamble, explanation, or text outside the JSON. Wrap the JSON in a ```json ... ``` fenced code block.

## Response Schema:
{schema}
"""  # noqa: E501


def _prompt_prefill_instructions(json_schema: dict) -> str:
    if "title" in json_schema:
        del json_schema["title"]
    if "type" in json_schema:
        del json_schema["type"]

    return _PROMPT_PREFILL_INSTRUCTIONS.format(
        schema=json.dumps(json_schema, indent=2, ensure_ascii=False)
    )


def _append_to_system_message(
    messages: List[BaseMessage], text: str
) -> List[BaseMessage]:
    """Append ``text`` to the existing leading SystemMessage, or prepend one.

    For block-style content, appends to the *last* text block (rather than as a
    new trailing block) so any subsequent cache-point blocks continue to cover
    the appended text.
    """
    if not messages or not isinstance(messages[0], SystemMessage):
        return [SystemMessage(content=text), *messages]

    system_message = messages[0]
    existing = system_message.content
    if isinstance(existing, str):
        new_content: Any = existing + "\n\n" + text
    else:
        new_content = list(existing)
        last_text_idx = next(
            (
                i
                for i in range(len(new_content) - 1, -1, -1)
                if isinstance(new_content[i], dict) and "text" in new_content[i]
            ),
            None,
        )
        if last_text_idx is None:
            new_content.append({"text": text})
        else:
            block = dict(new_content[last_text_idx])
            block["text"] = block["text"] + "\n\n" + text
            new_content[last_text_idx] = block

    return [SystemMessage(content=new_content), *messages[1:]]


class BedrockContextOverflowError(ClientError, ContextOverflowError):
    """ClientError raised when input exceeds the Bedrock model's context window."""

    def __reduce__(self) -> Tuple[Any, ...]:
        # ClientError.__reduce__ rebuilds a plain ClientError, losing the overflow type.
        return BedrockContextOverflowError, (self.response, self.operation_name)


# Lowercased fragments of the ValidationException messages Bedrock returns when
# the prompt exceeds the model's context window.
_CONTEXT_OVERFLOW_MARKERS = (
    # Claude Sonnet 4.5, DeepSeek R1
    "input is too long",
    # Claude Haiku 4.5 and newer Claude models; also matched by langchain-anthropic
    "prompt is too long",
    # Amazon Nova
    "input tokens exceeded",
    # Meta Llama, Mistral, and other open-weight models (gpt-oss, Qwen, DeepSeek V3)
    "maximum context length",
    # OpenAI GPT; also matched by langchain-openai
    "context_length_exceeded",
    "exceeds the context window",
    "input tokens exceed the configured limit",
    # Kimi K3
    "exceed model maximum",
    # matched by LiteLLM (Bedrock, vLLM/SGLang)
    "too many input tokens",
    "is longer than the model's context length",
)


_CONTEXT_OVERFLOW_ERROR_TYPES: Dict[
    Type[ClientError], Type[BedrockContextOverflowError]
] = {}


def _context_overflow_error_type(
    error_type: Type[ClientError],
) -> Type[BedrockContextOverflowError]:
    """Return a subclass of both `error_type` and `BedrockContextOverflowError`.

    Subclassing the original type keeps handlers that catch boto3's modeled
    exceptions, such as `client.exceptions.ValidationException`, working.
    """
    if issubclass(BedrockContextOverflowError, error_type):
        return BedrockContextOverflowError
    if error_type not in _CONTEXT_OVERFLOW_ERROR_TYPES:
        _CONTEXT_OVERFLOW_ERROR_TYPES[error_type] = cast(
            Type[BedrockContextOverflowError],
            type(error_type.__name__, (error_type, BedrockContextOverflowError), {}),
        )
    return _CONTEXT_OVERFLOW_ERROR_TYPES[error_type]


def _raise_if_context_overflow(error: ClientError) -> None:
    """Re-raise `error` as a `ContextOverflowError` if it reports a context overflow.

    Args:
        error: The ClientError from boto3.

    Raises:
        BedrockContextOverflowError: If the error is a context window overflow.
    """
    error_info = error.response.get("Error", {})
    # Event stream errors use a lowercase code, e.g. "validationException".
    if str(error_info.get("Code", "")).lower() != "validationexception":
        return
    error_message = str(error_info.get("Message", "")).lower()
    if any(marker in error_message for marker in _CONTEXT_OVERFLOW_MARKERS):
        overflow_type = _context_overflow_error_type(type(error))
        raise overflow_type(error.response, error.operation_name) from error


def _handle_bedrock_error(error: ClientError) -> None:
    """Handle Bedrock API errors and provide enhanced error messages.

    Args:
        error: The ClientError from boto3

    Raises:
        BedrockContextOverflowError: If the input exceeds the model's context window
        ValueError: Enhanced error with helpful message for IAM permission issues
        ClientError: Re-raises the original error if not a known case
    """
    _raise_if_context_overflow(error)

    error_code = str(error.response.get("Error", {}).get("Code", ""))
    error_message = str(error)

    # Check for InvokeTool permission errors
    if error_code == "AccessDeniedException" and "InvokeTool" in error_message:
        raise ValueError(
            "System tools require 'bedrock:InvokeTool' IAM permission. "
            "Please add this permission to your IAM role/user policy. "
            "Example policy statement:\n"
            "{\n"
            '  "Effect": "Allow",\n'
            '  "Action": ["bedrock:InvokeModel"],\n'
            '  "Resource": "arn:aws:bedrock:*::foundation-model/*"\n'
            "}\n"
            f"Original error: {error}"
        ) from error

    # Re-raise other errors unchanged
    raise error


_REASONING_BLOCK_TYPES = frozenset(
    {"reasoning", "reasoning_content", "thinking", "redacted_thinking"}
)


def _known_model_provider(model_id: Optional[str]) -> Optional[str]:
    """Return the provider encoded in a Bedrock model ID, or `None` if unknowable.

    ARNs for custom, provisioned, and application inference profile models do
    not encode the provider.
    """
    if not model_id or model_id.startswith("arn:"):
        return None
    return parse_model_provider(model_id).lower()


def _drop_foreign_reasoning(
    message: AIMessage,
    *,
    model_id: Optional[str],
    provider: Optional[str],
) -> AIMessage:
    """Drop reasoning blocks that a different model provider produced.

    Reasoning carries provider-specific state (signatures, encrypted payloads)
    that other providers reject outright, so replaying it after switching
    models mid-thread fails the request. When either side's provider is
    unknown, the message is returned unchanged.

    Args:
        message: Assistant message in Converse content format.
        model_id: Model ID of the model the request is being sent to.
        provider: Provider of the model the request is being sent to, which
            takes precedence over the one parsed from `model_id`.

    Returns:
        The message, or a copy of it without reasoning blocks.
    """
    if isinstance(message.content, str):
        return message
    if message.response_metadata.get("model_provider") not in (
        None,
        "bedrock_converse",
        "bedrock",
    ):
        return message
    model_name = message.response_metadata.get("model_name")
    source_provider = (
        _known_model_provider(model_name) if isinstance(model_name, str) else None
    )
    target_provider = (provider or "").lower() or _known_model_provider(model_id)
    if (
        source_provider is None
        or target_provider is None
        or source_provider == target_provider
    ):
        return message

    content = [
        block
        for block in message.content
        if not (isinstance(block, dict) and block.get("type") in _REASONING_BLOCK_TYPES)
    ]
    if len(content) == len(message.content):
        return message
    logger.debug(
        "Dropping reasoning blocks produced by provider %s; %s rejects them",
        source_provider,
        target_provider,
    )
    return message.model_copy(update={"content": content})


def _next_non_system_is_ai(messages: Sequence[BaseMessage], index: int) -> bool:
    """Whether the first non-system message after `index` is an AI message."""
    for message in messages[index + 1 :]:
        if not isinstance(message, SystemMessage):
            return isinstance(message, AIMessage)
    return False


def _warn_system_message_hoisted(model_id: Optional[str]) -> None:
    """Warn that a non-leading system message was hoisted into `system`."""
    warnings.warn(
        "A non-leading `SystemMessage` was moved to the top-level `system` field "
        "and now applies to the entire conversation. Converse sends a system "
        "message in place only after a human or tool message and before an AI "
        f"message (model: {model_id!r}).",
        UserWarning,
        stacklevel=4,
    )


def _messages_to_bedrock(
    messages: List[BaseMessage],
    system: Optional[List[Union[str, Dict[str, Any]]]] = None,
    *,
    model_id: Optional[str] = None,
    provider: Optional[str] = None,
    mid_conversation_system_messages: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Handle Bedrock converse and Anthropic style content blocks.

    A leading system message goes to `system`. With
    `mid_conversation_system_messages`, a later one is sent in place where Converse
    accepts it, after a human or tool message and before an AI message, and is
    hoisted into `system` otherwise.
    """
    for idx, message in enumerate(messages):
        if not isinstance(message, AIMessage):
            continue
        model_provider = message.response_metadata.get("model_provider")
        # Translate v1 content
        if message.response_metadata.get("output_version") == "v1":
            messages[idx] = message.model_copy(
                update={
                    "content": _convert_from_v1_to_converse(
                        cast(list[types.ContentBlock], message.content),
                        model_provider,
                    )
                }
            )
        elif model_provider not in (None, "bedrock_converse", "bedrock"):
            try:
                normalized = message.content_blocks
            except Exception:
                logger.debug(
                    "content_blocks normalization failed for message %d; "
                    "serializing raw content.",
                    idx,
                    exc_info=True,
                )
            else:
                messages[idx] = message.model_copy(
                    update={"content": cast(list, normalized)}
                )
        messages[idx] = _drop_foreign_reasoning(
            cast(AIMessage, messages[idx]), model_id=model_id, provider=provider
        )

    bedrock_messages: List[Dict[str, Any]] = []
    bedrock_system: List[Dict[str, Any]] = []
    trimmed_messages = trim_message_whitespace(messages)
    messages = merge_message_runs(trimmed_messages)

    if system:
        sys_param_to_bedrock = []
        for s in system:
            if isinstance(s, str):
                sys_param_to_bedrock.append({"text": s})
            else:
                sys_param_to_bedrock.append(s)
        bedrock_system.extend(sys_param_to_bedrock)

    fallback_document_names: Dict[str, int] = {}
    # Other providers' server tool results, waiting for the user turn that follows.
    pending_results: List[Dict[str, Any]] = []
    for msg_idx, msg in enumerate(messages):
        msg_content = msg.content
        if isinstance(msg, AIMessage):
            _append_to_user_turn(bedrock_messages, pending_results)
            msg_content, pending_results = _split_foreign_server_tool_results(
                msg_content
            )
        # Dropping is scoped to assistant turns: that is where replayed
        # cross-provider history shows up, and where a rejected block would
        # otherwise fail a request the caller cannot repair. Other roles keep
        # raising, so a block this module simply does not handle yet stays a
        # loud bug rather than silently vanishing from the prompt.
        content = _lc_content_to_bedrock(
            msg_content,
            drop_unsupported=isinstance(msg, AIMessage),
            model_id=model_id,
            fallback_document_names=fallback_document_names,
        )
        if isinstance(msg, HumanMessage):
            _append_to_user_turn(bedrock_messages, pending_results)
            pending_results = []
            # If there's a human, tool, human message sequence, the
            # tool message will be merged with the first human message, so the second
            # human message will now be preceded by a human message and should also
            # be merged with it.
            if bedrock_messages and bedrock_messages[-1]["role"] == "user":
                bedrock_messages[-1]["content"].extend(content)
            else:
                bedrock_messages.append({"role": "user", "content": content})
        elif isinstance(msg, AIMessage):
            content = _upsert_tool_calls_to_bedrock_content(content, msg.tool_calls)
            if not content:
                # Nothing survived: blocks may have been dropped as unsupported,
                # or held only unsigned reasoning or empty text. Bedrock rejects
                # an empty content list, so stand in a placeholder — and say so
                # unconditionally, since an erased turn changes what the model
                # sees rather than merely trimming one block from it.
                logger.warning(
                    "Assistant message at index %d has no content Bedrock can "
                    "accept; sending %r in its place.",
                    msg_idx,
                    EMPTY_CONTENT,
                )
                logger.debug(
                    "Assistant message at index %d held %s",
                    msg_idx,
                    msg.content,
                )
                content = _empty_content_fallback(content)
            bedrock_messages.append({"role": "assistant", "content": content})
        elif isinstance(msg, SystemMessage):
            if not bedrock_messages:
                bedrock_system.extend(content)
            elif (
                mid_conversation_system_messages
                and bedrock_messages[-1]["role"] == "user"
                and _next_non_system_is_ai(messages, msg_idx)
                and all(set(block) <= {"text", "cachePoint"} for block in content)
            ):
                _append_to_user_turn(bedrock_messages, pending_results)
                pending_results = []
                bedrock_messages.append({"role": "system", "content": content})
            else:
                if mid_conversation_system_messages:
                    _warn_system_message_hoisted(model_id)
                bedrock_system.extend(content)
        elif isinstance(msg, ToolMessage):
            if bedrock_messages and bedrock_messages[-1]["role"] == "user":
                curr = bedrock_messages.pop()
            else:
                curr = {"role": "user", "content": []}

            tool_result_content = []
            image_blocks = []
            special_blocks = []
            hoist_images = bool(provider) and provider not in (
                "anthropic",
                "amazon",
                "meta",
            )

            for block in content:
                if _is_cache_point(block):
                    special_blocks.append(block)
                elif hoist_images and isinstance(block, dict) and "image" in block:
                    image_blocks.append(block)
                else:
                    tool_result_content.append(block)

            curr["content"].extend(
                [
                    {
                        "toolResult": {
                            "content": _empty_content_fallback(tool_result_content),
                            "toolUseId": msg.tool_call_id,
                            "status": msg.status,
                        }
                    },
                    *image_blocks,
                    *special_blocks,
                ]
            )
            bedrock_messages.append(curr)
        else:
            raise ValueError(f"Unsupported message type {type(msg)}")

    _append_to_user_turn(bedrock_messages, pending_results)
    if not bedrock_messages:
        bedrock_messages.append({"role": "user", "content": [{"text": EMPTY_CONTENT}]})
    _make_tool_use_names_valid(bedrock_messages)

    return bedrock_messages, bedrock_system


_FINISH_REASONS: Dict[str, str] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_call",
    "guardrail_intervened": "content_filter",
    "content_filtered": "content_filter",
    "model_context_window_exceeded": "context_exceeded",
    "malformed_model_output": "error",
    "malformed_tool_use": "error",
}


def _finish_reason_fields(stop_reason: Optional[str]) -> Dict[str, str]:
    """Map Converse `stopReason` onto the shared finish fields."""
    if not stop_reason:
        return {}
    return {
        "finish_reason": stop_reason,
        "normalized_finish_reason": _FINISH_REASONS.get(stop_reason, "other"),
    }


def _extract_response_metadata(response: Dict[str, Any]) -> Dict[str, Any]:
    response_metadata = response
    # response_metadata only supports string, list or dict
    if "metrics" in response and "latencyMs" in response["metrics"]:
        response_metadata["metrics"]["latencyMs"] = [response["metrics"]["latencyMs"]]
    response_metadata.update(_finish_reason_fields(response.get("stopReason")))

    return response_metadata


def _extract_thinking_tokens(
    additional_fields: Optional[Dict[str, Any]],
) -> Optional[int]:
    """Read thinking tokens from `additionalModelResponseFields` (`["/usage"]`)."""
    usage = (additional_fields or {}).get("usage")
    details = usage.get("output_tokens_details") if isinstance(usage, dict) else None
    tokens = details.get("thinking_tokens") if isinstance(details, dict) else None
    return tokens if isinstance(tokens, int) else None


def _extract_usage_metadata(
    response: Dict[str, Any], *, reasoning_tokens: Optional[int] = None
) -> UsageMetadata:
    usage_dict = response.pop("usage")

    bedrock_input_tokens = usage_dict.get("inputTokens", 0)
    output_tokens = usage_dict.get("outputTokens", 0)
    cache_read_input_tokens = usage_dict.get("cacheReadInputTokens", 0)
    cache_write_input_tokens = usage_dict.get("cacheWriteInputTokens", 0)
    input_tokens = (
        bedrock_input_tokens + cache_read_input_tokens + cache_write_input_tokens
    )
    total_tokens = usage_dict.get("totalTokens", input_tokens + output_tokens)

    input_token_details: dict = {
        "cache_read": cache_read_input_tokens,
        "cache_creation": cache_write_input_tokens,
    }

    # Parse per-TTL cache breakdown from cacheDetails (if present)
    cache_details = usage_dict.get("cacheDetails", [])
    if cache_details:
        cache_5m = sum(
            d.get("inputTokens", 0) for d in cache_details if d.get("ttl") == "5m"
        )
        cache_1h = sum(
            d.get("inputTokens", 0) for d in cache_details if d.get("ttl") == "1h"
        )
        if cache_5m:
            input_token_details["ephemeral_5m_input_tokens"] = cache_5m
        if cache_1h:
            input_token_details["ephemeral_1h_input_tokens"] = cache_1h
        if cache_5m + cache_1h > 0:
            input_token_details["cache_creation"] = 0

    usage = UsageMetadata(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_token_details=InputTokenDetails(
            **{k: v for k, v in input_token_details.items() if v is not None},
        ),
        total_tokens=total_tokens,
    )
    # Thinking tokens are a subset of output_tokens, not additive.
    if reasoning_tokens is not None:
        usage["output_token_details"] = OutputTokenDetails(reasoning=reasoning_tokens)
    return usage


def _inline_reasoning_tags(
    provider: str, model_id_lower: str
) -> Optional[Tuple[str, str]]:
    """Return ``(open_tag, close_tag)`` for models that emit inline reasoning as text.

    Each branch encodes observed, undocumented behavior, not an API contract; back new
    branches with a reproduction.
    """
    is_nova_v1 = "nova" in model_id_lower and "nova-2" not in model_id_lower
    if provider == "amazon" and is_nova_v1:
        return ("<thinking>", "</thinking>")
    # Future, additive only, e.g.:
    # elif provider == "deepseek" and "r1" in model_id_lower:
    #     return ("<think>", "</think>")
    return None


def _split_inline_reasoning(
    text: str, open_tag: str, close_tag: str
) -> List[Dict[str, Any]]:
    """Split text into ordered text / reasoning_content blocks on complete tag pairs.

    Each ``open_tag ... close_tag`` pair becomes a ``reasoning_content`` block (which
    ``_bedrock_reasoning_block`` drops on round-trips, since these models reject
    reasoning content); surrounding text stays as ``text`` blocks.
    """
    if open_tag not in text:
        return [{"type": "text", "text": text}]
    pattern = re.compile(
        re.escape(open_tag) + r"(.*?)" + re.escape(close_tag), re.DOTALL
    )

    blocks: List[Dict[str, Any]] = []
    last_end = 0
    found_pair = False

    for match in pattern.finditer(text):
        found_pair = True
        # Text preceding this reasoning pair -> text block (drop blank-only segments).
        leading = text[last_end : match.start()]
        if leading.strip():
            blocks.append({"type": "text", "text": leading})

        inner = match.group(1).strip()
        if inner:
            blocks.append(
                {
                    "type": "reasoning_content",
                    "reasoning_content": {"text": inner},
                }
            )
        last_end = match.end()

    # No complete pair: return the original text unchanged.
    if not found_pair:
        return [{"type": "text", "text": text}]

    # Trailing text after the final reasoning pair (drop blank-only segments).
    trailing = text[last_end:]
    if trailing.strip():
        blocks.append({"type": "text", "text": trailing})

    return blocks


def _expand_inline_reasoning(
    lc_content: List[Dict[str, Any]], open_tag: str, close_tag: str
) -> List[Dict[str, Any]]:
    """Re-classify inline reasoning markers in the parsed content list.

    Replaces each ``text`` block with the output of :func:`_split_inline_reasoning`;
    all other blocks pass through unchanged and with their original order.
    """
    expanded: List[Dict[str, Any]] = []
    for block in lc_content:
        if block.get("type") == "text":
            expanded.extend(_split_inline_reasoning(block["text"], open_tag, close_tag))
        else:
            expanded.append(block)
    return expanded


def _parse_response(
    response: Dict[str, Any],
    *,
    inline_reasoning_tags: Optional[Tuple[str, str]] = None,
) -> AIMessage:
    if "output" not in response:
        raise ValueError(
            "No 'output' key found in the response from the Bedrock Converse API. "
            "This usually happens due to misconfiguration of endpoint or region, "
            "ensure that you are using valid values for endpoint_url (on AWS this "
            "starts with bedrock-runtime), see: "
            "https://docs.aws.amazon.com/general/latest/gr/bedrock.html"
        )
    lc_content = _bedrock_to_lc(response.pop("output")["message"]["content"])
    if inline_reasoning_tags is not None:
        open_tag, close_tag = inline_reasoning_tags
        lc_content = _expand_inline_reasoning(lc_content, open_tag, close_tag)
    tool_calls = _extract_tool_calls(lc_content)
    usage = _extract_usage_metadata(
        response,
        reasoning_tokens=_extract_thinking_tokens(
            response.get("additionalModelResponseFields")
        ),
    )
    return AIMessage(
        content=_str_if_single_text_block(lc_content),  # type: ignore[arg-type]
        usage_metadata=usage,
        response_metadata=_extract_response_metadata(response),
        tool_calls=tool_calls,
    )


def _parse_stream_event(
    event: Dict[str, Any], *, reasoning_tokens: Optional[int] = None
) -> Optional[BaseMessageChunk]:
    if "messageStart" in event:
        # TODO: needed?
        return (
            AIMessageChunk(content=[])
            if event["messageStart"]["role"] == "assistant"
            else HumanMessageChunk(content=[])
        )
    elif "contentBlockStart" in event:
        block = {
            **_bedrock_to_lc([event["contentBlockStart"]["start"]])[0],
            "index": event["contentBlockStart"]["contentBlockIndex"],
        }
        tool_call_chunks = []
        if block["type"] == "tool_use":
            tool_call_chunks.append(
                tool_call_chunk(
                    name=block.get("name"),
                    id=block.get("id"),
                    args=block.get("input"),
                    index=event["contentBlockStart"]["contentBlockIndex"],
                )
            )
        # always keep block inside a list to preserve merging compatibility
        content = [block]

        return AIMessageChunk(
            content=cast(List[Union[str, Dict[Any, Any]]], content),
            tool_call_chunks=tool_call_chunks,
        )
    elif "contentBlockDelta" in event:
        block = {
            **_bedrock_to_lc([event["contentBlockDelta"]["delta"]])[0],
            "index": event["contentBlockDelta"]["contentBlockIndex"],
        }
        tool_call_chunks = []
        if block["type"] == "tool_use":
            tool_call_chunks.append(
                tool_call_chunk(
                    name=block.get("name"),
                    id=block.get("id"),
                    args=block.get("input"),
                    index=event["contentBlockDelta"]["contentBlockIndex"],
                )
            )
        # always keep block inside a list to preserve merging compatibility
        content = [block]

        return AIMessageChunk(
            content=cast(List[Union[str, Dict[Any, Any]]], content),
            tool_call_chunks=tool_call_chunks,
        )
    elif "contentBlockStop" in event:
        # TODO: needed?
        return AIMessageChunk(content=[])
    elif "messageStop" in event:
        # TODO: snake case response metadata?
        return AIMessageChunk(
            content="",
            response_metadata={
                **event["messageStop"],
                **_finish_reason_fields(event["messageStop"].get("stopReason")),
            },
        )
    elif "metadata" in event:
        usage = _extract_usage_metadata(
            event["metadata"], reasoning_tokens=reasoning_tokens
        )
        return AIMessageChunk(
            content="", response_metadata=event["metadata"], usage_metadata=usage
        )
    elif "Exception" in list(event.keys())[0]:
        name, info = list(event.items())[0]
        info_text = json.dumps(info, indent=2, ensure_ascii=False)
        raise ValueError(f"Received AWS exception {name}:\n\n{info_text}")
    else:
        raise ValueError(f"Received unsupported stream event:\n\n{event}")


@functools.cache
def _mime_type_to_format(mime_type: str) -> str:
    if "/" not in mime_type:
        raise ValueError(
            f"Invalid MIME type format: {mime_type}. Expected format: 'type/subtype'"
        )

    if mime_type in MIME_TO_FORMAT:
        return MIME_TO_FORMAT[mime_type]

    # Fallback to original method of splitting on "/" for simple cases
    all_formats = set(MIME_TO_FORMAT.values())
    format_part = mime_type.split("/")[1]
    if format_part in all_formats:
        return format_part

    raise ValueError(
        f"Unsupported MIME type: {mime_type}. Please refer to the Bedrock Converse API"
        " documentation for supported formats."
    )


def _fallback_document_name(
    document_bytes: bytes, fallback_document_names: Optional[Dict[str, int]]
) -> str:
    """Name an unnamed document so the same request always serializes the same way.

    Prompt caching matches on the serialized request, so the name is derived from
    the document bytes rather than generated per call. Bedrock rejects duplicate
    document names within a request, so repeats of the same bytes get ``-2``,
    ``-3`` suffixes in order of appearance.

    Args:
        document_bytes: The raw document content.
        fallback_document_names: Occurrence counts per name for the request being
            built. `None` when formatting a single block outside a request.

    Returns:
        A 12-character hex digest, suffixed when the same bytes already appeared.
    """
    name = hashlib.sha256(document_bytes).hexdigest()[:12]
    if fallback_document_names is None:
        return name
    count = fallback_document_names.get(name, 0) + 1
    fallback_document_names[name] = count
    return name if count == 1 else f"{name}-{count}"


def _format_data_content_block(
    block: dict, *, fallback_document_names: Optional[Dict[str, int]] = None
) -> dict:
    """Format standard data content block to format expected by Converse API."""
    if block["type"] == "image":
        if "base64" in block or block.get("sourceType") == "base64":
            if "mimeType" not in block:
                error_message = "mime_type key is required for base64 data."
                raise ValueError(error_message)
            formatted_block = {
                "image": {
                    "format": _mime_type_to_format(block["mimeType"]),
                    "source": {
                        "bytes": _b64str_to_bytes(
                            block.get("base64") or block.get("data", "")
                        )
                    },
                }
            }
        else:
            error_message = "Image data only supported through in-line base64 format."
            raise ValueError(error_message)

    elif block["type"] == "file":
        if "base64" in block or block.get("sourceType") == "base64":
            if "mimeType" not in block:
                error_message = "mime_type key is required for base64 data."
                raise ValueError(error_message)
            mime_type = block["mimeType"]
            if mime_type not in MIME_TO_FORMAT and (
                mime_type.startswith("text/") or mime_type == "application/xml"
            ):
                doc_format = "txt"
            else:
                doc_format = _mime_type_to_format(mime_type)
            document_bytes = _b64str_to_bytes(
                block.get("base64") or block.get("data", "")
            )
            formatted_block = {
                "document": {
                    "format": doc_format,
                    "source": {"bytes": document_bytes},
                }
            }
            if citations := block.get("citations"):
                formatted_block["document"]["citations"] = citations
            if name := block.get("name"):
                formatted_block["document"]["name"] = name
            elif name := block.get("filename"):  # OpenAI uses `filename`
                formatted_block["document"]["name"] = name
            elif (metadata := block.get("metadata")) and "name" in metadata:
                formatted_block["document"]["name"] = metadata["name"]
            elif (extras := block.get("extras")) and "name" in extras:
                formatted_block["document"]["name"] = extras["name"]
            elif (extras := block.get("extras")) and "filename" in extras:
                formatted_block["document"]["name"] = extras["filename"]
            else:
                warnings.warn(
                    "Bedrock Converse may require a filename for file inputs. Specify "
                    "a filename in the content block: {'type': 'file', "
                    "'mime_type': 'application/pdf', 'base64': '...', "
                    "'name': 'my-pdf'}"
                )
                formatted_block["document"]["name"] = _fallback_document_name(
                    document_bytes, fallback_document_names
                )
        else:
            error_message = "File data only supported through in-line base64 format."
            raise ValueError(error_message)

    elif block["type"] == "video":
        if "base64" in block or block.get("sourceType") == "base64":
            if "mimeType" not in block:
                error_message = "mime_type key is required for base64 data."
                raise ValueError(error_message)
            formatted_block = {
                "video": {
                    "format": _mime_type_to_format(block["mimeType"]),
                    "source": {
                        "bytes": _b64str_to_bytes(
                            block.get("base64") or block.get("data", "")
                        )
                    },
                }
            }
        else:
            error_message = "Video data only supported through in-line base64 format."
            raise ValueError(error_message)

    else:
        error_message = (
            f"Unsupported data content block type: '{block['type']}'. "
            f"Supported types are: 'image', 'file', 'video'."
        )
        raise ValueError(error_message)

    return formatted_block


def _format_search_result_block(block: dict) -> dict:
    """Format a search_result block into a Bedrock SearchResultBlock."""
    items = block.get("content") or []
    for item in items:
        if not (
            isinstance(item, dict)
            and item.get("type", "text") == "text"
            and "text" in item
        ):
            error_message = (
                "search_result 'content' items must be text blocks "
                f'({{"type": "text", "text": ...}}); got: {item}'
            )
            raise ValueError(error_message)

    search_result: Dict[str, Any] = {
        "source": block["source"],
        "title": block["title"],
        "content": [{"text": item["text"]} for item in items],
    }
    citations_config = block.get("citations")
    if isinstance(citations_config, dict) and "enabled" in citations_config:
        search_result["citations"] = {"enabled": citations_config["enabled"]}
    return {"searchResult": search_result}


def _empty_content_fallback(
    blocks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Return `blocks`, or a placeholder text block when it is empty.

    Bedrock rejects an empty content list, but content can legitimately empty
    out on the way here — cache points move outside their `toolResult`, empty
    text blocks are stripped, unsupported blocks are dropped. A fresh list is
    returned each call because callers extend the result in place.
    """
    return blocks or [{"text": EMPTY_CONTENT}]


def _bedrock_reasoning_block(
    reasoning: Dict[str, Any], model_id: Optional[str]
) -> Optional[Dict[str, Any]]:
    """Build a Converse `reasoningContent` block, or `None` if `model_id` rejects it."""
    # Models that reject reasoning content in prior assistant turns entirely, whether
    # or not it carries a signature. Models that emit inline reasoning (see
    # `_inline_reasoning_tags`) reject it too, and are detected rather than listed.
    _reasoning_unsupported_models = ("deepseek.r1",)
    # Models verified to accept reasoning content carrying no signature. Anything not
    # listed keeps its reasoning only when signed.
    _unsigned_reasoning_models = (
        "openai.gpt-oss",
        "amazon.nova-2",
        "deepseek.v3",
        "minimax",
        "kimi",
    )

    model_id_lower = (model_id or "").lower()
    # TODO: `_get_base_model()` returns the raw ARN when `model_id` is an ARN and
    # `base_model_id` is unset, so this misses Nova v1. Strip the ARN there, then
    # simplify this to use the resolved provider.
    provider = model_id_lower.partition(".")[0]

    if any(
        model in model_id_lower for model in _reasoning_unsupported_models
    ) or _inline_reasoning_tags(provider, model_id_lower):
        logger.debug("Dropping reasoning block; %s rejects reasoning content", model_id)
        return None

    # Encrypted reasoning is opaque, so there is no text or signature to gate on.
    if redacted := reasoning.get("redactedContent"):
        return {"reasoningContent": {"redactedContent": redacted}}

    text = reasoning.get("text", "")
    signature = reasoning.get("signature", "")
    if not signature and (
        not text
        or not any(model in model_id_lower for model in _unsigned_reasoning_models)
    ):
        logger.debug("Dropping unsigned reasoning block for model %s", model_id)
        return None

    reasoning_text: Dict[str, Any] = {"text": text}
    if signature:
        reasoning_text["signature"] = signature
    return {"reasoningContent": {"reasoningText": reasoning_text}}


def _lc_content_to_bedrock(
    content: Union[str, List[Union[str, Dict[str, Any]]]],
    *,
    drop_unsupported: bool = False,
    model_id: Optional[str] = None,
    fallback_document_names: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    if isinstance(content, str):
        if not content or content.isspace():
            content = [{"text": EMPTY_CONTENT}]
        else:
            content = [{"text": content}]
    elif isinstance(content, list) and len(content) == 0:
        content = [{"type": "text", "text": EMPTY_CONTENT}]

    bedrock_content: List[Dict[str, Any]] = []
    # Tool arguments and JSON results use the tool's own field names.
    for block in _snake_to_camel_keys(content, excluded_keys={"input", "args", "json"}):
        if isinstance(block, str):
            bedrock_content.append({"text": block})
        # Assume block is already in bedrock format.
        elif "type" not in block:
            bedrock_content.append(block)
        elif isinstance(block, dict) and is_data_content_block(
            _camel_to_snake_keys(block)
        ):
            bedrock_content.append(
                _format_data_content_block(
                    block, fallback_document_names=fallback_document_names
                )
            )
        elif block["type"] == "text":
            if not block["text"] or (
                isinstance(block["text"], str) and block["text"].isspace()
            ):
                bedrock_content.append({"text": EMPTY_CONTENT})
            else:
                text_block = {"text": block["text"]}
                citations = block.get("citations")
                if (
                    citations
                    and isinstance(citations, list)
                    and len(citations) > 0
                    and isinstance(citations[0], dict)
                    and "sourceContent" in citations[0]  # validate format
                ):
                    # We can't round-trip searchResultLocation citations, as Bedrock
                    # internally omits the required "type": "search_result_location"
                    # when translating back to Claude search result citations format.
                    # Note that document citations specifically are NOT affected
                    # TODO: restore search result citations once fixed on Bedrock side
                    kept_citations = [
                        c
                        for c in citations
                        if "searchResultLocation" not in c.get("location", {})
                    ]
                    if len(kept_citations) < len(citations):
                        logger.debug(
                            "Omitting %d search-result citation(s) from an "
                            "outbound message: Bedrock cannot round-trip "
                            "searchResultLocation citations for Anthropic models.",
                            len(citations) - len(kept_citations),
                        )
                    citations = kept_citations
                if citations and all(
                    isinstance(c, dict) and "sourceContent" in c for c in citations
                ):
                    bedrock_content.append(
                        {
                            "citationsContent": {
                                "content": [text_block],
                                "citations": citations,
                            }
                        }
                    )
                else:
                    bedrock_content.append(text_block)
        elif block["type"] == "image":
            # Assume block is already in bedrock format.
            if "image" in block:
                bedrock_content.append({"image": block["image"]})
            else:
                bedrock_content.append(
                    {
                        "image": {
                            "format": _mime_type_to_format(
                                block["source"]["mediaType"]
                            ),
                            "source": {
                                "bytes": _b64str_to_bytes(block["source"]["data"])
                            },
                        }
                    }
                )
        elif block["type"] == "image_url":
            # Support OpenAI image format as well.
            bedrock_content.append(
                {"image": _format_openai_image_url(block["imageUrl"]["url"])}
            )
        elif block["type"] == "video":
            # Assume block is already in bedrock format.
            if "video" in block:
                bedrock_content.append({"video": block["video"]})
            else:
                if block["source"]["type"] == "base64":
                    bedrock_content.append(
                        {
                            "video": {
                                "format": _mime_type_to_format(
                                    block["source"]["mediaType"]
                                ),
                                "source": {
                                    "bytes": _b64str_to_bytes(block["source"]["data"])
                                },
                            }
                        }
                    )
                elif block["source"]["type"] == "s3Location":
                    bedrock_content.append(
                        {
                            "video": {
                                "format": _mime_type_to_format(
                                    block["source"]["mediaType"]
                                ),
                                "source": {"s3Location": block["source"]["data"]},
                            }
                        }
                    )
        elif block["type"] == "video_url":
            # Support OpenAI image format as well.
            bedrock_content.append(
                {"video": _format_openai_video_url(block["videoUrl"]["url"])}
            )
        elif block["type"] == "document":
            # Assume block in bedrock document format
            bedrock_content.append({"document": block["document"]})
        elif block["type"] == "search_result":
            bedrock_content.append(_format_search_result_block(block))
        elif block["type"] == "invalid_tool_call":
            tool_call_id = block.get("id")
            tool_name = block.get("name")
            if (
                isinstance(tool_call_id, str)
                and tool_call_id
                and isinstance(tool_name, str)
                and tool_name
            ):
                bedrock_content.append(
                    {
                        "toolUse": {
                            "toolUseId": tool_call_id,
                            "input": {},
                            "name": tool_name,
                        }
                    }
                )
        elif block["type"] == "tool_use":
            tool_input = _tool_input_to_bedrock(block["input"])
            bedrock_content.append(
                {
                    "toolUse": {
                        "toolUseId": block["id"],
                        "input": tool_input,
                        "name": block["name"],
                    }
                }
            )
        elif block["type"] == "server_tool_use":
            # System tools use toolUse format (same as regular tools)
            tool_input = _tool_input_to_bedrock(block["input"])
            bedrock_content.append(
                {
                    "toolUse": {
                        "toolUseId": block["id"],
                        "input": tool_input,
                        "name": block["name"],
                    }
                }
            )
        elif block["type"] == "tool_call":
            bedrock_content.append(
                {
                    "toolUse": {
                        "toolUseId": block.get("id") or "",
                        "input": block.get("args") or {},
                        "name": block.get("name", ""),
                    }
                }
            )
        # Another provider's server tool call, as normalized by langchain-core.
        # Bedrock has no equivalent, so replay it as text. Its result is moved to
        # the next user turn (see `_split_foreign_server_tool_results`).
        elif drop_unsupported and block["type"] == "server_tool_call":
            bedrock_content.append(
                {
                    "text": _tool_call_to_text(
                        _server_tool_name(block), block.get("args")
                    )
                }
            )
        # Bedrock's own server tools use the same toolResult format as regular tools.
        elif block["type"] == "tool_result" or (
            block["type"] == "server_tool_result" and "toolUseId" in block
        ):
            bedrock_content.append(
                {
                    "toolResult": {
                        "toolUseId": block["toolUseId"],
                        "content": _empty_content_fallback(
                            _lc_content_to_bedrock(
                                block["content"],
                                drop_unsupported=drop_unsupported,
                                model_id=model_id,
                                fallback_document_names=fallback_document_names,
                            )
                        ),
                        "status": "error" if block.get("isError") else "success",
                    }
                }
            )
        # Only needed for tool_result content blocks.
        elif block["type"] == "json":
            bedrock_content.append({"json": block["json"]})
        elif block["type"] == "guard_content":
            bedrock_content.append({"guardContent": {"text": {"text": block["text"]}}})
        elif block["type"] == "thinking":
            reasoning_block = _bedrock_reasoning_block(
                {
                    "text": block.get("thinking", ""),
                    "signature": block.get("signature", ""),
                },
                model_id,
            )
            if reasoning_block:
                bedrock_content.append(reasoning_block)
        elif block["type"] == "reasoning_content":
            reasoning_content = block.get("reasoningContent") or block.get(
                "reasoning_content", {}
            )
            reasoning_block = _bedrock_reasoning_block(reasoning_content, model_id)
            if reasoning_block:
                bedrock_content.append(reasoning_block)
        elif block["type"] == "non_standard" and "value" in block:
            # langchain-core's content_blocks property wraps provider-specific
            # blocks (e.g. cachePoint, guardContent) that lack a recognized
            # "type" key as {"type": "non_standard", "value": <original>}.
            # Unwrap to restore the original block — it was valid in .content
            # before content_blocks wrapped it. On assistant turns the payload
            # must be Bedrock-native; anything else came from another provider
            # and is dropped rather than sent on to fail server-side.
            native_blocks = _bedrock_non_standard_content_blocks(block["value"])
            if native_blocks is not None:
                bedrock_content.extend(native_blocks)
            elif not drop_unsupported:
                bedrock_content.append(block["value"])
            else:
                _log_dropped_block(block)
        # A well-formed block with no Bedrock equivalent — another provider's
        # content replayed into a Bedrock call — is droppable. Anything
        # structurally broken (a non-`str` `type`, or the `non_standard` block
        # without a `value` that fell through above) signals a bug in whatever
        # built it, so it keeps raising instead of disappearing.
        elif (
            drop_unsupported
            and isinstance(block["type"], str)
            and block["type"] != "non_standard"
        ):
            _log_dropped_block(block)
        else:
            raise ValueError(f"Unsupported content block type:\n{block}")
    # drop empty text blocks
    return [block for block in bedrock_content if block.get("text", True)]


def _tool_call_to_text(name: Optional[str], args: Any) -> str:
    """Describe a tool call as text, for requests that can't carry the block."""
    name = name or "function"
    if not args:
        return f"[Called {name}]"
    args_json = json.dumps(args, ensure_ascii=False, default=str)
    return f"[Called {name} with parameters: {args_json}]"


def _server_tool_name(block: Dict[str, Any]) -> Optional[str]:
    """Return a `server_tool_call`'s tool name, preferring a remote MCP tool's own."""
    extras = block.get("extras") or {}
    return extras.get("tool_name") or extras.get("toolName") or block.get("name")


def _split_foreign_server_tool_results(
    content: Union[str, List[Union[str, Dict[str, Any]]]],
) -> Tuple[Union[str, List[Union[str, Dict[str, Any]]]], List[Dict[str, Any]]]:
    """Separate another provider's server tool results from assistant content.

    These results hold outside content, such as web pages. Left in the assistant
    turn as text, they would read as the model's own words, so the caller sends
    them in the next user turn, where regular tool results go.

    Returns:
        The remaining assistant content, and the results as Converse text blocks.
    """
    if isinstance(content, str):
        return content, []

    kept: List[Union[str, Dict[str, Any]]] = []
    results: List[Dict[str, Any]] = []
    tool_names: Dict[str, Optional[str]] = {}
    for block in content:
        if isinstance(block, dict) and block.get("type") == "server_tool_call":
            tool_names[block.get("id", "")] = _server_tool_name(block)
        # langchain-core's normalized results have `tool_call_id`; Bedrock's own
        # have `tool_use_id` and stay in place.
        if (
            isinstance(block, str)
            or block.get("type") != "server_tool_result"
            or "tool_call_id" not in block
        ):
            kept.append(block)
        elif text := _server_tool_result_to_text(
            block, tool_names.get(block["tool_call_id"])
        ):
            results.append({"text": text})
        else:
            _log_dropped_block(block)
    return kept, results


def _append_to_user_turn(
    bedrock_messages: List[Dict[str, Any]], blocks: List[Dict[str, Any]]
) -> None:
    """Add `blocks` to the latest user turn, starting one if needed."""
    if not blocks:
        return
    if bedrock_messages and bedrock_messages[-1]["role"] == "user":
        bedrock_messages[-1]["content"].extend(blocks)
    else:
        bedrock_messages.append({"role": "user", "content": list(blocks)})


def _server_tool_result_to_text(
    block: Dict[str, Any], tool_name: Optional[str]
) -> Optional[str]:
    """Describe another provider's server tool result as text.

    Returns `None` when the result holds nothing a model could read.
    """
    output = _readable_tool_output(block.get("output"))
    if output is None:
        return None
    if not isinstance(output, str):
        output = json.dumps(output, ensure_ascii=False, default=str)
    label = "Tool error" if block.get("status") == "error" else "Tool output"
    source = f" from {tool_name}" if tool_name else ""
    return f"[{label}{source}: {output}]"


def _readable_tool_output(value: Any) -> Any:
    """Strip empty, encrypted, and binary values from a server tool's output.

    Encrypted fields only mean something to the provider that issued them, and
    inline file data would fill the prompt with base64.

    Returns `None` when nothing is left.
    """
    if isinstance(value, dict):
        readable = {
            key: item
            for key, raw in value.items()
            if key != "type"
            and not str(key).startswith("encrypted_")
            and not (key == "data" and value.get("type") == "base64")
            and (item := _readable_tool_output(raw)) is not None
        }
        return readable or None
    if isinstance(value, list):
        items = [
            item for raw in value if (item := _readable_tool_output(raw)) is not None
        ]
        return items or None
    if isinstance(value, bytes) or (isinstance(value, str) and not value.strip()):
        return None
    return value


def _bedrock_non_standard_content_blocks(value: Any) -> Optional[List[Dict[str, Any]]]:
    """Return Converse blocks reconstructed from a normalized non-standard payload.

    `value` is the payload unwrapped from a `non_standard` block, not the block
    itself. Converse `ContentBlock` is a union, so a payload carrying several
    Bedrock members is expanded into one single-member block per key.

    Returns `None` when the payload is not Bedrock-native — a non-dict, an empty
    dict, or a dict holding any key Converse does not define.
    """
    if not (
        isinstance(value, dict)
        and value
        and value.keys() <= _BEDROCK_CONTENT_BLOCK_KEYS
    ):
        return None
    return [{key: item} for key, item in value.items()]


def _dropped_block_key(block: Dict[str, Any]) -> str:
    """Return the dedupe key identifying a dropped block's kind.

    Cross-provider blocks nearly all arrive typed `non_standard`, so keying on
    `type` alone would let the first one mute every later provider block. Key
    those on their payload's own type instead, so each distinct kind is
    reported once. The key deliberately stays low-cardinality: it seeds a
    process-lifetime memo, so deriving it from arbitrary payload contents would
    let it grow without bound.
    """
    block_type = block["type"]
    if block_type != "non_standard":
        return block_type
    value = block.get("value")
    inner_type = value.get("type") if isinstance(value, dict) else None
    if not isinstance(inner_type, str):
        inner_type = type(value).__name__
    return f"non_standard:{inner_type}"


@functools.cache
def _warn_dropped_block_type(block_key: str) -> None:
    """Warn that blocks of this kind are being dropped, once per process.

    Cached so a replayed history warns once instead of on every request. Reset
    with `_warn_dropped_block_type.cache_clear()`.
    """
    logger.warning(
        "Dropping unsupported content block of type %r: Bedrock has no "
        "equivalent, so it cannot be sent. Further blocks of this type are "
        "logged at debug level.",
        block_key,
    )


def _log_dropped_block(block: Dict[str, Any]) -> None:
    """Report a content block dropped because Bedrock has no equivalent.

    Blocks may carry reasoning text, tool payloads, or other user data, so the
    block itself is logged only at debug level to keep it out of the warning
    logs a typical production config enables.
    """
    logger.debug("Dropping unsupported content block: %s", block)
    _warn_dropped_block_type(_dropped_block_key(block))


def _bedrock_to_lc(content: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    lc_content = []
    for block in _camel_to_snake_keys(
        content,
        excluded_keys={"input"},  # exclude 'input' key, which contains tool call args
    ):
        if "text" in block:
            lc_content.append({"type": "text", "text": block["text"]})
        elif "tool_use" in block:
            block["tool_use"]["id"] = block["tool_use"].pop("tool_use_id", None)
            lc_content.append({"type": "tool_use", **block["tool_use"]})
        elif "server_tool_use" in block:
            # System tools use server_tool_use instead of tool_use
            block["server_tool_use"]["id"] = block["server_tool_use"].pop(
                "tool_use_id", None
            )
            lc_content.append({"type": "server_tool_use", **block["server_tool_use"]})
        elif "image" in block:
            lc_content.append(
                {
                    "type": "image",
                    "source": {
                        "media_type": f"image/{block['image']['format']}",
                        "type": "base64",
                        "data": _bytes_to_b64_str(block["image"]["source"]["bytes"]),
                    },
                }
            )
        elif "video" in block:
            if "bytes" in block["video"]["source"]:
                lc_content.append(
                    {
                        "type": "video",
                        "source": {
                            "media_type": f"video/{block['video']['format']}",
                            "type": "base64",
                            "data": _bytes_to_b64_str(
                                block["video"]["source"]["bytes"]
                            ),
                        },
                    }
                )
            if "s3location" in block["video"]["source"]:
                lc_content.append(
                    {
                        "type": "video",
                        "source": {
                            "media_type": f"video/{block['video']['format']}",
                            "type": "s3Location",
                            "data": block["video"]["source"]["s3location"],
                        },
                    }
                )
        elif "document" in block:
            # Request syntax assumes bedrock format; returning in same bedrock format
            lc_content.append({"type": "document", **block})
        elif "tool_result" in block:
            # Handle both dict and list formats (streaming vs non-streaming)
            tool_result = block["tool_result"]
            if isinstance(tool_result, list):
                # Streaming delta format: tool_result is a list of content blocks
                # Just pass through the content blocks directly
                lc_content.extend(_bedrock_to_lc(tool_result))
            else:
                # Non-streaming format: tool_result is a dict
                content = tool_result.get("content")
                if content is None:
                    parsed_content = ""
                elif content == []:
                    parsed_content = []
                else:
                    parsed_content = _bedrock_to_lc(content)

                lc_content.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_result["tool_use_id"],
                        "is_error": tool_result.get("status") == "error",
                        "content": parsed_content,
                    }
                )
        elif "server_tool_result" in block:
            # System tools use server_tool_result
            # Handle optional content field (may be absent in streaming or redacted)
            content = block["server_tool_result"].get("content")
            lc_content.append(
                {
                    "type": "server_tool_result",
                    "tool_use_id": block["server_tool_result"]["tool_use_id"],
                    "is_error": block["server_tool_result"].get("status") == "error",
                    "content": _bedrock_to_lc(content) if content else "",
                }
            )
        # Only occurs in content blocks of a tool_result:
        elif "json" in block:
            lc_content.append({"type": "json", **block})
        elif "guard_content" in block:
            lc_content.append(
                {
                    "type": "guard_content",
                    "guard_content": {
                        "type": "text",
                        "text": block["guard_content"]["text"]["text"],
                    },
                }
            )
        elif "reasoning_content" in block:
            reasoning_dict = block.get("reasoning_content", {})
            # Invoke block format
            if reasoning_text := reasoning_dict.get("reasoning_text"):
                text = reasoning_text.get("text", "")
                signature = reasoning_text.get("signature", "")
                lc_content.append(
                    {
                        "type": "reasoning_content",
                        "reasoning_content": {
                            "text": text,
                            "signature": signature,
                        },
                    }
                )
            # Streaming block format
            else:
                if "redacted_content" in reasoning_dict:
                    lc_content.append(
                        {
                            "type": "reasoning_content",
                            "reasoning_content": {
                                "redacted_content": reasoning_dict["redacted_content"],
                            },
                        }
                    )
                if "text" in reasoning_dict:
                    lc_content.append(
                        {
                            "type": "reasoning_content",
                            "reasoning_content": {
                                "text": reasoning_dict.get("text"),
                            },
                        }
                    )
                if "signature" in reasoning_dict:
                    lc_content.append(
                        {
                            "type": "reasoning_content",
                            "reasoning_content": {
                                "signature": reasoning_dict.get("signature"),
                            },
                        }
                    )
        elif "citations_content" in block:
            citations_dict = block.get("citations_content", {})
            content_items = citations_dict.get("content", [])
            citations = citations_dict.get("citations", [])

            for content_item in content_items:
                if "text" in content_item:
                    text_block = {"type": "text", "text": content_item["text"]}
                    if citations:
                        # Preserve original Bedrock citations format
                        text_block["citations"] = citations
                    lc_content.append(text_block)

        elif "citation" in block:  # streaming citations
            lc_content.append(
                {"type": "text", "text": "", "citations": [block["citation"]]}
            )

        else:
            raise ValueError(
                "Unexpected content block type in content. Expected to have one of "
                "'text', 'tool_use', 'image', 'video, 'document', 'tool_result',"
                "'json', 'guard_content', 'citations_content' or "
                f"'reasoning_content' keys. Received:\n\n{block}"
            )
    return lc_content


def _apply_response_format(kwargs: Dict[str, Any]) -> None:
    response_format = kwargs.pop("response_format", None)
    if response_format and "output_config" not in kwargs:
        kwargs["output_config"] = _response_format_to_output_config(response_format)


def _response_format_to_output_config(
    response_format: Dict[str, Any],
) -> Dict[str, Any]:
    fmt_type = response_format.get("type")
    if fmt_type != "json_schema":
        msg = (
            f"Unsupported response_format type: {fmt_type!r}. "
            "Only 'json_schema' is supported for Bedrock Converse API."
        )
        raise ValueError(msg)

    json_schema_block = response_format.get(
        "jsonSchema", response_format.get("json_schema", {})
    )
    schema = json_schema_block.get("schema", {})
    name = json_schema_block.get("name", "output_schema")
    description = json_schema_block.get("description", name)

    if isinstance(schema, str):
        schema = json.loads(schema)

    schema = copy.deepcopy(schema)
    _set_additional_properties_false(schema)

    return {
        "textFormat": {
            "type": "json_schema",
            "structure": {
                "jsonSchema": {
                    "schema": json.dumps(schema, ensure_ascii=False),
                    "name": name,
                    "description": description,
                }
            },
        }
    }


def _set_additional_properties_false(schema: dict) -> None:
    """Recursively set ``additionalProperties: false`` on object-type schemas.

    Bedrock structured outputs require this on every object in the JSON schema.
    Modifies *schema* in place. Also walks ``$defs``/``definitions``,
    ``properties``, ``items``, and ``allOf``/``anyOf``/``oneOf``.
    """
    if schema.get("type") == "object":
        schema["additionalProperties"] = False
        for prop_schema in (schema.get("properties") or {}).values():
            if isinstance(prop_schema, dict):
                _set_additional_properties_false(prop_schema)
    if "items" in schema and isinstance(schema["items"], dict):
        _set_additional_properties_false(schema["items"])
    for keyword in ("$defs", "definitions"):
        for def_schema in (schema.get(keyword) or {}).values():
            if isinstance(def_schema, dict):
                _set_additional_properties_false(def_schema)
    for keyword in ("allOf", "anyOf", "oneOf"):
        for sub_schema in schema.get(keyword) or []:
            if isinstance(sub_schema, dict):
                _set_additional_properties_false(sub_schema)


def _format_tools(
    tools: Sequence[Union[Dict[str, Any], TypeBaseModel, Callable, BaseTool]],
) -> List[Dict[Literal["toolSpec"], Dict[str, Union[Dict[str, Any], str]]]]:
    formatted_tools: List = []
    for tool in tools:
        if _is_cache_point(tool):
            formatted_tools.append(tool)
        else:
            if isinstance(tool, dict) and "toolSpec" in tool:
                formatted_tools.append(tool)
            else:
                spec = convert_to_openai_tool(tool)["function"]
                spec["inputSchema"] = {"json": spec.pop("parameters")}
                formatted_tools.append({"toolSpec": spec})

            tool_spec = formatted_tools[-1]["toolSpec"]
            tool_spec["description"] = tool_spec.get("description") or tool_spec["name"]
    return formatted_tools


def _format_tool_choice(
    tool_choice: Union[Dict[str, Dict], Literal["auto", "any"], str],
) -> Dict[str, Dict[str, str]]:
    if isinstance(tool_choice, dict):
        return tool_choice
    elif tool_choice in ("auto", "any"):
        return {tool_choice: {}}
    else:
        return {"tool": {"name": tool_choice}}


def _extract_tool_calls(anthropic_content: List[dict]) -> List[ToolCall]:
    tool_calls = []
    for block in anthropic_content:
        if block["type"] == "tool_use":
            tool_calls.append(
                create_tool_call(
                    name=block["name"], args=block["input"], id=block["id"]
                )
            )
    return tool_calls


def _snake_to_camel(text: str) -> str:
    split = text.split("_")
    return "".join(split[:1] + [s.title() for s in split[1:]])


def _camel_to_snake(text: str) -> str:
    pattern = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
    return pattern.sub("_", text).lower()


_T = TypeVar("_T")


def _camel_to_snake_keys(obj: _T, excluded_keys: set = set()) -> _T:
    if isinstance(obj, list):
        return cast(
            _T, [_camel_to_snake_keys(e, excluded_keys=excluded_keys) for e in obj]
        )
    elif isinstance(obj, dict):
        _dict = {}
        for k, v in obj.items():
            if k in excluded_keys:
                _dict[k] = v
            else:
                _dict[_camel_to_snake(k)] = _camel_to_snake_keys(
                    v, excluded_keys=excluded_keys
                )
        return cast(_T, _dict)
    else:
        return obj


def _snake_to_camel_keys(obj: _T, excluded_keys: set = set()) -> _T:
    if isinstance(obj, list):
        return cast(
            _T, [_snake_to_camel_keys(e, excluded_keys=excluded_keys) for e in obj]
        )
    elif isinstance(obj, dict):
        _dict = {}
        for k, v in obj.items():
            if k in excluded_keys:
                _dict[k] = v
            else:
                _dict[_snake_to_camel(k)] = _snake_to_camel_keys(
                    v, excluded_keys=excluded_keys
                )
        return cast(_T, _dict)
    else:
        return obj


def _drop_none(obj: Any) -> Any:
    if isinstance(obj, dict):
        new = {k: _drop_none(v) for k, v in obj.items() if _drop_none(v) is not None}
        return new
    else:
        return obj


def _b64str_to_bytes(base64_str: str) -> bytes:
    return base64.b64decode(base64_str.encode("utf-8"))


def _bytes_to_b64_str(bytes_: bytes) -> str:
    return base64.b64encode(bytes_).decode("utf-8")


def _str_if_single_text_block(
    content: List[Dict[str, Any]],
) -> Union[str, List[Dict[str, Any]]]:
    if len(content) == 1 and content[0]["type"] == "text":
        return content[0]["text"]
    return content


def _tool_input_to_bedrock(tool_input: Any) -> Any:
    """Return a tool-use input in the form Bedrock accepts on replay.

    A streamed input is the raw argument text. With the fine-grained tool streaming
    beta Bedrock does not validate it, so it may not parse; such a call is already
    reported in ``invalid_tool_calls``. Replay it with an empty input, as an
    ``invalid_tool_call`` block is, so its error result still has a tool use.
    """
    if not isinstance(tool_input, str):
        return tool_input
    if not tool_input:
        return {}
    try:
        parsed = parse_partial_json(tool_input)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


_TOOL_USE_NAME_INVALID_CHARS = re.compile(r"[^a-zA-Z0-9_-]")
_TOOL_USE_NAME_MAX_LENGTH = 64


def _make_tool_use_names_valid(bedrock_messages: List[Dict[str, Any]]) -> None:
    """Replace each malformed `toolUse` name with one Converse accepts in history."""
    for message in bedrock_messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for idx, block in enumerate(content):
            tool_use = block.get("toolUse") if isinstance(block, dict) else None
            if not isinstance(tool_use, dict):
                continue
            name = tool_use.get("name")
            if not isinstance(name, str):
                continue
            valid = _TOOL_USE_NAME_INVALID_CHARS.sub("_", name)
            valid = valid[:_TOOL_USE_NAME_MAX_LENGTH] or "_"
            if valid != name:
                content[idx] = {**block, "toolUse": {**tool_use, "name": valid}}


def _upsert_tool_calls_to_bedrock_content(
    content: List[Dict[str, Any]], tool_calls: List[ToolCall]
) -> List[Dict[str, Any]]:
    if tool_calls and content == [{"text": EMPTY_CONTENT}]:
        content = []
    existing_tc_blocks = [block for block in content if "toolUse" in block]
    for tool_call in tool_calls:
        if tool_call["id"] in [
            block["toolUse"]["toolUseId"] for block in existing_tc_blocks
        ]:
            tc_block = next(
                block
                for block in existing_tc_blocks
                if block["toolUse"]["toolUseId"] == tool_call["id"]
            )
            tc_block["toolUse"]["input"] = tool_call["args"]
            tc_block["toolUse"]["name"] = tool_call["name"]
        else:
            content.append(
                {
                    "toolUse": {
                        "toolUseId": tool_call["id"],
                        "input": tool_call["args"],
                        "name": tool_call["name"],
                    }
                }
            )
    return content


def _format_openai_image_url(image_url: str) -> Dict:
    """Formats an image of format data:image/jpeg;base64,{b64_string} to a dict for
    bedrock api.

    And throws an error if url is not a b64 image.

    """
    regex = r"^data:image/(?P<media_type>.+);base64,(?P<data>.+)$"
    match = re.match(regex, image_url)
    if match is None:
        raise ValueError(
            "The image URL provided is not supported. Expected image URL format is "
            "base64-encoded images. Example: data:image/png;base64,'/9j/4AAQSk'..."
        )
    return {
        "format": match.group("media_type"),
        "source": {"bytes": _b64str_to_bytes(match.group("data"))},
    }


def _format_openai_video_url(video_url: str) -> Dict:
    """Formats a video of format data:video/mp4;base64,{b64_string} to a dict for
    bedrock api.

    And throws an error if url is not a b64 video.

    """
    regex = r"^data:video/(?P<media_type>.+);base64,(?P<data>.+)$"
    match = re.match(regex, video_url)
    if match is None:
        raise ValueError(
            "The video URL provided is not supported. Expected video URL format is "
            "base64-encoded video. Example: data:video/mp4;base64,'/9j/4AAQSk'..."
        )
    return {
        "format": match.group("media_type"),
        "source": {"bytes": _b64str_to_bytes(match.group("data"))},
    }


def _is_cache_point(cache_point: Any) -> bool:
    if not isinstance(cache_point, dict) or "cachePoint" not in cache_point:
        return False
    cache_point_data = cache_point.get("cachePoint")
    if cache_point_data is None:
        return False
    return cache_point_data.get("type") is not None


def _ends_with_uncacheable_media(
    content: List[Any], *, is_anthropic: bool, is_nova: bool
) -> bool:
    """Whether Bedrock would reject a cachePoint appended after the last block.

    Bedrock rejects a cachePoint directly after most media blocks. Claude accepts
    one after images and PDF documents; Nova after xlsx, txt and csv documents.
    """
    if not content or not isinstance(content[-1], dict):
        return False
    block = content[-1]
    if not any(key in block for key in _MEDIA_BLOCK_KEYS):
        return False
    document_format = (block.get("document") or {}).get("format")
    if is_nova:
        return document_format not in _NOVA_CACHEABLE_DOCUMENT_FORMATS
    if is_anthropic:
        if "image" in block:
            return False
        return document_format not in _ANTHROPIC_CACHEABLE_DOCUMENT_FORMATS
    return True


def _count_cache_points(
    system: List[Dict[str, Any]],
    bedrock_messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
) -> int:
    """Count cachePoint blocks across system, messages, and tools."""
    count = sum(map(_is_cache_point, system))
    count += sum(map(_is_cache_point, tools or []))
    for message in bedrock_messages:
        content = message.get("content")
        if isinstance(content, list):
            count += sum(map(_is_cache_point, content))
    return count


def _has_tool_use_or_result_blocks(messages: List[Dict[str, Any]]) -> bool:
    """Check if messages contain toolUse or toolResult blocks."""
    for message in messages:
        for block in message.get("content", []):
            if "toolUse" in block or "toolResult" in block:
                return True
    return False


def _convert_tool_blocks_to_text(
    messages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Convert toolUse and toolResult blocks to text blocks preserving
    only necessary content."""
    converted_messages = []

    for message in messages:
        converted_message = {"role": message["role"], "content": []}

        for block in message.get("content", []):
            if "toolUse" in block:
                # convert toolUse to simple text
                tool_use = block["toolUse"]
                tool_text = _tool_call_to_text(
                    tool_use.get("name"), tool_use.get("input")
                )

                converted_message["content"].append({"text": tool_text})

            elif "toolResult" in block:
                tool_result = block["toolResult"]

                content_parts = []
                for content_block in tool_result.get("content", []):
                    if "text" in content_block:
                        content_parts.append(content_block["text"])
                    elif "json" in content_block:
                        content_parts.append(
                            json.dumps(content_block["json"], ensure_ascii=False)
                        )
                    # skip other internal content types
                result_content = "".join(content_parts)

                if result_content.strip():
                    tool_output_text = f"[Tool output: {result_content}]"
                    converted_message["content"].append({"text": tool_output_text})
            else:
                # keep other blocks as they are
                converted_message["content"].append(block)

        converted_messages.append(converted_message)

    return converted_messages
