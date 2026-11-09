import asyncio
import json
import logging
import warnings
from abc import ABC
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterator,
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Tuple,
    TypedDict,
    Union,
)

from botocore.exceptions import ClientError, EventStreamError
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import LLM, BaseLanguageModel, LangSmithParams
from langchain_core.messages import AIMessageChunk, ToolCall
from langchain_core.messages.tool import tool_call, tool_call_chunk
from langchain_core.outputs import Generation, GenerationChunk, LLMResult
from langchain_core.utils import secret_from_env
from pydantic import ConfigDict, Field, SecretStr, model_validator
from typing_extensions import Self

from langchain_aws._version import _add_langchain_aws_version
from langchain_aws.function_calling import _tools_in_params
from langchain_aws.utils import (
    _handle_bedrock_error,
    anthropic_tokens_supported,
    create_aws_client,
    enforce_stop_tokens,
    get_num_tokens_anthropic,
    get_token_ids_anthropic,
    parse_model_provider,
    thinking_disabled_in_params,
    thinking_in_params,
    thinking_on_by_default,
)

logger = logging.getLogger(__name__)

AMAZON_BEDROCK_TRACE_KEY = "amazon-bedrock-trace"
GUARDRAILS_BODY_KEY = "amazon-bedrock-guardrailAction"
HUMAN_PROMPT = "\n\nHuman:"
ASSISTANT_PROMPT = "\n\nAssistant:"
ALTERNATION_ERROR = (
    "Error: Prompt must alternate between '\n\nHuman:' and '\n\nAssistant:'."
)


def _add_newlines_before_ha(input_text: str) -> str:
    new_text = input_text
    for word in ["Human:", "Assistant:"]:
        new_text = new_text.replace(word, "\n\n" + word)
        for i in range(2):
            new_text = new_text.replace("\n\n\n" + word, "\n\n" + word)
    return new_text


def _human_assistant_format(input_text: str) -> str:
    if input_text.count("Human:") == 0 or (
        input_text.find("Human:") > input_text.find("Assistant:")
        and "Assistant:" in input_text
    ):
        input_text = HUMAN_PROMPT + " " + input_text  # SILENT CORRECTION
    if input_text.count("Assistant:") == 0:
        input_text = input_text + ASSISTANT_PROMPT  # SILENT CORRECTION
    if input_text[: len("Human:")] == "Human:":
        input_text = "\n\n" + input_text
    input_text = _add_newlines_before_ha(input_text)
    count = 0
    # track alternation
    for i in range(len(input_text)):
        if input_text[i : i + len(HUMAN_PROMPT)] == HUMAN_PROMPT:
            if count % 2 == 0:
                count += 1
            else:
                warnings.warn(ALTERNATION_ERROR + f" Received {input_text}")
        if input_text[i : i + len(ASSISTANT_PROMPT)] == ASSISTANT_PROMPT:
            if count % 2 == 1:
                count += 1
            else:
                warnings.warn(ALTERNATION_ERROR + f" Received {input_text}")

    if count % 2 == 1:  # Only saw Human, no Assistant
        input_text = input_text + ASSISTANT_PROMPT  # SILENT CORRECTION

    return input_text


_ANTHROPIC_TO_BEDROCK_STREAM_ERROR = {
    "overloaded_error": "serviceUnavailableException",
    "rate_limit_error": "throttlingException",
    "api_error": "internalServerException",
}


def _raise_stream_error(stream_response: Dict[str, Any]) -> None:
    """Raise an Anthropic error event as the exception Bedrock streams raise."""
    error = stream_response.get("error")
    if not isinstance(error, Mapping):
        error = {}
    message = error.get("message", "")
    if request_id := stream_response.get("request_id"):
        message = f"{message} (request_id: {request_id})"
    raise EventStreamError(
        {
            "Error": {
                "Code": _ANTHROPIC_TO_BEDROCK_STREAM_ERROR.get(
                    str(error.get("type")), "modelStreamErrorException"
                ),
                "Message": message,
            }
        },
        "InvokeModelWithResponseStream",
    )


_REQUEST_FORMAT_ERRORS = (
    "Malformed input request",
    "Failed to deserialize the JSON body",
    "The provided request is not valid",
)


def _add_converse_hint(error: Exception, model_id: str) -> None:
    """Point to `ChatBedrockConverse` when InvokeModel rejects the request format."""
    if not isinstance(error, ClientError):
        return
    details = error.response.get("Error", {})
    message = str(details.get("Message", ""))
    if details.get("Code") != "ValidationException" or not any(
        marker in message for marker in _REQUEST_FORMAT_ERRORS
    ):
        return
    error.add_note(
        f"{model_id} may not support the request format that BedrockLLM and "
        "ChatBedrock send to InvokeModel. Use ChatBedrockConverse, which works "
        "with all Bedrock text models. If you set model_kwargs, also check "
        "that the model accepts them."
    )


def _stream_response_to_generation_chunk(
    stream_response: Dict[str, Any],
    provider: str,
    output_key: str,
    messages_api: bool,
    coerce_content_to_string: bool,
) -> Union[GenerationChunk, AIMessageChunk, None]:  # type: ignore[return]
    """Convert a stream response to a generation chunk."""
    if messages_api:
        msg_type = stream_response.get("type")
        if msg_type == "error":
            _raise_stream_error(stream_response)
        if msg_type == "message_start":
            return AIMessageChunk(
                content="" if coerce_content_to_string else [],
            )
        elif (
            msg_type == "content_block_start"
            and stream_response["content_block"] is not None
            and stream_response["content_block"]["type"] == "tool_use"
        ):
            content_block = stream_response["content_block"]
            content_block["index"] = stream_response["index"]
            tc_chunk = tool_call_chunk(
                index=stream_response["index"],
                id=stream_response["content_block"]["id"],
                name=stream_response["content_block"]["name"],
                args="",
            )
            return AIMessageChunk(
                content=[content_block],
                tool_call_chunks=[tc_chunk],  # type: ignore
            )
        elif msg_type == "content_block_delta":
            if not stream_response["delta"]:
                return AIMessageChunk(content="")
            if stream_response["delta"]["type"] == "text_delta":
                if coerce_content_to_string:
                    return AIMessageChunk(content=stream_response["delta"]["text"])
                else:
                    content_block = stream_response["delta"]
                    content_block["index"] = stream_response["index"]
                    content_block["type"] = "text"
                    return AIMessageChunk(content=[content_block])
            elif stream_response["delta"]["type"] == "citations_delta":
                return AIMessageChunk(
                    content=[
                        {
                            "type": "text",
                            "text": "",
                            "citations": [stream_response["delta"]["citation"]],
                            "index": stream_response["index"],
                        }
                    ]
                )
            elif stream_response["delta"]["type"] == "input_json_delta":
                content_block = stream_response["delta"]
                content_block["index"] = stream_response["index"]
                content_block["type"] = "tool_use"
                tc_chunk = {
                    "index": stream_response["index"],
                    "id": None,
                    "name": None,
                    "args": stream_response["delta"]["partial_json"],
                }
                return AIMessageChunk(
                    content=[content_block],
                    tool_call_chunks=[tc_chunk],  # type: ignore
                )
            elif stream_response["delta"]["type"] == "thinking_delta":
                content_block = stream_response["delta"]
                content_block["index"] = stream_response["index"]
                content_block["type"] = "thinking"
                return AIMessageChunk(content=[content_block])
            elif stream_response["delta"]["type"] == "signature_delta":
                content_block = stream_response["delta"]
                content_block["index"] = stream_response["index"]
                content_block["type"] = "thinking"
                return AIMessageChunk(content=[content_block])
        elif msg_type == "message_delta":
            return AIMessageChunk(
                content="",
                response_metadata={
                    "stop_reason": stream_response["delta"].get("stop_reason"),
                    "stop_sequence": stream_response["delta"].get("stop_sequence"),
                },
            )
        else:
            return None

    if provider == "nova":
        return _nova_stream_chunk(stream_response)

    # chunk obj format varies with provider
    generation_info = {
        k: v
        for k, v in stream_response.items()
        if k
        not in [output_key, "prompt_token_count", "generation_token_count", "created"]
    }

    if provider in ["mistral", "deepseek", "writer"]:
        text = stream_response[output_key][0]["text"]
    elif provider in ["openai", "qwen"]:
        text = stream_response[output_key][0]["delta"].get("content", "")
    else:
        text = stream_response[output_key]

    return GenerationChunk(
        text=text,
        generation_info=generation_info,
    )


def _nova_stream_chunk(stream_response: Dict[str, Any]) -> GenerationChunk:
    """Convert an Amazon Nova `messages-v1` stream event to a generation chunk."""
    text = stream_response.get("contentBlockDelta", {}).get("delta", {}).get("text", "")
    generation_info: Dict[str, Any] = {}
    if message_stop := stream_response.get("messageStop"):
        generation_info["stop_reason"] = message_stop.get("stopReason")
    if usage := stream_response.get("metadata", {}).get("usage"):
        generation_info["amazon-bedrock-invocationMetrics"] = {
            **stream_response.get("amazon-bedrock-invocationMetrics", {}),
            "inputTokenCount": usage.get("inputTokens", 0),
            "outputTokenCount": usage.get("outputTokens", 0),
            "cacheReadInputTokenCount": usage.get("cacheReadInputTokenCount", 0),
            "cacheWriteInputTokenCount": usage.get("cacheWriteInputTokenCount", 0),
        }
    return GenerationChunk(text=text, generation_info=generation_info)


def _combine_generation_info_for_llm_result(
    chunks_generation_info: List[Dict[str, Any]], provider_stop_code: str
) -> Dict[str, Any]:
    """
    Returns usage and stop reason information with the intent to pack into an LLMResult
    Takes a list of generation_info from GenerationChunks
    If the messages api is being used,
    the generation_info from some of these chunks should contain "usage" keys
    if not, the token counts should be found within "amazon-bedrock-invocationMetrics"
    """
    total_usage_info = {"prompt_tokens": 0, "completion_tokens": 0}
    stop_reason = ""
    for generation_info in chunks_generation_info:
        if "usage" in generation_info:
            usage_info = generation_info["usage"]
            if "input_tokens" in usage_info:
                total_usage_info["prompt_tokens"] += sum(usage_info["input_tokens"])
            if "output_tokens" in usage_info:
                total_usage_info["completion_tokens"] += sum(
                    usage_info["output_tokens"]
                )
        if "amazon-bedrock-invocationMetrics" in generation_info:
            usage_info = generation_info["amazon-bedrock-invocationMetrics"]
            if "inputTokenCount" in usage_info:
                total_usage_info["prompt_tokens"] += usage_info["inputTokenCount"]
            if "outputTokenCount" in usage_info:
                total_usage_info["completion_tokens"] += usage_info["outputTokenCount"]

        if provider_stop_code is not None and provider_stop_code in generation_info:
            # uses the last stop reason
            stop_reason = generation_info[provider_stop_code]

    total_usage_info["total_tokens"] = (
        total_usage_info["prompt_tokens"] + total_usage_info["completion_tokens"]
    )

    return {"usage": total_usage_info, "stop_reason": stop_reason}


def _get_invocation_metrics_chunk(chunk: Dict[str, Any]) -> GenerationChunk:
    generation_info = {}
    if metrics := chunk.get("amazon-bedrock-invocationMetrics"):
        input_tokens = metrics.get("inputTokenCount", 0)
        output_tokens = metrics.get("outputTokenCount", 0)
        cache_read_input_tokens = metrics.get("cacheReadInputTokenCount", 0)
        cache_write_input_tokens = metrics.get("cacheWriteInputTokenCount", 0)
        input_tokens += cache_read_input_tokens + cache_write_input_tokens
        generation_info["usage_metadata"] = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_token_details": {
                "cache_creation": cache_write_input_tokens,
                "cache_read": cache_read_input_tokens,
            },
        }
    return GenerationChunk(text="", generation_info=generation_info)


def extract_tool_calls(content: List[dict]) -> List[ToolCall]:
    tool_calls = []
    for block in content:
        if block["type"] != "tool_use":
            continue
        tool_calls.append(
            tool_call(name=block["name"], args=block["input"], id=block["id"])
        )
    return tool_calls


def _citations_enabled(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        if isinstance(message.get("content"), list):
            for block in message["content"]:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "document"
                    and block.get("citations", {}).get("enabled")
                ):
                    return True
    return False


class AnthropicTool(TypedDict):
    name: str
    description: str
    input_schema: Dict[str, Any]


class LLMInputOutputAdapter:
    """Adapter class to prepare the inputs from Langchain to a format
    that LLM model expects.

    It also provides helper function to extract
    the generated text from the model response."""

    provider_to_output_key_map = {
        "anthropic": "completion",
        "amazon": "outputText",
        "cohere": "text",
        "deepseek": "choices",
        "meta": "generation",
        "mistral": "outputs",
        "nova": "contentBlockDelta",
        "openai": "choices",
        "qwen": "choices",
        "writer": "choices",
    }

    @classmethod
    def prepare_input(
        cls,
        provider: str,
        model_kwargs: Dict[str, Any],
        prompt: Optional[str] = None,
        system: Optional[Union[str, List[Dict[str, Any]]]] = None,
        messages: Optional[List[Dict]] = None,
        tools: Optional[List[AnthropicTool]] = None,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        input_body = {**model_kwargs}
        if provider == "anthropic":
            if messages:
                # Check if we're using extended thinking
                thinking_enabled = thinking_in_params(model_kwargs)

                if tools:
                    input_body["tools"] = tools
                input_body["anthropic_version"] = "bedrock-2023-05-31"

                # Special handling for tool results with thinking
                if thinking_enabled:
                    # Check if we have a tool_result in the last user message and need
                    # to ensure the previous assistant message starts with thinking
                    if (
                        len(messages) >= 2
                        and messages[-1]["role"] == "user"
                        and messages[-2]["role"] == "assistant"
                    ):
                        # Check if the last user message contains tool_result
                        last_user_msg = messages[-1].get("content", [])
                        tool_result = False
                        if isinstance(last_user_msg, list):
                            tool_result = any(
                                item.get("type") == "tool_result"
                                for item in last_user_msg
                                if isinstance(item, dict)
                            )

                        if tool_result:
                            # Make sure the assistant message has thinking first
                            asst_content = messages[-2].get("content", [])
                            if isinstance(asst_content, list) and asst_content:
                                # Find thinking blocks and move them to the front if
                                # needed
                                thinking_blocks = [
                                    block
                                    for block in asst_content
                                    if isinstance(block, dict)
                                    and block.get("type")
                                    in ["thinking", "redacted_thinking"]
                                ]
                                if thinking_blocks and asst_content[0].get(
                                    "type"
                                ) not in ["thinking", "redacted_thinking"]:
                                    # Reorder to put thinking blocks first
                                    new_content = thinking_blocks.copy()
                                    new_content.extend(
                                        [
                                            block
                                            for block in asst_content
                                            if isinstance(block, dict)
                                            and block.get("type")
                                            not in ["thinking", "redacted_thinking"]
                                        ]
                                    )
                                    messages[-2]["content"] = new_content

                input_body["messages"] = messages
                if system:
                    input_body["system"] = system
                if max_tokens:
                    input_body["max_tokens"] = max_tokens
                elif "max_tokens" not in input_body:
                    input_body["max_tokens"] = 1024

            if prompt:
                input_body["prompt"] = _human_assistant_format(prompt)
                if max_tokens:
                    input_body["max_tokens_to_sample"] = max_tokens
                elif "max_tokens_to_sample" not in input_body:
                    input_body["max_tokens_to_sample"] = 1024

            if temperature is not None:
                input_body["temperature"] = temperature

        elif provider in ("ai21", "cohere", "meta", "mistral", "deepseek", "writer"):
            input_body["prompt"] = prompt
            if max_tokens:
                if provider == "cohere":
                    input_body["max_tokens"] = max_tokens
                elif provider == "meta":
                    input_body["max_gen_len"] = max_tokens
                elif provider == "mistral":
                    input_body["max_tokens"] = max_tokens
                elif provider == "deepseek":
                    input_body["max_tokens"] = max_tokens
                elif provider == "writer":
                    input_body["max_tokens"] = max_tokens
                else:
                    # TODO: Add AI21 support, param depends on specific model.
                    pass
            if temperature is not None:
                input_body["temperature"] = temperature

        elif provider in ("openai", "qwen"):
            input_body["messages"] = (
                messages
                if messages is not None
                else [{"role": "user", "content": prompt}]
            )
            if max_tokens:
                # GPT-5.x/GPT-6 reject `max_tokens`; gpt-oss accepts either key.
                key = "max_completion_tokens" if provider == "openai" else "max_tokens"
                input_body[key] = max_tokens
            if temperature is not None:
                input_body["temperature"] = temperature

        elif provider == "nova":
            inference_config = {**input_body.pop("inferenceConfig", {})}
            if "stopSequences" in input_body:
                inference_config["stopSequences"] = input_body.pop("stopSequences")
            if max_tokens:
                inference_config["maxTokens"] = max_tokens
            if temperature is not None:
                inference_config["temperature"] = temperature
            input_body["schemaVersion"] = "messages-v1"
            input_body["messages"] = [{"role": "user", "content": [{"text": prompt}]}]
            if inference_config:
                input_body["inferenceConfig"] = inference_config

        elif provider == "amazon":
            input_body = dict()
            input_body["inputText"] = prompt
            input_body["textGenerationConfig"] = {**model_kwargs}
            if max_tokens:
                input_body["textGenerationConfig"]["maxTokenCount"] = max_tokens
            if temperature is not None:
                input_body["textGenerationConfig"]["temperature"] = temperature

        else:
            input_body["inputText"] = prompt

        return input_body

    @classmethod
    def prepare_output(cls, provider: str, response: Any) -> dict:
        text = ""
        tool_calls = []
        thinking = {}
        response_body = json.loads(response.get("body").read().decode())

        if provider == "anthropic":
            if "completion" in response_body:
                text = response_body.get("completion")
            elif "content" in response_body:
                content = response_body.get("content", [])
                # Extract text content
                text_blocks = [
                    block["text"] for block in content if block.get("type") == "text"
                ]
                if text_blocks:
                    text = "".join(text_blocks)

                # Extract thinking content
                thinking_blocks = [
                    block for block in content if block.get("type") == "thinking"
                ]
                if thinking_blocks:
                    # Get the first thinking block (there's typically just one)
                    thinking_block = thinking_blocks[0]
                    thinking = {
                        "text": thinking_block.get("thinking", ""),
                        "signature": thinking_block.get("signature", ""),
                    }

                # Extract tool calls if present
                if any(block.get("type") == "tool_use" for block in content):
                    tool_calls = extract_tool_calls(content)

        else:
            if provider in ["deepseek", "writer"]:
                text = response_body.get("choices")[0].get("text")
            elif provider == "ai21":
                text = response_body.get("completions")[0].get("data").get("text")
            elif provider == "cohere":
                text = response_body.get("generations")[0].get("text")
            elif provider == "meta":
                text = response_body.get("generation")
            elif provider == "mistral":
                text = response_body.get("outputs")[0].get("text")
            elif provider == "openai":
                # `content` is null when the token limit is hit during reasoning.
                text = (
                    response_body.get("choices")[0].get("message").get("content") or ""
                )
            elif provider == "qwen":
                text = response_body.get("choices")[0].get("message").get("content")
            elif provider == "nova":
                text = "".join(
                    block.get("text", "")
                    for block in response_body["output"]["message"]["content"]
                )
            else:
                text = response_body.get("results")[0].get("outputText")

        headers = response.get("ResponseMetadata", {}).get("HTTPHeaders", {})
        prompt_tokens = int(headers.get("x-amzn-bedrock-input-token-count", 0))
        completion_tokens = int(headers.get("x-amzn-bedrock-output-token-count", 0))
        cache_read_input_tokens = int(
            headers.get("x-amzn-bedrock-cache-read-input-token-count", 0)
        )
        cache_write_input_tokens = int(
            headers.get("x-amzn-bedrock-cache-write-input-token-count", 0)
        )
        return {
            "text": text,
            "thinking": thinking,
            "tool_calls": tool_calls,
            "body": response_body,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cache_read_input_tokens": cache_read_input_tokens,
                "cache_write_input_tokens": cache_write_input_tokens,
                "total_tokens": prompt_tokens
                + cache_read_input_tokens
                + cache_write_input_tokens
                + completion_tokens,
            },
            "stop_reason": response_body.get(
                "stopReason" if provider == "nova" else "stop_reason"
            ),
        }

    @classmethod
    def prepare_output_stream(
        cls,
        provider: str,
        response: Any,
        stop: Optional[List[str]] = None,
        messages_api: bool = False,
        coerce_content_to_string: bool = False,
    ) -> Iterator[Union[GenerationChunk, AIMessageChunk]]:
        stream = response.get("body")

        if not stream:
            return

        if messages_api:
            output_key = "message"
        else:
            output_key = cls.provider_to_output_key_map.get(provider, "")

        if not output_key:
            raise ValueError(
                f"Unknown streaming response output key for provider: {provider}"
            )

        for event in stream:
            chunk = event.get("chunk")
            if not chunk:
                continue

            chunk_obj = json.loads(chunk.get("bytes").decode())

            if provider == "writer" and chunk_obj == "[DONE]":
                return

            elif provider == "cohere" and (
                chunk_obj["is_finished"] or chunk_obj[output_key] == "<EOS_TOKEN>"
            ):
                return

            generation_chunk = _stream_response_to_generation_chunk(
                chunk_obj,
                provider=provider,
                output_key=output_key,
                messages_api=messages_api,
                coerce_content_to_string=coerce_content_to_string,
            )
            if generation_chunk:
                yield generation_chunk

            if provider == "deepseek":
                opt = chunk_obj.get(output_key, [{}])[0]
                if (
                    opt.get("stop_reason") in ["stop", "length"]
                    or opt.get("finish_reason") == "eos_token"
                ):
                    yield _get_invocation_metrics_chunk(chunk_obj)
                    return

            elif (
                provider == "mistral"
                and chunk_obj.get(output_key, [{}])[0].get("stop_reason", "") == "stop"
            ):
                yield _get_invocation_metrics_chunk(chunk_obj)
                return

            elif provider == "meta" and chunk_obj.get("stop_reason", "") == "stop":
                yield _get_invocation_metrics_chunk(chunk_obj)
                return

            elif provider in ("qwen", "openai") and (
                chunk_obj.get(output_key, [{}])[0].get("finish_reason")
                in ("stop", "length")
            ):
                yield _get_invocation_metrics_chunk(chunk_obj)
                return

            elif messages_api and (chunk_obj.get("type") == "message_stop"):
                yield _get_invocation_metrics_chunk(chunk_obj)
                return

        if messages_api:
            # A Messages API stream always ends with `message_stop`, which returns
            # above. Running out of events first means the response was cut off,
            # so don't hand the partial message back as a finished one.
            msg = "Incomplete Bedrock response stream: missing message_stop event."
            raise ConnectionError(msg)

    @classmethod
    async def aprepare_output_stream(
        cls,
        provider: str,
        response: Any,
        stop: Optional[List[str]] = None,
        messages_api: bool = False,
        coerce_content_to_string: bool = False,
    ) -> AsyncIterator[Union[GenerationChunk, AIMessageChunk]]:
        # The body is the same synchronous botocore EventStream in both paths, so
        # reuse the sync parser instead of keeping a second copy of its end rules.
        for chunk in cls.prepare_output_stream(
            provider,
            response,
            stop,
            messages_api=messages_api,
            coerce_content_to_string=coerce_content_to_string,
        ):
            yield chunk


class BedrockBase(BaseLanguageModel, ABC):
    """Base class for Bedrock models."""

    client: Any = Field(default=None, exclude=True)
    """The bedrock runtime client for making data plane API calls"""

    bedrock_client: Any = Field(default=None, exclude=True)
    """The bedrock client for making control plane API calls"""

    region_name: Optional[str] = Field(default=None, alias="region")
    """The aws region e.g., `us-west-2`. Falls back to `AWS_REGION` or
    `AWS_DEFAULT_REGION`  env variable or region specified in `~/.aws/config` in
    case it is not provided here.

    """

    credentials_profile_name: Optional[str] = Field(default=None, exclude=True)
    """The name of the profile in the `~/.aws/credentials` or `~/.aws/config files`,
    which has either access keys or role information specified.

    If not specified, the default credential profile or, if on an EC2 instance,
    credentials from IMDS will be used.

    See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html

    """

    aws_access_key_id: Optional[SecretStr] = Field(
        default_factory=secret_from_env("AWS_ACCESS_KEY_ID", default=None)
    )
    """AWS access key id.

    If provided, `aws_secret_access_key` must also be provided.

    If not specified, the default credential profile or, if on an EC2 instance,
    credentials from IMDS will be used.

    See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html

    If not provided, will be read from `AWS_ACCESS_KEY_ID` environment variable.

    """

    aws_secret_access_key: Optional[SecretStr] = Field(
        default_factory=secret_from_env("AWS_SECRET_ACCESS_KEY", default=None)
    )
    """AWS `secret_access_key`.

    If provided, `aws_access_key_id` must also be provided.

    If not specified, the default credential profile or, if on an EC2 instance,
    credentials from IMDS will be used.

    See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html

    If not provided, will be read from `AWS_SECRET_ACCESS_KEY` environment variable.

    """

    aws_session_token: Optional[SecretStr] = Field(
        default_factory=secret_from_env("AWS_SESSION_TOKEN", default=None)
    )
    """AWS session token.

    If provided, `aws_access_key_id` and `aws_secret_access_key` must also be
    provided.

    Not required unless using temporary credentials.

    See: https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html

    If not provided, will be read from `AWS_SESSION_TOKEN` environment variable.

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

    config: Any = None
    """An optional `botocore.config.Config` instance to pass to the client."""

    timeout: Optional[int] = None
    """Request timeout in seconds. Sets both connect_timeout and read_timeout
    on the botocore Config. If ``config`` is also provided, these values are
    merged on top of it."""

    max_retries: Optional[int] = None
    """Maximum number of retry attempts. Sets retries.max_attempts on the
    botocore Config. If ``config`` is also provided, these values are merged
    on top of it."""

    provider: Optional[str] = None
    """The model provider, e.g., `'amazon'`, `'cohere'`, `'ai21'`, etc. When not
    supplied, provider is extracted from the first part of the model_id e.g.
    `'amazon'` in `'amazon.titan-text-express-v1'`. This value should be provided
    for model IDs that do not have the provider in them, e.g., custom and provisioned
    models that have an ARN associated with them.

    """

    model_id: str = Field(alias="model")
    """Id of the model to call, e.g., `'amazon.titan-text-express-v1'`, this is
    equivalent to the `modelId` property in the list-foundation-models api. For custom
    and provisioned models, an ARN value is expected.

    """

    base_model_id: Optional[str] = Field(default=None, alias="base_model")
    """An optional field to pass the base model id. If provided, this will be used over
    the value of `model_id` to identify the base model.

    """

    model_kwargs: Optional[Dict[str, Any]] = None
    """Keyword arguments to pass to the model."""

    endpoint_url: Optional[str] = None
    """Needed if you don't want to default to `'us-east-1'` endpoint"""

    streaming: bool = False
    """Whether to stream the results."""

    provider_stop_sequence_key_name_map: Mapping[str, str] = {
        "anthropic": "stop_sequences",
        "amazon": "stopSequences",
        "ai21": "stop_sequences",
        "cohere": "stop_sequences",
        "mistral": "stop_sequences",
        "nova": "stopSequences",
    }

    provider_stop_reason_key_map: Mapping[str, str] = {
        "anthropic": "stop_reason",
        "amazon": "completionReason",
        "ai21": "finishReason",
        "cohere": "finish_reason",
        "mistral": "stop_reason",
    }

    guardrails: Optional[Mapping[str, Any]] = {
        "trace": None,
        "guardrailIdentifier": None,
        "guardrailVersion": None,
    }
    """
    An optional dictionary to configure guardrails for Bedrock.

    This field `guardrails` consists of two keys: `'guardrailId'` and
    `'guardrailVersion'`, which should be strings, but are initialized to None.

    It's used to determine if specific guardrails are enabled and properly set.

    Type:
        Optional[Mapping[str, str]]: A mapping with 'guardrailId' and
        'guardrailVersion' keys.

    Example:
        ```python
        llm = BedrockLLM(model_id="<model_id>", client=<bedrock_client>,
            model_kwargs={},
            guardrails={
                    "guardrailId": "<guardrail_id>",
                    "guardrailVersion": "<guardrail_version>"})
        ```

    To enable tracing for guardrails, set the 'trace' key to True and pass a callback handler to the
    'run_manager' parameter of the 'generate', '_call' methods.

    Example:
        ```python
        llm = BedrockLLM(model_id="<model_id>", client=<bedrock_client>,
            model_kwargs={},
            guardrails={
                    "guardrailId": "<guardrail_id>",
                    "guardrailVersion": "<guardrail_version>",
                    "trace": True},
            callbacks=[BedrockAsyncCallbackHandler()])
        ```

    https://python.langchain.com/docs/concepts/callbacks/ for more information on callback handlers.

    class BedrockAsyncCallbackHandler(AsyncCallbackHandler):
        async def on_llm_error(
            self,
            error: BaseException,
            **kwargs: Any,
        ) -> Any:
            reason = kwargs.get("reason")
            if reason == "GUARDRAIL_INTERVENED":
                ...Logic to handle guardrail intervention...

    """  # noqa: E501

    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    """
    Maximum number of tokens to generate.

    When using Anthropic models with InvokeModel API, if not set, defaults to 1024.
    """

    service_tier: Optional[Literal["priority", "default", "flex", "reserved"]] = None
    """Service tier for model invocation.

    Specifies the processing tier type used for serving the request.
    Supported values are 'priority', 'default', 'flex', and 'reserved'.

    - 'priority': Prioritized processing for lower latency
    - 'default': Standard processing tier
    - 'flex': Flexible processing tier with lower cost
    - 'reserved': Reserved capacity for consistent performance

    If not provided, AWS uses the default tier.
    """

    request_metadata: Optional[Dict[str, str]] = None
    """Key-Value pairs that you can use to filter invocation logs."""

    @property
    def lc_secrets(self) -> Dict[str, str]:
        return {
            "aws_access_key_id": "AWS_ACCESS_KEY_ID",
            "aws_secret_access_key": "AWS_SECRET_ACCESS_KEY",
            "aws_session_token": "AWS_SESSION_TOKEN",
            "bedrock_api_key": "AWS_BEARER_TOKEN_BEDROCK",
        }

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

        if self.model_kwargs:
            if "temperature" in self.model_kwargs:
                if self.temperature is None:
                    self.temperature = self.model_kwargs["temperature"]
                self.model_kwargs.pop("temperature")

            if "max_tokens" in self.model_kwargs:
                if not self.max_tokens:
                    self.max_tokens = self.model_kwargs["max_tokens"]
                self.model_kwargs.pop("max_tokens")

        effective_config = self._get_effective_config()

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

        # Create bedrock client for control plane API call
        if self.bedrock_client is None:
            # If client was provided but bedrock_client wasn't, try to extract config from client  # noqa: E501
            bedrock_client_cfg = {}
            if self.client:
                try:
                    if hasattr(self.client, "meta") and hasattr(
                        self.client.meta, "region_name"
                    ):
                        bedrock_client_cfg["region_name"] = self.client.meta.region_name
                    if hasattr(self.client, "_client_config"):
                        bedrock_client_cfg["config"] = self.client._client_config
                except (AttributeError, TypeError):
                    pass

            # Prioritize directly passed parameters over those extracted from client
            self.bedrock_client = create_aws_client(
                region_name=self.region_name or bedrock_client_cfg.get("region_name"),
                credentials_profile_name=self.credentials_profile_name,
                aws_access_key_id=self.aws_access_key_id,
                aws_secret_access_key=self.aws_secret_access_key,
                aws_session_token=self.aws_session_token,
                endpoint_url=self.endpoint_url,
                config=effective_config or bedrock_client_cfg.get("config"),
                service_name="bedrock",
                api_key=self.bedrock_api_key,
            )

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

        _add_langchain_aws_version(self)
        return self

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        _model_kwargs = self.model_kwargs or {}
        return {
            "model_id": self.model_id,
            "base_model_id": self.base_model_id,
            "provider": self._get_provider(),
            "stream": self.streaming,
            "trace": self.guardrails.get("trace"),  # type: ignore[union-attr]
            "guardrailIdentifier": self.guardrails.get("guardrailIdentifier", None),  # type: ignore[union-attr]
            "guardrailVersion": self.guardrails.get("guardrailVersion", None),  # type: ignore[union-attr]
            **_model_kwargs,
        }

    def _get_provider(self) -> str:
        # If provider supplied by user, return as-is
        if self.provider:
            return self.provider

        # If model_id is an arn, can't extract provider from model_id,
        # so this requires passing in the provider by user
        if self.model_id.startswith("arn"):
            raise ValueError(
                "Model provider should be supplied when passing a model ARN as model_id"
            )

        # If model_id has region prefixed to them,
        # for example eu.anthropic.claude-3-haiku-20240307-v1:0,
        # provider is the second part, otherwise, the first part
        return parse_model_provider(self.model_id)

    def _get_format_provider(self) -> str:
        provider = self._get_provider()
        if provider == "amazon":
            model = self.base_model_id or self.model_id
            if "ergo" in model:
                return "openai"
            if "nova" in model:
                return "nova"
        return provider

    def _get_base_model(self) -> str:
        return (
            self.base_model_id
            if self.base_model_id
            else self.model_id.split(".", maxsplit=1)[-1]
        )

    @property
    def _model_is_anthropic(self) -> bool:
        return self._get_provider() == "anthropic"

    @property
    def _guardrails_enabled(self) -> bool:
        """
        Determines if guardrails are enabled and correctly configured.
        Checks if `guardrails` is a dictionary with non-empty `'id'` and
        `'version'` keys.

        Checks if `'guardrails.trace'` is true.

        Returns:
            bool: True if guardrails are correctly configured, False otherwise.
        Raises:
            TypeError: If 'guardrails' lacks 'id' or 'version' keys.

        """
        try:
            return (
                isinstance(self.guardrails, dict)
                and bool(self.guardrails["guardrailIdentifier"])
                and bool(self.guardrails["guardrailVersion"])
            )

        except KeyError as e:
            raise TypeError(
                "Guardrails must be a dictionary with 'guardrailIdentifier'  \
                and 'guardrailVersion' keys."
            ) from e

    def _prepare_input_and_invoke(
        self,
        prompt: Optional[str] = None,
        system: Optional[Union[str, List[Dict[str, Any]]]] = None,
        messages: Optional[List[Dict]] = None,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Tuple[
        str,
        List[ToolCall],
        Dict[str, Any],
        Dict[str, Any],
    ]:
        _model_kwargs = self.model_kwargs or {}

        provider = self._get_format_provider()
        params = {**_model_kwargs, **kwargs}

        # Pre-process for thinking with tool use
        if (
            messages
            and "claude-" in self._get_base_model()
            and thinking_in_params(params)
        ):
            # We need to ensure thinking blocks are first in assistant messages
            # Process each message in the sequence
            for i, message in enumerate(messages):
                if message.get("role") == "assistant" and i > 0:
                    content = message.get("content", [])
                    if isinstance(content, list) and content:
                        # Find any thinking blocks
                        thinking_blocks = [
                            j
                            for j, item in enumerate(content)
                            if isinstance(item, dict)
                            and item.get("type") in ["thinking", "redacted_thinking"]
                        ]

                        # If thinking blocks exist but aren't first, reorder
                        if thinking_blocks and thinking_blocks[0] > 0:
                            # Extract thinking blocks
                            thinking_content = [content[j] for j in thinking_blocks]
                            # Extract non-thinking blocks
                            other_content = [
                                item
                                for j, item in enumerate(content)
                                if j not in thinking_blocks
                            ]
                            # Reorder with thinking first
                            message["content"] = thinking_content + other_content

        if "claude-" in self._get_base_model() and _tools_in_params(params):
            input_body = LLMInputOutputAdapter.prepare_input(
                provider=provider,
                model_kwargs=params,
                prompt=prompt,
                system=system,
                messages=messages,
                tools=params["tools"],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
        else:
            input_body = LLMInputOutputAdapter.prepare_input(
                provider=provider,
                model_kwargs=params,
                prompt=prompt,
                system=system,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
        body = json.dumps(input_body)
        accept = "application/json"
        contentType = "application/json"

        request_options: dict[str, Any] = {
            "body": body,
            "modelId": self.model_id,
            "accept": accept,
            "contentType": contentType,
        }

        if self.service_tier:
            request_options["serviceTier"] = self.service_tier
        if self.request_metadata:
            request_options["requestMetadata"] = json.dumps(self.request_metadata)

        if self._guardrails_enabled:
            request_options["guardrailIdentifier"] = self.guardrails.get(  # type: ignore[union-attr]
                "guardrailIdentifier", ""
            )
            request_options["guardrailVersion"] = self.guardrails.get(  # type: ignore[union-attr]
                "guardrailVersion", ""
            )
            if self.guardrails.get("trace"):  # type: ignore[union-attr]
                request_options["trace"] = "ENABLED"

        try:
            logger.debug(f"Request body sent to bedrock: {request_options}")
            logger.info("Using Bedrock Invoke API to generate response")
            response = self.client.invoke_model(**request_options)

            (
                text,
                thinking,
                tool_calls,
                body,
                usage_info,
                stop_reason,
            ) = LLMInputOutputAdapter.prepare_output(provider, response).values()
            logger.debug(f"Response received from Bedrock: {response}")
        except Exception as e:
            logger.exception("Error raised by bedrock service")
            _add_converse_hint(e, self.model_id)
            try:
                _handle_bedrock_error(e)
            except Exception as handled_error:
                if run_manager is not None:
                    run_manager.on_llm_error(handled_error)
                raise

        if stop is not None:
            text = enforce_stop_tokens(text, stop)
        llm_output = {
            "usage": usage_info,
            "stop_reason": stop_reason,
            "thinking": thinking,
        }

        # Verify and raise a callback error if any intervention occurs or a signal is
        # sent from a Bedrock service,
        # such as when guardrails are triggered.
        services_trace = self._get_bedrock_services_signal(body)  # type: ignore[arg-type]

        if run_manager is not None and services_trace.get("signal"):
            run_manager.on_llm_error(
                Exception(
                    f"Error raised by bedrock service: {services_trace.get('reason')}"
                ),
                **services_trace,
            )

        return text, tool_calls, llm_output, body

    def _get_bedrock_services_signal(self, body: dict) -> dict:
        """This function checks the response body for an interrupt flag or message that
        indicates whether any of the Bedrock services have intervened in the processing
        flow. It is primarily used to identify modifications or interruptions imposed by
        these services during the request-response cycle with a Large Language Model.

        """  # noqa: E501

        if (
            self._guardrails_enabled
            and self.guardrails.get("trace")  # type: ignore[union-attr]
            and self._is_guardrails_intervention(body)
        ):
            return {
                "signal": True,
                "reason": "GUARDRAIL_INTERVENED",
                "trace": body.get(AMAZON_BEDROCK_TRACE_KEY),
            }

        return {
            "signal": False,
            "reason": None,
            "trace": None,
        }

    def _is_guardrails_intervention(self, body: dict) -> bool:
        return body.get(GUARDRAILS_BODY_KEY) == "INTERVENED"

    def _prepare_input_and_invoke_stream(
        self,
        prompt: Optional[str] = None,
        system: Optional[Union[str, List[Dict[str, Any]]]] = None,
        messages: Optional[List[Dict]] = None,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[Union[GenerationChunk, AIMessageChunk]]:
        # copied, since the stop sequences and the stream flag below are per call
        _model_kwargs = dict(self.model_kwargs or {})
        provider = self._get_format_provider()

        if stop:
            if provider not in self.provider_stop_sequence_key_name_map:
                raise ValueError(
                    f"Stop sequence key name for {provider} is not supported."
                )

            # stop sequence from _generate() overrides
            # stop sequences in the class attribute
            if k := self.provider_stop_sequence_key_name_map.get(provider):
                _model_kwargs[k] = stop

        if provider == "cohere":
            _model_kwargs["stream"] = True

        params = {**_model_kwargs, **kwargs}

        input_body = LLMInputOutputAdapter.prepare_input(
            provider=provider,
            prompt=prompt,
            system=system,
            messages=messages,
            model_kwargs=params,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        coerce_content_to_string = True
        if "claude-" in self._get_base_model():
            if _tools_in_params(params):
                coerce_content_to_string = False
                input_body = LLMInputOutputAdapter.prepare_input(
                    provider=provider,
                    model_kwargs=params,
                    prompt=prompt,
                    system=system,
                    messages=messages,
                    tools=params["tools"],
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
            elif thinking_in_params(params):
                coerce_content_to_string = False
            elif thinking_on_by_default(
                self._get_base_model()
            ) and not thinking_disabled_in_params(params):
                coerce_content_to_string = False
            elif messages is not None and _citations_enabled(messages):
                coerce_content_to_string = False

        body = json.dumps(input_body)

        request_options: dict[str, Any] = {
            "body": body,
            "modelId": self.model_id,
            "accept": "application/json",
            "contentType": "application/json",
        }

        if self.service_tier:
            request_options["serviceTier"] = self.service_tier
        if self.request_metadata:
            request_options["requestMetadata"] = json.dumps(self.request_metadata)

        if self._guardrails_enabled:
            request_options["guardrailIdentifier"] = self.guardrails.get(  # type: ignore[union-attr]
                "guardrailIdentifier", ""
            )
            request_options["guardrailVersion"] = self.guardrails.get(  # type: ignore[union-attr]
                "guardrailVersion", ""
            )
            if self.guardrails.get("trace"):  # type: ignore[union-attr]
                request_options["trace"] = "ENABLED"

        try:
            response = self.client.invoke_model_with_response_stream(**request_options)

        except Exception as e:
            logger.exception("Error raised by bedrock service")
            _add_converse_hint(e, self.model_id)
            try:
                _handle_bedrock_error(e)
            except Exception as handled_error:
                if run_manager is not None:
                    run_manager.on_llm_error(handled_error)
                raise

        try:
            for chunk in LLMInputOutputAdapter.prepare_output_stream(
                provider,
                response,
                stop,
                True if (messages and provider == "anthropic") else False,
                coerce_content_to_string=coerce_content_to_string,
            ):
                yield chunk
                # verify and raise callback error if any middleware intervened
                if not isinstance(chunk, AIMessageChunk):
                    self._get_bedrock_services_signal(chunk.generation_info)  # type: ignore[arg-type]
        except Exception as e:
            _add_converse_hint(e, self.model_id)
            try:
                _handle_bedrock_error(e)
            except Exception as handled_error:
                if run_manager is not None:
                    run_manager.on_llm_error(handled_error)
                raise
        finally:
            stream = response.get("body")
            if stream and hasattr(stream, "close"):
                stream.close()

    async def _aprepare_input_and_invoke_stream(
        self,
        prompt: str,
        system: Optional[str] = None,
        messages: Optional[List[Dict]] = None,
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> AsyncIterator[Union[GenerationChunk, AIMessageChunk]]:
        # copied, since the stop sequences and the stream flag below are per call
        _model_kwargs = dict(self.model_kwargs or {})
        provider = self._get_format_provider()

        if stop:
            if provider not in self.provider_stop_sequence_key_name_map:
                raise ValueError(
                    f"Stop sequence key name for {provider} is not supported."
                )
            if k := self.provider_stop_sequence_key_name_map.get(provider):
                _model_kwargs[k] = stop

        if provider == "cohere":
            _model_kwargs["stream"] = True

        params = {**_model_kwargs, **kwargs}
        if "claude-" in self._get_base_model() and _tools_in_params(params):
            input_body = LLMInputOutputAdapter.prepare_input(
                provider=provider,
                model_kwargs=params,
                prompt=prompt,
                system=system,
                messages=messages,
                tools=params["tools"],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
        else:
            input_body = LLMInputOutputAdapter.prepare_input(
                provider=provider,
                prompt=prompt,
                system=system,
                messages=messages,
                model_kwargs=params,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
        body = json.dumps(input_body)

        request_options: dict[str, Any] = {
            "body": body,
            "modelId": self.model_id,
            "accept": "application/json",
            "contentType": "application/json",
        }
        if self.request_metadata:
            request_options["requestMetadata"] = json.dumps(self.request_metadata)

        try:
            response = await asyncio.get_running_loop().run_in_executor(
                None,
                lambda: self.client.invoke_model_with_response_stream(
                    **request_options
                ),
            )
        except Exception as e:
            _add_converse_hint(e, self.model_id)
            try:
                _handle_bedrock_error(e)
            except Exception as handled_error:
                if run_manager is not None:
                    await run_manager.on_llm_error(handled_error)
                raise

        try:
            async for chunk in LLMInputOutputAdapter.aprepare_output_stream(
                provider,
                response,
                stop,
                True if (messages and provider == "anthropic") else False,
            ):
                yield chunk
        except Exception as e:
            try:
                _handle_bedrock_error(e)
            except Exception as handled_error:
                if run_manager is not None:
                    await run_manager.on_llm_error(handled_error)
                raise
        finally:
            stream = response.get("body")
            if stream and hasattr(stream, "close"):
                stream.close()


class BedrockLLM(LLM, BedrockBase):
    """Bedrock models.

    To authenticate, the AWS client uses the following methods to
    automatically load credentials:
    https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html

    If a specific credential profile should be used, you must pass
    the name of the profile from the `~/.aws/credentials` file that is to be used.

    Make sure the credentials / roles used have the required policies to
    access the Bedrock service.
    """

    """
    Example:
        ```python
        from langchain_aws import BedrockLLM

        llm = BedrockLLM(
            credentials_profile_name="default",
            model_id="amazon.titan-text-express-v1",
            streaming=True
        )
        ```
    """

    @model_validator(mode="after")
    def validate_environment_llm(self) -> Self:
        model_id = self.base_model_id if self.base_model_id else self.model_id
        if model_id.startswith("anthropic.claude-3"):
            raise ValueError(
                "Claude v3 models are not supported by this LLM."
                "Please use `from langchain_aws import ChatBedrock` "
                "instead."
            )
        return self

    @property
    def _llm_type(self) -> str:
        """Return type of llm."""
        return "amazon_bedrock"

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """Return whether this model can be serialized by Langchain."""
        return True

    @classmethod
    def get_lc_namespace(cls) -> List[str]:
        """Get the namespace of the langchain object.

        Returns:
            `["langchain", "llms", "bedrock"]`
        """
        return ["langchain", "llms", "bedrock"]

    @property
    def lc_attributes(self) -> Dict[str, Any]:
        attributes: Dict[str, Any] = {}

        if self.region_name:
            attributes["region_name"] = self.region_name

        return attributes

    def _get_ls_params(
        self, stop: Optional[List[str]] = None, **kwargs: Any
    ) -> LangSmithParams:
        """Get standard params for tracing."""
        ls_params = super()._get_ls_params(stop=stop, **kwargs)
        ls_params["ls_provider"] = "amazon_bedrock"
        ls_params["ls_model_name"] = self.model_id
        return ls_params

    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
    )

    def _stream(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[GenerationChunk]:
        """Call out to Bedrock service with streaming.

        Args:
            prompt: The prompt to pass into the model
            stop (Optional[List[str]], optional): Stop sequences. These will
                override any stop sequences in the `model_kwargs` attribute.
                Defaults to None.
            run_manager (Optional[CallbackManagerForLLMRun], optional): Callback
                run managers used to process the output. Defaults to None.

        Returns:
            Iterator[GenerationChunk]: Generator that yields the streamed responses.

        Yields:
            Iterator[GenerationChunk]: Responses from the model.

        """
        return self._prepare_input_and_invoke_stream(  # type: ignore
            prompt=prompt, stop=stop, run_manager=run_manager, **kwargs
        )

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Call out to Bedrock service model.

        Args:
            prompt: The prompt to pass into the model.
            stop: Optional list of stop words to use when generating.

        Returns:
            The string generated by the model.

        Example:
            ```python
            response = llm("Tell me a joke.")
            ```

        """

        provider = self._get_format_provider()
        provider_stop_reason_code = self.provider_stop_reason_key_map.get(
            provider, "stop_reason"
        )

        if self.streaming:
            all_chunks: List[GenerationChunk] = []
            completion = ""
            for chunk in self._stream(
                prompt=prompt, stop=stop, run_manager=run_manager, **kwargs
            ):
                completion += chunk.text
                all_chunks.append(chunk)

            if run_manager is not None:
                chunks_generation_info = [
                    chunk.generation_info
                    for chunk in all_chunks
                    if chunk.generation_info is not None
                ]
                llm_output = _combine_generation_info_for_llm_result(
                    chunks_generation_info, provider_stop_code=provider_stop_reason_code
                )
                all_generations = [
                    Generation(text=chunk.text, generation_info=chunk.generation_info)
                    for chunk in all_chunks
                ]
                run_manager.on_llm_end(
                    LLMResult(generations=[all_generations], llm_output=llm_output)
                )

            return completion

        text, tool_calls, llm_output, body = self._prepare_input_and_invoke(
            prompt=prompt, stop=stop, run_manager=run_manager, **kwargs
        )
        if run_manager is not None:
            run_manager.on_llm_end(
                LLMResult(generations=[[Generation(text=text)]], llm_output=llm_output)
            )

        return text

    async def _astream(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> AsyncGenerator[GenerationChunk, None]:
        """Call out to Bedrock service with streaming.

        Args:
            prompt: The prompt to pass into the model
            stop (Optional[List[str]], optional): Stop sequences. These will
                override any stop sequences in the `model_kwargs` attribute.
                Defaults to None.
            run_manager (Optional[CallbackManagerForLLMRun], optional): Callback
                run managers used to process the output. Defaults to None.

        Yields:
            AsyncGenerator[GenerationChunk, None]: Generator that asynchronously yields
            the streamed responses.

        """
        async for chunk in self._aprepare_input_and_invoke_stream(
            prompt=prompt, stop=stop, run_manager=run_manager, **kwargs
        ):
            yield chunk  # type: ignore

    async def _acall(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Call out to Bedrock service model.

        Args:
            prompt: The prompt to pass into the model.
            stop: Optional list of stop words to use when generating.

        Returns:
            The string generated by the model.

        Example:
            ```python
                response = await llm._acall("Tell me a joke.")
            ```

        """

        if not self.streaming:
            raise ValueError("Streaming must be set to True for async operations. ")

        provider = self._get_format_provider()
        provider_stop_reason_code = self.provider_stop_reason_key_map.get(
            provider, "stop_reason"
        )

        chunks = [
            chunk
            async for chunk in self._astream(
                prompt=prompt, stop=stop, run_manager=run_manager, **kwargs
            )
        ]

        if run_manager is not None:
            chunks_generation_info = [
                chunk.generation_info
                for chunk in chunks
                if chunk.generation_info is not None
            ]
            llm_output = _combine_generation_info_for_llm_result(
                chunks_generation_info, provider_stop_code=provider_stop_reason_code
            )
            generations = [
                Generation(text=chunk.text, generation_info=chunk.generation_info)
                for chunk in chunks
            ]
            await run_manager.on_llm_end(
                LLMResult(generations=[generations], llm_output=llm_output)
            )

        return "".join([chunk.text for chunk in chunks])

    def get_num_tokens(self, text: str) -> int:
        if self._model_is_anthropic and not self.custom_get_token_ids:
            if anthropic_tokens_supported():
                return get_num_tokens_anthropic(text)
        return super().get_num_tokens(text)

    def get_token_ids(self, text: str) -> List[int]:
        if self._model_is_anthropic and not self.custom_get_token_ids:
            if anthropic_tokens_supported():
                return get_token_ids_anthropic(text)
            else:
                warnings.warn(
                    "Falling back to default token method due to missing or "
                    "incompatible `anthropic` installation "
                    "(needs <=0.38.0).\n\nIf using `anthropic>0.38.0`, "
                    "it is recommended to provide the model class with a "
                    "custom_get_token_ids method implementing a more accurate "
                    "tokenizer for Anthropic. For get_num_tokens, as another "
                    "alternative, you can implement your own token counter method "
                    "using the ChatAnthropic or AnthropicLLM classes."
                )
        return super().get_token_ids(text)
