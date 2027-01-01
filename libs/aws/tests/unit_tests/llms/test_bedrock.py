# type:ignore

import asyncio
import json
import threading
from collections.abc import Iterator
from typing import AsyncGenerator, Dict, Optional
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError
from langchain_core.messages import AIMessageChunk

from langchain_aws import BedrockLLM
from langchain_aws.llms.bedrock import (
    ALTERNATION_ERROR,
    LLMInputOutputAdapter,
    _add_converse_hint,
    _combine_generation_info_for_llm_result,
    _human_assistant_format,
)

TEST_CASES = {
    """Hey""": """

Human: Hey

Assistant:""",
    """

Human: Hello

Assistant:""": """

Human: Hello

Assistant:""",
    """Human: Hello

Assistant:""": """

Human: Hello

Assistant:""",
    """
Human: Hello

Assistant:""": """

Human: Hello

Assistant:""",
    """

Human: Human: Hello

Assistant:""": (
        "Error: Prompt must alternate between '\n\nHuman:' and '\n\nAssistant:'."
    ),
    """Human: Hello

Assistant: Hello

Human: Hello

Assistant:""": """

Human: Hello

Assistant: Hello

Human: Hello

Assistant:""",
    """

Human: Hello

Assistant: Hello

Human: Hello

Assistant:""": """

Human: Hello

Assistant: Hello

Human: Hello

Assistant:""",
    """

Human: Hello

Assistant: Hello

Human: Hello

Assistant: Hello

Assistant: Hello""": ALTERNATION_ERROR,
    """

Human: Hi.

Assistant: Hi.

Human: Hi.

Human: Hi.

Assistant:""": ALTERNATION_ERROR,
    """
Human: Hello""": """

Human: Hello

Assistant:""",
    """

Human: Hello
Hello

Assistant""": """

Human: Hello
Hello

Assistant

Assistant:""",
    """Hello

Assistant:""": """

Human: Hello

Assistant:""",
    """Hello

Human: Hello

""": """Hello

Human: Hello



Assistant:""",
    """

Human: Assistant: Hello""": """

Human: 

Assistant: Hello""",
    """

Human: Human

Assistant: Assistant

Human: Assistant

Assistant: Human""": """

Human: Human

Assistant: Assistant

Human: Assistant

Assistant: Human""",
    """
Assistant: Hello there, your name is:

Human.

Human: Hello there, your name is: 

Assistant.""": """

Human: 

Assistant: Hello there, your name is:

Human.

Human: Hello there, your name is: 

Assistant.

Assistant:""",
    """

Human: Human: Hi

Assistant: Hi""": ALTERNATION_ERROR,
    """Human: Hi

Human: Hi""": ALTERNATION_ERROR,
    """

Assistant: Hi

Human: Hi""": """

Human: 

Assistant: Hi

Human: Hi

Assistant:""",
    """

Human: Hi

Assistant: Yo

Human: Hey

Assistant: Sup

Human: Hi

Assistant: Hi
Human: Hi
Assistant:""": """

Human: Hi

Assistant: Yo

Human: Hey

Assistant: Sup

Human: Hi

Assistant: Hi

Human: Hi

Assistant:""",
    """

Hello.

Human: Hello.

Assistant:""": """

Hello.

Human: Hello.

Assistant:""",
}


def test__human_assistant_format() -> None:
    for input_text, expected_output in TEST_CASES.items():
        if expected_output == ALTERNATION_ERROR:
            with pytest.warns(UserWarning, match=ALTERNATION_ERROR):
                _human_assistant_format(input_text)
        else:
            output = _human_assistant_format(input_text)
            assert output == expected_output


# Sample mock streaming response data
MOCK_STREAMING_RESPONSE = [
    {"chunk": {"bytes": b'{"text": "nice"}'}},
    {"chunk": {"bytes": b'{"text": " to meet"}'}},
    {"chunk": {"bytes": b'{"text": " you"}'}},
]

MOCK_STREAMING_RESPONSE_MISTRAL = [
    {"chunk": {"bytes": b'{"outputs": [{"text": "Thank","stop_reason": null}]}'}},
    {"chunk": {"bytes": b'{"outputs": [{"text": "you.","stop_reason": "stop"}]}'}},
]

MOCK_STREAMING_RESPONSE_DEEPSEEK = [
    {"chunk": {"bytes": b'{"choices": [{"text": "Thank","stop_reason": null}]}'}},
    {"chunk": {"bytes": b'{"choices": [{"text": "you.","stop_reason": "stop"}]}'}},
]

MOCK_STREAMING_RESPONSE_ANTHROPIC = [
    {"chunk": {"bytes": b'{"completion": "Thank", "stop_reason": null}'}},
    {"chunk": {"bytes": b'{"completion": " you.", "stop_reason": "stop_sequence"}'}},
]

MOCK_STREAMING_RESPONSE_WRITER = [
    {
        "chunk": {
            "bytes": b'{"id":"cmpl-ec61121fa19443caa7f614bde08e926c",'
            b'"object":"text_completion",'
            b'"created":1747106231,'
            b'"model":"writer.palmyra-x5-v1:0",'
            b'"choices":[{"index":0,"text":"Hel","logprobs":null,"finish_reason":null,"stop_reason":null}],'
            b'"usage":null}'
        }
    },
    {
        "chunk": {
            "bytes": b'{"id":"cmpl-ec61121fa19443caa7f614bde08e926c",'
            b'"object":"text_completion",'
            b'"created":1747106231,'
            b'"model":"writer.palmyra-x5-v1:0",'
            b'"choices":[{"index":0,"text":"lo.","logprobs":null,"finish_reason":"length","stop_reason":null}],'
            b'"usage":null}'
        }
    },
    {"chunk": {"bytes": b'"[DONE]"'}},
]

MOCK_STREAMING_RESPONSE_QWEN = [
    {
        "chunk": {
            "bytes": b'{"choices": [{"delta": {"content": "", "role": "assistant"}, '
            b'"finish_reason": null, "index": 0}], '
            b'"created": 1759875373, '
            b'"id": "chatcmpl-a069cbda08ce4599afae798c4d2de095", '
            b'"model": "qwen.qwen3-32b-v1:0", '
            b'"object": "chat.completion.chunk", '
            b'"service_tier": "auto"}'
        }
    },
    {
        "chunk": {
            "bytes": b'{"choices": [{"delta": {"content": "Hello.  \\nGoodbye."}, '
            b'"finish_reason": "stop", "index": 0}], '
            b'"created": 1759875373, '
            b'"id": "chatcmpl-a069cbda08ce4599afae798c4d2de095", '
            b'"model": "qwen.qwen3-32b-v1:0", '
            b'"object": "chat.completion.chunk", '
            b'"service_tier": "auto", '
            b'"amazon-bedrock-invocationMetrics": {'
            b'"inputTokenCount": 35, "outputTokenCount": 7, '
            b'"invocationLatency": 225, "firstByteLatency": 191}}'
        }
    },
]

MOCK_STREAMING_RESPONSE_OPENAI = [
    {
        "chunk": {
            "bytes": b'{"choices": [{"delta": {"content": "Hello."}, '
            b'"finish_reason": null, "index": 0}], '
            b'"created": 1759813667, '
            b'"id": "chatcmpl-fa6fb768b71046eeb3880cbb4a1b07c1", '
            b'"model": "openai.gpt-oss-20b-1:0", '
            b'"object": "chat.completion.chunk", "service_tier": "auto"}'
        }
    },
    {
        "chunk": {
            "bytes": b'{"choices": [{"delta": {}, '
            b'"finish_reason": "stop", "index": 0}],'
            b' "created": 1759813667, '
            b'"id": "chatcmpl-fa6fb768b71046eeb3880cbb4a1b07c1", '
            b'"model": "openai.gpt-oss-20b-1:0", '
            b'"object": "chat.completion.chunk", '
            b'"service_tier": "auto", '
            b'"amazon-bedrock-invocationMetrics": {'
            b'"inputTokenCount": 84, '
            b'"outputTokenCount": 87, '
            b'"invocationLatency": 3981, '
            b'"firstByteLatency": 3615}}'
        }
    },
]


async def async_gen_mock_streaming_response() -> AsyncGenerator[Dict, None]:
    for item in MOCK_STREAMING_RESPONSE:
        yield item


@pytest.mark.asyncio
async def test_bedrock_async_streaming_call() -> None:
    # Mock boto3 import
    mock_boto3 = MagicMock()
    mock_boto3.Session.return_value.client.return_value = (
        MagicMock()
    )  # Mocking the client method of the Session object

    with patch.dict(
        "sys.modules", {"boto3": mock_boto3}
    ):  # Mocking boto3 at the top level using patch.dict
        # Mock the `BedrockLLM` class's method that invokes the model
        mock_invoke_method = MagicMock(return_value=async_gen_mock_streaming_response())
        with patch.object(
            BedrockLLM, "_aprepare_input_and_invoke_stream", mock_invoke_method
        ):
            # Instantiate the Bedrock LLM
            llm = BedrockLLM(
                client=None,
                model_id="anthropic.claude-v2",
                streaming=True,
                region_name="us-west-2",
            )
            # Call the _astream method
            chunks = [
                json.loads(chunk["chunk"]["bytes"])["text"]  # type: ignore
                async for chunk in llm._astream("Hey, how are you?")
            ]

    # Assertions
    assert len(chunks) == 3
    assert chunks[0] == "nice"
    assert chunks[1] == " to meet"
    assert chunks[2] == " you"


@pytest.fixture
def mistral_response():
    body = MagicMock()
    body.read.return_value = json.dumps(
        {"outputs": [{"text": "This is the Mistral output text."}]}
    ).encode()
    response = dict(
        body=body,
        ResponseMetadata={
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "18",
                "x-amzn-bedrock-output-token-count": "28",
            }
        },
    )

    return response


@pytest.fixture
def mistral_streaming_response():
    response = dict(body=MOCK_STREAMING_RESPONSE_MISTRAL)
    return response


@pytest.fixture
def deepseek_response():
    body = MagicMock()
    body.read.return_value = json.dumps(
        {"choices": [{"text": "This is the DeepSeek output text."}]}
    ).encode()
    response = dict(
        body=body,
        ResponseMetadata={
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "41",
                "x-amzn-bedrock-output-token-count": "51",
            }
        },
    )

    return response


@pytest.fixture
def deepseek_streaming_response():
    response = dict(body=MOCK_STREAMING_RESPONSE_DEEPSEEK)
    return response


@pytest.fixture
def writer_response():
    body = MagicMock()
    body.read.return_value = json.dumps(
        {"choices": [{"text": " This is the Writer output text."}]}
    ).encode()
    response = dict(
        body=body,
        ResponseMetadata={
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "17",
                "x-amzn-bedrock-output-token-count": "8",
            }
        },
    )

    return response


@pytest.fixture
def writer_streaming_response():
    response = dict(body=MOCK_STREAMING_RESPONSE_WRITER)
    return response


@pytest.fixture
def qwen_response():
    body = MagicMock()
    body.read.return_value = json.dumps(
        {"choices": [{"message": {"content": "This is the Qwen output text."}}]}
    ).encode()
    response = dict(
        body=body,
        ResponseMetadata={
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "35",
                "x-amzn-bedrock-output-token-count": "42",
            }
        },
    )

    return response


@pytest.fixture
def qwen_streaming_response():
    response = dict(body=MOCK_STREAMING_RESPONSE_QWEN)
    return response


@pytest.fixture
def openai_response():
    body = MagicMock()
    body.read.return_value = json.dumps(
        {"choices": [{"message": {"content": "This is the OpenAI output text."}}]}
    ).encode()
    response = dict(
        body=body,
        ResponseMetadata={
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "85",
                "x-amzn-bedrock-output-token-count": "80",
            }
        },
    )

    return response


@pytest.fixture
def openai_streaming_response():
    response = dict(body=MOCK_STREAMING_RESPONSE_OPENAI)
    return response


@pytest.fixture
def cohere_response():
    body = MagicMock()
    body.read.return_value = json.dumps(
        {"generations": [{"text": "This is the Cohere output text."}]}
    ).encode()
    response = dict(
        body=body,
        ResponseMetadata={
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "12",
                "x-amzn-bedrock-output-token-count": "22",
            }
        },
    )
    return response


@pytest.fixture
def anthropic_response():
    body = MagicMock()
    body.read.return_value = json.dumps(
        {"completion": "This is the output text."}
    ).encode()
    response = dict(
        body=body,
        ResponseMetadata={
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "10",
                "x-amzn-bedrock-output-token-count": "20",
            }
        },
    )
    return response


@pytest.fixture
def ai21_response():
    body = MagicMock()
    body.read.return_value = json.dumps(
        {"completions": [{"data": {"text": "This is the AI21 output text."}}]}
    ).encode()
    response = dict(
        body=body,
        ResponseMetadata={
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "15",
                "x-amzn-bedrock-output-token-count": "25",
            }
        },
    )
    return response


@pytest.fixture
def response_with_stop_reason():
    body = MagicMock()
    body.read.return_value = json.dumps(
        {"completion": "This is the output text.", "stop_reason": "length"}
    ).encode()
    response = dict(
        body=body,
        ResponseMetadata={
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "10",
                "x-amzn-bedrock-output-token-count": "20",
            }
        },
    )
    return response


def test_prepare_output_for_mistral(mistral_response):
    result = LLMInputOutputAdapter.prepare_output("mistral", mistral_response)
    assert result["text"] == "This is the Mistral output text."
    assert result["usage"]["prompt_tokens"] == 18
    assert result["usage"]["completion_tokens"] == 28
    assert result["usage"]["total_tokens"] == 46
    assert result["stop_reason"] is None


def test_prepare_output_stream_for_mistral(mistral_streaming_response) -> None:
    results = [
        chunk.text
        for chunk in LLMInputOutputAdapter.prepare_output_stream(
            "mistral", mistral_streaming_response
        )
    ]

    assert results[0] == "Thank"
    assert results[1] == "you."


def test_prepare_output_for_deepseek(deepseek_response):
    result = LLMInputOutputAdapter.prepare_output("deepseek", deepseek_response)
    assert result["text"] == "This is the DeepSeek output text."
    assert result["usage"]["prompt_tokens"] == 41
    assert result["usage"]["completion_tokens"] == 51
    assert result["usage"]["total_tokens"] == 92
    assert result["stop_reason"] is None


def test_prepare_output_stream_for_deepseek(deepseek_streaming_response) -> None:
    results = [
        chunk.text
        for chunk in LLMInputOutputAdapter.prepare_output_stream(
            "deepseek", deepseek_streaming_response
        )
    ]

    assert results[0] == "Thank"
    assert results[1] == "you."


def test_prepare_output_for_writer(writer_response):
    result = LLMInputOutputAdapter.prepare_output("writer", writer_response)
    assert result["text"] == " This is the Writer output text."
    assert result["usage"]["prompt_tokens"] == 17
    assert result["usage"]["completion_tokens"] == 8
    assert result["usage"]["total_tokens"] == 25
    assert result["stop_reason"] is None


def test_prepare_output_stream_for_writer(writer_streaming_response) -> None:
    results = [
        chunk.text
        for chunk in LLMInputOutputAdapter.prepare_output_stream(
            "writer", writer_streaming_response
        )
    ]

    assert results[0] == "Hel"
    assert results[1] == "lo."


def test_prepare_output_for_qwen(qwen_response):
    result = LLMInputOutputAdapter.prepare_output("qwen", qwen_response)
    assert result["text"] == "This is the Qwen output text."
    assert result["usage"]["prompt_tokens"] == 35
    assert result["usage"]["completion_tokens"] == 42
    assert result["usage"]["total_tokens"] == 77
    assert result["stop_reason"] is None


def test_prepare_output_stream_for_qwen(qwen_streaming_response) -> None:
    results = [
        chunk.text
        for chunk in LLMInputOutputAdapter.prepare_output_stream(
            "qwen", qwen_streaming_response
        )
    ]

    assert results[0] == ""
    assert results[1] == "Hello.  \nGoodbye."


def test_prepare_output_for_openai(openai_response):
    result = LLMInputOutputAdapter.prepare_output("openai", openai_response)
    assert result["text"] == "This is the OpenAI output text."
    assert result["usage"]["prompt_tokens"] == 85
    assert result["usage"]["completion_tokens"] == 80
    assert result["usage"]["total_tokens"] == 165
    assert result["stop_reason"] is None


def test_prepare_output_for_openai_null_content() -> None:
    """A reply cut off during reasoning has `content: null`; return empty text."""
    body = MagicMock()
    body.read.return_value = json.dumps(
        {"choices": [{"finish_reason": "length", "message": {"content": None}}]}
    ).encode()
    result = LLMInputOutputAdapter.prepare_output("openai", {"body": body})
    assert result["text"] == ""


def test_prepare_output_stream_for_openai(openai_streaming_response) -> None:
    results = [
        chunk.text
        for chunk in LLMInputOutputAdapter.prepare_output_stream(
            "openai", openai_streaming_response
        )
    ]

    assert results[0] == "Hello."
    assert results[1] == ""


@pytest.mark.parametrize(
    "provider, expected_key",
    [("openai", "max_completion_tokens"), ("qwen", "max_tokens")],
)
def test_prepare_input_max_tokens_key(provider: str, expected_key: str) -> None:
    """GPT-5.x/GPT-6 reject `max_tokens`, so openai sends `max_completion_tokens`."""
    messages = [{"role": "user", "content": "Hi"}]
    body = LLMInputOutputAdapter.prepare_input(
        provider=provider, model_kwargs={}, messages=messages, max_tokens=64
    )
    assert body == {"messages": messages, expected_key: 64}


@pytest.mark.parametrize("provider", ["openai", "qwen"])
def test_prepare_input_wraps_prompt_as_user_message(provider: str) -> None:
    """BedrockLLM passes a prompt, not messages."""
    body = LLMInputOutputAdapter.prepare_input(
        provider=provider, model_kwargs={}, prompt="Hi"
    )
    assert body == {"messages": [{"role": "user", "content": "Hi"}]}


@patch("langchain_aws.llms.bedrock.create_aws_client")
def test_bedrock_llm_ergo_invoke_uses_openai_format(
    mock_create_client: MagicMock,
) -> None:
    body = MagicMock()
    body.read.return_value = json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": "Hi"}}]}
    ).encode()
    mock_client = MagicMock()
    mock_client.invoke_model.return_value = {"body": body}
    mock_create_client.return_value = mock_client

    llm = BedrockLLM(model_id="us.amazon.ergo-1.0", region_name="us-east-1")

    assert llm.invoke("Hello") == "Hi"
    sent = json.loads(mock_client.invoke_model.call_args.kwargs["body"])
    assert sent == {"messages": [{"role": "user", "content": "Hello"}]}


def test_prepare_output_stream_for_openai_length_keeps_usage() -> None:
    """A stream cut off at the token limit still reports usage."""
    body = [
        {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "choices": [{"delta": {}, "finish_reason": "length"}],
                        "amazon-bedrock-invocationMetrics": {
                            "inputTokenCount": 23,
                            "outputTokenCount": 16,
                        },
                    }
                ).encode()
            }
        }
    ]
    chunks = list(LLMInputOutputAdapter.prepare_output_stream("openai", {"body": body}))
    assert chunks[-1].generation_info["usage_metadata"]["output_tokens"] == 16


def test_prepare_input_for_nova() -> None:
    body = LLMInputOutputAdapter.prepare_input(
        provider="nova",
        model_kwargs={"inferenceConfig": {"topP": 0.8}, "stopSequences": ["END"]},
        prompt="Hi",
        max_tokens=64,
        temperature=0.2,
    )
    assert body == {
        "schemaVersion": "messages-v1",
        "messages": [{"role": "user", "content": [{"text": "Hi"}]}],
        "inferenceConfig": {
            "topP": 0.8,
            "stopSequences": ["END"],
            "maxTokens": 64,
            "temperature": 0.2,
        },
    }


def test_prepare_output_for_nova() -> None:
    body = MagicMock()
    body.read.return_value = json.dumps(
        {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "Hello"}, {"text": " there"}],
                }
            },
            "stopReason": "max_tokens",
            "usage": {"inputTokens": 3, "outputTokens": 5},
        }
    ).encode()
    response = {
        "body": body,
        "ResponseMetadata": {
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "3",
                "x-amzn-bedrock-output-token-count": "5",
            }
        },
    }
    result = LLMInputOutputAdapter.prepare_output("nova", response)
    assert result["text"] == "Hello there"
    assert result["stop_reason"] == "max_tokens"
    assert result["usage"]["total_tokens"] == 8


def test_prepare_output_stream_for_nova() -> None:
    events = [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"delta": {"text": "Hel"}, "contentBlockIndex": 0}},
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {"contentBlockDelta": {"delta": {"text": "lo"}, "contentBlockIndex": 1}},
        {"messageStop": {"stopReason": "end_turn"}},
        {
            "metadata": {"usage": {"inputTokens": 49, "outputTokens": 5}},
            # Nova 2 streams report zero tokens here.
            "amazon-bedrock-invocationMetrics": {
                "inputTokenCount": 0,
                "outputTokenCount": 0,
                "invocationLatency": 553,
            },
        },
    ]
    response = {"body": [{"chunk": {"bytes": json.dumps(e).encode()}} for e in events]}

    chunks = list(LLMInputOutputAdapter.prepare_output_stream("nova", response))

    assert "".join(chunk.text for chunk in chunks) == "Hello"
    infos = [chunk.generation_info for chunk in chunks if chunk.generation_info]
    llm_output = _combine_generation_info_for_llm_result(infos, "stop_reason")
    assert llm_output == {
        "usage": {"prompt_tokens": 49, "completion_tokens": 5, "total_tokens": 54},
        "stop_reason": "end_turn",
    }


def test_bedrock_llm_nova_stream_with_guardrail_trace() -> None:
    """Guardrail tracing reads every chunk's generation_info, so none can be None."""
    events = [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"delta": {"text": "Hi"}, "contentBlockIndex": 0}},
        {"messageStop": {"stopReason": "end_turn"}},
    ]
    mock_client = MagicMock()
    mock_client.invoke_model_with_response_stream.return_value = {
        "body": [{"chunk": {"bytes": json.dumps(e).encode()}} for e in events]
    }
    llm = BedrockLLM(
        client=mock_client,
        model="us.amazon.nova-2-lite-v1:0",
        region="us-east-1",
        guardrails={
            "guardrailIdentifier": "gr-123",
            "guardrailVersion": "1",
            "trace": True,
        },
    )

    assert "".join(llm.stream("Hello")) == "Hi"


@pytest.mark.parametrize(
    "model_id", ["amazon.nova-micro-v1:0", "us.amazon.nova-2-lite-v1:0"]
)
@patch("langchain_aws.llms.bedrock.create_aws_client")
def test_bedrock_llm_nova_invoke_uses_messages_format(
    mock_create_client: MagicMock, model_id: str
) -> None:
    """Nova rejects the Titan `inputText` body with "required key [messages]"."""
    body = MagicMock()
    body.read.return_value = json.dumps(
        {
            "output": {"message": {"role": "assistant", "content": [{"text": "Hi"}]}},
            "stopReason": "end_turn",
        }
    ).encode()
    mock_client = MagicMock()
    mock_client.invoke_model.return_value = {"body": body}
    mock_create_client.return_value = mock_client

    llm = BedrockLLM(model_id=model_id, region_name="us-east-1", max_tokens=20)

    assert llm.invoke("Hello") == "Hi"
    sent = json.loads(mock_client.invoke_model.call_args.kwargs["body"])
    assert sent == {
        "schemaVersion": "messages-v1",
        "messages": [{"role": "user", "content": [{"text": "Hello"}]}],
        "inferenceConfig": {"maxTokens": 20},
    }


def test_prepare_output_for_cohere(cohere_response):
    result = LLMInputOutputAdapter.prepare_output("cohere", cohere_response)
    assert result["text"] == "This is the Cohere output text."
    assert result["usage"]["prompt_tokens"] == 12
    assert result["usage"]["completion_tokens"] == 22
    assert result["usage"]["total_tokens"] == 34
    assert result["stop_reason"] is None


def test_prepare_output_with_stop_reason(response_with_stop_reason):
    result = LLMInputOutputAdapter.prepare_output(
        "anthropic", response_with_stop_reason
    )
    assert result["text"] == "This is the output text."
    assert result["usage"]["prompt_tokens"] == 10
    assert result["usage"]["completion_tokens"] == 20
    assert result["usage"]["total_tokens"] == 30
    assert result["stop_reason"] == "length"


def test_prepare_output_for_anthropic(anthropic_response):
    result = LLMInputOutputAdapter.prepare_output("anthropic", anthropic_response)
    assert result["text"] == "This is the output text."
    assert result["usage"]["prompt_tokens"] == 10
    assert result["usage"]["completion_tokens"] == 20
    assert result["usage"]["total_tokens"] == 30
    assert result["stop_reason"] is None


def test_prepare_output_total_tokens_includes_cache_tokens() -> None:
    """`total_tokens` counts cache writes as well as cache reads.

    `prompt_tokens` stays the raw uncached count from Bedrock.
    """
    body = MagicMock()
    body.read.return_value = json.dumps(
        {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
    ).encode()
    response = dict(
        body=body,
        ResponseMetadata={
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "726",
                "x-amzn-bedrock-output-token-count": "114",
                "x-amzn-bedrock-cache-read-input-token-count": "31426",
                "x-amzn-bedrock-cache-write-input-token-count": "2048",
            }
        },
    )

    result = LLMInputOutputAdapter.prepare_output("anthropic", response)

    assert result["usage"]["prompt_tokens"] == 726
    assert result["usage"]["total_tokens"] == 726 + 31426 + 2048 + 114


def test_prepare_output_for_ai21(ai21_response):
    result = LLMInputOutputAdapter.prepare_output("ai21", ai21_response)
    assert result["text"] == "This is the AI21 output text."
    assert result["usage"]["prompt_tokens"] == 15
    assert result["usage"]["completion_tokens"] == 25
    assert result["usage"]["total_tokens"] == 40
    assert result["stop_reason"] is None


def test_standard_tracing_params():
    llm = BedrockLLM(model_id="foo", region_name="us-west-2")
    ls_params = llm._get_ls_params()
    assert ls_params == {
        "ls_provider": "amazon_bedrock",
        "ls_model_type": "llm",
        "ls_model_name": "foo",
    }


@pytest.fixture
def anthropic_response_with_thinking():
    body = MagicMock()
    body.read.return_value = json.dumps(
        {
            "content": [
                {
                    "type": "thinking",
                    "thinking": "Let me think through this step by step...",
                    "signature": "SIGNATURE123",
                },
                {"type": "text", "text": "This is the output text."},
            ]
        }
    ).encode()
    response = dict(
        body=body,
        ResponseMetadata={
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "10",
                "x-amzn-bedrock-output-token-count": "30",
            }
        },
    )
    return response


@pytest.fixture
def anthropic_response_with_thinking_and_tool_use():
    body = MagicMock()
    body.read.return_value = json.dumps(
        {
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I need to use a tool to answer this question...",
                    "signature": "SIGNATURE456",
                },
                {"type": "text", "text": "Let me check that for you."},
                {
                    "type": "tool_use",
                    "id": "tool_1",
                    "name": "get_weather",
                    "input": {"city": "nyc"},
                },
            ],
            "stop_reason": "tool_use",
        }
    ).encode()
    response = dict(
        body=body,
        ResponseMetadata={
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "15",
                "x-amzn-bedrock-output-token-count": "40",
            }
        },
    )
    return response


@pytest.fixture
def anthropic_response_after_tool_use():
    body = MagicMock()
    body.read.return_value = json.dumps(
        {
            "content": [
                {"type": "text", "text": "Based on the data, it's cloudy in NYC."},
            ],
            "stop_reason": "end_turn",
        }
    ).encode()
    response = dict(
        body=body,
        ResponseMetadata={
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "60",
                "x-amzn-bedrock-output-token-count": "20",
            }
        },
    )
    return response


def test_prepare_output_with_thinking(anthropic_response_with_thinking):
    """Test that thinking blocks are extracted properly from the response."""
    result = LLMInputOutputAdapter.prepare_output(
        "anthropic", anthropic_response_with_thinking
    )

    # Check that the text content was extracted correctly
    assert result["text"] == "This is the output text."

    # Check that the thinking block was extracted correctly
    assert "thinking" in result
    assert isinstance(result["thinking"], dict)
    assert result["thinking"]["text"] == "Let me think through this step by step..."
    assert result["thinking"]["signature"] == "SIGNATURE123"

    # Check that token counts are correct
    assert result["usage"]["prompt_tokens"] == 10
    assert result["usage"]["completion_tokens"] == 30
    assert result["usage"]["total_tokens"] == 40


def test_prepare_output_with_thinking_and_tool_use(
    anthropic_response_with_thinking_and_tool_use,
):
    """Test that thinking blocks and tool use are
    extracted properly from the response."""
    result = LLMInputOutputAdapter.prepare_output(
        "anthropic", anthropic_response_with_thinking_and_tool_use
    )

    # Check that the text content was extracted correctly
    assert result["text"] == "Let me check that for you."

    # Check that the thinking block was extracted correctly
    assert "thinking" in result
    assert isinstance(result["thinking"], dict)
    assert (
        result["thinking"]["text"] == "I need to use a tool to answer this question..."
    )
    assert result["thinking"]["signature"] == "SIGNATURE456"

    # Check that tool calls are extracted correctly
    assert "tool_calls" in result
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["name"] == "get_weather"
    assert result["tool_calls"][0]["args"] == {"city": "nyc"}
    assert result["tool_calls"][0]["id"] == "tool_1"

    # Check that stop reason is correctly extracted
    assert result["stop_reason"] == "tool_use"

    # Check that token counts are correct
    assert result["usage"]["prompt_tokens"] == 15
    assert result["usage"]["completion_tokens"] == 40
    assert result["usage"]["total_tokens"] == 55


def test_prepare_output_after_tool_use(anthropic_response_after_tool_use):
    """Test that responses after tool use (which don't have thinking blocks)
    are handled correctly."""
    result = LLMInputOutputAdapter.prepare_output(
        "anthropic", anthropic_response_after_tool_use
    )

    # Check that the text content was extracted correctly
    assert result["text"] == "Based on the data, it's cloudy in NYC."

    # Check that thinking is an empty dictionary when no thinking blocks are present
    assert "thinking" in result
    assert result["thinking"] == {}

    # Check that stop reason is correctly extracted
    assert result["stop_reason"] == "end_turn"

    # Check that token counts are correct
    assert result["usage"]["prompt_tokens"] == 60
    assert result["usage"]["completion_tokens"] == 20
    assert result["usage"]["total_tokens"] == 80


def test__get_base_model():
    """Test that _get_base_model returns the expected result."""
    llm = BedrockLLM(model_id="meta.llama3-8b-instruct-v1:0", region_name="us-west-2")
    assert llm._get_base_model() == "llama3-8b-instruct-v1:0"

    llm = BedrockLLM(
        model_id="arn:aws:bedrock:us-east-1::custom-model/meta.llama3-8b-instruct-v1:0/MyModel",
        base_model_id="meta.llama3-8b-instruct-v1:0",
        provider="meta",
        region_name="us-west-2",
    )
    assert llm._get_base_model() == "meta.llama3-8b-instruct-v1:0"

    llm = BedrockLLM(
        model_id="meta.llama2-70b-v1",
        base_model_id="meta.llama3-8b-instruct-v1:0",
        region_name="us-west-2",
    )
    assert llm._get_base_model() == "meta.llama3-8b-instruct-v1:0"


@patch("langchain_aws.llms.bedrock.create_aws_client")
def test_bedrock_client_creation(mock_create_client):
    """Test that both bedrock-runtime and bedrock clients are created."""
    mock_runtime_client = MagicMock()
    mock_bedrock_client = MagicMock()
    mock_create_client.side_effect = [mock_runtime_client, mock_bedrock_client]

    llm = BedrockLLM(model_id="meta.llama3-8b-instruct-v1:0", region_name="us-west-2")

    # Should create both clients
    assert mock_create_client.call_count == 2

    # Check that bedrock-runtime client was created
    calls = mock_create_client.call_args_list
    runtime_call = calls[0]
    assert runtime_call.kwargs["service_name"] == "bedrock-runtime"
    assert runtime_call.kwargs["region_name"] == "us-west-2"

    # Check that bedrock client was created
    bedrock_call = calls[1]
    assert bedrock_call.kwargs["service_name"] == "bedrock"
    assert bedrock_call.kwargs["region_name"] == "us-west-2"

    assert llm.client is mock_runtime_client
    assert llm.bedrock_client is mock_bedrock_client


@patch("langchain_aws.llms.bedrock.create_aws_client")
def test_get_base_model_with_application_inference_profile(mock_create_client):
    """Test _get_base_model with application inference profile."""
    mock_runtime_client = MagicMock()
    mock_bedrock_client = MagicMock()
    mock_bedrock_client.get_inference_profile.return_value = {
        "models": [
            {
                "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-4-20250514-v1:0"  # noqa: E501
            }
        ]
    }
    mock_create_client.side_effect = [mock_runtime_client, mock_bedrock_client]

    llm = BedrockLLM(
        model_id="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/my-profile",
        provider="anthropic",
        region_name="us-west-2",
    )

    result = llm._get_base_model()

    # Should call get_inference_profile and extract base model
    mock_bedrock_client.get_inference_profile.assert_called_once_with(
        inferenceProfileIdentifier="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/my-profile"
    )
    assert result == "anthropic.claude-sonnet-4-20250514-v1:0"
    assert llm.base_model_id == "anthropic.claude-sonnet-4-20250514-v1:0"


@pytest.fixture
def anthropic_streaming_response_with_close():
    """Streaming response with a mock body that tracks close() calls."""
    mock_body = MagicMock()
    mock_body.__iter__ = MagicMock(return_value=iter(MOCK_STREAMING_RESPONSE_ANTHROPIC))
    return {"body": mock_body}


def test_stream_closes_response_body(
    anthropic_streaming_response_with_close,
) -> None:
    """Test that streaming closes the response body after iteration."""
    mock_client = MagicMock()
    mock_client.invoke_model_with_response_stream.return_value = (
        anthropic_streaming_response_with_close
    )

    llm = BedrockLLM(
        client=mock_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region="us-west-2",
    )

    list(llm._prepare_input_and_invoke_stream(prompt="Hello"))

    anthropic_streaming_response_with_close["body"].close.assert_called_once()


def test_stream_closes_response_body_on_exception() -> None:
    """Test that streaming closes body even when iteration raises."""
    mock_client = MagicMock()
    mock_body = MagicMock()

    def raise_error():
        yield from MOCK_STREAMING_RESPONSE_ANTHROPIC
        raise RuntimeError("Test error")

    mock_body.__iter__ = MagicMock(return_value=raise_error())
    mock_client.invoke_model_with_response_stream.return_value = {"body": mock_body}

    llm = BedrockLLM(
        client=mock_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region="us-west-2",
    )

    with pytest.raises(RuntimeError, match="Test error"):
        list(llm._prepare_input_and_invoke_stream(prompt="Hello"))

    mock_body.close.assert_called_once()


def _validation_error(message: str, code: str = "ValidationException") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": message}}, "InvokeModel")


@pytest.mark.parametrize(
    "message",
    [
        "Malformed input request: #: required key [messages] not found",
        "Failed to deserialize the JSON body into the target type: missing field",
        "The provided request is not valid",
    ],
)
def test_add_converse_hint_for_request_format_errors(message: str) -> None:
    error = _validation_error(message)
    _add_converse_hint(error, "zai.glm-4.7")
    assert "ChatBedrockConverse" in error.__notes__[0]
    assert "zai.glm-4.7" in error.__notes__[0]
    assert str(error).endswith(message)


@pytest.mark.parametrize(
    "error",
    [
        _validation_error("The provided model identifier is invalid."),
        _validation_error("Malformed input request", code="AccessDeniedException"),
        ValueError("Malformed input request"),
    ],
)
def test_add_converse_hint_ignores_other_errors(error: Exception) -> None:
    _add_converse_hint(error, "zai.glm-4.7")
    assert not getattr(error, "__notes__", None)


def test_invoke_request_format_error_points_to_converse() -> None:
    mock_client = MagicMock()
    mock_client.invoke_model.side_effect = _validation_error(
        "Failed to deserialize the JSON body into the target type"
    )
    llm = BedrockLLM(client=mock_client, model="zai.glm-4.7", region="us-west-2")

    with pytest.raises(ClientError) as exc_info:
        llm.invoke("Hello")

    assert "ChatBedrockConverse" in exc_info.value.__notes__[0]


def test_stream_request_format_error_points_to_converse() -> None:
    mock_client = MagicMock()
    mock_client.invoke_model_with_response_stream.side_effect = _validation_error(
        "Malformed input request: #: required key [messages] not found"
    )
    llm = BedrockLLM(
        client=mock_client, model="amazon.nova-micro-v1:0", region="us-west-2"
    )

    with pytest.raises(ClientError) as exc_info:
        list(llm.stream("Hello"))

    assert "ChatBedrockConverse" in exc_info.value.__notes__[0]


@pytest.mark.asyncio
async def test_astream_request_format_error_points_to_converse() -> None:
    mock_client = MagicMock()
    mock_client.invoke_model_with_response_stream.side_effect = _validation_error(
        "Failed to deserialize the JSON body into the target type"
    )
    llm = BedrockLLM(
        client=mock_client, model="us.xai.grok-4.7", region="us-west-2", streaming=True
    )

    with pytest.raises(ClientError) as exc_info:
        async for _ in llm._aprepare_input_and_invoke_stream(prompt="Hello"):
            pass

    assert "ChatBedrockConverse" in exc_info.value.__notes__[0]


@pytest.mark.asyncio
async def test_astream_reads_body_off_event_loop() -> None:
    loop_thread = threading.get_ident()

    def events() -> Iterator[dict[str, dict[str, bytes]]]:
        for event in MOCK_STREAMING_RESPONSE_ANTHROPIC:
            assert threading.get_ident() != loop_thread
            yield event

    client = MagicMock()
    client.invoke_model_with_response_stream.return_value = {"body": events()}
    llm = BedrockLLM(client=client, model="anthropic.claude-v2", region="us-west-2")

    assert [chunk async for chunk in llm.astream("Hello")] == ["Thank", " you."]


@pytest.mark.asyncio
async def test_astream_cancellation_waits_for_body_read() -> None:
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    order: list[str] = []

    def events() -> Iterator[dict[str, dict[str, bytes]]]:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=5)
        order.append("read")
        yield from MOCK_STREAMING_RESPONSE_ANTHROPIC

    body = MagicMock()
    body.__iter__.return_value = events()
    body.close.side_effect = lambda: order.append("close")
    client = MagicMock()
    client.invoke_model_with_response_stream.return_value = {"body": body}
    llm = BedrockLLM(client=client, model="anthropic.claude-v2", region="us-west-2")

    task = asyncio.ensure_future(anext(llm.astream("Hello")))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        await asyncio.sleep(0)
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert order == ["read", "close"]


@pytest.mark.asyncio
async def test_astream_closes_response_body(
    anthropic_streaming_response_with_close,
) -> None:
    mock_client = MagicMock()
    mock_client.invoke_model_with_response_stream.return_value = (
        anthropic_streaming_response_with_close
    )

    llm = BedrockLLM(
        client=mock_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region="us-west-2",
    )

    chunks = []
    async for chunk in llm._aprepare_input_and_invoke_stream(prompt="Hello"):
        chunks.append(chunk)

    assert len(chunks) > 0
    anthropic_streaming_response_with_close["body"].close.assert_called_once()


@pytest.mark.asyncio
async def test_astream_closes_response_body_on_exception() -> None:
    mock_client = MagicMock()
    mock_body = MagicMock()
    mock_client.invoke_model_with_response_stream.return_value = {"body": mock_body}

    llm = BedrockLLM(
        client=mock_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region="us-west-2",
    )

    async def mock_adapter_stream(*args, **kwargs):
        yield AIMessageChunk("test")
        raise RuntimeError("Test error")

    with patch(
        "langchain_aws.llms.bedrock.LLMInputOutputAdapter.aprepare_output_stream",
        side_effect=lambda *args, **kwargs: mock_adapter_stream(*args, **kwargs),
    ):
        with pytest.raises(RuntimeError, match="Test error"):
            async for _ in llm._aprepare_input_and_invoke_stream(prompt="Hello"):
                pass

    mock_body.close.assert_called_once()


def _streamed_body(mock_client: MagicMock) -> dict:
    return json.loads(
        mock_client.invoke_model_with_response_stream.call_args.kwargs["body"]
    )


def test_stream_stop_does_not_carry_over_to_later_calls() -> None:
    mock_client = MagicMock()
    mock_client.invoke_model_with_response_stream.side_effect = lambda **kwargs: {
        "body": iter(MOCK_STREAMING_RESPONSE_ANTHROPIC)
    }

    llm = BedrockLLM(
        client=mock_client,
        model="us.anthropic.claude-sonnet-5-5",
        region="us-west-2",
        model_kwargs={"top_k": 50},
    )

    list(llm.stream("Hello", stop=["\nObservation:"]))
    assert _streamed_body(mock_client)["stop_sequences"] == ["\nObservation:"]
    assert llm.model_kwargs == {"top_k": 50}

    list(llm.stream("Hello"))
    assert "stop_sequences" not in _streamed_body(mock_client)


@pytest.mark.asyncio
async def test_astream_stop_does_not_carry_over_to_later_calls() -> None:
    mock_client = MagicMock()
    mock_client.invoke_model_with_response_stream.side_effect = lambda **kwargs: {
        "body": iter(MOCK_STREAMING_RESPONSE_ANTHROPIC)
    }

    llm = BedrockLLM(
        client=mock_client,
        model="us.anthropic.claude-sonnet-5-5",
        region="us-west-2",
        model_kwargs={"top_k": 50},
    )

    async for _ in llm.astream("Hello", stop=["\nObservation:"]):
        pass
    assert _streamed_body(mock_client)["stop_sequences"] == ["\nObservation:"]
    assert llm.model_kwargs == {"top_k": 50}

    async for _ in llm.astream("Hello"):
        pass
    assert "stop_sequences" not in _streamed_body(mock_client)


def test_stream_does_not_add_stream_flag_to_cohere_model_kwargs() -> None:
    mock_client = MagicMock()
    mock_client.invoke_model_with_response_stream.return_value = {
        "body": [
            {"chunk": {"bytes": b'{"text": "Hi", "is_finished": false}'}},
            {"chunk": {"bytes": b'{"text": "", "is_finished": true}'}},
        ]
    }

    llm = BedrockLLM(
        client=mock_client,
        model="cohere.command-text-v14",
        region="us-west-2",
        model_kwargs={"p": 0.5},
    )

    list(llm.stream("Hello"))
    assert _streamed_body(mock_client)["stream"] is True
    assert llm.model_kwargs == {"p": 0.5}


REQUEST_METADATA = {"team": "growth", "environment": "prod"}


def test_request_metadata_passed_to_invoke_model() -> None:
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.get.return_value.read.return_value = json.dumps(
        {
            "content": [{"type": "text", "text": "Hello!"}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "stop_reason": "end_turn",
        }
    ).encode()
    mock_response.get.side_effect = lambda key, default=None: {
        "body": mock_response.get.return_value,
        "ResponseMetadata": {"HTTPHeaders": {}},
    }.get(key, default)
    mock_client.invoke_model.return_value = mock_response

    llm = BedrockLLM(
        client=mock_client,
        model="us.anthropic.claude-sonnet-5-5",
        region="us-west-2",
        request_metadata=REQUEST_METADATA,
    )
    llm._prepare_input_and_invoke(prompt="Hello")

    call_kwargs = mock_client.invoke_model.call_args.kwargs
    assert json.loads(call_kwargs["requestMetadata"]) == REQUEST_METADATA


def test_request_metadata_passed_to_invoke_model_with_response_stream(
    anthropic_streaming_response_with_close,
) -> None:
    mock_client = MagicMock()
    mock_client.invoke_model_with_response_stream.return_value = (
        anthropic_streaming_response_with_close
    )

    llm = BedrockLLM(
        client=mock_client,
        model="us.anthropic.claude-sonnet-5-5",
        region="us-west-2",
        request_metadata=REQUEST_METADATA,
    )
    list(llm._prepare_input_and_invoke_stream(prompt="Hello"))

    call_kwargs = mock_client.invoke_model_with_response_stream.call_args.kwargs
    assert json.loads(call_kwargs["requestMetadata"]) == REQUEST_METADATA


@pytest.mark.asyncio
async def test_request_metadata_passed_to_async_invoke_model_with_response_stream(
    anthropic_streaming_response_with_close,
) -> None:
    mock_client = MagicMock()
    mock_client.invoke_model_with_response_stream.return_value = (
        anthropic_streaming_response_with_close
    )

    llm = BedrockLLM(
        client=mock_client,
        model="us.anthropic.claude-sonnet-5-5",
        region="us-west-2",
        request_metadata=REQUEST_METADATA,
    )
    async for _ in llm._aprepare_input_and_invoke_stream(prompt="Hello"):
        pass

    call_kwargs = mock_client.invoke_model_with_response_stream.call_args.kwargs
    assert json.loads(call_kwargs["requestMetadata"]) == REQUEST_METADATA


def _anthropic_stream_with_error(error_type: str) -> list:
    events = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 3}}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "partial"},
        },
        {
            "type": "error",
            "error": {"type": error_type, "message": "Overloaded"},
            "request_id": "req_123",
        },
    ]
    return [{"chunk": {"bytes": json.dumps(e).encode()}} for e in events]


def _stream_events(*events: dict) -> list:
    return [{"chunk": {"bytes": json.dumps(e).encode()}} for e in events]


_USAGE = {"inputTokenCount": 5, "outputTokenCount": 3}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider, messages_api, events, text, output_tokens",
    [
        (
            "mistral",
            False,
            _stream_events(
                {"outputs": [{"text": "Hello", "stop_reason": None}]},
                {
                    "outputs": [{"text": " world.", "stop_reason": "stop"}],
                    "amazon-bedrock-invocationMetrics": _USAGE,
                },
            ),
            "Hello world.",
            3,
        ),
        (
            "meta",
            False,
            _stream_events(
                {"generation": "Hello", "stop_reason": None},
                {
                    "generation": " world.",
                    "stop_reason": "stop",
                    "amazon-bedrock-invocationMetrics": _USAGE,
                },
            ),
            "Hello world.",
            3,
        ),
        (
            "anthropic",
            True,
            _stream_events(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "Hello world."},
                },
                {"type": "message_stop", "amazon-bedrock-invocationMetrics": _USAGE},
            ),
            "Hello world.",
            3,
        ),
        ("writer", False, MOCK_STREAMING_RESPONSE_WRITER, "Hello.", None),
        ("openai", False, MOCK_STREAMING_RESPONSE_OPENAI, "Hello.", 87),
    ],
)
async def test_aprepare_output_stream_keeps_last_chunk_and_usage(
    provider: str,
    messages_api: bool,
    events: list,
    text: str,
    output_tokens: Optional[int],
) -> None:
    chunks = [
        chunk
        async for chunk in LLMInputOutputAdapter.aprepare_output_stream(
            provider, {"body": list(events)}, messages_api=messages_api
        )
    ]

    assert "".join(c.text for c in chunks) == text
    usage = (chunks[-1].generation_info or {}).get("usage_metadata", {})
    assert usage.get("output_tokens") == output_tokens


@pytest.mark.parametrize(
    "provider, last_event",
    [
        (
            "meta",
            {
                "generation": " world",
                "stop_reason": "length",
                "amazon-bedrock-invocationMetrics": _USAGE,
            },
        ),
        (
            "mistral",
            {
                "outputs": [{"text": " world", "stop_reason": "length"}],
                "amazon-bedrock-invocationMetrics": _USAGE,
            },
        ),
    ],
)
def test_prepare_output_stream_length_keeps_usage(
    provider: str, last_event: dict
) -> None:
    """A stream cut off at the token limit still reports usage."""
    chunks = list(
        LLMInputOutputAdapter.prepare_output_stream(
            provider, {"body": _stream_events(last_event)}
        )
    )

    assert "".join(c.text for c in chunks) == " world"
    assert chunks[-1].generation_info["usage_metadata"] == {
        "input_tokens": 5,
        "output_tokens": 3,
        "total_tokens": 8,
        "input_token_details": {"cache_creation": 0, "cache_read": 0},
    }


@pytest.mark.parametrize(
    "error_type, code",
    [
        ("overloaded_error", "serviceUnavailableException"),
        ("rate_limit_error", "throttlingException"),
        ("api_error", "internalServerException"),
        ("unknown_error", "modelStreamErrorException"),
    ],
)
def test_prepare_output_stream_raises_error_event(error_type: str, code: str) -> None:
    from botocore.exceptions import EventStreamError

    response = {"body": _anthropic_stream_with_error(error_type)}
    chunks = []
    with pytest.raises(EventStreamError) as raised:
        for chunk in LLMInputOutputAdapter.prepare_output_stream(
            "anthropic", response, messages_api=True
        ):
            chunks.append(chunk)
    assert len(chunks) == 2
    assert raised.value.response["Error"]["Code"] == code
    assert (
        raised.value.response["Error"]["Message"] == "Overloaded (request_id: req_123)"
    )


@pytest.mark.asyncio
async def test_aprepare_output_stream_raises_error_event() -> None:
    from botocore.exceptions import EventStreamError

    response = {"body": _anthropic_stream_with_error("overloaded_error")}
    with pytest.raises(EventStreamError) as raised:
        async for _ in LLMInputOutputAdapter.aprepare_output_stream(
            "anthropic", response, messages_api=True
        ):
            pass
    assert raised.value.response["Error"]["Code"] == "serviceUnavailableException"


@pytest.mark.parametrize("error", [None, "Overloaded"])
def test_prepare_output_stream_raises_malformed_error_event(error: object) -> None:
    from botocore.exceptions import EventStreamError

    event = {"type": "error", "error": error}
    response = {"body": [{"chunk": {"bytes": json.dumps(event).encode()}}]}
    with pytest.raises(EventStreamError) as raised:
        list(
            LLMInputOutputAdapter.prepare_output_stream(
                "anthropic", response, messages_api=True
            )
        )
    assert raised.value.response["Error"]["Code"] == "modelStreamErrorException"


def test_stream_closes_response_body_on_error_event() -> None:
    from botocore.exceptions import EventStreamError

    mock_body = MagicMock()
    mock_body.__iter__ = MagicMock(
        return_value=iter(_anthropic_stream_with_error("overloaded_error"))
    )
    mock_client = MagicMock()
    mock_client.invoke_model_with_response_stream.return_value = {"body": mock_body}
    llm = BedrockLLM(
        client=mock_client,
        model="us.anthropic.claude-sonnet-5-5",
        region="us-west-2",
    )
    with pytest.raises(EventStreamError):
        list(
            llm._prepare_input_and_invoke_stream(
                messages=[{"role": "user", "content": "Hello"}]
            )
        )
    mock_body.close.assert_called_once()


_CUT_OFF_ANTHROPIC_STREAM = _stream_events(
    {"type": "message_start", "message": {"usage": {"input_tokens": 3}}},
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "The deploy fail"},
    },
)


def test_prepare_output_stream_raises_without_message_stop() -> None:
    chunks = []
    with pytest.raises(ConnectionError, match="missing message_stop"):
        for chunk in LLMInputOutputAdapter.prepare_output_stream(
            "anthropic", {"body": list(_CUT_OFF_ANTHROPIC_STREAM)}, messages_api=True
        ):
            chunks.append(chunk)
    # The partial deltas are still streamed before the error is raised.
    assert "".join(c.text for c in chunks) == "The deploy fail"


@pytest.mark.asyncio
async def test_aprepare_output_stream_raises_without_message_stop() -> None:
    with pytest.raises(ConnectionError, match="missing message_stop"):
        async for _ in LLMInputOutputAdapter.aprepare_output_stream(
            "anthropic", {"body": list(_CUT_OFF_ANTHROPIC_STREAM)}, messages_api=True
        ):
            pass


def test_chat_bedrock_streaming_invoke_raises_on_cut_off_tool_call() -> None:
    from langchain_aws import ChatBedrock

    events = _stream_events(
        {"type": "message_start", "message": {"usage": {"input_tokens": 3}}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "write_file",
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "input_json_delta",
                "partial_json": '{"path": "a.yaml", "content": "replicas: 3\\npo',
            },
        },
    )
    mock_client = MagicMock()
    mock_client.invoke_model_with_response_stream.return_value = {"body": list(events)}
    llm = ChatBedrock(
        client=mock_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region="us-west-2",
        streaming=True,
    )

    def write_file(path: str, content: str) -> str:
        """Write a file."""
        return "ok"

    with pytest.raises(ConnectionError, match="missing message_stop"):
        llm.bind_tools([write_file]).invoke("Write the config")


def test_stream_reads_to_eof_after_message_stop() -> None:
    order = []

    def events():
        yield from _stream_events(
            {"type": "message_stop", "amazon-bedrock-invocationMetrics": _USAGE}
        )
        order.append("eof")

    body = MagicMock()
    body.__iter__.return_value = events()
    body.close.side_effect = lambda: order.append("close")
    client = MagicMock()
    client.invoke_model_with_response_stream.return_value = {"body": body}
    llm = BedrockLLM(client=client, model="anthropic.claude-v2", region="us-west-2")
    list(
        llm._prepare_input_and_invoke_stream(
            prompt=None, messages=[{"role": "user", "content": "Hello"}]
        )
    )
    assert order == ["eof", "close"]


@pytest.mark.asyncio
async def test_astream_reads_to_eof_off_loop_after_done() -> None:
    threads = []

    def events():
        yield from MOCK_STREAMING_RESPONSE_WRITER
        threads.append(threading.get_ident())

    chunks = [
        chunk
        async for chunk in LLMInputOutputAdapter.aprepare_output_stream(
            "writer", {"body": events()}
        )
    ]
    assert "".join(chunk.text for chunk in chunks) == "Hello."
    assert len(threads) == 1 and threads[0] != threading.get_ident()


def test_early_stop_does_not_read_remaining_events() -> None:
    seen = []

    def events():
        for event in MOCK_STREAMING_RESPONSE_WRITER:
            seen.append(event)
            yield event

    chunks = LLMInputOutputAdapter.prepare_output_stream("writer", {"body": events()})
    next(chunks)
    count = len(seen)
    chunks.close()
    assert len(seen) == count < len(MOCK_STREAMING_RESPONSE_WRITER)


def test_trailer_error_keeps_completed_result() -> None:
    def events():
        yield from MOCK_STREAMING_RESPONSE_WRITER
        raise OSError("socket closed after completion")

    chunks = LLMInputOutputAdapter.prepare_output_stream("writer", {"body": events()})
    assert "".join(chunk.text for chunk in chunks) == "Hello."
