# type:ignore

"""Test chat model integration."""

import json
import os
from contextlib import nullcontext
from typing import Any, Callable, Dict, List, Literal, Type, cast
from unittest import mock
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableBinding
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from langchain_aws import ChatBedrock
from langchain_aws.chat_models.bedrock import (
    ChatPromptAdapter,
    _convert_one_message_to_text_openai,
    _convert_one_message_to_text_qwen,
    _format_anthropic_messages,
    _merge_messages,
    convert_messages_to_prompt_anthropic,
    convert_messages_to_prompt_qwen,
)
from langchain_aws.function_calling import convert_to_anthropic_tool


def test_profile() -> None:
    model = ChatBedrock(
        model_id="anthropic.claude-sonnet-4-6",
        region_name="us-west-2",
    )
    assert model.profile
    assert model.profile["reasoning_output"]

    model = ChatBedrock(model_id="foo")
    assert model.profile == {}


@pytest.mark.parametrize("beta_use_converse_api", [False, True])
def test_profile_omits_mid_conversation_support(beta_use_converse_api: bool) -> None:
    """Neither InvokeModel nor Converse can send a system message in place."""
    model = ChatBedrock(
        model_id="global.anthropic.claude-sonnet-5-5",
        region_name="us-west-2",
        beta_use_converse_api=beta_use_converse_api,
    )
    assert model.profile
    assert "mid_conversation_system_messages" not in model.profile
    assert "mid_conversation_tools" not in model.profile


def test_explicit_profile_keeps_mid_conversation_support() -> None:
    profile = {
        "mid_conversation_system_messages": True,
        "mid_conversation_tools": True,
    }
    model = ChatBedrock(
        model_id="global.anthropic.claude-sonnet-5-5",
        region_name="us-west-2",
        profile=profile,
    )
    assert model.profile == profile


def test_model_property_returns_model_id() -> None:
    model_id = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    from_alias = ChatBedrock(model=model_id, region_name="us-west-2")
    assert from_alias.model == from_alias.model_id == model_id

    from_field = ChatBedrock(model_id=model_id, region_name="us-west-2")  # type: ignore[call-arg]
    assert from_field.model == from_field.model_id == model_id


def test_model_property_tracks_model_id() -> None:
    model_id = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    llm = ChatBedrock(model=model_id, region_name="us-west-2")
    llm.model_id = "foo.bar"
    assert llm.model == "foo.bar"


def test_model_property_not_serialized() -> None:
    model_id = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    llm = ChatBedrock(model=model_id, region_name="us-west-2")
    serialized = llm.model_dump(by_alias=True)
    # `model` is the existing alias of the `model_id` field, and the property
    # adds no additional serialized field.
    expected_keys = {
        field.alias or name
        for name, field in ChatBedrock.model_fields.items()
        if not field.exclude
    }
    assert set(serialized) == expected_keys
    assert serialized["model"] == model_id


def test__merge_messages() -> None:
    messages = [
        SystemMessage("foo"),  # type: ignore[misc]
        SystemMessage("barfoo"),  # type: ignore[misc]
        HumanMessage("bar"),  # type: ignore[misc]
        AIMessage(  # type: ignore[misc]
            [
                {"text": "baz", "type": "text"},
                {
                    "tool_input": {"a": "b"},
                    "type": "tool_use",
                    "id": "1",
                    "text": None,
                    "name": "buz",
                },
                {"text": "baz", "type": "text"},
                {
                    "tool_input": {"a": "c"},
                    "type": "tool_use",
                    "id": "2",
                    "text": None,
                    "name": "blah",
                },
            ]
        ),
        ToolMessage("buz output", tool_call_id="1"),  # type: ignore[misc]
        ToolMessage("blah output", tool_call_id="2"),  # type: ignore[misc]
        HumanMessage("next thing"),  # type: ignore[misc]
    ]
    expected = [
        SystemMessage(
            [{"type": "text", "text": "foo"}, {"type": "text", "text": "barfoo"}]
        ),  # type: ignore[misc]
        HumanMessage("bar"),  # type: ignore[misc]
        AIMessage(  # type: ignore[misc]
            [
                {"text": "baz", "type": "text"},
                {
                    "tool_input": {"a": "b"},
                    "type": "tool_use",
                    "id": "1",
                    "text": None,
                    "name": "buz",
                },
                {"text": "baz", "type": "text"},
                {
                    "tool_input": {"a": "c"},
                    "type": "tool_use",
                    "id": "2",
                    "text": None,
                    "name": "blah",
                },
            ]
        ),
        HumanMessage(  # type: ignore[misc]
            [
                {"type": "tool_result", "content": "buz output", "tool_use_id": "1"},
                {"type": "tool_result", "content": "blah output", "tool_use_id": "2"},
                {"type": "text", "text": "next thing"},
            ]
        ),
    ]
    actual = _merge_messages(messages)
    assert expected == actual


def test__merge_messages_mutation() -> None:
    original_messages = [
        HumanMessage([{"type": "text", "text": "bar"}]),  # type: ignore[misc]
        HumanMessage("next thing"),  # type: ignore[misc]
    ]
    messages = [
        HumanMessage([{"type": "text", "text": "bar"}]),  # type: ignore[misc]
        HumanMessage("next thing"),  # type: ignore[misc]
    ]
    expected = [
        HumanMessage(  # type: ignore[misc]
            [{"type": "text", "text": "bar"}, {"type": "text", "text": "next thing"}]
        ),
    ]
    actual = _merge_messages(messages)
    assert expected == actual
    assert messages == original_messages


def test__format_anthropic_messages_with_tool_calls() -> None:
    system = SystemMessage("fuzz")  # type: ignore[misc]
    human = HumanMessage("foo")  # type: ignore[misc]
    ai = AIMessage(  # type: ignore[misc]
        "",
        tool_calls=[{"name": "bar", "id": "1", "args": {"baz": "buzz"}}],
    )
    tool = ToolMessage(  # type: ignore[misc]
        "blurb",
        tool_call_id="1",
    )
    human_2 = HumanMessage("try again.")
    messages = [system, human, ai, tool, human_2]
    expected = (
        "fuzz",
        [
            {"role": "user", "content": "foo"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "name": "bar",
                        "id": "1",
                        "input": {"baz": "buzz"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "content": "blurb", "tool_use_id": "1"},
                    {"type": "text", "text": "try again."},
                ],
            },
        ],
    )
    actual = _format_anthropic_messages(messages)
    assert expected == actual


def test__format_anthropic_messages_strips_streaming_fields_on_invalid_tool() -> None:
    """Regression for langchain-ai/langchain#31208."""
    ai = AIMessage(
        content=[
            {
                "type": "tool_use",
                "id": "toolu_bad",
                "name": "web_search",
                "input": {},
                "index": 2,
                "partial_json": '{"bad": json}',
            },
        ],
        tool_calls=[],
        invalid_tool_calls=[
            {
                "type": "invalid_tool_call",
                "id": "toolu_bad",
                "name": "web_search",
                "args": '{"bad": json}',
                "error": "JSONDecodeError",
            }
        ],
    )
    _, formatted = _format_anthropic_messages([HumanMessage("go"), ai])
    tool_use_block = next(
        b for b in formatted[1]["content"] if b.get("type") == "tool_use"
    )
    assert "index" not in tool_use_block
    assert "partial_json" not in tool_use_block
    assert tool_use_block == {
        "type": "tool_use",
        "id": "toolu_bad",
        "name": "web_search",
        "input": {},
    }


def test__format_anthropic_messages_signature_only_thinking_block() -> None:
    ai = AIMessage(
        content=[
            {
                "type": "thinking",
                "signature": "sig-abc",
                "index": 0,
            },
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "get_weather",
                "input": {"location": "SF"},
                "index": 1,
            },
        ],
        tool_calls=[
            {"name": "get_weather", "id": "toolu_1", "args": {"location": "SF"}}
        ],
    )
    _, formatted = _format_anthropic_messages([HumanMessage("go"), ai])
    thinking_block = next(
        b for b in formatted[1]["content"] if b.get("type") == "thinking"
    )
    assert thinking_block == {
        "type": "thinking",
        "signature": "sig-abc",
        "thinking": "",
    }

    ai_with_text = AIMessage(
        content=[
            {
                "type": "thinking",
                "thinking": "step by step...",
                "signature": "sig-def",
                "index": 0,
            },
            {"type": "text", "text": "Answer."},
        ]
    )
    _, formatted = _format_anthropic_messages([HumanMessage("go"), ai_with_text])
    thinking_block = next(
        b for b in formatted[1]["content"] if b.get("type") == "thinking"
    )
    assert thinking_block == {
        "type": "thinking",
        "thinking": "step by step...",
        "signature": "sig-def",
    }

    ai_redacted = AIMessage(
        content=[
            {"type": "redacted_thinking", "data": "opaque", "index": 0},
            {"type": "text", "text": "Answer."},
        ]
    )
    _, formatted = _format_anthropic_messages([HumanMessage("go"), ai_redacted])
    redacted_block = next(
        b for b in formatted[1]["content"] if b.get("type") == "redacted_thinking"
    )
    assert redacted_block == {"type": "redacted_thinking", "data": "opaque"}


def test__format_anthropic_messages_with_str_content_and_tool_calls() -> None:
    system = SystemMessage("fuzz")  # type: ignore[misc]
    human = HumanMessage("foo")  # type: ignore[misc]
    # If content and tool_calls are specified and content is a string, then both are
    # included with content first.
    ai = AIMessage(  # type: ignore[misc]
        "thought",
        tool_calls=[{"name": "bar", "id": "1", "args": {"baz": "buzz"}}],
    )
    tool = ToolMessage("blurb", tool_call_id="1")  # type: ignore[misc]
    messages = [system, human, ai, tool]
    expected = (
        "fuzz",
        [
            {"role": "user", "content": "foo"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "thought"},
                    {
                        "type": "tool_use",
                        "name": "bar",
                        "id": "1",
                        "input": {"baz": "buzz"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "content": "blurb", "tool_use_id": "1"}
                ],
            },
        ],
    )
    actual = _format_anthropic_messages(messages)
    assert expected == actual


def test__format_anthropic_messages_with_list_content_and_tool_calls() -> None:
    system = SystemMessage("fuzz")  # type: ignore[misc]
    human = HumanMessage("foo")  # type: ignore[misc]
    # If content and tool_calls are specified and content is a list, both are
    # included
    ai = AIMessage(  # type: ignore[misc]
        [{"type": "text", "text": "thought"}],
        tool_calls=[{"name": "bar", "id": "1", "args": {"baz": "buzz"}}],
    )
    tool = ToolMessage(  # type: ignore[misc]
        "blurb",
        tool_call_id="1",
    )
    messages = [system, human, ai, tool]
    expected = (
        "fuzz",
        [
            {"role": "user", "content": "foo"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "thought"},
                    {
                        "type": "tool_use",
                        "name": "bar",
                        "id": "1",
                        "input": {"baz": "buzz"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "content": "blurb", "tool_use_id": "1"}
                ],
            },
        ],
    )
    actual = _format_anthropic_messages(messages)
    assert expected == actual


def test__format_anthropic_messages_with_tool_use_blocks_and_tool_calls() -> None:
    """Show that tool_calls are preferred to tool_use blocks when both have same id."""
    system = SystemMessage("fuzz")  # type: ignore[misc]
    human = HumanMessage("foo")  # type: ignore[misc]
    # NOTE: tool_use block in contents and tool_calls have different arguments.
    ai = AIMessage(  # type: ignore[misc]
        [
            {"type": "text", "text": "thought"},
            {
                "type": "tool_use",
                "name": "bar",
                "id": "1",
                "input": {"baz": "NOT_BUZZ"},
            },
        ],
        tool_calls=[{"name": "bar", "id": "1", "args": {"baz": "BUZZ"}}],
    )
    tool = ToolMessage("blurb", tool_call_id="1")  # type: ignore[misc]
    messages = [system, human, ai, tool]
    expected = (
        "fuzz",
        [
            {"role": "user", "content": "foo"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "thought"},
                    {
                        "type": "tool_use",
                        "name": "bar",
                        "id": "1",
                        "input": {"baz": "BUZZ"},  # tool_calls value preferred.
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "content": "blurb", "tool_use_id": "1"}
                ],
            },
        ],
    )
    actual = _format_anthropic_messages(messages)
    assert expected == actual


def test__format_anthropic_messages_with_cache_control() -> None:
    system = SystemMessage(
        [
            {
                "type": "text",
                "text": "fuzz",
                "cache_control": {"type": "ephemeral"},
            },
            "bar",
        ],
    )
    human = HumanMessage(
        [
            {
                "type": "text",
                "text": "foo",
                "cache_control": {"type": "ephemeral"},
            },
        ],
    )
    messages = [system, human]
    expected = (
        [
            {
                "type": "text",
                "text": "fuzz",
                "cache_control": {"type": "ephemeral"},
            },
            {"type": "text", "text": "bar"},
        ],
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "foo",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
        ],
    )

    actual = _format_anthropic_messages(messages)
    assert expected == actual


def test__format_anthropic_messages_system_message_list_content() -> None:
    """Test that system messages with list content return as list of content blocks"""
    system = SystemMessage(
        [
            {"type": "text", "text": "You are a helpful assistant."},
            {"type": "text", "text": "Additional instructions here."},
        ],
    )
    human = HumanMessage("Hello!")
    messages = [system, human]
    expected = (
        [
            {"type": "text", "text": "You are a helpful assistant."},
            {"type": "text", "text": "Additional instructions here."},
        ],
        [
            {"role": "user", "content": "Hello!"},
        ],
    )

    actual = _format_anthropic_messages(messages)
    assert expected == actual


def test__format_anthropic_multiple_system_messages() -> None:
    """Test that multiple system messages can be passed, and that none of them are required to be at position 0."""  # noqa: E501
    system1 = SystemMessage("foo")  # type: ignore[misc]
    system2 = SystemMessage("bar")  # type: ignore[misc]
    human = HumanMessage("Hello!")
    messages = [human, system1, system2]
    expected_system = [{"text": "foo", "type": "text"}, {"text": "bar", "type": "text"}]
    expected_messages = [{"role": "user", "content": "Hello!"}]

    actual_system, actual_messages = _format_anthropic_messages(messages)
    assert expected_system == actual_system
    assert expected_messages == actual_messages


def test__format_anthropic_nonconsecutive_system_messages() -> None:
    """Test that we fail when non-consecutive system messages are passed."""
    system1 = SystemMessage("foo")  # type: ignore[misc]
    system2 = SystemMessage("bar")  # type: ignore[misc]
    human = HumanMessage("Hello!")
    messages = [system1, human, system2]

    with pytest.raises(
        ValueError, match="Received multiple non-consecutive system messages."
    ):
        _format_anthropic_messages(messages)


@pytest.fixture()
def pydantic() -> Type[BaseModel]:
    class dummy_function(BaseModel):
        """dummy function"""

        arg1: int = Field(..., description="foo")
        arg2: Literal["bar", "baz"] = Field(..., description="one of 'bar', 'baz'")

    return dummy_function


@pytest.fixture()
def function() -> Callable:
    def dummy_function(arg1: int, arg2: Literal["bar", "baz"]) -> None:
        """dummy function

        Args:
            arg1: foo
            arg2: one of 'bar', 'baz'
        """
        pass

    return dummy_function


@pytest.fixture()
def dummy_tool() -> BaseTool:
    class Schema(BaseModel):
        arg1: int = Field(..., description="foo")
        arg2: Literal["bar", "baz"] = Field(..., description="one of 'bar', 'baz'")

    class DummyFunction(BaseTool):
        args_schema: Type[BaseModel] = Schema
        name: str = "dummy_function"
        description: str = "dummy function"

        def _run(self, *args: Any, **kwargs: Any) -> Any:
            pass

    return DummyFunction()


@pytest.fixture()
def json_schema() -> Dict:
    return {
        "title": "dummy_function",
        "description": "dummy function",
        "type": "object",
        "properties": {
            "arg1": {"description": "foo", "type": "integer"},
            "arg2": {
                "description": "one of 'bar', 'baz'",
                "enum": ["bar", "baz"],
                "type": "string",
            },
        },
        "required": ["arg1", "arg2"],
    }


@pytest.fixture()
def openai_function() -> Dict:
    return {
        "name": "dummy_function",
        "description": "dummy function",
        "parameters": {
            "type": "object",
            "properties": {
                "arg1": {"description": "foo", "type": "integer"},
                "arg2": {
                    "description": "one of 'bar', 'baz'",
                    "enum": ["bar", "baz"],
                    "type": "string",
                },
            },
            "required": ["arg1", "arg2"],
        },
    }


@pytest.fixture()
def tool_with_empty_description() -> Dict:
    return {
        "name": "dummy_function",
        "parameters": {
            "type": "object",
            "properties": {
                "arg1": {"description": "foo", "type": "integer"},
                "arg2": {
                    "description": "one of 'bar', 'baz'",
                    "enum": ["bar", "baz"],
                    "type": "string",
                },
            },
            "required": ["arg1", "arg2"],
        },
    }


def test_convert_to_anthropic_tool(
    pydantic: Type[BaseModel],
    function: Callable,
    dummy_tool: BaseTool,
    json_schema: Dict,
    openai_function: Dict,
    tool_with_empty_description: Dict,
) -> None:
    expected = {
        "name": "dummy_function",
        "description": "dummy function",
        "input_schema": {
            "type": "object",
            "properties": {
                "arg1": {"description": "foo", "type": "integer"},
                "arg2": {
                    "description": "one of 'bar', 'baz'",
                    "enum": ["bar", "baz"],
                    "type": "string",
                },
            },
            "required": ["arg1", "arg2"],
        },
    }

    for fn in (pydantic, function, dummy_tool, json_schema, expected, openai_function):
        actual = convert_to_anthropic_tool(fn)  # type: ignore[arg-type]
        assert actual == expected

    expected["description"] = expected["name"]
    actual = convert_to_anthropic_tool(tool_with_empty_description)
    assert actual == expected


class GetWeather(BaseModel):
    """Get the current weather in a given location"""

    location: str = Field(..., description="The city and state, e.g. San Francisco, CA")


def test_anthropic_bind_tools_tool_choice() -> None:
    chat_model = ChatBedrock(
        model_id="anthropic.claude-opus-4-1-20250805-v1:0", region_name="us-west-2"
    )  # type: ignore[call-arg]
    chat_model_with_tools = chat_model.bind_tools(
        [GetWeather], tool_choice={"type": "tool", "name": "GetWeather"}
    )
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "type": "tool",
        "name": "GetWeather",
    }
    chat_model_with_tools = chat_model.bind_tools(
        [GetWeather], tool_choice="GetWeather"
    )
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "type": "tool",
        "name": "GetWeather",
    }
    chat_model_with_tools = chat_model.bind_tools([GetWeather], tool_choice="auto")
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "type": "auto"
    }
    chat_model_with_tools = chat_model.bind_tools([GetWeather], tool_choice="any")
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "type": "any"
    }


@pytest.mark.parametrize(
    "model_id",
    [
        "anthropic.claude-sonnet-4-20250514-v1:0",
        "anthropic.claude-sonnet-4-5-20250929-v1:0",
        "anthropic.claude-haiku-4-5-20251001-v1:0",
    ],
)
@pytest.mark.parametrize(
    "tool_choice",
    [
        True,
        "any",
        "GetWeather",
        {"type": "tool", "name": "GetWeather"},
    ],
)
@mock.patch("langchain_aws.chat_models.bedrock.create_aws_client")
def test_claude_thinking_forced_tool_raises(
    mock_create_aws_client, model_id, tool_choice
) -> None:
    mock_create_aws_client.return_value = MagicMock()
    chat = ChatBedrock(
        model_id=model_id,
        region_name="us-west-2",
        model_kwargs={
            "thinking": {"type": "enabled", "budget_tokens": 2048},
        },
    )
    with pytest.raises(ValueError, match="does not support forced tool use"):
        chat.bind_tools([GetWeather], tool_choice=tool_choice)


@pytest.mark.parametrize(
    "model_id",
    [
        "global.anthropic.claude-opus-4-8",
        "us.anthropic.claude-sonnet-5",
        "global.anthropic.claude-fable-5",
    ],
)
@pytest.mark.parametrize(
    "tool_choice",
    [
        "any",
        "GetWeather",
        {"type": "tool", "name": "GetWeather"},
    ],
)
@mock.patch("langchain_aws.chat_models.bedrock.create_aws_client")
def test_claude_5_thinking_forced_tool_allowed(
    mock_create_aws_client, model_id, tool_choice
) -> None:
    mock_create_aws_client.return_value = MagicMock()
    chat = ChatBedrock(
        model=model_id,
        region="us-west-2",
        model_kwargs={
            "thinking": {"type": "adaptive"},
        },
    )
    chat_with_tools = chat.bind_tools([GetWeather], tool_choice=tool_choice)
    assert "tool_choice" in cast(RunnableBinding, chat_with_tools).kwargs


@mock.patch("langchain_aws.chat_models.bedrock.create_aws_client")
def test_claude_thinking_tool_choice_auto_ok(mock_create_aws_client) -> None:
    mock_create_aws_client.return_value = MagicMock()
    chat = ChatBedrock(
        model_id="anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        model_kwargs={
            "thinking": {"type": "enabled", "budget_tokens": 2048},
        },
    )
    chat_with_tools = chat.bind_tools([GetWeather], tool_choice="auto")
    assert cast(RunnableBinding, chat_with_tools).kwargs["tool_choice"] == {
        "type": "auto"
    }


@mock.patch("langchain_aws.chat_models.bedrock.create_aws_client")
def test_claude_thinking_with_structured_output_ok(mock_create_aws_client) -> None:
    """Test with_structured_output with thinking mode omits forced tool choice."""
    from pydantic import BaseModel

    class WeatherResponse(BaseModel):
        temperature: int
        condition: str

    mock_client = MagicMock()
    mock_create_aws_client.return_value = mock_client

    chat = ChatBedrock(
        model_id="anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        model_kwargs={
            "thinking": {"type": "enabled", "budget_tokens": 2048},
        },
    )

    structured_llm = chat.with_structured_output(WeatherResponse)
    assert structured_llm is not None


@pytest.mark.parametrize(
    "model_id",
    [
        "anthropic.claude-sonnet-4-20250514-v1:0",
        "anthropic.claude-sonnet-4-5-20250929-v1:0",
        "anthropic.claude-haiku-4-5-20251001-v1:0",
    ],
)
@mock.patch("langchain_aws.chat_models.bedrock.create_aws_client")
def test_claude_models_no_thinking_forced_tool_ok(
    mock_create_aws_client, model_id
) -> None:
    mock_create_aws_client.return_value = MagicMock()
    chat = ChatBedrock(
        model_id=model_id,
        region_name="us-west-2",
    )
    chat_with_tools = chat.bind_tools([GetWeather], tool_choice="any")
    assert cast(RunnableBinding, chat_with_tools).kwargs["tool_choice"] == {
        "type": "any"
    }


@mock.patch("langchain_aws.chat_models.bedrock.create_aws_client")
def test_other_anthropic_model_thinking_forced_tool_ok(mock_create_aws_client) -> None:
    mock_create_aws_client.return_value = MagicMock()
    chat = ChatBedrock(
        model_id="anthropic.claude-3-5-sonnet-20241022-v2:0",
        region_name="us-west-2",
        model_kwargs={
            "thinking": {"type": "enabled", "budget_tokens": 2048},
        },
    )
    chat_with_tools = chat.bind_tools([GetWeather], tool_choice="any")
    assert cast(RunnableBinding, chat_with_tools).kwargs["tool_choice"] == {
        "type": "any"
    }


def test_bind_tools_strict_warns_without_converse_api() -> None:
    chat_model = ChatBedrock(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", region="us-west-2"
    )  # type: ignore[call-arg]
    with pytest.warns(UserWarning, match="only supported when using the Converse API"):
        chat_model.bind_tools([GetWeather], strict=True)


@mock.patch("langchain_aws.chat_models.bedrock.create_aws_client")
def test_bind_tools_strict_passed_to_converse_api(
    mock_create_aws_client: Any,
) -> None:
    mock_create_aws_client.return_value = MagicMock()
    chat_model = ChatBedrock(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region="us-west-2",
        beta_use_converse_api=True,
    )
    chat_model_with_tools = chat_model.bind_tools([GetWeather], strict=True)

    bound_kwargs = cast(RunnableBinding, chat_model_with_tools).kwargs
    func = bound_kwargs["tools"][0]["function"]
    assert func["strict"] is True


@pytest.mark.parametrize(
    "model_id,forced",
    [
        ("us.anthropic.claude-fable-5-1", False),
        ("global.anthropic.claude-opus-5-5", False),
        ("global.anthropic.claude-opus-5", True),
    ],
)
@mock.patch("langchain_aws.chat_models.bedrock.create_aws_client")
def test_with_structured_output_no_forced_tool_choice(
    mock_create_aws_client: Any, model_id: str, forced: bool
) -> None:
    """Models that reject forced tool use get no tool_choice in structured output."""
    mock_create_aws_client.return_value = MagicMock()
    chat_model = ChatBedrock(model=model_id, region="us-west-2")
    structured = chat_model.with_structured_output(GetWeather)
    bound_kwargs = cast(RunnableBinding, structured.first).kwargs  # type: ignore[attr-defined]
    assert ("tool_choice" in bound_kwargs) is forced


def test_with_structured_output_strict_warns_without_converse_api() -> None:
    chat_model = ChatBedrock(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", region="us-west-2"
    )  # type: ignore[call-arg]
    with pytest.warns(UserWarning, match="only supported when using the Converse API"):
        chat_model.with_structured_output(GetWeather, strict=True)


@mock.patch("langchain_aws.chat_models.bedrock.create_aws_client")
def test_with_structured_output_strict_passed_to_converse_api(
    mock_create_aws_client: Any,
) -> None:
    mock_create_aws_client.return_value = MagicMock()
    chat_model = ChatBedrock(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region="us-west-2",
        beta_use_converse_api=True,
    )
    structured = chat_model.with_structured_output(GetWeather, strict=True)
    llm = structured.first  # type: ignore[attr-defined]
    bound_kwargs = cast(RunnableBinding, llm).kwargs
    func = bound_kwargs["tools"][0]["function"]
    assert func["strict"] is True


def test_with_structured_output_repairs_stringified_list_field() -> None:
    """A List[Model] field emitted as a JSON string parses successfully (#1221).

    Claude models on Bedrock intermittently re-serialize a declared array
    field as a JSON string containing the correct value. The structured
    output chain repairs the encoding before validation.
    """
    from typing import List
    from unittest.mock import patch

    from langchain_core.outputs import ChatGeneration, ChatResult

    class Entry(BaseModel):
        label: str
        values: List[int] = Field(default_factory=list)

    class Output(BaseModel):
        items: List[Entry]

    stringified = '[{"label": "Onboarding", "values": [1001, 1002]}]'
    message = AIMessage(
        "",
        tool_calls=[
            {
                "name": "Output",
                "args": {"items": stringified},
                "id": "toolu_bdrk_01X",
                "type": "tool_call",
            }
        ],
    )
    result = ChatResult(generations=[ChatGeneration(message=message)])

    model = ChatBedrock(
        model_id="us.anthropic.claude-sonnet-5", region_name="us-east-1"
    )  # type: ignore[call-arg]
    structured = model.with_structured_output(
        Output, include_raw=True, tool_choice="any"
    )
    with patch.object(ChatBedrock, "_generate", return_value=result):
        out = cast(dict, structured.invoke("group the items"))

    assert out["parsing_error"] is None
    assert out["parsed"] == Output(
        items=[Entry(label="Onboarding", values=[1001, 1002])]
    )


def test_with_structured_output_streaming_yields_multiple_chunks() -> None:
    """Structured-output streaming must not collapse to a single chunk."""
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    class Answer(BaseModel):
        answer: str
        justification: str

    args_json = '{"answer": "Neither", "justification": "Both weigh one pound."}'
    split = args_json.index("one pound")
    chunks = [
        ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "Answer",
                        "args": args_json[:split],
                        "id": "toolu_bdrk_01X",
                        "index": 0,
                        "type": "tool_call_chunk",
                    }
                ],
            )
        ),
        ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": None,
                        "args": args_json[split:],
                        "id": None,
                        "index": 0,
                        "type": "tool_call_chunk",
                    }
                ],
            )
        ),
    ]

    model = ChatBedrock(
        model_id="us.anthropic.claude-sonnet-5",
        region_name="us-east-1",
        streaming=True,
    )  # type: ignore[call-arg]
    structured = model.with_structured_output(Answer, tool_choice="any")
    with patch.object(ChatBedrock, "_stream", return_value=iter(chunks)):
        results = list(structured.stream("bricks or feathers?"))

    assert len(results) > 1
    assert results[-1] == Answer(
        answer="Neither", justification="Both weigh one pound."
    )


@mock.patch("langchain_aws.llms.bedrock.create_aws_client")
def test_structured_output_json_schema_via_converse_passthrough(
    mock_create_aws_client: Any,
) -> None:
    class Entry(BaseModel):
        label: str

    class Output(BaseModel):
        items: List[Entry]

    client = MagicMock()
    client.converse.return_value = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": '{"items": [{"label": "a"}]}'}],
            }
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        "metrics": {"latencyMs": 1},
        "ResponseMetadata": {"RequestId": "r"},
    }
    mock_create_aws_client.return_value = client

    llm = ChatBedrock(
        model="anthropic.claude-sonnet-5",
        region="us-west-2",
        beta_use_converse_api=True,
    )
    result = llm.with_structured_output(Output, method="json_schema").invoke("hi")

    assert result == Output(items=[Entry(label="a")])
    sent = client.converse.call_args.kwargs
    assert "outputConfig" in sent
    assert "toolConfig" not in sent


@mock.patch("langchain_aws.llms.bedrock.create_aws_client")
def test_structured_output_json_schema_strict_warns(
    mock_create_aws_client: Any,
) -> None:
    mock_create_aws_client.return_value = MagicMock()
    llm = ChatBedrock(
        model="anthropic.claude-sonnet-5",
        region="us-west-2",
        beta_use_converse_api=True,
    )
    with pytest.warns(UserWarning, match="only applies to method='function_calling'"):
        llm.with_structured_output(GetWeather, method="json_schema", strict=True)


def test_standard_tracing_params() -> None:
    llm = ChatBedrock(model_id="foo", region_name="us-west-2")  # type: ignore[call-arg]
    expected = {
        "ls_provider": "amazon_bedrock",
        "ls_model_type": "chat",
        "ls_model_name": "foo",
    }
    assert llm._get_ls_params() == expected

    # Test initialization with `model` alias
    llm = ChatBedrock(model="foo", region_name="us-west-2")
    assert llm._get_ls_params() == expected

    llm = ChatBedrock(
        model_id="foo", model_kwargs={"temperature": 0.1}, region_name="us-west-2"
    )  # type: ignore[call-arg]
    ls_params = llm._get_ls_params()
    assert ls_params == {
        "ls_provider": "amazon_bedrock",
        "ls_model_type": "chat",
        "ls_model_name": "foo",
        "ls_temperature": 0.1,
    }

    llm = ChatBedrock(model_id="foo", temperature=0, region_name="us-west-2")  # type: ignore[call-arg]
    assert llm._get_ls_params() == {**expected, "ls_temperature": 0}

    llm = ChatBedrock(model_id="foo", temperature=None, region_name="us-west-2")  # type: ignore[call-arg]
    assert llm._get_ls_params() == expected

    llm = ChatBedrock(model_id="foo", temperature=0.1, region_name="us-west-2")  # type: ignore[call-arg]
    assert llm._get_ls_params(temperature=0) == {**expected, "ls_temperature": 0}
    assert llm._get_ls_params(temperature=None) == expected


def test_invocation_params_includes_model() -> None:
    llm = ChatBedrock(model="us.anthropic.claude-sonnet-5", region="us-west-2")
    assert llm._get_invocation_params()["model"] == "us.anthropic.claude-sonnet-5"


def test_invocation_params_model_prefers_base_model_id() -> None:
    llm = ChatBedrock(
        model=(
            "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/abc"
        ),
        base_model="us.anthropic.claude-sonnet-5",
        provider="anthropic",
        region="us-west-2",
    )
    assert llm._get_invocation_params()["model"] == "us.anthropic.claude-sonnet-5"


def test_beta_use_converse_api() -> None:
    llm = ChatBedrock(model_id="amazon.nova.foo", region_name="us-west-2")  # type: ignore[call-arg]
    assert llm.beta_use_converse_api

    llm = ChatBedrock(
        model="foobar", base_model="amazon.nova.foo", region_name="us-west-2"
    )  # type: ignore[call-arg]
    assert llm.beta_use_converse_api

    llm = ChatBedrock(
        model="arn:aws:bedrock:::application-inference-profile/my-profile",
        base_model="claude.foo",
        region_name="us-west-2",
    )  # type: ignore[call-arg]
    assert not llm.beta_use_converse_api

    llm = ChatBedrock(
        model="nova.foo", region_name="us-west-2", beta_use_converse_api=False
    )
    assert not llm.beta_use_converse_api

    llm = ChatBedrock(
        model="foobar",
        base_model="nova.foo",
        region_name="us-west-2",
        beta_use_converse_api=False,
    )
    assert not llm.beta_use_converse_api

    llm = ChatBedrock(model="foo", region_name="us-west-2", beta_use_converse_api=True)
    assert llm.beta_use_converse_api

    llm = ChatBedrock(model="foo", region_name="us-west-2", beta_use_converse_api=False)
    assert not llm.beta_use_converse_api


@mock.patch("langchain_aws.chat_models.bedrock.create_aws_client")
def test_beta_use_converse_api_with_inference_profile(mock_create_aws_client):
    mock_bedrock_client = mock.MagicMock()
    mock_bedrock_client.get_inference_profile.return_value = {
        "models": [
            {
                "modelArn": "arn:aws:bedrock:us-west-2::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0"  # noqa: E501
            }
        ]
    }
    mock_create_aws_client.return_value = mock_bedrock_client

    aip_model_id = "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/my-profile"  # noqa: E501
    chat = ChatBedrock(
        model_id=aip_model_id,
        region_name="us-west-2",
        bedrock_client=mock_bedrock_client,
    )  # type: ignore[call-arg]

    mock_bedrock_client.get_inference_profile.assert_called_with(
        inferenceProfileIdentifier=aip_model_id
    )

    assert chat.beta_use_converse_api is False


@mock.patch("langchain_aws.chat_models.bedrock.create_aws_client")
def test_beta_use_converse_api_with_inference_profile_as_nova_model(
    mock_create_aws_client,
):
    mock_bedrock_client = mock.MagicMock()
    mock_bedrock_client.get_inference_profile.return_value = {
        "models": [
            {
                "modelArn": "arn:aws:bedrock:us-west-2::foundation-model/amazon.nova-micro-v1:0"  # noqa: E501
            }
        ]
    }
    mock_create_aws_client.return_value = mock_bedrock_client

    aip_model_id = "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/my-profile"  # noqa: E501
    chat = ChatBedrock(
        model_id=aip_model_id,
        region_name="us-west-2",
        bedrock_client=mock_bedrock_client,
    )  # type: ignore[call-arg]

    mock_bedrock_client.get_inference_profile.assert_called_with(
        inferenceProfileIdentifier=aip_model_id
    )

    assert chat.beta_use_converse_api is True


@mock.patch("langchain_aws.chat_models.bedrock.create_aws_client")
def test_profile_with_application_inference_profile(mock_create_aws_client):
    """Test _set_model_profile resolves profile correctly for AIP ARNs."""
    mock_bedrock_client = mock.MagicMock()
    mock_bedrock_client.get_inference_profile.return_value = {
        "models": [
            {
                "modelArn": (
                    "arn:aws:bedrock:us-west-2::foundation-model/"
                    "anthropic.claude-sonnet-4-5-20250929-v1:0"
                )
            }
        ]
    }
    mock_create_aws_client.return_value = mock_bedrock_client

    aip_model_id = "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/my-profile"  # noqa: E501
    chat = ChatBedrock(
        model=aip_model_id,
        region="us-west-2",
        bedrock_client=mock_bedrock_client,
    )  # type: ignore[call-arg]

    # Profile should be resolved from the base model, not the ARN
    assert chat.profile
    assert chat.profile["reasoning_output"]


@pytest.mark.parametrize(
    "model_id, provider, expected_provider, expectation, region_name",
    [
        (
            "amer.amazon.nova-pro-v1:0",
            None,
            "amazon",
            nullcontext(),
            "us-west-2",
        ),
        (
            "jp.anthropic.claude-sonnet-4-5-20250929-v1:0",
            None,
            "anthropic",
            nullcontext(),
            "ap-northeast-1",
        ),
        (
            "au.anthropic.claude-sonnet-4-5-20250929-v1:0",
            None,
            "anthropic",
            nullcontext(),
            "ap-southeast-2",
        ),
        (
            "ca.amazon.nova-lite-v1:0",
            None,
            "amazon",
            nullcontext(),
            "ca-central-1",
        ),
        (
            "in.anthropic.claude-opus-5",
            None,
            "anthropic",
            nullcontext(),
            "ap-south-1",
        ),
        (
            "global.anthropic.claude-sonnet-4-20250514-v1:0",
            None,
            "anthropic",
            nullcontext(),
            "us-west-2",
        ),
        (
            "eu.anthropic.claude-haiku-4-5-20251001-v1:0",
            None,
            "anthropic",
            nullcontext(),
            "eu-west-1",
        ),
        (
            "apac.anthropic.claude-3-5-sonnet-20240620-v1:0",
            None,
            "anthropic",
            nullcontext(),
            "ap-northeast-1",
        ),
        (
            "us-gov.anthropic.claude-3-5-sonnet-20240620-v1:0",
            None,
            "anthropic",
            nullcontext(),
            "us-gov-west-1",
        ),
        (
            "us.anthropic.claude-sonnet-4-20250514-v1:0",
            None,
            "anthropic",
            nullcontext(),
            "us-west-2",
        ),
        ("meta.llama3-1-405b-instruct-v1:0", None, "meta", nullcontext(), "us-west-2"),
        (
            "arn:aws:bedrock:us-east-1::custom-model/cohere.command-r-v1:0/MyCustomModel2",
            "cohere",
            "cohere",
            nullcontext(),
            "us-east-1",
        ),
        (
            "arn:aws:bedrock:us-east-1::custom-model/cohere.command-r-v1:0/MyCustomModel2",
            None,
            "cohere",
            pytest.raises(ValueError),
            "us-east-1",
        ),
    ],
)
def test__get_provider(
    model_id, provider, expected_provider, expectation, region_name
) -> None:
    llm = ChatBedrock(model_id=model_id, provider=provider, region_name=region_name)
    with expectation:
        assert llm._get_provider() == expected_provider


@mock.patch.dict(os.environ, {"AWS_REGION": "us-west-1"})
def test_chat_bedrock_different_regions() -> None:
    region = "ap-south-2"
    llm = ChatBedrock(
        model_id="anthropic.claude-3-sonnet-20240229-v1:0", region_name=region
    )
    assert llm.region_name == region


def test__format_anthropic_messages_with_thinking_blocks() -> None:
    """Test that thinking blocks are correctly formatted and preserved in messages."""
    system = SystemMessage("System instruction")  # type: ignore[misc]
    human = HumanMessage("What is the weather in NYC?")  # type: ignore[misc]
    ai = AIMessage(  # type: ignore[misc]
        "",
        additional_kwargs={
            "thinking": {
                "text": "I need to check the weather in NYC.",
                "signature": "SIG123",
            }
        },
        tool_calls=[{"name": "get_weather", "id": "1", "args": {"city": "nyc"}}],
    )
    tool = ToolMessage(  # type: ignore[misc]
        "It might be cloudy in nyc",
        tool_call_id="1",
    )

    messages = [system, human, ai, tool]
    expected_system, expected_messages = (
        "System instruction",
        [
            {"role": "user", "content": "What is the weather in NYC?"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "I need to check the weather in NYC.",
                        "signature": "SIG123",
                    },
                    {
                        "type": "tool_use",
                        "name": "get_weather",
                        "id": "1",
                        "input": {"city": "nyc"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "content": "It might be cloudy in nyc",
                        "tool_use_id": "1",
                    }
                ],
            },
        ],
    )

    actual_system, actual_messages = _format_anthropic_messages(messages)
    assert expected_system == actual_system
    assert expected_messages == actual_messages


def test__format_anthropic_messages_with_image_conversion_in_tool() -> None:
    """Test that ToolMessage with OpenAI-style image content is correctly
    converted to Anthropic format."""
    # Create a dummy base64 image string
    dummy_base64_image = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9aw"
        "AAAABJRU5ErkJggg=="
    )

    messages = [
        ToolMessage(  # type: ignore[misc]
            content=[
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{dummy_base64_image}"},
                }
            ],
            tool_call_id="test_tool_call_123",
        ),
        HumanMessage("What do you see in the image?"),  # type: ignore[misc]
    ]

    expected = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "test_tool_call_123",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": dummy_base64_image,
                            },
                        }
                    ],
                },
                {"type": "text", "text": "What do you see in the image?"},
            ],
        }
    ]

    _, actual = _format_anthropic_messages(messages)
    assert expected == actual


def test__format_anthropic_messages_strips_extra_fields_from_tool_result_text() -> None:
    """Test that extra fields are stripped from text content block inside
    tool_result content."""
    messages = [
        ToolMessage(  # type: ignore[misc]
            content=[
                {
                    "type": "text",
                    "text": "tool output",
                    "id": "lc_12345",
                }
            ],
            tool_call_id="test_tool_call_123",
        ),
        HumanMessage("What happened?"),  # type: ignore[misc]
    ]

    _, actual = _format_anthropic_messages(messages)
    tool_result = actual[0]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["tool_use_id"] == "test_tool_call_123"

    # The text block inside the tool_result should only have "type" and "text"
    text_block = tool_result["content"][0]
    assert text_block == {"type": "text", "text": "tool output"}
    assert "id" not in text_block


def test__format_anthropic_messages_converts_data_blocks_in_tool_result() -> None:
    """Test that standard image and file blocks inside tool_result content are
    converted to Anthropic image and document blocks."""
    messages = [
        ToolMessage(  # type: ignore[misc]
            content=[
                {
                    "type": "image",
                    "id": "lc_1",
                    "base64": "iVBORw0KGgo=",
                    "mime_type": "image/png",
                },
                {
                    "type": "file",
                    "id": "lc_2",
                    "base64": "JVBERi0xLjQK",
                    "mime_type": "application/pdf",
                },
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": "/9j/4AAQ",
                    },
                },
            ],
            tool_call_id="toolu_01",
        ),
    ]

    _, actual = _format_anthropic_messages(messages)
    assert actual[0]["content"][0]["content"] == [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "iVBORw0KGgo=",
            },
        },
        {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": "JVBERi0xLjQK",
            },
        },
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": "/9j/4AAQ",
            },
        },
    ]

    assert messages[0].content[0]["id"] == "lc_1"  # type: ignore[index]


def test__format_anthropic_messages_converts_file_block() -> None:
    """Test that a standard file block in a HumanMessage becomes a document."""
    messages = [
        HumanMessage(  # type: ignore[misc]
            content=[
                {"type": "text", "text": "Summarize this."},
                {
                    "type": "file",
                    "base64": "JVBERi0xLjQK",
                    "mime_type": "application/pdf",
                },
            ]
        ),
    ]

    _, actual = _format_anthropic_messages(messages)
    assert actual[0]["content"][1] == {
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": "JVBERi0xLjQK",
        },
    }


def test__format_anthropic_messages_file_block_requires_base64() -> None:
    messages = [
        HumanMessage(  # type: ignore[misc]
            content=[{"type": "file", "url": "https://example.com/report.pdf"}]
        ),
    ]
    with pytest.raises(ValueError, match="in-line base64"):
        _format_anthropic_messages(messages)


def test__convert_messages_to_prompt_anthropic_message_is_none() -> None:
    messages = None
    assert convert_messages_to_prompt_anthropic(messages) == ""


def test__convert_messages_to_prompt_anthropic_message_is_empty() -> None:
    messages = []
    assert convert_messages_to_prompt_anthropic(messages) == ""


def test__format_anthropic_messages_with_thinking_in_content_blocks() -> None:
    """Test that thinking blocks in content are correctly ordered (first) in
    messages."""
    system = SystemMessage("System instruction")  # type: ignore[misc]
    human = HumanMessage("What is the weather in NYC?")  # type: ignore[misc]

    # Create AIMessage with content list that has thinking block not at the start
    ai = AIMessage(  # type: ignore[misc]
        [
            {"type": "text", "text": "Let me check the weather."},
            {
                "type": "thinking",
                "thinking": "I should use the get_weather tool.",
                "signature": "SIG456",
            },
            {
                "type": "tool_use",
                "id": "tool1",
                "name": "get_weather",
                "input": {"city": "nyc"},
            },
        ],
    )
    tool = ToolMessage("It might be cloudy in nyc", tool_call_id="tool1")  # type: ignore[misc]

    messages = [system, human, ai, tool]
    expected_system, expected_messages = (
        "System instruction",
        [
            {"role": "user", "content": "What is the weather in NYC?"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "I should use the get_weather tool.",
                        "signature": "SIG456",
                    },
                    {"type": "text", "text": "Let me check the weather."},
                    {
                        "type": "tool_use",
                        "id": "tool1",
                        "name": "get_weather",
                        "input": {"city": "nyc"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "content": "It might be cloudy in nyc",
                        "tool_use_id": "tool1",
                    }
                ],
            },
        ],
    )

    actual_system, actual_messages = _format_anthropic_messages(messages)
    assert expected_system == actual_system

    # Verify thinking blocks are placed first in the content array
    assert actual_messages[1]["content"][0]["type"] == "thinking"
    assert expected_messages == actual_messages


def test__format_anthropic_messages_after_tool_use_no_thinking() -> None:
    """Test message formatting for assistant responses after tool use (which
    shouldn't have thinking)."""
    system = SystemMessage("System instruction")  # type: ignore[misc]
    human = HumanMessage("What is the weather in NYC?")  # type: ignore[misc]

    # First assistant turn with thinking and tool use
    assistant1 = AIMessage(  # type: ignore[misc]
        "",
        additional_kwargs={
            "thinking": {
                "text": "I need to check the weather in NYC.",
                "signature": "SIG123",
            }
        },
        tool_calls=[{"name": "get_weather", "id": "1", "args": {"city": "nyc"}}],
    )

    # Tool result from user
    tool_result = ToolMessage("It might be cloudy in nyc", tool_call_id="1")  # type: ignore[misc]

    # Final assistant response without thinking
    assistant2 = AIMessage("Based on the data, it's cloudy in NYC.")  # type: ignore[misc]

    messages = [system, human, assistant1, tool_result, assistant2]
    _, actual_messages = _format_anthropic_messages(messages)

    # Check that the final assistant message has no thinking blocks
    assert len(actual_messages) == 4  # system isn't included in the array
    assert actual_messages[3]["role"] == "assistant"

    # The content should be a list with a single text block
    assert isinstance(actual_messages[3]["content"], list)
    assert len(actual_messages[3]["content"]) == 1
    assert actual_messages[3]["content"][0]["type"] == "text"
    assert (
        actual_messages[3]["content"][0]["text"]
        == "Based on the data, it's cloudy in NYC."
    )

    # Verify no thinking blocks in the final message
    assert not any(
        block.get("type") in ["thinking", "redacted_thinking"]
        for block in actual_messages[3]["content"]
    )


def test__format_anthropic_messages_tool_result_ordering() -> None:
    """Test that tool type content blocks in UserMessage are moved to the beginning."""
    human_message = HumanMessage(  # type: ignore[misc]
        [
            {"type": "text", "text": "I have a question about the data."},
            {
                "type": "tool_result",
                "content": "Data analysis result",
                "tool_use_id": "tool1",
            },
            {"type": "text", "text": "Can you explain this result?"},
        ]
    )

    system = SystemMessage("You are a helpful assistant")  # type: ignore[misc]
    ai = AIMessage("Let me think about that")  # type: ignore[misc]

    messages = [system, human_message, ai]

    _, formatted_messages = _format_anthropic_messages(messages)

    user_content = formatted_messages[0]["content"]

    assert user_content[0]["type"] == "tool_result"
    assert user_content[0]["content"] == "Data analysis result"
    assert user_content[1]["type"] == "text"
    assert user_content[1]["text"] == "I have a question about the data."
    assert user_content[2]["type"] == "text"
    assert user_content[2]["text"] == "Can you explain this result?"


def test__format_anthropic_messages_tool_use_ordering() -> None:
    """Test that tool type content blocks in AssistantMessage are always moved to
    the end."""
    ai_message = AIMessage(  # type: ignore[misc]
        [
            {"type": "text", "text": "Let me analyze this for you."},
            {
                "type": "tool_use",
                "name": "data_analyzer",
                "id": "tool1",
                "input": {"data": "sample_data"},
            },
            {"type": "text", "text": "This will help us understand the pattern."},
        ]
    )

    system = SystemMessage("You are a helpful assistant")  # type: ignore[misc]
    human = HumanMessage("Can you analyze this data?")  # type: ignore[misc]

    messages = [system, human, ai_message]

    _, formatted_messages = _format_anthropic_messages(messages)

    assistant_content = formatted_messages[1]["content"]

    assert assistant_content[0]["type"] == "text"
    assert assistant_content[0]["text"] == "Let me analyze this for you."
    assert assistant_content[1]["type"] == "text"
    assert assistant_content[1]["text"] == "This will help us understand the pattern."
    assert assistant_content[2]["type"] == "tool_use"
    assert assistant_content[2]["name"] == "data_analyzer"


def test__format_anthropic_messages_preserves_content_order() -> None:
    """Test that _format_anthropic_messages preserves the original order of mixed
    text and image content."""
    content = [
        {"type": "text", "text": "Some text..."},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64,1337C0DE"},
        },
        {"type": "text", "text": "Caption for 1st image..."},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64,FACADE42"},
        },
        {"type": "text", "text": "Another caption for 2nd image..."},
        {"type": "text", "text": "Now, analyze the following image..."},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64,C0FFEE42"},
        },
    ]

    messages = [HumanMessage(content=content)]

    _, formatted_messages = _format_anthropic_messages(messages)

    assert len(formatted_messages) == 1
    assert formatted_messages[0]["role"] == "user"

    user_content = formatted_messages[0]["content"]

    # The expected order should preserve the original interleaved sequence:
    # text -> image -> text -> image -> text -> text -> image
    expected_sequence = [
        ("text", "Some text..."),
        ("image", "1337C0DE"),
        ("text", "Caption for 1st image..."),
        ("image", "FACADE42"),
        ("text", "Another caption for 2nd image..."),
        ("text", "Now, analyze the following image..."),
        ("image", "C0FFEE42"),
    ]

    actual_sequence = []
    for item in user_content:
        if item["type"] == "text":
            actual_sequence.append(("text", item["text"]))
        elif item["type"] == "image":
            actual_sequence.append(("image", item["source"]["data"]))

    assert actual_sequence == expected_sequence, (
        f"Content order was not preserved. Expected: {expected_sequence}, "
        f"but got: {actual_sequence}"
    )


@pytest.mark.parametrize(
    "model_id, base_model_id, provider, expected_format_marker",
    [
        (
            "arn:aws:bedrock:us-west-2::custom-model/meta.llama3-8b-instruct-v1:0/MyModel",
            "meta.llama3-8b-instruct-v1:0",
            "meta",
            "<|begin_of_text|>",
        ),
        (
            "arn:aws:bedrock:us-west-2::custom-model/meta.llama2-70b-chat-v1/MyModel",
            "meta.llama2-70b-chat-v1",
            "meta",
            "[INST]",
        ),
        (
            "meta.llama2-70b-chat-v1",
            "meta.llama3-8b-instruct-v1:0",
            "meta",
            "<|begin_of_text|>",
        ),
        (
            "arn:aws:sagemaker:us-west-2::endpoint/endpoint-quick-start-xxxxx",
            "deepseek.r1-v1:0",
            "deepseek",
            "<|begin_of_sentence|>",
        ),
        (
            "qwen.qwen3-32b-v1:0",
            "qwen.qwen3-32b-v1:0",
            "qwen",
            "<|im_start|>",
        ),
    ],
)
def test_chat_prompt_adapter_with_model_detection(
    model_id, base_model_id, provider, expected_format_marker
):
    """Test that ChatPromptAdapter correctly formats prompts when base_model is provided."""  # noqa: E501
    messages = [
        SystemMessage(content="You are a helpful assistant"),
        HumanMessage(content="Hello"),
    ]

    chat = ChatBedrock(
        model_id=model_id,
        base_model_id=base_model_id,
        provider=provider,
        region_name="us-west-2",
    )

    model_name = chat._get_base_model()
    provider_name = chat._get_provider()

    prompt = ChatPromptAdapter.convert_messages_to_prompt(
        provider=provider_name, messages=messages, model=model_name
    )

    assert expected_format_marker in prompt


def test__format_anthropic_messages_empty_content_fix() -> None:
    """
    Test that empty content arrays are handled correctly to prevent ValidationException.
    """
    messages = [
        HumanMessage("What is the capital of India?"),  # type: ignore[misc]
        AIMessage([{"type": "text", "text": ""}]),  # type: ignore[misc]
    ]

    system, formatted_messages = _format_anthropic_messages(messages)

    assert len(formatted_messages) == 2
    ai_content = formatted_messages[1]["content"]
    assert isinstance(ai_content, list)
    assert len(ai_content) > 0  # Should not be empty
    assert ai_content[0]["type"] == "text"
    assert ai_content[0]["text"] == "."


def test__format_anthropic_messages_whitespace_only_content() -> None:
    """Test that whitespace-only content is handled correctly."""
    messages = [
        HumanMessage("What is the capital of India?"),  # type: ignore[misc]
        AIMessage([{"type": "text", "text": "   \n  \t  "}]),  # type: ignore[misc]
    ]

    system, formatted_messages = _format_anthropic_messages(messages)

    assert len(formatted_messages) == 2
    ai_content = formatted_messages[1]["content"]
    assert isinstance(ai_content, list)
    assert len(ai_content) > 0
    assert ai_content[0]["type"] == "text"
    assert ai_content[0]["text"] == "."


def test__format_anthropic_messages_empty_string_content() -> None:
    """Test that empty string content is handled correctly."""
    messages = [
        HumanMessage("What is the capital of India?"),  # type: ignore[misc]
        AIMessage(""),  # type: ignore[misc]
    ]

    system, formatted_messages = _format_anthropic_messages(messages)

    assert len(formatted_messages) == 2
    ai_content = formatted_messages[1]["content"]
    assert isinstance(ai_content, list)
    assert len(ai_content) > 0
    assert ai_content[0]["type"] == "text"
    assert ai_content[0]["text"] == "."


def test__format_anthropic_messages_mixed_empty_content() -> None:
    """Test that mixed content with some empty blocks is handled correctly."""
    messages = [
        HumanMessage("What is the capital of India?"),  # type: ignore[misc]
        AIMessage(
            [  # type: ignore[misc]
                {"type": "text", "text": ""},
                {"type": "text", "text": "   "},
                {"type": "text", "text": ""},
            ]
        ),
    ]

    system, formatted_messages = _format_anthropic_messages(messages)

    # Verify that the content is not empty even when all text blocks are filtered out
    assert len(formatted_messages) == 2
    ai_content = formatted_messages[1]["content"]
    assert isinstance(ai_content, list)
    assert len(ai_content) > 0
    assert ai_content[0]["type"] == "text"
    assert ai_content[0]["text"] == "."


def test__format_anthropic_messages_mixed_type_blocks_and_empty_content() -> None:
    """Test that empty blocks mixed with non-text type blocks is handled correctly."""
    messages = [
        AIMessage(
            [  # type: ignore[misc]
                {"type": "text", "text": "\n\t"},
                {
                    "type": "tool_use",
                    "id": "tool_call1",
                    "input": {"arg1": "val1"},
                    "name": "tool1",
                },
            ]
        )
    ]

    expected_content = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "tool_call1",
                    "input": {"arg1": "val1"},
                    "name": "tool1",
                }
            ],
        }
    ]

    system, formatted_messages = _format_anthropic_messages(messages)

    assert len(formatted_messages) == 1
    assert formatted_messages == expected_content


def test_model_kwargs() -> None:
    """Test we can transfer unknown params to model_kwargs."""
    llm = ChatBedrock(
        model_id="my-model",
        region_name="us-west-2",
        model_kwargs={"foo": "bar"},
    )
    assert llm.model_id == "my-model"
    assert llm.region_name == "us-west-2"
    assert llm.model_kwargs == {"foo": "bar"}

    with pytest.warns(match="transferred to model_kwargs"):
        llm = ChatBedrock(
            model_id="my-model",
            region_name="us-west-2",
            foo="bar",
        )
    assert llm.model_id == "my-model"
    assert llm.region_name == "us-west-2"
    assert llm.model_kwargs == {"foo": "bar"}

    with pytest.warns(match="transferred to model_kwargs"):
        llm = ChatBedrock(
            model_id="my-model",
            region_name="us-west-2",
            foo="bar",
            model_kwargs={"baz": "qux"},
        )
    assert llm.model_id == "my-model"
    assert llm.region_name == "us-west-2"
    assert llm.model_kwargs == {"foo": "bar", "baz": "qux"}

    # For backward compatibility, test that we don't transfer known parameters out
    # of model_kwargs
    llm = ChatBedrock(
        model_id="my-model",
        region_name="us-west-2",
        model_kwargs={"stop_sequences": ["test"]},
    )
    assert llm.model_kwargs == {"stop_sequences": ["test"]}
    assert llm.stop_sequences is None


def test__format_anthropic_messages_strips_trailing_whitespace_string() -> None:
    """Test that _format_anthropic_messages strips trailing whitespace from AIMessage string content."""  # noqa: E501
    messages = [
        SystemMessage(content="System message"),
        HumanMessage(content="Human message"),
        AIMessage(content="AI message with trailing whitespace    \n  \t  "),
    ]

    _, formatted_messages = _format_anthropic_messages(messages)

    assert (
        formatted_messages[1]["content"][0]["text"]
        == "AI message with trailing whitespace"
    )


def test__format_anthropic_messages_strips_trailing_whitespace_blocks() -> None:
    """Test that _format_anthropic_messages strips trailing whitespace from AIMessage dict content."""  # noqa: E501
    messages = [
        SystemMessage(content="System message"),
        HumanMessage(content="Human message"),
        AIMessage(
            content=[
                {
                    "type": "text",
                    "text": "AI message with trailing whitespace    \n  \t  ",
                },
                {"type": "text", "text": "Another text block with whitespace  \n "},
            ]
        ),
    ]

    _, formatted_messages = _format_anthropic_messages(messages)

    assert (
        formatted_messages[1]["content"][0]["text"]
        == "AI message with trailing whitespace"
    )
    assert (
        formatted_messages[1]["content"][1]["text"]
        == "Another text block with whitespace"
    )


def test__format_anthropic_messages_preserves_whitespace_non_last_aimessage_string() -> (  # noqa: E501
    None
):
    """Test that _format_anthropic_messages preserves trailing whitespace in non-last AIMessages."""  # noqa: E501
    messages = [
        SystemMessage(content="System message"),
        HumanMessage(content="First human message"),
        AIMessage(content="AI message with trailing whitespace    \n  \t  "),
        HumanMessage(content="Second human message"),
        AIMessage(content="Final AI message"),
    ]

    _, formatted_messages = _format_anthropic_messages(messages)

    assert (
        formatted_messages[1]["content"][0]["text"]
        == "AI message with trailing whitespace    \n  \t  "
    )


def test__format_anthropic_messages_preserves_whitespace_non_last_aimessage_blocks() -> (  # noqa: E501
    None
):
    """Test that _format_anthropic_messages preserves trailing whitespace in non-last AIMessages."""  # noqa: E501
    messages = [
        SystemMessage(content="System message"),
        HumanMessage(content="First human message"),
        AIMessage(
            content=[
                {
                    "type": "text",
                    "text": "AI message with trailing whitespace    \n  \t  ",
                },
            ]
        ),
        HumanMessage(content="Second human message"),
    ]

    _, formatted_messages = _format_anthropic_messages(messages)

    assert (
        formatted_messages[1]["content"][0]["text"]
        == "AI message with trailing whitespace    \n  \t  "
    )


@patch("langchain_aws.llms.bedrock.create_aws_client")
def test_bedrock_client_inherits_from_runtime_client(
    mock_create_client: MagicMock,
) -> None:
    """Test that bedrock_client inherits region and config from runtime client."""
    mock_runtime_client = MagicMock()
    mock_bedrock_client = MagicMock()

    mock_runtime_client.meta.region_name = "us-west-2"
    mock_client_config = MagicMock()
    mock_runtime_client._client_config = mock_client_config

    def side_effect(service_name: str, **kwargs: Any) -> MagicMock:
        if service_name == "bedrock":
            return mock_bedrock_client
        elif service_name == "bedrock-runtime":
            return mock_runtime_client
        return MagicMock()

    mock_create_client.side_effect = side_effect

    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)
        ChatBedrock(
            model="us.meta.llama3-3-70b-instruct-v1:0", client=mock_runtime_client
        )

        mock_create_client.assert_called_with(
            region_name="us-west-2",
            credentials_profile_name=None,
            aws_access_key_id=None,
            aws_secret_access_key=None,
            aws_session_token=None,
            endpoint_url=None,
            config=mock_client_config,
            service_name="bedrock",
            api_key=None,
        )


@patch("langchain_aws.llms.bedrock.create_aws_client")
def test_bedrock_client_uses_explicit_values_over_runtime_client(
    mock_create_client: MagicMock,
) -> None:
    """Test that explicitly provided values override those from runtime client."""
    mock_runtime_client = MagicMock()
    mock_bedrock_client = MagicMock()

    mock_runtime_client.meta.region_name = "us-west-2"
    mock_runtime_config = MagicMock()
    mock_runtime_client._client_config = mock_runtime_config

    explicit_config = MagicMock()

    def side_effect(service_name: str, **kwargs: Any) -> MagicMock:
        if service_name == "bedrock":
            return mock_bedrock_client
        elif service_name == "bedrock-runtime":
            return mock_runtime_client
        return MagicMock()

    mock_create_client.side_effect = side_effect

    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)
        ChatBedrock(
            model="us.meta.llama3-3-70b-instruct-v1:0",
            client=mock_runtime_client,
            region="us-east-1",
            config=explicit_config,
        )

        mock_create_client.assert_called_with(
            region_name="us-east-1",
            credentials_profile_name=None,
            aws_access_key_id=None,
            aws_secret_access_key=None,
            aws_session_token=None,
            endpoint_url=None,
            config=explicit_config,
            service_name="bedrock",
            api_key=None,
        )


def test_get_num_tokens_from_messages_with_base_messages():
    """Test get_num_tokens_from_messages with BaseMessage objects."""
    mock_client = MagicMock()
    mock_client.count_tokens.return_value = {"inputTokens": 20}

    chat = ChatBedrock(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region="us-west-2",
        max_tokens=4096,
    )
    chat.client = mock_client
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="Why did the chicken cross the road?"),
    ]

    token_count = chat.get_num_tokens_from_messages(messages)
    assert token_count == 20

    mock_client.count_tokens.assert_called_once()
    call_args = mock_client.count_tokens.call_args[1]
    assert call_args["modelId"] == "anthropic.claude-sonnet-4-5-20250929-v1:0"

    actual_input_body = json.loads(call_args["input"]["invokeModel"]["body"])
    expected_input_body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 4096,
        "system": "You are a helpful assistant.",
        "messages": [
            {"role": "user", "content": "Why did the chicken cross the road?"}
        ],
    }

    assert actual_input_body == expected_input_body


@patch("langchain_aws.chat_models.bedrock.create_aws_client")
@patch("langchain_aws.chat_models.bedrock.count_tokens_api_supported_for_model")
def test_get_num_tokens_from_messages_fallback(
    mock_count_tokens_api_supported, mock_create_aws_client
):
    """Test get_num_tokens_from_messages falls back to parent if API not supported."""
    mock_count_tokens_api_supported.return_value = False
    mock_client = MagicMock()
    mock_create_aws_client.return_value = mock_client

    chat = ChatBedrock(
        model="us.anthropic.claude-3-sonnet-20240229-v1:0",
        region="us-west-2",
    )

    with patch.object(
        BaseChatModel, "get_num_tokens_from_messages", return_value=24
    ) as mock_parent:
        messages = [
            SystemMessage(content="You are a helpful assistant."),
            HumanMessage(content="Why did the chicken cross the road?"),
        ]

        token_count = chat.get_num_tokens_from_messages(messages)
        assert token_count == 24
        mock_parent.assert_called_once()
        mock_client.count_tokens.assert_not_called()


def test_service_tier_parameter() -> None:
    """Test that service_tier parameter is correctly set."""
    llm = ChatBedrock(
        model_id="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        service_tier="priority",
    )
    assert llm.service_tier == "priority"


@pytest.mark.parametrize(
    "service_tier",
    ["priority", "default", "flex", "reserved"],
)
def test_service_tier_valid_values(service_tier: str) -> None:
    """Test that all valid service_tier values are accepted."""
    llm = ChatBedrock(
        model_id="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        service_tier=service_tier,  # type: ignore[arg-type]
    )
    assert llm.service_tier == service_tier


def test_service_tier_passed_to_invoke_model() -> None:
    """Test that service_tier is passed to the invoke_model API call."""
    mocked_client = MagicMock()

    # Create mock response
    mock_response = MagicMock()
    mock_response.get.return_value.read.return_value = json.dumps(
        {"completion": "Hello!", "stop_reason": "end_turn"}
    ).encode()
    mock_response.get.side_effect = lambda key, default=None: {
        "body": mock_response.get.return_value,
        "ResponseMetadata": {
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "10",
                "x-amzn-bedrock-output-token-count": "5",
            }
        },
    }.get(key, default)

    mocked_client.invoke_model.return_value = mock_response

    llm = ChatBedrock(
        client=mocked_client,
        model_id="anthropic.claude-v2",
        region_name="us-west-2",
        service_tier="priority",
    )

    messages = [HumanMessage(content="Hi")]
    llm.invoke(messages)

    # Verify invoke_model was called with serviceTier in the correct format
    call_kwargs = mocked_client.invoke_model.call_args[1]
    assert call_kwargs["serviceTier"] == "priority"


def test_service_tier_passed_to_as_converse() -> None:
    """Test that service_tier is passed to _as_converse."""
    mocked_client = MagicMock()

    llm = ChatBedrock(
        client=mocked_client,
        model_id="amazon.nova-lite-v1:0",
        region_name="us-west-2",
        service_tier="flex",
    )

    converse_llm = llm._as_converse
    assert converse_llm.service_tier == "flex"


def test_system_prompt_cache_control_preserved() -> None:
    """Test that system prompt with cache_control is preserved as list."""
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

    llm = ChatBedrock(
        client=mock_client,
        model_id="anthropic.claude-haiku-4-5-20251001-v1:0",
        region_name="us-west-2",
    )
    system = SystemMessage(
        [
            {
                "type": "text",
                "text": "You are helpful.",
                "cache_control": {"type": "ephemeral"},
            }
        ]
    )
    llm.invoke([system, HumanMessage(content="Hi")])

    body = json.loads(mock_client.invoke_model.call_args[1]["body"])
    assert isinstance(body["system"], list)
    assert body["system"][0].get("cache_control") == {"type": "ephemeral"}


def test_system_prompt_list_format() -> None:
    """Test that list system prompts are passed through without conversion."""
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

    llm = ChatBedrock(
        client=mock_client,
        model_id="anthropic.claude-haiku-4-5-20251001-v1:0",
        region_name="us-west-2",
    )
    system = SystemMessage(
        [
            {"type": "text", "text": "Block 1."},
            {"type": "text", "text": "Block 2."},
        ]
    )
    llm.invoke([system, HumanMessage(content="Hi")])

    body = json.loads(mock_client.invoke_model.call_args[1]["body"])
    assert isinstance(body["system"], list)
    assert len(body["system"]) == 2


def test_system_prompt_with_tools_prepends_block() -> None:
    """Test that tools are prepended as content block when system is a list."""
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

    llm = ChatBedrock(
        client=mock_client,
        model_id="anthropic.claude-haiku-4-5-20251001-v1:0",
        region_name="us-west-2",
    )
    llm.system_prompt_with_tools = "You have tools."
    system = SystemMessage(
        [
            {
                "type": "text",
                "text": "Be helpful.",
                "cache_control": {"type": "ephemeral"},
            }
        ]
    )
    llm.invoke([system, HumanMessage(content="Hi")])

    body = json.loads(mock_client.invoke_model.call_args[1]["body"])
    assert isinstance(body["system"], list)
    assert len(body["system"]) == 2
    assert body["system"][0]["text"] == "You have tools."
    assert "cache_control" not in body["system"][0]
    assert body["system"][1].get("cache_control") == {"type": "ephemeral"}


def test_system_prompt_string_format() -> None:
    """Test that string system prompts still work."""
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

    llm = ChatBedrock(
        client=mock_client,
        model_id="anthropic.claude-haiku-4-5-20251001-v1:0",
        region_name="us-west-2",
    )
    llm.invoke([SystemMessage("You are helpful."), HumanMessage(content="Hi")])  # type: ignore[misc]

    body = json.loads(mock_client.invoke_model.call_args[1]["body"])
    assert isinstance(body["system"], str)


@pytest.mark.parametrize(
    "model_id",
    [
        "us.anthropic.claude-sonnet-5",
        "global.anthropic.claude-opus-5",
        "global.anthropic.claude-fable-5",
        "us.anthropic.claude-haiku-5-5",
    ],
)
def test_stream_thinking_on_by_default_returns_block_content(model_id: str) -> None:
    """Default-thinking Claude streams must not mix string and block content."""
    mock_client = MagicMock()

    def stream_gen():
        events = [
            {"type": "message_start", "message": {}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "sig-abc"},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "text_delta", "text": "Hello!"},
            },
            {"type": "message_stop"},
        ]
        for e in events:
            yield {"chunk": {"bytes": json.dumps(e).encode()}}

    mock_response = MagicMock()
    mock_response.get.return_value = stream_gen()
    mock_client.invoke_model_with_response_stream.return_value = mock_response

    llm = ChatBedrock(
        client=mock_client,
        model=model_id,
        region="us-west-2",
    )
    full = None
    for chunk in llm.stream([HumanMessage(content="Hello")]):
        full = chunk if full is None else full + chunk

    assert isinstance(full.content, list)
    assert not any(isinstance(b, str) for b in full.content), full.content
    block_types = [b["type"] for b in full.content]
    assert "text" in block_types
    text_blocks = [b for b in full.content_blocks if b["type"] == "text"]
    assert len(text_blocks) == 1


def test_stream_system_prompt_cache_control() -> None:
    """Test that cache_control is preserved in streaming."""
    mock_client = MagicMock()

    def stream_gen():
        yield {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "Hi"},
                    }
                ).encode()
            }
        }
        yield {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_stop",
                        "amazon-bedrock-invocationMetrics": {
                            "inputTokenCount": 10,
                            "outputTokenCount": 5,
                        },
                    }
                ).encode()
            }
        }

    mock_response = MagicMock()
    mock_response.get.return_value = stream_gen()
    mock_client.invoke_model_with_response_stream.return_value = mock_response

    llm = ChatBedrock(
        client=mock_client,
        model_id="anthropic.claude-haiku-4-5-20251001-v1:0",
        region_name="us-west-2",
    )
    system = SystemMessage(
        [
            {
                "type": "text",
                "text": "You are helpful.",
                "cache_control": {"type": "ephemeral"},
            }
        ]
    )
    list(llm.stream([system, HumanMessage(content="Hi")]))

    body = json.loads(
        mock_client.invoke_model_with_response_stream.call_args[1]["body"]
    )
    assert isinstance(body["system"], list)
    assert body["system"][0].get("cache_control") == {"type": "ephemeral"}


@pytest.mark.asyncio
async def test_astream_system_prompt_cache_control() -> None:
    """Test that cache_control is preserved in async streaming."""
    mock_client = MagicMock()

    def stream_gen():
        yield {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "Hi"},
                    }
                ).encode()
            }
        }
        yield {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_stop",
                        "amazon-bedrock-invocationMetrics": {
                            "inputTokenCount": 10,
                            "outputTokenCount": 5,
                        },
                    }
                ).encode()
            }
        }

    mock_response = MagicMock()
    mock_response.get.return_value = stream_gen()
    mock_client.invoke_model_with_response_stream.return_value = mock_response

    llm = ChatBedrock(
        client=mock_client,
        model_id="anthropic.claude-haiku-4-5-20251001-v1:0",
        region_name="us-west-2",
    )
    system = SystemMessage(
        [
            {
                "type": "text",
                "text": "You are helpful.",
                "cache_control": {"type": "ephemeral"},
            }
        ]
    )
    async for _ in llm.astream([system, HumanMessage(content="Hi")]):
        pass

    body = json.loads(
        mock_client.invoke_model_with_response_stream.call_args[1]["body"]
    )
    assert isinstance(body["system"], list)
    assert body["system"][0].get("cache_control") == {"type": "ephemeral"}


def test_cache_control_kwarg_applied_to_string_content() -> None:
    """Test that cache_control kwarg converts string content to block."""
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

    llm = ChatBedrock(
        client=mock_client,
        model_id="anthropic.claude-haiku-4-5-20251001-v1:0",
        region_name="us-west-2",
    )
    llm.invoke(
        [SystemMessage("You are helpful."), HumanMessage(content="Hi")],
        cache_control={"type": "ephemeral", "ttl": "5m"},
    )

    body = json.loads(mock_client.invoke_model.call_args[1]["body"])
    last_msg = body["messages"][-1]
    # String content should be converted to list with cache_control
    assert isinstance(last_msg["content"], list)
    assert last_msg["content"][0] == {
        "type": "text",
        "text": "Hi",
        "cache_control": {"type": "ephemeral", "ttl": "5m"},
    }


def test_cache_control_kwarg_applied_to_list_content() -> None:
    """Test that cache_control kwarg is applied to last block."""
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

    llm = ChatBedrock(
        client=mock_client,
        model_id="anthropic.claude-haiku-4-5-20251001-v1:0",
        region_name="us-west-2",
    )
    llm.invoke(
        [
            SystemMessage("You are helpful."),
            HumanMessage(content="Hello"),
            AIMessage(content="Hi there!"),
            HumanMessage(content="How are you?"),
        ],
        cache_control={"type": "ephemeral"},
    )

    body = json.loads(mock_client.invoke_model.call_args[1]["body"])
    last_msg = body["messages"][-1]
    content = last_msg["content"]
    if isinstance(content, list):
        last_block = next(b for b in reversed(content) if isinstance(b, dict))
        assert last_block["cache_control"] == {"type": "ephemeral"}
    else:
        pytest.fail("Expected list content after cache_control applied")


def test_cache_control_kwarg_not_in_api_body() -> None:
    """Test that cache_control is popped from params, not sent to API."""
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

    llm = ChatBedrock(
        client=mock_client,
        model_id="anthropic.claude-haiku-4-5-20251001-v1:0",
        region_name="us-west-2",
    )
    llm.invoke(
        [SystemMessage("You are helpful."), HumanMessage(content="Hi")],
        cache_control={"type": "ephemeral"},
    )

    body = json.loads(mock_client.invoke_model.call_args[1]["body"])
    # cache_control should NOT leak as a top-level body parameter
    assert "cache_control" not in body


def test_stream_cache_control_kwarg_applied() -> None:
    """Test that cache_control kwarg works in streaming mode."""
    mock_client = MagicMock()

    def stream_gen():
        yield {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "Hi"},
                    }
                ).encode()
            }
        }
        yield {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_stop",
                        "amazon-bedrock-invocationMetrics": {
                            "inputTokenCount": 10,
                            "outputTokenCount": 5,
                        },
                    }
                ).encode()
            }
        }

    mock_response = MagicMock()
    mock_response.get.return_value = stream_gen()
    mock_client.invoke_model_with_response_stream.return_value = mock_response

    llm = ChatBedrock(
        client=mock_client,
        model_id="anthropic.claude-haiku-4-5-20251001-v1:0",
        region_name="us-west-2",
    )
    list(
        llm.stream(
            [SystemMessage("You are helpful."), HumanMessage(content="Hi")],
            cache_control={"type": "ephemeral", "ttl": "5m"},
        )
    )

    body = json.loads(
        mock_client.invoke_model_with_response_stream.call_args[1]["body"]
    )
    last_msg = body["messages"][-1]
    assert isinstance(last_msg["content"], list)
    assert last_msg["content"][0]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "5m",
    }


_CACHE_USAGE_CASES = pytest.mark.parametrize(
    ("cache_read", "cache_write"),
    [(0, 0), (31426, 0), (0, 2048), (31426, 2048)],
    ids=["no_cache", "cache_read", "cache_write", "cache_read_and_write"],
)


def _mock_invoke_client_with_cache_usage(cache_read: int, cache_write: int) -> Any:
    """Mock an `invoke_model` response reporting 726 uncached input tokens."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.get.return_value.read.return_value = json.dumps(
        {
            "content": [{"type": "text", "text": "Hello!"}],
            "usage": {
                "input_tokens": 726,
                "output_tokens": 114,
                "cache_read_input_tokens": cache_read,
                "cache_creation_input_tokens": cache_write,
            },
            "stop_reason": "end_turn",
        }
    ).encode()
    mock_response.get.side_effect = lambda key, default=None: {
        "body": mock_response.get.return_value,
        "ResponseMetadata": {
            "HTTPHeaders": {
                "x-amzn-bedrock-input-token-count": "726",
                "x-amzn-bedrock-output-token-count": "114",
                "x-amzn-bedrock-cache-read-input-token-count": str(cache_read),
                "x-amzn-bedrock-cache-write-input-token-count": str(cache_write),
            }
        },
    }.get(key, default)
    mock_client.invoke_model.return_value = mock_response
    return mock_client


def _mock_stream_client_with_cache_usage(cache_read: int, cache_write: int) -> Any:
    """Mock an `invoke_model_with_response_stream` response with cache metrics."""
    mock_client = MagicMock()

    def stream_gen():
        yield {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "Hello!"},
                    }
                ).encode()
            }
        }
        yield {
            "chunk": {
                "bytes": json.dumps(
                    {
                        "type": "message_stop",
                        "amazon-bedrock-invocationMetrics": {
                            "inputTokenCount": 726,
                            "outputTokenCount": 114,
                            "cacheReadInputTokenCount": cache_read,
                            "cacheWriteInputTokenCount": cache_write,
                        },
                    }
                ).encode()
            }
        }

    mock_response = MagicMock()
    mock_response.get.return_value = stream_gen()
    mock_client.invoke_model_with_response_stream.return_value = mock_response
    return mock_client


@_CACHE_USAGE_CASES
def test_invoke_usage_metadata_includes_cache_tokens(
    cache_read: int, cache_write: int
) -> None:
    """`input_tokens` sums uncached, cache read and cache write tokens.

    Bedrock reports only the uncached input in `x-amzn-bedrock-input-token-count`.
    `ChatBedrockConverse` already reports the sum, as `UsageMetadata` documents.
    """
    llm = ChatBedrock(
        client=_mock_invoke_client_with_cache_usage(cache_read, cache_write),
        model_id="anthropic.claude-haiku-4-5-20251001-v1:0",
        region_name="us-west-2",
    )

    usage = llm.invoke([HumanMessage(content="Hi")]).usage_metadata

    assert usage is not None
    assert usage["input_tokens"] == 726 + cache_read + cache_write
    assert usage["output_tokens"] == 114
    assert usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]
    assert usage.get("input_token_details") == {
        "cache_read": cache_read,
        "cache_creation": cache_write,
    }


@_CACHE_USAGE_CASES
def test_stream_usage_metadata_includes_cache_tokens(
    cache_read: int, cache_write: int
) -> None:
    """Streaming reports the same usage as `invoke` for the same cache counts."""
    llm = ChatBedrock(
        client=_mock_stream_client_with_cache_usage(cache_read, cache_write),
        model_id="anthropic.claude-haiku-4-5-20251001-v1:0",
        region_name="us-west-2",
    )

    chunks = list(llm.stream([HumanMessage(content="Hi")]))
    full = chunks[0]
    for chunk in chunks[1:]:
        full += chunk
    usage = full.usage_metadata

    assert usage is not None
    assert usage["input_tokens"] == 726 + cache_read + cache_write
    assert usage["output_tokens"] == 114
    assert usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]
    assert usage.get("input_token_details") == {
        "cache_read": cache_read,
        "cache_creation": cache_write,
    }


@pytest.mark.asyncio
async def test_astream_usage_metadata_includes_cache_tokens() -> None:
    """Async streaming sums cache tokens into `input_tokens` too."""
    llm = ChatBedrock(
        client=_mock_stream_client_with_cache_usage(31426, 2048),
        model_id="anthropic.claude-haiku-4-5-20251001-v1:0",
        region_name="us-west-2",
    )

    full = None
    async for chunk in llm.astream([HumanMessage(content="Hi")]):
        full = chunk if full is None else full + chunk
    assert full is not None
    usage = full.usage_metadata

    assert usage is not None
    assert usage["input_tokens"] == 726 + 31426 + 2048
    assert usage["total_tokens"] == 726 + 31426 + 2048 + 114


def test_convert_one_message_to_text_qwen_system() -> None:
    """Test that SystemMessage is converted to ChatML system format."""
    message = SystemMessage(content="You are a helpful assistant")
    result = _convert_one_message_to_text_qwen(message)
    assert result == "<|im_start|>system\nYou are a helpful assistant<|im_end|>"


def test_convert_one_message_to_text_qwen_human() -> None:
    """Test that HumanMessage is converted to ChatML user format."""
    message = HumanMessage(content="Hello")
    result = _convert_one_message_to_text_qwen(message)
    assert result == "<|im_start|>user\nHello<|im_end|>"


def test_convert_one_message_to_text_qwen_ai() -> None:
    """Test that AIMessage is converted to ChatML assistant format."""
    message = AIMessage(content="Hi there")
    result = _convert_one_message_to_text_qwen(message)
    assert result == "<|im_start|>assistant\nHi there<|im_end|>"


def test_convert_one_message_to_text_qwen_unknown_type() -> None:
    """Test that unknown message types raise ValueError."""
    message = ToolMessage(content="result", tool_call_id="123")
    with pytest.raises(ValueError, match="Got unknown type"):
        _convert_one_message_to_text_qwen(message)


def test_convert_messages_to_prompt_qwen() -> None:
    """Test multi-turn conversation is formatted in ChatML with suffix."""
    messages = [
        SystemMessage(content="You are a helpful assistant"),
        HumanMessage(content="What is 1+1?"),
        AIMessage(content="2"),
        HumanMessage(content="And 2+2?"),
    ]
    result = convert_messages_to_prompt_qwen(messages)
    expected = (
        "<|im_start|>system\nYou are a helpful assistant<|im_end|>\n"
        "<|im_start|>user\nWhat is 1+1?<|im_end|>\n"
        "<|im_start|>assistant\n2<|im_end|>\n"
        "<|im_start|>user\nAnd 2+2?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert result == expected


def test_convert_messages_to_prompt_qwen_single_message() -> None:
    """Test single user message produces valid ChatML prompt."""
    messages = [HumanMessage(content="Hello")]
    result = convert_messages_to_prompt_qwen(messages)
    expected = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
    assert result == expected


def test_convert_messages_to_prompt_unknown_provider_points_to_converse() -> None:
    with pytest.raises(NotImplementedError, match="ChatBedrockConverse"):
        ChatPromptAdapter.convert_messages_to_prompt(
            provider="zai", messages=[HumanMessage(content="Hello")], model="glm-4.7"
        )


@pytest.mark.parametrize(
    "name,tool_call_id,expected_prefix",
    [
        ("get_weather", "call_123", "get_weather"),
        (None, "call_123", "call_123"),
        (None, "", "tool"),
    ],
)
def test_convert_one_message_to_text_openai_tool_message(
    name, tool_call_id, expected_prefix
):
    """Test ToolMessage formats per Harmony spec with fallbacks."""
    message = ToolMessage(content="result", tool_call_id=tool_call_id, name=name)
    result = _convert_one_message_to_text_openai(message)
    assert result == (
        f"<|start|>{expected_prefix} to=assistant"
        f"<|channel|>commentary"
        f"<|message|>result<|end|>"
    )


@pytest.mark.parametrize(
    ("model_id", "kwargs", "provider", "format_provider"),
    [
        ("us.amazon.ergo-1.0", {}, "amazon", "openai"),
        ("global.amazon.ergo-1.0", {}, "amazon", "openai"),
        (
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc",
            {"provider": "amazon", "base_model_id": "amazon.ergo-1.0"},
            "amazon",
            "openai",
        ),
        ("us.amazon.nova-lite-v1:0", {}, "amazon", "nova"),
        (
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc",
            {"provider": "amazon", "base_model_id": "amazon.nova-micro-v1:0"},
            "amazon",
            "nova",
        ),
        ("anthropic.claude-haiku-4-5-20251001-v1:0", {}, "anthropic", "anthropic"),
    ],
)
def test_get_format_provider(
    model_id: str, kwargs: dict, provider: str, format_provider: str
) -> None:
    llm = ChatBedrock(model=model_id, region="us-east-1", **kwargs)
    assert llm._get_format_provider() == format_provider
    assert llm._get_provider() == provider


def test_amazon_ergo_invoke_uses_openai_chat_format() -> None:
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.get.return_value.read.return_value = json.dumps(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {"role": "assistant", "content": "hi"},
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
    ).encode()
    mock_response.get.side_effect = lambda key, default=None: {
        "body": mock_response.get.return_value,
        "ResponseMetadata": {"HTTPHeaders": {}},
    }.get(key, default)
    mock_client.invoke_model.return_value = mock_response

    llm = ChatBedrock(
        client=mock_client,
        model="us.amazon.ergo-1.0",
        region="us-east-1",
        model_kwargs={"max_tokens": 100},
    )
    result = llm.invoke([HumanMessage(content="Reply with one word: hi")])

    body = json.loads(mock_client.invoke_model.call_args[1]["body"])
    assert body["messages"] == [{"role": "user", "content": "Reply with one word: hi"}]
    assert "inputText" not in body
    assert "textGenerationConfig" not in body
    assert result.content == "hi"


def _mock_bedrock_throttling_error() -> Exception:
    from botocore.exceptions import ClientError

    return ClientError(
        {
            "Error": {
                "Code": "ThrottlingException",
                "Message": "Too many requests",
            },
            "ResponseMetadata": {"HTTPStatusCode": 429},
        },
        "InvokeModel",
    )


def test_chat_bedrock_invoke_maps_model_errors() -> None:
    from botocore.exceptions import ClientError
    from langchain_core.exceptions import ModelRateLimitError

    error = _mock_bedrock_throttling_error()
    mock_client = mock.Mock()
    mock_client.invoke_model.side_effect = error
    model = ChatBedrock(
        model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        client=mock_client,
    )

    with pytest.raises(ModelRateLimitError) as exc_info:
        model.invoke("Hello")

    assert isinstance(exc_info.value, ClientError)
    assert exc_info.value.__cause__ is error


def test_chat_bedrock_stream_maps_model_errors() -> None:
    from botocore.exceptions import ClientError
    from langchain_core.exceptions import ModelRateLimitError

    error = _mock_bedrock_throttling_error()
    mock_client = mock.Mock()
    mock_client.invoke_model_with_response_stream.side_effect = error
    model = ChatBedrock(
        model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        client=mock_client,
    )

    with pytest.raises(ModelRateLimitError) as exc_info:
        list(model.stream("Hello"))

    assert isinstance(exc_info.value, ClientError)
    assert exc_info.value.__cause__ is error


@pytest.mark.asyncio
async def test_chat_bedrock_ainvoke_maps_model_errors() -> None:
    from botocore.exceptions import ClientError
    from langchain_core.exceptions import ModelRateLimitError

    error = _mock_bedrock_throttling_error()
    mock_client = mock.Mock()
    mock_client.invoke_model.side_effect = error
    model = ChatBedrock(
        model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        client=mock_client,
    )

    with pytest.raises(ModelRateLimitError) as exc_info:
        await model.ainvoke("Hello")

    assert isinstance(exc_info.value, ClientError)
    assert exc_info.value.__cause__ is error


def test_chat_bedrock_stream_maps_event_stream_errors() -> None:
    from botocore.exceptions import EventStreamError
    from langchain_core.exceptions import ModelRateLimitError

    error = EventStreamError(
        {
            "Error": {
                "Code": "throttlingException",
                "Message": "Too many requests",
            },
            "ResponseMetadata": {"HTTPStatusCode": 429},
        },
        "InvokeModelWithResponseStream",
    )

    def raise_stream_error():
        raise error
        yield {}

    mock_body = MagicMock()
    mock_body.__iter__ = MagicMock(return_value=raise_stream_error())
    mock_client = mock.Mock()
    mock_client.invoke_model_with_response_stream.return_value = {"body": mock_body}
    model = ChatBedrock(
        model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        client=mock_client,
    )

    with pytest.raises(ModelRateLimitError) as exc_info:
        list(model.stream("Hello"))

    assert isinstance(exc_info.value, EventStreamError)
    assert exc_info.value.__cause__ is error
    mock_body.close.assert_called_once()


@pytest.mark.asyncio
async def test_chat_bedrock_astream_maps_model_errors() -> None:
    from botocore.exceptions import ClientError
    from langchain_core.exceptions import ModelRateLimitError

    error = _mock_bedrock_throttling_error()
    mock_client = mock.Mock()
    mock_client.invoke_model_with_response_stream.side_effect = error
    model = ChatBedrock(
        model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        client=mock_client,
    )

    with pytest.raises(ModelRateLimitError) as exc_info:
        async for _ in model.astream("Hello"):
            pass

    assert isinstance(exc_info.value, ClientError)
    assert exc_info.value.__cause__ is error


def test_chat_bedrock_maps_botocore_timeouts() -> None:
    from botocore.exceptions import ReadTimeoutError
    from langchain_core.exceptions import ModelTimeoutError

    error = ReadTimeoutError(
        endpoint_url="https://bedrock-runtime.us-east-1.amazonaws.com"
    )
    mock_client = mock.Mock()
    mock_client.invoke_model.side_effect = error
    model = ChatBedrock(
        model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        client=mock_client,
    )

    with pytest.raises(ModelTimeoutError) as exc_info:
        model.invoke("Hello")

    assert isinstance(exc_info.value, ReadTimeoutError)
    assert exc_info.value.__cause__ is error


class _ErrorRecorder(BaseCallbackHandler):
    """Record every ``on_llm_error`` call."""

    def __init__(self) -> None:
        self.errors: list[BaseException] = []

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        self.errors.append(error)


def test_chat_bedrock_stream_reports_mid_stream_error_once() -> None:
    """The mapped error reaches callbacks exactly once."""
    from botocore.exceptions import EventStreamError
    from langchain_core.exceptions import ModelRateLimitError

    def raise_stream_error() -> Any:
        raise EventStreamError(
            {"Error": {"Code": "throttlingException", "Message": "Too many requests"}},
            "InvokeModelWithResponseStream",
        )
        yield {}

    mock_client = mock.Mock()
    mock_client.invoke_model_with_response_stream.return_value = {
        "body": raise_stream_error()
    }
    model = ChatBedrock(
        model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        client=mock_client,
    )
    recorder = _ErrorRecorder()

    with pytest.raises(ModelRateLimitError):
        list(model.stream("Hello", config={"callbacks": [recorder]}))

    assert len(recorder.errors) == 1
    assert isinstance(recorder.errors[0], ModelRateLimitError)


def test_chat_bedrock_does_not_alter_unrelated_exceptions() -> None:
    error = ValueError("not a bedrock error")
    mock_client = mock.Mock()
    mock_client.invoke_model.side_effect = error
    model = ChatBedrock(
        model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        client=mock_client,
    )

    with pytest.raises(ValueError) as exc_info:
        model.invoke("Hello")

    assert exc_info.value is error
