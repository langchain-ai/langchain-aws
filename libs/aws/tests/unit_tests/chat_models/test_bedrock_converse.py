"""Test chat model integration."""

import base64
import hashlib
import json
import logging
import os
import re
import warnings
from typing import (
    Any,
    Dict,
    Generator,
    Iterator,
    List,
    Literal,
    Optional,
    Tuple,
    Type,
    Union,
    cast,
)
from unittest import mock

import botocore.session
import pytest
from botocore.model import StructureShape
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel, ModelProfile
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.runnables import RunnableBinding
from langchain_tests.unit_tests import ChatModelUnitTests
from pydantic import BaseModel, Field, SecretStr

from langchain_aws import ChatBedrockConverse
from langchain_aws.chat_models.bedrock_converse import (
    _BEDROCK_CONTENT_BLOCK_KEYS,
    EMPTY_CONTENT,
    _bedrock_to_lc,
    _camel_to_snake,
    _camel_to_snake_keys,
    _convert_tool_blocks_to_text,
    _count_cache_points,
    _expand_inline_reasoning,
    _extract_response_metadata,
    _extract_thinking_tokens,
    _extract_usage_metadata,
    _finish_reason_fields,
    _format_data_content_block,
    _format_tools,
    _has_tool_use_or_result_blocks,
    _inline_reasoning_tags,
    _lc_content_to_bedrock,
    _messages_to_bedrock,
    _parse_response,
    _parse_stream_event,
    _response_format_to_output_config,
    _set_additional_properties_false,
    _snake_to_camel,
    _snake_to_camel_keys,
    _split_inline_reasoning,
    _warn_dropped_block_type,
)
from langchain_aws.function_calling import convert_to_anthropic_tool


@pytest.fixture(autouse=True)
def _reset_dropped_block_warnings() -> None:
    """Isolate the process-wide warn-once state from test ordering."""
    _warn_dropped_block_type.cache_clear()


class TestBedrockStandard(ChatModelUnitTests):
    @property
    def chat_model_class(self) -> Type[BaseChatModel]:
        return ChatBedrockConverse

    @property
    def chat_model_params(self) -> dict:
        return {
            "client": None,
            "model": "anthropic.claude-3-sonnet-20240229-v1:0",
            "region_name": "us-west-1",
        }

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


def test_profile() -> None:
    model = ChatBedrockConverse(
        model="anthropic.claude-sonnet-4-6",
        region_name="us-west-2",
    )
    assert model.profile
    assert model.profile["reasoning_output"]

    model = ChatBedrockConverse(model="foo")
    assert model.profile == {}


@mock.patch.dict(
    "langchain_aws.chat_models.bedrock_converse._MODEL_PROFILES",
    {
        "us.zai.glm-test": {"structured_output": True},
        "zai.glm-test": {"structured_output": False},
        "us.zai.glm-regional-only": {"reasoning_output": True},
    },
)
@pytest.mark.parametrize(
    "model_id, expected",
    [
        ("us.zai.glm-test", {"structured_output": True}),
        ("eu.zai.glm-test", {"structured_output": False}),
        ("us.zai.glm-regional-only", {"reasoning_output": True}),
    ],
)
def test_profile_prefers_exact_model_id(model_id: str, expected: dict) -> None:
    model = ChatBedrockConverse(model=model_id, region_name="us-west-2")
    assert model.profile == expected


@pytest.mark.parametrize(
    "model_id, system_messages",
    [("global.anthropic.claude-sonnet-5-5", True), ("openai.gpt-5.5", None)],
)
def test_profile_mid_conversation_support(
    model_id: str, system_messages: Optional[bool]
) -> None:
    model = ChatBedrockConverse(model=model_id, region_name="us-west-2")
    assert model.profile
    assert model.profile.get("mid_conversation_system_messages") is system_messages
    assert "mid_conversation_tools" not in model.profile


_MID = SystemMessage(content="Reply in French.")


@pytest.mark.parametrize(
    "messages, expected_roles, expected_system",
    [
        (
            [HumanMessage("Hi"), _MID, AIMessage("Bonjour"), HumanMessage("2+2?")],
            ["user", "system", "assistant", "user"],
            [],
        ),
        (
            [
                HumanMessage("Weather?"),
                AIMessage(
                    "",
                    tool_calls=[{"id": "t1", "name": "get_weather", "args": {}}],
                ),
                ToolMessage("Sunny", tool_call_id="t1"),
                _MID,
                AIMessage("Il fait beau."),
            ],
            ["user", "assistant", "user", "system", "assistant"],
            [],
        ),
        (
            [HumanMessage("Hi"), _MID],
            ["user"],
            [{"text": "Reply in French."}],
        ),
        # After an AI message: hoisted.
        (
            [HumanMessage("Hi"), AIMessage("Hello"), _MID, HumanMessage("2+2?")],
            ["user", "assistant", "user"],
            [{"text": "Reply in French."}],
        ),
    ],
)
def test__messages_to_bedrock_mid_conversation_system(
    messages: list, expected_roles: list, expected_system: list
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bedrock_messages, system = _messages_to_bedrock(
            [SystemMessage(content="Be helpful."), *messages],
            mid_conversation_system_messages=True,
        )
    assert [m["role"] for m in bedrock_messages] == expected_roles
    assert system == [{"text": "Be helpful."}, *expected_system]
    hoisted = [w for w in caught if "non-leading `SystemMessage`" in str(w.message)]
    assert len(hoisted) == (1 if expected_system else 0)


def test__messages_to_bedrock_mid_conversation_system_non_text_hoisted() -> None:
    """A system turn accepts only text and cache points, so others are hoisted."""
    image_system = SystemMessage(
        content=[
            {"type": "text", "text": "Describe it."},
            {"type": "image", "base64": "iVBORw0KGgo=", "mime_type": "image/png"},
        ]
    )
    with pytest.warns(UserWarning, match="non-leading `SystemMessage`"):
        bedrock_messages, system = _messages_to_bedrock(
            [HumanMessage("Hi"), image_system, AIMessage("Ok"), HumanMessage("Go")],
            mid_conversation_system_messages=True,
        )
    assert [m["role"] for m in bedrock_messages] == ["user", "assistant", "user"]
    assert [next(iter(block)) for block in system] == ["text", "image"]


def test__messages_to_bedrock_mid_conversation_system_cache_point() -> None:
    """A cache point in a system message stays with it in place."""
    cached = SystemMessage(
        content=[
            {"type": "text", "text": "Reply in French."},
            {"cachePoint": {"type": "default"}},
        ]
    )
    bedrock_messages, _ = _messages_to_bedrock(
        [HumanMessage("Hi"), cached, AIMessage("Bonjour"), HumanMessage("2+2?")],
        mid_conversation_system_messages=True,
    )
    assert bedrock_messages[1] == {
        "role": "system",
        "content": [{"text": "Reply in French."}, {"cachePoint": {"type": "default"}}],
    }


def test__messages_to_bedrock_mid_conversation_system_disabled() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bedrock_messages, system = _messages_to_bedrock(
            [HumanMessage("Hi"), _MID, AIMessage("Bonjour"), HumanMessage("2+2?")]
        )
    assert [m["role"] for m in bedrock_messages] == ["user", "assistant", "user"]
    assert system == [{"text": "Reply in French."}]


@pytest.mark.parametrize(
    "model_id, in_place",
    [("us.anthropic.claude-sonnet-5-5", True), ("openai.gpt-5.5", False)],
)
def test_mid_conversation_system_message_follows_profile(
    model_id: str, in_place: bool
) -> None:
    model = ChatBedrockConverse(model=model_id, region_name="us-west-2")
    assert model._mid_conversation_system_messages is in_place
    bedrock_messages, system = _messages_to_bedrock(
        [HumanMessage("Hi"), _MID, AIMessage("Bonjour"), HumanMessage("2+2?")],
        mid_conversation_system_messages=model._mid_conversation_system_messages,
    )
    roles = [m["role"] for m in bedrock_messages]
    assert ("system" in roles) is in_place
    assert (system == [{"text": "Reply in French."}]) is not in_place


def test_explicit_profile_keeps_mid_conversation_support() -> None:
    profile: ModelProfile = {
        "mid_conversation_system_messages": True,
        "mid_conversation_tools": True,
    }
    model = ChatBedrockConverse(
        model="global.anthropic.claude-sonnet-5-5",
        region_name="us-west-2",
        profile=profile,
    )
    assert model.profile == profile


def test_model_property_returns_model_id() -> None:
    model_id = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    from_alias = ChatBedrockConverse(model=model_id, region_name="us-west-2")
    assert from_alias.model == from_alias.model_id == model_id

    from_field = ChatBedrockConverse(model_id=model_id, region_name="us-west-2")  # type: ignore[call-arg]
    assert from_field.model == from_field.model_id == model_id


def test_model_property_tracks_model_id() -> None:
    model_id = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    model = ChatBedrockConverse(model=model_id, region_name="us-west-2")
    model.model_id = "foo.bar"
    assert model.model == "foo.bar"


def test_model_property_not_serialized() -> None:
    model_id = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    model = ChatBedrockConverse(model=model_id, region_name="us-west-2")
    serialized = model.model_dump(by_alias=True)
    # `model` is the existing alias of the `model_id` field, and the property
    # adds no additional serialized field.
    expected_keys = {
        field.alias or name
        for name, field in ChatBedrockConverse.model_fields.items()
        if not field.exclude
    }
    assert set(serialized) == expected_keys
    assert serialized["model"] == model_id


class GetWeather(BaseModel):
    """Get the current weather in a given location"""

    location: str = Field(..., description="The city and state, e.g. San Francisco, CA")


def test_anthropic_bind_tools_tool_choice() -> None:
    chat_model = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0", region_name="us-west-2"
    )  # type: ignore[call-arg]
    chat_model_with_tools = chat_model.bind_tools(
        [GetWeather], tool_choice={"tool": {"name": "GetWeather"}}
    )
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "tool": {"name": "GetWeather"}
    }
    chat_model_with_tools = chat_model.bind_tools(
        [GetWeather], tool_choice="GetWeather"
    )
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "tool": {"name": "GetWeather"}
    }
    chat_model_with_tools = chat_model.bind_tools([GetWeather], tool_choice="auto")
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "auto": {}
    }
    chat_model_with_tools = chat_model.bind_tools([GetWeather], tool_choice="any")
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "any": {}
    }


@pytest.mark.parametrize(
    "thinking_model",
    [
        "anthropic.claude-sonnet-4-5-20250929-v1:0",
        "anthropic.claude-sonnet-4-20250514-v1:0",
        "anthropic.claude-opus-4-20250514-v1:0",
        "anthropic.claude-haiku-4-5-20251001-v1:0",
    ],
)
def test_anthropic_thinking_bind_tools_tool_choice(thinking_model: str) -> None:
    chat_model = ChatBedrockConverse(
        model=thinking_model,
        region_name="us-west-2",
        additional_model_request_fields={
            "thinking": {"type": "enabled", "budget_tokens": 1024},
        },
    )
    # auto is directly supported
    chat_model_with_tools = chat_model.bind_tools([GetWeather], tool_choice="auto")
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "auto": {}
    }
    # any/tool are downgraded to auto with a warning when thinking is enabled
    import warnings as _warnings

    with _warnings.catch_warnings(record=True) as w:
        _warnings.simplefilter("always")
        chat_model_with_tools = chat_model.bind_tools([GetWeather], tool_choice="any")
        assert len(w) == 1
        assert "Downgrading to tool_choice='auto'" in str(w[0].message)
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "auto": {}
    }
    with _warnings.catch_warnings(record=True) as w:
        _warnings.simplefilter("always")
        chat_model_with_tools = chat_model.bind_tools(
            [GetWeather], tool_choice="GetWeather"
        )
        assert len(w) == 1
        assert "Downgrading to tool_choice='auto'" in str(w[0].message)
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "auto": {}
    }
    with _warnings.catch_warnings(record=True) as w:
        _warnings.simplefilter("always")
        chat_model_with_tools = chat_model.bind_tools(
            [GetWeather], tool_choice={"tool": {"name": "GetWeather"}}
        )
        assert len(w) == 1
        assert "Downgrading to tool_choice='auto'" in str(w[0].message)
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "auto": {}
    }


@pytest.mark.parametrize(
    "thinking_model",
    [
        "anthropic.claude-sonnet-4-6-20250929-v1:0",
        "anthropic.claude-opus-4-6-20250514-v1:0",
        "global.anthropic.claude-haiku-5-5",
    ],
)
def test_anthropic_adaptive_thinking_bind_tools_tool_choice(
    thinking_model: str,
) -> None:
    chat_model = ChatBedrockConverse(
        model=thinking_model,
        region_name="us-west-2",
        additional_model_request_fields={
            "thinking": {"type": "adaptive"},
        },
    )
    chat_model_with_tools = chat_model.bind_tools([GetWeather], tool_choice="auto")
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "auto": {}
    }
    for tool_choice in ("any", "GetWeather", {"tool": {"name": "GetWeather"}}):
        with pytest.warns(UserWarning, match="Downgrading to tool_choice='auto'"):
            chat_model_with_tools = chat_model.bind_tools(
                [GetWeather], tool_choice=tool_choice
            )
        assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
            "auto": {}
        }


@pytest.mark.parametrize(
    "model_id",
    [
        "global.anthropic.claude-opus-4-8",
        "us.anthropic.claude-sonnet-5",
        "global.anthropic.claude-fable-5",
    ],
)
def test_claude_5_adaptive_thinking_forced_tool_choice_allowed(
    model_id: str,
) -> None:
    chat_model = ChatBedrockConverse(
        model=model_id,
        region_name="us-west-2",
        additional_model_request_fields={
            "thinking": {"type": "adaptive"},
        },
    )
    assert chat_model.supports_tool_choice_values == ("auto", "any", "tool")
    chat_model_with_tools = chat_model.bind_tools([GetWeather], tool_choice="any")
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "any": {}
    }
    chat_model_with_tools = chat_model.bind_tools(
        [GetWeather], tool_choice="GetWeather"
    )
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "tool": {"name": "GetWeather"}
    }


def test_claude_fable_5_1_tool_choice_auto_only() -> None:
    chat_model = ChatBedrockConverse(
        model="us.anthropic.claude-fable-5-1", region_name="us-west-2"
    )
    assert chat_model.supports_tool_choice_values == ("auto",)


@pytest.mark.parametrize(
    "model_id",
    [
        "anthropic.claude-opus-5-5",
        "us.anthropic.claude-opus-5-5",
        "global.anthropic.claude-opus-5-5",
        "anthropic.claude-sonnet-5-5",
        "global.anthropic.claude-sonnet-5-5",
    ],
)
def test_claude_5_5_tool_choice_auto_only(model_id: str) -> None:
    chat_model = ChatBedrockConverse(model=model_id, region_name="us-west-2")
    assert chat_model.supports_tool_choice_values == ("auto",)
    with pytest.warns(match="structured output"):
        structured = chat_model.with_structured_output(GetWeather)
    bound_kwargs = cast(RunnableBinding, structured.first).kwargs  # type: ignore[attr-defined]
    assert bound_kwargs.get("tool_choice") is None


def test_amazon_bind_tools_tool_choice() -> None:
    chat_model = ChatBedrockConverse(
        model="us.amazon.nova-lite-v1:0", region_name="us-east-1"
    )  # type: ignore[call-arg]
    chat_model_with_tools = chat_model.bind_tools(
        [GetWeather], tool_choice="GetWeather"
    )
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "tool": {"name": "GetWeather"}
    }
    chat_model_with_tools = chat_model.bind_tools([GetWeather], tool_choice="auto")
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "auto": {}
    }
    chat_model_with_tools = chat_model.bind_tools([GetWeather], tool_choice="any")
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "any": {}
    }


@pytest.mark.parametrize(
    "model, should_support_auto",
    [
        ("us.meta.llama4-maverick-17b-instruct-v1:0", True),
        ("us.meta.llama3-3-70b-instruct-v1:0", True),
        ("us.meta.llama3-2-90b-instruct-v1:0", True),
        ("us.meta.llama3-2-1b-instruct-v1:0", False),
        ("us.meta.llama3-1-405b-instruct-v1:0", True),
        ("meta.llama3-70b-instruct-v1:0", False),
    ],
)
def test_llama_bind_tools_tool_choice_variants(
    model: str, should_support_auto: bool
) -> None:
    chat_model = ChatBedrockConverse(model=model, region_name="us-east-1")  # type: ignore[call-arg]

    if should_support_auto:
        chat_model_with_tools = chat_model.bind_tools([GetWeather], tool_choice="auto")
        assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
            "auto": {}
        }
        with pytest.raises(ValueError):
            chat_model.bind_tools([GetWeather], tool_choice="any")
        with pytest.raises(ValueError):
            chat_model.bind_tools([GetWeather], tool_choice="GetWeather")
    else:
        with pytest.raises(ValueError):
            chat_model.bind_tools([GetWeather], tool_choice="auto")
        with pytest.raises(ValueError):
            chat_model.bind_tools([GetWeather], tool_choice="any")
        with pytest.raises(ValueError):
            chat_model.bind_tools([GetWeather], tool_choice="GetWeather")


@pytest.mark.parametrize(
    "model,expected_values",
    [
        ("us.deepseek.r1-v1:0", ()),
        ("deepseek.v3-v1:0", ("auto", "any", "tool")),
        ("deepseek.v3.2", ("auto", "any", "tool")),
    ],
)
def test_deepseek_supports_tool_choice_values(
    model: str, expected_values: tuple[Literal["auto", "any", "tool"], ...]
) -> None:
    chat_model = ChatBedrockConverse(model=model, region_name="us-east-1")
    assert chat_model.supports_tool_choice_values == expected_values


def test_xai_supports_tool_choice_values() -> None:
    chat_model = ChatBedrockConverse(
        model="global.xai.grok-4.6", region_name="us-east-1"
    )
    assert chat_model.supports_tool_choice_values == ("auto", "any", "tool")


@pytest.mark.parametrize(
    "model, expected_values",
    [
        ("us.zai.glm-5.3", ("auto", "any", "tool")),
        ("global.zai.glm-5.3", ("auto", "any", "tool")),
        ("zai.glm-5", ("auto", "any", "tool")),
        ("zai.glm-4.7", ("auto", "any", "tool")),
        ("zai.glm-4.7-flash", ("auto", "any", "tool")),
    ],
)
def test_zai_glm_supports_tool_choice_values(
    model: str, expected_values: tuple[Literal["auto", "any", "tool"], ...]
) -> None:
    chat_model = ChatBedrockConverse(model=model, region_name="us-east-1")
    assert chat_model.supports_tool_choice_values == expected_values


@pytest.mark.parametrize(
    "model, expected_values",
    [
        ("us.openai.gpt-6-astra", ("auto", "any", "tool")),
        ("global.openai.gpt-5.6-terra", ("auto", "any", "tool")),
        ("openai.gpt-5.6-sol", ("auto", "any", "tool")),
        ("openai.gpt-oss-120b-1:0", ()),
    ],
)
def test_openai_supports_tool_choice_values(
    model: str, expected_values: tuple[Literal["auto", "any", "tool"], ...]
) -> None:
    chat_model = ChatBedrockConverse(model=model, region_name="us-east-1")
    assert chat_model.supports_tool_choice_values == expected_values


@pytest.mark.parametrize("model", ["us.amazon.ergo-1.0", "global.amazon.ergo-1.0"])
def test_amazon_ergo_supports_tool_choice_values(model: str) -> None:
    chat_model = ChatBedrockConverse(model=model, region_name="us-east-1")
    assert chat_model.supports_tool_choice_values == ("auto", "any", "tool")

    bound = chat_model.bind_tools([GetWeather], tool_choice="any")
    assert cast(RunnableBinding, bound).kwargs["tool_choice"] == {"any": {}}


def test_deepseek_r1_no_tool_choice_support() -> None:
    chat_model = ChatBedrockConverse(model="deepseek.r1-v1:0", region_name="us-east-1")  # type: ignore[call-arg]

    assert chat_model.supports_tool_choice_values == ()

    with pytest.raises(ValueError):
        chat_model.bind_tools([GetWeather], tool_choice="auto")

    with pytest.raises(ValueError):
        chat_model.bind_tools([GetWeather], tool_choice="any")

    with pytest.raises(ValueError):
        chat_model.bind_tools(
            [GetWeather], tool_choice={"tool": {"name": "GetWeather"}}
        )

    with pytest.raises(ValueError):
        chat_model.bind_tools([GetWeather], tool_choice="GetWeather")


@pytest.mark.parametrize("model", ["deepseek.v3-v1:0", "deepseek.v3.2"])
def test_deepseek_v3_bind_tools_tool_choice_variants(model: str) -> None:
    chat_model = ChatBedrockConverse(model=model, region_name="us-east-1")  # type: ignore[call-arg]

    chat_model_with_tools = chat_model.bind_tools([GetWeather], tool_choice="any")
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "any": {}
    }

    chat_model_with_tools = chat_model.bind_tools([GetWeather], tool_choice="auto")
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "auto": {}
    }

    chat_model_with_tools = chat_model.bind_tools(
        [GetWeather], tool_choice="GetWeather"
    )
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["tool_choice"] == {
        "tool": {"name": "GetWeather"}
    }


@pytest.mark.parametrize("model", ["deepseek.v3-v1:0", "deepseek.v3.2"])
def test_deepseek_v3_bind_tools_default_tool_choice(model: str) -> None:
    chat_model = ChatBedrockConverse(model=model, region_name="us-east-1")  # type: ignore[call-arg]

    chat_model_with_tools = chat_model.bind_tools([GetWeather])
    assert (
        cast(RunnableBinding, chat_model_with_tools).kwargs.get("tool_choice") is None
    )


_DEEPSEEK_REASONING = {"reasoning_effort": "high"}


@pytest.mark.parametrize("model", ["deepseek.v3-v1:0", "deepseek.v3.2"])
def test_deepseek_v3_reasoning_restricts_tool_choice_to_auto(model: str) -> None:
    chat_model = ChatBedrockConverse(
        model=model,
        region_name="us-east-1",
        additional_model_request_fields=_DEEPSEEK_REASONING,
    )  # type: ignore[call-arg]
    assert chat_model.supports_tool_choice_values == ("auto",)


def test_deepseek_v3_reasoning_downgrades_forced_tool_choice_to_auto() -> None:
    chat_model = ChatBedrockConverse(
        model="deepseek.v3.2",
        region_name="us-east-1",
        additional_model_request_fields=_DEEPSEEK_REASONING,
    )  # type: ignore[call-arg]

    with pytest.warns(UserWarning, match="Downgrading to tool_choice='auto'"):
        bound = chat_model.bind_tools([GetWeather], tool_choice="any")
    assert cast(RunnableBinding, bound).kwargs["tool_choice"] == {"auto": {}}

    with pytest.warns(UserWarning, match="Downgrading to tool_choice='auto'"):
        bound = chat_model.bind_tools([GetWeather], tool_choice="GetWeather")
    assert cast(RunnableBinding, bound).kwargs["tool_choice"] == {"auto": {}}


def test__messages_to_bedrock() -> None:
    messages = [
        SystemMessage(content="sys1"),
        SystemMessage(content=["sys2"]),
        SystemMessage(
            content=[
                {"text": "sys3"},
                {"type": "text", "text": "sys4"},
                {"guardContent": {"text": {"text": "sys5"}}},
                {"type": "guard_content", "text": "sys6"},
            ]
        ),
        HumanMessage(content="hu1"),
        HumanMessage(content=["hu2"]),
        AIMessage(content="ai1"),
        AIMessage(
            content="",
            tool_calls=[
                ToolCall(
                    name="tool1",
                    args={"arg1": "arg1"},
                    id="tool_call1",
                    type="tool_call",
                )
            ],
        ),
        AIMessage(
            content=[
                {
                    "toolUse": {
                        "toolUseId": "tool_call2",
                        "input": {"arg2": 2},
                        "name": "tool2",
                    }
                },
                {
                    "type": "tool_use",
                    "id": "tool_call3",
                    "input": {"arg3": ["a", "b"]},
                    "name": "tool3",
                },
            ]
        ),
        HumanMessage(
            content=[
                {"text": "hu3"},
                {
                    "toolResult": {
                        "toolUseId": "tool_call1",
                        "content": [{"text": "tool_res1"}],
                        "status": "success",
                    }
                },
                {
                    "type": "tool_result",
                    "tool_use_id": "tool_call2",
                    "is_error": True,
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": "data",
                            },
                        },
                    ],
                },
            ]
        ),
        ToolMessage(content="tool_res3", tool_call_id="tool_call3"),
        HumanMessage(
            content=[
                {"guardContent": {"text": {"text": "hu5"}}},
                {"type": "guard_content", "text": "hu6"},
            ]
        ),
        HumanMessage(
            content=[
                {
                    "type": "document",
                    "document": {
                        "format": "pdf",
                        "name": "doc1",
                        "source": {"bytes": b"doc1_data"},
                    },
                }
            ]
        ),
        HumanMessage(
            content=[
                {
                    "type": "image",
                    "image": {"format": "jpeg", "source": {"bytes": b"image_data"}},
                }
            ]
        ),
        HumanMessage(
            content=[
                {
                    "type": "video",
                    "video": {"format": "mp4", "source": {"bytes": b"video_data"}},
                }
            ]
        ),
        HumanMessage(
            content=[
                {
                    "type": "video",
                    "video": {
                        "format": "mp4",
                        "source": {"s3Location": {"uri": "s3_url"}},
                    },
                }
            ]
        ),
    ]
    expected_messages = [
        {"role": "user", "content": [{"text": "hu1"}, {"text": "hu2"}]},
        {
            "role": "assistant",
            "content": [
                {"text": "ai1"},
                {
                    "toolUse": {
                        "toolUseId": "tool_call2",
                        "input": {"arg2": 2},
                        "name": "tool2",
                    }
                },
                {
                    "toolUse": {
                        "toolUseId": "tool_call3",
                        "input": {"arg3": ["a", "b"]},
                        "name": "tool3",
                    }
                },
                {
                    "toolUse": {
                        "toolUseId": "tool_call1",
                        "input": {"arg1": "arg1"},
                        "name": "tool1",
                    }
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {"text": "hu3"},
                {
                    "toolResult": {
                        "toolUseId": "tool_call1",
                        "content": [{"text": "tool_res1"}],
                        "status": "success",
                    }
                },
                {
                    "toolResult": {
                        "toolUseId": "tool_call2",
                        "content": [
                            {
                                "image": {
                                    "format": "jpeg",
                                    "source": {
                                        "bytes": base64.b64decode(
                                            "data".encode("utf-8")
                                        )
                                    },
                                }
                            }
                        ],
                        "status": "error",
                    }
                },
                {
                    "toolResult": {
                        "toolUseId": "tool_call3",
                        "content": [{"text": "tool_res3"}],
                        "status": "success",
                    }
                },
                {"guardContent": {"text": {"text": "hu5"}}},
                {"guardContent": {"text": {"text": "hu6"}}},
                {
                    "document": {
                        "format": "pdf",
                        "name": "doc1",
                        "source": {"bytes": b"doc1_data"},
                    }
                },
                {"image": {"format": "jpeg", "source": {"bytes": b"image_data"}}},
                {"video": {"format": "mp4", "source": {"bytes": b"video_data"}}},
                {
                    "video": {
                        "format": "mp4",
                        "source": {"s3Location": {"uri": "s3_url"}},
                    }
                },
            ],
        },
    ]
    expected_system = [
        {"text": "sys1"},
        {"text": "sys2"},
        {"text": "sys3"},
        {"text": "sys4"},
        {"guardContent": {"text": {"text": "sys5"}}},
        {"guardContent": {"text": {"text": "sys6"}}},
    ]
    actual_messages, actual_system = _messages_to_bedrock(messages)
    assert expected_messages == actual_messages
    assert expected_system == actual_system


def test__messages_to_bedrock_ignores_foreign_function_call_block() -> None:
    messages = [
        HumanMessage(content="What is the weather in Paris?"),
        AIMessage(
            content=[
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_abc",
                    "name": "get_weather",
                    "arguments": '{"city": "Paris"}',
                }
            ],
            tool_calls=[
                ToolCall(
                    name="get_weather",
                    args={"city": "Paris"},
                    id="call_abc",
                    type="tool_call",
                )
            ],
        ),
        ToolMessage(content="Sunny", tool_call_id="call_abc"),
    ]

    actual_messages, actual_system = _messages_to_bedrock(messages)

    assert actual_messages == [
        {"role": "user", "content": [{"text": "What is the weather in Paris?"}]},
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "call_abc",
                        "input": {"city": "Paris"},
                        "name": "get_weather",
                    }
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "content": [{"text": "Sunny"}],
                        "toolUseId": "call_abc",
                        "status": "success",
                    }
                }
            ],
        },
    ]
    assert actual_system == []


def test__messages_to_bedrock_ignores_foreign_reasoning_block() -> None:
    messages = [
        HumanMessage(content="What is 2 + 2?"),
        AIMessage(
            content=[
                {
                    "type": "reasoning",
                    "reasoning": "Add the numbers.",
                    "extras": {"signature": "google-signature"},
                },
                {
                    "type": "non_standard",
                    "value": {"type": "provider_metadata", "data": "foreign"},
                },
                {"type": "text", "text": "4"},
            ],
            response_metadata={
                "output_version": "v1",
                "model_provider": "google_genai",
            },
        ),
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages == [
        {"role": "user", "content": [{"text": "What is 2 + 2?"}]},
        {"role": "assistant", "content": [{"text": "4"}]},
    ]


def test__messages_to_bedrock_v1_preserves_redacted_reasoning() -> None:
    """Encrypted reasoning survives v1 replay so the model can reuse it."""
    messages = [
        HumanMessage(content="What is 2 + 2?"),
        AIMessage(
            content=[
                {"type": "reasoning", "extras": {"redacted_content": b"rsn_opaque"}},
                {"type": "text", "text": "4"},
            ],
            response_metadata={
                "output_version": "v1",
                "model_provider": "bedrock_converse",
            },
        ),
    ]

    actual_messages, _ = _messages_to_bedrock(messages, model_id="openai.gpt-6-luna")

    assert actual_messages == [
        {"role": "user", "content": [{"text": "What is 2 + 2?"}]},
        {
            "role": "assistant",
            "content": [
                {"reasoningContent": {"redactedContent": b"rsn_opaque"}},
                {"text": "4"},
            ],
        },
    ]


_CLAUDE = "us.anthropic.claude-sonnet-5-5"
_LUNA = "us.openai.gpt-6-luna"
_CLAUDE_REASONING = {
    "type": "reasoning_content",
    "reasoning_content": {"text": "", "signature": "claude_signature"},
}
_CLAUDE_REASONING_V1 = {
    "type": "reasoning",
    "extras": {"signature": "claude_signature"},
}
_LUNA_REASONING = {
    "type": "reasoning_content",
    "reasoning_content": {"redacted_content": b"rsn_opaque"},
}
_LUNA_REASONING_V1 = {
    "type": "reasoning",
    "extras": {"redacted_content": b"rsn_opaque"},
}
_CLAUDE_REASONING_BEDROCK = {
    "reasoningContent": {"reasoningText": {"text": "", "signature": "claude_signature"}}
}
_LUNA_REASONING_BEDROCK = {"reasoningContent": {"redactedContent": b"rsn_opaque"}}


def _assistant_turn(
    reasoning: dict, text: str, *, model_name: Optional[str], v1: bool = False
) -> AIMessage:
    response_metadata: dict = {"model_provider": "bedrock_converse"}
    if model_name is not None:
        response_metadata["model_name"] = model_name
    if v1:
        response_metadata["output_version"] = "v1"
    return AIMessage(
        content=[reasoning, {"type": "text", "text": text}],
        response_metadata=response_metadata,
    )


def _replayed_assistant_content(
    message: AIMessage, *, model_id: str, provider: Optional[str] = None
) -> list:
    actual_messages, _ = _messages_to_bedrock(
        [HumanMessage(content="What is 2 + 2?"), message],
        model_id=model_id,
        provider=provider,
    )
    return actual_messages[1]["content"]


@pytest.mark.parametrize(
    ("reasoning", "source", "target", "v1"),
    [
        (_CLAUDE_REASONING, _CLAUDE, "openai.gpt-6-luna", False),
        (_CLAUDE_REASONING_V1, _CLAUDE, "openai.gpt-6-luna", True),
        (_LUNA_REASONING, _LUNA, "anthropic.claude-sonnet-5-5", False),
        (_LUNA_REASONING_V1, _LUNA, "anthropic.claude-sonnet-5-5", True),
    ],
)
def test__messages_to_bedrock_drops_reasoning_from_other_provider(
    reasoning: dict, source: str, target: str, v1: bool
) -> None:
    message = _assistant_turn(reasoning, "4", model_name=source, v1=v1)
    original_content = list(message.content)

    assert _replayed_assistant_content(message, model_id=target) == [{"text": "4"}]
    assert message.content == original_content


@pytest.mark.parametrize(
    ("reasoning", "source", "target", "v1", "expected"),
    [
        (
            _CLAUDE_REASONING,
            _CLAUDE,
            "anthropic.claude-sonnet-5",
            False,
            _CLAUDE_REASONING_BEDROCK,
        ),
        (
            _CLAUDE_REASONING_V1,
            _CLAUDE,
            "anthropic.claude-sonnet-5",
            True,
            _CLAUDE_REASONING_BEDROCK,
        ),
        (
            _LUNA_REASONING,
            _LUNA,
            "openai.gpt-5.6-luna",
            False,
            _LUNA_REASONING_BEDROCK,
        ),
        (
            _LUNA_REASONING_V1,
            _LUNA,
            "openai.gpt-5.6-luna",
            True,
            _LUNA_REASONING_BEDROCK,
        ),
    ],
)
def test__messages_to_bedrock_keeps_reasoning_from_same_provider(
    reasoning: dict, source: str, target: str, v1: bool, expected: dict
) -> None:
    message = _assistant_turn(reasoning, "4", model_name=source, v1=v1)

    assert _replayed_assistant_content(message, model_id=target) == [
        expected,
        {"text": "4"},
    ]


@pytest.mark.parametrize(
    "model_name",
    [None, "arn:aws:bedrock:us-east-1:123456789012:custom-model/abc"],
)
def test__messages_to_bedrock_keeps_reasoning_from_unknown_provider(
    model_name: Optional[str],
) -> None:
    message = _assistant_turn(_CLAUDE_REASONING, "4", model_name=model_name)

    assert _replayed_assistant_content(message, model_id="openai.gpt-6-luna") == [
        _CLAUDE_REASONING_BEDROCK,
        {"text": "4"},
    ]


def test__messages_to_bedrock_keeps_reasoning_for_unknown_target() -> None:
    message = _assistant_turn(_CLAUDE_REASONING, "4", model_name=_CLAUDE)
    arn = "arn:aws:bedrock:us-east-1:123456789012:custom-model/abc"

    assert _replayed_assistant_content(message, model_id=arn) == [
        _CLAUDE_REASONING_BEDROCK,
        {"text": "4"},
    ]


def test__messages_to_bedrock_explicit_provider_identifies_target() -> None:
    message = _assistant_turn(_CLAUDE_REASONING, "4", model_name=_CLAUDE)
    arn = "arn:aws:bedrock:us-east-1:123456789012:custom-model/abc"

    assert _replayed_assistant_content(message, model_id=arn, provider="openai") == [
        {"text": "4"}
    ]


def test__messages_to_bedrock_drops_foreign_reasoning_before_merging_turns() -> None:
    """Consecutive turns from different models are judged separately."""
    messages = [
        HumanMessage(content="What is 2 + 2?"),
        _assistant_turn(_CLAUDE_REASONING, "4", model_name=_CLAUDE),
        _assistant_turn(_LUNA_REASONING, "Still 4.", model_name=_LUNA),
    ]

    actual_messages, _ = _messages_to_bedrock(messages, model_id="openai.gpt-6-luna")

    assert actual_messages[1] == {
        "role": "assistant",
        "content": [{"text": "4"}, _LUNA_REASONING_BEDROCK, {"text": "Still 4."}],
    }


def test__messages_to_bedrock_keeps_tool_calls_when_dropping_reasoning() -> None:
    message = AIMessage(
        content=[_CLAUDE_REASONING],
        tool_calls=[
            {"id": "call_abc", "name": "get_weather", "args": {"city": "Paris"}}
        ],
        response_metadata={"model_provider": "bedrock_converse", "model_name": _CLAUDE},
    )

    assert _replayed_assistant_content(message, model_id="openai.gpt-6-luna") == [
        {
            "toolUse": {
                "toolUseId": "call_abc",
                "input": {"city": "Paris"},
                "name": "get_weather",
            }
        }
    ]


def test__messages_to_bedrock_preserves_ai_cache_point() -> None:
    """Preserve cache points when replaying normalized assistant history."""
    messages = [
        HumanMessage(content="What is 2 + 2?"),
        AIMessage(
            content=[
                {"type": "text", "text": "4"},
                {
                    "type": "non_standard",
                    "value": {"cachePoint": {"type": "default"}},
                },
            ]
        ),
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages == [
        {"role": "user", "content": [{"text": "What is 2 + 2?"}]},
        {
            "role": "assistant",
            "content": [
                {"text": "4"},
                {"cachePoint": {"type": "default"}},
            ],
        },
    ]


def test__messages_to_bedrock_splits_ai_combined_cache_point_block() -> None:
    """Split normalized values into valid single-member Bedrock blocks."""
    messages = [
        HumanMessage(content="What is 2 + 2?"),
        AIMessage(
            content=[
                {
                    "type": "non_standard",
                    "value": {"text": "4", "cachePoint": {"type": "default"}},
                },
            ]
        ),
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages == [
        {"role": "user", "content": [{"text": "What is 2 + 2?"}]},
        {
            "role": "assistant",
            "content": [
                {"text": "4"},
                {"cachePoint": {"type": "default"}},
            ],
        },
    ]


def test__messages_to_bedrock_preserves_ai_audio_block() -> None:
    """Keep Bedrock-native blocks not represented by a core content type."""
    messages = [
        HumanMessage(content="Play this audio."),
        AIMessage(
            content=[
                {
                    "type": "non_standard",
                    "value": {
                        "audio": {
                            "format": "wav",
                            "source": {"bytes": b"audio"},
                        }
                    },
                }
            ]
        ),
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages[1] == {
        "role": "assistant",
        "content": [
            {
                "audio": {
                    "format": "wav",
                    "source": {"bytes": b"audio"},
                }
            }
        ],
    }


def test__messages_to_bedrock_replaces_dropped_nested_tool_result_content() -> None:
    """Tool results remain valid when all nested content is unsupported."""
    messages = [
        HumanMessage(content="What is the weather in Paris?"),
        AIMessage(
            content=[
                {
                    "type": "tool_result",
                    "tool_use_id": "call_abc",
                    "content": [{"type": "foreign_provider_block"}],
                }
            ]
        ),
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages[1] == {
        "role": "assistant",
        "content": [
            {
                "toolResult": {
                    "toolUseId": "call_abc",
                    "content": [{"text": EMPTY_CONTENT}],
                    "status": "success",
                }
            }
        ],
    }


def _warnings_matching(
    caplog: pytest.LogCaptureFixture,
    substring: str = "Dropping unsupported content block",
) -> List[str]:
    """Return warnings whose message contains `substring`.

    The default separates the per-block drop warning from the warning about an
    assistant turn left with no usable content, which is unconditional.
    """
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and substring in record.getMessage()
    ]


def test__messages_to_bedrock_warns_once_per_dropped_block_type(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Silent content loss is surfaced, without warning on every replayed turn."""
    messages = [
        HumanMessage(content="Hello"),
        AIMessage(content=[{"type": "foreign_provider_block"}]),
        HumanMessage(content="Again"),
        AIMessage(content=[{"type": "foreign_provider_block"}]),
    ]

    with caplog.at_level(logging.WARNING, logger="langchain_aws"):
        _messages_to_bedrock(messages)

    warnings_logged = _warnings_matching(caplog)
    assert len(warnings_logged) == 1
    assert "foreign_provider_block" in warnings_logged[0]
    # Blocks can carry user data, so the warning names the block type only; the
    # block itself stays at debug level, out of default-level logs.
    assert "{'type': 'foreign_provider_block'}" not in warnings_logged[0]


def test__messages_to_bedrock_warns_per_distinct_non_standard_block(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Cross-provider blocks share a type, so dedupe keys off their payload."""
    messages = [
        HumanMessage(content="Hello"),
        AIMessage(
            content=[
                {"type": "non_standard", "value": {"type": "openai_annotation"}},
                {"type": "non_standard", "value": {"type": "google_grounding"}},
                {"type": "non_standard", "value": {"type": "openai_annotation"}},
            ]
        ),
    ]

    with caplog.at_level(logging.WARNING, logger="langchain_aws"):
        _messages_to_bedrock(messages)

    warnings_logged = _warnings_matching(caplog)
    assert len(warnings_logged) == 2
    assert "openai_annotation" in warnings_logged[0]
    assert "google_grounding" in warnings_logged[1]


def test__messages_to_bedrock_warns_when_assistant_turn_is_erased(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Losing a whole turn changes what the model sees, so always report it."""
    messages = [
        HumanMessage(content="Hello"),
        AIMessage(content=[{"type": "foreign_provider_block"}]),
        HumanMessage(content="Again"),
        AIMessage(content=[{"type": "foreign_provider_block"}]),
    ]

    with caplog.at_level(logging.WARNING, logger="langchain_aws"):
        _messages_to_bedrock(messages)

    erased = _warnings_matching(caplog, "has no content Bedrock can accept")
    # Reported for every erased turn, unlike the deduped per-block warning, and
    # naming the message so it can be found in a long replayed history.
    assert len(erased) == 2
    assert "index 1" in erased[0]
    assert "index 3" in erased[1]


def test__messages_to_bedrock_replaces_dropped_only_content() -> None:
    messages = [
        HumanMessage(content="Search for the weather."),
        AIMessage(
            content=[
                {
                    "type": "web_search_call",
                    "id": "search_1",
                    "status": "completed",
                }
            ]
        ),
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages == [
        {"role": "user", "content": [{"text": "Search for the weather."}]},
        {"role": "assistant", "content": [{"text": EMPTY_CONTENT}]},
    ]


@pytest.mark.parametrize(
    "message",
    [
        HumanMessage(content=[{"type": "foreign_provider_block"}]),
        SystemMessage(content=[{"type": "foreign_provider_block"}]),
        ToolMessage(
            content=[{"type": "foreign_provider_block"}],
            tool_call_id="call_abc",
        ),
    ],
)
def test__messages_to_bedrock_rejects_unsupported_non_ai_content(
    message: BaseMessage,
) -> None:
    with pytest.raises(ValueError, match="Unsupported content block type"):
        _messages_to_bedrock([message])


@pytest.mark.parametrize(
    "message",
    [
        HumanMessage(
            content=[{"type": "non_standard", "value": {"type": "provider_metadata"}}]
        ),
        SystemMessage(
            content=[{"type": "non_standard", "value": {"type": "provider_metadata"}}]
        ),
        ToolMessage(
            content=[{"type": "non_standard", "value": {"type": "provider_metadata"}}],
            tool_call_id="call_abc",
        ),
    ],
)
def test__messages_to_bedrock_passes_through_non_ai_non_standard(
    message: BaseMessage,
) -> None:
    """Only assistant turns are filtered; other roles keep the historic passthrough.

    A ToolMessage nests the block inside its toolResult, so compare on the
    serialized output rather than the top-level content list.
    """
    actual_messages, actual_system = _messages_to_bedrock([message])

    emitted = json.dumps(actual_system or actual_messages, default=str)
    assert '"type": "provider_metadata"' in emitted


@pytest.mark.parametrize(
    "value",
    [
        {"text": "4", "openaiAnnotations": [{"kind": "url"}]},
        {"cachePoint": {"type": "default"}, "geminiThought": "hidden"},
    ],
)
def test__messages_to_bedrock_drops_partially_native_ai_block(
    value: Dict[str, Any],
) -> None:
    """A payload is native only if *every* key is; a stray key taints the block.

    Forwarding one of these would reach Bedrock and fail validation, which is
    the crash this filtering exists to prevent.
    """
    messages: list[BaseMessage] = [
        AIMessage(content=[{"type": "non_standard", "value": value}])
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages == [
        {"role": "assistant", "content": [{"text": EMPTY_CONTENT}]}
    ]


@pytest.mark.parametrize("value", [{}, "a string", ["a", "list"], None, 7])
def test__messages_to_bedrock_drops_degenerate_ai_non_standard_value(
    value: Any,
) -> None:
    """Malformed payloads are dropped, not forwarded or raised on."""
    messages: list[BaseMessage] = [
        AIMessage(content=[{"type": "non_standard", "value": value}])
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages == [
        {"role": "assistant", "content": [{"text": EMPTY_CONTENT}]}
    ]


@pytest.mark.parametrize(
    "block",
    [
        # A `non_standard` block must carry its payload; one without `value` is
        # a bug in whatever built it, not another provider's content.
        {"type": "non_standard"},
        {"type": {"not": "a string"}},
        {"type": ["also", "not", "a", "string"]},
    ],
)
def test__messages_to_bedrock_rejects_malformed_ai_block(block: Dict[str, Any]) -> None:
    """Structurally broken blocks keep raising, even where dropping applies."""
    with pytest.raises(ValueError, match="Unsupported content block type"):
        _messages_to_bedrock([AIMessage(content=[block])])


def test__bedrock_content_block_keys_match_botocore() -> None:
    """Catch drift between the hardcoded allowlist and the service model.

    The allowlist is parametrized over itself elsewhere, which only catches
    someone deleting an entry. This catches the other direction: AWS adding a
    `ContentBlock` member, which would otherwise be silently dropped from
    assistant turns until someone noticed missing content.
    """
    service_model = botocore.session.get_session().get_service_model("bedrock-runtime")
    expected = {
        key
        for shape_name in ("ContentBlock", "ToolResultContentBlock")
        # `shape_for` is typed as returning the `Shape` base class; both of
        # these are structures, which is where `members` lives.
        for key in cast(StructureShape, service_model.shape_for(shape_name)).members
    }

    assert set(_BEDROCK_CONTENT_BLOCK_KEYS) == expected


@pytest.mark.parametrize("key", sorted(_BEDROCK_CONTENT_BLOCK_KEYS))
def test__messages_to_bedrock_preserves_every_native_block_key(key: str) -> None:
    """Every allowlisted key survives an assistant turn.

    Pins the allowlist against silent shrinkage: dropping a real `ContentBlock`
    member discards assistant content instead of sending it.
    """
    payload = {"marker": key}
    messages: list[BaseMessage] = [
        AIMessage(content=[{"type": "non_standard", "value": {key: payload}}])
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages == [{"role": "assistant", "content": [{key: payload}]}]


@pytest.mark.parametrize("block_type", ["tool_result", "server_tool_result"])
def test__messages_to_bedrock_drops_foreign_block_in_tool_results(
    block_type: str,
) -> None:
    """Both tool result branches propagate dropping into nested content."""
    messages: list[BaseMessage] = [
        AIMessage(
            content=[
                {
                    "type": block_type,
                    "tool_use_id": "call_abc",
                    "content": [
                        {"type": "text", "text": "Sunny"},
                        {"type": "foreign_provider_block"},
                    ],
                }
            ]
        ),
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages[0] == {
        "role": "assistant",
        "content": [
            {
                "toolResult": {
                    "toolUseId": "call_abc",
                    "content": [{"text": "Sunny"}],
                    "status": "success",
                }
            }
        ],
    }


@pytest.mark.parametrize("output_version", ["v0", "v1"])
@pytest.mark.parametrize(
    ("tool_name", "tool_input", "result_type", "result_content", "expected"),
    [
        pytest.param(
            "web_search",
            {"query": "python 3.14"},
            "web_search_tool_result",
            [
                {
                    "type": "web_search_result",
                    "url": "https://example.com/a",
                    "title": "What's new",
                    "encrypted_content": "abc",
                    "page_age": None,
                }
            ],
            [
                '[Called web_search with parameters: {"query": "python 3.14"}]',
                '[Tool output from web_search: [{"url": "https://example.com/a", '
                '"title": "What\'s new"}]]',
            ],
            id="web_search",
        ),
        pytest.param(
            "web_search",
            {"query": "python 3.14"},
            "web_search_tool_result",
            {"type": "web_search_tool_result_error", "error_code": "unavailable"},
            [
                '[Called web_search with parameters: {"query": "python 3.14"}]',
                '[Tool error from web_search: {"error_code": "unavailable"}]',
            ],
            id="web_search_error",
        ),
        pytest.param(
            "bash_code_execution",
            {"command": "echo 4"},
            "bash_code_execution_tool_result",
            {
                "type": "bash_code_execution_result",
                "stdout": "4\n",
                "stderr": "",
                "return_code": 0,
                "content": [],
            },
            [
                '[Called bash_code_execution with parameters: {"command": "echo 4"}]',
                '[Tool output from bash_code_execution: {"stdout": "4\\n", '
                '"return_code": 0}]',
            ],
            id="bash",
        ),
        pytest.param(
            "web_fetch",
            {"url": "https://example.com/a.pdf"},
            "web_fetch_tool_result",
            {
                "type": "web_fetch_result",
                "url": "https://example.com/a.pdf",
                "content": {
                    "type": "document",
                    "title": "A",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": "JVBERi0=",
                    },
                },
            },
            [
                "[Called web_fetch with parameters: "
                '{"url": "https://example.com/a.pdf"}]',
                '[Tool output from web_fetch: {"url": "https://example.com/a.pdf", '
                '"content": '
                '{"title": "A", "source": {"media_type": "application/pdf"}}}]',
            ],
            id="web_fetch_pdf",
        ),
    ],
)
def test__messages_to_bedrock_replays_foreign_server_tools_as_text(
    output_version: str,
    tool_name: str,
    tool_input: dict[str, Any],
    result_type: str,
    result_content: Any,
    expected: list[str],
) -> None:
    """Another provider's server tool call stays put; its result joins the user turn."""
    expected_call, expected_result = expected
    message = AIMessage(
        content=[
            {
                "type": "server_tool_use",
                "id": "srvtoolu_abc",
                "name": tool_name,
                "input": tool_input,
            },
            {
                "type": result_type,
                "tool_use_id": "srvtoolu_abc",
                "content": result_content,
            },
            {"type": "text", "text": "Done."},
        ],
        response_metadata={"model_provider": "anthropic"},
    )
    if output_version == "v1":
        message = message.model_copy(
            update={
                "content": message.content_blocks,
                "response_metadata": {
                    "model_provider": "anthropic",
                    "output_version": "v1",
                },
            }
        )
    messages: list[BaseMessage] = [
        HumanMessage("Look this up."),
        message,
        HumanMessage("Summarize that."),
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages == [
        {"role": "user", "content": [{"text": "Look this up."}]},
        {
            "role": "assistant",
            "content": [{"text": expected_call}, {"text": "Done."}],
        },
        {
            "role": "user",
            "content": [{"text": expected_result}, {"text": "Summarize that."}],
        },
    ]


def test__messages_to_bedrock_names_foreign_mcp_tool() -> None:
    """A remote MCP call is described by its own name, not the generic one."""
    messages: list[BaseMessage] = [
        AIMessage(
            content=[
                {
                    "type": "mcp_tool_use",
                    "id": "mcptoolu_abc",
                    "name": "get_weather",
                    "server_name": "weather",
                    "input": {"city_name": "Paris"},
                },
                {
                    "type": "mcp_tool_result",
                    "tool_use_id": "mcptoolu_abc",
                    "is_error": False,
                    "content": [{"type": "text", "text": "Sunny"}],
                },
            ],
            response_metadata={"model_provider": "anthropic"},
        )
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages[0]["content"] == [
        {"text": '[Called get_weather with parameters: {"city_name": "Paris"}]'},
    ]
    assert actual_messages[1] == {
        "role": "user",
        "content": [{"text": '[Tool output from get_weather: [{"text": "Sunny"}]]'}],
    }


def test__messages_to_bedrock_orders_foreign_result_after_tool_results() -> None:
    """Bedrock requires a turn's `toolResult` blocks before any other content."""
    messages: list[BaseMessage] = [
        HumanMessage("Weather in the capital of France?"),
        AIMessage(
            content=[
                {
                    "type": "server_tool_call",
                    "id": "srvtoolu_abc",
                    "name": "web_search",
                    "args": {"query": "capital of France"},
                },
                {
                    "type": "server_tool_result",
                    "tool_call_id": "srvtoolu_abc",
                    "status": "success",
                    "output": "Paris",
                },
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {"city": "Paris"},
                },
            ],
            tool_calls=[
                {"id": "toolu_1", "name": "get_weather", "args": {"city": "Paris"}}
            ],
        ),
        ToolMessage("Sunny", tool_call_id="toolu_1"),
        AIMessage("It is sunny."),
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert [message["role"] for message in actual_messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert actual_messages[1]["content"] == [
        {"text": '[Called web_search with parameters: {"query": "capital of France"}]'},
        {
            "toolUse": {
                "toolUseId": "toolu_1",
                "name": "get_weather",
                "input": {"city": "Paris"},
            }
        },
    ]
    assert actual_messages[2]["content"] == [
        {
            "toolResult": {
                "toolUseId": "toolu_1",
                "content": [{"text": "Sunny"}],
                "status": "success",
            }
        },
        {"text": "[Tool output from web_search: Paris]"},
    ]


def test__messages_to_bedrock_drops_unreadable_foreign_server_tool_result(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A result with only encrypted output is dropped with a warning."""
    messages: list[BaseMessage] = [
        AIMessage(
            content=[
                {
                    "type": "server_tool_result",
                    "tool_call_id": "srvtoolu_abc",
                    "status": "success",
                    "output": {"encrypted_stdout": "abc", "stderr": ""},
                },
                {"type": "text", "text": "Done."},
            ]
        )
    ]

    with caplog.at_level("WARNING"):
        actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages[0]["content"] == [{"text": "Done."}]
    assert "server_tool_result" in caplog.text


def test__lc_content_to_bedrock_rejects_foreign_server_tool_result() -> None:
    """Outside assistant turns, a foreign result is reported, not dropped."""
    block = {
        "type": "server_tool_result",
        "tool_call_id": "srvtoolu_abc",
        "status": "success",
        "output": [],
    }

    with pytest.raises(ValueError, match="Unsupported content block type"):
        _lc_content_to_bedrock([block])


def test__messages_to_bedrock_keeps_tool_calls_when_content_dropped() -> None:
    """Tool calls repopulate the turn, so no placeholder is needed."""
    messages: list[BaseMessage] = [
        AIMessage(
            content=[{"type": "foreign_provider_block"}],
            tool_calls=[
                {
                    "name": "get_weather",
                    "args": {"city": "Paris"},
                    "id": "call_abc",
                    "type": "tool_call",
                }
            ],
        ),
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages == [
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "call_abc",
                        "input": {"city": "Paris"},
                        "name": "get_weather",
                    }
                }
            ],
        }
    ]


def test__messages_to_bedrock_keeps_invalid_tool_call_for_error_result() -> None:
    """An error result must retain its Bedrock tool-use block on replay."""
    tool_call_id = "toolu_invalid"
    invalid_tool_call = {
        "type": "invalid_tool_call",
        "id": tool_call_id,
        "name": "get_weather",
        "args": '{"location":',
        "error": "Failed to parse tool call arguments as JSON",
    }
    messages: list[BaseMessage] = [
        HumanMessage("Check the weather"),
        AIMessage(
            content=[invalid_tool_call],
            invalid_tool_calls=[invalid_tool_call],
        ),
        ToolMessage(
            "Tool call arguments were malformed.",
            tool_call_id=tool_call_id,
            status="error",
        ),
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages[1] == {
        "role": "assistant",
        "content": [
            {
                "toolUse": {
                    "toolUseId": tool_call_id,
                    "name": "get_weather",
                    "input": {},
                }
            }
        ],
    }
    assert actual_messages[2]["content"][0]["toolResult"] == {
        "toolUseId": tool_call_id,
        "content": [{"text": "Tool call arguments were malformed."}],
        "status": "error",
    }


def test__messages_to_bedrock_drops_unidentified_invalid_tool_call() -> None:
    """Incomplete invalid calls must not become malformed Bedrock tool uses."""
    invalid_tool_call = {
        "type": "invalid_tool_call",
        "id": None,
        "name": "get_weather",
        "args": '{"location":',
        "error": "Failed to parse tool call arguments as JSON",
    }

    actual_messages, _ = _messages_to_bedrock(
        [
            AIMessage(
                content=[invalid_tool_call],
                invalid_tool_calls=[invalid_tool_call],
            )
        ]
    )

    assert actual_messages == [
        {"role": "assistant", "content": [{"text": EMPTY_CONTENT}]}
    ]


def test__messages_to_bedrock_replays_streamed_tool_use_with_invalid_json() -> None:
    """A streamed tool call whose arguments are not valid JSON must replay.

    With the ``fine-grained-tool-streaming`` beta Bedrock does not validate tool
    input, so the model can send e.g. an unquoted string. The streamed message keeps
    that raw text in its ``tool_use`` block; replaying it must not raise.
    """
    raw = '{"patterns": stand.?alone|incremental}'
    events: list[dict[str, Any]] = [
        {
            "contentBlockStart": {
                "contentBlockIndex": 0,
                "start": {"toolUse": {"toolUseId": "toolu_1", "name": "grep"}},
            }
        },
        *(
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"toolUse": {"input": raw[i : i + 8]}},
                }
            }
            for i in range(0, len(raw), 8)
        ),
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {"messageStop": {"stopReason": "tool_use"}},
    ]
    chunks = [c for c in map(_parse_stream_event, events) if c is not None]
    message = chunks[0]
    for chunk in chunks[1:]:
        message += chunk
    assert isinstance(message, AIMessageChunk)
    assert message.tool_calls == []
    assert [tc["id"] for tc in message.invalid_tool_calls] == ["toolu_1"]

    actual_messages, _ = _messages_to_bedrock(
        [
            HumanMessage("Search the skills"),
            message,
            ToolMessage(
                json.dumps({"INVALID_JSON": raw}),
                tool_call_id="toolu_1",
                status="error",
            ),
        ]
    )

    assert actual_messages[1] == {
        "role": "assistant",
        "content": [{"toolUse": {"toolUseId": "toolu_1", "name": "grep", "input": {}}}],
    }
    assert actual_messages[2]["content"][0]["toolResult"]["toolUseId"] == "toolu_1"


def test__messages_to_bedrock_keeps_cache_point_only_tool_result_valid() -> None:
    """Cache points move outside the toolResult, which must not be left empty."""
    messages: list[BaseMessage] = [
        ToolMessage(
            content=[{"cachePoint": {"type": "default"}}],
            tool_call_id="call_abc",
            status="success",
        ),
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages == [
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "content": [{"text": EMPTY_CONTENT}],
                        "toolUseId": "call_abc",
                        "status": "success",
                    }
                },
                {"cachePoint": {"type": "default"}},
            ],
        }
    ]


@pytest.mark.parametrize(
    "provider, hoisted",
    [
        ("openai", True),
        ("xai", True),
        ("anthropic", False),
        ("meta", False),
        (None, False),
    ],
)
def test__messages_to_bedrock_tool_result_image_placement(
    provider: Optional[str], hoisted: bool
) -> None:
    """Images move after the toolResult for providers that reject them inside it."""
    image = {"image": {"format": "png", "source": {"bytes": b"png"}}}
    messages: list[BaseMessage] = [
        ToolMessage(content=[image], tool_call_id="call_abc", status="success"),
    ]

    actual_messages, _ = _messages_to_bedrock(messages, provider=provider)

    tool_result = {"toolUseId": "call_abc", "status": "success"}
    if hoisted:
        expected = [
            {"toolResult": {"content": [{"text": EMPTY_CONTENT}], **tool_result}},
            image,
        ]
    else:
        expected = [{"toolResult": {"content": [image], **tool_result}}]
    assert actual_messages == [{"role": "user", "content": expected}]


def test__messages_to_bedrock_leaves_empty_system_content_empty() -> None:
    """The tool result placeholder must not leak into the system prompt.

    An unsigned reasoning block contributes nothing; a system message built only
    from one should stay empty rather than gain a stray `EMPTY_CONTENT` block.
    """
    messages = [
        SystemMessage(content=[{"type": "thinking", "thinking": "unsigned"}]),
        HumanMessage(content="Hi"),
    ]

    _, actual_system = _messages_to_bedrock(messages)

    assert actual_system == []


def test_messages_to_bedrock_with_cache_point() -> None:
    messages = [
        HumanMessage(content=["Hello!", {"cachePoint": {"type": "default"}}]),
        ToolMessage(
            content=[
                {"type": "text", "text": "Tool response"},
                {"cachePoint": {"type": "default"}},
            ],
            tool_call_id="tool-123",
            status="success",
        ),
    ]

    actual_messages, actual_system = _messages_to_bedrock(messages)
    expected_messages = [
        {
            "role": "user",
            "content": [
                {"text": "Hello!"},
                {"cachePoint": {"type": "default"}},
                {
                    "toolResult": {
                        "content": [{"text": "Tool response"}],
                        "status": "success",
                        "toolUseId": "tool-123",
                    }
                },
                {"cachePoint": {"type": "default"}},
            ],
        }
    ]
    assert expected_messages == actual_messages
    assert [] == actual_system


def test__messages_to_bedrock_empty_list() -> None:
    messages: List[BaseMessage] = []
    actual_messages, actual_system = _messages_to_bedrock(messages)

    expected_messages: List[Dict] = [{"role": "user", "content": [{"text": "."}]}]
    expected_system: List[Dict] = []

    assert expected_messages == actual_messages
    assert expected_system == actual_system


def test__messages_to_bedrock_system_only() -> None:
    messages: List[BaseMessage] = [
        SystemMessage(content="You are a helpful assistant.")
    ]
    actual_messages, actual_system = _messages_to_bedrock(messages)

    expected_messages: List[Dict] = [{"role": "user", "content": [{"text": "."}]}]
    expected_system: List[Dict] = [{"text": "You are a helpful assistant."}]

    assert expected_messages == actual_messages
    assert expected_system == actual_system


def test__bedrock_to_lc() -> None:
    bedrock: List[Dict] = [
        {"text": "text1"},
        {
            "toolUse": {
                "toolUseId": "tool_call1",
                "input": {"arg1": "val1"},
                "name": "tool1",
            }
        },
        {"image": {"format": "jpeg", "source": {"bytes": b"data"}}},
        {
            "toolResult": {
                "toolUseId": "tool_call1",
                "content": [
                    {"text": "tool_text1"},
                    {"image": {"format": "png", "source": {"bytes": b"tool_img"}}},
                    {"json": {"output": [1, 2, 3]}},
                ],
            }
        },
        {"video": {"format": "mp4", "source": {"bytes": b"video_data"}}},
        {"video": {"format": "mp4", "source": {"s3Location": {"uri": "video_data"}}}},
    ]
    expected = [
        {"type": "text", "text": "text1"},
        {
            "type": "tool_use",
            "id": "tool_call1",
            "input": {"arg1": "val1"},
            "name": "tool1",
        },
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.b64encode(b"data").decode("utf-8"),
            },
        },
        {
            "type": "tool_result",
            "tool_use_id": "tool_call1",
            "content": [
                {"type": "text", "text": "tool_text1"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.b64encode(b"tool_img").decode("utf-8"),
                    },
                },
                {"type": "json", "json": {"output": [1, 2, 3]}},
            ],
            "is_error": False,
        },
        {
            "type": "video",
            "source": {
                "type": "base64",
                "media_type": "video/mp4",
                "data": base64.b64encode(b"video_data").decode("utf-8"),
            },
        },
        {
            "type": "video",
            "source": {
                "type": "s3Location",
                "media_type": "video/mp4",
                "data": {"uri": "video_data"},
            },
        },
    ]
    actual = _bedrock_to_lc(bedrock)
    assert expected == actual


@pytest.mark.parametrize(
    ("block_type", "field"),
    [("tool_use", "input"), ("server_tool_use", "input"), ("tool_call", "args")],
)
def test__messages_to_bedrock_keeps_tool_argument_keys(
    block_type: str, field: str
) -> None:
    # Content-only histories have no separate AIMessage.tool_calls to restore args.
    args = {"order_id": "A1", "orderId": "B2", "items": [{"unit_price": 3}]}
    block = {"type": block_type, "id": "call_1", "name": "lookup", field: args}

    messages, _ = _messages_to_bedrock([AIMessage(content=[block])])

    assert messages[0]["content"] == [
        {"toolUse": {"toolUseId": "call_1", "name": "lookup", "input": args}}
    ]


def test__messages_to_bedrock_keeps_native_tool_use_argument_keys() -> None:
    args = {"order_id": "A1", "orderId": "B2", "items": [{"unit_price": 3}]}
    block = {"toolUse": {"toolUseId": "call_1", "name": "lookup", "input": args}}

    messages, _ = _messages_to_bedrock([AIMessage(content=[block])])

    assert messages[0]["content"] == [block]


_TOOL_RESULT_DATA = {
    "order_id": "A1",
    "shipTo": {"postal_code": "98101"},
    "line_items": [{"unit_price": 3}],
}


def test__messages_to_bedrock_keeps_tool_result_json_keys() -> None:
    messages = [
        HumanMessage(content="Where is order A1?"),
        AIMessage(
            content="",
            tool_calls=[
                ToolCall(
                    name="get_order",
                    args={"order_id": "A1"},
                    id="tool_call1",
                    type="tool_call",
                ),
                ToolCall(
                    name="get_order",
                    args={"order_id": "A1"},
                    id="tool_call2",
                    type="tool_call",
                ),
            ],
        ),
        ToolMessage(
            content=[{"type": "json", "json": _TOOL_RESULT_DATA}],
            tool_call_id="tool_call1",
        ),
        HumanMessage(
            content=[
                {
                    "type": "tool_result",
                    "tool_use_id": "tool_call2",
                    "content": [{"json": _TOOL_RESULT_DATA}],
                }
            ]
        ),
    ]

    actual_messages, _ = _messages_to_bedrock(messages)

    assert actual_messages[2]["content"] == [
        {
            "toolResult": {
                "content": [{"json": _TOOL_RESULT_DATA}],
                "toolUseId": "tool_call1",
                "status": "success",
            }
        },
        {
            "toolResult": {
                "toolUseId": "tool_call2",
                "content": [{"json": _TOOL_RESULT_DATA}],
                "status": "success",
            }
        },
    ]


def test_invoke_sends_tool_result_json_keys_unchanged() -> None:
    from langchain_core.tools import tool

    @tool
    def get_order(order_id: str) -> list:
        """Look up an order."""
        return [{"type": "json", "json": _TOOL_RESULT_DATA}]

    tool_call = ToolCall(
        name="get_order", args={"order_id": "A1"}, id="tool_call1", type="tool_call"
    )
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    }
    llm = ChatBedrockConverse(
        client=mocked_client,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
    )

    llm.bind_tools([get_order]).invoke(
        [
            HumanMessage(content="Where is order A1?"),
            AIMessage(content="", tool_calls=[tool_call]),
            get_order.invoke(tool_call),
        ]
    )

    sent = mocked_client.converse.call_args.kwargs["messages"]
    assert sent[2]["content"][0]["toolResult"]["content"] == [
        {"json": _TOOL_RESULT_DATA}
    ]


_CAMEL_SNAKE = [
    ("text", "text"),
    ("toolUseId", "tool_use_id"),
]


@pytest.mark.parametrize(["camel", "snake"], _CAMEL_SNAKE)
def test__snake_to_camel(camel: str, snake: str) -> None:
    assert _snake_to_camel(snake) == camel


@pytest.mark.parametrize(["camel", "snake"], _CAMEL_SNAKE)
def test__camel_to_snake(camel: str, snake: str) -> None:
    assert _camel_to_snake(camel) == snake


_CAMEL_DICT = {"toolUse": {"toolUseId": "fooBar"}}
_SNAKE_DICT = {"tool_use": {"tool_use_id": "fooBar"}}


def test__camel_to_snake_keys() -> None:
    assert _camel_to_snake_keys(_CAMEL_DICT) == _SNAKE_DICT


def test__snake_to_camel_keys() -> None:
    assert _snake_to_camel_keys(_SNAKE_DICT) == _CAMEL_DICT


def test__format_openai_image_url() -> None: ...


def test_standard_tracing_params() -> None:
    llm = ChatBedrockConverse(
        model="foo", temperature=0.1, max_tokens=10, region_name="us-west-2"
    )
    ls_params = llm._get_ls_params()
    assert ls_params == {
        "ls_provider": "amazon_bedrock",
        "ls_model_type": "chat",
        "ls_model_name": "foo",
        "ls_temperature": 0.1,
        "ls_max_tokens": 10,
        "ls_invocation_params": {
            "provider": "foo",
            "region_name": "us-west-2",
        },
    }


def test_invocation_params_includes_model() -> None:
    llm = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-5", region_name="us-west-2"
    )
    assert llm._get_invocation_params()["model"] == "us.anthropic.claude-sonnet-5"


def test_invocation_params_model_prefers_base_model_id() -> None:
    llm = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-5",
        base_model_id="anthropic.claude-sonnet-5",  # type: ignore[call-arg]
        region_name="us-west-2",
    )
    assert llm._get_invocation_params()["model"] == "anthropic.claude-sonnet-5"


@pytest.mark.parametrize(
    "model_id, base_model",
    [
        ("ca.amazon.nova-lite-v1:0", "amazon.nova-lite-v1:0"),
        ("in.anthropic.claude-opus-5", "anthropic.claude-opus-5"),
        ("in.moonshotai.kimi-k3", "moonshotai.kimi-k3"),
        ("us.anthropic.claude-sonnet-5", "anthropic.claude-sonnet-5"),
        ("anthropic.claude-sonnet-5", "anthropic.claude-sonnet-5"),
    ],
)
def test_get_base_model_strips_geo_prefix(model_id: str, base_model: str) -> None:
    llm = ChatBedrockConverse(model=model_id, region_name="us-west-2")
    assert llm._get_base_model() == base_model
    assert llm.provider == base_model.split(".")[0]


@pytest.mark.parametrize(
    "model_id, disable_streaming",
    [
        ("us.anthropic.claude-haiku-4-5-20251001-v1:0", False),
        ("us.anthropic.claude-sonnet-4-20250514-v1:0", False),
        ("us.anthropic.claude-opus-4-20250514-v1:0", False),
        ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", False),
        ("global.anthropic.claude-opus-5", False),
        ("global.anthropic.claude-haiku-5-5", False),
        ("us.anthropic.claude-sonnet-5", False),
        ("us.anthropic.claude-fable-5", False),
        ("us.anthropic.claude-3-haiku-20240307-v1:0", False),
        ("cohere.command-r-v1:0", False),
        ("meta.llama3-1-405b-instruct-v1:0", "tool_calling"),
        ("us.meta.llama3-3-70b-instruct-v1:0", "tool_calling"),
        ("us.amazon.nova-lite-v1:0", False),
        ("us.amazon.nova-2-lite-v1:0", False),
        ("us.amazon.ergo-1.0", False),
        ("global.amazon.ergo-1.0", False),
        ("us.amazon.nonstreaming-model-v1:0", True),
        ("us.deepseek.r1-v1:0", "tool_calling"),
        ("deepseek.v3-v1:0", False),
        ("openai.gpt-oss-120b-1:0", False),
        ("openai.gpt-oss-20b-1:0", False),
        ("us.openai.gpt-5.6-terra", False),
        ("global.openai.gpt-5.6-sol", False),
        ("us.openai.gpt-6-astra", False),
        ("qwen.qwen3-32b-v1:0", False),
        ("moonshotai.kimi-k2.5", False),
        ("moonshot.kimi-k2-thinking", False),
        ("xai.grok-4.6", False),
        ("us.zai.glm-5.3", False),
        ("zai.glm-4.7", False),
        ("in.anthropic.claude-opus-5", False),
        ("ca.amazon.nova-lite-v1:0", False),
        ("in.moonshotai.kimi-k3", False),
    ],
)
def test_set_disable_streaming(
    model_id: str, disable_streaming: Union[bool, str]
) -> None:
    llm = ChatBedrockConverse(model=model_id, region_name="us-west-2")
    assert llm.disable_streaming == disable_streaming


@pytest.mark.parametrize(
    "model_id, model_kwargs, expect_warning",
    [
        ("us.amazon.nonstreaming-model-v1:0", {}, True),
        ("us.anthropic.claude-sonnet-5", {}, False),
        ("us.amazon.nonstreaming-model-v1:0", {"disable_streaming": False}, False),
    ],
)
def test_set_disable_streaming_warning(
    model_id: str,
    model_kwargs: dict,
    expect_warning: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="langchain_aws"):
        ChatBedrockConverse(model=model_id, region_name="us-west-2", **model_kwargs)
    warnings_emitted = [
        r
        for r in caplog.records
        if "Streaming disabled" in r.message and "disable_streaming=False" in r.message
    ]
    assert bool(warnings_emitted) == expect_warning


def test_streaming_init_param() -> None:
    model_id = "anthropic.claude-sonnet-4-6"

    llm = ChatBedrockConverse(
        model=model_id,
        region_name="us-west-2",
        streaming=True,
    )
    assert llm.streaming is True
    assert "streaming" not in (llm.additional_model_request_fields or {})

    # Unset -> defaults to False (Core then falls back to its default behavior).
    default = ChatBedrockConverse(
        model=model_id,
        region_name="us-west-2",
    )
    assert default.streaming is False


def test__extract_response_metadata() -> None:
    response = {
        "ResponseMetadata": {
            "RequestId": "xxxxxx",
            "HTTPStatusCode": 200,
            "HTTPHeaders": {
                "date": "Wed, 06 Nov 2024 23:28:31 GMT",
                "content-type": "application/json",
                "content-length": "212",
                "connection": "keep-alive",
                "x-amzn-requestid": "xxxxx",
            },
            "RetryAttempts": 0,
        },
        "stopReason": "end_turn",
        "metrics": {"latencyMs": 191},
    }
    response_metadata = _extract_response_metadata(response)
    assert response_metadata["metrics"]["latencyMs"] == [191]


def test__extract_usage_metadata_with_prompt_caching() -> None:
    response = {
        "usage": {
            "inputTokens": 2,
            "outputTokens": 316,
            "totalTokens": 3148,
            "cacheReadInputTokens": 2830,
            "cacheWriteInputTokens": 0,
        }
    }

    usage_metadata = _extract_usage_metadata(response)

    assert usage_metadata["input_tokens"] == 2832
    assert usage_metadata["output_tokens"] == 316
    assert usage_metadata["total_tokens"] == 3148
    assert usage_metadata["input_token_details"] == {
        "cache_read": 2830,
        "cache_creation": 0,
    }


def test__extract_usage_metadata_with_per_ttl_cache_details() -> None:
    """Test that cacheDetails per-TTL breakdown populates ephemeral_* keys."""
    response = {
        "usage": {
            "inputTokens": 100,
            "outputTokens": 50,
            "totalTokens": 850,
            "cacheReadInputTokens": 200,
            "cacheWriteInputTokens": 500,
            "cacheDetails": [
                {"inputTokens": 300, "ttl": "5m"},
                {"inputTokens": 200, "ttl": "1h"},
            ],
        }
    }

    usage_metadata = _extract_usage_metadata(response)

    assert usage_metadata["input_tokens"] == 800  # 100 + 200 + 500
    assert usage_metadata["output_tokens"] == 50
    assert usage_metadata["total_tokens"] == 850
    assert usage_metadata["input_token_details"]["cache_read"] == 200
    # cache_creation zeroed when per-TTL breakdown present (avoids double-counting)
    assert usage_metadata["input_token_details"]["cache_creation"] == 0
    assert usage_metadata["input_token_details"]["ephemeral_5m_input_tokens"] == 300  # type: ignore[typeddict-item]
    assert usage_metadata["input_token_details"]["ephemeral_1h_input_tokens"] == 200  # type: ignore[typeddict-item]


def test__extract_usage_metadata_without_cache_details() -> None:
    """Test that missing cacheDetails doesn't break existing behavior."""
    response = {
        "usage": {
            "inputTokens": 100,
            "outputTokens": 50,
            "totalTokens": 150,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokens": 0,
        }
    }

    usage_metadata = _extract_usage_metadata(response)

    assert usage_metadata["input_tokens"] == 100
    assert usage_metadata["output_tokens"] == 50
    assert usage_metadata["input_token_details"] == {
        "cache_read": 0,
        "cache_creation": 0,
    }
    # ephemeral_* keys should not be present when cacheDetails is absent
    assert "ephemeral_5m_input_tokens" not in usage_metadata["input_token_details"]
    assert "ephemeral_1h_input_tokens" not in usage_metadata["input_token_details"]


def test__extract_usage_metadata_with_single_ttl_cache_details() -> None:
    """Test that only non-zero TTL keys are added."""
    response = {
        "usage": {
            "inputTokens": 100,
            "outputTokens": 50,
            "totalTokens": 450,
            "cacheReadInputTokens": 50,
            "cacheWriteInputTokens": 300,
            "cacheDetails": [
                {"inputTokens": 300, "ttl": "5m"},
                # No 1h entries
            ],
        }
    }

    usage_metadata = _extract_usage_metadata(response)

    assert usage_metadata["input_tokens"] == 450  # 100 + 50 + 300
    assert usage_metadata["output_tokens"] == 50
    assert usage_metadata["input_token_details"]["cache_read"] == 50
    # cache_creation is zeroed when per-TTL breakdown is present
    assert usage_metadata["input_token_details"]["cache_creation"] == 0
    # Only 5m key should be present (non-zero)
    assert usage_metadata["input_token_details"]["ephemeral_5m_input_tokens"] == 300  # type: ignore[typeddict-item]
    # 1h key should NOT be present (zero value)
    assert "ephemeral_1h_input_tokens" not in usage_metadata["input_token_details"]


def test__extract_usage_metadata_with_malformed_cache_details() -> None:
    """Test that malformed cacheDetails entries are handled gracefully."""
    response = {
        "usage": {
            "inputTokens": 100,
            "outputTokens": 50,
            "totalTokens": 650,
            "cacheReadInputTokens": 200,
            "cacheWriteInputTokens": 300,
            "cacheDetails": [
                {"inputTokens": 100, "ttl": "5m"},
                {"ttl": "5m"},  # Missing inputTokens - should default to 0
                {"inputTokens": 50, "ttl": "1h"},
            ],
        }
    }

    usage_metadata = _extract_usage_metadata(response)

    assert usage_metadata["input_tokens"] == 600  # 100 + 200 + 300
    assert usage_metadata["output_tokens"] == 50
    assert usage_metadata["input_token_details"]["cache_read"] == 200
    # cache_creation zeroed when per-TTL breakdown present (avoids double-counting)
    assert usage_metadata["input_token_details"]["cache_creation"] == 0
    # 100 from first entry, 0 from second entry (missing inputTokens)
    assert usage_metadata["input_token_details"]["ephemeral_5m_input_tokens"] == 100  # type: ignore[typeddict-item]
    assert usage_metadata["input_token_details"]["ephemeral_1h_input_tokens"] == 50  # type: ignore[typeddict-item]


@mock.patch.dict(os.environ, {"AWS_REGION": "us-west-1"})
def test_chat_bedrock_converse_different_regions() -> None:
    region = "ap-south-2"
    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0", region_name=region
    )
    assert llm.region_name == region


def test__bedrock_to_lc_anthropic_reasoning() -> None:
    bedrock_content: List[Dict[str, Any]] = [
        # Expected LC format for non-reasoning block
        {"text": "Thought text"},
        # Invoke format with reasoning_text
        {
            "reasoning_content": {
                "reasoning_text": {"text": "Thought text", "signature": "sig"}
            }
        },
        # Streaming format with text only
        {"reasoning_content": {"text": "Thought text"}},
        # Streaming format with signature only
        {"reasoning_content": {"signature": "sig"}},
        # Expected LC format for reasoning with no text
        {"reasoning_content": {"reasoning_text": {"text": "", "signature": "sig"}}},
        # Expected LC format for reasoning with no signature
        {
            "reasoning_content": {
                "reasoning_text": {"text": "Another reasoning block", "signature": ""}
            }
        },
    ]

    expected_lc = [
        # Expected LC format for non-reasoning block
        {"type": "text", "text": "Thought text"},
        # Expected LC format for invoke reasoning_text
        {
            "type": "reasoning_content",
            "reasoning_content": {
                "text": "Thought text",
                "signature": "sig",
            },
        },
        # Expected LC format for streaming text
        {
            "type": "reasoning_content",
            "reasoning_content": {"text": "Thought text"},
        },
        # Expected LC format for streaming signature
        {
            "type": "reasoning_content",
            "reasoning_content": {"signature": "sig"},
        },
        # Expected LC format for reasoning with no text
        {
            "type": "reasoning_content",
            "reasoning_content": {"text": "", "signature": "sig"},
        },
        # Expected LC format for reasoning with no signature
        {
            "type": "reasoning_content",
            "reasoning_content": {
                "text": "Another reasoning block",
                "signature": "",
            },
        },
    ]

    actual = _bedrock_to_lc(bedrock_content)
    assert expected_lc == actual


def test__bedrock_to_lc_nova_reasoning_content() -> None:
    """Test parsing Nova's reasoningContent format."""
    bedrock_content: List[Dict[str, Any]] = [
        # Nova's reasoningContent format
        {
            "reasoningContent": {
                "reasoningText": {
                    "text": "I need to search for information about the Nobel Prize..."
                }
            }
        },
        # System tool use block
        {
            "toolUse": {
                "toolUseId": "tool_123",
                "name": "nova_grounding",
                "input": {"query": "2024 Nobel Prize Physics"},
            }
        },
        # System tool result block
        {
            "toolResult": {
                "toolUseId": "tool_123",
                "content": [
                    {"text": "The 2024 Nobel Prize in Physics was awarded to..."}
                ],
                "status": "success",
            }
        },
        # Final text response
        {
            "text": (
                "Based on my search, the 2024 Nobel Prize in Physics was awarded to..."
            )
        },
    ]

    expected_lc = [
        # Reasoning content should be parsed
        {
            "type": "reasoning_content",
            "reasoning_content": {
                "text": "I need to search for information about the Nobel Prize...",
                "signature": "",
            },
        },
        # System tool use
        {
            "type": "tool_use",
            "id": "tool_123",
            "name": "nova_grounding",
            "input": {"query": "2024 Nobel Prize Physics"},
        },
        # System tool result
        {
            "type": "tool_result",
            "tool_use_id": "tool_123",
            "content": [
                {
                    "type": "text",
                    "text": "The 2024 Nobel Prize in Physics was awarded to...",
                }
            ],
            "is_error": False,
        },
        # Text response
        {
            "type": "text",
            "text": (
                "Based on my search, the 2024 Nobel Prize in Physics was awarded to..."
            ),
        },
    ]

    actual = _bedrock_to_lc(bedrock_content)
    assert expected_lc == actual


def test_nova_inline_thinking_excluded_from_text_content() -> None:
    """Nova inline `<thinking>` is reclassified, not surfaced as text (issue #783)."""
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "ResponseMetadata": {"RequestId": "test-request-id"},
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "text": (
                            "<thinking> The query has been executed and the result "
                            "is that Asia has the highest total population with "
                            "3705.03 million. </thinking>\n"
                            "Here is the data in CSV format:\n"
                            "Continent,Population (M)\nAsia,3705.03"
                        )
                    }
                ],
            }
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 10, "outputTokens": 20, "totalTokens": 30},
    }
    llm = ChatBedrockConverse(
        client=mocked_client,
        model="us.amazon.nova-pro-v1:0",
        region_name="us-west-2",
    )

    response = llm.invoke([HumanMessage(content="population of Asia as CSV")])

    # User-facing text excludes the reasoning markers and inner reasoning ...
    text = response.text
    assert not any(tag in text for tag in ("<thinking>", "</thinking>"))
    assert "highest total population" not in text
    # ... while the actual answer is preserved.
    assert "Here is the data in CSV format:" in text
    assert "Asia,3705.03" in text

    # The reasoning is relocated into a reasoning_content block. Confirm the
    # reasoning text itself is there.
    assert isinstance(response.content, list)
    reasoning_text = " ".join(
        block["reasoning_content"].get("text", "")
        for block in response.content
        if isinstance(block, dict) and block.get("type") == "reasoning_content"
    )
    assert "highest total population" in reasoning_text
    assert "3705.03 million" in reasoning_text


def test_claude_style_response_unchanged_through_parse_path() -> None:
    """A Claude model (no matching inline rule) parses byte-for-byte unchanged.

    Claude resolves to `None`, so the transform is gated off and structured
    `reasoningContent` is parsed and literal `<thinking>` text is preserved.
    """
    # A Claude-style response: a structured reasoning block, a tool_use block, and an
    # answer whose text happens to contain a literal `<thinking>` substring.
    claude_content: List[Dict[str, Any]] = [
        {
            "reasoningContent": {
                "reasoningText": {
                    "text": "Let me reason about this carefully.",
                    "signature": "sig-abc",
                }
            }
        },
        {
            "toolUse": {
                "toolUseId": "tool_42",
                "name": "get_weather",
                "input": {"city": "Seattle"},
            }
        },
        {
            "text": (
                "Here is the answer. Note: the literal markup <thinking>kept as "
                "text</thinking> should stay verbatim for Claude."
            )
        },
    ]

    def _response() -> Dict[str, Any]:
        return {
            "ResponseMetadata": {"RequestId": "test-request-id"},
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [dict(block) for block in claude_content],
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 10, "outputTokens": 20, "totalTokens": 30},
        }

    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = _response()
    llm = ChatBedrockConverse(
        client=mocked_client,
        model="anthropic.claude-3-5-sonnet-20240620-v1:0",
        region_name="us-west-2",
    )

    # Claude has no inline-reasoning rule, so the model gates the transform off ...
    assert llm._inline_reasoning_tags_for_model() is None

    response = llm.invoke([HumanMessage(content="weather in Seattle")])

    # ... and the parsed content matches the path with the transform explicitly disabled
    # (byte-for-byte identical to current behavior).
    baseline = _parse_response(_response(), inline_reasoning_tags=None)
    assert response.content == baseline.content

    # The structured reasoning block is preserved (not duplicated or altered) and the
    # literal `<thinking>` markup survives verbatim in the answer text.
    assert isinstance(response.content, list)
    reasoning_blocks = [
        block
        for block in response.content
        if isinstance(block, dict) and block.get("type") == "reasoning_content"
    ]
    assert reasoning_blocks == [
        {
            "type": "reasoning_content",
            "reasoning_content": {
                "text": "Let me reason about this carefully.",
                "signature": "sig-abc",
            },
        }
    ]
    answer_text = "".join(
        block["text"]
        for block in response.content
        if isinstance(block, dict) and block.get("type") == "text"
    )
    assert "<thinking>kept as text</thinking>" in answer_text


@pytest.mark.parametrize(
    "provider, model_id_lower, expected",
    [
        # Nova emits inline reasoning -> thinking tags (with/without amazon. prefix).
        ("amazon", "nova-pro-v1:0", ("<thinking>", "</thinking>")),
        ("amazon", "amazon.nova-lite-v1:0", ("<thinking>", "</thinking>")),
        # Non-Nova Amazon models (e.g. Titan) use structured reasoning -> None.
        ("amazon", "titan-text-express-v1", None),
        # Other providers (e.g. Anthropic Claude) use structured reasoning -> None.
        ("anthropic", "claude-3-5-sonnet-20240620-v1:0", None),
    ],
)
def test__inline_reasoning_tags(
    provider: str, model_id_lower: str, expected: Optional[Tuple[str, str]]
) -> None:
    """Only Nova models map to inline `<thinking>` tags; everything else -> None."""
    assert _inline_reasoning_tags(provider, model_id_lower) == expected


def test__inline_reasoning_tags_for_model() -> None:
    """The instance helper resolves tags from this model's provider and base model."""
    nova = ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.amazon.nova-pro-v1:0",
        region_name="us-west-2",
    )
    assert nova._inline_reasoning_tags_for_model() == ("<thinking>", "</thinking>")

    titan = ChatBedrockConverse(
        client=mock.MagicMock(),
        model="amazon.titan-text-express-v1",
        region_name="us-west-2",
    )
    assert titan._inline_reasoning_tags_for_model() is None


@pytest.mark.parametrize(
    "text, expected",
    [
        # Reasoning + answer -> [reasoning_content, text]; inner stripped, answer kept.
        (
            "<thinking> the query was executed </thinking>\nHere is the answer.",
            [
                {
                    "type": "reasoning_content",
                    "reasoning_content": {"text": "the query was executed"},
                },
                {"type": "text", "text": "\nHere is the answer."},
            ],
        ),
        # No complete pair -> single text block returned unchanged.
        (
            "Just a plain answer with no reasoning.",
            [{"type": "text", "text": "Just a plain answer with no reasoning."}],
        ),
        # Multiple pairs -> each extracted in order with interleaved answer text kept.
        (
            "<thinking>first thought</thinking>Part one.\n"
            "<thinking>second thought</thinking>Part two.",
            [
                {
                    "type": "reasoning_content",
                    "reasoning_content": {"text": "first thought"},
                },
                {"type": "text", "text": "Part one.\n"},
                {
                    "type": "reasoning_content",
                    "reasoning_content": {"text": "second thought"},
                },
                {"type": "text", "text": "Part two."},
            ],
        ),
        # Unterminated open tag -> preserved verbatim (no pair, no data loss).
        (
            "<thinking>this reasoning never closes and bleeds into the answer",
            [
                {
                    "type": "text",
                    "text": "<thinking>this reasoning never closes and "
                    "bleeds into the answer",
                }
            ],
        ),
        # Incidental `<` and a near-miss tag -> preserved verbatim, nothing extracted.
        (
            "Compare a < b and check <thinkingish> markup in the output.",
            [
                {
                    "type": "text",
                    "text": "Compare a < b and check <thinkingish> markup "
                    "in the output.",
                }
            ],
        ),
        # Empty pair -> reasoning block dropped, blank-only leftover dropped.
        ("<thinking></thinking>", []),
    ],
)
def test__split_inline_reasoning(
    text: str,
    expected: List[Dict[str, Any]],
) -> None:
    """Complete `<thinking>` pairs become `reasoning_content`; other text kept."""
    assert _split_inline_reasoning(text, "<thinking>", "</thinking>") == expected


def test__expand_inline_reasoning_preserves_tool_use_and_order() -> None:
    """Inline reasoning in a text block expands in place; tool_use is left untouched."""
    lc_content: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": "<thinking> picking a tool </thinking>\nHere is the answer.",
        },
        {
            "type": "tool_use",
            "name": "get_weather",
            "input": {"city": "Seattle"},
            "id": "tool_123",
        },
    ]

    expanded = _expand_inline_reasoning(lc_content, "<thinking>", "</thinking>")

    assert expanded == [
        {
            "type": "reasoning_content",
            "reasoning_content": {"text": "picking a tool"},
        },
        {"type": "text", "text": "\nHere is the answer."},
        {
            "type": "tool_use",
            "name": "get_weather",
            "input": {"city": "Seattle"},
            "id": "tool_123",
        },
    ]


def test__expand_inline_reasoning_passes_structured_reasoning_untouched() -> None:
    """A structured `reasoning_content` block passes through unchanged."""
    lc_content: List[Dict[str, Any]] = [
        {
            "type": "reasoning_content",
            "reasoning_content": {"text": "structured", "signature": "sig"},
        },
        {"type": "text", "text": "Final answer."},
    ]

    expanded = _expand_inline_reasoning(lc_content, "<thinking>", "</thinking>")

    assert expanded == lc_content


def test__expand_inline_reasoning_plain_text_block_preserved() -> None:
    """A text block with no tags is preserved as a single text block."""
    lc_content: List[Dict[str, Any]] = [
        {"type": "text", "text": "Just a plain answer."},
    ]

    expanded = _expand_inline_reasoning(lc_content, "<thinking>", "</thinking>")

    assert expanded == [{"type": "text", "text": "Just a plain answer."}]


def test__bedrock_to_lc_nova_code_interpreter() -> None:
    """Test parsing Nova code interpreter tool blocks."""
    bedrock_content: List[Dict[str, Any]] = [
        # Code interpreter tool use
        {
            "toolUse": {
                "toolUseId": "code_123",
                "name": "nova_code_interpreter",
                "input": {"code": "import math\nmath.sqrt(475878756857)"},
            }
        },
        # Code interpreter result
        {
            "toolResult": {
                "toolUseId": "code_123",
                "content": [{"text": "689690.0"}],
                "status": "success",
            }
        },
    ]

    expected_lc = [
        {
            "type": "tool_use",
            "id": "code_123",
            "name": "nova_code_interpreter",
            "input": {"code": "import math\nmath.sqrt(475878756857)"},
        },
        {
            "type": "tool_result",
            "tool_use_id": "code_123",
            "content": [{"type": "text", "text": "689690.0"}],
            "is_error": False,
        },
    ]

    actual = _bedrock_to_lc(bedrock_content)
    assert expected_lc == actual


def test__bedrock_to_lc_redacted_tool_result() -> None:
    """Test handling redacted/empty tool results."""
    bedrock_content: List[Dict[str, Any]] = [
        {
            "toolUse": {
                "toolUseId": "tool_456",
                "name": "nova_grounding",
                "input": {"query": "test query"},
            }
        },
        # Redacted result with empty content
        {
            "toolResult": {
                "toolUseId": "tool_456",
                "content": [],  # Empty/redacted
                "status": "success",
            }
        },
    ]

    expected_lc = [
        {
            "type": "tool_use",
            "id": "tool_456",
            "name": "nova_grounding",
            "input": {"query": "test query"},
        },
        {
            "type": "tool_result",
            "tool_use_id": "tool_456",
            "content": [],  # Empty content preserved
            "is_error": False,
        },
    ]

    actual = _bedrock_to_lc(bedrock_content)
    assert expected_lc == actual


def test__lc_content_to_bedrock_anthropic_reasoning() -> None:
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        # Anthropic "thinking" type
        HumanMessage(content="Solve this problem step by step: what is 27 * 14?"),
        AIMessage(
            content=[
                {
                    "type": "thinking",
                    "thinking": "To solve 27 * 14, I'll break it down into steps...",
                    "signature": "sig-123",
                },
                {"type": "text", "text": "The answer is 378."},
            ]
        ),
        # Bedrock "reasoning_content" type
        HumanMessage(content="Can you re-check your last answer?"),
        AIMessage(
            content=[
                {
                    "type": "reasoning_content",
                    "reasoning_content": {
                        "text": (
                            "To solve 27 * 14, I'll break it down:\n1. "
                            "First multiply 7 × 14 = 98\n2. Then multiply "
                            "20 × 14 = 280\n3. Add the results: 98 + 280 = 378"
                        ),
                        "signature": "math-sig-456",
                    },
                },
                {
                    "type": "text",
                    "text": "I've double-checked and confirm that 27 * 14 = 378.",
                },
            ]
        ),
    ]

    expected_messages = [
        {
            "role": "user",
            "content": [{"text": "Solve this problem step by step: what is 27 * 14?"}],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": (
                                "To solve 27 * 14, I'll break it down into steps..."
                            ),
                            "signature": "sig-123",
                        }
                    }
                },
                {"text": "The answer is 378."},
            ],
        },
        {"role": "user", "content": [{"text": "Can you re-check your last answer?"}]},
        {
            "role": "assistant",
            "content": [
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": (
                                "To solve 27 * 14, I'll break it down:\n1. First "
                                "multiply 7 × 14 = 98\n2. Then multiply 20 × 14 = 280"
                                "\n3. Add the results: 98 + 280 = 378"
                            ),
                            "signature": "math-sig-456",
                        }
                    }
                },
                {"text": "I've double-checked and confirm that 27 * 14 = 378."},
            ],
        },
    ]

    expected_system = [{"text": "You are a helpful assistant."}]

    actual_messages, actual_system = _messages_to_bedrock(messages)

    assert expected_messages == actual_messages
    assert expected_system == actual_system


def test__lc_content_to_bedrock_empty_signature() -> None:
    """Test that thinking and reasoning blocks without signatures are omitted."""
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        # Human message with a question
        HumanMessage(content="Tell me about machine learning."),
        # AI message with thinking block that has NO signature (should be omitted)
        AIMessage(
            content=[
                {
                    "type": "thinking",
                    "thinking": "I'll explain machine learning concepts...",
                    "signature": "",  # Empty signature
                },
                {
                    "type": "text",
                    "text": (
                        "Machine learning is a field of AI that enables systems to "
                        "learn from data."
                    ),
                },
            ]
        ),
        # Human follow-up
        HumanMessage(content="What about deep learning?"),
        # AI message with reasoning_content block
        # that has NO signature (should be omitted)
        AIMessage(
            content=[
                {
                    "type": "reasoning_content",
                    "reasoningContent": {
                        "text": (
                            "Deep learning is a subset of machine learning using "
                            "neural networks."
                        ),
                        "signature": "",  # Empty signature
                    },
                },
                {
                    "type": "text",
                    "text": (
                        "Deep learning is a subfield of machine learning that uses "
                        "neural networks with many layers."
                    ),
                },
            ]
        ),
    ]

    expected_messages = [
        {"role": "user", "content": [{"text": "Tell me about machine learning."}]},
        {
            "role": "assistant",
            "content": [
                # No reasoning block because signature is empty
                {
                    "text": (
                        "Machine learning is a field of AI that enables systems to "
                        "learn from data."
                    )
                }
            ],
        },
        {"role": "user", "content": [{"text": "What about deep learning?"}]},
        {
            "role": "assistant",
            "content": [
                # No reasoning block because signature is empty
                {
                    "text": (
                        "Deep learning is a subfield of machine learning that uses "
                        "neural networks with many layers."
                    )
                }
            ],
        },
    ]

    expected_system = [{"text": "You are a helpful assistant."}]

    actual_messages, actual_system = _messages_to_bedrock(messages)

    assert expected_messages == actual_messages
    assert expected_system == actual_system


def test__lc_content_to_bedrock_mixed_signatures() -> None:
    """Test a mix of thinking/reasoning blocks with and without signatures."""
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        # Human message
        HumanMessage(content="Explain AI and machine learning."),
        # AI message with mixed thinking/reasoning blocks (with/without signatures)
        AIMessage(
            content=[
                {
                    "type": "thinking",
                    "thinking": "I should start with AI definitions...",
                    "signature": "",  # Empty signature - should be omitted
                },
                {"type": "text", "text": "AI is a broad field of computer science."},
                {
                    "type": "thinking",
                    "thinking": "Now I'll explain machine learning...",
                    "signature": "signature-xyz",  # Has signature - should be included
                },
                {"type": "text", "text": "Machine learning is a subset of AI."},
            ]
        ),
        # Human follow-up
        HumanMessage(content="What about neural networks?"),
        # AI response with mixed reasoning_content blocks
        AIMessage(
            content=[
                {
                    "type": "reasoning_content",
                    "reasoningContent": {
                        "text": "Neural networks are inspired by biological neurons.",
                        "signature": (
                            "nn-signature"
                        ),  # Has signature - should be included
                    },
                },
                {
                    "type": "reasoning_content",
                    "reasoningContent": {
                        "text": "They consist of interconnected layers of nodes.",
                        "signature": "",  # Empty signature - should be omitted
                    },
                },
                {
                    "type": "text",
                    "text": (
                        "Neural networks are computing systems inspired by biological "
                        "neural networks."
                    ),
                },
            ]
        ),
    ]

    expected_messages = [
        {"role": "user", "content": [{"text": "Explain AI and machine learning."}]},
        {
            "role": "assistant",
            "content": [
                # First thinking block omitted (empty signature)
                {"text": "AI is a broad field of computer science."},
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": "Now I'll explain machine learning...",
                            "signature": "signature-xyz",
                        }
                    }
                },
                {"text": "Machine learning is a subset of AI."},
            ],
        },
        {"role": "user", "content": [{"text": "What about neural networks?"}]},
        {
            "role": "assistant",
            "content": [
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": (
                                "Neural networks are inspired by biological neurons."
                            ),
                            "signature": "nn-signature",
                        }
                    }
                },
                # Second reasoning block omitted (empty signature)
                {
                    "text": (
                        "Neural networks are computing systems inspired by biological "
                        "neural networks."
                    )
                },
            ],
        },
    ]

    expected_system = [{"text": "You are a helpful assistant."}]

    actual_messages, actual_system = _messages_to_bedrock(messages)

    assert expected_messages == actual_messages
    assert expected_system == actual_system
    """Test that reasoning_content blocks without signatures are omitted."""
    # Test with empty signature
    content: List[Union[str, Dict[str, Any]]] = [
        {"type": "text", "text": "Some text"},
        {
            "type": "reasoning_content",
            "reasoningContent": {"text": "This is reasoning", "signature": ""},
        },
    ]

    bedrock_content = _lc_content_to_bedrock(content)

    # Verify reasoning_content block was omitted because it has an empty signature
    assert len(bedrock_content) == 1
    assert bedrock_content[0] == {"text": "Some text"}

    # Test with signature present
    content = [
        {"type": "text", "text": "Some text"},
        {
            "type": "reasoning_content",
            "reasoningContent": {
                "text": "This is reasoning",
                "signature": "some-signature",
            },
        },
    ]

    bedrock_content = _lc_content_to_bedrock(content)

    # Verify that the reasoning_content block is included when it has a signature
    assert len(bedrock_content) == 2
    assert bedrock_content[0] == {"text": "Some text"}
    assert bedrock_content[1] == {
        "reasoningContent": {
            "reasoningText": {
                "text": "This is reasoning",
                "signature": "some-signature",
            }
        }
    }


def test__lc_content_to_bedrock_reasoning_content_signature() -> None:
    """
    Test that reasoning_content blocks with and without signatures
    are handled correctly.
    """
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        # Human message with a question
        HumanMessage(content="Explain quantum computing."),
        # AI message with reasoning_content blocks with and without signatures
        AIMessage(
            content=[
                {
                    "type": "reasoning_content",
                    "reasoningContent": {
                        "text": "Quantum computing uses quantum bits or qubits...",
                        "signature": (
                            "qc-signature"
                        ),  # Has signature - should be included
                    },
                },
                {
                    "type": "text",
                    "text": (
                        "Quantum computing is a type of computation that harnesses "
                        "quantum mechanics."
                    ),
                },
            ]
        ),
        # Human follow-up
        HumanMessage(content="How does it differ from classical computing?"),
        # AI response with reasoning_content block without signature
        AIMessage(
            content=[
                {
                    "type": "reasoning_content",
                    "reasoningContent": {
                        "text": (
                            "Unlike classical bits that are either 0 or 1, qubits can "
                            "be in superposition."
                        ),
                        "signature": "",  # Empty signature - should be omitted
                    },
                },
                {
                    "type": "text",
                    "text": (
                        "Classical computers use bits as the smallest unit of data, "
                        "while quantum computers use qubits which can exist in "
                        "multiple states simultaneously."
                    ),
                },
            ]
        ),
        # Another follow-up
        HumanMessage(content="What are the practical applications?"),
        # AI response with multiple reasoning_content blocks with mixed signatures
        AIMessage(
            content=[
                {
                    "type": "reasoning_content",
                    "reasoningContent": {
                        "text": (
                            "Quantum computing excels at certain types of problems..."
                        ),
                        "signature": (
                            "apps-signature"
                        ),  # Has signature - should be included
                    },
                },
                {
                    "type": "reasoning_content",
                    "reasoningContent": {
                        "text": (
                            "Examples include cryptography, optimization, and "
                            "simulation."
                        ),
                        "signature": "",  # Empty signature - should be omitted
                    },
                },
                {
                    "type": "text",
                    "text": (
                        "Practical applications include cryptography, drug discovery, "
                        "materials science, and complex optimization problems."
                    ),
                },
            ]
        ),
    ]

    expected_messages = [
        {"role": "user", "content": [{"text": "Explain quantum computing."}]},
        {
            "role": "assistant",
            "content": [
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": "Quantum computing uses quantum bits or qubits...",
                            "signature": "qc-signature",
                        }
                    }
                },
                {
                    "text": (
                        "Quantum computing is a type of computation that harnesses "
                        "quantum mechanics."
                    )
                },
            ],
        },
        {
            "role": "user",
            "content": [{"text": "How does it differ from classical computing?"}],
        },
        {
            "role": "assistant",
            "content": [
                # No reasoning block because signature is empty
                {
                    "text": (
                        "Classical computers use bits as the smallest unit of data, "
                        "while quantum computers use qubits which can exist in "
                        "multiple states simultaneously."
                    )
                }
            ],
        },
        {"role": "user", "content": [{"text": "What are the practical applications?"}]},
        {
            "role": "assistant",
            "content": [
                {
                    "reasoningContent": {
                        "reasoningText": {
                            "text": (
                                "Quantum computing excels at certain types of "
                                "problems..."
                            ),
                            "signature": "apps-signature",
                        }
                    }
                },
                # Second reasoning block omitted (empty signature)
                {
                    "text": (
                        "Practical applications include cryptography, drug discovery, "
                        "materials science, and complex optimization problems."
                    )
                },
            ],
        },
    ]

    expected_system = [{"text": "You are a helpful assistant."}]

    actual_messages, actual_system = _messages_to_bedrock(messages)

    assert expected_messages == actual_messages
    assert expected_system == actual_system


def test__lc_content_to_bedrock_search_result() -> None:
    content: list[str | dict[str, Any]] = [
        {
            "type": "search_result",
            "source": "https://wiki.example.com/policy",
            "title": "Vacation Policy",
            "content": [
                {"type": "text", "text": "Annual leave is 15 days."},
                {"type": "text", "text": "Carryover is capped at 5 days."},
            ],
            "citations": {"enabled": True},
        }
    ]

    bedrock_content = _lc_content_to_bedrock(content)

    assert bedrock_content == [
        {
            "searchResult": {
                "source": "https://wiki.example.com/policy",
                "title": "Vacation Policy",
                "content": [
                    {"text": "Annual leave is 15 days."},
                    {"text": "Carryover is capped at 5 days."},
                ],
                "citations": {"enabled": True},
            }
        }
    ]


def test__messages_to_bedrock_search_result_in_tool_message() -> None:
    messages = [
        HumanMessage("What is the vacation policy?"),
        AIMessage("", tool_calls=[{"name": "retrieval", "args": {}, "id": "c1"}]),
        ToolMessage(
            content=[
                {
                    "type": "search_result",
                    "source": "https://wiki.example.com/policy",
                    "title": "Vacation Policy",
                    "content": [{"type": "text", "text": "Annual leave is 15 days."}],
                    "citations": {"enabled": True},
                }
            ],
            tool_call_id="c1",
        ),
    ]

    bedrock_messages, _ = _messages_to_bedrock(messages)

    tool_result = bedrock_messages[-1]["content"][0]["toolResult"]
    assert tool_result["toolUseId"] == "c1"
    assert tool_result["content"] == [
        {
            "searchResult": {
                "source": "https://wiki.example.com/policy",
                "title": "Vacation Policy",
                "content": [{"text": "Annual leave is 15 days."}],
                "citations": {"enabled": True},
            }
        }
    ]


def test__lc_content_to_bedrock_search_result_rejects_non_text() -> None:
    content: list[str | dict[str, Any]] = [
        {
            "type": "search_result",
            "source": "kb://doc-1",
            "title": "Doc",
            "content": [
                {"type": "text", "text": "ok"},
                {"type": "image", "source": {"mediaType": "image/png", "data": ""}},
            ],
        }
    ]

    with pytest.raises(ValueError, match="must be text blocks"):
        _lc_content_to_bedrock(content)


def test__lc_content_to_bedrock_reasoning_content_snake_case() -> None:
    """Test that reasoning_content blocks with snake case are
    handled correctly.
    """
    persisted_ai_content: List[Union[str, Dict[str, Any]]] = [
        {
            "type": "reasoning_content",
            "reasoning_content": {
                "text": "Let me think about this step by step...",
                "signature": "abc123signature",
            },
        },
        {"type": "text", "text": "Here is my response."},
    ]

    bedrock_content = _lc_content_to_bedrock(persisted_ai_content)

    assert len(bedrock_content) == 2
    assert "reasoningContent" in bedrock_content[0]
    assert "reasoningText" in bedrock_content[0]["reasoningContent"]
    assert (
        bedrock_content[0]["reasoningContent"]["reasoningText"]["text"]
        == "Let me think about this step by step..."
    )
    assert (
        bedrock_content[0]["reasoningContent"]["reasoningText"]["signature"]
        == "abc123signature"
    )

    assert bedrock_content[1] == {"text": "Here is my response."}


def test__lc_content_to_bedrock_reasoning_content_camel_case() -> None:
    """Test that reasoning_content blocks with camelcase keys are
    handled correctly.
    """
    content_camelcase: List[Union[str, Dict[str, Any]]] = [
        {
            "type": "reasoning_content",
            "reasoningContent": {
                "text": "Thinking in camelCase...",
                "signature": "a_signature",
            },
        },
        {"type": "text", "text": "Response text."},
    ]

    bedrock_content = _lc_content_to_bedrock(content_camelcase)

    assert len(bedrock_content) == 2
    assert "reasoningContent" in bedrock_content[0]
    assert (
        bedrock_content[0]["reasoningContent"]["reasoningText"]["text"]
        == "Thinking in camelCase..."
    )
    assert (
        bedrock_content[0]["reasoningContent"]["reasoningText"]["signature"]
        == "a_signature"
    )


def test__lc_content_to_bedrock_mime_types() -> None:
    video_data = base64.b64encode(b"video_test_data").decode("utf-8")
    image_data = base64.b64encode(b"image_test_data").decode("utf-8")
    file_data = base64.b64encode(b"file_test_data").decode("utf-8")

    # Create content with one of each type
    content: List[Union[str, Dict[str, Any]]] = [
        {
            "type": "video",
            "source": {
                "type": "base64",
                "mediaType": "video/mp4",
                "data": video_data,
            },
        },
        {
            "type": "image",
            "source": {
                "type": "base64",
                "mediaType": "image/jpeg",
                "data": image_data,
            },
        },
        {
            "type": "file",
            "sourceType": "base64",
            "mimeType": "application/pdf",
            "data": file_data,
            "name": "test_document.pdf",
        },
    ]

    expected_content = [
        {
            "video": {
                "format": "mp4",
                "source": {"bytes": base64.b64decode(video_data.encode("utf-8"))},
            }
        },
        {
            "image": {
                "format": "jpeg",
                "source": {"bytes": base64.b64decode(image_data.encode("utf-8"))},
            }
        },
        {
            "document": {
                "format": "pdf",
                "name": "test_document.pdf",
                "source": {"bytes": base64.b64decode(file_data.encode("utf-8"))},
            }
        },
    ]

    bedrock_content = _lc_content_to_bedrock(content)
    assert bedrock_content == expected_content


def test__lc_content_to_bedrock_mime_types_invalid() -> None:
    with pytest.raises(ValueError, match="Invalid MIME type format"):
        _lc_content_to_bedrock(
            [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "mediaType": "invalidmimetype",
                        "data": base64.b64encode(b"test_data").decode("utf-8"),
                    },
                }
            ]
        )

    with pytest.raises(ValueError, match="Unsupported MIME type"):
        _lc_content_to_bedrock(
            [
                {
                    "type": "file",
                    "sourceType": "base64",
                    "mimeType": "application/unknown-format",
                    "data": base64.b64encode(b"test_data").decode("utf-8"),
                    "name": "test_document.xyz",
                }
            ]
        )


@pytest.mark.parametrize(
    ("mime_type", "expected_format"),
    [
        ("text/css", "txt"),
        ("text/calendar", "txt"),
        ("application/xml", "txt"),
        ("text/csv", "csv"),
        ("text/html", "html"),
    ],
)
def test__lc_content_to_bedrock_text_file_mime_types(
    mime_type: str, expected_format: str
) -> None:
    bedrock_content = _lc_content_to_bedrock(
        [
            {
                "type": "file",
                "base64": base64.b64encode(b"test_data").decode("utf-8"),
                "mime_type": mime_type,
                "filename": "test_file",
            }
        ]
    )
    assert bedrock_content[0]["document"]["format"] == expected_format


def _unnamed_file_block(data: bytes = b"unnamed document payload") -> Dict[str, Any]:
    return {
        "type": "file",
        "base64": base64.b64encode(data).decode("utf-8"),
        "mime_type": "application/pdf",
    }


def _document_names(bedrock_messages: List[Dict[str, Any]]) -> List[str]:
    names: List[str] = []

    def collect(blocks: List[Dict[str, Any]]) -> None:
        for block in blocks:
            if "document" in block:
                names.append(block["document"]["name"])
            elif "toolResult" in block:
                collect(block["toolResult"]["content"])

    for message in bedrock_messages:
        collect(message["content"])
    return names


def _serialized_document_names(messages: List[BaseMessage]) -> List[str]:
    bedrock_messages, _ = _messages_to_bedrock(list(messages))
    return _document_names(bedrock_messages)


_TWO_READS = AIMessage(
    content="",
    tool_calls=[
        {"id": "call_a", "name": "read_file", "args": {}},
        {"id": "call_b", "name": "read_file", "args": {}},
    ],
)


def test__messages_to_bedrock_unnamed_file_name_is_stable_across_requests() -> None:
    data = b"unnamed document payload"
    messages: List[BaseMessage] = [
        HumanMessage(
            content=[_unnamed_file_block(data), {"type": "text", "text": "Hi"}]
        )
    ]

    with pytest.warns(UserWarning, match="may require a filename"):
        names = _serialized_document_names(messages)
        names_again = _serialized_document_names(messages)

    assert names == [hashlib.sha256(data).hexdigest()[:12]]
    assert names_again == names


@pytest.mark.filterwarnings("ignore:Bedrock Converse may require a filename")
def test__messages_to_bedrock_unnamed_files_with_different_content_differ() -> None:
    messages: List[BaseMessage] = [
        HumanMessage(
            content=[_unnamed_file_block(b"first"), _unnamed_file_block(b"second")]
        )
    ]

    first, second = _serialized_document_names(messages)

    assert first != second
    assert "-" not in first + second


@pytest.mark.filterwarnings("ignore:Bedrock Converse may require a filename")
@pytest.mark.parametrize(
    "messages",
    [
        pytest.param(
            [HumanMessage(content=[_unnamed_file_block(), _unnamed_file_block()])],
            id="same message",
        ),
        pytest.param(
            [
                HumanMessage(content=[_unnamed_file_block()]),
                AIMessage(content="Done."),
                HumanMessage(content=[_unnamed_file_block()]),
            ],
            id="later turn",
        ),
        pytest.param(
            [
                HumanMessage(content="Read both."),
                _TWO_READS,
                ToolMessage(content=[_unnamed_file_block()], tool_call_id="call_a"),
                ToolMessage(content=[_unnamed_file_block()], tool_call_id="call_b"),
            ],
            id="tool messages",
        ),
        pytest.param(
            [
                HumanMessage(content="Read both."),
                _TWO_READS,
                HumanMessage(
                    content=[
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_a",
                            "content": [_unnamed_file_block()],
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_b",
                            "content": [_unnamed_file_block()],
                        },
                    ]
                ),
            ],
            id="nested tool_result blocks",
        ),
    ],
)
def test__messages_to_bedrock_repeated_unnamed_file_gets_unique_stable_names(
    messages: List[BaseMessage],
) -> None:
    names = _serialized_document_names(messages)

    assert names == [names[0], f"{names[0]}-2"]
    assert _serialized_document_names(messages) == names


@pytest.mark.filterwarnings("ignore:Bedrock Converse may require a filename")
def test__messages_to_bedrock_later_repeat_keeps_earlier_names() -> None:
    first_turn = HumanMessage(content=[_unnamed_file_block()])

    before = _serialized_document_names([first_turn])
    after = _serialized_document_names(
        [
            first_turn,
            AIMessage(content="Done."),
            HumanMessage(content=[_unnamed_file_block()]),
        ]
    )

    assert after[0] == before[0]


@pytest.mark.filterwarnings("ignore:Bedrock Converse may require a filename")
def test__format_data_content_block_outside_a_request_uses_the_bare_hash() -> None:
    data = b"unnamed document payload"
    block = {
        "type": "file",
        "base64": base64.b64encode(data).decode("utf-8"),
        "mimeType": "application/pdf",
    }

    first = _format_data_content_block(block)
    second = _format_data_content_block(block)

    expected = hashlib.sha256(data).hexdigest()[:12]
    assert first["document"]["name"] == second["document"]["name"] == expected


@pytest.mark.filterwarnings("ignore:Bedrock Converse may require a filename")
def test__messages_to_bedrock_explicit_names_are_unchanged() -> None:
    named = {**_unnamed_file_block(), "name": "report"}
    messages: List[BaseMessage] = [
        HumanMessage(content=[named, _unnamed_file_block(), _unnamed_file_block()])
    ]

    names = _serialized_document_names(messages)

    assert names[0] == "report"
    assert names[2] == f"{names[1]}-2"


def test__lc_content_to_bedrock_text_mime_type_image_still_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported MIME type"):
        _lc_content_to_bedrock(
            [
                {
                    "type": "image",
                    "base64": base64.b64encode(b"test_data").decode("utf-8"),
                    "mime_type": "text/css",
                }
            ]
        )


def test__lc_content_to_bedrock_empty_content() -> None:
    content: List[Union[str, Dict[str, Any]]] = []

    bedrock_content = _lc_content_to_bedrock(content)

    assert len(bedrock_content) > 0
    assert bedrock_content[0]["text"] == "."


def test__lc_content_to_bedrock_whitespace_only_content() -> None:
    content = "   \n  \t  "

    bedrock_content = _lc_content_to_bedrock(content)

    assert len(bedrock_content) > 0
    assert bedrock_content[0]["text"] == "."


def test__lc_content_to_bedrock_empty_string_content() -> None:
    content = ""

    bedrock_content = _lc_content_to_bedrock(content)

    assert len(bedrock_content) > 0
    assert bedrock_content[0]["text"] == "."


def test__lc_content_to_bedrock_mixed_empty_content() -> None:
    content: List[Union[str, Dict[str, Any]]] = [
        {"type": "text", "text": ""},
        {"type": "text", "text": "   "},
        {"type": "text", "text": ""},
    ]

    bedrock_content = _lc_content_to_bedrock(content)

    assert len(bedrock_content) > 0
    assert bedrock_content[0]["text"] == "."


def test__lc_content_to_bedrock_empty_text_block() -> None:
    content: List[Union[str, Dict[str, Any]]] = [{"type": "text", "text": ""}]

    bedrock_content = _lc_content_to_bedrock(content)

    assert len(bedrock_content) > 0
    assert bedrock_content[0]["text"] == "."


def test__lc_content_to_bedrock_whitespace_text_block() -> None:
    content: List[Union[str, Dict[str, Any]]] = [{"type": "text", "text": "  \n  "}]

    bedrock_content = _lc_content_to_bedrock(content)

    assert len(bedrock_content) > 0
    assert bedrock_content[0]["text"] == "."


def test__lc_content_to_bedrock_mixed_valid_and_empty_content() -> None:
    content: List[Union[str, Dict[str, Any]]] = [
        {"type": "text", "text": "Valid text"},
        {"type": "text", "text": ""},
        {"type": "text", "text": "   "},
    ]

    bedrock_content = _lc_content_to_bedrock(content)

    assert len(bedrock_content) == 3
    assert bedrock_content[0]["text"] == "Valid text"
    assert bedrock_content[1]["text"] == "."
    assert bedrock_content[2]["text"] == "."


def test__lc_content_to_bedrock_mixed_types_with_empty_content() -> None:
    content: List[Union[str, Dict[str, Any]]] = [
        {"type": "text", "text": "Valid text"},
        {
            "type": "tool_use",
            "id": "tool_call1",
            "input": {"arg1": "val1"},
            "name": "tool1",
        },
        {"type": "text", "text": "   "},
    ]

    expected = [
        {"text": "Valid text"},
        {
            "toolUse": {
                "toolUseId": "tool_call1",
                "input": {"arg1": "val1"},
                "name": "tool1",
            }
        },
        {"text": "."},
    ]

    bedrock_content = _lc_content_to_bedrock(content)

    assert len(bedrock_content) == 3
    assert bedrock_content == expected


def test__lc_content_to_bedrock_non_standard_unwrap() -> None:
    """Test that `non_standard` blocks are unwrapped to their original value.

    When content passes through `langchain-core`'s `content_blocks`
    normalization, blocks like `cachePoint` get wrapped as `non_standard`.
    `_lc_content_to_bedrock` should unwrap them back to the original block.
    """
    content: List[Union[str, Dict[str, Any]]] = [
        {"type": "text", "text": "System prompt"},
        {"type": "non_standard", "value": {"cachePoint": {"type": "default"}}},
    ]

    bedrock_content = _lc_content_to_bedrock(content)

    assert bedrock_content == [
        {"text": "System prompt"},
        {"cachePoint": {"type": "default"}},
    ]


def test__lc_content_to_bedrock_non_standard_unwrap_guard_content() -> None:
    """Test that `non_standard` blocks with `guardContent` are unwrapped."""
    content: List[Union[str, Dict[str, Any]]] = [
        {
            "type": "non_standard",
            "value": {"guardContent": {"text": {"text": "guard"}}},
        },
    ]

    bedrock_content = _lc_content_to_bedrock(content)

    assert bedrock_content == [
        {"guardContent": {"text": {"text": "guard"}}},
    ]


def test__get_provider() -> None:
    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0", region_name="us-west-2"
    )

    assert llm.provider == "anthropic"

    llm = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-5", region_name="us-west-2"
    )

    assert llm.provider == "anthropic"

    llm = ChatBedrockConverse(model="us.openai.gpt-5.6-sol", region_name="us-west-2")

    assert llm.provider == "openai"

    llm = ChatBedrockConverse(
        model="arn:aws:bedrock:us-west-2::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0",
        provider="anthropic",
        region_name="us-west-2",
    )

    assert llm.provider == "anthropic"

    with pytest.raises(
        ValueError,
        match="Model provider should be supplied when passing a model ARN as model_id.",
    ):
        ChatBedrockConverse(
            model="arn:aws:bedrock:us-west-2::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0",
            region_name="us-west-2",
        )


def test__get_base_model() -> None:
    llm_model_only = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0", region_name="us-west-2"
    )

    assert llm_model_only._get_base_model() == "anthropic.claude-3-sonnet-20240229-v1:0"

    llm_with_regional_model = ChatBedrockConverse(
        model="us.anthropic.claude-haiku-4-5-20251001-v1:0", region_name="us-west-2"
    )

    assert (
        llm_with_regional_model._get_base_model()
        == "anthropic.claude-haiku-4-5-20251001-v1:0"
    )

    llm_with_base_model = ChatBedrockConverse(
        model="arn:aws:bedrock:us-west-2::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0",
        base_model="anthropic.claude-3-sonnet-20240229-v1:0",
        provider="anthropic",
        region_name="us-west-2",
    )

    assert (
        llm_with_base_model._get_base_model()
        == "anthropic.claude-3-sonnet-20240229-v1:0"
    )


@pytest.mark.parametrize(
    "arn_model_id, base_model_id, provider, expected_disable_streaming",
    [
        (
            "arn:aws:bedrock:us-west-2::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0",
            "anthropic.claude-3-sonnet-20240229-v1:0",
            "anthropic",
            False,
        ),
        (
            "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/my-profile",
            "anthropic.claude-opus-5",
            "anthropic",
            False,
        ),
        (
            "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/my-profile",
            "anthropic.claude-sonnet-5",
            "anthropic",
            False,
        ),
        (
            "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/my-profile",
            "anthropic.claude-haiku-5-5",
            "anthropic",
            False,
        ),
        (
            "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/my-profile",
            "anthropic.claude-fable-5",
            "anthropic",
            False,
        ),
        (
            "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/my-profile",
            "xai.grok-4.6",
            "xai",
            False,
        ),
        (
            "arn:aws:bedrock:us-west-2::custom-model/anthropic.claude-v2:1/MyModel",
            "anthropic.claude-v2:1",
            "anthropic",
            "tool_calling",
        ),
        (
            "arn:aws:bedrock:us-west-2::custom-model/meta.llama3-8b-instruct-v1:0/MyModel",
            "meta.llama3-8b-instruct-v1:0",
            "meta",
            "tool_calling",
        ),
        (
            "arn:aws:bedrock:us-west-2::custom-model/meta.llama2-70b-chat-v1/MyModel",
            "meta.llama2-70b-chat-v1",
            "meta",
            "tool_calling",
        ),
        (
            "arn:aws:bedrock:us-west-2::custom-model/mistral.mistral-large-2402-v1:0/MyModel",
            "mistral.mistral-large-2402-v1:0",
            "mistral",
            "tool_calling",
        ),
        (
            "arn:aws:bedrock:us-west-2::custom-model/cohere.command-r-v1:0/MyModel",
            "cohere.command-r-v1:0",
            "cohere",
            False,
        ),
        (
            "arn:aws:bedrock:us-west-2::custom-model/amazon.nova-8b/MyModel",
            "amazon.nova-8b",
            "amazon",
            True,
        ),
        (
            "arn:aws:bedrock:us-west-2::custom-model/amazon.titan-text-express-v1/MyModel",
            "amazon.titan-text-express-v1",
            "amazon",
            "tool_calling",
        ),
        (
            "arn:aws:sagemaker:us-west-2::endpoint/endpoint-quick-start-xxxxx",
            "deepseek.r1-v1:0",
            "deepseek",
            "tool_calling",
        ),
    ],
)
def test_disable_streaming_with_arn(
    arn_model_id: str,
    base_model_id: str,
    provider: str,
    expected_disable_streaming: Union[bool, str],
) -> None:
    """Test that disable_streaming is properly set when base_model is provided."""
    llm = ChatBedrockConverse(
        model=arn_model_id,
        base_model=base_model_id,
        provider=provider,
        region_name="us-west-2",
    )
    assert llm.disable_streaming == expected_disable_streaming


def test_create_cache_point() -> None:
    """Test creating a cache point configuration"""
    cache_point = ChatBedrockConverse.create_cache_point()
    assert cache_point["cachePoint"]["type"] == "default"


def test_anthropic_tool_with_cache_point() -> None:
    """Test convert_to_anthropic_tool with cache point"""
    # Test with cache point
    cache_point = {"cachePoint": {"type": "default"}}

    # Test with other tool types
    tool_dict = {
        "name": "calculator",
        "description": "A tool that performs calculations",
        "input_schema": {"properties": {}},
    }
    result = convert_to_anthropic_tool(tool_dict)
    assert result["name"] == "calculator"
    assert result["description"] == "A tool that performs calculations"

    # Test bind_tools with cache point
    chat_model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", region_name="us-east-1"
    )
    chat_model_with_tools = chat_model.bind_tools([tool_dict, cache_point])

    # Verify that both the tool_dict and cache_point are in the tools list
    runnable_binding = cast(RunnableBinding, chat_model_with_tools)
    tools = runnable_binding.kwargs.get("tools", [])

    # Assert that we have two tools
    assert len(tools) == 2

    # Check that the cache_point was passed through unchanged
    cache_points = [t for t in tools if "cachePoint" in t]
    assert len(cache_points) == 1


def test_model_kwargs() -> None:
    """Test we can transfer unknown params to model_kwargs."""
    llm = ChatBedrockConverse(
        model="my-model",
        region_name="us-west-2",
        system=["System message"],
        additional_model_request_fields={"foo": "bar"},
    )
    assert llm.model_id == "my-model"
    assert llm.region_name == "us-west-2"
    assert llm.system == ["System message"]
    assert llm.additional_model_request_fields == {"foo": "bar"}

    with pytest.warns(
        UserWarning,
        match="uses 'additional_model_request_fields' instead of 'model_kwargs'",
    ):
        llm = ChatBedrockConverse(
            model="my-model",
            region_name="us-west-2",
            model_kwargs={"foo": "bar"},  # type: ignore[call-arg]
        )
    assert llm.model_id == "my-model"
    assert llm.region_name == "us-west-2"
    assert llm.additional_model_request_fields == {"foo": "bar"}

    with pytest.warns(match="transferred to model_kwargs"):
        llm = ChatBedrockConverse(  # type: ignore[call-arg]
            model="my-model",
            region_name="us-west-2",
            foo="bar",  # type: ignore[call-arg]
        )
    assert llm.model_id == "my-model"
    assert llm.region_name == "us-west-2"
    assert llm.additional_model_request_fields == {"foo": "bar"}

    with pytest.warns(match="transferred to model_kwargs"):
        llm = ChatBedrockConverse(  # type: ignore[call-arg]
            model="my-model",
            region_name="us-west-2",
            foo="bar",  # type: ignore[call-arg]
            additional_model_request_fields={"baz": "qux"},
        )
    assert llm.model_id == "my-model"
    assert llm.region_name == "us-west-2"
    assert llm.additional_model_request_fields == {"foo": "bar", "baz": "qux"}

    # For backward compatibility, test that we don't transfer known parameters out
    # of model_kwargs
    llm = ChatBedrockConverse(
        model="my-model",
        region_name="us-west-2",
        additional_model_request_fields={"temperature": 0.2},
    )
    assert llm.additional_model_request_fields == {"temperature": 0.2}
    assert llm.temperature is None


def _create_mock_llm_guard_last_turn_only() -> Tuple[
    ChatBedrockConverse, mock.MagicMock
]:
    """Utility to create an LLM with guard_last_turn_only=True and a mocked client."""
    mocked_client = mock.MagicMock()
    llm = ChatBedrockConverse(
        client=mocked_client,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        guard_last_turn_only=True,
        guardrails={"guardrailId": "dummy-guardrail", "guardrailVersion": "1"},
    )
    return llm, mocked_client


def test_guard_last_turn_only_no_guardrail_config() -> None:
    """Test that an error is raised if guard_last_turn_only is True but no
    guardrail_config is provided."""
    with pytest.raises(ValueError):
        ChatBedrockConverse(
            client=mock.MagicMock(),
            model="anthropic.claude-3-sonnet-20240229-v1:0",
            region_name="us-west-2",
            guard_last_turn_only=True,
        )


def test_generate_guard_last_turn_only() -> None:
    """Test that _generate() wraps ONLY the final user turn with guardContent."""
    llm, mocked_client = _create_mock_llm_guard_last_turn_only()

    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "ok"}]}},
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    }

    messages = [
        HumanMessage(content="First user message"),
        AIMessage(content="Assistant reply"),
        HumanMessage(content="Second user message"),
    ]

    llm.invoke(messages)
    _, kwargs = mocked_client.converse.call_args
    bedrock_msgs = kwargs["messages"]

    assert bedrock_msgs[0]["content"][0] == {"text": "First user message"}
    # Last user turn is wrapped in guardContent
    assert bedrock_msgs[-1]["content"][0] == {
        "guardContent": {"text": {"text": "Second user message"}}
    }


def test_stream_guard_last_turn_only() -> None:
    """Test that stream() applies guardContent to final user turn."""
    llm, mocked_client = _create_mock_llm_guard_last_turn_only()

    mocked_client.converse_stream.return_value = {"stream": _completion_events()}

    messages = [
        HumanMessage(content="Hello"),
        AIMessage(content="Hi!"),
        HumanMessage(content="How are you?"),
    ]
    list(llm.stream(messages))

    _, kwargs = mocked_client.converse_stream.call_args
    bedrock_msgs = kwargs["messages"]

    assert bedrock_msgs[0]["content"][0] == {"text": "Hello"}
    assert bedrock_msgs[-1]["content"][0] == {
        "guardContent": {"text": {"text": "How are you?"}}
    }


def test_generate_guard_last_turn_only_tool_continuation() -> None:
    """Test that tool-continuation turns get a no-op guardContent block.

    When the last user message contains only toolResult blocks (no text),
    a no-op guardContent block must be appended so Bedrock doesn't fall back
    to scanning the entire conversation.
    """
    llm, mocked_client = _create_mock_llm_guard_last_turn_only()
    llm_with_tools = llm.bind_tools([GetWeather])

    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Tool result analysis"}]}},
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    }

    messages = [
        HumanMessage(content="What is the weather?"),
        AIMessage(
            content="Let me check.",
            tool_calls=[
                {"name": "GetWeather", "args": {"location": "NYC"}, "id": "call_1"}
            ],
        ),
        ToolMessage(content="72°F and sunny", tool_call_id="call_1"),
    ]

    llm_with_tools.invoke(messages)
    _, kwargs = mocked_client.converse.call_args
    bedrock_msgs = kwargs["messages"]

    # First user message should NOT be wrapped
    assert bedrock_msgs[0]["content"][0] == {"text": "What is the weather?"}

    # Last user message (tool result) should have toolResult + no-op guardContent
    last_user_msg = bedrock_msgs[-1]
    assert last_user_msg["role"] == "user"
    tool_result_blocks = [b for b in last_user_msg["content"] if "toolResult" in b]
    guard_blocks = [b for b in last_user_msg["content"] if "guardContent" in b]
    assert len(tool_result_blocks) == 1
    assert len(guard_blocks) == 1
    assert guard_blocks[0] == {"guardContent": {"text": {"text": "[tool_result]"}}}


def test_generate_guard_last_turn_only_mixed_content() -> None:
    """Test that mixed user messages (text + toolResult) wrap text only.

    When the last user message contains both text and toolResult blocks,
    text blocks should be wrapped in guardContent and no extra empty
    guardContent should be appended.
    """
    llm, mocked_client = _create_mock_llm_guard_last_turn_only()
    llm_with_tools = llm.bind_tools([GetWeather])

    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "ok"}]}},
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    }

    messages = [
        HumanMessage(content="Hello"),
        AIMessage(
            content="Checking.",
            tool_calls=[
                {"name": "GetWeather", "args": {"location": "NYC"}, "id": "call_2"}
            ],
        ),
        ToolMessage(content="result data", tool_call_id="call_2"),
        HumanMessage(content="Now summarize that"),
    ]

    llm_with_tools.invoke(messages)
    _, kwargs = mocked_client.converse.call_args
    bedrock_msgs = kwargs["messages"]

    # Last user message merges toolResult + HumanMessage text into one
    # user-role message (Bedrock format consolidates consecutive user turns)
    last_user_msg = bedrock_msgs[-1]
    assert last_user_msg["role"] == "user"
    # toolResult block should be passed through unchanged
    tool_result_blocks = [b for b in last_user_msg["content"] if "toolResult" in b]
    assert len(tool_result_blocks) == 1
    # Text block should be wrapped in guardContent
    guard_blocks = [b for b in last_user_msg["content"] if "guardContent" in b]
    assert len(guard_blocks) == 1
    assert guard_blocks[0] == {"guardContent": {"text": {"text": "Now summarize that"}}}


def test_stream_guard_last_turn_only_tool_continuation() -> None:
    """Test that stream() also appends no-op guardContent for tool turns."""
    llm, mocked_client = _create_mock_llm_guard_last_turn_only()
    llm_with_tools = llm.bind_tools([GetWeather])

    mocked_client.converse_stream.return_value = {"stream": _completion_events()}

    messages = [
        HumanMessage(content="What is the weather?"),
        AIMessage(
            content="Let me check.",
            tool_calls=[
                {"name": "GetWeather", "args": {"location": "NYC"}, "id": "call_1"}
            ],
        ),
        ToolMessage(content="72°F and sunny", tool_call_id="call_1"),
    ]
    list(llm_with_tools.stream(messages))

    _, kwargs = mocked_client.converse_stream.call_args
    bedrock_msgs = kwargs["messages"]

    # First user message should NOT be wrapped
    assert bedrock_msgs[0]["content"][0] == {"text": "What is the weather?"}

    # Last user message should have toolResult + no-op guardContent
    last_user_msg = bedrock_msgs[-1]
    assert last_user_msg["role"] == "user"
    guard_blocks = [b for b in last_user_msg["content"] if "guardContent" in b]
    assert len(guard_blocks) == 1
    assert guard_blocks[0] == {"guardContent": {"text": {"text": "[tool_result]"}}}


@mock.patch("langchain_aws.chat_models.bedrock_converse.create_aws_client")
def test_bedrock_client_creation(mock_create_client: mock.Mock) -> None:
    """Test that bedrock_client is created during validation."""
    mock_bedrock_client = mock.Mock()
    mock_runtime_client = mock.Mock()

    def side_effect(service_name: str, **kwargs: Any) -> mock.Mock:
        if service_name == "bedrock":
            return mock_bedrock_client
        elif service_name == "bedrock-runtime":
            return mock_runtime_client
        return mock.Mock()

    mock_create_client.side_effect = side_effect

    chat_model = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0", region_name="us-west-2"
    )

    assert chat_model.bedrock_client == mock_bedrock_client
    assert chat_model.client == mock_runtime_client
    assert mock_create_client.call_count == 2


@pytest.mark.parametrize(
    ("gateway", "expected_endpoint"),
    [
        ("true", "https://gateway.smith.langchain.com/bedrock"),
        (
            "https://eu.gateway.smith.langchain.com/",
            "https://eu.gateway.smith.langchain.com/bedrock",
        ),
    ],
)
@mock.patch("langchain_aws.chat_models.bedrock_converse.create_aws_client")
def test_langsmith_gateway_configures_bedrock_clients(
    mock_create_client: mock.Mock,
    monkeypatch: pytest.MonkeyPatch,
    gateway: str,
    expected_endpoint: str,
) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", gateway)
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_gateway-key")

    ChatBedrockConverse(model="anthropic.claude-3-sonnet-20240229-v1:0")

    assert mock_create_client.call_count == 2
    for call in mock_create_client.call_args_list:
        assert call.kwargs["endpoint_url"] == expected_endpoint
        assert call.kwargs["api_key"].get_secret_value() == "lsv2_gateway-key"


@mock.patch("langchain_aws.chat_models.bedrock_converse.create_aws_client")
def test_explicit_bedrock_config_takes_precedence_over_gateway(
    mock_create_client: mock.Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    monkeypatch.setenv("LANGSMITH_GATEWAY_API_KEY", "lsv2_gateway-key")

    ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        base_url="https://bedrock.example.com",
        api_key=SecretStr("bedrock-key"),
    )

    for call in mock_create_client.call_args_list:
        assert call.kwargs["endpoint_url"] == "https://bedrock.example.com"
        assert call.kwargs["api_key"].get_secret_value() == "bedrock-key"


@mock.patch("langchain_aws.chat_models.bedrock_converse.create_aws_client")
def test_get_base_model_with_application_inference_profile(
    mock_create_client: mock.Mock,
) -> None:
    """Test _get_base_model method with application inference profile."""
    mock_bedrock_client = mock.Mock()
    mock_runtime_client = mock.Mock()

    # Mock the get_inference_profile response
    mock_bedrock_client.get_inference_profile.return_value = {
        "models": [
            {
                "modelArn": (
                    "arn:aws:bedrock:us-east-1::foundation-model/"
                    "anthropic.claude-3-sonnet-20240229-v1:0"
                )
            }
        ]
    }

    def side_effect(service_name: str, **kwargs: Any) -> mock.Mock:
        if service_name == "bedrock":
            return mock_bedrock_client
        elif service_name == "bedrock-runtime":
            return mock_runtime_client
        return mock.Mock()

    mock_create_client.side_effect = side_effect

    chat_model = ChatBedrockConverse(
        model="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/test-profile",
        region_name="us-west-2",
        provider="anthropic",
    )

    base_model = chat_model._get_base_model()
    assert base_model == "anthropic.claude-3-sonnet-20240229-v1:0"
    mock_bedrock_client.get_inference_profile.assert_called_once_with(
        inferenceProfileIdentifier="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/test-profile"
    )


@mock.patch("langchain_aws.chat_models.bedrock_converse.create_aws_client")
def test_profile_with_application_inference_profile(
    mock_create_client: mock.Mock,
) -> None:
    """Test _set_model_profile resolves profile correctly for AIP ARNs."""
    mock_bedrock_client = mock.Mock()
    mock_runtime_client = mock.Mock()

    mock_bedrock_client.get_inference_profile.return_value = {
        "models": [
            {
                "modelArn": (
                    "arn:aws:bedrock:us-east-1::foundation-model/"
                    "anthropic.claude-sonnet-4-5-20250929-v1:0"
                )
            }
        ]
    }

    def side_effect(service_name: str, **kwargs: Any) -> mock.Mock:
        if service_name == "bedrock":
            return mock_bedrock_client
        elif service_name == "bedrock-runtime":
            return mock_runtime_client
        return mock.Mock()

    mock_create_client.side_effect = side_effect

    chat_model = ChatBedrockConverse(
        model="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/test-profile",
        region_name="us-west-2",
        provider="anthropic",
    )

    # Profile should be resolved from the base model, not the ARN
    assert chat_model.profile
    assert chat_model.profile["reasoning_output"]


@mock.patch("langchain_aws.chat_models.bedrock_converse.create_aws_client")
def test_get_base_model_without_application_inference_profile(
    mock_create_client: mock.Mock,
) -> None:
    """Test _get_base_model method without application inference profile."""
    mock_bedrock_client = mock.Mock()
    mock_runtime_client = mock.Mock()

    def side_effect(service_name: str, **kwargs: Any) -> mock.Mock:
        if service_name == "bedrock":
            return mock_bedrock_client
        elif service_name == "bedrock-runtime":
            return mock_runtime_client
        return mock.Mock()

    mock_create_client.side_effect = side_effect

    chat_model = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        provider="anthropic",
    )

    base_model = chat_model._get_base_model()
    assert base_model == "anthropic.claude-3-sonnet-20240229-v1:0"
    mock_bedrock_client.get_inference_profile.assert_not_called()


@mock.patch("langchain_aws.chat_models.bedrock_converse.create_aws_client")
def test_tracing_params_with_application_inference_profile(
    mock_create_client: mock.Mock,
) -> None:
    """LangSmith params should report the resolved base model for AIPs.

    The AIP ARN is opaque and not in LangSmith's price table, so leaving it in
    `ls_model_name` silently breaks cost computation. Use the resolved
    `base_model_id` instead.
    """
    aip_arn = (
        "arn:aws:bedrock:us-east-1:123456789012:"
        "application-inference-profile/test-profile"
    )
    mock_bedrock_client = mock.Mock()
    mock_bedrock_client.get_inference_profile.return_value = {
        "models": [
            {
                "modelArn": (
                    "arn:aws:bedrock:us-east-1::foundation-model/"
                    "anthropic.claude-sonnet-4-5-20250929-v1:0"
                )
            }
        ]
    }

    def side_effect(service_name: str, **kwargs: Any) -> mock.Mock:
        if service_name == "bedrock":
            return mock_bedrock_client
        return mock.Mock()

    mock_create_client.side_effect = side_effect

    chat_model = ChatBedrockConverse(
        model=aip_arn,
        region_name="us-west-2",
        provider="anthropic",
    )

    ls_params = chat_model._get_ls_params()
    assert ls_params["ls_model_name"] == "anthropic.claude-sonnet-4-5-20250929-v1:0"


def test_tracing_params_without_application_inference_profile() -> None:
    """Non-AIP usage: `ls_model_name` mirrors the configured model id."""
    chat_model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )
    ls_params = chat_model._get_ls_params()
    assert ls_params["ls_model_name"] == "us.anthropic.claude-sonnet-4-5-20250929-v1:0"


@mock.patch("langchain_aws.chat_models.bedrock_converse.create_aws_client")
def test_configure_streaming_for_resolved_model(mock_create_client: mock.Mock) -> None:
    """Test _configure_streaming_for_resolved_model method."""
    mock_bedrock_client = mock.Mock()
    mock_runtime_client = mock.Mock()

    # Mock the get_inference_profile response for a model with full streaming support
    mock_bedrock_client.get_inference_profile.return_value = {
        "models": [
            {
                "modelArn": (
                    "arn:aws:bedrock:us-east-1::foundation-model/"
                    "anthropic.claude-3-sonnet-20240229-v1:0"
                )
            }
        ]
    }

    def side_effect(service_name: str, **kwargs: Any) -> mock.Mock:
        if service_name == "bedrock":
            return mock_bedrock_client
        elif service_name == "bedrock-runtime":
            return mock_runtime_client
        return mock.Mock()

    mock_create_client.side_effect = side_effect

    chat_model = ChatBedrockConverse(
        model="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/test-profile",
        region_name="us-west-2",
        provider="anthropic",
    )

    # The streaming should be configured based on the resolved model
    assert chat_model.disable_streaming is False


@mock.patch("langchain_aws.chat_models.bedrock_converse.create_aws_client")
def test_configure_streaming_for_resolved_model_no_tools(
    mock_create_client: mock.Mock,
) -> None:
    """Test _configure_streaming_for_resolved_model method with no-tools streaming."""
    mock_bedrock_client = mock.Mock()
    mock_runtime_client = mock.Mock()

    # Mock the get_inference_profile response for a model with no-tools streaming
    # support
    mock_bedrock_client.get_inference_profile.return_value = {
        "models": [
            {
                "modelArn": (
                    "arn:aws:bedrock:us-east-1::foundation-model/"
                    "amazon.titan-text-express-v1"
                )
            }
        ]
    }

    def side_effect(service_name: str, **kwargs: Any) -> mock.Mock:
        if service_name == "bedrock":
            return mock_bedrock_client
        elif service_name == "bedrock-runtime":
            return mock_runtime_client
        return mock.Mock()

    mock_create_client.side_effect = side_effect

    chat_model = ChatBedrockConverse(
        model="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/test-profile",
        region_name="us-west-2",
        provider="amazon",
    )

    # The streaming should be configured as "tool_calling" for no-tools models
    assert chat_model.disable_streaming == "tool_calling"


@mock.patch("langchain_aws.chat_models.bedrock_converse.create_aws_client")
def test_configure_streaming_for_resolved_model_no_streaming(
    mock_create_client: mock.Mock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test _configure_streaming_for_resolved_model method with no streaming support."""
    mock_bedrock_client = mock.Mock()
    mock_runtime_client = mock.Mock()

    # Mock the get_inference_profile response for a model with no streaming support
    mock_bedrock_client.get_inference_profile.return_value = {
        "models": [
            {
                "modelArn": (
                    "arn:aws:bedrock:us-east-1::foundation-model/"
                    "stability.stable-image-core-v1:0"
                )
            }
        ]
    }

    def side_effect(service_name: str, **kwargs: Any) -> mock.Mock:
        if service_name == "bedrock":
            return mock_bedrock_client
        elif service_name == "bedrock-runtime":
            return mock_runtime_client
        return mock.Mock()

    mock_create_client.side_effect = side_effect

    with caplog.at_level(logging.WARNING, logger="langchain_aws"):
        chat_model = ChatBedrockConverse(
            model="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/test-profile",
            region_name="us-west-2",
            provider="stability",
        )

    # The streaming should be disabled for models with no streaming support
    assert chat_model.disable_streaming is True

    # Also check that the no-streaming warning uses the base model, not the raw AIP ARN
    warnings_emitted = [r for r in caplog.records if "Streaming disabled" in r.message]
    assert len(warnings_emitted) == 1
    assert "stability.stable-image-core-v1:0" in warnings_emitted[0].message


def test_nova_provider_extraction() -> None:
    """Test that provider is correctly extracted from Nova model ID when not
    provided."""
    model = ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.amazon.nova-pro-v1:0",
        region_name="us-west-2",
    )
    assert model.provider == "amazon"


def test__messages_to_bedrock_strips_trailing_whitespace_string() -> None:
    """
    Test that _messages_to_bedrock strips trailing whitespace from string
    AIMessage content.
    """
    messages = [
        SystemMessage(content="System message"),
        HumanMessage(content="Human message"),
        AIMessage(content="AI message with trailing whitespace    \n  \t  "),
    ]

    bedrock_messages, _ = _messages_to_bedrock(messages)

    assert (
        bedrock_messages[1]["content"][0]["text"]
        == "AI message with trailing whitespace"
    )


def test__messages_to_bedrock_strips_trailing_whitespace_blocks() -> None:
    """
    Test that _messages_to_bedrock strips trailing whitespace from block
    AIMessage content.
    """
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

    bedrock_messages, _ = _messages_to_bedrock(messages)

    assert (
        bedrock_messages[1]["content"][0]["text"]
        == "AI message with trailing whitespace"
    )
    assert (
        bedrock_messages[1]["content"][1]["text"]
        == "Another text block with whitespace"
    )


def test__messages_to_bedrock_preserves_whitespace_non_last_aimessage_string() -> None:
    """
    Test that _messages_to_bedrock preserves trailing whitespace in non-last AIMessages.
    """
    messages = [
        SystemMessage(content="System message"),
        HumanMessage(content="First human message"),
        AIMessage(content="AI message with trailing whitespace    \n  \t  "),
        HumanMessage(content="Second human message"),
    ]

    bedrock_messages, _ = _messages_to_bedrock(messages)

    assert (
        bedrock_messages[1]["content"][0]["text"]
        == "AI message with trailing whitespace    \n  \t  "
    )


def test__messages_to_bedrock_preserves_whitespace_non_last_aimessage_blocks() -> None:
    """
    Test that _messages_to_bedrock preserves trailing whitespace in non-last AIMessages.
    """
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

    bedrock_messages, _ = _messages_to_bedrock(messages)

    assert (
        bedrock_messages[1]["content"][0]["text"]
        == "AI message with trailing whitespace    \n  \t  "
    )


@pytest.mark.parametrize(
    "system_prompt_parameter, expected_system",
    [
        # No system parameter → use only the system message from messages
        (None, [{"text": "System message"}]),
        # Simple string input → converted into a dict with text
        (
            ["System message from param"],
            [
                {"text": "System message from param"},
                {"text": "System message"},
            ],
        ),
        # Dict input → passed through as-is
        (
            [
                {
                    "text": "Structured system message",
                    "guardContent": {"text": {"text": "guarded"}},
                }
            ],
            [
                {
                    "text": "Structured system message",
                    "guardContent": {"text": {"text": "guarded"}},
                },
                {"text": "System message"},
            ],
        ),
        # Mixed string and dict → both should be handled correctly
        (
            [
                "Simple system prompt",
                {"text": "Advanced system prompt", "cachePoint": {"type": "default"}},
            ],
            [
                {"text": "Simple system prompt"},
                {"text": "Advanced system prompt", "cachePoint": {"type": "default"}},
                {"text": "System message"},
            ],
        ),
    ],
)
def test__messages_to_bedrock_appends_system_prompt_from_parameter(
    system_prompt_parameter: List[str | Dict[str, Any]] | None,
    expected_system: List[Dict[str, Any]],
) -> None:
    messages = [
        SystemMessage(content="System message"),
        HumanMessage(content="First human message"),
    ]

    _, actual_system = _messages_to_bedrock(messages, system_prompt_parameter)

    assert actual_system == expected_system


@mock.patch("langchain_aws.chat_models.bedrock_converse.create_aws_client")
def test_bedrock_client_inherits_from_runtime_client(
    mock_create_client: mock.Mock,
) -> None:
    """Test that bedrock_client inherits region and config from runtime client."""
    mock_runtime_client = mock.Mock()
    mock_bedrock_client = mock.Mock()

    mock_runtime_client.meta.region_name = "us-west-2"
    mock.Mock()

    def side_effect(service_name: str, **kwargs: Any) -> mock.Mock:
        if service_name == "bedrock":
            return mock_bedrock_client
        elif service_name == "bedrock-runtime":
            return mock_runtime_client
        return mock.Mock()

    mock_create_client.side_effect = side_effect

    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)
        ChatBedrockConverse(
            model="us.meta.llama3-3-70b-instruct-v1:0", client=mock_runtime_client
        )

        mock_create_client.assert_called_with(
            region_name="us-west-2",
            credentials_profile_name=None,
            aws_access_key_id=None,
            aws_secret_access_key=None,
            aws_session_token=None,
            endpoint_url=None,
            config=None,
            service_name="bedrock",
            api_key=None,
        )


@mock.patch("langchain_aws.chat_models.bedrock_converse.create_aws_client")
def test_bedrock_client_uses_explicit_values_over_runtime_client(
    mock_create_client: mock.Mock,
) -> None:
    """Test that explicitly provided values override those from runtime client."""
    mock_runtime_client = mock.Mock()
    mock_bedrock_client = mock.Mock()

    mock_runtime_client.meta.region_name = "us-west-2"
    mock.Mock()
    mock.Mock()

    def side_effect(service_name: str, **kwargs: Any) -> mock.Mock:
        if service_name == "bedrock":
            return mock_bedrock_client
        elif service_name == "bedrock-runtime":
            return mock_runtime_client
        return mock.Mock()

    mock_create_client.side_effect = side_effect

    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)
        ChatBedrockConverse(
            model="us.meta.llama3-3-70b-instruct-v1:0",
            client=mock_runtime_client,
            region_name="us-east-1",
        )

        mock_create_client.assert_called_with(
            region_name="us-east-1",
            credentials_profile_name=None,
            aws_access_key_id=None,
            aws_secret_access_key=None,
            aws_session_token=None,
            endpoint_url=None,
            config=None,
            service_name="bedrock",
            api_key=None,
        )


def test__has_tool_use_or_result_blocks() -> None:
    """Test detection of toolUse and toolResult blocks in messages."""
    # No tool blocks
    messages_no_tools = [{"role": "user", "content": [{"text": "Hello"}]}]
    assert not _has_tool_use_or_result_blocks(messages_no_tools)

    # With toolUse blocks
    messages_with_tools = [
        {"role": "assistant", "content": [{"toolUse": {"name": "calc"}}]}
    ]
    assert _has_tool_use_or_result_blocks(messages_with_tools)


def test__convert_tool_blocks_to_text() -> None:
    """Test conversion of toolUse and toolResult blocks to text format."""
    input_messages: List[Dict[str, Any]] = [
        {
            "role": "assistant",
            "content": [
                {"text": "Calculating..."},
                {"toolUse": {"toolUseId": "1", "name": "calc", "input": {"a": 5}}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"toolResult": {"toolUseId": "1", "content": [{"text": "10"}]}}
            ],
        },
    ]

    result = _convert_tool_blocks_to_text(input_messages)

    # Check toolUse converted to text
    assert '[Called calc with parameters: {"a": 5}]' in result[0]["content"][1]["text"]

    # Check toolResult converted to text
    assert "[Tool output: 10]" in result[1]["content"][0]["text"]


def test_tool_conversion_warning_integration() -> None:
    """Test that tool blocks without toolConfig trigger conversion and warning."""
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Done"}]}},
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
    )

    messages = [
        AIMessage(
            content="",
            tool_calls=[ToolCall(name="calc", args={"x": 1}, id="1", type="tool_call")],
        )
    ]

    with pytest.warns(
        RuntimeWarning, match="Tool messages were passed without toolConfig"
    ):
        llm.invoke(messages)

    # Verify conversion happened
    call_args = mocked_client.converse.call_args[1]["messages"]
    assert any("Called calc" in str(block) for block in call_args[0]["content"])


def test_get_num_tokens_from_messages_supported_model() -> None:
    """Test get_num_tokens_from_messages for models that support count_tokens API."""
    mocked_client = mock.MagicMock()
    mocked_client.count_tokens.return_value = {"inputTokens": 42}

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        region_name="us-east-1",
    )

    messages: List[BaseMessage] = [
        HumanMessage(content="What is the capital of France?")
    ]
    token_count = llm.get_num_tokens_from_messages(messages)

    assert token_count == 42
    mocked_client.count_tokens.assert_called_once()

    # Verify API call format
    call_args = mocked_client.count_tokens.call_args
    assert call_args[1]["modelId"] == "anthropic.claude-haiku-4-5-20251001-v1:0"
    assert "converse" in call_args[1]["input"]


def test_get_num_tokens_from_messages_unsupported_model_fallback() -> None:
    """Test fallback behavior for unsupported models."""
    mocked_client = mock.MagicMock()

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="amazon.titan-text-express-v1",
        region_name="us-west-2",
    )

    messages: List[BaseMessage] = [HumanMessage(content="Hello")]

    with mock.patch.object(
        BaseChatModel, "get_num_tokens_from_messages", return_value=10
    ) as mock_base:
        token_count = llm.get_num_tokens_from_messages(messages)
        assert token_count == 10
        mock_base.assert_called_once()

    mocked_client.count_tokens.assert_not_called()


def test_get_num_tokens_from_messages_api_error_fallback() -> None:
    """Test fallback when count_tokens API fails."""
    mocked_client = mock.MagicMock()
    mocked_client.count_tokens.side_effect = Exception("API Error")

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        region_name="us-west-2",
    )

    messages: List[BaseMessage] = [HumanMessage(content="Hello")]

    with mock.patch.object(
        BaseChatModel, "get_num_tokens_from_messages", return_value=5
    ) as mock_base:
        token_count = llm.get_num_tokens_from_messages(messages)
        assert token_count == 5
        mock_base.assert_called_once()


def test_bind_tools_with_nova_system_tool_instances() -> None:
    """Test bind_tools with NovaSystemTool instances."""
    from langchain_aws.tools import NovaCodeInterpreterTool, NovaGroundingTool

    chat_model = ChatBedrockConverse(
        model="amazon.nova-2-lite-v1:0", region_name="us-east-1"
    )  # type: ignore[call-arg]

    # Test with NovaGroundingTool
    chat_model_with_grounding = chat_model.bind_tools([NovaGroundingTool()])
    tools = cast(RunnableBinding, chat_model_with_grounding).kwargs["toolConfig"][
        "tools"
    ]
    assert len(tools) == 1
    assert tools[0] == {"systemTool": {"name": "nova_grounding"}}

    # Test with NovaCodeInterpreterTool
    chat_model_with_code = chat_model.bind_tools([NovaCodeInterpreterTool()])
    tools = cast(RunnableBinding, chat_model_with_code).kwargs["toolConfig"]["tools"]
    assert len(tools) == 1
    assert tools[0] == {"systemTool": {"name": "nova_code_interpreter"}}

    # Test with both system tools
    chat_model_with_both = chat_model.bind_tools(
        [NovaGroundingTool(), NovaCodeInterpreterTool()]
    )
    tools = cast(RunnableBinding, chat_model_with_both).kwargs["toolConfig"]["tools"]
    assert len(tools) == 2
    assert tools[0] == {"systemTool": {"name": "nova_grounding"}}
    assert tools[1] == {"systemTool": {"name": "nova_code_interpreter"}}


def test_bind_tools_with_system_tool_name_strings() -> None:
    """Test bind_tools with system tool name strings."""
    chat_model = ChatBedrockConverse(
        model="amazon.nova-2-lite-v1:0", region_name="us-east-1"
    )  # type: ignore[call-arg]

    # Test with direct string
    chat_model_with_grounding = chat_model.bind_tools(["nova_grounding"])
    tools = cast(RunnableBinding, chat_model_with_grounding).kwargs["toolConfig"][
        "tools"
    ]
    assert len(tools) == 1
    assert tools[0] == {"systemTool": {"name": "nova_grounding"}}

    # Test with direct string
    chat_model_with_code = chat_model.bind_tools(["nova_code_interpreter"])
    tools = cast(RunnableBinding, chat_model_with_code).kwargs["toolConfig"]["tools"]
    assert len(tools) == 1
    assert tools[0] == {"systemTool": {"name": "nova_code_interpreter"}}

    # Test with both as strings
    chat_model_with_both = chat_model.bind_tools(
        ["nova_grounding", "nova_code_interpreter"]
    )
    tools = cast(RunnableBinding, chat_model_with_both).kwargs["toolConfig"]["tools"]
    assert len(tools) == 2
    assert tools[0] == {"systemTool": {"name": "nova_grounding"}}
    assert tools[1] == {"systemTool": {"name": "nova_code_interpreter"}}


def test_bind_tools_with_mixed_system_and_custom_tools() -> None:
    """Test bind_tools with mixed system and custom tools."""
    from langchain_aws.tools import NovaGroundingTool

    chat_model = ChatBedrockConverse(
        model="amazon.nova-2-lite-v1:0", region_name="us-east-1"
    )  # type: ignore[call-arg]

    # Mix NovaGroundingTool with custom GetWeather tool
    chat_model_with_mixed = chat_model.bind_tools([GetWeather, NovaGroundingTool()])
    tools = cast(RunnableBinding, chat_model_with_mixed).kwargs["toolConfig"]["tools"]
    assert len(tools) == 2

    # First tool: Bedrock Converse expects toolSpec
    assert "toolSpec" in tools[0]
    assert tools[0]["toolSpec"]["name"] == "GetWeather"
    assert "inputSchema" in tools[0]["toolSpec"]

    # Second tool should be the system tool
    assert tools[1] == {"systemTool": {"name": "nova_grounding"}}


def test_bind_tools_mixed_system_custom_no_openai_tool_keys() -> None:
    """Test bind_tools with mixed system and custom tools."""
    from langchain_core.tools import tool

    from langchain_aws.tools import NovaGroundingTool

    @tool
    def dummy_add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    chat_model = ChatBedrockConverse(
        model="us.amazon.nova-premier-v1:0", region_name="us-east-1"
    )  # type: ignore[call-arg]

    bound = chat_model.bind_tools([NovaGroundingTool(), dummy_add])
    tools = cast(RunnableBinding, bound).kwargs["toolConfig"]["tools"]
    assert len(tools) == 2
    for entry in tools:
        assert "type" not in entry
        assert "function" not in entry
    assert "toolSpec" in tools[0]
    assert tools[0]["toolSpec"]["name"] == "dummy_add"
    assert tools[1] == {"systemTool": {"name": "nova_grounding"}}


def test_bind_tools_mixed_system_custom_strict_on_tool_spec() -> None:
    """Test ``strict`` is applied to toolSpec when merging."""
    from langchain_aws.tools import NovaGroundingTool

    chat_model = ChatBedrockConverse(
        model="amazon.nova-2-lite-v1:0", region_name="us-east-1"
    )  # type: ignore[call-arg]

    bound = chat_model.bind_tools([GetWeather, NovaGroundingTool()], strict=True)
    tools = cast(RunnableBinding, bound).kwargs["toolConfig"]["tools"]
    assert tools[0]["toolSpec"]["strict"] is True


def test_bind_tools_system_tools_with_tool_choice() -> None:
    """Test that tool_choice works with system tools."""
    from langchain_aws.tools import NovaGroundingTool

    chat_model = ChatBedrockConverse(
        model="amazon.nova-2-lite-v1:0", region_name="us-east-1"
    )  # type: ignore[call-arg]

    # Test with auto tool choice
    chat_model_with_tools = chat_model.bind_tools(
        [NovaGroundingTool()], tool_choice="auto"
    )
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["toolConfig"][
        "toolChoice"
    ] == {"auto": {}}

    # Test with any tool choice
    with pytest.warns(UserWarning, match="tool_choice=any"):
        chat_model_with_tools = chat_model.bind_tools(
            [NovaGroundingTool()], tool_choice="any"
        )
    assert cast(RunnableBinding, chat_model_with_tools).kwargs["toolConfig"][
        "toolChoice"
    ] == {"auto": {}}


def test_bind_tools_toolconfig_structure_with_system_tools() -> None:
    """Test that toolConfig structure is correct with system tools."""
    from langchain_aws.tools import NovaCodeInterpreterTool, NovaGroundingTool

    chat_model = ChatBedrockConverse(
        model="amazon.nova-2-lite-v1:0", region_name="us-east-1"
    )  # type: ignore[call-arg]

    # Bind tools with both system and custom tools
    chat_model_with_tools = chat_model.bind_tools(
        [GetWeather, NovaGroundingTool(), NovaCodeInterpreterTool()],
        tool_choice="auto",
    )

    bound_kwargs = cast(RunnableBinding, chat_model_with_tools).kwargs

    # Verify toolConfig is present
    assert "toolConfig" in bound_kwargs
    tool_config = bound_kwargs["toolConfig"]

    # Verify tools are present in toolConfig
    assert "tools" in tool_config
    tools = tool_config["tools"]
    assert len(tools) == 3

    # Verify custom tool uses Bedrock toolSpec (not OpenAI type/function)
    assert "toolSpec" in tools[0]
    assert tools[0]["toolSpec"]["name"] == "GetWeather"

    # Verify system tools format
    assert tools[1] == {"systemTool": {"name": "nova_grounding"}}
    assert tools[2] == {"systemTool": {"name": "nova_code_interpreter"}}

    # Verify toolChoice is present in toolConfig
    assert "toolChoice" in tool_config
    assert tool_config["toolChoice"] == {"auto": {}}


def test_bind_tools_formats_custom_tools_to_dicts() -> None:
    """Test that custom tools are dict formatted with no Nova tools present."""
    from langchain_core.tools import tool

    @tool
    def my_custom_tool(query: str) -> str:
        """A simple test tool.

        Args:
            query: The query string.
        """
        return f"Result for: {query}"

    chat_model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", region_name="us-east-1"
    )  # type: ignore[call-arg]

    chat_model_with_tools = chat_model.bind_tools([my_custom_tool])

    bound_kwargs = cast(RunnableBinding, chat_model_with_tools).kwargs

    assert "tools" in bound_kwargs
    assert "toolConfig" not in bound_kwargs

    tools = bound_kwargs["tools"]
    assert isinstance(tools, list)
    assert len(tools) == 1

    tool_def = tools[0]
    assert isinstance(tool_def, dict), f"Expected dict, got {type(tool_def)}"

    assert tool_def.get("type") == "function"
    assert "function" in tool_def
    assert tool_def["function"].get("name") == "my_custom_tool"


def test_bind_tools_strict_true() -> None:
    """Test that strict=True sets the flag and applies schema transforms."""
    chat_model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", region_name="us-east-1"
    )  # type: ignore[call-arg]
    chat_model_with_tools = chat_model.bind_tools([GetWeather], strict=True)

    bound_kwargs = cast(RunnableBinding, chat_model_with_tools).kwargs
    tools = bound_kwargs["tools"]
    assert len(tools) == 1

    func = tools[0]["function"]
    assert func["strict"] is True
    assert "location" in func["parameters"]["required"]
    assert func["parameters"]["additionalProperties"] is False


def test_bind_tools_strict_none_default() -> None:
    """Test that default strict=None does not include strict key in tool definition."""
    chat_model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", region_name="us-east-1"
    )  # type: ignore[call-arg]
    chat_model_with_tools = chat_model.bind_tools([GetWeather])

    bound_kwargs = cast(RunnableBinding, chat_model_with_tools).kwargs
    func = bound_kwargs["tools"][0]["function"]
    assert "strict" not in func


def test_bind_tools_strict_false() -> None:
    """Test that strict=False explicitly sets strict to False."""
    chat_model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", region_name="us-east-1"
    )  # type: ignore[call-arg]
    chat_model_with_tools = chat_model.bind_tools([GetWeather], strict=False)

    bound_kwargs = cast(RunnableBinding, chat_model_with_tools).kwargs
    func = bound_kwargs["tools"][0]["function"]
    assert func["strict"] is False


def test_format_tools_preserves_strict() -> None:
    """Test that _format_tools preserves strict when converting to Bedrock toolSpec."""
    openai_tool = {
        "type": "function",
        "function": {
            "name": "GetWeather",
            "description": "Get the current weather in a given location",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state",
                    }
                },
                "required": ["location"],
                "additionalProperties": False,
            },
        },
    }
    result = _format_tools([openai_tool])
    assert len(result) == 1
    tool_spec = result[0]["toolSpec"]
    assert tool_spec["strict"] is True
    assert tool_spec["name"] == "GetWeather"
    assert "inputSchema" in tool_spec


def test_bind_tools_strict_with_tool_choice() -> None:
    """Test that strict and tool_choice work together without interference."""
    chat_model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", region_name="us-east-1"
    )  # type: ignore[call-arg]
    chat_model_with_tools = chat_model.bind_tools(
        [GetWeather], strict=True, tool_choice="auto"
    )

    bound_kwargs = cast(RunnableBinding, chat_model_with_tools).kwargs
    assert bound_kwargs["tool_choice"] == {"auto": {}}
    func = bound_kwargs["tools"][0]["function"]
    assert func["strict"] is True


def test_with_structured_output_passes_strict_to_bind_tools() -> None:
    """Test that with_structured_output passes strict through to bind_tools."""
    chat_model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", region_name="us-east-1"
    )  # type: ignore[call-arg]
    structured = chat_model.with_structured_output(GetWeather, strict=True)
    llm = structured.first  # type: ignore[attr-defined]
    bound_kwargs = cast(RunnableBinding, llm).kwargs
    func = bound_kwargs["tools"][0]["function"]
    assert func["strict"] is True


def test_reasoning_config_validation_accepts_strings() -> None:
    """Test that reasoning config validation accepts string values."""
    # Should not raise an error with string values
    for effort in ["low", "medium", "high"]:
        llm = ChatBedrockConverse(
            model="amazon.nova-2-lite-v1:0",
            region_name="us-east-1",
            additional_model_request_fields={
                "reasoningConfig": {"type": "enabled", "maxReasoningEffort": effort}
            },
        )  # type: ignore[call-arg]
        assert llm is not None


def test_reasoning_config_validation_rejects_invalid_effort() -> None:
    """Test that reasoning config validation rejects invalid effort levels."""
    with pytest.raises(
        ValueError,
        match=(
            "Invalid maxReasoningEffort: 'invalid'.*"
            "Must be one of: \\['low', 'medium', 'high'\\]"
        ),
    ):
        ChatBedrockConverse(
            model="amazon.nova-2-lite-v1:0",
            region_name="us-east-1",
            additional_model_request_fields={
                "reasoningConfig": {"type": "enabled", "maxReasoningEffort": "invalid"}
            },
        )  # type: ignore[call-arg]


def test_reasoning_config_validation_requires_max_effort_when_enabled() -> None:
    """Test that reasoning config validation requires maxReasoningEffort."""
    with pytest.raises(
        ValueError,
        match=(
            "When reasoningConfig type is 'enabled', "
            "'maxReasoningEffort' must be specified"
        ),
    ):
        ChatBedrockConverse(
            model="amazon.nova-2-lite-v1:0",
            region_name="us-east-1",
            additional_model_request_fields={"reasoningConfig": {"type": "enabled"}},
        )  # type: ignore[call-arg]


def test_reasoning_config_validation_disabled_no_effort_required() -> None:
    """Test that maxReasoningEffort is not required when reasoning is disabled."""
    # Should not raise an error when type is disabled
    llm = ChatBedrockConverse(
        model="amazon.nova-2-lite-v1:0",
        region_name="us-east-1",
        additional_model_request_fields={"reasoningConfig": {"type": "disabled"}},
    )  # type: ignore[call-arg]
    assert llm is not None


def test_reasoning_config_validation_no_config() -> None:
    """Test that validation passes when no reasoning config is provided."""
    # Should not raise an error when no reasoningConfig is provided
    llm = ChatBedrockConverse(
        model="amazon.nova-2-lite-v1:0",
        region_name="us-east-1",
    )  # type: ignore[call-arg]
    assert llm is not None


def test_reasoning_config_validation_rejects_invalid_type() -> None:
    """Test that reasoning config validation rejects invalid effort types."""
    with pytest.raises(
        ValueError,
        match=(
            "Invalid maxReasoningEffort type: int.*"
            "Must be a string, one of: \\['low', 'medium', 'high'\\]"
        ),
    ):
        ChatBedrockConverse(
            model="amazon.nova-2-lite-v1:0",
            region_name="us-east-1",
            additional_model_request_fields={
                "reasoningConfig": {"type": "enabled", "maxReasoningEffort": 123}
            },
        )  # type: ignore[call-arg]


# These tests inject `profile=` directly at construction rather than relying on
# `_profiles.py` containing real data for the model id used.


def test_reasoning_effort_claude_translates_to_thinking_and_output_config() -> None:
    """Test reasoning_effort maps to thinking(adaptive) + output_config.effort."""
    llm = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-5",
        region_name="us-east-1",
        reasoning_effort="high",
        profile={"reasoning_effort_levels": ["low", "medium", "high", "xhigh", "max"]},
    )  # type: ignore[call-arg]
    assert llm.additional_model_request_fields == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }


def test_reasoning_effort_explicit_thinking_wins() -> None:
    """Test explicit additional_model_request_fields keys beat reasoning_effort."""
    llm = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-5",
        region_name="us-east-1",
        reasoning_effort="high",
        additional_model_request_fields={
            "thinking": {"type": "enabled", "budget_tokens": 2000}
        },
        profile={"reasoning_effort_levels": ["low", "medium", "high", "xhigh", "max"]},
    )  # type: ignore[call-arg]
    assert llm.additional_model_request_fields == {
        "thinking": {"type": "enabled", "budget_tokens": 2000},
        "output_config": {"effort": "high"},
    }


def test_reasoning_effort_call_time_overrides_constructor() -> None:
    """Test call-time reasoning_effort overrides the constructor value."""
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }
    llm = ChatBedrockConverse(
        client=mocked_client,
        model="us.anthropic.claude-sonnet-5",
        region_name="us-east-1",
        reasoning_effort="low",
        profile={"reasoning_effort_levels": ["low", "medium", "high", "xhigh", "max"]},
    )  # type: ignore[call-arg]

    llm.invoke([HumanMessage(content="Hi")], reasoning_effort="high")

    call_kwargs = mocked_client.converse.call_args[1]
    additional_fields = call_kwargs["additionalModelRequestFields"]
    assert additional_fields == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }


def test_reasoning_effort_nova2_translates_to_reasoning_config() -> None:
    """Test reasoning_effort maps to Nova 2's reasoningConfig and unsets maxTokens."""
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }
    llm = ChatBedrockConverse(
        client=mocked_client,
        model="amazon.nova-2-lite-v1:0",
        region_name="us-east-1",
        reasoning_effort="high",
        profile={"reasoning_effort_levels": ["low", "medium", "high"]},
    )  # type: ignore[call-arg]
    assert llm.additional_model_request_fields == {
        "reasoningConfig": {"type": "enabled", "maxReasoningEffort": "high"}
    }

    llm.invoke([HumanMessage(content="Hi")])

    call_kwargs = mocked_client.converse.call_args[1]
    assert "maxTokens" not in call_kwargs["inferenceConfig"]


def test_reasoning_effort_nova2_invalid_level_raises() -> None:
    """Test an effort level unsupported by the model's profile raises ValueError."""
    with pytest.raises(ValueError, match="reasoning_effort='xhigh' is not supported"):
        ChatBedrockConverse(
            model="amazon.nova-2-lite-v1:0",
            region_name="us-east-1",
            reasoning_effort="xhigh",
            profile={"reasoning_effort_levels": ["low", "medium", "high"]},
        )  # type: ignore[call-arg]


def test_reasoning_effort_gpt_oss_flat() -> None:
    """Test reasoning_effort maps to a flat key for gpt-oss models."""
    llm = ChatBedrockConverse(
        model="openai.gpt-oss-120b-1:0",
        region_name="us-east-1",
        reasoning_effort="medium",
        profile={"reasoning_effort_levels": ["low", "medium", "high"]},
    )  # type: ignore[call-arg]
    assert llm.additional_model_request_fields == {"reasoning_effort": "medium"}


def test_reasoning_effort_gpt_oss_invalid_level_raises() -> None:
    """Test a level unsupported by gpt-oss's profile raises ValueError."""
    with pytest.raises(ValueError, match="reasoning_effort='xhigh' is not supported"):
        ChatBedrockConverse(
            model="openai.gpt-oss-120b-1:0",
            region_name="us-east-1",
            reasoning_effort="xhigh",
            profile={"reasoning_effort_levels": ["low", "medium", "high"]},
        )  # type: ignore[call-arg]


def test_reasoning_effort_gpt_5() -> None:
    """Test reasoning effort use with GPT-5.x."""
    llm = ChatBedrockConverse(
        model="us.openai.gpt-5.6-terra",
        region_name="us-east-1",
        reasoning_effort="none",
    )  # type: ignore[call-arg]
    assert llm.additional_model_request_fields == {"reasoning": {"effort": "none"}}


def test_reasoning_effort_gpt_6_nested() -> None:
    """Test reasoning effort use with GPT-6."""
    llm = ChatBedrockConverse(
        model="global.openai.gpt-6-astra",
        region_name="us-east-1",
        reasoning_effort="max",
    )  # type: ignore[call-arg]
    assert llm.additional_model_request_fields == {"reasoning": {"effort": "max"}}


def test_reasoning_effort_gpt_6_rejects_none() -> None:
    """Test `none` is rejected with a helpful error for GPT-6."""
    with pytest.raises(ValueError, match="reasoning_effort='none' is not supported"):
        ChatBedrockConverse(
            model="openai.gpt-6-astra",
            region_name="us-east-1",
            reasoning_effort="none",
        )  # type: ignore[call-arg]


@pytest.mark.parametrize("model", ["us.openai.gpt-6-sol", "global.openai.gpt-6-luna"])
@pytest.mark.parametrize("effort", ["none", "max"])
def test_reasoning_effort_gpt_6_sol_luna(
    model: str, effort: Literal["none", "max"]
) -> None:
    """Test reasoning effort use with GPT-6 Sol and Luna."""
    llm = ChatBedrockConverse(
        model=model,
        region_name="us-east-1",
        reasoning_effort=effort,
        profile={
            "reasoning_effort_levels": ["none", "low", "medium", "high", "xhigh", "max"]
        },
    )  # type: ignore[call-arg]
    assert llm.additional_model_request_fields == {"reasoning": {"effort": effort}}


def test_reasoning_effort_unsupported_model_warns() -> None:
    """Test reasoning_effort on a model with no known translation warns and no-ops."""
    with pytest.warns(UserWarning, match="reasoning_effort is not supported"):
        llm = ChatBedrockConverse(
            model="meta.llama3-1-70b-instruct-v1:0",
            region_name="us-east-1",
            reasoning_effort="high",
        )  # type: ignore[call-arg]
    assert not llm.additional_model_request_fields


def test_reasoning_effort_older_claude_model_warns_not_translates() -> None:
    """Test reasoning_effort on a Claude model without declared levels warns.

    Regression test: reasoning_effort must only translate for Claude models
    whose profile explicitly declares reasoning_effort_levels (opus-5/
    sonnet-5), not for every model matching "claude" in the id.
    """
    with pytest.warns(UserWarning, match="reasoning_effort is not supported"):
        llm = ChatBedrockConverse(
            model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
            region_name="us-east-1",
            reasoning_effort="high",
        )  # type: ignore[call-arg]
    assert not llm.additional_model_request_fields


def test_reasoning_effort_moonshot_flat() -> None:
    """Test reasoning_effort maps to a flat key for Moonshot Kimi K2 models."""
    llm = ChatBedrockConverse(
        model="moonshot.kimi-k2-thinking",
        region_name="us-east-1",
        reasoning_effort="max",
        profile={"reasoning_effort_levels": ["low", "high", "max"]},
    )  # type: ignore[call-arg]
    assert llm.additional_model_request_fields == {"reasoning_effort": "max"}


def test_reasoning_effort_zai_glm_flat() -> None:
    """Test reasoning_effort maps to a flat key for Z.ai GLM models."""
    llm = ChatBedrockConverse(
        model="us.zai.glm-5.3",
        region_name="us-east-1",
        reasoning_effort="xhigh",
    )  # type: ignore[call-arg]
    assert llm.additional_model_request_fields == {"reasoning_effort": "xhigh"}


def test_reasoning_effort_moonshot_invalid_level_raises() -> None:
    """Test a level unsupported by Moonshot's profile (no "medium") raises."""
    with pytest.raises(ValueError, match="reasoning_effort='medium' is not supported"):
        ChatBedrockConverse(
            model="moonshot.kimi-k2-thinking",
            region_name="us-east-1",
            reasoning_effort="medium",
            profile={"reasoning_effort_levels": ["low", "high", "max"]},
        )  # type: ignore[call-arg]


def test_iam_permission_error_detection() -> None:
    """Test that IAM permission errors for InvokeTool are detected and enhanced."""
    from botocore.exceptions import ClientError

    from langchain_aws.chat_models.bedrock_converse import _handle_bedrock_error

    # Create a mock AccessDeniedException for InvokeTool
    error_response: Any = {
        "Error": {
            "Code": "AccessDeniedException",
            "Message": (
                "User: arn:aws:iam::834212829299:user/demo is not authorized to "
                "perform: bedrock:InvokeTool on resource: "
                "arn:aws:bedrock::834212829299:system-tool/amazon.nova_grounding "
                "with an explicit deny in an identity-based policy"
            ),
        },
        "ResponseMetadata": {"RequestId": "test-request-id"},
    }
    error = ClientError(error_response, "Converse")  # type: ignore[arg-type]

    # Should raise ValueError with enhanced message
    with pytest.raises(ValueError) as exc_info:
        _handle_bedrock_error(error)

    error_message = str(exc_info.value)
    assert "bedrock:InvokeTool" in error_message
    assert "IAM permission" in error_message
    assert "Example policy statement" in error_message
    assert "Original error" in error_message


def test_iam_permission_error_other_access_denied() -> None:
    """Test that other AccessDeniedException errors are not modified."""
    from botocore.exceptions import ClientError

    from langchain_aws.chat_models.bedrock_converse import _handle_bedrock_error

    # Create a mock AccessDeniedException without InvokeTool
    error_response: Any = {
        "Error": {
            "Code": "AccessDeniedException",
            "Message": "User is not authorized to perform: bedrock:InvokeModel",
        },
        "ResponseMetadata": {"RequestId": "test-request-id"},
    }
    error = ClientError(error_response, "Converse")  # type: ignore[arg-type]

    # Should re-raise the original error
    with pytest.raises(ClientError) as exc_info:
        _handle_bedrock_error(error)

    assert exc_info.value == error


def test_iam_permission_error_non_access_denied() -> None:
    """Test that non-AccessDeniedException errors are not modified."""
    from botocore.exceptions import ClientError

    from langchain_aws.chat_models.bedrock_converse import _handle_bedrock_error

    # Create a different error type
    error_response: Any = {
        "Error": {
            "Code": "ValidationException",
            "Message": "Invalid input",
        },
        "ResponseMetadata": {"RequestId": "test-request-id"},
    }
    error = ClientError(error_response, "Converse")  # type: ignore[arg-type]

    # Should re-raise the original error
    with pytest.raises(ClientError) as exc_info:
        _handle_bedrock_error(error)

    assert exc_info.value == error


def test_generate_with_iam_permission_error() -> None:
    """Test that _generate wraps IAM permission errors."""
    from botocore.exceptions import ClientError

    llm = ChatBedrockConverse(model="amazon.nova-2-lite-v1:0", region_name="us-east-1")

    # Mock the client to raise AccessDeniedException
    error_response: Any = {
        "Error": {
            "Code": "AccessDeniedException",
            "Message": (
                "User is not authorized to perform: bedrock:InvokeTool on resource: "
                "arn:aws:bedrock::123456789:system-tool/amazon.nova_grounding"
            ),
        },
        "ResponseMetadata": {"RequestId": "test-request-id"},
    }
    llm.client.converse = mock.Mock(side_effect=ClientError(error_response, "Converse"))

    # Should raise ValueError with enhanced message
    with pytest.raises(ValueError) as exc_info:
        llm.invoke("What's the weather?")

    error_message = str(exc_info.value)
    assert "bedrock:InvokeTool" in error_message
    assert "IAM permission" in error_message
    assert "Example policy statement" in error_message


def test_stream_with_iam_permission_error() -> None:
    """Test that _stream wraps IAM permission errors."""
    from botocore.exceptions import ClientError
    from langchain_core.messages import HumanMessage

    llm = ChatBedrockConverse(model="amazon.nova-2-lite-v1:0", region_name="us-east-1")

    # Mock the client to raise AccessDeniedException when converse_stream is called
    error_response: Any = {
        "Error": {
            "Code": "AccessDeniedException",
            "Message": (
                "User is not authorized to perform: bedrock:InvokeTool on resource: "
                "arn:aws:bedrock::123456789:system-tool/amazon.nova_grounding"
            ),
        },
        "ResponseMetadata": {"RequestId": "test-request-id"},
    }

    # Create a mock that raises the exception
    mock_client = mock.Mock()
    mock_client.converse_stream.side_effect = ClientError(
        error_response,  # type: ignore[arg-type]
        "Converse",
    )
    llm.client = mock_client

    # Should raise ValueError with enhanced message
    # Call _stream directly to avoid invoke() being called
    with pytest.raises(ValueError) as exc_info:
        # Consume the generator to trigger the error
        for _ in llm._stream([HumanMessage(content="What's the weather?")]):
            pass

    error_message = str(exc_info.value)
    assert "bedrock:InvokeTool" in error_message
    assert "IAM permission" in error_message
    assert "Example policy statement" in error_message


_INPUT_TOO_LONG = "Input is too long for requested model."


def _validation_error_response(message: str, code: str = "ValidationException") -> Any:
    return {
        "Error": {"Code": code, "Message": message},
        "ResponseMetadata": {"RequestId": "test-request-id"},
    }


def _bedrock_runtime_client() -> Any:
    # boto3.client is mocked in conftest; botocore gives a real client for Stubber.
    return botocore.session.get_session().create_client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )


@pytest.mark.parametrize(
    "message",
    [
        _INPUT_TOO_LONG,
        "The model returned the following errors: Input is too long for requested "
        "model.",
        "The model returned the following errors: Input Tokens Exceeded: Number of "
        "input tokens exceeds maximum length. Please update the input to try again.",
        "The model returned the following errors: This model's maximum context "
        "length is 131072 tokens. Please reduce the length of the prompt",
        "The model returned the following errors: Mantle streaming error for "
        'requestId 0: ErrorEvent { error: APIError { type: "BadRequestError", '
        "code: Some(400), message: \"Input length (450236) exceeds model's "
        'maximum context length (131072).", param: None } }',
        "prompt is too long: 1052304 tokens > 1000000 maximum",
        "The model returned the following errors: context_length_exceeded: Your "
        "input exceeds the context window of this model. Please adjust your input "
        "and try again.",
        "Your input exceeds the context window of this model.",
        "Input tokens exceed the configured limit of 272000 tokens. Your messages "
        "resulted in 450236 tokens.",
        "prompt tokens (450236) exceed model maximum (262144)",
        "Too many input tokens.",
        "The input (450236 tokens) is longer than the model's context length "
        "(131072 tokens).",
    ],
)
def test_context_overflow_error_detection(message: str) -> None:
    from botocore.exceptions import ClientError
    from langchain_core.exceptions import ContextOverflowError

    from langchain_aws.chat_models.bedrock_converse import (
        BedrockContextOverflowError,
        _handle_bedrock_error,
    )

    error = ClientError(_validation_error_response(message), "Converse")

    with pytest.raises(ContextOverflowError) as exc_info:
        _handle_bedrock_error(error)

    assert isinstance(exc_info.value, BedrockContextOverflowError)
    assert isinstance(exc_info.value, ClientError)
    assert exc_info.value.response == error.response
    assert exc_info.value.operation_name == "Converse"
    assert str(exc_info.value) == str(error)
    assert exc_info.value.__cause__ is error


@pytest.mark.parametrize(
    "message",
    [
        "The maximum tokens you requested exceeds the model limit of 64000. Try "
        "again with a maximum tokens value that is lower than 64000.",
        "Malformed input request: #: extraneous key [foo] is not permitted",
    ],
)
def test_context_overflow_ignores_other_validation_errors(message: str) -> None:
    from botocore.exceptions import ClientError

    from langchain_aws.chat_models.bedrock_converse import _handle_bedrock_error

    error = ClientError(_validation_error_response(message), "Converse")

    with pytest.raises(ClientError) as exc_info:
        _handle_bedrock_error(error)

    assert exc_info.value is error


def test_context_overflow_requires_validation_exception() -> None:
    from botocore.exceptions import ClientError

    from langchain_aws.chat_models.bedrock_converse import _handle_bedrock_error

    error = ClientError(
        _validation_error_response(_INPUT_TOO_LONG, code="ThrottlingException"),
        "Converse",
    )

    with pytest.raises(ClientError) as exc_info:
        _handle_bedrock_error(error)

    assert exc_info.value is error


def test_handle_bedrock_error_numeric_code_reraises_original() -> None:
    from botocore.exceptions import ClientError

    from langchain_aws.chat_models.bedrock_converse import _handle_bedrock_error

    response: Any = {
        "Error": {"Code": 400, "Message": "Request rejected"},
        "ResponseMetadata": {"HTTPStatusCode": 400},
    }
    error = ClientError(response, "Converse")

    with pytest.raises(ClientError) as exc_info:
        _handle_bedrock_error(error)
    assert exc_info.value is error

    client = mock.MagicMock()
    client.converse.side_effect = error
    llm = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-5",
        region_name="us-east-1",
        client=client,
    )
    with pytest.raises(ClientError) as exc_info:
        llm.invoke("hello")
    assert exc_info.value is error


def test_context_overflow_preserves_modeled_exception_type() -> None:
    from langchain_core.exceptions import ContextOverflowError

    from langchain_aws.chat_models.bedrock_converse import _handle_bedrock_error

    client = _bedrock_runtime_client()
    error = client.exceptions.ValidationException(
        _validation_error_response(_INPUT_TOO_LONG), "Converse"
    )

    with pytest.raises(client.exceptions.ValidationException) as exc_info:
        _handle_bedrock_error(error)

    assert isinstance(exc_info.value, ContextOverflowError)
    assert type(exc_info.value).__name__ == "ValidationException"


def test_context_overflow_error_survives_pickling() -> None:
    import pickle

    from botocore.exceptions import ClientError, EventStreamError
    from langchain_core.exceptions import ContextOverflowError

    from langchain_aws.chat_models.bedrock_converse import (
        BedrockContextOverflowError,
        _raise_if_context_overflow,
    )

    client = _bedrock_runtime_client()
    errors = [
        ClientError(_validation_error_response(_INPUT_TOO_LONG), "Converse"),
        client.exceptions.ValidationException(
            _validation_error_response(_INPUT_TOO_LONG), "Converse"
        ),
        EventStreamError(
            _validation_error_response(_INPUT_TOO_LONG, code="validationException"),
            "ConverseStream",
        ),
    ]
    for error in errors:
        with pytest.raises(ContextOverflowError) as exc_info:
            _raise_if_context_overflow(error)

        restored = pickle.loads(pickle.dumps(exc_info.value))

        assert isinstance(restored, BedrockContextOverflowError)
        assert isinstance(restored, ClientError)
        assert restored.response == error.response
        assert restored.operation_name == error.operation_name


def test_invoke_raises_context_overflow_error() -> None:
    from botocore.stub import Stubber
    from langchain_core.exceptions import ContextOverflowError

    client = _bedrock_runtime_client()
    llm = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-east-1",
        client=client,
    )
    stubber = Stubber(client)
    stubber.add_client_error(
        "converse",
        service_error_code="ValidationException",
        service_message=_INPUT_TOO_LONG,
        http_status_code=400,
    )

    with stubber, pytest.raises(ContextOverflowError) as exc_info:
        llm.invoke("hello")

    assert isinstance(exc_info.value, client.exceptions.ValidationException)


def test_stream_raises_context_overflow_error() -> None:
    from botocore.stub import Stubber
    from langchain_core.exceptions import ContextOverflowError

    client = _bedrock_runtime_client()
    llm = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-east-1",
        client=client,
    )
    stubber = Stubber(client)
    stubber.add_client_error(
        "converse_stream",
        service_error_code="ValidationException",
        service_message=_INPUT_TOO_LONG,
        http_status_code=400,
    )

    with stubber, pytest.raises(ContextOverflowError) as exc_info:
        list(llm.stream("hello"))

    assert isinstance(exc_info.value, client.exceptions.ValidationException)


def test_stream_raises_context_overflow_error_from_event_stream() -> None:
    from botocore.exceptions import EventStreamError
    from langchain_core.exceptions import ContextOverflowError

    llm = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", region_name="us-east-1"
    )
    error = EventStreamError(
        _validation_error_response(_INPUT_TOO_LONG, code="validationException"),
        "ConverseStream",
    )

    def _events() -> Iterator[dict]:
        raise error
        yield {}

    mock_client = mock.Mock()
    mock_client.converse_stream.return_value = {"stream": _events()}
    llm.client = mock_client

    with pytest.raises(ContextOverflowError) as exc_info:
        list(llm._stream([HumanMessage(content="hello")]))

    assert isinstance(exc_info.value, EventStreamError)
    assert exc_info.value.__cause__ is error


def test_stream_reraises_other_event_stream_errors() -> None:
    from botocore.exceptions import EventStreamError

    llm = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", region_name="us-east-1"
    )
    error = EventStreamError(
        _validation_error_response("Too many requests", code="throttlingException"),
        "ConverseStream",
    )

    def _events() -> Iterator[dict]:
        raise error
        yield {}

    mock_client = mock.Mock()
    mock_client.converse_stream.return_value = {"stream": _events()}
    llm.client = mock_client

    with pytest.raises(EventStreamError) as exc_info:
        list(llm._stream([HumanMessage(content="hello")]))

    assert exc_info.value is error


def test_reasoning_config_validation_only_applies_to_nova_2() -> None:
    """Test that reasoning config validation only applies to Nova 2 models."""
    # Should not raise an error for non-Nova-2 models even with invalid config
    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        additional_model_request_fields={
            "reasoningConfig": {"type": "enabled"}  # Missing maxReasoningEffort
        },
    )  # type: ignore[call-arg]
    assert llm is not None

    # Should not raise an error for Nova 1 models
    llm = ChatBedrockConverse(
        model="amazon.nova-lite-v1:0",
        region_name="us-east-1",
        additional_model_request_fields={
            "reasoningConfig": {"type": "enabled"}  # Missing maxReasoningEffort
        },
    )  # type: ignore[call-arg]
    assert llm is not None

    # Should raise an error for Nova 2 models with invalid config
    with pytest.raises(
        ValueError,
        match="When reasoningConfig type is 'enabled', "
        "'maxReasoningEffort' must be specified",
    ):
        ChatBedrockConverse(
            model="amazon.nova-2-lite-v1:0",
            region_name="us-east-1",
            additional_model_request_fields={
                "reasoningConfig": {"type": "enabled"}  # Missing maxReasoningEffort
            },
        )  # type: ignore[call-arg]


def test_service_tier_parameter() -> None:
    """Test that service_tier parameter is correctly set and passed."""
    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        service_tier="priority",
    )
    assert llm.service_tier == "priority"


@pytest.mark.parametrize(
    "service_tier",
    ["priority", "default", "flex", "reserved", "ultrafast"],
)
def test_service_tier_valid_values(service_tier: str) -> None:
    """Test that all valid service_tier values are accepted."""
    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        service_tier=service_tier,  # type: ignore[arg-type]
    )
    assert llm.service_tier == service_tier


def test_service_tier_in_converse_params() -> None:
    """Test that service_tier is included in _converse_params with correct format."""
    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        service_tier="priority",
    )

    params = llm._converse_params()
    assert params["serviceTier"] == {"type": "priority"}


def test_service_tier_none_not_in_params() -> None:
    """Test that service_tier is not in params when None."""
    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
    )

    params = llm._converse_params()
    assert "serviceTier" not in params


def test_service_tier_ultrafast_sent_in_additional_fields() -> None:
    """Converse's serviceTier rejects 'ultrafast', so it goes in the request body."""
    llm = ChatBedrockConverse(
        model="us.openai.gpt-6.2-astra",
        region_name="us-east-1",
        service_tier="ultrafast",
        additional_model_request_fields={"reasoning": {"effort": "low"}},
    )

    params = llm._converse_params()
    assert "serviceTier" not in params
    assert params["additionalModelRequestFields"] == {
        "reasoning": {"effort": "low"},
        "service_tier": "ultrafast",
    }
    assert llm.additional_model_request_fields == {"reasoning": {"effort": "low"}}


def test_service_tier_ultrafast_keeps_explicit_body_value() -> None:
    """A service_tier already set in additional_model_request_fields wins."""
    llm = ChatBedrockConverse(
        model="us.openai.gpt-6.2-astra",
        region_name="us-east-1",
        service_tier="ultrafast",
        additional_model_request_fields={"service_tier": "default"},
    )

    params = llm._converse_params()
    assert params["additionalModelRequestFields"] == {"service_tier": "default"}


def test_temperature_omitted_when_unsupported() -> None:
    """Models with ``temperature: False`` profile drop temperature/topP.

    Claude Opus 4.7+ rejects requests that include ``temperature`` or ``topP``
    with a Bedrock ValidationException. When the model profile reports that
    temperature is unsupported, both values must be dropped from the request.
    """
    llm = ChatBedrockConverse(
        model="anthropic.claude-opus-4-8",
        region_name="us-west-2",
        temperature=0,
        top_p=0.9,
    )
    assert llm.profile and llm.profile.get("temperature") is False

    with pytest.warns(UserWarning, match="does not support"):
        params = llm._converse_params()

    assert "temperature" not in params["inferenceConfig"]
    assert "topP" not in params["inferenceConfig"]


def test_temperature_kept_when_supported() -> None:
    """Models that support temperature keep the provided value (no warning)."""
    llm = ChatBedrockConverse(
        model="anthropic.claude-sonnet-4-6",
        region_name="us-west-2",
        temperature=0,
    )
    assert llm.profile and llm.profile.get("temperature") is True

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        params = llm._converse_params()

    assert params["inferenceConfig"]["temperature"] == 0


def test_service_tier_passed_to_converse() -> None:
    """Test that service_tier is passed to the converse API call."""
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        service_tier="priority",
    )

    messages = [HumanMessage(content="Hi")]
    llm.invoke(messages)

    # Verify converse was called with serviceTier in the correct format
    call_kwargs = mocked_client.converse.call_args[1]
    assert call_kwargs["serviceTier"] == {"type": "priority"}


def test_service_tier_ultrafast_passed_to_converse() -> None:
    """'ultrafast' reaches converse as additionalModelRequestFields.service_tier."""
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="us.openai.gpt-6.2-astra",
        region_name="us-east-1",
        service_tier="ultrafast",
    )
    llm.invoke([HumanMessage(content="Hi")])

    call_kwargs = mocked_client.converse.call_args[1]
    assert "serviceTier" not in call_kwargs
    assert call_kwargs["additionalModelRequestFields"] == {"service_tier": "ultrafast"}


def test_service_tier_passed_to_converse_stream() -> None:
    """Test that service_tier is passed to the converse_stream API call."""
    mocked_client = mock.MagicMock()
    mocked_client.converse_stream.return_value = {
        "stream": [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"delta": {"text": "Hi"}, "contentBlockIndex": 0}},
            {"messageStop": {"stopReason": "end_turn"}},
            {
                "metadata": {
                    "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}
                }
            },
        ]
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        service_tier="flex",
    )

    messages = [HumanMessage(content="Hi")]
    list(llm.stream(messages))

    # Verify converse_stream was called with serviceTier in the correct format
    call_kwargs = mocked_client.converse_stream.call_args[1]
    assert call_kwargs["serviceTier"] == {"type": "flex"}


def test_additional_model_request_fields_merge_no_duplicate_keys() -> None:
    """Test that additional_model_request_fields from constructor and invoke are merged
    correctly when both use the same key.

    This test ensures that when additional_model_request_fields is provided both
    at initialization and at invocation, the final request contains only one
    field and the invoke value wins.
    """
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    # Create model with additional_model_request_fields in constructor (snake_case)
    llm = ChatBedrockConverse(
        client=mocked_client,
        model="openai.gpt-oss-120b-1:0",
        region_name="us-west-2",
        additional_model_request_fields={"reasoning_effort": "low"},
    )

    messages = [HumanMessage(content="Hi")]
    # Call invoke with additional_model_request_fields in kwargs (snake_case)
    llm.invoke(
        messages,
        additional_model_request_fields={"reasoning_effort": "medium"},
    )

    # Verify converse was called
    assert mocked_client.converse.called
    call_kwargs = mocked_client.converse.call_args[1]

    # Verify additionalModelRequestFields exists and is a dict
    assert "additionalModelRequestFields" in call_kwargs
    additional_fields = call_kwargs["additionalModelRequestFields"]
    assert isinstance(additional_fields, dict)

    # Verify the key is passed through exactly as provided
    assert "reasoning_effort" in additional_fields
    assert "reasoningEffort" not in additional_fields

    # Verify the value is from invoke (invoke overrides constructor)
    assert additional_fields["reasoning_effort"] == "medium"

    # Verify no duplicate keys exist
    keys = list(additional_fields.keys())
    assert len(keys) == 1
    assert keys[0] == "reasoning_effort"


def test_additional_model_request_fields_merge_constructor_only() -> None:
    """Test correctness of additional_model_request_fields from constructor only."""
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="openai.gpt-oss-120b-1:0",
        region_name="us-west-2",
        additional_model_request_fields={"reasoning_effort": "low"},
    )

    messages = [HumanMessage(content="Hi")]
    llm.invoke(messages)

    call_kwargs = mocked_client.converse.call_args[1]
    assert "additionalModelRequestFields" in call_kwargs
    additional_fields = call_kwargs["additionalModelRequestFields"]
    assert "reasoning_effort" in additional_fields
    assert additional_fields["reasoning_effort"] == "low"


def test_additional_model_request_fields_merge_invoke_only() -> None:
    """Test that additional_model_request_fields from invoke only works correctly."""
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="openai.gpt-oss-120b-1:0",
        region_name="us-west-2",
    )

    messages = [HumanMessage(content="Hi")]
    llm.invoke(
        messages,
        additional_model_request_fields={"reasoning_effort": "high"},
    )

    call_kwargs = mocked_client.converse.call_args[1]
    assert "additionalModelRequestFields" in call_kwargs
    additional_fields = call_kwargs["additionalModelRequestFields"]
    assert "reasoning_effort" in additional_fields
    assert additional_fields["reasoning_effort"] == "high"


def test_additional_model_request_fields_invoke_overrides_constructor() -> None:
    """Test that invoke values take priority over constructor values for same key.

    This test explicitly verifies that when the same key is provided in both
    constructor and invoke, the invoke value wins.
    """
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    # Constructor sets reasoning_effort to "constructor_value"
    llm = ChatBedrockConverse(
        client=mocked_client,
        model="openai.gpt-oss-120b-1:0",
        region_name="us-west-2",
        additional_model_request_fields={"reasoning_effort": "constructor_value"},
    )

    # Invoke sets reasoning_effort to "invoke_value"
    llm.invoke(
        [HumanMessage(content="Hi")],
        additional_model_request_fields={"reasoning_effort": "invoke_value"},
    )

    call_kwargs = mocked_client.converse.call_args[1]
    additional_fields = call_kwargs["additionalModelRequestFields"]

    # Verify invoke value takes priority over constructor value
    assert additional_fields["reasoning_effort"] == "invoke_value"
    assert additional_fields["reasoning_effort"] != "constructor_value"


def test_additional_model_request_fields_camel_keys_passthrough() -> None:
    """Test additional_model_request_fields keys are not transformed."""
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="amazon.nova-pro-v1:0",
        region_name="us-west-2",
    )

    llm.invoke(
        [HumanMessage(content="Hi")],
        additional_model_request_fields={
            "inferenceConfig": {"topK": 50},
        },
    )

    call_kwargs = mocked_client.converse.call_args[1]
    additional_fields = call_kwargs["additionalModelRequestFields"]

    assert "inferenceConfig" in additional_fields
    assert "inference_config" not in additional_fields
    assert additional_fields["inferenceConfig"] == {"topK": 50}


def test_additional_model_request_fields_keys_passthrough_stream() -> None:
    """Test that additional_model_request_fields keys are not transformed
    when streaming."""
    mocked_client = mock.MagicMock()
    mock_stream = mock.MagicMock()
    mock_stream.__iter__ = mock.Mock(
        return_value=iter(
            [
                {"messageStart": {"role": "assistant"}},
                {
                    "contentBlockDelta": {
                        "delta": {"text": "Hi"},
                        "contentBlockIndex": 0,
                    }
                },
                {"messageStop": {"stopReason": "end_turn"}},
            ]
        )
    )
    mocked_client.converse_stream.return_value = {"stream": mock_stream}

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="amazon.nova-pro-v1:0",
        region_name="us-west-2",
    )

    list(
        llm.stream(
            [HumanMessage(content="Hi")],
            additional_model_request_fields={
                "inferenceConfig": {"topK": 50},
            },
        )
    )

    call_kwargs = mocked_client.converse_stream.call_args[1]
    additional_fields = call_kwargs["additionalModelRequestFields"]

    assert "inferenceConfig" in additional_fields
    assert "inference_config" not in additional_fields
    assert additional_fields["inferenceConfig"] == {"topK": 50}


def test_additional_model_request_fields_mixed_formats() -> None:
    """Test that both camelCase and snake_case keys coexist without transformation."""
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="amazon.nova-pro-v1:0",
        region_name="us-west-2",
    )

    llm.invoke(
        [HumanMessage(content="Hi")],
        additional_model_request_fields={
            "inferenceConfig": {"topK": 50},
            "custom_param": "value",
        },
    )

    call_kwargs = mocked_client.converse.call_args[1]
    additional_fields = call_kwargs["additionalModelRequestFields"]

    assert additional_fields["inferenceConfig"] == {"topK": 50}
    assert additional_fields["custom_param"] == "value"
    assert "inference_config" not in additional_fields


def test_stream_closes_event_stream() -> None:
    """Test that stream() explicitly closes the EventStream after iteration."""
    mocked_client = mock.MagicMock()
    mock_stream = mock.MagicMock()
    mock_stream.__iter__ = mock.Mock(
        return_value=iter(
            [
                {"messageStart": {"role": "assistant"}},
                {
                    "contentBlockDelta": {
                        "delta": {"text": "Hi"},
                        "contentBlockIndex": 0,
                    }
                },
                {"messageStop": {"stopReason": "end_turn"}},
            ]
        )
    )
    mocked_client.converse_stream.return_value = {"stream": mock_stream}

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
    )

    list(llm.stream([HumanMessage(content="Hi")]))

    mock_stream.close.assert_called_once()


def test_stream_closes_event_stream_on_exception() -> None:
    """Test that stream() closes the EventStream even when iteration raises."""
    mocked_client = mock.MagicMock()
    mock_stream = mock.MagicMock()

    def raise_error() -> Iterator[Dict[str, Any]]:
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockDelta": {"delta": {"text": "Hi"}, "contentBlockIndex": 0}}
        raise RuntimeError("Test error")

    mock_stream.__iter__ = mock.Mock(return_value=raise_error())
    mocked_client.converse_stream.return_value = {"stream": mock_stream}

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
    )

    with pytest.raises(RuntimeError, match="Test error"):
        list(llm.stream([HumanMessage(content="Hi")]))

    mock_stream.close.assert_called_once()


def _completion_events(
    *,
    include_message_stop: bool = True,
    include_metadata: bool = True,
    text: str = "This answer is cut",
    tool: bool = False,
) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = [{"messageStart": {"role": "assistant"}}]
    if tool:
        events.extend(
            [
                {
                    "contentBlockStart": {
                        "contentBlockIndex": 0,
                        "start": {
                            "toolUse": {
                                "toolUseId": "tool-1",
                                "name": "get_weather",
                            }
                        },
                    }
                },
                {
                    "contentBlockDelta": {
                        "contentBlockIndex": 0,
                        "delta": {"toolUse": {"input": '{"city": "Paris"}'}},
                    }
                },
            ]
        )
    else:
        events.append(
            {
                "contentBlockDelta": {
                    "contentBlockIndex": 0,
                    "delta": {"text": text},
                }
            }
        )
    events.append({"contentBlockStop": {"contentBlockIndex": 0}})
    if include_message_stop:
        events.append(
            {"messageStop": {"stopReason": "tool_use" if tool else "end_turn"}}
        )
    if include_metadata:
        events.append(
            {
                "metadata": {
                    "usage": {
                        "inputTokens": 1,
                        "outputTokens": 2,
                        "totalTokens": 3,
                    },
                    "metrics": {"latencyMs": 1},
                }
            }
        )
    return events


def _streaming_model(
    events: List[Dict[str, Any]],
) -> Tuple[ChatBedrockConverse, mock.MagicMock]:
    stream = mock.MagicMock()
    stream.__iter__ = mock.Mock(return_value=iter(events))
    client = mock.MagicMock()
    client.converse_stream.return_value = {"stream": stream}
    model = ChatBedrockConverse(
        client=client,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        streaming=True,
    )
    return model, stream


@pytest.mark.parametrize("include_metadata", [False, True])
@pytest.mark.parametrize("tool", [False, True])
def test_stream_rejects_response_without_message_stop(
    include_metadata: bool, tool: bool
) -> None:
    """Natural EOF without messageStop is not a successful response."""
    model, stream = _streaming_model(
        _completion_events(
            include_message_stop=False,
            include_metadata=include_metadata,
            tool=tool,
        )
    )

    with pytest.raises(ConnectionError, match="Incomplete Bedrock response stream"):
        model.invoke("Reply briefly")

    stream.close.assert_called_once()


@pytest.mark.parametrize("tool", [False, True])
def test_stream_accepts_response_without_metadata(tool: bool) -> None:
    """A stop event is sufficient even when usage metadata is unavailable."""
    model, stream = _streaming_model(
        _completion_events(include_metadata=False, tool=tool)
    )

    response = model.invoke("Reply briefly")

    assert response.response_metadata["stopReason"] == (
        "tool_use" if tool else "end_turn"
    )
    assert response.usage_metadata is None
    stream.close.assert_called_once()


@pytest.mark.parametrize("tool", [False, True])
def test_stream_accepts_complete_response(tool: bool) -> None:
    """Complete text and tool responses preserve stop and usage metadata."""
    model, stream = _streaming_model(_completion_events(tool=tool))

    response = model.invoke("Reply briefly")

    assert response.response_metadata["stopReason"] == (
        "tool_use" if tool else "end_turn"
    )
    assert response.usage_metadata is not None
    assert response.usage_metadata["total_tokens"] == 3
    if tool:
        assert response.tool_calls == [
            {
                "name": "get_weather",
                "args": {"city": "Paris"},
                "id": "tool-1",
                "type": "tool_call",
            }
        ]
    else:
        assert response.content == [
            {"type": "text", "text": "This answer is cut", "index": 0}
        ]
    stream.close.assert_called_once()


def test_closing_stream_early_does_not_report_incomplete_response() -> None:
    """Caller cancellation closes the transport without validating completion."""
    model, transport = _streaming_model(_completion_events())
    stream = cast(Generator[AIMessageChunk, None, None], model.stream("Reply briefly"))

    next(stream)
    stream.close()

    transport.close.assert_called_once()


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("tool_use", "tool_call"),
        ("guardrail_intervened", "content_filter"),
        ("content_filtered", "content_filter"),
        ("model_context_window_exceeded", "context_exceeded"),
        ("malformed_model_output", "error"),
        ("malformed_tool_use", "error"),
        ("some_future_reason", "other"),
    ],
)
def test__finish_reason_fields(stop_reason: str, expected: str) -> None:
    assert _finish_reason_fields(stop_reason) == {
        "finish_reason": stop_reason,
        "normalized_finish_reason": expected,
    }


@pytest.mark.parametrize("stop_reason", [None, ""])
def test__finish_reason_fields_without_stop_reason(stop_reason: Optional[str]) -> None:
    assert _finish_reason_fields(stop_reason) == {}


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [("end_turn", "stop"), ("tool_use", "tool_call"), ("max_tokens", "length")],
)
def test_invoke_sets_finish_reason_fields(stop_reason: str, expected: str) -> None:
    client = mock.MagicMock()
    client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    }
    model = ChatBedrockConverse(
        client=client,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
    )

    response = model.invoke("hi")

    assert response.response_metadata["stopReason"] == stop_reason
    assert response.response_metadata["finish_reason"] == stop_reason
    assert response.response_metadata["normalized_finish_reason"] == expected
    assert "finish_state" not in response.response_metadata


def test_invoke_without_stop_reason_sets_no_finish_reason_fields() -> None:
    message = _parse_response(
        {
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        }
    )

    assert "finish_reason" not in message.response_metadata
    assert "normalized_finish_reason" not in message.response_metadata


@pytest.mark.parametrize("tool", [False, True])
def test_stream_sets_finish_reason_fields(tool: bool) -> None:
    model, _ = _streaming_model(_completion_events(tool=tool))

    chunks = list(model.stream("Reply briefly"))
    stop_chunks = [c for c in chunks if "stopReason" in c.response_metadata]
    response = chunks[0]
    for chunk in chunks[1:]:
        response += chunk

    stop_reason = "tool_use" if tool else "end_turn"
    assert len(stop_chunks) == 1
    assert stop_chunks[0].response_metadata["finish_reason"] == stop_reason
    assert response.response_metadata["finish_reason"] == stop_reason
    assert response.response_metadata["normalized_finish_reason"] == (
        "tool_call" if tool else "stop"
    )
    assert "finish_state" not in response.response_metadata


def test_stream_event_without_stop_reason_sets_no_finish_reason_fields() -> None:
    chunk = _parse_stream_event({"messageStop": {}})

    assert chunk is not None
    assert "finish_reason" not in chunk.response_metadata
    assert "normalized_finish_reason" not in chunk.response_metadata


_NATIVE_USAGE = {
    "usage": {"output_tokens": 565, "output_tokens_details": {"thinking_tokens": 562}}
}


@pytest.mark.parametrize(
    ("additional_fields", "expected"),
    [
        (_NATIVE_USAGE, 562),
        (None, None),
        ({}, None),
        ({"usage": {"output_tokens": 3}}, None),
        ({"usage": {"output_tokens_details": {"thinking_tokens": "562"}}}, None),
        ({"usage": "not-a-dict"}, None),
    ],
)
def test__extract_thinking_tokens(
    additional_fields: Optional[Dict[str, Any]], expected: Optional[int]
) -> None:
    assert _extract_thinking_tokens(additional_fields) == expected


def test_invoke_maps_converse_thinking_tokens_to_reasoning() -> None:
    client = mock.MagicMock()
    client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "42"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 20, "outputTokens": 565, "totalTokens": 585},
        "additionalModelResponseFields": _NATIVE_USAGE,
    }
    model = ChatBedrockConverse(
        client=client,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        additional_model_response_field_paths=["/usage"],
    )

    response = model.invoke("hi")

    assert client.converse.call_args.kwargs["additionalModelResponseFieldPaths"] == [
        "/usage"
    ]
    assert response.usage_metadata is not None
    assert response.usage_metadata["output_tokens"] == 565
    assert response.usage_metadata["output_token_details"] == {"reasoning": 562}


def test_stream_maps_converse_thinking_tokens_to_reasoning_once() -> None:
    events = _completion_events()
    message_stop = next(e for e in events if "messageStop" in e)
    message_stop["messageStop"]["additionalModelResponseFields"] = _NATIVE_USAGE
    model, _ = _streaming_model(events)

    chunks = list(model.stream("hi"))
    merged = sum(chunks[1:], chunks[0])

    assert [
        c.usage_metadata.get("output_token_details") for c in chunks if c.usage_metadata
    ] == [{"reasoning": 562}]
    assert merged.usage_metadata is not None
    assert merged.usage_metadata["output_tokens"] == 2
    assert merged.usage_metadata["output_token_details"] == {"reasoning": 562}


def test_stream_without_thinking_tokens_has_no_output_token_details() -> None:
    model, _ = _streaming_model(_completion_events())

    response = model.invoke("hi")

    assert response.usage_metadata is not None
    assert "output_token_details" not in response.usage_metadata


def test_incomplete_stream_reports_error_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An incomplete response reports an error rather than a successful end."""
    from langchain_core.callbacks import BaseCallbackHandler

    handler = BaseCallbackHandler()
    on_llm_end = mock.MagicMock()
    on_llm_error = mock.MagicMock()
    monkeypatch.setattr(handler, "on_llm_end", on_llm_end)
    monkeypatch.setattr(handler, "on_llm_error", on_llm_error)
    model, _ = _streaming_model(
        _completion_events(include_message_stop=False, include_metadata=False)
    )

    with pytest.raises(ConnectionError, match="Incomplete Bedrock response stream"):
        model.invoke("Reply briefly", config={"callbacks": [handler]})

    on_llm_end.assert_not_called()
    on_llm_error.assert_called_once()


def test_incomplete_stream_uses_fallback_on_invoke() -> None:
    """Invocation fallback replaces, rather than returns, a partial response."""
    from langchain_core.language_models import LanguageModelInput
    from langchain_core.runnables import RunnableLambda

    model, stream = _streaming_model(
        _completion_events(include_message_stop=False, text="partial response")
    )
    fallback: RunnableLambda[LanguageModelInput, AIMessage] = RunnableLambda(
        lambda _: AIMessage(content="fallback response")
    )

    response = model.with_fallbacks([fallback]).invoke("Reply briefly")

    assert response.content == "fallback response"
    stream.close.assert_called_once()


def test_incomplete_stream_retries_on_invoke() -> None:
    """Invocation retry returns only the subsequent complete response."""
    model, first_stream = _streaming_model(
        _completion_events(include_message_stop=False, text="partial response")
    )
    second_stream = mock.MagicMock()
    second_stream.__iter__ = mock.Mock(
        return_value=iter(_completion_events(text="complete response"))
    )
    client = cast(mock.MagicMock, model.client)
    client.converse_stream.side_effect = [
        {"stream": first_stream},
        {"stream": second_stream},
    ]

    response = model.with_retry(
        retry_if_exception_type=(ConnectionError,),
        wait_exponential_jitter=False,
        stop_after_attempt=2,
    ).invoke("Reply briefly")

    assert response.content == [
        {"type": "text", "text": "complete response", "index": 0}
    ]
    assert client.converse_stream.call_count == 2
    first_stream.close.assert_called_once()
    second_stream.close.assert_called_once()


def test_guardrail_config_snake_to_camel_conversion() -> None:
    """Test that guardrail_config is properly converted
    from snake_case to camelCase."""
    mocked_client = mock.MagicMock()
    mocked_bedrock_client = mock.MagicMock()

    llm = ChatBedrockConverse(
        client=mocked_client,
        bedrock_client=mocked_bedrock_client,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        guardrails={
            "guardrail_identifier": "test-id",
            "guardrail_version": "1",
            "trace": "enabled",
        },
    )

    params = llm._converse_params()

    # Check that guardrailConfig has camelCase keys
    assert "guardrailConfig" in params
    guardrail_config = params["guardrailConfig"]
    assert "guardrailIdentifier" in guardrail_config
    assert "guardrailVersion" in guardrail_config
    assert "trace" in guardrail_config
    assert guardrail_config["guardrailIdentifier"] == "test-id"
    assert guardrail_config["guardrailVersion"] == "1"
    assert guardrail_config["trace"] == "enabled"


def test_ls_invocation_params_includes_provider_and_region() -> None:
    """Test that _get_ls_params includes provider and
    region_name in ls_invocation_params."""
    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        provider="anthropic",
        region_name="us-west-2",
    )

    ls_params = llm._get_ls_params()

    assert "ls_invocation_params" in ls_params
    invocation_params = ls_params["ls_invocation_params"]  # type: ignore[typeddict-item]
    assert invocation_params["provider"] == "anthropic"
    assert invocation_params["region_name"] == "us-west-2"


def test_ls_invocation_params_infers_region_from_client(
    mock_boto3_client: mock.MagicMock,
) -> None:
    """Test that _get_ls_params infers region from client
    when not explicitly provided."""
    # Configure the mock client to return a region
    mock_boto3_client.meta.region_name = "eu-west-1"

    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        provider="anthropic",
    )

    ls_params = llm._get_ls_params()

    assert "ls_invocation_params" in ls_params
    invocation_params = ls_params["ls_invocation_params"]  # type: ignore[typeddict-item]
    assert invocation_params["provider"] == "anthropic"
    assert invocation_params["region_name"] == "eu-west-1"


def test_ls_invocation_params_prefers_explicit_region_over_inferred(
    mock_boto3_client: mock.MagicMock,
) -> None:
    """Test that explicit region_name takes precedence over inferred region."""
    # Configure the mock client to return a different region
    mock_boto3_client.meta.region_name = "eu-west-1"

    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        provider="anthropic",
        region_name="us-west-2",  # Explicit region should take precedence
    )

    ls_params = llm._get_ls_params()

    assert "ls_invocation_params" in ls_params
    invocation_params = ls_params["ls_invocation_params"]  # type: ignore[typeddict-item]
    # Explicit region_name should be used, not the one from client
    assert invocation_params["region_name"] == "us-west-2"


def test__lc_content_to_bedrock_tool_use_dict_input_unchanged() -> None:
    """Dict input should pass through unchanged."""
    content: List[Union[str, Dict[str, Any]]] = [
        {
            "type": "tool_use",
            "id": "tool_1",
            "name": "get_weather",
            "input": {"city": "Paris"},
        }
    ]
    result = _lc_content_to_bedrock(content)
    assert result == [
        {
            "toolUse": {
                "toolUseId": "tool_1",
                "name": "get_weather",
                "input": {"city": "Paris"},
            }
        }
    ]


def test__lc_content_to_bedrock_tool_use_string_input_parsed_to_dict() -> None:
    """String input (from streaming accumulation) should be parsed to dict."""
    content: List[Union[str, Dict[str, Any]]] = [
        {
            "type": "tool_use",
            "id": "tool_1",
            "name": "get_weather",
            "input": '{"city": "Paris"}',
        }
    ]
    result = _lc_content_to_bedrock(content)
    assert result == [
        {
            "toolUse": {
                "toolUseId": "tool_1",
                "name": "get_weather",
                "input": {"city": "Paris"},
            }
        }
    ]


def test__lc_content_to_bedrock_tool_use_empty_string_input() -> None:
    """Empty string input should become empty dict."""
    content: List[Union[str, Dict[str, Any]]] = [
        {
            "type": "tool_use",
            "id": "tool_1",
            "name": "no_args_tool",
            "input": "",
        }
    ]
    result = _lc_content_to_bedrock(content)
    assert result == [
        {
            "toolUse": {
                "toolUseId": "tool_1",
                "name": "no_args_tool",
                "input": {},
            }
        }
    ]


def test__lc_content_to_bedrock_server_tool_use_string_input_parsed() -> None:
    """String input on server_tool_use should also be parsed to dict."""
    content: List[Union[str, Dict[str, Any]]] = [
        {
            "type": "server_tool_use",
            "id": "tool_1",
            "name": "grounding",
            "input": '{"query": "latest news"}',
        }
    ]
    result = _lc_content_to_bedrock(content)
    assert result == [
        {
            "toolUse": {
                "toolUseId": "tool_1",
                "name": "grounding",
                "input": {"query": "latest news"},
            }
        }
    ]


def test_content_block_start_tool_call_chunk_args_type() -> None:
    """contentBlockStart should produce tool_call_chunk with string/None args."""
    event = {
        "contentBlockStart": {
            "contentBlockIndex": 0,
            "start": {
                "toolUse": {
                    "toolUseId": "tool_1",
                    "name": "get_weather",
                }
            },
        }
    }
    chunk = _parse_stream_event(event)
    assert isinstance(chunk, AIMessageChunk)
    assert len(chunk.tool_call_chunks) == 1
    args = chunk.tool_call_chunks[0]["args"]
    assert args is None or isinstance(args, str)


def test_content_block_delta_tool_call_chunk_args_type() -> None:
    """contentBlockDelta should produce tool_call_chunk with string args."""
    event = {
        "contentBlockDelta": {
            "contentBlockIndex": 0,
            "delta": {
                "toolUse": {
                    "input": '{"city": "Paris"}',
                }
            },
        }
    }
    chunk = _parse_stream_event(event)
    assert isinstance(chunk, AIMessageChunk)
    assert len(chunk.tool_call_chunks) == 1
    args = chunk.tool_call_chunks[0]["args"]
    assert isinstance(args, str)
    assert args == '{"city": "Paris"}'


def test_streaming_tool_use_round_trip() -> None:
    """Simulate streaming tool call, accumulate chunks, convert back to Bedrock."""
    events = [
        {
            "contentBlockStart": {
                "contentBlockIndex": 0,
                "start": {
                    "toolUse": {
                        "toolUseId": "tool_abc",
                        "name": "get_weather",
                    }
                },
            }
        },
        {
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {
                    "toolUse": {
                        "input": '{"city":',
                    }
                },
            }
        },
        {
            "contentBlockDelta": {
                "contentBlockIndex": 0,
                "delta": {
                    "toolUse": {
                        "input": ' "Paris"}',
                    }
                },
            }
        },
    ]

    full = None
    for event in events:
        chunk = _parse_stream_event(event)
        if chunk is not None:
            full = chunk if full is None else full + chunk

    assert isinstance(full, AIMessageChunk)
    assert isinstance(full.content, list)
    tool_block = next(
        b for b in full.content if isinstance(b, dict) and b.get("type") == "tool_use"
    )
    assert isinstance(tool_block["input"], str)
    assert len(full.tool_call_chunks) > 0

    bedrock_content = _lc_content_to_bedrock(
        cast(List[Union[str, Dict[str, Any]]], full.content)
    )
    tool_use_block = bedrock_content[0]["toolUse"]
    assert isinstance(tool_use_block["input"], dict)
    assert tool_use_block["input"] == {"city": "Paris"}


def test__format_data_content_block_video_base64() -> None:
    """Test that _format_data_content_block handles video blocks with base64 data."""
    video_data = base64.b64encode(b"video_test_data").decode("utf-8")
    block = {
        "type": "video",
        "base64": video_data,
        "mimeType": "video/mp4",
    }
    result = _format_data_content_block(block)
    assert result == {
        "video": {
            "format": "mp4",
            "source": {"bytes": base64.b64decode(video_data.encode("utf-8"))},
        }
    }


def test__format_data_content_block_video_source_type() -> None:
    """Test that _format_data_content_block handles video blocks with sourceType."""
    video_data = base64.b64encode(b"video_test_data").decode("utf-8")
    block = {
        "type": "video",
        "sourceType": "base64",
        "mimeType": "video/mp4",
        "data": video_data,
    }
    result = _format_data_content_block(block)
    assert result == {
        "video": {
            "format": "mp4",
            "source": {"bytes": base64.b64decode(video_data.encode("utf-8"))},
        }
    }


def test__format_data_content_block_video_missing_mime_type() -> None:
    """Test _format_data_content_block raises for video without mimeType."""
    block = {
        "type": "video",
        "base64": base64.b64encode(b"video_test_data").decode("utf-8"),
    }
    with pytest.raises(ValueError, match="mime_type key is required"):
        _format_data_content_block(block)


def test__format_data_content_block_video_no_base64() -> None:
    """Test _format_data_content_block raises for video without base64."""
    block = {
        "type": "video",
        "mimeType": "video/mp4",
    }
    with pytest.raises(
        ValueError, match="Video data only supported through in-line base64 format"
    ):
        _format_data_content_block(block)


def test__format_data_content_block_unsupported_type() -> None:
    """Test that _format_data_content_block raises ValueError for unsupported types."""
    block = {
        "type": "audio",
        "base64": base64.b64encode(b"audio_data").decode("utf-8"),
        "mimeType": "audio/mp3",
    }
    with pytest.raises(ValueError, match="Unsupported data content block type"):
        _format_data_content_block(block)


# --- Native structured outputs tests ---


def test_converse_params_output_config() -> None:
    """Test that constructor output_config appears in _converse_params output."""
    output_config = {
        "textFormat": {
            "type": "json_schema",
            "structure": {
                "jsonSchema": {
                    "schema": '{"type": "object"}',
                    "name": "test",
                    "description": "test",
                }
            },
        }
    }
    llm = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        output_config=output_config,
    )
    params = llm._converse_params()
    assert params["outputConfig"] == output_config


def test_converse_params_output_config_kwarg_override() -> None:
    """Test that invoke-level outputConfig overrides constructor value."""
    constructor_config = {
        "textFormat": {
            "type": "json_schema",
            "structure": {
                "jsonSchema": {
                    "schema": '{"type": "object"}',
                    "name": "constructor",
                    "description": "constructor",
                }
            },
        }
    }
    override_config = {
        "textFormat": {
            "type": "json_schema",
            "structure": {
                "jsonSchema": {
                    "schema": '{"type": "string"}',
                    "name": "override",
                    "description": "override",
                }
            },
        }
    }
    llm = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        output_config=constructor_config,
    )
    params = llm._converse_params(outputConfig=override_config)
    assert params["outputConfig"] == override_config


def test_converse_params_no_output_config() -> None:
    """Test that outputConfig is absent when not set."""
    llm = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )
    params = llm._converse_params()
    assert "outputConfig" not in params


def test_with_structured_output_method_json_schema() -> None:
    """Test that method='json_schema' produces pipeline with outputConfig bound."""
    chat_model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )
    structured = chat_model.with_structured_output(GetWeather, method="json_schema")
    # The first step should be a RunnableBinding with output_config in kwargs
    first_step = structured.first  # type: ignore[attr-defined]
    bound_kwargs = cast(RunnableBinding, first_step).kwargs
    assert "output_config" in bound_kwargs
    output_config = bound_kwargs["output_config"]
    assert output_config["textFormat"]["type"] == "json_schema"
    json_schema = output_config["textFormat"]["structure"]["jsonSchema"]
    assert json_schema["name"] == "GetWeather"
    assert '"location"' in json_schema["schema"]


def test_with_structured_output_method_json_schema_dict() -> None:
    """Test that method='json_schema' works with dict schema."""
    chat_model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )
    schema = {
        "title": "Joke",
        "description": "A joke",
        "type": "object",
        "properties": {
            "setup": {"type": "string"},
            "punchline": {"type": "string"},
        },
        "required": ["setup", "punchline"],
    }
    structured = chat_model.with_structured_output(schema, method="json_schema")
    first_step = structured.first  # type: ignore[attr-defined]
    bound_kwargs = cast(RunnableBinding, first_step).kwargs
    assert "output_config" in bound_kwargs
    output_config = bound_kwargs["output_config"]
    json_schema = output_config["textFormat"]["structure"]["jsonSchema"]
    assert json_schema["name"] == "Joke"
    assert json_schema["description"] == "A joke"


def test_with_structured_output_default_method() -> None:
    """Test that default method still uses function_calling (backward compat)."""
    chat_model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )
    structured = chat_model.with_structured_output(GetWeather)
    # Default method uses tool binding, so first step should have tools in kwargs
    first_step = structured.first  # type: ignore[attr-defined]
    bound_kwargs = cast(RunnableBinding, first_step).kwargs
    assert "tools" in bound_kwargs
    assert "output_config" not in bound_kwargs


def test_json_schema_adds_additional_properties_false() -> None:
    """Test that json_schema method adds additionalProperties: false to schemas."""
    chat_model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )  # type: ignore[call-arg]
    structured = chat_model.with_structured_output(GetWeather, method="json_schema")
    first_step = structured.first  # type: ignore[attr-defined]
    bound_kwargs = cast(RunnableBinding, first_step).kwargs
    output_config = bound_kwargs["output_config"]
    import json

    schema = json.loads(
        output_config["textFormat"]["structure"]["jsonSchema"]["schema"]
    )
    assert schema["additionalProperties"] is False


def test_json_schema_dict_not_mutated() -> None:
    """Test that passing a dict schema does not mutate the original."""
    schema = {
        "title": "Joke",
        "type": "object",
        "properties": {"setup": {"type": "string"}},
        "required": ["setup"],
    }
    chat_model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )  # type: ignore[call-arg]
    chat_model.with_structured_output(schema, method="json_schema")
    # Original dict should not have been modified
    assert "additionalProperties" not in schema


def test_set_additional_properties_false_nested_properties() -> None:
    """Test that nested object properties get additionalProperties: false."""
    schema: dict = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "address": {
                "type": "object",
                "properties": {
                    "street": {"type": "string"},
                    "city": {"type": "string"},
                },
            },
        },
    }
    _set_additional_properties_false(schema)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["address"]["additionalProperties"] is False
    # Non-object properties should not be affected
    assert "additionalProperties" not in schema["properties"]["name"]


def test_set_additional_properties_false_array_items() -> None:
    """Test that object items inside arrays get additionalProperties: false."""
    schema: dict = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "label": {"type": "string"},
            },
        },
    }
    _set_additional_properties_false(schema)
    # Top-level is an array, not an object, so no additionalProperties there
    assert "additionalProperties" not in schema
    # But the items object should have it
    assert schema["items"]["additionalProperties"] is False


def test_set_additional_properties_false_defs() -> None:
    """Test that $defs and definitions entries get additionalProperties: false."""
    schema: dict = {
        "type": "object",
        "properties": {
            "pet": {"$ref": "#/$defs/Pet"},
        },
        "$defs": {
            "Pet": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "species": {"type": "string"},
                },
            },
        },
        "definitions": {
            "Owner": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                },
            },
        },
    }
    _set_additional_properties_false(schema)
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["Pet"]["additionalProperties"] is False
    assert schema["definitions"]["Owner"]["additionalProperties"] is False


def test_set_additional_properties_false_composition_keywords() -> None:
    """Test that allOf, anyOf, and oneOf sub-schemas get additionalProperties."""
    schema: dict = {
        "allOf": [
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
            },
        ],
        "anyOf": [
            {
                "type": "object",
                "properties": {"b": {"type": "string"}},
            },
            {"type": "string"},
        ],
        "oneOf": [
            {
                "type": "object",
                "properties": {"c": {"type": "integer"}},
            },
        ],
    }
    _set_additional_properties_false(schema)
    assert schema["allOf"][0]["additionalProperties"] is False
    assert schema["anyOf"][0]["additionalProperties"] is False
    # Non-object sub-schemas should not be affected
    assert "additionalProperties" not in schema["anyOf"][1]
    assert schema["oneOf"][0]["additionalProperties"] is False


def test_set_additional_properties_false_deeply_nested() -> None:
    """Test a complex schema combining nested properties, items, $defs, and anyOf."""
    schema: dict = {
        "type": "object",
        "properties": {
            "people": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "contact": {
                            "anyOf": [
                                {
                                    "type": "object",
                                    "properties": {
                                        "email": {"type": "string"},
                                    },
                                },
                                {"type": "null"},
                            ],
                        },
                    },
                },
            },
        },
        "$defs": {
            "Address": {
                "type": "object",
                "properties": {
                    "coords": {
                        "type": "object",
                        "properties": {
                            "lat": {"type": "number"},
                            "lon": {"type": "number"},
                        },
                    },
                },
            },
        },
    }
    _set_additional_properties_false(schema)
    # Top-level object
    assert schema["additionalProperties"] is False
    # Array items object
    items = schema["properties"]["people"]["items"]
    assert items["additionalProperties"] is False
    # anyOf branch with object type
    assert items["properties"]["contact"]["anyOf"][0]["additionalProperties"] is False
    # anyOf branch with null type should not be affected
    assert "additionalProperties" not in items["properties"]["contact"]["anyOf"][1]
    # $defs object
    assert schema["$defs"]["Address"]["additionalProperties"] is False
    # Nested object inside $defs
    assert (
        schema["$defs"]["Address"]["properties"]["coords"]["additionalProperties"]
        is False
    )


def test_response_format_translates_to_output_config() -> None:
    """response_format kwarg is translated to Bedrock outputConfig."""
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": '{"name": "test"}'}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )

    llm.invoke(
        [HumanMessage(content="Hi")],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "TestOutput",
                "schema": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            },
        },
    )

    call_kwargs = mocked_client.converse.call_args[1]
    oc = call_kwargs["outputConfig"]
    tf = oc["textFormat"]
    assert tf["type"] == "json_schema"
    js = tf["structure"]["jsonSchema"]
    assert js["name"] == "TestOutput"
    parsed_schema = json.loads(js["schema"])
    assert parsed_schema["additionalProperties"] is False
    assert "name" in parsed_schema["properties"]


def test_response_format_does_not_override_output_config() -> None:
    """Explicit outputConfig takes precedence over response_format."""
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "hi"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )

    explicit_config = {"textFormat": {"type": "text"}}
    llm.invoke(
        [HumanMessage(content="Hi")],
        output_config=explicit_config,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "X", "schema": {"type": "object"}},
        },
    )

    call_kwargs = mocked_client.converse.call_args[1]
    assert call_kwargs["outputConfig"] == explicit_config


def test_response_format_unsupported_type_raises() -> None:
    """Unsupported response_format type raises ValueError."""
    llm = ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )

    with pytest.raises(ValueError, match="Unsupported response_format type"):
        llm.invoke(
            [HumanMessage(content="Hi")],
            response_format={"type": "text"},
        )


def test_response_format_without_response_format() -> None:
    """No outputConfig generated when response_format is absent."""
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "hi"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )

    llm.invoke([HumanMessage(content="Hi")])

    call_kwargs = mocked_client.converse.call_args[1]
    assert "outputConfig" not in call_kwargs


def _mock_stream_response() -> dict:
    return {
        "stream": [
            {"messageStart": {"role": "assistant"}},
            {
                "contentBlockDelta": {
                    "delta": {"text": '{"name": "test"}'},
                    "contentBlockIndex": 0,
                }
            },
            {"messageStop": {"stopReason": "end_turn"}},
            {
                "metadata": {
                    "usage": {
                        "inputTokens": 10,
                        "outputTokens": 5,
                        "totalTokens": 15,
                    }
                }
            },
        ]
    }


def test_response_format_stream_translates_to_output_config() -> None:
    """response_format kwarg is translated to outputConfig in streaming path."""
    mocked_client = mock.MagicMock()
    mocked_client.converse_stream.return_value = _mock_stream_response()

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )

    list(
        llm.stream(
            [HumanMessage(content="Hi")],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "TestOutput",
                    "schema": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],
                    },
                },
            },
        )
    )

    call_kwargs = mocked_client.converse_stream.call_args[1]
    assert "responseFormat" not in call_kwargs
    assert "response_format" not in call_kwargs
    oc = call_kwargs["outputConfig"]
    tf = oc["textFormat"]
    assert tf["type"] == "json_schema"
    js = tf["structure"]["jsonSchema"]
    assert js["name"] == "TestOutput"
    parsed_schema = json.loads(js["schema"])
    assert parsed_schema["additionalProperties"] is False


def test_response_format_stream_does_not_override_output_config() -> None:
    """Explicit outputConfig takes precedence over response_format in streaming."""
    mocked_client = mock.MagicMock()
    mocked_client.converse_stream.return_value = _mock_stream_response()

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )

    explicit_config = {"textFormat": {"type": "text"}}
    list(
        llm.stream(
            [HumanMessage(content="Hi")],
            output_config=explicit_config,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "X", "schema": {"type": "object"}},
            },
        )
    )

    call_kwargs = mocked_client.converse_stream.call_args[1]
    assert call_kwargs["outputConfig"] == explicit_config


def test_response_format_stream_without_response_format() -> None:
    """No outputConfig generated when response_format is absent in streaming."""
    mocked_client = mock.MagicMock()
    mocked_client.converse_stream.return_value = _mock_stream_response()

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )

    list(llm.stream([HumanMessage(content="Hi")]))

    call_kwargs = mocked_client.converse_stream.call_args[1]
    assert "outputConfig" not in call_kwargs


def test_apply_cache_points_system_and_messages() -> None:
    system = [{"text": "You are helpful."}]
    messages = [
        {"role": "user", "content": [{"text": "Hello"}]},
        {"role": "assistant", "content": [{"text": "Hi"}]},
        {"role": "user", "content": [{"text": "How are you?"}]},
    ]
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral", "ttl": "5m"}, system, messages)
    assert system[-1] == {"cachePoint": {"type": "default"}}
    assert messages[-1]["content"][-1] == {"cachePoint": {"type": "default"}}
    assert messages[0]["content"] == [{"text": "Hello"}]
    # Anthropic also gets an end-of-history checkpoint on the penultimate message
    assert messages[1]["content"] == [
        {"text": "Hi"},
        {"cachePoint": {"type": "default"}},
    ]


def test_apply_cache_points_no_system() -> None:
    system: list = []
    messages = [{"role": "user", "content": [{"text": "Hello"}]}]
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )._apply_cache_points({"ttl": "5m"}, system, messages)
    assert len(system) == 0
    assert messages[0]["content"][-1] == {"cachePoint": {"type": "default"}}


def test_apply_cache_points_no_ttl() -> None:
    system = [{"text": "System"}]
    messages = [{"role": "user", "content": [{"text": "Hello"}]}]
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral"}, system, messages)
    assert system[-1] == {"cachePoint": {"type": "default"}}
    assert messages[0]["content"][-1] == {"cachePoint": {"type": "default"}}


def test_apply_cache_points_extended_ttl() -> None:
    system = [{"text": "System"}]
    messages = [{"role": "user", "content": [{"text": "Hello"}]}]
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral", "ttl": "1h"}, system, messages)
    assert system[-1] == {"cachePoint": {"type": "default", "ttl": "1h"}}
    assert messages[0]["content"][-1] == {
        "cachePoint": {"type": "default", "ttl": "1h"}
    }


def test_apply_cache_points_default_ttl_omitted() -> None:
    system = [{"text": "System"}]
    messages = [{"role": "user", "content": [{"text": "Hello"}]}]
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral", "ttl": "5m"}, system, messages)
    assert system[-1] == {"cachePoint": {"type": "default"}}
    assert "ttl" not in system[-1]["cachePoint"]


def test_apply_cache_points_none_cache_control() -> None:
    system = [{"text": "System"}]
    messages = [{"role": "user", "content": [{"text": "Hello"}]}]
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )._apply_cache_points(None, system, messages)
    assert len(system) == 1
    assert len(messages[0]["content"]) == 1


def test_apply_cache_points_empty_messages() -> None:
    system = [{"text": "System"}]
    messages: list = []
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )._apply_cache_points({"ttl": "5m"}, system, messages)
    assert system[-1] == {"cachePoint": {"type": "default"}}
    assert len(messages) == 0


def test_apply_cache_points_with_tools() -> None:
    system = [{"text": "System"}]
    messages = [{"role": "user", "content": [{"text": "Hello"}]}]
    params = {
        "toolConfig": {
            "tools": [
                {
                    "toolSpec": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "inputSchema": {"json": {"type": "object", "properties": {}}},
                    }
                }
            ]
        }
    }
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral", "ttl": "5m"}, system, messages, params)
    tools = params["toolConfig"]["tools"]
    assert len(tools) == 2
    assert tools[-1] == {"cachePoint": {"type": "default"}}
    assert system[-1] == {"cachePoint": {"type": "default"}}
    assert messages[-1]["content"][-1] == {"cachePoint": {"type": "default"}}


def test_apply_cache_points_tools_with_extended_ttl() -> None:
    params = {
        "toolConfig": {
            "tools": [
                {"toolSpec": {"name": "t", "description": "d", "inputSchema": {}}}
            ]
        }
    }
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral", "ttl": "1h"}, [], [], params)
    assert params["toolConfig"]["tools"][-1] == {
        "cachePoint": {"type": "default", "ttl": "1h"}
    }


def test_apply_cache_points_no_tools() -> None:
    system = [{"text": "System"}]
    messages = [{"role": "user", "content": [{"text": "Hello"}]}]
    params: dict = {}
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral", "ttl": "5m"}, system, messages, params)
    assert "toolConfig" not in params
    assert system[-1] == {"cachePoint": {"type": "default"}}


def test_apply_cache_points_no_params() -> None:
    system = [{"text": "System"}]
    messages = [{"role": "user", "content": [{"text": "Hello"}]}]
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral", "ttl": "5m"}, system, messages)
    assert system[-1] == {"cachePoint": {"type": "default"}}
    assert messages[-1]["content"][-1] == {"cachePoint": {"type": "default"}}


def test_apply_cache_points_skips_existing_tool_cache_point() -> None:
    params = {
        "toolConfig": {
            "tools": [
                {"toolSpec": {"name": "t", "description": "d", "inputSchema": {}}},
                {"cachePoint": {"type": "default"}},
            ]
        }
    }
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral", "ttl": "5m"}, [], [], params)
    tool_config = cast(dict[str, Any], params["toolConfig"])
    tools = cast(list[dict[str, Any]], tool_config["tools"])
    cache_points = [t for t in tools if "cachePoint" in t]
    assert len(cache_points) == 1


def test_apply_cache_points_skips_existing_system_cache_point() -> None:
    system: list[dict[str, Any]] = [
        {"text": "You are helpful."},
        {"cachePoint": {"type": "default"}},
    ]
    messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": "Hi"}]}]
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral", "ttl": "5m"}, system, messages)
    system_cps = [b for b in system if "cachePoint" in b]
    assert len(system_cps) == 1, (
        f"Expected 1 cachePoint in system, got {len(system_cps)}"
    )
    last_content: list[dict[str, Any]] = messages[0]["content"]
    msg_cps = [b for b in last_content if "cachePoint" in b]
    assert len(msg_cps) == 1


def test_apply_cache_points_skips_existing_message_cache_point() -> None:
    system: list[dict[str, Any]] = [{"text": "You are helpful."}]
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"text": "Hi"},
                {"cachePoint": {"type": "default"}},
            ],
        }
    ]
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral", "ttl": "5m"}, system, messages)
    last_content: list[dict[str, Any]] = messages[0]["content"]
    msg_cps = [b for b in last_content if "cachePoint" in b]
    assert len(msg_cps) == 1, f"Expected 1 cachePoint in message, got {len(msg_cps)}"
    system_cps = [b for b in system if "cachePoint" in b]
    assert len(system_cps) == 1


def test_apply_cache_points_anthropic_end_of_history() -> None:
    system: list[dict[str, Any]] = [{"text": "You are helpful."}]
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": "Hello"}]},
        {"role": "assistant", "content": [{"text": "Hi"}]},
        {"role": "user", "content": [{"text": "Classify the conversation above."}]},
    ]
    params: dict[str, Any] = {
        "toolConfig": {
            "tools": [
                {"toolSpec": {"name": "t", "description": "d", "inputSchema": {}}}
            ]
        }
    }
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-5",
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral"}, system, messages, params)
    tools = params["toolConfig"]["tools"]
    assert messages[-2]["content"][-1] == {"cachePoint": {"type": "default"}}
    assert messages[-1]["content"][-1] == {"cachePoint": {"type": "default"}}
    assert system[-1] == {"cachePoint": {"type": "default"}}
    assert _count_cache_points(system, messages, tools) == 4


def test_apply_cache_points_skips_end_of_history_after_reasoning() -> None:
    system: list[dict[str, Any]] = [{"text": "You are helpful."}]
    reasoning_block = {
        "reasoningContent": {
            "reasoningText": {"text": "Thinking.", "signature": "signature"}
        }
    }
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": "Hello"}]},
        {"role": "assistant", "content": [reasoning_block]},
        {"role": "user", "content": [{"text": "Classify the conversation."}]},
    ]
    params: dict[str, Any] = {
        "toolConfig": {
            "tools": [
                {"toolSpec": {"name": "t", "description": "d", "inputSchema": {}}}
            ]
        }
    }
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-5",
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral"}, system, messages, params)
    assert messages[-2]["content"] == [reasoning_block]
    assert messages[-1]["content"][-1] == {"cachePoint": {"type": "default"}}
    assert system[-1] == {"cachePoint": {"type": "default"}}
    assert params["toolConfig"]["tools"][-1] == {"cachePoint": {"type": "default"}}


_CLAUDE = "us.anthropic.claude-sonnet-5"
_NOVA = "us.amazon.nova-pro-v1:0"


def _document(fmt: str) -> dict[str, Any]:
    return {"document": {"format": fmt, "name": "report", "source": {"bytes": b"x"}}}


@pytest.mark.parametrize(
    ("model", "media_block", "expect_cache_point"),
    [
        (_CLAUDE, _document("pdf"), True),
        (_CLAUDE, {"image": {"format": "png", "source": {"bytes": b"x"}}}, True),
        (_CLAUDE, _document("xlsx"), False),
        (_CLAUDE, _document("docx"), False),
        (_CLAUDE, {"video": {"format": "mp4", "source": {"bytes": b"x"}}}, False),
        (_NOVA, _document("xlsx"), True),
        (_NOVA, _document("txt"), True),
        (_NOVA, _document("csv"), True),
        (_NOVA, _document("pdf"), False),
        (_NOVA, {"image": {"format": "png", "source": {"bytes": b"x"}}}, False),
    ],
)
def test_apply_cache_points_message_ending_in_media(
    model: str, media_block: dict[str, Any], expect_cache_point: bool
) -> None:
    system: list[dict[str, Any]] = [{"text": "You are helpful."}]
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": "handle it"}, media_block]},
    ]
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model=model,
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral"}, system, messages)
    expected = [{"text": "handle it"}, media_block]
    if expect_cache_point:
        expected.append({"cachePoint": {"type": "default"}})
    assert messages[-1]["content"] == expected
    assert system[-1] == {"cachePoint": {"type": "default"}}


def test_apply_cache_points_text_after_media_still_cached() -> None:
    document = _document("xlsx")
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [document, {"text": "summarize this"}]},
    ]
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model=_CLAUDE,
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral"}, [], messages)
    assert messages[-1]["content"] == [
        document,
        {"text": "summarize this"},
        {"cachePoint": {"type": "default"}},
    ]


def test_apply_cache_points_skips_end_of_history_after_media() -> None:
    document = _document("xlsx")
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": "Read this."}]},
        {"role": "assistant", "content": [{"text": "Done."}]},
        {"role": "user", "content": [{"text": "Now summarize it."}, document]},
        {"role": "user", "content": [{"text": "Keep it short."}]},
    ]
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model=_CLAUDE,
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral"}, [], messages)
    assert messages[-2]["content"] == [{"text": "Now summarize it."}, document]
    assert messages[-1]["content"][-1] == {"cachePoint": {"type": "default"}}


def test_apply_cache_points_non_anthropic_no_end_of_history() -> None:
    system: list[dict[str, Any]] = [{"text": "System"}]
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": "Hello"}]},
        {"role": "assistant", "content": [{"text": "Hi"}]},
        {"role": "user", "content": [{"text": "Question"}]},
    ]
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.amazon.nova-pro-v1:0",
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral"}, system, messages)
    assert not any("cachePoint" in b for b in messages[-2]["content"])
    assert messages[-1]["content"][-1] == {"cachePoint": {"type": "default"}}


def test_apply_cache_points_manual_points_capped_at_four() -> None:
    cp = {"cachePoint": {"type": "default"}}
    system: list[dict[str, Any]] = [{"text": "System"}]
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": "a"}, dict(cp)]},
        {"role": "assistant", "content": [{"text": "b"}, dict(cp)]},
        {"role": "user", "content": [{"text": "c"}, dict(cp)]},
        {"role": "assistant", "content": [{"text": "d"}]},
        {"role": "user", "content": [{"text": "e"}]},
    ]
    params: dict[str, Any] = {
        "toolConfig": {
            "tools": [
                {"toolSpec": {"name": "t", "description": "d", "inputSchema": {}}}
            ]
        }
    }
    ChatBedrockConverse(
        client=mock.MagicMock(),
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
    )._apply_cache_points({"type": "ephemeral"}, system, messages, params)
    tools = params["toolConfig"]["tools"]
    assert _count_cache_points(system, messages, tools) == 4
    assert not any("cachePoint" in b for b in messages[-2]["content"])


def test_generate_with_cache_control() -> None:
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        system=["You are helpful."],
    )

    messages = [HumanMessage(content="Hi")]
    llm.invoke(messages, cache_control={"type": "ephemeral", "ttl": "5m"})

    call_kwargs = mocked_client.converse.call_args[1]
    assert call_kwargs["system"][-1] == {"cachePoint": {"type": "default"}}
    last_msg_content = call_kwargs["messages"][-1]["content"]
    assert last_msg_content[-1] == {"cachePoint": {"type": "default"}}


def test_stream_with_cache_control() -> None:
    mocked_client = mock.MagicMock()
    mocked_client.converse_stream.return_value = {
        "stream": [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"delta": {"text": "Hi"}, "contentBlockIndex": 0}},
            {"messageStop": {"stopReason": "end_turn"}},
            {
                "metadata": {
                    "usage": {
                        "inputTokens": 10,
                        "outputTokens": 5,
                        "totalTokens": 15,
                    }
                }
            },
        ]
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        system=["You are helpful."],
    )

    messages = [HumanMessage(content="Hi")]
    list(llm.stream(messages, cache_control={"type": "ephemeral", "ttl": "5m"}))

    call_kwargs = mocked_client.converse_stream.call_args[1]
    assert call_kwargs["system"][-1] == {"cachePoint": {"type": "default"}}
    last_msg_content = call_kwargs["messages"][-1]["content"]
    assert last_msg_content[-1] == {"cachePoint": {"type": "default"}}


def test_generate_with_cache_control_extended_ttl() -> None:
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        system=["You are helpful."],
    )

    messages = [HumanMessage(content="Hi")]
    llm.invoke(messages, cache_control={"type": "ephemeral", "ttl": "1h"})

    expected_cp = {"cachePoint": {"type": "default", "ttl": "1h"}}
    call_kwargs = mocked_client.converse.call_args[1]
    assert call_kwargs["system"][-1] == expected_cp
    last_msg_content = call_kwargs["messages"][-1]["content"]
    assert last_msg_content[-1] == expected_cp


def test_generate_with_cache_control_and_tools() -> None:
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "The weather is sunny."}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    tool_def = {
        "name": "get_weather",
        "description": "Get weather for a city",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        system=["You are helpful."],
    )
    llm_with_tools = llm.bind_tools([tool_def])

    messages = [HumanMessage(content="What's the weather?")]
    llm_with_tools.invoke(messages, cache_control={"type": "ephemeral", "ttl": "5m"})

    call_kwargs = mocked_client.converse.call_args[1]
    assert call_kwargs["system"][-1] == {"cachePoint": {"type": "default"}}
    last_msg_content = call_kwargs["messages"][-1]["content"]
    assert last_msg_content[-1] == {"cachePoint": {"type": "default"}}
    tools = call_kwargs["toolConfig"]["tools"]
    assert tools[-1] == {"cachePoint": {"type": "default"}}


def test_generate_with_cache_control_nova_skips_tools() -> None:
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "The weather is sunny."}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    tool_def = {
        "name": "get_weather",
        "description": "Get weather for a city",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="amazon.nova-pro-v1:0",
        region_name="us-west-2",
        system=["You are helpful."],
    )
    llm_with_tools = llm.bind_tools([tool_def])

    messages = [HumanMessage(content="What's the weather?")]
    llm_with_tools.invoke(messages, cache_control={"type": "ephemeral", "ttl": "5m"})

    call_kwargs = mocked_client.converse.call_args[1]
    assert call_kwargs["system"][-1] == {"cachePoint": {"type": "default"}}
    last_msg_content = call_kwargs["messages"][-1]["content"]
    assert last_msg_content[-1] == {"cachePoint": {"type": "default"}}
    tools = call_kwargs["toolConfig"]["tools"]
    assert not any("cachePoint" in t for t in tools)


def test_generate_with_cache_control_nova_skips_tool_result_messages() -> None:
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "The weather is sunny."}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    tool_def = {
        "name": "get_weather",
        "description": "Get weather for a city",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="amazon.nova-pro-v1:0",
        region_name="us-west-2",
        system=["You are helpful."],
    )
    llm_with_tools = llm.bind_tools([tool_def])

    messages = [
        HumanMessage(content="What's the weather?"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_weather",
                    "args": {"city": "Seattle"},
                    "id": "call_123",
                }
            ],
        ),
        ToolMessage(content="Sunny, 72F", tool_call_id="call_123"),
    ]
    llm_with_tools.invoke(messages, cache_control={"type": "ephemeral", "ttl": "5m"})

    call_kwargs = mocked_client.converse.call_args[1]
    assert call_kwargs["system"][-1] == {"cachePoint": {"type": "default"}}
    last_msg_content = call_kwargs["messages"][-1]["content"]
    assert not any(
        "cachePoint" in b for b in last_msg_content if isinstance(b, dict)
    ), "cachePoint should not appear in toolResult messages for Nova"
    tools = call_kwargs["toolConfig"]["tools"]
    assert not any("cachePoint" in t for t in tools)


def test_generate_without_cache_control() -> None:
    mocked_client = mock.MagicMock()
    mocked_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    llm = ChatBedrockConverse(
        client=mocked_client,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-west-2",
        system=["You are helpful."],
    )

    messages = [HumanMessage(content="Hi")]
    llm.invoke(messages)

    call_kwargs = mocked_client.converse.call_args[1]
    for item in call_kwargs["system"]:
        assert "cachePoint" not in item
    for msg in call_kwargs["messages"]:
        for block in msg["content"]:
            assert "cachePoint" not in block


# ---------------------------------------------------------------------------
# _get_effective_config tests
# ---------------------------------------------------------------------------


def test_get_effective_config_no_overrides() -> None:
    """When timeout and max_retries are None, returns self.config as-is."""
    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
    )
    assert llm._get_effective_config() is None

    from botocore.config import Config

    existing = Config(connect_timeout=10)
    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        config=existing,
    )
    assert llm._get_effective_config() is existing


def test_get_effective_config_timeout_only() -> None:
    """timeout sets both connect_timeout and read_timeout."""
    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        timeout=120,
    )
    cfg = llm._get_effective_config()
    assert cfg.connect_timeout == 120
    assert cfg.read_timeout == 120


def test_get_effective_config_max_retries_only() -> None:
    """max_retries sets retries.max_attempts."""
    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        max_retries=5,
    )
    cfg = llm._get_effective_config()
    assert cfg.retries["max_attempts"] == 5


def test_get_effective_config_both() -> None:
    """Both timeout and max_retries produce a combined Config."""
    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        timeout=60,
        max_retries=3,
    )
    cfg = llm._get_effective_config()
    assert cfg.connect_timeout == 60
    assert cfg.read_timeout == 60
    assert cfg.retries["max_attempts"] == 3


def test_get_effective_config_merges_with_existing() -> None:
    """Overrides merge on top of an existing Config."""
    from botocore.config import Config

    existing = Config(
        connect_timeout=10,
        user_agent_extra="my-app",
    )
    llm = ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        config=existing,
        timeout=120,
        max_retries=2,
    )
    cfg = llm._get_effective_config()
    # timeout overrides connect_timeout from existing config
    assert cfg.connect_timeout == 120
    assert cfg.read_timeout == 120
    assert cfg.retries["max_attempts"] == 2
    # user_agent_extra from existing config is preserved
    assert cfg.user_agent_extra == "my-app"


@mock.patch("langchain_aws.chat_models.bedrock_converse.create_aws_client")
def test_timeout_retries_passed_to_client(mock_create_client: mock.Mock) -> None:
    """Timeout/max_retries are reflected in the config passed to create_aws_client."""
    mock_create_client.return_value = mock.Mock()

    ChatBedrockConverse(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-west-2",
        timeout=90,
        max_retries=1,
    )

    # create_aws_client is called twice (runtime + control plane)
    assert mock_create_client.call_count == 2
    for call in mock_create_client.call_args_list:
        cfg = call.kwargs["config"]
        assert cfg.connect_timeout == 90
        assert cfg.read_timeout == 90
        assert cfg.retries["max_attempts"] == 1


class ClassifyQuery(BaseModel):
    """Classify a query."""

    query_type: Literal["cat", "dog"] = Field(
        description="Classify a query as related to cats or dogs."
    )


def _tool_call_converse_response(
    tool_name: str = "ClassifyQuery",
    tool_input: Optional[Dict] = None,
    tool_use_id: str = "tool_1",
) -> Dict[str, Any]:
    if tool_input is None:
        tool_input = {"query_type": "cat"}
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": tool_use_id,
                            "name": tool_name,
                            "input": tool_input,
                        }
                    }
                ],
            }
        },
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }


@pytest.mark.parametrize(
    "thinking_model",
    [
        "us.anthropic.claude-sonnet-4-20250514-v1:0",
        "us.anthropic.claude-opus-4-20250514-v1:0",
        "us.anthropic.claude-opus-4-1-20250805-v1:0",
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    ],
)
def test_structured_output_tool_choice_not_supported(thinking_model: str) -> None:
    mocked_client = mock.MagicMock()

    # --- Case 1: thinking NOT enabled ---
    # supports_tool_choice_values should be ("auto", "any", "tool"),
    # so with_structured_output should force tool_choice to a specific tool
    # and should NOT warn.
    mocked_client.converse.return_value = _tool_call_converse_response()

    llm = ChatBedrockConverse(
        client=mocked_client,
        model=thinking_model,
        region_name="us-east-1",
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        structured_llm = llm.with_structured_output(ClassifyQuery)
    assert len(w) == 0

    response = structured_llm.invoke("How big are cats? Use the tool.")
    assert isinstance(response, ClassifyQuery)

    call_kwargs = mocked_client.converse.call_args[1]
    tool_config = call_kwargs.get("toolConfig")
    assert tool_config is not None
    assert tool_config["toolChoice"] == {"tool": {"name": "ClassifyQuery"}}
    assert len(tool_config["tools"]) == 1
    tool_spec = tool_config["tools"][0]["toolSpec"]
    assert tool_spec["name"] == "ClassifyQuery"

    # --- Case 2: thinking ENABLED ---
    # supports_tool_choice_values should be ("auto",) only,
    # so with_structured_output should warn and NOT force tool_choice.
    mocked_client.reset_mock()
    mocked_client.converse.return_value = _tool_call_converse_response()

    llm_thinking = ChatBedrockConverse(
        client=mocked_client,
        model=thinking_model,
        region_name="us-east-1",
        max_tokens=5000,
        additional_model_request_fields={
            "thinking": {"type": "enabled", "budget_tokens": 2000}
        },
    )
    with pytest.warns(match="structured output"):
        structured_llm_thinking = llm_thinking.with_structured_output(ClassifyQuery)

    response = structured_llm_thinking.invoke("How big are cats? Use the tool.")
    assert isinstance(response, ClassifyQuery)

    call_kwargs = mocked_client.converse.call_args[1]
    tool_config = call_kwargs.get("toolConfig")
    assert tool_config is not None
    assert tool_config.get("toolChoice") is None
    assert len(tool_config["tools"]) == 1
    tool_spec = tool_config["tools"][0]["toolSpec"]
    assert tool_spec["name"] == "ClassifyQuery"
    assert call_kwargs["additionalModelRequestFields"]["thinking"]["type"] == "enabled"


@pytest.mark.parametrize("include_raw", [False, True])
def test_claude_5_6_structured_output_rejects_missing_tool(include_raw: bool) -> None:
    client = mock.MagicMock()
    client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "Yes."}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }
    model = ChatBedrockConverse(
        client=client,
        model="global.anthropic.claude-sonnet-5-6",
        region_name="us-east-1",
        disable_streaming=True,
    )
    with pytest.warns(match="structured output"):
        structured = model.with_structured_output(
            ClassifyQuery, include_raw=include_raw, strict=True
        )
    if include_raw:
        result = cast(dict, structured.invoke("How big are cats?"))
        assert isinstance(result["raw"], AIMessage)
        assert result["raw"].text == "Yes."
        assert result["parsed"] is None
        assert isinstance(result["parsing_error"], OutputParserException)
    else:
        with pytest.raises(
            OutputParserException, match="if tool calls are not generated"
        ):
            structured.invoke("How big are cats?")
    tool_config = client.converse.call_args.kwargs["toolConfig"]
    assert "toolChoice" not in tool_config
    assert tool_config["tools"][0]["toolSpec"]["strict"] is True


@pytest.mark.parametrize("use_async", [False, True], ids=["stream", "astream"])
async def test_claude_5_6_structured_output_stream_preserves_raw(
    use_async: bool,
) -> None:
    client = mock.MagicMock()
    client.converse_stream.return_value = _mock_stream_response()
    model = ChatBedrockConverse(
        client=client,
        model="global.anthropic.claude-sonnet-5-6",
        region_name="us-east-1",
    )
    with pytest.warns(match="structured output"):
        structured = model.with_structured_output(ClassifyQuery, include_raw=True)

    prompt = "How big are cats?"
    chunks = (
        [chunk async for chunk in structured.astream(prompt)]
        if use_async
        else list(structured.stream(prompt))
    )
    raw_chunks = []
    for chunk in chunks[:-1]:
        assert isinstance(chunk, dict)
        assert chunk.keys() == {"raw"}
        raw_chunks.append(chunk["raw"].text)
    assert "".join(raw_chunks) == '{"name": "test"}'
    final = chunks[-1]
    assert isinstance(final, dict)
    assert final["parsed"] is None
    assert isinstance(final["parsing_error"], OutputParserException)


def test_with_structured_output_prompt_prefill_pydantic() -> None:
    """method='prompt_prefill' wraps the LLM with prep + stop binding + parser."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    from langchain_core.runnables import RunnableLambda

    from langchain_aws.chat_models.bedrock_converse import (
        _PROMPT_PREFILL_STOP,
        _PROMPT_PREFILL_VALUE,
    )

    chat_model = ChatBedrockConverse(
        model="us.amazon.nova-pro-v1:0",
        region_name="us-west-2",
    )
    structured = chat_model.with_structured_output(GetWeather, method="prompt_prefill")

    # Pipeline: prepare(RunnableLambda) | bound_llm | extract+parse
    first_step = structured.first  # type: ignore[attr-defined]
    assert isinstance(first_step, RunnableLambda)

    bound = structured.middle[0]  # type: ignore[attr-defined]
    bound_kwargs = cast(RunnableBinding, bound).kwargs
    assert bound_kwargs.get("stop") == [_PROMPT_PREFILL_STOP]
    assert bound_kwargs["ls_structured_output_format"]["kwargs"]["method"] == (
        "prompt_prefill"
    )

    # Prep prepends a SystemMessage with schema, leaves user input alone, and
    # appends an AIMessage prefill.
    prepared = first_step.invoke([HumanMessage(content="What's the weather?")])
    assert len(prepared) == 3
    assert isinstance(prepared[0], SystemMessage)
    assert "Response Schema" in prepared[0].content
    assert "location" in prepared[0].content
    assert isinstance(prepared[1], HumanMessage)
    assert prepared[1].content == "What's the weather?"
    assert isinstance(prepared[-1], AIMessage)
    assert prepared[-1].content == _PROMPT_PREFILL_VALUE


def test_with_structured_output_prompt_prefill_accepts_string_input() -> None:
    """A bare string input is coerced via _convert_input — no SystemMessage needed."""
    chat_model = ChatBedrockConverse(
        model="us.amazon.nova-pro-v1:0",
        region_name="us-west-2",
    )
    structured = chat_model.with_structured_output(GetWeather, method="prompt_prefill")
    prepared = structured.first.invoke("What's the weather?")  # type: ignore[attr-defined]
    assert len(prepared) == 3
    assert "Response Schema" in prepared[0].content


def test_with_structured_output_prompt_prefill_appends_to_existing_system() -> None:
    """Schema is appended to an existing string-content SystemMessage."""
    from langchain_core.messages import HumanMessage, SystemMessage

    chat_model = ChatBedrockConverse(
        model="us.amazon.nova-pro-v1:0",
        region_name="us-west-2",
    )
    structured = chat_model.with_structured_output(GetWeather, method="prompt_prefill")
    prepared = structured.first.invoke(  # type: ignore[attr-defined]
        [
            SystemMessage(content="You are a weather bot."),
            HumanMessage(content="hi"),
        ]
    )
    assert len(prepared) == 3
    assert isinstance(prepared[0], SystemMessage)
    sys_content = prepared[0].content
    assert isinstance(sys_content, str)
    assert sys_content.startswith("You are a weather bot.")
    assert "Response Schema" in sys_content


def test_with_structured_output_prompt_prefill_appends_inside_last_text_block() -> None:
    """For block-style system content, schema is merged into the last text block.

    This keeps any trailing cachePoint block covering the appended schema text.
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    chat_model = ChatBedrockConverse(
        model="us.amazon.nova-pro-v1:0",
        region_name="us-west-2",
    )
    structured = chat_model.with_structured_output(GetWeather, method="prompt_prefill")
    cache_point = ChatBedrockConverse.create_cache_point()
    prepared = structured.first.invoke(  # type: ignore[attr-defined]
        [
            SystemMessage(content=[{"text": "You are a weather bot."}, cache_point]),
            HumanMessage(content="hi"),
        ]
    )
    sys_blocks = prepared[0].content
    assert isinstance(sys_blocks, list)
    assert len(sys_blocks) == 2
    # Schema text merged into the existing text block.
    assert sys_blocks[0]["text"].startswith("You are a weather bot.")
    assert "Response Schema" in sys_blocks[0]["text"]
    # Cache-point block remains last so it covers the appended schema.
    assert sys_blocks[1] == cache_point


def test_with_structured_output_prompt_prefill_dict_schema() -> None:
    """method='prompt_prefill' accepts a dict JSON-schema."""
    schema = {
        "title": "Joke",
        "type": "object",
        "properties": {"setup": {"type": "string"}},
        "required": ["setup"],
    }
    chat_model = ChatBedrockConverse(
        model="us.amazon.nova-pro-v1:0",
        region_name="us-west-2",
    )
    structured = chat_model.with_structured_output(schema, method="prompt_prefill")
    prepared = structured.first.invoke("hi")  # type: ignore[attr-defined]
    assert "setup" in prepared[0].content
    # Original dict not mutated.
    assert "Response Schema" not in json.dumps(schema)


def test_with_structured_output_prompt_prefill_stop_sequence_merge() -> None:
    """Stop sequences are merged, not replaced, when using prompt_prefill."""
    from langchain_aws.chat_models.bedrock_converse import _PROMPT_PREFILL_STOP

    chat_model = ChatBedrockConverse(
        model="us.amazon.nova-pro-v1:0",
        region_name="us-west-2",
        stop=["END"],
    )
    structured = chat_model.with_structured_output(GetWeather, method="prompt_prefill")
    bound = structured.middle[0]  # type: ignore[attr-defined]
    bound_stops = bound.kwargs.get("stop")  # type: ignore[attr-defined]
    assert bound_stops is not None
    assert _PROMPT_PREFILL_STOP in bound_stops
    assert "END" in bound_stops


def test_with_structured_output_prompt_prefill_include_raw() -> None:
    """include_raw=True wraps the LLM in a RunnableMap with raw + parsed keys."""
    chat_model = ChatBedrockConverse(
        model="us.amazon.nova-pro-v1:0",
        region_name="us-west-2",
    )
    structured = chat_model.with_structured_output(
        GetWeather, method="prompt_prefill", include_raw=True
    )
    # Pipeline shape: prepare | RunnableMap(raw=llm) | parser_with_fallback
    assert structured.first is not None  # type: ignore[attr-defined]
    last = structured.last  # type: ignore[attr-defined]
    # Last step should reference the "parsed" / "parsing_error" keys via fallback.
    assert "parsing_error" in repr(last) or "parsed" in repr(last)


def test_with_structured_output_repairs_stringified_list_field() -> None:
    """A List[Model] field emitted as a JSON string parses successfully (#1221).

    Same repair as ChatBedrock: Claude models intermittently re-serialize a
    declared array field as a JSON string containing the correct value.
    """
    from unittest.mock import patch

    from langchain_core.outputs import ChatGeneration, ChatResult
    from pydantic import Field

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

    model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-5", region_name="us-east-1"
    )  # type: ignore[call-arg]
    structured = model.with_structured_output(Output, include_raw=True)
    with patch.object(ChatBedrockConverse, "_generate", return_value=result):
        out = cast(dict, structured.invoke("group the items"))

    assert out["parsing_error"] is None
    assert out["parsed"] == Output(
        items=[Entry(label="Onboarding", values=[1001, 1002])]
    )


def _fake_tool_call_stream(tool_name: str, args_json: str, split_at: str) -> list:
    """Build a two-chunk fake stream with tool-call args split across chunks."""
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    split = args_json.index(split_at)
    return [
        ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": tool_name,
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


def test_with_structured_output_streaming_pydantic_yields_multiple_chunks() -> None:
    """Structured-output streaming must not collapse to a single chunk."""
    from unittest.mock import patch

    class Answer(BaseModel):
        answer: str
        justification: str

    chunks = _fake_tool_call_stream(
        "Answer",
        '{"answer": "Neither", "justification": "Both weigh one pound."}',
        "one pound",
    )

    model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-5", region_name="us-east-1"
    )  # type: ignore[call-arg]
    structured = model.with_structured_output(Answer)
    with patch.object(ChatBedrockConverse, "_stream", return_value=iter(chunks)):
        results = list(structured.stream("bricks or feathers?"))

    assert len(results) > 1
    assert results[-1] == Answer(
        answer="Neither", justification="Both weigh one pound."
    )


def test_with_structured_output_streaming_dict_yields_multiple_chunks() -> None:
    """Dict-schema structured-output streaming yields incremental chunks."""
    from unittest.mock import patch

    schema = {
        "name": "Answer",
        "description": "An answer with justification.",
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "justification": {"type": "string"},
            },
            "required": ["answer", "justification"],
        },
    }
    chunks = _fake_tool_call_stream(
        "Answer",
        '{"answer": "Neither", "justification": "Both weigh one pound."}',
        "one pound",
    )

    model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-5", region_name="us-east-1"
    )  # type: ignore[call-arg]
    structured = model.with_structured_output(schema)
    with patch.object(ChatBedrockConverse, "_stream", return_value=iter(chunks)):
        results = list(structured.stream("bricks or feathers?"))

    assert len(results) > 1
    assert results[-1] == {
        "answer": "Neither",
        "justification": "Both weigh one pound.",
    }


class TestNonAsciiPreservation:
    """Regression tests: non-ASCII characters must survive JSON serialization."""

    _CJK = "日本語テスト"

    def test_convert_tool_blocks_to_text_tool_use(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "name": "search",
                            "toolUseId": "t1",
                            "input": {"query": self._CJK},
                        }
                    }
                ],
            }
        ]
        converted = _convert_tool_blocks_to_text(messages)
        text = converted[0]["content"][0]["text"]
        assert self._CJK in text
        assert "\\u" not in text

    def test_convert_tool_blocks_to_text_tool_result_json(self) -> None:
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": "t1",
                            "content": [{"json": {"answer": self._CJK}}],
                        }
                    }
                ],
            }
        ]
        converted = _convert_tool_blocks_to_text(messages)
        text = converted[0]["content"][0]["text"]
        assert self._CJK in text
        assert "\\u" not in text

    def test_response_format_schema(self) -> None:
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "output",
                "schema": {
                    "type": "object",
                    "properties": {
                        "result": {
                            "type": "string",
                            "description": self._CJK,
                        }
                    },
                },
            },
        }
        config = _response_format_to_output_config(response_format)
        schema_str = config["textFormat"]["structure"]["jsonSchema"]["schema"]
        assert self._CJK in schema_str
        assert "\\u" not in schema_str


class _SaveCustomer(BaseModel):
    """Save a customer record."""

    first_name: str
    middle_name: Optional[str] = Field(description="The middle name, or null if none.")
    nickname: Optional[str] = None


@pytest.mark.parametrize("strict", [None, True])
def test_bind_tools_keeps_nullable_params(strict: Optional[bool]) -> None:
    """Nullable params reach Bedrock as declared, so a model can pass null."""
    llm = ChatBedrockConverse(
        model="us.anthropic.claude-haiku-5-5", region_name="us-east-1"
    )
    bound = cast(RunnableBinding, llm.bind_tools([_SaveCustomer], strict=strict))

    tool_spec = cast(
        Dict[str, Any], _format_tools(bound.kwargs["tools"])[0]["toolSpec"]
    )
    properties = tool_spec["inputSchema"]["json"]["properties"]

    nullable = [{"type": "string"}, {"type": "null"}]
    assert properties["middle_name"]["anyOf"] == nullable
    assert properties["nickname"]["anyOf"] == nullable
    assert properties["first_name"] == {"type": "string"}


def test__lc_content_to_bedrock_standard_tool_call_block() -> None:
    content = _lc_content_to_bedrock(
        [
            {
                "type": "tool_call",
                "name": "get_weather",
                "args": {"city": "Paris"},
                "id": "call_1",
            }
        ]
    )
    assert content == [
        {
            "toolUse": {
                "toolUseId": "call_1",
                "input": {"city": "Paris"},
                "name": "get_weather",
            }
        }
    ]


def test__messages_to_bedrock_normalizes_foreign_provider_content() -> None:
    messages = [
        HumanMessage("hi"),
        AIMessage(
            content=[
                {"type": "thinking", "thinking": "hmm", "signature": "Z29vZ2xl"},
                {"type": "text", "text": "answer"},
            ],
            response_metadata={"model_provider": "google_genai"},
        ),
        HumanMessage("go on"),
    ]
    bedrock_messages, _ = _messages_to_bedrock(messages)
    assert bedrock_messages[1]["content"] == [{"text": "answer"}]


def test__messages_to_bedrock_native_thinking_not_normalized() -> None:
    thinking = {"type": "thinking", "thinking": "hmm", "signature": "YW50aA=="}
    expected = [
        {
            "reasoningContent": {
                "reasoningText": {"text": "hmm", "signature": "YW50aA=="}
            }
        },
        {"text": "answer"},
    ]
    for meta in ({"model_provider": "bedrock_converse"}, {}):
        messages = [
            HumanMessage("hi"),
            AIMessage(
                content=[thinking, {"type": "text", "text": "answer"}],
                response_metadata=meta,
            ),
            HumanMessage("go on"),
        ]
        bedrock_messages, _ = _messages_to_bedrock(messages)
        assert bedrock_messages[1]["content"] == expected, f"meta={meta}"


def test__messages_to_bedrock_foreign_tool_call_round_trip() -> None:
    messages = [
        HumanMessage("weather?"),
        AIMessage(
            content=[
                {
                    "type": "tool_call",
                    "name": "get_weather",
                    "args": {"city": "Paris"},
                    "id": "call_1",
                }
            ],
        ),
        ToolMessage("sunny", tool_call_id="call_1"),
    ]
    bedrock_messages, _ = _messages_to_bedrock(messages)
    assert bedrock_messages[1]["content"][0]["toolUse"]["toolUseId"] == "call_1"
    assert bedrock_messages[2]["content"][0]["toolResult"]["toolUseId"] == "call_1"


_REASONING_BLOCK = {"reasoningContent": {"reasoningText": {"text": "Thinking."}}}
_SIGNED_REASONING_BLOCK = {
    "reasoningContent": {"reasoningText": {"text": "Thinking.", "signature": "sig"}}
}
_ANSWER_BLOCK = {"text": "Answer."}


@pytest.mark.parametrize(
    ("model_id", "signature", "expected_content"),
    [
        # Models that accept unsigned reasoning have it forwarded.
        ("openai.gpt-oss-120b-1:0", "", [_REASONING_BLOCK, _ANSWER_BLOCK]),
        ("deepseek.v3.2", "", [_REASONING_BLOCK, _ANSWER_BLOCK]),
        ("minimax.minimax-m2.5", "", [_REASONING_BLOCK, _ANSWER_BLOCK]),
        ("moonshotai.kimi-k2.5", "", [_REASONING_BLOCK, _ANSWER_BLOCK]),
        # Models that emit unsigned reasoning but reject it on the way back are
        # absent from the allowlist, so their reasoning is still dropped.
        ("openai.gpt-5.6-luna", "", [_ANSWER_BLOCK]),
        ("xai.grok-4.6", "", [_ANSWER_BLOCK]),
        # DeepSeek R1 rejects reasoning content whether or not it is signed.
        ("deepseek.r1-v1:0", "", [_ANSWER_BLOCK]),
        ("deepseek.r1-v1:0", "sig", [_ANSWER_BLOCK]),
        # Anthropic models require a signature.
        ("anthropic.claude-sonnet-4-5-20250929-v1:0", "", [_ANSWER_BLOCK]),
        (
            "anthropic.claude-sonnet-4-5-20250929-v1:0",
            "sig",
            [_SIGNED_REASONING_BLOCK, _ANSWER_BLOCK],
        ),
        # Nova v1 emits inline reasoning and rejects it on the way back; Nova 2
        # uses native reasoning and accepts it.
        ("amazon.nova-pro-v1:0", "", [_ANSWER_BLOCK]),
        ("amazon.nova-pro-v1:0", "sig", [_ANSWER_BLOCK]),
        ("amazon.nova-2-lite-v1:0", "", [_REASONING_BLOCK, _ANSWER_BLOCK]),
        # A model not vetted for unsigned reasoning falls back to requiring a
        # signature, as does an unknown model.
        ("cohere.command-r-plus-v1:0", "", [_ANSWER_BLOCK]),
        (
            "cohere.command-r-plus-v1:0",
            "sig",
            [_SIGNED_REASONING_BLOCK, _ANSWER_BLOCK],
        ),
        (None, "", [_ANSWER_BLOCK]),
        (None, "sig", [_SIGNED_REASONING_BLOCK, _ANSWER_BLOCK]),
    ],
)
def test__messages_to_bedrock_reasoning_by_model(
    model_id: Optional[str], signature: str, expected_content: List[dict]
) -> None:
    messages: List[BaseMessage] = [
        HumanMessage(content="Question?"),
        AIMessage(
            content=[
                {
                    "type": "reasoning_content",
                    "reasoning_content": {"text": "Thinking.", "signature": signature},
                },
                {"type": "text", "text": "Answer."},
            ]
        ),
        HumanMessage(content="Follow-up?"),
    ]

    actual_messages, _ = _messages_to_bedrock(messages, model_id=model_id)

    assert actual_messages[1] == {"role": "assistant", "content": expected_content}


def test__messages_to_bedrock_reasoning_only_content() -> None:
    """An unsigned reasoning block should survive as the sole content block."""
    messages: List[BaseMessage] = [
        HumanMessage(content="Question?"),
        AIMessage(
            content=[
                {
                    "type": "reasoning_content",
                    "reasoning_content": {"text": "Thinking.", "signature": ""},
                }
            ]
        ),
        HumanMessage(content="Follow-up?"),
    ]

    actual_messages, _ = _messages_to_bedrock(messages, model_id="deepseek.v3.2")

    assert actual_messages[1] == {"role": "assistant", "content": [_REASONING_BLOCK]}


def test__bedrock_to_lc_redacted_reasoning_delta() -> None:
    """A streamed delta carrying only redacted reasoning should not be dropped."""
    assert _bedrock_to_lc([{"reasoningContent": {"redactedContent": b"abc"}}]) == [
        {
            "type": "reasoning_content",
            "reasoning_content": {"redacted_content": b"abc"},
        }
    ]


def test__bedrock_to_lc_redacted_only_reasoning_content() -> None:
    """A non-streaming redacted block may have a null `reasoningText`."""
    assert _bedrock_to_lc(
        [
            {
                "reasoningContent": {
                    "reasoningText": None,
                    "redactedContent": b"abc",
                }
            }
        ]
    ) == [
        {
            "type": "reasoning_content",
            "reasoning_content": {"redacted_content": b"abc"},
        }
    ]


def test__messages_to_bedrock_redacted_reasoning_round_trip() -> None:
    """Redacted reasoning survives a round trip without a signature."""
    messages: List[BaseMessage] = [
        HumanMessage(content="Question?"),
        AIMessage(
            content=[
                {
                    "type": "reasoning_content",
                    "reasoning_content": {"redacted_content": b"abc"},
                },
                {"type": "text", "text": "Answer."},
            ]
        ),
        HumanMessage(content="Follow-up?"),
    ]

    actual_messages, _ = _messages_to_bedrock(messages, model_id="xai.grok-4.6")

    assert actual_messages[1] == {
        "role": "assistant",
        "content": [
            {"reasoningContent": {"redactedContent": b"abc"}},
            _ANSWER_BLOCK,
        ],
    }


def test__messages_to_bedrock_redacted_reasoning_dropped_when_rejected() -> None:
    """A model that rejects reasoning outright also rejects the encrypted form."""
    messages: List[BaseMessage] = [
        HumanMessage(content="Question?"),
        AIMessage(
            content=[
                {
                    "type": "reasoning_content",
                    "reasoning_content": {"redacted_content": b"abc"},
                },
                {"type": "text", "text": "Answer."},
            ]
        ),
        HumanMessage(content="Follow-up?"),
    ]

    actual_messages, _ = _messages_to_bedrock(messages, model_id="deepseek.r1-v1:0")

    assert actual_messages[1] == {"role": "assistant", "content": [_ANSWER_BLOCK]}


_LEAKED_TOOL_NAME = "docs](/files/guide.md), limit=1000)[TOOL_CALLS]read_file" * 2


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("search_documents=", "search_documents_"),
        (_LEAKED_TOOL_NAME, re.sub(r"[^a-zA-Z0-9_-]", "_", _LEAKED_TOOL_NAME)[:64]),
        ("", "_"),
        ("search_documents", "search_documents"),
        ("get-weather_v2", "get-weather_v2"),
    ],
)
def test_messages_to_bedrock_makes_tool_use_names_valid(
    name: str, expected: str
) -> None:
    tool_use = {"type": "tool_use", "id": "tooluse_1", "name": name, "input": {}}
    tool_call = {"name": name, "args": {}, "id": "tooluse_1", "type": "tool_call"}
    history = [
        HumanMessage("Find the onboarding guide"),
        AIMessage(content=[tool_use], tool_calls=[tool_call]),  # type: ignore[list-item]
        ToolMessage(
            "Error: not a valid tool", tool_call_id="tooluse_1", status="error"
        ),
    ]

    bedrock_messages, _ = _messages_to_bedrock(history)

    tool_uses = [
        block["toolUse"]
        for message in bedrock_messages
        for block in message["content"]
        if "toolUse" in block
    ]
    assert [t["name"] for t in tool_uses] == [expected]
    assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", tool_uses[0]["name"])
    assert history[1].content[0]["name"] == name  # type: ignore[index]


def test_messages_to_bedrock_makes_invalid_tool_call_names_valid() -> None:
    history = [
        HumanMessage("Find the onboarding guide"),
        AIMessage(
            content=[
                {
                    "type": "invalid_tool_call",
                    "name": "search_documents=",
                    "args": "{not json",
                    "id": "tooluse_1",
                    "error": None,
                }
            ],
        ),
        ToolMessage(
            "Error: invalid arguments", tool_call_id="tooluse_1", status="error"
        ),
    ]

    bedrock_messages, _ = _messages_to_bedrock(history)

    names = [
        block["toolUse"]["name"]
        for message in bedrock_messages
        for block in message["content"]
        if "toolUse" in block
    ]
    assert names == ["search_documents_"]
