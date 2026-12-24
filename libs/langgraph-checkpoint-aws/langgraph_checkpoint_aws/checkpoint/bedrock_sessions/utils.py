import asyncio
import base64
import hashlib
import json
import uuid
from collections.abc import Callable, Sequence
from contextvars import copy_context
from functools import partial
from typing import Any, TypeVar, cast

from botocore.config import Config
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.serde.base import SerializerProtocol
from langgraph.constants import TASKS
from pydantic import BaseModel, SecretStr

from langgraph_checkpoint_aws._version import SDK_USER_AGENT

from .constants import CHECKPOINT_PREFIX, WRITES_PREFIX
from .models import (
    BedrockSessionContentBlock,
    InvocationStep,
    SessionCheckpoint,
    SessionPendingWrite,
)

T = TypeVar("T")


def to_boto_params(model: BaseModel) -> dict:
    """
    Convert a Pydantic model to a dictionary of parameters suitable for use with boto3.

    Args:
        model (BaseModel): Pydantic model to convert to boto3 parameters

    Returns:
        dict: Dictionary of parameters compatible with boto3 API calls

    """
    return model.model_dump(by_alias=True, exclude_none=True)


def generate_deterministic_uuid(input_string: str | bytes) -> uuid.UUID:
    """
    Generate a deterministic UUID from a string input using MD5 hashing.

    Args:
        input_string: Input string or bytes to generate UUID from

    Returns:
        UUID object generated deterministically from the input

    """
    if isinstance(input_string, str):
        input_bytes = input_string.encode("utf-8")
    else:
        input_bytes = input_string

    digest = hashlib.md5(input_bytes).digest()
    return uuid.UUID(bytes=digest)


def generate_checkpoint_id(namespace: str) -> str:
    """Generate a unique identifier for checkpoint operations.

    Args:
        namespace: Namespace for the checkpoint

    Returns:
        str: Deterministic UUID as string for the checkpoint

    """
    return str(generate_deterministic_uuid(f"{CHECKPOINT_PREFIX}#{namespace}"))


def generate_write_id(namespace: str, checkpoint_id: str) -> str:
    """Generate a unique identifier for write operations.

    Args:
        namespace: Namespace for the write operation
        checkpoint_id: Associated checkpoint identifier

    Returns:
        str: Deterministic UUID as string for the write operation

    """
    return str(
        generate_deterministic_uuid(f"{WRITES_PREFIX}#{namespace}#{checkpoint_id}")
    )


def serialize_metadata(metadata: CheckpointMetadata) -> tuple[str, str]:
    """Serialize checkpoint metadata to base64 encoded JSON.

    Metadata is serialized as plain JSON rather than msgpack since it only
    contains simple types (strings, numbers, booleans, dicts, lists).

    Args:
        metadata: Checkpoint metadata to serialize

    Returns:
        Tuple[str, str]: Tuple of ("json", base64 encoded JSON string)

    """
    json_bytes = json.dumps(metadata, ensure_ascii=False).encode("utf-8", "ignore")
    encoded = base64.b64encode(json_bytes).decode("utf-8")
    return "json", encoded


def deserialize_metadata(data_type: str, encoded_data: str) -> CheckpointMetadata:
    """Deserialize checkpoint metadata from base64 encoded JSON.

    Args:
        data_type: Type identifier (should be "json")
        encoded_data: Base64 encoded JSON string

    Returns:
        CheckpointMetadata: Deserialized metadata

    """
    decoded = base64.b64decode(encoded_data.encode("utf-8"))
    return cast(CheckpointMetadata, json.loads(decoded))


def serialize_to_base64(serializer: SerializerProtocol, data: Any) -> tuple[str, str]:
    """Serialize data to base64 encoded format.

    Args:
        serializer: SerializerProtocol instance
        data: Data to be serialized

    Returns:
        Tuple[str, str]: Tuple of (type, base64 encoded string)

    """
    data_type, serialized = serializer.dumps_typed(data)
    encoded = base64.b64encode(serialized).decode("utf-8")
    return data_type, encoded


def deserialize_from_base64(
    serializer: SerializerProtocol, data_type: str, encoded_data: str
) -> Any:
    """Deserialize data from base64 format.

    Args:
        serializer: SerializerProtocol instance
        data_type: Type identifier of the serialized data
        encoded_data: Base64 encoded string data

    Returns:
        Any: Deserialized data object

    """
    decoded = base64.b64decode(encoded_data.encode("utf-8"))
    return serializer.loads_typed((data_type, decoded))


def construct_checkpoint_tuple(
    thread_id: str,
    checkpoint_ns: str,
    session_checkpoint: SessionCheckpoint,
    pending_writes: list[SessionPendingWrite],
    sends: list,
    serde: SerializerProtocol,
) -> CheckpointTuple:
    """Construct checkpoint tuple from components.

    Args:
        thread_id: Session thread identifier
        checkpoint_ns: Checkpoint namespace
        session_checkpoint: Checkpoint payload data
        pending_writes: List of pending write operations
        sends: List of task sends
        serde: Protocol for serialization and deserialization of objects

    Returns:
        Constructed CheckpointTuple

    """
    return CheckpointTuple(
        {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": session_checkpoint.checkpoint_id,
            }
        },
        cast(
            Checkpoint,
            {
                **deserialize_from_base64(serde, *session_checkpoint.checkpoint),
                "pending_sends": [serde.loads_typed(s[2]) for s in sends],
                "channel_values": deserialize_from_base64(
                    serde, *session_checkpoint.channel_values
                ),
            },
        ),
        deserialize_metadata(*session_checkpoint.metadata),
        (
            {
                "configurable": {
                    "thread_id": session_checkpoint.thread_id,
                    "checkpoint_ns": session_checkpoint.checkpoint_ns,
                    "checkpoint_id": session_checkpoint.parent_checkpoint_id,
                }
            }
            if session_checkpoint.parent_checkpoint_id
            else None
        ),
        [(write.task_id, write.channel, write.value) for write in pending_writes]
        if pending_writes
        else [],
    )


def transform_pending_task_writes(
    pending_writes: list[SessionPendingWrite],
) -> list[list[Any]]:
    """Transform pending write operations into sorted list format.

    Args:
        pending_writes: List of SessionPendingWrite objects to transform

    Returns:
        list[list[Any]]: Sorted list of write operations, where each write is
            represented as a list containing [task_id, channel, value, task_path,
            write_idx]. Sorted by task_path, task_id, and write_idx.

    """
    return sorted(
        (
            list(
                writes.model_dump(
                    include={
                        "task_id",
                        "channel",
                        "value",
                        "task_path",
                        "write_idx",
                    }
                ).values()
            )
            for writes in pending_writes
            if writes.channel == TASKS
        ),
        key=lambda w: (w[3], w[0], w[4]),
    )


def create_session_checkpoint(
    checkpoint: Checkpoint,
    config: RunnableConfig,
    metadata: CheckpointMetadata,
    serializer: SerializerProtocol,
    new_versions: ChannelVersions,
) -> SessionCheckpoint:
    """
    Create a SessionCheckpoint object from the given checkpoint and related data.

    This function processes the checkpoint, extracts necessary information from the
    config, and serializes various components to create a SessionCheckpoint object.

    Args:
        checkpoint (Checkpoint): The checkpoint to process.
        config (RunnableConfig): Configuration containing thread and checkpoint
            information.
        metadata (CheckpointMetadata): Metadata associated with the checkpoint.
        serializer (SerializerProtocol): Serializer for data conversion.
        new_versions (ChannelVersions): New versions of channel data.

    Returns:
        SessionCheckpoint: A SessionCheckpoint object containing the processed and
            serialized data.

    """
    # Create copy to avoid modifying original checkpoint
    checkpoint_copy = checkpoint.copy()

    # Remove pending sends as they are handled separately
    # Note: pending_sends is not part of the Checkpoint TypedDict but is used at runtime
    checkpoint_copy.pop("pending_sends", None)  # type: ignore[typeddict-item]

    # Extract required config values
    thread_id = config.get("configurable", {})["thread_id"]
    checkpoint_ns = config.get("configurable", {})["checkpoint_ns"]
    checkpoint_id = checkpoint["id"]

    session_checkpoint = SessionCheckpoint(
        step_type=CHECKPOINT_PREFIX,
        thread_id=thread_id,
        checkpoint_ns=checkpoint_ns,
        checkpoint_id=checkpoint_id,
        checkpoint=serialize_to_base64(serializer, checkpoint_copy),
        metadata=serialize_metadata(metadata),
        # Extract and serialize channel values separately
        channel_values=serialize_to_base64(
            serializer, checkpoint_copy.get("channel_values", {})
        ),
        version=serialize_to_base64(serializer, new_versions),
    )

    return session_checkpoint


def process_writes_invocation_content_blocks(
    content_blocks: list[BedrockSessionContentBlock], serializer: SerializerProtocol
) -> list[SessionPendingWrite]:
    """Process content blocks and convert them to SessionPendingWrite objects.

    Args:
        content_blocks: List of content blocks containing JSON text
        serializer: Serializer instance for value deserialization

    Returns:
        List of SessionPendingWrite objects

    """
    # Parse JSON content from content blocks
    pending_writes = []
    for content_block in content_blocks:
        if content_block.text is not None:
            pending_writes.append(json.loads(content_block.text))

    # Convert raw dictionaries into SessionPendingWrite objects
    return [
        SessionPendingWrite(
            step_type=WRITES_PREFIX,
            thread_id=write["thread_id"],
            checkpoint_ns=write["checkpoint_ns"],
            checkpoint_id=write["checkpoint_id"],
            task_id=write["task_id"],
            channel=write["channel"],
            value=deserialize_from_base64(serializer, *write["value"]),
            task_path=write["task_path"],
            write_idx=write["write_idx"],
        )
        for write in pending_writes
    ]


def merge_pending_writes(
    steps: Sequence[InvocationStep], serializer: SerializerProtocol
) -> list[SessionPendingWrite]:
    """Merge the writes stored across the invocation steps of one checkpoint.

    A write repeated for the same task and index keeps its first value, except for
    special channels (negative index, e.g. errors and interrupts), where the latest
    value wins.

    Args:
        steps: Invocation steps holding the writes, in listing order (newest first)
        serializer: Serializer instance for value deserialization

    Returns:
        List of SessionPendingWrite objects sorted by task path, task and index, the
        order LangGraph applies them in

    """
    merged: dict[tuple[str, int], SessionPendingWrite] = {}
    for step in reversed(steps):
        for write in process_writes_invocation_content_blocks(
            step.payload.content_blocks or [], serializer
        ):
            key = (write.task_id, write.write_idx)
            if write.write_idx < 0 or key not in merged:
                merged[key] = write
    return sorted(merged.values(), key=lambda w: (w.task_path, w.task_id, w.write_idx))


def process_write_operations(
    writes: Sequence[tuple[str, Any]],
    task_id: str,
    thread_id: str,
    checkpoint_ns: str,
    checkpoint_id: str,
    task_path: str,
    serializer,
) -> list[BedrockSessionContentBlock]:
    """Process write operations and generate content blocks.

    Args:
        writes: List of (channel, value) tuples to process
        task_id: Task identifier
        thread_id: Thread identifier
        checkpoint_ns: Checkpoint namespace
        checkpoint_id: Checkpoint identifier
        task_path: Task path
        serializer: Serializer instance for value serialization

    Returns:
        List of content blocks

    """
    content_blocks = []

    for idx, (channel, value) in enumerate(writes):
        write_idx: int = WRITES_IDX_MAP.get(channel, idx)
        pending_write = SessionPendingWrite(
            step_type=WRITES_PREFIX,
            thread_id=thread_id,
            checkpoint_ns=checkpoint_ns,
            checkpoint_id=checkpoint_id,
            task_id=task_id,
            task_path=task_path,
            write_idx=write_idx,
            channel=channel,
            value=serialize_to_base64(serializer, value),
        )

        content_blocks.append(
            BedrockSessionContentBlock(text=pending_write.model_dump_json())
        )

    return content_blocks


def process_aws_client_args(
    region_name: str | None = None,
    credentials_profile_name: str | None = None,
    aws_access_key_id: SecretStr | None = None,
    aws_secret_access_key: SecretStr | None = None,
    aws_session_token: SecretStr | None = None,
    endpoint_url: str | None = None,
    config: Config | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Process AWS client arguments and return session and client kwargs.

    Args:
        region_name: AWS region name
        credentials_profile_name: AWS credentials profile name
        aws_access_key_id: AWS access key ID
        aws_secret_access_key: AWS secret access key
        aws_session_token: AWS session token
        endpoint_url: Custom endpoint URL
        config: Boto3 config object

    Returns:
        Tuple[dict, dict]: Session kwargs and client kwargs

    """
    session_kwargs: dict[str, Any] = {}
    client_kwargs: dict[str, Any] = {}

    # Set the default region for new sessions and the explicit region for each client.
    if region_name is not None:
        session_kwargs["region_name"] = region_name
        client_kwargs["region_name"] = region_name
    if credentials_profile_name is not None:
        session_kwargs["profile_name"] = credentials_profile_name
    if aws_access_key_id is not None:
        session_kwargs["aws_access_key_id"] = aws_access_key_id.get_secret_value()
    if aws_secret_access_key is not None:
        session_kwargs["aws_secret_access_key"] = (
            aws_secret_access_key.get_secret_value()
        )
    if aws_session_token is not None:
        session_kwargs["aws_session_token"] = aws_session_token.get_secret_value()

    # Client parameters
    if endpoint_url is not None:
        client_kwargs["endpoint_url"] = endpoint_url

    client_kwargs["config"] = create_client_config(config)

    return session_kwargs, client_kwargs


def create_client_config(config: Config | None = None) -> Config:
    """
    Creates a client config with SDK user agent while preserving existing config
    settings.

    Args:
        config: Existing Boto3 config object

    Returns:
        Config: New config object with combined user agent

    """
    framework_ua = (
        f"x-client-framework:langgraph-checkpoint-aws "
        f"md/sdk_user_agent/{SDK_USER_AGENT}"
    )
    if config is None:
        return Config(user_agent_extra=framework_ua)
    existing_user_agent = getattr(config, "user_agent_extra", "") or ""
    new_user_agent = f"{existing_user_agent} {framework_ua}".strip()
    return config.merge(Config(user_agent_extra=new_user_agent))


async def run_boto3_in_executor(func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Run a boto3 function in an executor to prevent blocking the event loop."""

    return await asyncio.get_running_loop().run_in_executor(
        None,
        cast(
            "Callable[..., T]",
            partial(copy_context().run, lambda: func(*args, **kwargs)),
        ),
    )


def _validate_bedrock_client(client: Any) -> None:
    """Validate that the provided client is a bedrock-agent-runtime client."""
    try:
        service_name = client.meta.service_model.service_name
    except AttributeError as err:
        raise ValueError("Invalid client: must be a boto3 client instance") from err

    if service_name != "bedrock-agent-runtime":
        raise ValueError(
            f"Invalid client: expected 'bedrock-agent-runtime' client, "
            f"got '{service_name}' client. Please provide a "
            f"bedrock-agent-runtime client."
        )
