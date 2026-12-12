from __future__ import annotations

import contextlib
import threading
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any, NamedTuple, Protocol, runtime_checkable

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    V,
)


class _PendingCheckpoint(NamedTuple):
    """Captured arguments to ``BaseCheckpointSaver.put()``.

    Stored in the buffer so they can be replayed on flush.
    """

    config: RunnableConfig
    checkpoint: Checkpoint
    metadata: CheckpointMetadata
    new_versions: ChannelVersions


def _merge_pending(
    older: _PendingCheckpoint | None, newer: _PendingCheckpoint
) -> _PendingCheckpoint:
    """Carry an older buffered checkpoint's ``new_versions`` into a newer one.

    Each ``put()`` only lists the channels changed by its own step, so keeping
    just the latest ``new_versions`` would skip channels written earlier in the
    run. The newer checkpoint already holds every channel's current value.
    """
    if older is None or _thread_key(older.config) != _thread_key(newer.config):
        return newer
    return newer._replace(new_versions={**older.new_versions, **newer.new_versions})


def _thread_key(config: RunnableConfig) -> tuple[Any, Any]:
    configurable = config["configurable"]
    return configurable["thread_id"], configurable.get("checkpoint_ns", "")


class _PendingWrite(NamedTuple):
    """Captured arguments to ``BaseCheckpointSaver.put_writes()``.

    Stored in the buffer so they can be replayed on flush.
    """

    config: RunnableConfig
    writes: list[tuple[str, Any]]
    task_id: str
    task_path: str


class PendingWrite(NamedTuple):
    """A single pending write entry passed to batch flush methods.

    This is the public type used in the ``SyncBatchFlushable`` and
    ``AsyncBatchFlushable`` protocol signatures.
    """

    config: RunnableConfig
    writes: list[tuple[str, Any]]
    task_id: str
    task_path: str


@runtime_checkable
class SyncBatchFlushable(Protocol):
    """Protocol for savers that can persist checkpoint + writes in one sync call."""

    def put_with_writes(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
        pending_writes: list[PendingWrite],
    ) -> RunnableConfig: ...


@runtime_checkable
class AsyncBatchFlushable(Protocol):
    """Protocol for savers that can persist checkpoint + writes in one async call."""

    async def aput_with_writes(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
        pending_writes: list[PendingWrite],
    ) -> RunnableConfig: ...


class DeferredCheckpointSaver(BaseCheckpointSaver):
    """Checkpoint saver wrapper that buffers writes and flushes on demand.

    Intercepts every ``put()`` and ``put_writes()`` call from the LangGraph
    runtime, keeping only the latest checkpoint per ``thread_id`` and
    ``checkpoint_ns`` in memory and accumulating all writes.  Nothing is
    persisted until the user explicitly calls ``flush()`` / ``aflush()`` or
    uses the ``flush_on_exit()`` / ``aflush_on_exit()`` context managers.

    This reduces API overhead from *O(nodes)* calls per invocation down to a
    single batch, at the cost of mid-workflow fault tolerance.

    Args:
        saver: The underlying checkpoint saver to delegate persistence to.
        batch_writes: When ``True`` and the underlying saver implements
            ``SyncBatchFlushable`` or ``AsyncBatchFlushable``, flush uses
            a single ``put_with_writes`` call instead of 1 + N sequential
            calls.  Defaults to ``False`` for backward compatibility.

    Raises:
        ValueError: If *saver* is itself a ``DeferredCheckpointSaver``
            (nesting is not supported).

    Example::

        deferred = DeferredCheckpointSaver(my_saver, batch_writes=True)
        graph = workflow.compile(checkpointer=deferred)

        with deferred.flush_on_exit():
            graph.invoke(input, config)
    """

    def __init__(
        self, saver: BaseCheckpointSaver, *, batch_writes: bool = False
    ) -> None:
        if isinstance(saver, DeferredCheckpointSaver):
            msg = (
                "Nesting DeferredCheckpointSaver is not supported. "
                "Pass the underlying saver directly."
            )
            raise ValueError(msg)
        super().__init__()
        self._saver = saver
        self._batch_writes = batch_writes
        self._lock = threading.Lock()
        self._pending_checkpoints: dict[tuple[Any, Any], _PendingCheckpoint] = {}
        self._pending_writes: list[_PendingWrite] = []
        self._last_config: RunnableConfig | None = None

    @property
    def saver(self) -> BaseCheckpointSaver:
        """The wrapped checkpoint saver."""
        return self._saver

    @property
    def has_buffered_checkpoint(self) -> bool:
        """Whether a checkpoint is currently buffered."""
        with self._lock:
            return bool(self._pending_checkpoints)

    @property
    def has_buffered_writes(self) -> bool:
        """Whether any writes are currently buffered."""
        with self._lock:
            return len(self._pending_writes) > 0

    @property
    def is_empty(self) -> bool:
        """Whether the buffer contains no pending data."""
        with self._lock:
            return not self._pending_checkpoints and len(self._pending_writes) == 0

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Buffer a checkpoint instead of persisting immediately.

        Each call overwrites the checkpoint buffered for the same ``thread_id``
        and ``checkpoint_ns``, so a subgraph's checkpoints do not replace its
        parent's, only keeping the latest one per namespace. This is the core
        optimization: for a 6-node workflow LangGraph calls ``put()`` 6 times,
        but we only persist once.

        Args:
            config: The runnable config associated with this checkpoint.
            checkpoint: The checkpoint data to buffer.
            metadata: Metadata associated with the checkpoint.
            new_versions: Channel version information.

        Returns:
            A config pointing to the buffered checkpoint.
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        result_config: RunnableConfig = {
            "configurable": {
                **config["configurable"],
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }
        key = _thread_key(config)
        with self._lock:
            self._pending_checkpoints[key] = _merge_pending(
                self._pending_checkpoints.get(key),
                _PendingCheckpoint(
                    config=config,
                    checkpoint=checkpoint,
                    metadata=metadata,
                    new_versions=new_versions,
                ),
            )
            self._last_config = result_config
        return result_config

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Async version of :meth:`put`. Delegates to the sync implementation.

        Args:
            config: The runnable config associated with this checkpoint.
            checkpoint: The checkpoint data to buffer.
            metadata: Metadata associated with the checkpoint.
            new_versions: Channel version information.

        Returns:
            A config pointing to the buffered checkpoint.
        """
        return self.put(config, checkpoint, metadata, new_versions)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Buffer writes instead of persisting immediately.

        All writes accumulate in the buffer until flushed.

        Args:
            config: The runnable config for this write batch.
            writes: Sequence of ``(channel, value)`` pairs.
            task_id: Identifier of the task that produced these writes.
            task_path: Path of the task within the graph.
        """
        with self._lock:
            self._pending_writes.append(
                _PendingWrite(
                    config=config,
                    writes=list(writes),
                    task_id=task_id,
                    task_path=task_path,
                )
            )

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Async version of :meth:`put_writes`. Delegates to sync implementation.

        Args:
            config: The runnable config for this write batch.
            writes: Sequence of ``(channel, value)`` pairs.
            task_id: Identifier of the task that produced these writes.
            task_path: Path of the task within the graph.
        """
        self.put_writes(config, writes, task_id, task_path)

    def _get_buffered_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Return a ``CheckpointTuple`` from the buffer if it matches *config*.

        Must be called while ``self._lock`` is held.

        Args:
            config: The config to match against the buffered checkpoint.

        Returns:
            A ``CheckpointTuple`` built from buffered data, or ``None`` if
            the buffer doesn't match.
        """
        pending = self._pending_checkpoints.get(_thread_key(config))
        if pending is None:
            return None

        buf_config = pending.config
        buf_checkpoint = pending.checkpoint
        buf_metadata = pending.metadata

        # Extract identifiers from the request
        req_thread = config["configurable"].get("thread_id")
        req_ns = config["configurable"].get("checkpoint_ns", "")
        req_ckpt_id = config["configurable"].get("checkpoint_id")

        # Extract identifiers from the buffer
        buf_thread = buf_config["configurable"].get("thread_id")
        buf_ns = buf_config["configurable"].get("checkpoint_ns", "")
        buf_ckpt_id = buf_checkpoint["id"]

        # Match thread_id and checkpoint_ns
        if req_thread != buf_thread or req_ns != buf_ns:
            return None

        # If a specific checkpoint_id was requested, it must match
        if req_ckpt_id is not None and req_ckpt_id != buf_ckpt_id:
            return None

        # Special writes replace the same task's previous value on read.
        # Keep the original batches intact for flush and retries.
        pending_writes: list[tuple[str, str, Any]] = []
        special_positions: dict[tuple[str, str], int] = {}
        for entry in self._pending_writes:
            w_thread = entry.config["configurable"].get("thread_id")
            w_ns = entry.config["configurable"].get("checkpoint_ns", "")
            w_ckpt_id = entry.config["configurable"].get("checkpoint_id")
            if (w_thread, w_ns, w_ckpt_id) != (buf_thread, buf_ns, buf_ckpt_id):
                continue
            for channel, value in entry.writes:
                write = (entry.task_id, channel, value)
                if channel in WRITES_IDX_MAP:
                    key = (entry.task_id, channel)
                    if key in special_positions:
                        pending_writes[special_positions[key]] = write
                        continue
                    special_positions[key] = len(pending_writes)
                pending_writes.append(write)

        # Build parent config if available
        parent_config: RunnableConfig | None = None
        parent_id = (
            buf_metadata.get("parents", {}).get(buf_ns) if buf_metadata else None
        )
        if parent_id is None and buf_metadata:
            parent_id = buf_config["configurable"].get("checkpoint_id")
        if parent_id:
            parent_config = {
                "configurable": {
                    **buf_config["configurable"],
                    "thread_id": buf_thread,
                    "checkpoint_ns": buf_ns,
                    "checkpoint_id": parent_id,
                }
            }

        result_config: RunnableConfig = {
            "configurable": {
                **buf_config["configurable"],
                "thread_id": buf_thread,
                "checkpoint_ns": buf_ns,
                "checkpoint_id": buf_ckpt_id,
            }
        }

        return CheckpointTuple(
            config=result_config,
            checkpoint=buf_checkpoint,
            metadata=buf_metadata,
            parent_config=parent_config,
            pending_writes=pending_writes if pending_writes else None,
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Return the checkpoint tuple, checking the buffer first.

        If the requested ``thread_id`` + ``checkpoint_ns`` match the buffered
        checkpoint, the result is returned from memory with zero API calls.
        Otherwise the call is delegated to the underlying saver.

        Args:
            config: The runnable config identifying the checkpoint.

        Returns:
            The matching ``CheckpointTuple``, or ``None``.
        """
        with self._lock:
            buffered = self._get_buffered_tuple(config)
            if buffered is not None:
                return buffered
        return self._saver.get_tuple(config)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Async version of :meth:`get_tuple`.

        Args:
            config: The runnable config identifying the checkpoint.

        Returns:
            The matching ``CheckpointTuple``, or ``None``.
        """
        with self._lock:
            buffered = self._get_buffered_tuple(config)
            if buffered is not None:
                return buffered
        return await self._saver.aget_tuple(config)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        """List checkpoints from the underlying saver.

        Buffered data is **not** included — only persisted checkpoints appear.

        Args:
            config: Optional config to scope the listing.
            filter: Optional filter criteria.
            before: Only return checkpoints before this config.
            limit: Maximum number of results.

        Yields:
            ``CheckpointTuple`` instances from the underlying saver.
        """
        yield from self._saver.list(config, filter=filter, before=before, limit=limit)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        """Async version of :meth:`list`.

        Args:
            config: Optional config to scope the listing.
            filter: Optional filter criteria.
            before: Only return checkpoints before this config.
            limit: Maximum number of results.

        Yields:
            ``CheckpointTuple`` instances from the underlying saver.
        """
        async for item in self._saver.alist(
            config, filter=filter, before=before, limit=limit
        ):
            yield item

    def get_next_version(self, current: V | None, channel: None) -> V:
        """Delegate version generation to the underlying saver.

        Args:
            current: The current version identifier.
            channel: Deprecated, kept for backwards compatibility.

        Returns:
            The next version identifier.
        """
        return self._saver.get_next_version(current, channel)

    def flush(self) -> RunnableConfig | None:
        """Persist all buffered data to the underlying saver.

        When ``batch_writes=True`` and the saver implements
        ``SyncBatchFlushable``, each checkpoint and its writes are persisted
        in a single ``put_with_writes()`` call (fast path).  Otherwise the
        checkpoints are flushed first, then writes are drained one at a time
        (fallback path).

        The lock is never held during network I/O.

        On failure the buffered data is restored (unless a newer ``put()``
        raced in) and the exception is re-raised.

        Returns:
            The config returned by the underlying saver for the root graph's
            checkpoint (the first one flushed when only subgraph checkpoints
            were buffered), or ``None`` if no checkpoint was buffered.

        Raises:
            Exception: Any exception raised by the underlying saver during
                persistence is propagated after restoring unflushed data.
        """
        # --- Fast path: saver supports sync batching ---
        if self._batch_writes and isinstance(self._saver, SyncBatchFlushable):
            return self._flush_batched()

        # --- Fallback path: existing 1 + N behavior ---
        return self._flush_sequential()

    def _restore_checkpoint(self, pending_cp: _PendingCheckpoint) -> None:
        """Put back a checkpoint whose flush failed, merged into any newer ``put()``.

        Must be called while ``self._lock`` is held.
        """
        key = _thread_key(pending_cp.config)
        newer = self._pending_checkpoints.get(key)
        self._pending_checkpoints[key] = (
            pending_cp if newer is None else _merge_pending(pending_cp, newer)
        )

    def _flush_batched(self) -> RunnableConfig | None:
        """Fast path: persist checkpoint + writes in one call."""
        with self._lock:
            pending_cps = list(self._pending_checkpoints.values())
            pending_writes = list(self._pending_writes)
            self._pending_checkpoints.clear()
            self._pending_writes.clear()

        if not pending_cps:
            if pending_writes:
                with self._lock:
                    self._pending_writes = pending_writes + self._pending_writes
            return None

        keys = [_thread_key(cp.config) for cp in pending_cps]
        writes_by_key: dict[tuple[Any, Any], list[_PendingWrite]] = {
            k: [] for k in keys
        }
        for w in pending_writes:
            writes_by_key.get(_thread_key(w.config), writes_by_key[keys[0]]).append(w)

        result_config: RunnableConfig | None = None
        for i, pending_cp in enumerate(pending_cps):
            public_writes = [
                PendingWrite(
                    config=w.config,
                    writes=w.writes,
                    task_id=w.task_id,
                    task_path=w.task_path,
                )
                for w in writes_by_key[keys[i]]
            ]
            try:
                config = self._saver.put_with_writes(  # type: ignore[attr-defined]
                    pending_cp.config,
                    pending_cp.checkpoint,
                    pending_cp.metadata,
                    pending_cp.new_versions,
                    public_writes,
                )
            except Exception:
                with self._lock:
                    for unflushed in pending_cps[i:]:
                        self._restore_checkpoint(unflushed)
                    self._pending_writes = [
                        w for key in keys[i:] for w in writes_by_key[key]
                    ] + self._pending_writes
                raise
            if result_config is None or keys[i][1] == "":
                result_config = config

        return result_config

    def _flush_sequential(self) -> RunnableConfig | None:
        """Fallback path: flush checkpoint then drain writes one at a time."""
        result_config: RunnableConfig | None = None

        # --- Flush checkpoint ---
        with self._lock:
            keys = list(self._pending_checkpoints)
        for key in keys:
            with self._lock:
                pending_cp = self._pending_checkpoints.pop(key, None)
            if pending_cp is None:
                continue
            try:
                config = self._saver.put(
                    pending_cp.config,
                    pending_cp.checkpoint,
                    pending_cp.metadata,
                    pending_cp.new_versions,
                )
            except Exception:
                with self._lock:
                    self._restore_checkpoint(pending_cp)
                raise
            if result_config is None or _thread_key(pending_cp.config)[1] == "":
                result_config = config

        # --- Flush writes one at a time ---
        # Unlike the checkpoint, writes use a peek-then-pop pattern: we
        # read _pending_writes[0] but leave it in the list during I/O.
        # On success we pop it; on failure it stays at index 0 so the
        # next flush() retries it.  No restore logic is needed because
        # the failed entry was never removed.  New put_writes() calls
        # append to the tail, so they never interfere with the drain.
        while True:
            with self._lock:
                if not self._pending_writes:
                    break
                write_entry = self._pending_writes[0]

            self._saver.put_writes(
                write_entry.config,
                write_entry.writes,
                write_entry.task_id,
                write_entry.task_path,
            )

            with self._lock:
                if self._pending_writes and self._pending_writes[0] is write_entry:
                    self._pending_writes.pop(0)

        return result_config

    async def aflush(self) -> RunnableConfig | None:
        """Async version of :meth:`flush`.

        When ``batch_writes=True`` and the saver implements
        ``AsyncBatchFlushable``, uses ``aput_with_writes()`` (fast path).
        Otherwise falls back to sequential ``aput()`` + N ``aput_writes()``.

        Returns:
            The config returned by the underlying saver for the root graph's
            checkpoint (the first one flushed when only subgraph checkpoints
            were buffered), or ``None`` if no checkpoint was buffered.

        Raises:
            Exception: Any exception raised by the underlying saver during
                persistence is propagated after restoring unflushed data.
        """
        # --- Fast path: saver supports async batching ---
        if self._batch_writes and isinstance(self._saver, AsyncBatchFlushable):
            return await self._aflush_batched()

        # --- Fallback path: existing 1 + N behavior ---
        return await self._aflush_sequential()

    async def _aflush_batched(self) -> RunnableConfig | None:
        """Async fast path: persist checkpoint + writes in one call."""
        with self._lock:
            pending_cps = list(self._pending_checkpoints.values())
            pending_writes = list(self._pending_writes)
            self._pending_checkpoints.clear()
            self._pending_writes.clear()

        if not pending_cps:
            if pending_writes:
                with self._lock:
                    self._pending_writes = pending_writes + self._pending_writes
            return None

        keys = [_thread_key(cp.config) for cp in pending_cps]
        writes_by_key: dict[tuple[Any, Any], list[_PendingWrite]] = {
            k: [] for k in keys
        }
        for w in pending_writes:
            writes_by_key.get(_thread_key(w.config), writes_by_key[keys[0]]).append(w)

        result_config: RunnableConfig | None = None
        for i, pending_cp in enumerate(pending_cps):
            public_writes = [
                PendingWrite(
                    config=w.config,
                    writes=w.writes,
                    task_id=w.task_id,
                    task_path=w.task_path,
                )
                for w in writes_by_key[keys[i]]
            ]
            try:
                config = await self._saver.aput_with_writes(  # type: ignore[attr-defined]
                    pending_cp.config,
                    pending_cp.checkpoint,
                    pending_cp.metadata,
                    pending_cp.new_versions,
                    public_writes,
                )
            except Exception:
                with self._lock:
                    for unflushed in pending_cps[i:]:
                        self._restore_checkpoint(unflushed)
                    self._pending_writes = [
                        w for key in keys[i:] for w in writes_by_key[key]
                    ] + self._pending_writes
                raise
            if result_config is None or keys[i][1] == "":
                result_config = config

        return result_config

    async def _aflush_sequential(self) -> RunnableConfig | None:
        """Async fallback path: flush checkpoint then drain writes."""
        result_config: RunnableConfig | None = None

        # --- Flush checkpoint ---
        with self._lock:
            keys = list(self._pending_checkpoints)
        for key in keys:
            with self._lock:
                pending_cp = self._pending_checkpoints.pop(key, None)
            if pending_cp is None:
                continue
            try:
                config = await self._saver.aput(
                    pending_cp.config,
                    pending_cp.checkpoint,
                    pending_cp.metadata,
                    pending_cp.new_versions,
                )
            except Exception:
                with self._lock:
                    self._restore_checkpoint(pending_cp)
                raise
            if result_config is None or _thread_key(pending_cp.config)[1] == "":
                result_config = config

        # --- Flush writes one at a time ---
        while True:
            with self._lock:
                if not self._pending_writes:
                    break
                write_entry = self._pending_writes[0]

            await self._saver.aput_writes(
                write_entry.config,
                write_entry.writes,
                write_entry.task_id,
                write_entry.task_path,
            )

            with self._lock:
                if self._pending_writes and self._pending_writes[0] is write_entry:
                    self._pending_writes.pop(0)

        return result_config

    @contextlib.contextmanager
    def flush_on_exit(self) -> Iterator[DeferredCheckpointSaver]:
        """Context manager that flushes buffered data on exit.

        Flushes in the ``finally`` block so data is persisted even when the
        graph raises an exception.

        Yields:
            This ``DeferredCheckpointSaver`` instance.

        Example::

            with deferred.flush_on_exit():
                graph.invoke(input, config)
        """
        try:
            yield self
        finally:
            self.flush()

    @contextlib.asynccontextmanager
    async def aflush_on_exit(self) -> AsyncIterator[DeferredCheckpointSaver]:
        """Async context manager that flushes buffered data on exit.

        Yields:
            This ``DeferredCheckpointSaver`` instance.

        Example::

            async with deferred.aflush_on_exit():
                await graph.ainvoke(input, config)
        """
        try:
            yield self
        finally:
            await self.aflush()

    def clear(self) -> None:
        """Discard all buffered data without persisting.

        This is useful when you want to abandon an in-progress workflow
        without saving any intermediate state.
        """
        with self._lock:
            self._pending_checkpoints.clear()
            self._pending_writes.clear()
            self._last_config = None
