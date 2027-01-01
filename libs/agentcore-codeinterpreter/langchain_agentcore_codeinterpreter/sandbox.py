"""Amazon Bedrock AgentCore Code Interpreter sandbox backend implementation."""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import logging
import shlex
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from botocore.eventstream import InvalidPayloadLength
from botocore.exceptions import ClientError
from deepagents.backends.protocol import (
    EditResult,
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)
from deepagents.backends.sandbox import BaseSandbox

if TYPE_CHECKING:
    from types import TracebackType

    from bedrock_agentcore.tools.code_interpreter_client import CodeInterpreter

logger = logging.getLogger(__name__)

# Dedicated thread pool for AgentCore boto3 calls. Isolates sandbox I/O
# from the default asyncio executor so long-running stream reads don't
# starve other async work (LLM calls, tool dispatch, etc.). Shared by every
# sandbox in the process, so it is sized for several subagents working at
# once; InvokeCodeInterpreter is throttled at 30 TPS per account, which
# bounds how much a larger pool could help.
_AGENTCORE_EXECUTOR = ThreadPoolExecutor(
    max_workers=16, thread_name_prefix="agentcore-sandbox"
)

#: Reported to the AgentCore SDK so usage from Deep Agents is attributed
#: separately from the ``langchain`` source the langchain-aws toolkits use.
INTEGRATION_SOURCE = "langchain-deepagents"

#: Exit status GNU ``timeout`` returns when it stops a command.
_TIMEOUT_EXIT_CODE = 124

#: Seconds ``execute`` lets a command run when the caller gives no timeout. The
#: same as the other Deep Agents backends, and below the Code Interpreter
#: client's 300-second read timeout.
DEFAULT_EXECUTE_TIMEOUT = 120

#: Seconds a cancelled ``aexecute`` waits for its command to be stopped.
_STOP_WAIT_SECONDS = 5

#: Kills every process in the session whose ID is in the file. A command that
#: is still being sent may not have written the file yet, so wait briefly.
_STOP_COMMAND = (
    "f={pid_file}; i=0; "
    'while [ ! -s "$f" ] && [ $i -lt 20 ]; do sleep 0.1; i=$((i+1)); done; '
    '[ -s "$f" ] && pkill -KILL -s "$(cat "$f")"; rm -f "$f"'
)

# Newer deepagents releases add methods and parameters to BaseSandbox. The
# overrides below only forward to them when the installed version has them,
# so the package keeps working on the minimum supported deepagents.
_BASE_HAS_DELETE = hasattr(BaseSandbox, "delete")
_BASE_GREP_PARAMS = inspect.signature(BaseSandbox.grep).parameters
_BASE_GREP_HAS_MAX_COUNT = "max_count" in _BASE_GREP_PARAMS
_BASE_GREP_HAS_IGNORE_CASE = "ignore_case" in _BASE_GREP_PARAMS


class _ToolError(Exception):
    """A tool call the service answered with ``isError`` instead of raising."""


# AgentCore caps each request payload at 100 MB. Requests are JSON, so blobs
# travel base64-encoded and text JSON-escaped; the slack covers the envelope.
_WRITE_FILES_BUDGET_BYTES = 90_000_000

# Raw bytes per part when one file must be split; base64 keeps it in budget.
_PART_BYTES = _WRITE_FILES_BUDGET_BYTES // 4 * 3

# botocore rejects response events over 24 MiB, and ``readFiles`` returns every
# requested file in one event: blobs base64-encoded, text JSON-escaped (twice
# the size for newlines). Files up to this size are read together.
_READ_FILES_BUDGET_BYTES = 10_000_000
_READ_CHUNK_BYTES = 15_000_000


def _write_entry(rel_path: str, content: bytes) -> dict[str, str | bytes]:
    """Build a ``writeFiles`` entry, sending UTF-8 content as text.

    Args:
        rel_path: Cwd-relative destination path.
        content: File contents.

    Returns:
        Entry with ``text`` for UTF-8 content, otherwise ``blob``.
    """
    try:
        return {"path": rel_path, "text": content.decode("utf-8")}
    except UnicodeDecodeError:
        return {"path": rel_path, "blob": content}


def _encoded_size(entry: dict[str, str | bytes]) -> int:
    """Estimate the bytes an entry occupies in the serialized request.

    Args:
        entry: A ``writeFiles`` entry from ``_write_entry``.

    Returns:
        JSON-escaped text size, or base64 size for blobs, plus the path.
    """
    size = len(json.dumps(entry["path"]))
    if "text" in entry:
        return size + len(json.dumps(entry["text"]))
    return size + 4 * ((len(entry["blob"]) + 2) // 3)


def _group_by_budget(
    sizes: list[tuple[int, int]], budget: int | None = None
) -> list[list[int]]:
    """Greedily pack ``(index, size)`` pairs into request-sized groups.

    Args:
        sizes: Entry indices paired with their sizes, each within ``budget``.
        budget: Maximum combined size per group. Defaults to
            ``_WRITE_FILES_BUDGET_BYTES``.

    Returns:
        Lists of indices whose combined size fits one request.
    """
    if budget is None:
        budget = _WRITE_FILES_BUDGET_BYTES
    groups: list[list[int]] = []
    total = budget
    for index, size in sizes:
        if total + size > budget:
            groups.append([])
            total = 0
        groups[-1].append(index)
        total += size
    return groups


def _assemble_command(parts: list[str], scratch: str, target: str, size: int) -> str:
    """Build a shell command that concatenates parts into ``target``.

    Each part is deleted once appended to keep peak disk use near one copy,
    and the result is size-checked before it atomically replaces ``target``.

    Args:
        parts: Absolute part paths in order.
        scratch: Absolute path to assemble into before the final move.
        target: Absolute destination path.
        size: Expected byte size of the assembled file.

    Returns:
        A command safe to pass to ``execute``.
    """
    tmp = shlex.quote(scratch)
    appends = " && ".join(
        f"cat {shlex.quote(part)} >> {tmp} && rm -f {shlex.quote(part)}"
        for part in parts
    )
    return (
        f": > {tmp} && {appends} && "
        f'test "$(wc -c < {tmp})" -eq {size} && mv -f {tmp} {shlex.quote(target)}'
    )


def _is_response_too_large(exc: Exception) -> bool:
    """Return whether a ``readFiles`` call failed only because of its size.

    Args:
        exc: Exception raised by the call.

    Returns:
        ``True`` for botocore's event size limit or AgentCore's response cap.
    """
    if isinstance(exc, InvalidPayloadLength):
        return True
    if isinstance(exc, ClientError):
        message = exc.response.get("Error", {}).get("Message", "")
        return "Response payload too large" in message
    return False


def _normalize_relative_path(path: str) -> str:
    """Strip leading slashes and ``./`` prefixes to a canonical relative path.

    Args:
        path: File path (absolute or relative).

    Returns:
        Canonical relative path string with no leading ``/`` or ``./``.
    """
    path = path.lstrip("/")
    while path.startswith("./"):
        path = path[2:]
    return path


class SessionExpiredError(Exception):
    """Raised when the AgentCore session has expired or been terminated."""

    def __init__(self, session_id: str, original: ClientError) -> None:
        self.session_id = session_id
        self.original = original
        super().__init__(
            f"AgentCore session '{session_id}' has expired or was terminated. "
            f"Start a new session to continue."
        )


def _is_session_ended(exc: ClientError) -> bool:
    """Check if a ClientError is due to the session expiring/stopping."""
    error = exc.response.get("Error", {})
    code, message = error.get("Code", ""), error.get("Message", "")
    # An error inside the response stream uses the event name ("conflictException").
    code = code[:1].upper() + code[1:]
    return (
        code == "ResourceNotFoundException"
        or (code == "ValidationException" and "is not active" in message)
        or (code == "ConflictException" and "already terminated" in message)
        # A call still running at the session timeout is cut off with this. The
        # text is not in the AgentCore docs (seen in #1566); checking for status
        # TERMINATED with GetCodeInterpreterSession would not depend on it.
        or (
            code == "ConflictException"
            and "exceeded the configured session timeout" in message
        )
    )


def _extract_text_from_stream(response: dict[str, Any]) -> tuple[str, int | None]:
    """Extract text output and exit code from a code interpreter response stream.

    Iterates through the streamed response events and collects text content,
    error messages, and the exit code.

    The service reports the exit code in ``result["structuredContent"]["exitCode"]``,
    which is where the InvokeCodeInterpreter API reference documents it. A
    top-level ``result["exitCode"]`` is still read as a fallback. When neither is
    present, ``isError`` is used to tell failure from an undetermined outcome.

    Args:
        response: Response dict from a code interpreter invocation.

    Returns:
        Tuple of (output_text, exit_code). The exit code is ``None`` when
        the response stream does not include one.
    """
    output_parts: list[str] = []
    exit_code: int | None = None

    for event in response.get("stream", []):
        if "result" not in event:
            continue

        result = event["result"]

        structured = result.get("structuredContent") or {}
        if "exitCode" in structured:
            exit_code = structured["exitCode"]
        elif "exitCode" in result:
            exit_code = result["exitCode"]
        elif result.get("isError") and exit_code is None:
            exit_code = 1

        for content_item in result.get("content", []):
            content_type = content_item.get("type")

            if content_type == "text":
                text = content_item.get("text", "")
                output_parts.append(text)
            elif content_type == "error":
                error_msg = content_item.get("text", "Unknown error")
                output_parts.append(f"Error: {error_msg}")
                if exit_code is None:
                    exit_code = 1

    return "\n".join(output_parts), exit_code


def _extract_files_from_stream(
    response: dict[str, Any],
    requested_paths: list[str],
) -> dict[str, bytes]:
    """Extract file contents from a code interpreter ``readFiles`` response.

    Matches ``file://`` URIs in the response back to the original requested
    paths by stripping leading slashes for comparison.

    Args:
        response: Response dict from a code interpreter ``readFiles``
            invocation.
        requested_paths: The original paths that were requested, used to
            map URIs back to caller-provided names.

    Returns:
        Dict mapping original requested paths to their contents as bytes.
    """
    path_lookup: dict[str, str] = {}
    for path in requested_paths:
        path_lookup[_normalize_relative_path(path)] = path

    files: dict[str, bytes] = {}

    for event in response.get("stream", []):
        if "result" not in event:
            continue
        for item in event["result"].get("content", []):
            if item.get("type") != "resource":
                continue
            resource = item.get("resource", {})
            uri = resource.get("uri", "")
            file_path = _normalize_relative_path(uri.replace("file://", ""))

            content: bytes | None = None
            if "text" in resource:
                content = resource["text"].encode("utf-8")
            elif "blob" in resource:
                blob = resource["blob"]
                # The AgentCore stream may deliver blob as already-decoded bytes.
                # Only base64-decode when it arrives as encoded text.
                content = blob if isinstance(blob, bytes) else base64.b64decode(blob)

            if content is not None:
                original_path = path_lookup.get(file_path, file_path)
                files[original_path] = content

    return files


class AgentCoreSandbox(BaseSandbox):
    """AgentCore Code Interpreter sandbox conforming to SandboxBackendProtocol.

    Wraps an active :class:`CodeInterpreter` session to execute shell commands
    and manage files in a secure, isolated MicroVM environment.

    This implementation inherits all file operation methods from
    :class:`BaseSandbox` and implements the required ``execute()``,
    ``download_files()``, and ``upload_files()`` methods using AgentCore's
    streaming API.

    Async methods (``aexecute``, ``awrite``, etc.) use a dedicated thread
    pool executor to avoid blocking the default ``asyncio`` executor with
    long-running boto3 stream reads.

    The caller is responsible for managing the interpreter lifecycle
    (``start()`` / ``stop()``).

    !!! note

        When the sandbox working directory is not ``/``, paths must be resolved
        against the real cwd before shell preflight commands and stripped of
        the cwd prefix before the AgentCore ``writeFiles``/``readFiles`` APIs.
        Pass the known cwd via the ``cwd`` constructor argument, or let the
        sandbox detect it automatically on the first path operation via ``pwd``.

    Example:
        .. code-block:: python

            from langchain_agentcore_codeinterpreter import AgentCoreSandbox

            with AgentCoreSandbox.create(region="us-west-2") as backend:
                result = backend.execute("echo hello")
                print(result.output)
    """

    def __init__(
        self,
        *,
        interpreter: CodeInterpreter,
        cwd: str | None = None,
        timeout: int | None = DEFAULT_EXECUTE_TIMEOUT,
    ) -> None:
        """Create a backend wrapping an active CodeInterpreter session.

        Prefer :meth:`create`, which starts the session, tags it for usage
        attribution and stops it on exit. Use this constructor when you need
        to configure the :class:`CodeInterpreter` yourself; its lifecycle then
        stays with you.

        Args:
            interpreter: A started :class:`CodeInterpreter` instance.
            cwd: The sandbox working directory. When provided,
                ``write()`` uses it to resolve virtual paths to real absolute
                paths and to strip the prefix before the AgentCore
                ``writeFiles`` API. When omitted, the cwd is detected
                automatically on the first path operation via ``pwd``.
            timeout: Seconds :meth:`execute` lets each command run when the
                call gives no ``timeout``, so a command that never finishes
                doesn't hold the session until it ends. ``None`` means no
                limit.
        """
        self._interpreter = interpreter
        self._default_timeout = timeout
        self._cwd: str | None = cwd.rstrip("/") if cwd is not None else None
        self._owns_interpreter = False

    @classmethod
    def create(
        cls,
        *,
        region: str,
        boto3_session: Any = None,
        identifier: str | None = None,
        session_timeout_seconds: int = 900,
        cwd: str | None = None,
        timeout: int | None = DEFAULT_EXECUTE_TIMEOUT,
    ) -> AgentCoreSandbox:
        """Start a Code Interpreter session and return a sandbox that owns it.

        The session is tagged so AgentCore can attribute its usage to Deep
        Agents. Closing the sandbox, directly or by leaving a ``with`` block,
        stops the session.

        Args:
            region: AWS region for the Code Interpreter.
            boto3_session: Session to take credentials from. Defaults to the
                standard boto3 credential chain.
            identifier: Code interpreter to start a session on. Defaults to
                the built-in ``aws.codeinterpreter.v1``; pass a custom one
                for VPC networking or an execution role.
            session_timeout_seconds: Session lifetime. AgentCore's default is
                15 minutes, which long agent runs can exceed; the maximum is
                28,800 (8 hours).
            cwd: The sandbox working directory, if already known.
            timeout: Seconds :meth:`execute` lets each command run when the
                call gives no ``timeout``; ``session_timeout_seconds`` is the
                lifetime of the whole session. ``None`` means no limit.

        Returns:
            A sandbox wrapping the started session.
        """
        from bedrock_agentcore.tools.code_interpreter_client import (
            CodeInterpreter,
        )

        interpreter = CodeInterpreter(
            region=region,
            session=boto3_session,
            integration_source=INTEGRATION_SOURCE,
        )
        start_kwargs: dict[str, Any] = {
            "session_timeout_seconds": session_timeout_seconds
        }
        if identifier is not None:
            start_kwargs["identifier"] = identifier
        interpreter.start(**start_kwargs)
        sandbox = cls(interpreter=interpreter, cwd=cwd, timeout=timeout)
        sandbox._owns_interpreter = True
        return sandbox

    def close(self) -> None:
        """Stop the session if this sandbox started it through :meth:`create`.

        A sandbox built from a caller-supplied interpreter leaves it running,
        since the caller manages that lifecycle. A session that already ended
        counts as stopped. Any other stop error propagates, and calling this
        method again retries the stop.
        """
        if self._owns_interpreter:
            try:
                self._interpreter.stop()
            except ClientError as exc:
                if not _is_session_ended(exc):
                    raise
            self._owns_interpreter = False

    def __enter__(self) -> AgentCoreSandbox:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    async def __aenter__(self) -> AgentCoreSandbox:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(_AGENTCORE_EXECUTOR, self.close)

    def _get_cwd(self) -> str:
        """Return the sandbox working directory, detecting it lazily if needed.

        Returns:
            The working directory with any trailing slash stripped.
        """
        if self._cwd is None:
            result = self.execute("pwd", timeout=0)
            if result.exit_code not in (0, None) or not result.output.strip():
                raise RuntimeError(
                    f"Failed to detect sandbox working directory: "
                    f"exit_code={result.exit_code}, output={result.output!r}"
                )
            self._cwd = result.output.strip().rstrip("/")
        return self._cwd

    def _to_relative_path(self, path: str) -> str:
        """Strip the cwd prefix (or leading slashes) for AgentCore file APIs.

        When the sandbox cwd is known and ``path`` starts with it, the cwd
        prefix is removed so the AgentCore ``writeFiles``/``readFiles`` APIs
        receive a cwd-relative path. For paths that do not start with the cwd,
        the standard leading-slash stripping is applied.

        Args:
            path: File path (absolute or relative).

        Returns:
            Path relative to the sandbox cwd, with no leading ``/`` or ``./``.
        """
        if self._cwd is not None:
            cwd_prefix = self._cwd + "/"
            if path.startswith(cwd_prefix):
                return path[len(cwd_prefix) :]
        return _normalize_relative_path(path)

    def _to_absolute_path(self, path: str) -> str:
        """Resolve a path to a real absolute path under the sandbox cwd.

        Paths already under the cwd are returned unchanged. Virtual paths
        (e.g. ``/workspace/hello.py``) and relative paths are prepended with
        the cwd so that shell commands (``makedirs``, etc.) operate on the
        real filesystem location.

        Args:
            path: File path to resolve.

        Returns:
            Absolute path under the sandbox cwd.
        """
        cwd = self._get_cwd()
        if not cwd:
            return path
        if path.startswith(cwd + "/") or path == cwd:
            return path
        return cwd + "/" + path.lstrip("/")

    def write(self, file_path: str, content: str) -> WriteResult:
        """Create a new file in the sandbox, failing if it already exists.

        Normalizes ``file_path`` to a real absolute path under the sandbox cwd
        before the preflight shell command (so ``makedirs`` operates on the
        correct location) and before uploading (so the AgentCore ``writeFiles``
        API receives a cwd-relative path rather than a doubled absolute path).

        Args:
            file_path: Destination path for the new file. May be a real
                absolute path under the sandbox cwd, a virtual absolute path
                (e.g. ``/workspace/hello.py``), or a relative path.
            content: UTF-8 text content to write.

        Returns:
            ``WriteResult`` with ``path`` set to the resolved absolute path on
            success, or ``error`` on failure.
        """
        abs_path = self._to_absolute_path(file_path)
        preflight_error = self._write_preflight(abs_path)
        if preflight_error is not None:
            return preflight_error
        responses = self.upload_files([(abs_path, content.encode("utf-8"))])
        assert responses, "upload_files returned no responses"
        response = responses[0]
        if response.error:
            return WriteResult(
                error=f"Failed to write file '{abs_path}': {response.error}"
            )
        return WriteResult(path=abs_path)

    def _invoke(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Invoke the interpreter and eagerly consume the response stream.

        AgentCore's ``invoke_code_interpreter`` returns a lazy EventStream
        that holds the HTTP connection open until fully iterated. Consuming
        it eagerly releases the connection promptly, which prevents thread
        starvation when multiple sandbox calls are in-flight under
        ``asyncio.to_thread`` or a thread pool executor.

        Args:
            method: The interpreter method name (e.g. ``executeCommand``).
            params: Parameters to pass to the method.

        Returns:
            Response dict with the ``"stream"`` key materialized as a list.

        Raises:
            SessionExpiredError: If the session has expired or been terminated.
            _ToolError: If ``writeFiles`` reports failure. The service returns
                such failures as an ``isError`` result rather than an
                exception, so without this an upload that wrote nothing would
                be reported as a success.
        """
        try:
            response = self._interpreter.invoke(method=method, params=params)
            # Eagerly consume the lazy EventStream to release the HTTP connection.
            # The service can also report a session end inside the stream.
            if "stream" in response:
                response["stream"] = list(response["stream"])
        except ClientError as exc:
            if _is_session_ended(exc):
                raise SessionExpiredError(self.id, exc) from exc
            raise

        if method == "writeFiles":
            for event in response.get("stream", []):
                result = event.get("result") or {}
                if result.get("isError"):
                    text, _ = _extract_text_from_stream({"stream": [event]})
                    raise _ToolError(text or "writeFiles failed")

        return response

    @property
    def id(self) -> str:
        """Return the AgentCore session ID."""
        return self._interpreter.session_id or ""

    # ------------------------------------------------------------------
    # Sync methods
    # ------------------------------------------------------------------

    def execute(
        self,
        command: str,
        *,
        timeout: int | None = None,
    ) -> ExecuteResponse:
        """Execute a shell command inside the sandbox.

        Args:
            command: Shell command string to execute.
            timeout: Seconds to let the command run before it is stopped.
                ``None`` uses the sandbox's ``timeout``, and ``0``
                means no limit beyond the service's own request timeout.
                Enforced with GNU ``timeout`` inside the
                sandbox, which sends SIGTERM and then SIGKILL five seconds
                later.

        Returns:
            Response containing the command output, exit code, and truncation
            flag. ``exit_code`` is ``None`` when the service did not report
            one, which Deep Agents treats as an unknown outcome rather than a
            success.
        """
        return self._execute(command, timeout=timeout)

    def _execute(
        self,
        command: str,
        *,
        timeout: int | None,
        pid_file: str | None = None,
    ) -> ExecuteResponse:
        """Run ``command`` as :meth:`execute` does.

        Args:
            command: Shell command string to execute.
            timeout: As in :meth:`execute`.
            pid_file: Sandbox path to write the command's process session ID
                to while it runs, so :meth:`aexecute` can stop it on a cancel.
        """
        if timeout is None:
            timeout = self._default_timeout
        to_run = command
        if timeout:
            # ``sh`` rather than ``bash``: commands normally run under /bin/sh,
            # and ``bash -c`` would leave POSIX mode and change their behavior.
            to_run = f"timeout -k 5 {int(timeout)}s sh -c {shlex.quote(command)}"
        if pid_file:
            # Each executeCommand call is its own process session, led by
            # this shell, so ``$$`` is also the session ID.
            to_run = f"trap 'rm -f {pid_file}' EXIT; echo $$ > {pid_file}\n{to_run}"
        try:
            started = time.monotonic()
            response = self._invoke(method="executeCommand", params={"command": to_run})
            elapsed = time.monotonic() - started
            output, exit_code = _extract_text_from_stream(response)
            # executeCommand runs under a pseudo-terminal, which turns every
            # "\n" the command writes into "\r\n". Undoing exactly that
            # mapping restores the original bytes, including any "\r\n" a
            # file really contains (the terminal renders those as "\r\r\n").
            output = output.replace("\r\n", "\n")
            # A command can exit 124 on its own, so only call it a timeout when
            # the call also lasted at least as long as the limit.
            if timeout and exit_code == _TIMEOUT_EXIT_CODE and elapsed >= int(timeout):
                note = f"Command timed out after {int(timeout)} seconds."
                output = f"{output}\n{note}" if output else note
            return ExecuteResponse(
                output=output,
                exit_code=exit_code,
                truncated=False,
            )
        except SessionExpiredError:
            logger.error(
                "AgentCore session expired while executing command: %s",
                command[:80],
            )
            return ExecuteResponse(
                output=(
                    "Error: AgentCore session has expired. "
                    "Start a new session to continue."
                ),
                exit_code=1,
                truncated=False,
            )
        except Exception as exc:
            logger.exception("Error executing command: %s", command[:80])
            msg = f"Error executing command: {exc}"
            return ExecuteResponse(
                output=msg,
                exit_code=1,
                truncated=False,
            )

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Download files from the AgentCore sandbox.

        Uses AgentCore's ``readFiles`` API. Supports partial success —
        individual file downloads may fail without affecting others. Files
        are read in one request when the response fits; otherwise they are
        read in smaller batches, and a large file in base64-encoded chunks.

        Args:
            paths: List of file paths to download.

        Returns:
            List of :class:`FileDownloadResponse` objects in the same order
            as the input paths.
        """
        try:
            self._get_cwd()
            relative_paths = [self._to_relative_path(p) for p in paths]
            try:
                response = self._invoke(
                    method="readFiles", params={"paths": relative_paths}
                )
            except Exception as exc:
                if not _is_response_too_large(exc):
                    raise
                return self._download_separately(paths, relative_paths)
            file_contents = _extract_files_from_stream(response, relative_paths)
            if len(paths) > 1 and not all(
                rel in file_contents for rel in relative_paths
            ):
                # One missing file fails the whole call, so retry the rest.
                return self._download_separately(paths, relative_paths)

            return [
                FileDownloadResponse(
                    path=original,
                    content=file_contents.get(rel),
                    error=None if rel in file_contents else "file_not_found",
                )
                for original, rel in zip(paths, relative_paths)
            ]
        except SessionExpiredError:
            logger.error("AgentCore session expired while downloading files: %s", paths)
            return [
                FileDownloadResponse(path=path, content=None, error="permission_denied")
                for path in paths
            ]
        except Exception:
            logger.exception("Error downloading files: %s", paths)
            return [
                FileDownloadResponse(path=path, content=None, error="file_not_found")
                for path in paths
            ]

    def _download_separately(
        self, paths: list[str], relative_paths: list[str]
    ) -> list[FileDownloadResponse]:
        """Download files that cannot be read in one ``readFiles`` call.

        Args:
            paths: Caller-provided paths.
            relative_paths: The same paths relative to the sandbox cwd.

        Returns:
            One response per path, in order.
        """
        cwd = self._get_cwd()
        sizes = self._file_sizes([f"{cwd}/{rel}" for rel in relative_paths])
        results: list[FileDownloadResponse | None] = [None] * len(paths)
        fitting: list[tuple[int, int]] = []

        for i, size in enumerate(sizes):
            if size is None:
                results[i] = FileDownloadResponse(
                    path=paths[i], content=None, error="file_not_found"
                )
            elif size < 0:
                results[i] = FileDownloadResponse(
                    path=paths[i], content=None, error="is_directory"
                )
            elif size <= _READ_FILES_BUDGET_BYTES:
                fitting.append((i, size))

        for group in _group_by_budget(fitting, _READ_FILES_BUDGET_BYTES):
            rels = [relative_paths[i] for i in group]
            try:
                response = self._invoke(method="readFiles", params={"paths": rels})
            except Exception as exc:
                # Heavily escaped text can still exceed the limit; chunk it.
                if not _is_response_too_large(exc):
                    raise
                continue
            contents = _extract_files_from_stream(response, rels)
            for i in group:
                content = contents.get(relative_paths[i])
                results[i] = FileDownloadResponse(
                    path=paths[i],
                    content=content,
                    error=None if content is not None else "file_not_found",
                )

        for i, size in enumerate(sizes):
            if results[i] is None and size is not None:
                results[i] = self._download_in_chunks(paths[i], relative_paths[i], size)
        return [result for result in results if result is not None]

    def _file_sizes(self, paths: list[str]) -> list[int | None]:
        """Look up file sizes in one command.

        Args:
            paths: Absolute paths in the sandbox.

        Returns:
            The size of each regular file, ``-1`` for a directory, and
            ``None`` for a missing path.

        Raises:
            RuntimeError: If the sizes could not be read.
        """
        quoted = " ".join(shlex.quote(p) for p in paths)
        result = self.execute(
            f'for f in {quoted}; do if [ -d "$f" ]; then echo -1; '
            f'elif [ -f "$f" ]; then wc -c < "$f"; else echo -; fi; done',
            timeout=0,
        )
        lines = result.output.split()
        if result.exit_code != 0 or len(lines) != len(paths):
            msg = f"Could not read file sizes: {result.output[:200]}"
            raise RuntimeError(msg)
        return [None if line == "-" else int(line) for line in lines]

    def _download_in_chunks(
        self, path: str, rel_path: str, size: int
    ) -> FileDownloadResponse:
        """Download a large file as base64-encoded chunks.

        Each chunk is encoded to a scratch file in the sandbox and read back
        as plain ASCII, so the response size does not depend on the content.

        Args:
            path: Caller-provided path.
            rel_path: The path relative to the sandbox cwd.
            size: Expected file size in bytes.

        Returns:
            The file contents, or ``file_not_found`` if a chunk could not be
            read or the file changed size while downloading.
        """
        cwd = self._get_cwd()
        scratch = f".download-{uuid.uuid4().hex}"
        source = shlex.quote(f"{cwd}/{rel_path}")
        target = shlex.quote(f"{cwd}/{scratch}")
        chunks: list[bytes] = []
        try:
            for offset in range(0, size, _READ_CHUNK_BYTES):
                result = self.execute(
                    f"tail -c +{offset + 1} {source} | "
                    f"head -c {_READ_CHUNK_BYTES} | base64 -w0 > {target}",
                    timeout=0,
                )
                if result.exit_code != 0:
                    logger.error("Error encoding chunk of %s: %s", path, result.output)
                    return FileDownloadResponse(
                        path=path, content=None, error="file_not_found"
                    )
                response = self._invoke(method="readFiles", params={"paths": [scratch]})
                encoded = _extract_files_from_stream(response, [scratch]).get(scratch)
                if encoded is None:
                    logger.error("Error reading chunk of %s", path)
                    return FileDownloadResponse(
                        path=path, content=None, error="file_not_found"
                    )
                chunks.append(base64.b64decode(encoded))
        finally:
            self._remove([f"{cwd}/{scratch}"])

        content = b"".join(chunks)
        if len(content) != size:
            logger.error("Downloaded %d of %d bytes from %s", len(content), size, path)
            return FileDownloadResponse(path=path, content=None, error="file_not_found")
        return FileDownloadResponse(path=path, content=content, error=None)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Upload files to the AgentCore sandbox.

        Text files are sent directly; binary files are sent as raw blobs.
        Files are batched into ``writeFiles`` requests that fit AgentCore's
        100 MB payload cap, so a failed request only fails its own files. A
        file too large for one request is uploaded in parts and assembled
        in the sandbox.

        Args:
            files: List of ``(path, content)`` tuples to upload.

        Returns:
            List of :class:`FileUploadResponse` objects in the same order
            as the input files.
        """
        entries = [_write_entry(self._to_relative_path(p), c) for p, c in files]
        sizes = [_encoded_size(entry) for entry in entries]
        errors: list[str | None] = [None] * len(files)

        fitting = [
            (i, s) for i, s in enumerate(sizes) if s <= _WRITE_FILES_BUDGET_BYTES
        ]
        for group in _group_by_budget(fitting):
            error = self._write_entries(
                [entries[i] for i in group], [files[i][0] for i in group]
            )
            for i in group:
                errors[i] = error

        for i, size in enumerate(sizes):
            if size > _WRITE_FILES_BUDGET_BYTES:
                path, content = files[i]
                errors[i] = self._upload_in_parts(
                    path, str(entries[i]["path"]), content
                )

        return [
            FileUploadResponse(path=path, error=error)
            for (path, _), error in zip(files, errors)
        ]

    def _write_entries(
        self, entries: list[dict[str, str | bytes]], paths: list[str]
    ) -> str | None:
        """Send one ``writeFiles`` request.

        Args:
            entries: Entries to write, together within the request budget.
            paths: Caller-provided paths, for logging.

        Returns:
            ``None`` on success, otherwise the error for every entry.
        """
        try:
            self._invoke(method="writeFiles", params={"content": entries})
        except SessionExpiredError:
            logger.error("AgentCore session expired while uploading files: %s", paths)
            return "permission_denied"
        except Exception:
            logger.exception("Error uploading files: %s", paths)
            return "permission_denied"
        return None

    def _upload_in_parts(self, path: str, rel_path: str, content: bytes) -> str | None:
        """Upload an oversized file as blob parts and concatenate them in place.

        Args:
            path: Caller-provided path, for logging and errors.
            rel_path: Cwd-relative destination path.
            content: File contents.

        Returns:
            ``None`` on success, otherwise an error string. Parts already
            written are removed on failure.
        """
        try:
            cwd = self._get_cwd()
        except RuntimeError:
            logger.exception("Error uploading file in parts: %s", path)
            return "permission_denied"

        tag = uuid.uuid4().hex
        offsets = range(0, len(content), _PART_BYTES)
        parts = [f"{rel_path}.part-{tag}-{n:05d}" for n in range(len(offsets))]
        scratch = f"{cwd}/{rel_path}.assembling-{tag}"
        written: list[str] = []

        for part, start in zip(parts, offsets):
            blob = content[start : start + _PART_BYTES]
            error = self._write_entries([{"path": part, "blob": blob}], [path])
            if error is not None:
                self._remove([f"{cwd}/{p}" for p in written])
                return error
            written.append(part)

        absolute = [f"{cwd}/{p}" for p in parts]
        command = _assemble_command(
            absolute, scratch, f"{cwd}/{rel_path}", len(content)
        )
        result = self.execute(command, timeout=0)
        if result.exit_code != 0:
            logger.error(
                "Error assembling uploaded parts of %s: %s", path, result.output
            )
            self._remove([*absolute, scratch])
            return "permission_denied"
        return None

    def _remove(self, paths: list[str]) -> None:
        """Best-effort removal of leftover upload and download files.

        Args:
            paths: Absolute paths to delete.
        """
        if paths:
            self.execute("rm -f " + " ".join(shlex.quote(p) for p in paths), timeout=0)

    def ls(self, path: str) -> LsResult:
        """List a directory, resolving ``path`` against the sandbox cwd."""
        return super().ls(self._to_absolute_path(path))

    def read(
        self,
        file_path: str,
        offset: int = 0,
        limit: int = 2000,
    ) -> ReadResult:
        """Read a file, resolving ``file_path`` against the sandbox cwd."""
        return super().read(self._to_absolute_path(file_path), offset, limit)

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> GrepResult:
        """Search file contents, resolving ``path`` against the sandbox cwd.

        ``max_count`` and ``ignore_case`` are passed to ``BaseSandbox`` only
        on deepagents releases that accept them.
        """
        resolved = self._to_absolute_path(path) if path else path
        kwargs: dict[str, Any] = {}
        if _BASE_GREP_HAS_MAX_COUNT:
            kwargs["max_count"] = max_count
        if _BASE_GREP_HAS_IGNORE_CASE:
            kwargs["ignore_case"] = ignore_case
        return super().grep(pattern, resolved, glob, **kwargs)

    if _BASE_HAS_DELETE:

        def delete(self, file_path: str) -> Any:
            """Delete a file, resolving ``file_path`` against the sandbox cwd.

            Without this, ``BaseSandbox`` would run the delete on the raw path,
            so ``delete("/notes.txt")`` targeted ``/notes.txt`` while
            ``read("/notes.txt")`` read ``<cwd>/notes.txt``.
            """
            return super().delete(self._to_absolute_path(file_path))  # type: ignore[misc]

        async def adelete(self, file_path: str) -> Any:
            """Async version of :meth:`delete`, run on the sandbox executor."""
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                _AGENTCORE_EXECUTOR,
                lambda: self.delete(file_path),
            )

    def glob(
        self,
        pattern: str,
        path: str | None = None,
    ) -> GlobResult:
        """Match paths by glob, resolving ``path`` against the sandbox cwd."""
        resolved = self._to_absolute_path(path) if path else path
        return super().glob(pattern, resolved)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,  # noqa: FBT001, FBT002
    ) -> EditResult:
        """Edit a file, resolving ``file_path`` against the sandbox cwd."""
        return super().edit(
            self._to_absolute_path(file_path),
            old_string,
            new_string,
            replace_all,
        )

    # ------------------------------------------------------------------
    # Async overrides — use a dedicated executor to avoid starving the
    # default asyncio thread pool with long-running boto3 stream reads.
    # ------------------------------------------------------------------

    async def aexecute(
        self,
        command: str,
        *,
        timeout: int | None = None,
    ) -> ExecuteResponse:
        """Async version of :meth:`execute`.

        Runs the sync method in a dedicated thread pool executor to avoid
        blocking the default ``asyncio`` executor. If the awaiting task is
        cancelled, the command and every process it started are killed in the
        sandbox, rather than left running after the caller has moved on. A
        process that starts its own session with ``setsid`` is not stopped.

        Args:
            command: Shell command string to execute.
            timeout: As in :meth:`execute`.

        Returns:
            Response containing the command output, exit code, and truncation
            flag.
        """
        pid_file = f"/tmp/.agentcore-sandbox-{uuid.uuid4().hex}.pid"
        call = _AGENTCORE_EXECUTOR.submit(
            self._execute, command, timeout=timeout, pid_file=pid_file
        )
        try:
            return await asyncio.wrap_future(call)
        except asyncio.CancelledError:
            # Cancelling the future only stops a call that has not started.
            if call.running():
                await self._stop_command(pid_file)
            raise

    async def _stop_command(self, pid_file: str) -> None:
        """Kill the process session recorded in ``pid_file``.

        Runs on the default executor, since the sandbox executor can be full
        of the very calls being cancelled. Waits at most
        ``_STOP_WAIT_SECONDS``: a session runs a few commands at once and holds
        later calls until one ends, so when it is busy the stop is left to
        finish in the background.
        """
        stop = asyncio.ensure_future(asyncio.to_thread(self._kill_session, pid_file))
        done, _ = await asyncio.wait({stop}, timeout=_STOP_WAIT_SECONDS)
        if not done:
            logger.warning(
                "A cancelled command is still running; it will be stopped once "
                "the session can take another call."
            )

    def _kill_session(self, pid_file: str) -> None:
        """Run the stop command, retrying while the session is at capacity.

        A session takes a limited number of calls at once, so when cancelled
        commands fill it, the stop command waits for a slot. Each command that
        is killed frees one.
        """
        params = {"command": _STOP_COMMAND.format(pid_file=pid_file)}
        deadline = time.monotonic() + _STOP_WAIT_SECONDS
        while True:
            try:
                self._invoke(method="executeCommand", params=params)
                return
            except ClientError as exc:
                at_capacity = (
                    exc.response.get("Error", {}).get("Code")
                    == "ServiceQuotaExceededException"
                )
                if not at_capacity or time.monotonic() >= deadline:
                    logger.warning("Could not stop a cancelled command.", exc_info=True)
                    return
            except Exception:
                logger.warning("Could not stop a cancelled command.", exc_info=True)
                return
            time.sleep(0.2)

    async def aread(
        self,
        file_path: str,
        offset: int = 0,
        limit: int = 2000,
    ) -> ReadResult:
        """Async version of :meth:`read`.

        Runs the sync method in a dedicated thread pool executor.

        Args:
            file_path: Absolute path to the file to read.
            offset: Starting line number (0-indexed).
            limit: Maximum number of lines to return.

        Returns:
            ``ReadResult`` with ``file_data`` on success or ``error`` on
            failure.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _AGENTCORE_EXECUTOR,
            lambda: self.read(file_path, offset, limit),
        )

    async def awrite(
        self,
        file_path: str,
        content: str,
    ) -> WriteResult:
        """Async version of :meth:`write`.

        Runs the sync method in a dedicated thread pool executor.

        Args:
            file_path: Absolute path for the new file.
            content: UTF-8 text content to write.

        Returns:
            ``WriteResult`` with ``path`` on success or ``error`` on failure.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _AGENTCORE_EXECUTOR,
            lambda: self.write(file_path, content),
        )

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,  # noqa: FBT001, FBT002
    ) -> EditResult:
        """Async version of :meth:`edit`.

        Runs the sync method in a dedicated thread pool executor.

        Args:
            file_path: Absolute path to the file to edit.
            old_string: The exact substring to find.
            new_string: The replacement string.
            replace_all: If ``True``, replace every occurrence.

        Returns:
            ``EditResult`` with ``path`` and ``occurrences`` on success,
            or ``error`` on failure.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _AGENTCORE_EXECUTOR,
            lambda: self.edit(file_path, old_string, new_string, replace_all),
        )

    async def aupload_files(
        self, files: list[tuple[str, bytes]]
    ) -> list[FileUploadResponse]:
        """Async version of :meth:`upload_files`.

        Runs the sync method in a dedicated thread pool executor.

        Args:
            files: List of ``(path, content)`` tuples to upload.

        Returns:
            List of :class:`FileUploadResponse` objects.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _AGENTCORE_EXECUTOR,
            lambda: self.upload_files(files),
        )

    async def adownload_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Async version of :meth:`download_files`.

        Runs the sync method in a dedicated thread pool executor.

        Args:
            paths: List of file paths to download.

        Returns:
            List of :class:`FileDownloadResponse` objects.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _AGENTCORE_EXECUTOR,
            lambda: self.download_files(paths),
        )

    async def als(self, path: str) -> LsResult:
        """Async version of :meth:`ls`.

        Args:
            path: Directory path to list, resolved against the sandbox cwd.

        Returns:
            ``LsResult`` with directory entries on success or ``error`` on
            failure.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _AGENTCORE_EXECUTOR,
            lambda: self.ls(path),
        )

    async def agrep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> GrepResult:
        """Async version of :meth:`grep`.

        Args:
            pattern: Literal string to search for.
            path: Directory or file to search in, resolved against the sandbox
                cwd. When ``None``, the ``BaseSandbox`` default is used.
            glob: Optional file-name glob to restrict the search.
            max_count: Stop after this many matches, when supported by the
                installed deepagents.
            ignore_case: Match case-insensitively, when supported by the
                installed deepagents.

        Returns:
            ``GrepResult`` with a list of matches or ``error`` on failure.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _AGENTCORE_EXECUTOR,
            lambda: self.grep(
                pattern, path, glob, max_count=max_count, ignore_case=ignore_case
            ),
        )

    async def aglob(
        self,
        pattern: str,
        path: str | None = None,
    ) -> GlobResult:
        """Async version of :meth:`glob`.

        Args:
            pattern: Glob pattern to match.
            path: Directory to search in, resolved against the sandbox cwd.
                When ``None``, the ``BaseSandbox`` default is used.

        Returns:
            ``GlobResult`` with a list of matches or ``error`` on failure.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _AGENTCORE_EXECUTOR,
            lambda: self.glob(pattern, path),
        )
