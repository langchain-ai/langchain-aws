"""Tools registered by ``AgentCorePaymentsCheckoutMiddleware``.

Every tool returns a dict for the model. None of them returns the Buyer Approval URL or
the payment provider's browser data: those reach the buyer's browser through the
merchant's backend, never through the agent. Results use the service's field names.

``create_checkout`` records each checkout in the agent's state before the run pauses,
and ``finish_checkout`` records its outcome when the run resumes. The tools use that
record to read an earlier unconfirmed checkout again before starting another (and
cancel it if it is open and unpaid), to refuse a new checkout while an earlier one
stays unknown or in a run where an earlier one was paid, and to read only payments
started in the same conversation.

The pause itself happens in the middleware's ``before_model`` hook (``wait_for_buyer``),
not in the tool, so the record is saved before the run pauses. New input while a
checkout waits reaches that hook again and pauses the run before the model can start
another checkout.

Service errors are never returned to the model; the model gets fixed messages.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Annotated, Any, NotRequired

from bedrock_agentcore.payments.constants import (
    CaptureStatus,
    CaptureStrategy,
    PaymentIntentStatus,
)
from bedrock_agentcore.payments.manager import PaymentError
from botocore.exceptions import BotoCoreError
from langchain.agents.middleware import AgentState
from langchain.agents.middleware.types import PrivateStateAttr
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.func import task
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

CHECKOUT_INTERRUPT_TYPE = "agentcore_payments_checkout"

# State key: payment intent ID -> the outcome last reported for it in this thread.
CHECKOUTS_STATE_KEY = "agentcore_payments_checkouts"

# State key: True once a checkout is paid in the current run. No new checkout starts
# until the agent is invoked again with new input, such as the buyer's next message.
PAID_IN_RUN_STATE_KEY = "agentcore_payments_checkout_paid_in_run"

# State key: the checkout waiting for the buyer. create_checkout sets it, and
# wait_for_buyer pauses the run on it and clears it once the run resumes.
PENDING_STATE_KEY = "agentcore_payments_checkout_pending"

# State key: the create_checkout calls refused in the model's last message.
# refuse_checkout_with_other_calls sets it before tools run: the AI message's ID, and
# the error create_checkout returns for each refused call ID.
REFUSED_STATE_KEY = "agentcore_payments_checkout_refused"


def _merge_checkouts(
    current: dict[str, str] | None, update: dict[str, str] | None
) -> dict[str, str]:
    return {**(current or {}), **(update or {})}


# Stored in state for an unknown checkout whose page reported payment. Its intent may
# be paid but not recorded yet, so a later checkout doesn't cancel it while it reads
# INITIATED. A CREATED one was never paid, so it is cancelled.
_UNKNOWN_AFTER_PAYMENT = "unknown_after_payment"

# Stored in state for a checkout from when it is created until the run resumes with its
# result. If it is still stored when another checkout starts, that checkout reads it
# first, like an unknown one, and cancels it if it is open and unpaid.
_AWAITING_PAYMENT = "awaiting_payment"


def _recorded_outcome(outcome: str, reported: str) -> str:
    """Return the outcome to store, keeping whether the page reported payment."""
    if outcome == "unknown" and reported == "completed":
        return _UNKNOWN_AFTER_PAYMENT
    return outcome


class CheckoutState(AgentState):
    """Agent state with the outcome of each checkout started in the thread."""

    agentcore_payments_checkouts: NotRequired[
        Annotated[dict[str, str], PrivateStateAttr, _merge_checkouts]
    ]
    agentcore_payments_checkout_paid_in_run: NotRequired[
        Annotated[bool, PrivateStateAttr]
    ]
    agentcore_payments_checkout_pending: NotRequired[
        Annotated[dict[str, Any] | None, PrivateStateAttr]
    ]
    agentcore_payments_checkout_refused: NotRequired[
        Annotated[dict[str, Any] | None, PrivateStateAttr]
    ]


class CheckoutItem(BaseModel):
    """One cart line as the model supplies it: a SKU and a quantity, never a price."""

    sku: str = Field(
        min_length=1,
        max_length=256,
        description="Product SKU from the merchant's catalog.",
    )
    quantity: int = Field(default=1, ge=1, description="Number of units.")


# Resume values the merchant's backend can send back.
_RESUME_OUTCOMES = {"completed", "cancelled", "rejected", "expired", "failed"}

_AMOUNT_PATTERN = re.compile(r"(0|[1-9][0-9]{0,17})(\.[0-9]{1,18})?\Z")
_PAYMENT_INTENT_ID_PATTERN = re.compile(r"payment-intent-[0-9a-zA-Z-]{15}\Z")
_INVALID_ID_MESSAGE = (
    "That is not a valid payment_intent_id. "
    "Use the payment_intent_id returned by create_checkout."
)
_NOT_FOUND_MESSAGE = "No payment was found with that payment_intent_id."
_OTHER_THREAD_MESSAGE = (
    "That payment was not started in this conversation. "
    "Use a payment_intent_id that create_checkout returned here."
)
_EARLIER_PAID_MESSAGE = (
    "No new checkout was started: an earlier checkout in this conversation has been "
    "paid. Tell the buyer. Don't start another checkout in this turn; start one only "
    "if the buyer then asks to buy more."
)
_PAID_HOLD_MESSAGE = (
    "No new checkout was started: a checkout in this conversation was paid, or may "
    "have been paid, in this turn. Don't start another checkout in this turn; start "
    "one only if the buyer then asks to buy more."
)
_EARLIER_UNCONFIRMED_MESSAGE = (
    "No new checkout was started: the payment for an earlier checkout in this "
    "conversation is still unconfirmed, and the buyer may have been charged. "
    "The store needs to confirm that payment first."
)
_READ_FAILED_MESSAGE = (
    "The payment could not be read because of a payment service error. "
    "Try again shortly."
)
_ONE_CHECKOUT_MESSAGE = (
    "Only one checkout can run at a time. "
    "Put every item in a single create_checkout call."
)
_NOT_ALONE_MESSAGE = (
    "create_checkout must be the only tool call in its step. Call it again on its own."
)
_STORE_ERROR_MESSAGE = (
    "Checkout could not be started because of a store error. Try again later."
)
_UNVERIFIED_MESSAGE = (
    "The payment could not be confirmed with the payment provider. "
    "The buyer may have been charged. Do not start a new checkout for this order; "
    "the store needs to confirm the payment."
)

# Statuses cancelled before the model hears the order is unpaid: the buyer can still
# pay a CREATED or INITIATED intent.
_OPEN_STATUSES = {
    PaymentIntentStatus.CREATED.value,
    PaymentIntentStatus.INITIATED.value,
}

# The only statuses reported to the model as unpaid. Any other status that isn't paid
# is reported as "unknown", so a status this module doesn't expect is never called
# unpaid. PAYMENT_DECLINED is final and nothing was charged; AgentCore can't cancel it.
_CLOSED_UNPAID = {
    PaymentIntentStatus.CANCELLED.value,
    PaymentIntentStatus.FAILED.value,
    PaymentIntentStatus.PAYMENT_DECLINED.value,
}

# PaymentManager wraps service errors in PaymentError; connection and credential errors
# reach the tools as BotoCoreError.
_SERVICE_ERRORS = (PaymentError, BotoCoreError)

_HELD_OR_CAPTURED = {
    PaymentIntentStatus.AUTHORIZED.value,
    PaymentIntentStatus.CAPTURED.value,
    PaymentIntentStatus.PARTIALLY_CAPTURED.value,
}


def _error_code(error: Exception) -> str:
    return getattr(error, "code", None) or type(error).__name__


def _derive_client_token(config: Any, *parts: str, user_id: str | None = None) -> str:
    """Hash parts into a 64-character idempotency token (the service allows 33-256).

    The token covers the buyer: ``user_id``, or the config's when it is ``None``.
    """
    buyer = user_id if user_id is not None else config.user_id
    material = json.dumps([config.payment_manager_arn, buyer or "", *parts])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _issuing_message(runtime: ToolRuntime) -> Any:
    """Find the AI message that issued this tool call, or None."""
    for message in reversed(runtime.state["messages"]):
        tool_calls = getattr(message, "tool_calls", None) or []
        if any(call.get("id") == runtime.tool_call_id for call in tool_calls):
            return message
    return None


def _refusal(runtime: ToolRuntime) -> str | None:
    """Return the error ``refuse_checkout_with_other_calls`` saved for this call."""
    refused = runtime.state.get(REFUSED_STATE_KEY)
    if not refused:
        return None
    message = _issuing_message(runtime)
    if refused.get("message_id") != getattr(message, "id", None):
        return None  # saved for an earlier message, which may reuse this call ID
    return refused["errors"].get(runtime.tool_call_id)


def _issuing_tool_calls(runtime: ToolRuntime) -> list[str]:
    """Return the names of the tool calls in the AI message that issued this call."""
    message = _issuing_message(runtime)
    if message is None:
        return []
    return [call.get("name") or "" for call in message.tool_calls]


def _tool_call_token(
    config: Any, runtime: ToolRuntime, step: str, user_id: str | None = None
) -> str:
    """Derive a stable idempotency token for one step of one tool call.

    The tool can run again for the same tool call, for example when a middleware
    pauses the run around it, when the call is retried, or in a run that 1.10.2 paused
    inside it, so AgentCore calls must reuse the token from the first execution. The
    token is derived from the thread, the AI message that issued the tool call, and
    the tool call ID, so it is identical on resume but differs across checkouts, even
    when a model reuses tool call IDs.

    Raises:
        ValueError: If the run has no thread_id, so it can't be paused and resumed.
    """
    thread_id = (runtime.config.get("configurable") or {}).get("thread_id")
    if not thread_id:
        msg = (
            "Checkout needs a checkpointer and a thread_id, because it pauses the run."
        )
        raise ValueError(msg)
    message = _issuing_message(runtime)
    anchor = getattr(message, "id", None) or ""
    return _derive_client_token(
        config,
        str(thread_id),
        anchor,
        runtime.tool_call_id or "",
        step,
        user_id=user_id,
    )


def _capture_token(
    config: Any, payment_intent: Mapping[str, Any], user_id: str | None = None
) -> str:
    """Derive the idempotency token for the next capture of an intent.

    Tied to the intent and the number of finished captures it lists, not to the tool
    call. A retry, including one while a capture is still pending, reuses the token, so
    the service returns the original capture instead of capturing again.
    """
    captures = payment_intent.get("captures") or []
    finished = [
        c for c in captures if c.get("status") != CaptureStatus.CAPTURE_PENDING.value
    ]
    return _derive_client_token(
        config,
        str(payment_intent.get("paymentIntentId")),
        "capture",
        str(len(finished)),
        user_id=user_id,
    )


def _is_valid_amount(value: Any) -> bool:
    """True if ``value`` is a positive decimal string the payments API accepts."""
    return (
        isinstance(value, str)
        and bool(_AMOUNT_PATTERN.fullmatch(value))
        and Decimal(value) > 0
    )


def _build_checkout_details(config: Any, items: list[CheckoutItem]) -> dict[str, Any]:
    """Price the cart with ``price_resolver`` and add the merchant details.

    Raises:
        ValueError: If the resolver rejects the cart; its message goes to the model.
        TypeError: If the resolver's result has no valid ``totalAmount`` (a merchant
            bug, logged and hidden from the model).
    """
    priced = config.price_resolver(items)
    total = priced.get("totalAmount") if isinstance(priced, dict) else None
    if (
        not isinstance(total, dict)
        or not _is_valid_amount(total.get("value"))
        or not total.get("currency")
    ):
        msg = (
            "price_resolver must return totalAmount as "
            "{'value': '<positive decimal>', 'currency'}"
        )
        raise TypeError(msg)

    merchant: dict[str, str] = {"name": config.merchant_name}
    if config.merchant_website:
        merchant["website"] = config.merchant_website
    return {**priced, "merchant": merchant}


def _summarize_payment_intent(intent: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the fields the model needs, under the service's names. No credentials."""
    summary = {
        key: intent.get(key)
        for key in (
            "paymentIntentId",
            "status",
            "buyerApprovalStatus",
            "captureStrategy",
        )
    }
    details = intent.get("checkoutDetails") or {}
    summary["totalAmount"] = details.get("totalAmount")
    if details.get("lineItems"):
        summary["lineItems"] = [
            {k: item.get(k) for k in ("sku", "quantity", "amount")}
            for item in details["lineItems"]
        ]
    for key in ("authorizedAmount", "capturedAmount"):
        if intent.get(key):
            summary[key] = intent[key]
    if intent.get("captures"):
        summary["captures"] = [
            {k: c.get(k) for k in ("captureId", "captureAmount", "status")}
            for c in intent["captures"]
        ]
    return summary


def _is_paid(intent: Mapping[str, Any], default_strategy: str) -> bool:
    """True if the intent's status means the checkout succeeded for its strategy.

    INSTANT must be CAPTURED. FUTURE succeeds once funds are held (AUTHORIZED) or
    captured.
    """
    status = intent.get("status")
    strategy = intent.get("captureStrategy") or default_strategy
    if strategy == CaptureStrategy.INSTANT.value:
        return status == PaymentIntentStatus.CAPTURED.value
    return status in _HELD_OR_CAPTURED


def _resume_outcome(decision: Any) -> str:
    """Normalize the value the app resumed the run with into a known outcome."""
    value = decision.get("status") if isinstance(decision, dict) else decision
    outcome = str(value).strip().lower() if value is not None else ""
    return outcome if outcome in _RESUME_OUTCOMES else "not_completed"


def _resumed_payment_intent_id(decision: Any) -> str | None:
    """Return the payment intent the app's result is for, or None if it didn't say."""
    if not isinstance(decision, dict) or decision.get("payment_intent_id") is None:
        return None
    return str(decision["payment_intent_id"]).strip() or None


def lift_paid_hold(state: Mapping[str, Any]) -> dict[str, Any] | None:
    """Allow checkouts again at the start of a run, after one was paid in the last run.

    Called from the middleware's ``before_agent`` hook, which runs when the agent is
    invoked with new input, not when a paused run resumes.
    """
    return {PAID_IN_RUN_STATE_KEY: False} if state.get(PAID_IN_RUN_STATE_KEY) else None


def refuse_checkout_with_other_calls(
    state: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Refuse ``create_checkout`` calls that share the model's message with other calls.

    Called from the middleware's ``after_model`` hook, before any tool runs. Another
    tool in the same step could pause the run before the checkout is saved, or end it
    before the run pauses for the buyer, so the payment intent would be lost or never
    shown to the buyer.

    The refusal is saved in state, and ``create_checkout`` returns it when it runs. It
    isn't added as a tool message here: a middleware whose ``after_model`` runs after
    this one, such as ``HumanInTheLoopMiddleware`` or ``ToolCallLimitMiddleware``
    listed before it, can answer the call itself, and model providers refuse two
    results for one tool call. The agent doesn't run a call that already has a
    result, so the refusal only reaches the model when nothing else answered.

    The tool doesn't refuse a checkout next to other calls on its own, so a run that
    langchain-aws 1.10.2 paused inside ``create_checkout`` can still resume: that
    version allowed other calls in the same message, and the tool then runs again and
    reuses the payment intent it created.

    Returns:
        ``None`` if there is nothing to refuse; otherwise the state update with the
        refused calls. They apply only to the message they were saved for, so a later
        message that reuses a call ID isn't refused.
    """
    messages = list(state.get("messages") or [])
    last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    tool_calls = last_ai.tool_calls if last_ai is not None else []
    checkouts = [call for call in tool_calls if call.get("name") == "create_checkout"]
    if last_ai is not None and checkouts and len(tool_calls) > 1:
        error = _ONE_CHECKOUT_MESSAGE if len(checkouts) > 1 else _NOT_ALONE_MESSAGE
        errors = {call["id"]: error for call in checkouts}
        return {REFUSED_STATE_KEY: {"message_id": last_ai.id, "errors": errors}}
    return None


def resolve_user_id(config: Any, context: Any) -> str | None:
    """Return the buyer's ``user_id`` for a run.

    Args:
        config: The checkout configuration.
        context: The run's context, passed to ``user_id_resolver`` when one is set.

    Returns:
        What ``user_id_resolver`` returns for ``context``, or the config's ``user_id``.

    Raises:
        ValueError: If ``user_id_resolver`` returns anything but a non-empty string.
    """
    resolver = getattr(config, "user_id_resolver", None)
    if resolver is None:
        return config.user_id
    user_id = resolver(context)
    if not isinstance(user_id, str) or not user_id.strip():
        msg = "user_id_resolver must return a non-empty string"
        raise ValueError(msg)
    return user_id


def _read_for_model(
    middleware: Any, payment_intent_id: str, user_id: str | None
) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    """Read the intent for an ID the model supplied.

    Returns:
        ``(intent, None)``, or ``(None, error)`` with an error message for the model.
    """
    if not _PAYMENT_INTENT_ID_PATTERN.fullmatch(payment_intent_id or ""):
        return None, {"error": _INVALID_ID_MESSAGE}
    try:
        intent = middleware.payment_manager.get_payment_intent(
            payment_intent_id=payment_intent_id, user_id=user_id
        )
    except _SERVICE_ERRORS as e:
        if _error_code(e) == "ResourceNotFoundException":
            return None, {"error": _NOT_FOUND_MESSAGE}
        logger.warning("Could not read the payment intent (%s): %s", _error_code(e), e)
        return None, {"error": _READ_FAILED_MESSAGE}
    return dict(intent), None


def _unknown(
    payment_intent_id: str, intent: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    summary = (
        _summarize_payment_intent(intent)
        if intent
        else {"paymentIntentId": payment_intent_id}
    )
    return {"outcome": "unknown", **summary, "error": _UNVERIFIED_MESSAGE}


def _not_completed(outcome: str, intent: Mapping[str, Any]) -> dict[str, Any]:
    summary = _summarize_payment_intent(intent)
    status = summary.get("status")
    if outcome == "failed":
        message = f"The payment was not completed (status {status})."
    else:
        message = f"The buyer did not complete checkout (payment status {status})."
    return {"outcome": outcome, **summary, "error": message}


def _settle(
    middleware: Any, payment_intent_id: str, outcome: str, user_id: str | None
) -> dict[str, Any]:
    """Report how a checkout ended, from AgentCore's record, not the page's report.

    A paid intent is completed. When the page says the buyer paid, an intent that
    still reads INITIATED is unknown: AgentCore records a Stripe payment only when
    the backend's authorization succeeds. An open intent is cancelled, so it can't
    be paid after the model is told it wasn't; if AgentCore refuses, the buyer has
    paid or is paying, so it is unknown. Only CANCELLED, FAILED and PAYMENT_DECLINED
    intents are reported as unpaid.
    """
    config = middleware.config
    try:
        intent, _ = _read_for_model(middleware, payment_intent_id, user_id)
    except Exception:
        # An error the payments client doesn't wrap. Reporting unknown keeps the
        # run from failing after the buyer may have paid.
        logger.exception("Could not read payment intent %s", payment_intent_id)
        intent = None
    if intent is None:
        return _unknown(payment_intent_id)
    if _is_paid(intent, config.capture_strategy):
        return {"outcome": "completed", **_summarize_payment_intent(intent)}
    status = intent.get("status")
    if outcome == "completed":
        if status == PaymentIntentStatus.INITIATED.value:
            return _unknown(payment_intent_id, intent)
        outcome = "failed"
    if status in _CLOSED_UNPAID:
        return _not_completed(outcome, intent)
    if status not in _OPEN_STATUSES:
        return _unknown(payment_intent_id, intent)
    try:
        cancelled = middleware.payment_manager.cancel_payment_intent(
            payment_intent_id=payment_intent_id,
            user_id=user_id,
            client_token=_derive_client_token(
                config, payment_intent_id, "cancel", user_id=user_id
            ),
        )
    except Exception as e:
        logger.warning(
            "Could not cancel the payment intent (%s): %s", _error_code(e), e
        )
        return _unknown(payment_intent_id, intent)
    return _not_completed(outcome, cancelled)


def make_create_checkout_tool(middleware: Any) -> BaseTool:
    """Create the create_checkout tool, which starts a checkout for the buyer to pay.

    The tool creates the payment intent and records the checkout in state. The run then
    pauses in ``wait_for_buyer``, once that record is saved.
    """
    config = middleware.config
    manager = middleware.payment_manager

    @task
    def start_checkout(
        items: list[dict[str, Any]], client_token: str, user_id: str | None
    ) -> dict[str, Any]:
        """Price the cart and create the payment intent, exactly once per checkout.

        Running this step as a task makes it durable: if the tool runs again, its saved
        result is reused, so the cart is not priced again and no second payment intent
        is created.
        """
        try:
            checkout_details = _build_checkout_details(
                config, [CheckoutItem(**item) for item in items]
            )
        except ValueError as e:  # the merchant rejects the cart (unknown SKU, ...)
            return {"error": f"Could not price the cart: {e}"}
        except Exception:
            logger.exception("price_resolver failed")
            return {
                "error": "Could not price the cart because of a store error. "
                "Try again later."
            }
        try:
            intent = manager.create_payment_intent(
                payment_connector_id=config.payment_connector_id,
                checkout_details=checkout_details,
                capture_strategy=config.capture_strategy,
                user_id=user_id,
                client_token=client_token,
            )
        except _SERVICE_ERRORS as e:
            logger.warning(
                "Could not create the payment intent (%s): %s", _error_code(e), e
            )
            return {
                "outcome": "failed",
                "error": "Checkout could not be started because of a payment service "
                "error. Nothing was charged.",
            }
        return {
            "payment_intent_id": intent["paymentIntentId"],
            "checkout_details": checkout_details,
        }

    @task
    def recheck_unconfirmed(
        checkouts: dict[str, str], user_id: str | None
    ) -> dict[str, Any]:
        """Settle earlier checkouts in the thread that ended unknown or never ended.

        A buyer who hears that a payment is unconfirmed may ask to try again. Starting
        a second checkout then could charge them twice, so each unknown checkout is
        read again first, and cancelled if it is still open and unpaid. One the page
        reported as paid isn't cancelled while it reads INITIATED: until the backend
        authorizes it, a paid intent reads the same as an unpaid one. A checkout still
        recorded as waiting for the buyer is read and cancelled like an unknown one.
        Running as a task means a repeated run of the tool reuses this result.

        Returns:
            ``checkouts`` with updated outcomes; ``stop``: a result for the model that
            stops the new checkout, or ``None`` to go on; and ``paid``: whether an
            earlier checkout turned out to be paid.
        """
        checkouts = dict(checkouts)
        for payment_intent_id, recorded in list(checkouts.items()):
            if recorded not in {"unknown", _UNKNOWN_AFTER_PAYMENT, _AWAITING_PAYMENT}:
                continue
            # Settling as paid doesn't cancel an INITIATED intent.
            reported = (
                "completed" if recorded == _UNKNOWN_AFTER_PAYMENT else "cancelled"
            )
            earlier = _settle(middleware, payment_intent_id, reported, user_id)
            checkouts[payment_intent_id] = _recorded_outcome(
                earlier["outcome"], reported
            )
            summary = {k: v for k, v in earlier.items() if k != "error"}
            if earlier["outcome"] == "completed":
                stop = {"error": _EARLIER_PAID_MESSAGE, "earlierCheckout": summary}
                return {"checkouts": checkouts, "stop": stop, "paid": True}
            if earlier["outcome"] == "unknown":
                stop = {
                    "error": _EARLIER_UNCONFIRMED_MESSAGE,
                    "earlierCheckout": summary,
                }
                return {"checkouts": checkouts, "stop": stop, "paid": False}
        return {"checkouts": checkouts, "stop": None, "paid": False}

    def reply(
        runtime: ToolRuntime,
        result: dict[str, Any],
        checkouts: dict[str, str],
        *,
        paid: bool = False,
    ) -> Command:
        """Return the result to the model and record checkout outcomes in state.

        When ``paid``, a checkout was paid in this run, so ``create_checkout`` refuses
        another one until the agent is invoked again with new input.
        """
        message = ToolMessage(
            content=json.dumps(result, ensure_ascii=False),
            name="create_checkout",
            tool_call_id=runtime.tool_call_id,
        )
        update: dict[str, Any] = {CHECKOUTS_STATE_KEY: checkouts, "messages": [message]}
        if paid:
            update[PAID_IN_RUN_STATE_KEY] = True
        return Command(update=update)

    @tool
    def create_checkout(
        items: list[CheckoutItem], runtime: ToolRuntime
    ) -> dict[str, Any] | Command:
        """Check out the cart; the buyer then approves and pays in their browser.

        Give SKUs and quantities only; prices come from the store's catalog. Put every
        item in one call, with no other tool calls in the same step: only one checkout
        can run at a time. The conversation pauses while the buyer reviews the order
        and pays, then this returns the outcome.

        Args:
            items: Cart lines, each with a catalog sku and a quantity.

        Returns:
            The outcome ("completed", "cancelled", "failed", "unknown", ...) with
            paymentIntentId, status and amounts. Only "completed" means the buyer paid.
            "unknown" means the buyer may have been charged: don't start another
            checkout. While a checkout is unknown, this refuses to start a new one.
            After a checkout is paid, this refuses another until the buyer asks again.
        """
        if refused := _refusal(runtime):
            return {"error": refused}
        if not items:
            return {
                "error": "The cart is empty. Add at least one item before checking out."
            }
        # refuse_checkout_with_other_calls refuses these too. This check applies when
        # that hook didn't run, such as in a run that 1.10.2 paused here, which also
        # refused two checkouts here.
        if _issuing_tool_calls(runtime).count("create_checkout") > 1:
            return {"error": _ONE_CHECKOUT_MESSAGE}
        # A checkout was paid in this run. Another one now would be for an order the
        # buyer didn't ask for, which they could also pay.
        if runtime.state.get(PAID_IN_RUN_STATE_KEY):
            return {"error": _PAID_HOLD_MESSAGE}
        try:
            user_id = resolve_user_id(config, runtime.context)
        except Exception:
            logger.exception("user_id_resolver failed")
            return {"error": _STORE_ERROR_MESSAGE}

        rechecked = recheck_unconfirmed(
            dict(runtime.state.get(CHECKOUTS_STATE_KEY) or {}), user_id
        ).result()
        checkouts: dict[str, str] = rechecked["checkouts"]
        if rechecked["stop"] is not None:
            return reply(
                runtime, rechecked["stop"], checkouts, paid=bool(rechecked.get("paid"))
            )

        try:
            create_token = _tool_call_token(config, runtime, "create", user_id)
        except ValueError as e:
            return reply(runtime, {"error": str(e)}, checkouts)

        started = start_checkout(
            [item.model_dump() for item in items], create_token, user_id
        ).result()
        if "payment_intent_id" not in started:
            # The cart couldn't be priced, or the intent couldn't be created.
            return reply(runtime, started, checkouts)
        payment_intent_id = started["payment_intent_id"]
        checkout_details = started["checkout_details"]

        # Record the checkout now, and pause in wait_for_buyer once this update is
        # saved. Pausing here instead would save nothing until the run resumed: a new
        # message sent meanwhile would leave this payment intent untracked and open.
        # Only the intent ID and cart summary go into the pause; the backend fetches
        # the approval URL and payment data itself, and authorizes the payment before
        # it resumes the run. The model never sees this tool message: wait_for_buyer
        # replaces it with the outcome before the model runs again.
        checkouts[payment_intent_id] = _AWAITING_PAYMENT
        message_id = f"{CHECKOUT_INTERRUPT_TYPE}-{payment_intent_id}"
        pending = {
            "payment_intent_id": payment_intent_id,
            "tool_call_id": runtime.tool_call_id,
            "args": {"items": [item.model_dump() for item in items]},
            "message_id": message_id,
            "user_id": user_id,
            "request": {
                "type": CHECKOUT_INTERRUPT_TYPE,
                "payment_intent_id": payment_intent_id,
                "capture_strategy": config.capture_strategy,
                "total_amount": checkout_details["totalAmount"],
                "line_items": checkout_details.get("lineItems", []),
                "merchant": checkout_details["merchant"],
            },
        }
        waiting = ToolMessage(
            content=json.dumps(
                {"outcome": _AWAITING_PAYMENT, "paymentIntentId": payment_intent_id}
            ),
            name="create_checkout",
            tool_call_id=runtime.tool_call_id,
            id=message_id,
        )
        return Command(
            update={
                CHECKOUTS_STATE_KEY: checkouts,
                PENDING_STATE_KEY: pending,
                "messages": [waiting],
            }
        )

    return create_checkout


def finish_checkout(
    middleware: Any,
    pending: Mapping[str, Any],
    decision: Any,
    *,
    messages: Sequence[Any],
) -> dict[str, Any]:
    """Apply the backend's result to the waiting checkout.

    Args:
        middleware: The checkout middleware.
        pending: The waiting checkout, as ``create_checkout`` stored it.
        decision: The value the run was resumed with. It names this checkout's
            payment intent or none: ``wait_for_buyer`` pauses again on a result
            for another one.
        messages: The thread's messages when the run resumed.

    Returns:
        The state update: the checkout's outcome, the tool message with the result for
        the model (replacing the waiting one), and the cleared waiting checkout.
    """
    payment_intent_id = pending["payment_intent_id"]
    reported = _resume_outcome(decision)
    if _resumed_payment_intent_id(decision) is None:
        # The result doesn't say which checkout it is for: it may be from a page left
        # open after its own checkout ended. Applying it could report the wrong
        # payment, so nothing is settled or cancelled. The checkout is recorded as
        # unconfirmed, so the next checkout reads it again before it starts. A
        # reported payment holds back another checkout in this run, and is recorded
        # so that the next checkout doesn't cancel this one while it reads
        # INITIATED, as a paid but unrecorded payment intent does.
        logger.warning(
            "Resumed without a payment_intent_id while payment intent %s was "
            "paused; not applying the result. Resume with "
            '{"status": ..., "payment_intent_id": ...}.',
            payment_intent_id,
        )
        result = _unknown(payment_intent_id)
        recorded = _recorded_outcome("unknown", reported)
        paid = reported == "completed"
    else:
        result = _settle(
            middleware, payment_intent_id, reported, pending.get("user_id")
        )
        recorded = _recorded_outcome(result["outcome"], reported)
        paid = result["outcome"] == "completed"
    message = ToolMessage(
        content=json.dumps(result, ensure_ascii=False),
        name="create_checkout",
        tool_call_id=pending["tool_call_id"],
        id=pending["message_id"],
    )
    update: dict[str, Any] = {
        CHECKOUTS_STATE_KEY: {payment_intent_id: recorded},
        PENDING_STATE_KEY: None,
        "messages": [*_restored_call(pending, messages), message],
    }
    if paid:
        update[PAID_IN_RUN_STATE_KEY] = True
    return update


def _restored_call(
    pending: Mapping[str, Any], messages: Sequence[Any]
) -> list[AIMessage]:
    """Return the ``create_checkout`` call to add back if the messages lost it.

    While the run is paused, a middleware that rewrites history before the model,
    such as ``SummarizationMiddleware`` listed before this one, can replace the call
    and its waiting tool message. The outcome then needs its call again: model
    providers refuse a tool result without the call it answers.
    """
    call_id = pending["tool_call_id"]
    if any(
        isinstance(message, AIMessage)
        and any(call.get("id") == call_id for call in message.tool_calls)
        for message in messages
    ):
        return []
    payment_intent_id = pending["payment_intent_id"]
    return [
        AIMessage(
            content="",
            id=f"{CHECKOUT_INTERRUPT_TYPE}-call-{payment_intent_id}",
            tool_calls=[
                {
                    "name": "create_checkout",
                    "args": pending.get("args") or {},
                    "id": call_id,
                    "type": "tool_call",
                }
            ],
        )
    ]


def _wait_for_result(pending: Mapping[str, Any]) -> Any:
    """Pause until the run resumes with a result for this checkout, or with no ID.

    A result that names another payment intent, for example a repeated delivery for a
    checkout that already ended, is ignored and the run pauses again, so this
    checkout's own result still applies when it arrives.
    """
    payment_intent_id = pending["payment_intent_id"]
    while True:
        decision = interrupt(pending["request"])
        resumed_for = _resumed_payment_intent_id(decision)
        if resumed_for is None or resumed_for == payment_intent_id:
            return decision
        logger.warning(
            "Resumed with a result for payment intent %s while payment intent %s "
            "was paused; ignoring it and pausing again",
            resumed_for,
            payment_intent_id,
        )


def wait_for_buyer(middleware: Any, state: Mapping[str, Any]) -> dict[str, Any] | None:
    """Pause the run while the buyer pays for the checkout ``create_checkout`` started.

    Called from the middleware's ``before_model`` hook, which runs after the tool's
    state update is saved. If the agent is invoked with new input instead of
    ``Command(resume=...)``, this runs again before the model and pauses on the same
    checkout, so the model can't start a second checkout while one is waiting. Also
    called from ``after_agent``, in case another middleware ends the run before the
    model runs again, for example when a model call limit is reached.

    Returns:
        ``None`` when no checkout is waiting; otherwise the state update from
        ``finish_checkout``.
    """
    pending = state.get(PENDING_STATE_KEY)
    if not pending:
        return None
    decision = _wait_for_result(pending)
    messages = list(state.get("messages") or [])
    return finish_checkout(middleware, pending, decision, messages=messages)


async def await_buyer(
    middleware: Any, state: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Async ``wait_for_buyer``; reads and cancels in a worker thread."""
    pending = state.get(PENDING_STATE_KEY)
    if not pending:
        return None
    decision = _wait_for_result(pending)
    messages = list(state.get("messages") or [])
    return await asyncio.to_thread(
        finish_checkout, middleware, pending, decision, messages=messages
    )


def make_get_payment_intent_tool(middleware: Any) -> BaseTool:
    """Create the get_payment_intent tool."""

    @tool
    def get_payment_intent(
        payment_intent_id: str, runtime: ToolRuntime
    ) -> dict[str, Any]:
        """Look up the current status, amounts and captures of a payment.

        Args:
            payment_intent_id: A payment_intent_id that create_checkout returned in
                this conversation.

        Returns:
            The payment's status and amounts, or an error message.
        """
        # Only payments started in this thread, so a payment ID from elsewhere (for
        # example, injected into the conversation) never reveals another order.
        checkouts = runtime.state.get(CHECKOUTS_STATE_KEY) or {}
        if (
            _PAYMENT_INTENT_ID_PATTERN.fullmatch(payment_intent_id or "")
            and payment_intent_id not in checkouts
        ):
            return {"error": _OTHER_THREAD_MESSAGE}
        try:
            user_id = resolve_user_id(middleware.config, runtime.context)
        except Exception:
            logger.exception("user_id_resolver failed")
            return {"error": _READ_FAILED_MESSAGE}
        intent, error = _read_for_model(middleware, payment_intent_id, user_id)
        if intent is None:
            return error or {"error": _READ_FAILED_MESSAGE}
        return _summarize_payment_intent(intent)

    return get_payment_intent
