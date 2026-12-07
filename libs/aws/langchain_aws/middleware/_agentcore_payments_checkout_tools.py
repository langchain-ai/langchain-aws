"""Tools registered by ``AgentCorePaymentsCheckoutMiddleware``.

Every tool returns a dict for the model. None of them returns the Buyer Approval URL or
the payment provider's browser data: those reach the buyer's browser through the
merchant's backend, never through the agent. Results use the service's field names.

``create_checkout`` also records each checkout's outcome in the agent's state, so the
tools can refuse a second checkout while an earlier one is unconfirmed or in the run
an earlier one was paid, and only read payments started in the same conversation.

Service errors are never returned to the model; the model gets fixed messages.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Mapping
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
from langchain_core.messages import ToolMessage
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


def _merge_checkouts(
    current: dict[str, str] | None, update: dict[str, str] | None
) -> dict[str, str]:
    return {**(current or {}), **(update or {})}


# Stored in state for an unknown checkout whose page reported payment. Its intent may
# be paid but not recorded yet, so a later checkout reads it without cancelling it.
_UNKNOWN_AFTER_PAYMENT = "unknown_after_payment"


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
_UNVERIFIED_MESSAGE = (
    "The payment could not be confirmed with the payment provider. "
    "The buyer may have been charged. Do not start a new checkout for this order; "
    "the store needs to confirm the payment."
)

# Statuses cancelled before the model hears the order is unpaid. The buyer can still
# pay a CREATED or INITIATED intent, and a declined one is not final.
_OPEN_STATUSES = {
    PaymentIntentStatus.CREATED.value,
    PaymentIntentStatus.INITIATED.value,
    PaymentIntentStatus.PAYMENT_DECLINED.value,
}

# The only statuses reported to the model as unpaid. Any other status that isn't paid
# is reported as "unknown", so a status this module doesn't expect is never called
# unpaid.
_CLOSED_UNPAID = {
    PaymentIntentStatus.CANCELLED.value,
    PaymentIntentStatus.FAILED.value,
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


def _derive_client_token(config: Any, *parts: str) -> str:
    """Hash parts into a 64-character idempotency token (the service allows 33-256)."""
    material = json.dumps([config.payment_manager_arn, config.user_id or "", *parts])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _issuing_message(runtime: ToolRuntime) -> Any:
    """Find the AI message that issued this tool call, or None."""
    for message in reversed(runtime.state["messages"]):
        tool_calls = getattr(message, "tool_calls", None) or []
        if any(call.get("id") == runtime.tool_call_id for call in tool_calls):
            return message
    return None


def _sibling_tool_calls(runtime: ToolRuntime, tool_name: str) -> int:
    """Count calls to ``tool_name`` in the AI message that issued this tool call."""
    message = _issuing_message(runtime)
    if message is None:
        return 1
    return sum(1 for call in message.tool_calls if call.get("name") == tool_name)


def _tool_call_token(config: Any, runtime: ToolRuntime, step: str) -> str:
    """Derive a stable idempotency token for one step of one tool call.

    A resumed run re-executes the tool from the top, so AgentCore calls must reuse the
    token from the first execution. The token is derived from the thread, the AI
    message that issued the tool call, and the tool call ID, so it is identical on
    resume but differs across checkouts, even when a model reuses tool call IDs.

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
        config, str(thread_id), anchor, runtime.tool_call_id or "", step
    )


def _capture_token(config: Any, payment_intent: Mapping[str, Any]) -> str:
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


def _read_for_model(
    middleware: Any, payment_intent_id: str
) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    """Read the intent for an ID the model supplied.

    Returns:
        ``(intent, None)``, or ``(None, error)`` with an error message for the model.
    """
    if not _PAYMENT_INTENT_ID_PATTERN.fullmatch(payment_intent_id or ""):
        return None, {"error": _INVALID_ID_MESSAGE}
    try:
        intent = middleware.payment_manager.get_payment_intent(
            payment_intent_id=payment_intent_id, user_id=middleware.config.user_id
        )
    except _SERVICE_ERRORS as e:
        if _error_code(e) == "ResourceNotFoundException":
            return None, {"error": _NOT_FOUND_MESSAGE}
        logger.warning("Could not read the payment intent (%s): %s", _error_code(e), e)
        return None, {"error": _READ_FAILED_MESSAGE}
    return dict(intent), None


def make_create_checkout_tool(middleware: Any) -> BaseTool:
    """Create the create_checkout tool, which pauses the run while the buyer pays."""
    config = middleware.config
    manager = middleware.payment_manager

    @task
    def start_checkout(
        items: list[dict[str, Any]], client_token: str
    ) -> dict[str, Any]:
        """Price the cart and create the payment intent, exactly once per checkout.

        LangGraph re-executes a tool from the top when a paused run resumes. Running
        this step as a task makes it durable: on resume its saved result is reused, so
        the cart is not priced again and no second payment intent is created.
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
                user_id=config.user_id,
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

    def unknown(
        payment_intent_id: str, intent: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        summary = (
            _summarize_payment_intent(intent)
            if intent
            else {"paymentIntentId": payment_intent_id}
        )
        return {"outcome": "unknown", **summary, "error": _UNVERIFIED_MESSAGE}

    def not_completed(outcome: str, intent: Mapping[str, Any]) -> dict[str, Any]:
        summary = _summarize_payment_intent(intent)
        status = summary.get("status")
        if outcome == "failed":
            message = f"The payment was not completed (status {status})."
        else:
            message = f"The buyer did not complete checkout (payment status {status})."
        return {"outcome": outcome, **summary, "error": message}

    def settle(payment_intent_id: str, outcome: str) -> dict[str, Any]:
        """Report how a checkout ended, from AgentCore's record, not the page's report.

        A paid intent is completed. When the page says the buyer paid, an intent that
        still reads INITIATED is unknown: AgentCore records a Stripe payment only when
        the backend's authorization succeeds. An open intent is cancelled, so it can't
        be paid after the model is told it wasn't; if AgentCore refuses, the buyer has
        paid or is paying, so it is unknown. Only CANCELLED and FAILED intents are
        reported as unpaid.
        """
        try:
            intent, _ = _read_for_model(middleware, payment_intent_id)
        except Exception:
            # An error the payments client doesn't wrap. Reporting unknown keeps the
            # run from failing after the buyer may have paid.
            logger.exception("Could not read payment intent %s", payment_intent_id)
            intent = None
        if intent is None:
            return unknown(payment_intent_id)
        if _is_paid(intent, config.capture_strategy):
            return {"outcome": "completed", **_summarize_payment_intent(intent)}
        status = intent.get("status")
        if outcome == "completed":
            if status == PaymentIntentStatus.INITIATED.value:
                return unknown(payment_intent_id, intent)
            outcome = "failed"
        if status in _CLOSED_UNPAID:
            return not_completed(outcome, intent)
        if status not in _OPEN_STATUSES:
            return unknown(payment_intent_id, intent)
        try:
            cancelled = manager.cancel_payment_intent(
                payment_intent_id=payment_intent_id,
                user_id=config.user_id,
                client_token=_derive_client_token(config, payment_intent_id, "cancel"),
            )
        except Exception as e:
            logger.warning(
                "Could not cancel the payment intent (%s): %s", _error_code(e), e
            )
            return unknown(payment_intent_id, intent)
        return not_completed(outcome, cancelled)

    @task
    def recheck_unconfirmed(checkouts: dict[str, str]) -> dict[str, Any]:
        """Settle earlier checkouts in the thread that ended unknown.

        A buyer who hears that a payment is unconfirmed may ask to try again. Starting
        a second checkout then could charge them twice, so each unknown checkout is
        read again first, and cancelled if it is still open and unpaid. One the page
        reported as paid is never cancelled: until the backend authorizes it, a paid
        intent reads the same as an unpaid one. Running as a task means a resumed run
        reuses this result: reading the earlier payments again could fail and drop the
        outcome of the checkout that was started.

        Returns:
            ``checkouts`` with updated outcomes; ``stop``: a result for the model that
            stops the new checkout, or ``None`` to go on; and ``paid``: whether an
            earlier checkout turned out to be paid.
        """
        checkouts = dict(checkouts)
        for payment_intent_id, recorded in list(checkouts.items()):
            if recorded not in {"unknown", _UNKNOWN_AFTER_PAYMENT}:
                continue
            # Settling as paid reads the intent without cancelling it.
            reported = (
                "completed" if recorded == _UNKNOWN_AFTER_PAYMENT else "cancelled"
            )
            earlier = settle(payment_intent_id, reported)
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
        item in one call: only one checkout can run at a time. The conversation pauses
        while the buyer reviews the order and pays, then this returns the outcome.

        Args:
            items: Cart lines, each with a catalog sku and a quantity.

        Returns:
            The outcome ("completed", "cancelled", "failed", "unknown", ...) with
            paymentIntentId, status and amounts. Only "completed" means the buyer paid.
            "unknown" means the buyer may have been charged: don't start another
            checkout. While a checkout is unknown, this refuses to start a new one.
            After a checkout is paid, this refuses another until the buyer asks again.
        """
        if not items:
            return {
                "error": "The cart is empty. Add at least one item before checking out."
            }
        if _sibling_tool_calls(runtime, "create_checkout") > 1:
            return {
                "error": "Only one checkout can run at a time. "
                "Put every item in a single create_checkout call."
            }
        # A checkout was paid in this run. Another one now would be for an order the
        # buyer didn't ask for, which they could also pay.
        if runtime.state.get(PAID_IN_RUN_STATE_KEY):
            return {"error": _PAID_HOLD_MESSAGE}

        rechecked = recheck_unconfirmed(
            dict(runtime.state.get(CHECKOUTS_STATE_KEY) or {})
        ).result()
        checkouts: dict[str, str] = rechecked["checkouts"]
        if rechecked["stop"] is not None:
            return reply(
                runtime, rechecked["stop"], checkouts, paid=bool(rechecked.get("paid"))
            )

        try:
            create_token = _tool_call_token(config, runtime, "create")
        except ValueError as e:
            return reply(runtime, {"error": str(e)}, checkouts)

        started = start_checkout(
            [item.model_dump() for item in items], create_token
        ).result()
        if "payment_intent_id" not in started:
            # The cart couldn't be priced, or the intent couldn't be created.
            return reply(runtime, started, checkouts)
        payment_intent_id = started["payment_intent_id"]
        checkout_details = started["checkout_details"]

        # Pause until the buyer finishes in the browser. Only the intent ID and cart
        # summary go into the interrupt; the backend fetches the approval URL and
        # payment data itself, and authorizes the payment before it resumes the run.
        decision = interrupt(
            {
                "type": CHECKOUT_INTERRUPT_TYPE,
                "payment_intent_id": payment_intent_id,
                "capture_strategy": config.capture_strategy,
                "total_amount": checkout_details["totalAmount"],
                "line_items": checkout_details.get("lineItems", []),
                "merchant": checkout_details["merchant"],
            }
        )

        reported = _resume_outcome(decision)
        resumed_for = _resumed_payment_intent_id(decision)
        if resumed_for is not None and resumed_for != payment_intent_id:
            # The result is for another checkout, for example one that was paused when
            # a new message started this one. Applying it here could report the wrong
            # payment, and the other ID can't be confirmed to be from this thread, so
            # nothing is settled or cancelled. This checkout is recorded as unconfirmed,
            # so the next checkout reads it again before it starts. A reported payment
            # for the other checkout still holds back another checkout in this run.
            logger.warning(
                "Resumed with a result for payment intent %s while payment intent %s "
                "was paused; not applying it",
                resumed_for,
                payment_intent_id,
            )
            checkouts[payment_intent_id] = "unknown"
            return reply(
                runtime,
                unknown(payment_intent_id),
                checkouts,
                paid=reported == "completed",
            )

        result = settle(payment_intent_id, reported)
        checkouts[payment_intent_id] = _recorded_outcome(result["outcome"], reported)
        return reply(runtime, result, checkouts, paid=result["outcome"] == "completed")

    return create_checkout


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
        intent, error = _read_for_model(middleware, payment_intent_id)
        if intent is None:
            return error or {"error": _READ_FAILED_MESSAGE}
        return _summarize_payment_intent(intent)

    return get_payment_intent
