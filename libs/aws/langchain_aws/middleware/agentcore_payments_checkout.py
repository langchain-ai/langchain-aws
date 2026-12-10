"""Card checkout for LangChain agents through Amazon Bedrock AgentCore Payments.

Requires the ``payments`` extra: ``pip install -U "langchain-aws[payments]"``.
"""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from langchain_core._api import deprecated
from langchain_core._api.beta_decorator import beta

try:
    from bedrock_agentcore.payments.constants import (
        BuyerApprovalStatus,
        CaptureStrategy,
        PaymentIntentStatus,
    )
    from bedrock_agentcore.payments.manager import PaymentError, PaymentManager
    from bedrock_agentcore.payments.types import (
        AuthorizePaymentIntentResult,
        BuyerApprovalUrlResult,
        CapturePaymentIntentResult,
        InitiatePaymentIntentResult,
    )
    from langchain.agents.middleware import AgentMiddleware

    from langchain_aws.middleware._agentcore_payments_checkout_tools import (
        CHECKOUT_INTERRUPT_TYPE,
        CheckoutItem,
        CheckoutState,
        _capture_token,
        _derive_client_token,
        await_buyer,
        lift_paid_hold,
        make_create_checkout_tool,
        make_get_payment_intent_tool,
        refuse_checkout_with_other_calls,
        wait_for_buyer,
    )
except ImportError as e:
    msg = (
        "AgentCore Payments checkout requires bedrock-agentcore>=1.30.0 and langchain. "
        'Install them with: pip install -U "langchain-aws[payments]"'
    )
    raise ImportError(msg) from e

if TYPE_CHECKING:
    import boto3

__all__ = [
    "CHECKOUT_INTERRUPT_TYPE",
    "AgentCorePaymentsCheckoutBackend",
    "AgentCorePaymentsCheckoutConfig",
    "AgentCorePaymentsCheckoutMiddleware",
    "BuyerApprovalNotConfirmedError",
    "CheckoutItem",
]

logger = logging.getLogger(__name__)

_SUPPORTED_CAPTURE_STRATEGIES = (
    CaptureStrategy.INSTANT.value,
    CaptureStrategy.FUTURE.value,
)


class BuyerApprovalNotConfirmedError(PaymentError):
    """Raised when the backend starts a payment the buyer has not approved.

    A subclass of ``PaymentError``, so code that handles AgentCore errors handles it
    too. Its ``code`` is ``"BuyerApprovalNotConfirmed"``.
    """


def _is_async_callable(func: Any) -> bool:
    """True if ``func`` is async, even through ``functools.partial`` or ``__call__``.

    ``callable()`` can't tell a sync callable from an async one, and an async resolver
    would return an unawaited coroutine instead of checkout details.
    """
    while isinstance(func, functools.partial):
        func = func.func
    return inspect.iscoroutinefunction(func) or inspect.iscoroutinefunction(
        getattr(func, "__call__", None)
    )


@dataclass(kw_only=True)
class AgentCorePaymentsCheckoutConfig:
    """Configuration for the checkout middleware and backend.

    Pass the same configuration to ``AgentCorePaymentsCheckoutMiddleware`` and
    ``AgentCorePaymentsCheckoutBackend``, so both use the same payment manager and
    buyer.

    Attributes:
        payment_manager_arn: ARN of the payment manager.
        payment_connector_id: ID of the Stripe payment connector to charge through.
        merchant_name: Merchant name shown to the buyer in the approval widget.
        price_resolver: Prices the cart. Takes the model's ``list[CheckoutItem]`` and
            returns checkout details with at least ``totalAmount``; the middleware sets
            ``merchant``. A line item's ``amount`` is the price of one unit, and
            ``totalAmount`` must equal the sum of amount x quantity, plus shipping and
            tax, minus discount. Raise ``ValueError`` to reject the cart, for example
            an unknown SKU or a quantity the store doesn't allow (the model sets
            quantities); its message goes to the model, and other errors get a
            generic message. This is the only source of amounts, and it runs once per
            checkout.
        merchant_website: Merchant website shown to the buyer.
        capture_strategy: ``"INSTANT"`` (capture when the payment is authorized) or
            ``"FUTURE"`` (authorize now; your backend captures later).
        user_id: Buyer identity for every run. With IAM (SigV4) auth, only the same
            ``user_id`` can read or act on a payment intent, so one of ``user_id`` and
            ``user_id_resolver`` is required. Not sent with bearer auth, where the
            service reads the buyer from the token.
        user_id_resolver: Returns the buyer's ``user_id`` for a run, so one agent can
            serve many buyers. Called with the run's context (the ``context`` passed to
            ``agent.invoke``); it must return a non-empty string. Mutually exclusive
            with ``user_id``. Return the same ``user_id`` for every run of a thread,
            and pass it to the backend's methods. Pass the same context when you
            resume with ``Command(resume=...)``: tools that run after the resume call
            the resolver again. Like ``user_id``, not sent with bearer auth: to serve
            many buyers with bearer auth, ``token_provider`` must return the current
            buyer's token.
        region: AWS Region of the payment manager.
        agent_name: Agent name sent with every call.
        bearer_token: Static JWT for CUSTOM_JWT auth. Mutually exclusive with
            ``token_provider``.
        token_provider: Callable returning a fresh JWT. Mutually exclusive with
            ``bearer_token``.
    """

    payment_manager_arn: str
    payment_connector_id: str
    merchant_name: str
    price_resolver: Callable[[list[CheckoutItem]], dict[str, Any]]
    merchant_website: str | None = None
    capture_strategy: str | CaptureStrategy = CaptureStrategy.INSTANT.value
    user_id: str | None = None
    user_id_resolver: Callable[[Any], str] | None = None
    region: str | None = None
    agent_name: str | None = None
    bearer_token: str | None = field(default=None, repr=False)
    token_provider: Callable[[], str] | None = None

    def __post_init__(self) -> None:
        """Validate the configuration."""
        if not self.payment_manager_arn or not self.payment_manager_arn.startswith(
            "arn:"
        ):
            msg = (
                f"payment_manager_arn must be an ARN, got {self.payment_manager_arn!r}"
            )
            raise ValueError(msg)
        if not self.payment_connector_id or not self.payment_connector_id.strip():
            msg = "payment_connector_id is required"
            raise ValueError(msg)
        if not self.merchant_name or not self.merchant_name.strip():
            msg = "merchant_name is required"
            raise ValueError(msg)
        if not callable(self.price_resolver):
            msg = "price_resolver must be callable"
            raise ValueError(msg)
        if _is_async_callable(self.price_resolver):
            msg = "price_resolver must be synchronous"
            raise TypeError(msg)

        if isinstance(self.capture_strategy, CaptureStrategy):
            self.capture_strategy = self.capture_strategy.value
        if self.capture_strategy not in _SUPPORTED_CAPTURE_STRATEGIES:
            msg = (
                f"capture_strategy must be one of {_SUPPORTED_CAPTURE_STRATEGIES}, "
                f"got {self.capture_strategy!r}"
            )
            raise ValueError(msg)

        if self.bearer_token is not None and self.token_provider is not None:
            msg = "bearer_token and token_provider are mutually exclusive"
            raise ValueError(msg)
        if self.token_provider is not None and not callable(self.token_provider):
            msg = "token_provider must be callable"
            raise ValueError(msg)
        if self.user_id_resolver is not None:
            if self.user_id is not None:
                msg = "user_id and user_id_resolver are mutually exclusive"
                raise ValueError(msg)
            if not callable(self.user_id_resolver):
                msg = "user_id_resolver must be callable"
                raise ValueError(msg)
            if _is_async_callable(self.user_id_resolver):
                msg = "user_id_resolver must be synchronous"
                raise TypeError(msg)
        if (
            not self.user_id
            and self.user_id_resolver is None
            and self.bearer_token is None
            and self.token_provider is None
        ):
            msg = (
                "user_id is required for SigV4 auth "
                "(when bearer_token/token_provider not set); "
                "or set user_id_resolver"
            )
            raise ValueError(msg)
        if self.user_id and not self.user_id.strip():
            msg = "user_id cannot be whitespace-only"
            raise ValueError(msg)


def _user_id_for_call(
    config: AgentCorePaymentsCheckoutConfig, user_id: str | None
) -> str | None:
    """Return the buyer for a direct call: ``user_id``, or the config's.

    Raises:
        ValueError: If ``user_id`` is whitespace-only, or is missing when the config
            sets ``user_id_resolver`` and so has no fixed buyer.
    """
    if user_id is not None:
        if not user_id.strip():
            msg = "user_id cannot be whitespace-only"
            raise ValueError(msg)
        return user_id
    if config.user_id_resolver is not None:
        msg = (
            "Pass the buyer's user_id: the config sets user_id_resolver, so it has no "
            "fixed user_id"
        )
        raise ValueError(msg)
    return config.user_id


def _make_payment_manager(
    config: AgentCorePaymentsCheckoutConfig,
    boto3_session: boto3.Session | None,
    bearer_token: str | None = None,
    token_provider: Callable[[], str] | None = None,
) -> PaymentManager:
    if bearer_token is None and token_provider is None:
        bearer_token, token_provider = config.bearer_token, config.token_provider
    try:
        return PaymentManager(
            payment_manager_arn=config.payment_manager_arn,
            region_name=config.region,
            boto3_session=boto3_session,
            agent_name=config.agent_name,
            bearer_token=bearer_token,
            token_provider=token_provider,
            # Pass integration_source for telemetry attribution
            integration_source="langchain",
        )
    except Exception as e:
        msg = f"Failed to initialize PaymentManager: {e}"
        raise RuntimeError(msg) from e


@beta()
class AgentCorePaymentsCheckoutMiddleware(AgentMiddleware):
    """Middleware that lets a LangChain agent take card payments through AgentCore.

    !!! warning "Beta"
        This class is in beta. Its interface may change in a future release.

    Registers two tools: ``create_checkout`` and ``get_payment_intent``. The agent needs
    a checkpointer, because the run pauses while the buyer pays: ``create_checkout``
    records the checkout, then the run pauses before the next model call. While a
    checkout waits, new input to the thread pauses the run again on the same checkout
    and the model doesn't answer.

    Resume with ``Command(resume={"status": ..., "payment_intent_id": ...})``, where
    ``status`` is ``"completed"``, ``"cancelled"``, ``"rejected"``, ``"expired"`` or
    ``"failed"``; to drop the checkout, resume with ``"cancelled"``. A result for
    another payment intent is ignored and the run stays paused. A result without
    ``payment_intent_id`` isn't applied: the checkout ends ``"unknown"``, and the next
    checkout reads it again before it starts.

    List this middleware before middleware that can end the run early or raise, such
    as ``ModelCallLimitMiddleware``. Checkouts are recorded in the thread's state, so
    add the middleware to the agent that owns the thread; if that agent runs as a
    subagent, compile it with ``checkpointer=True`` so it keeps them between calls. A
    fork of the thread from before a checkout, for example to edit an earlier message,
    has no record of that checkout.

    The middleware creates, reads and cancels payment intents. Your backend creates
    buyer approval URLs and starts, authorizes and captures payments with
    ``AgentCorePaymentsCheckoutBackend``.

    Example:
        ```python
        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        from langchain_aws.middleware import (
            AgentCorePaymentsCheckoutConfig,
            AgentCorePaymentsCheckoutMiddleware,
        )

        config = AgentCorePaymentsCheckoutConfig(
            payment_manager_arn="arn:aws:bedrock-agentcore:us-east-1:123456789012:payment-manager/acme-a1b2c3d4e5",
            payment_connector_id="stripe-connector-9z8y7x6w5v",
            merchant_name="Acme Store",
            price_resolver=price_cart,
            user_id="buyer-123",
        )
        checkout = AgentCorePaymentsCheckoutMiddleware(config)
        agent = create_agent(
            model=..., middleware=[checkout], checkpointer=InMemorySaver()
        )
        ```
    """

    state_schema = CheckoutState  # type: ignore[assignment]

    def __init__(
        self,
        config: AgentCorePaymentsCheckoutConfig,
        boto3_session: boto3.Session | None = None,
    ) -> None:
        """Create the middleware and its ``PaymentManager``.

        Args:
            config: The checkout configuration.
            boto3_session: Session for the agent's AWS credentials. Defaults to the
                default credential chain.
        """
        super().__init__()
        self.config = config
        self.payment_manager = _make_payment_manager(config, boto3_session)
        self.tools = [
            make_create_checkout_tool(self),
            make_get_payment_intent_tool(self),
        ]

    def before_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Allow checkouts again in a new run, after one was paid in the last run."""
        return lift_paid_hold(state)

    async def abefore_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Allow checkouts again in a new run, after one was paid in the last run."""
        return lift_paid_hold(state)

    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Pause while the buyer pays for a checkout, then report how it ended."""
        return wait_for_buyer(self, state)

    async def abefore_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Pause while the buyer pays for a checkout, then report how it ended."""
        return await await_buyer(self, state)

    def after_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Refuse a checkout that shares the model's message with other tool calls."""
        return refuse_checkout_with_other_calls(state)

    async def aafter_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Refuse a checkout that shares the model's message with other tool calls."""
        return refuse_checkout_with_other_calls(state)

    def after_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Pause before the run ends if a checkout is still waiting for the buyer.

        Another middleware can end the run before the model runs again, for example
        when a model call limit is reached, so ``before_model`` doesn't pause. The
        model sees the outcome on the next run.
        """
        return wait_for_buyer(self, state)

    async def aafter_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        """Pause before the run ends if a checkout is still waiting for the buyer."""
        return await await_buyer(self, state)

    @deprecated(
        since="1.10.3",
        alternative="AgentCorePaymentsCheckoutBackend.create_buyer_approval_url",
        removal="2.0.0",
    )
    def create_buyer_approval_url(
        self,
        payment_intent_id: str,
        parent_origin: str,
        client_token: str | None = None,
        *,
        user_id: str | None = None,
    ) -> BuyerApprovalUrlResult:
        """Create a Buyer Approval URL with the agent's credentials.

        Use ``AgentCorePaymentsCheckoutBackend.create_buyer_approval_url`` instead, so
        the agent's role doesn't need ``CreateBuyerApprovalUrl``: whoever can create the
        URL can approve the payment intent without the buyer.

        Args:
            payment_intent_id: The ``payment_intent_id`` from the checkout interrupt.
            parent_origin: Origin of the checkout page that embeds the approval widget.
            client_token: Idempotency token. Each call returns a new URL unless you pass
                the same token.
            user_id: The buyer's ``user_id``. Required when the config sets
                ``user_id_resolver``; otherwise the config's.

        Returns:
            ``buyerApprovalUrl`` and ``expiresAt``.

        Raises:
            ValueError: If ``user_id`` is whitespace-only, or is missing when the
                config sets ``user_id_resolver``.
        """
        return self.payment_manager.create_buyer_approval_url(
            payment_intent_id=payment_intent_id,
            parent_origin=parent_origin,
            user_id=_user_id_for_call(self.config, user_id),
            client_token=client_token,
        )


@beta()
class AgentCorePaymentsCheckoutBackend:
    """Approve, start, authorize and capture checkout payments from your backend.

    !!! warning "Beta"
        This class is in beta. Its interface may change in a future release.

    Initiating, authorizing and capturing move money, and whoever can create a buyer
    approval URL can approve the payment without the buyer, so these calls are not
    tools. AgentCore does not restrict them to your backend; your credentials do, and
    only when the payment manager uses ``AWS_IAM`` authorization: give this class a
    ``boto3_session`` for a backend IAM role that the agent can't use. With
    ``CUSTOM_JWT`` authorization, AgentCore authorizes each call with the token, not
    with IAM policies, so any valid token, including the agent's, can call every
    operation. AgentCore reads the buyer from the token, so the backend's own
    ``bearer_token`` or ``token_provider`` (otherwise it uses the config's) must
    identify the same buyer; it doesn't give the backend separate permissions. Never
    expose its methods as tools, and never pass their results to the agent or log
    them.

    With ``user_id_resolver`` in the config, pass each call the buyer's ``user_id``.

    Example:
        ```python
        from langgraph.types import Command

        backend = AgentCorePaymentsCheckoutBackend(config, boto3_session=session)

        approval = backend.create_buyer_approval_url(
            payment_intent_id, parent_origin="https://shop.example.com"
        )  # send approval["buyerApprovalUrl"] only to the buyer's browser
        # ... the buyer approves in the browser ...
        payment = backend.initiate_payment_intent(payment_intent_id)
        browser_data = payment["partnerIntentData"]  # send only to the buyer's browser
        # ... the buyer pays in the browser ...
        backend.authorize_payment_intent(payment_intent_id)
        agent.invoke(
            Command(
                resume={"status": "completed", "payment_intent_id": payment_intent_id}
            ),
            thread,
        )
        ```
    """

    def __init__(
        self,
        config: AgentCorePaymentsCheckoutConfig,
        boto3_session: boto3.Session | None = None,
        *,
        bearer_token: str | None = None,
        token_provider: Callable[[], str] | None = None,
    ) -> None:
        """Create the backend's ``PaymentManager``.

        Args:
            config: The same configuration as the checkout middleware.
            boto3_session: Session for the backend's AWS credentials. Defaults to the
                default credential chain.
            bearer_token: The backend's static JWT, replacing the config's. Mutually
                exclusive with ``token_provider``.
            token_provider: Callable returning the backend's JWT, replacing the
                config's. Mutually exclusive with ``bearer_token``.
        """
        self.config = config
        own_token = bearer_token is not None or token_provider is not None
        config_token = (
            config.bearer_token is not None or config.token_provider is not None
        )
        # With a token in the config, the backend sends that token unless it gets its
        # own, even with its own boto3_session.
        if not own_token and (config_token or boto3_session is None):
            logger.warning(
                "AgentCorePaymentsCheckoutBackend has no credentials of its own: it "
                "uses the config's token or the default AWS credentials, which the "
                "agent may also use. With AWS_IAM auth, pass boto3_session for a "
                "backend role the agent can't use. With CUSTOM_JWT auth, any valid "
                "token, including the agent's, can call every operation; a "
                "bearer_token or token_provider for the backend must identify the "
                "same buyer."
            )
        self.payment_manager = _make_payment_manager(
            config, boto3_session, bearer_token, token_provider
        )

    def create_buyer_approval_url(
        self,
        payment_intent_id: str,
        parent_origin: str,
        client_token: str | None = None,
        *,
        user_id: str | None = None,
    ) -> BuyerApprovalUrlResult:
        """Create a Buyer Approval URL for a paused checkout.

        The URL is a bearer credential: whoever opens it can approve the payment intent.
        Pass it only to the Buyer Approval browser SDK on the page at
        ``parent_origin``; don't log or store it, and never give it to the agent.

        Args:
            payment_intent_id: The ``payment_intent_id`` from the checkout interrupt.
            parent_origin: Origin of the checkout page that embeds the approval widget.
            client_token: Idempotency token. Each call returns a new URL unless you pass
                the same token.
            user_id: The buyer's ``user_id``. Required when the config sets
                ``user_id_resolver``; otherwise the config's.

        Returns:
            ``buyerApprovalUrl`` and ``expiresAt``.

        Raises:
            ValueError: If ``user_id`` is whitespace-only, or is missing when the
                config sets ``user_id_resolver``.
        """
        return self.payment_manager.create_buyer_approval_url(
            payment_intent_id=payment_intent_id,
            parent_origin=parent_origin,
            user_id=_user_id_for_call(self.config, user_id),
            client_token=client_token,
        )

    def initiate_payment_intent(
        self,
        payment_intent_id: str,
        client_token: str | None = None,
        *,
        user_id: str | None = None,
    ) -> InitiatePaymentIntentResult:
        """Start the payment provider session after the buyer approves.

        Reads the payment intent first and refuses unless the buyer approved it, so a
        provider session never starts for an order the buyer didn't approve.

        Args:
            payment_intent_id: The ``payment_intent_id`` from the checkout interrupt.
            client_token: Idempotency token. By default it is derived from the payment
                intent, so a repeated call (for example, a page reload) returns the same
                provider session instead of starting a second one.
            user_id: The buyer's ``user_id``. Required when the config sets
                ``user_id_resolver``; otherwise the config's.

        Returns:
            ``partnerIntentData`` for the provider's browser widget (for Stripe,
            ``clientSecret`` and ``publishableKey``). Send it only to the buyer's
            browser.

        Raises:
            BuyerApprovalNotConfirmedError: If ``buyerApprovalStatus`` isn't
                ``BUYER_APPROVAL_CONFIRMED``.
            ValueError: If ``user_id`` is whitespace-only, or is missing when the
                config sets ``user_id_resolver``.
        """
        buyer = _user_id_for_call(self.config, user_id)
        intent = self.payment_manager.get_payment_intent(
            payment_intent_id=payment_intent_id, user_id=buyer
        )
        approval = intent.get("buyerApprovalStatus")
        if approval != BuyerApprovalStatus.BUYER_APPROVAL_CONFIRMED.value:
            msg = (
                f"The buyer has not approved payment intent {payment_intent_id} "
                f"(buyerApprovalStatus {approval}). Start the payment only after the "
                "buyer approval widget returns CONFIRMED."
            )
            raise BuyerApprovalNotConfirmedError(msg, code="BuyerApprovalNotConfirmed")
        return self.payment_manager.initiate_payment_intent(
            payment_intent_id=payment_intent_id,
            user_id=buyer,
            client_token=client_token
            or _derive_client_token(
                self.config, payment_intent_id, "initiate", user_id=buyer
            ),
        )

    def authorize_payment_intent(
        self,
        payment_intent_id: str,
        client_token: str | None = None,
        *,
        user_id: str | None = None,
    ) -> AuthorizePaymentIntentResult:
        """Record the buyer's payment; AgentCore verifies it with the provider.

        Call it after the buyer pays, before you resume the agent with ``"completed"``.
        With Stripe it does not charge the buyer again: Stripe charged them in the
        browser, and until this call succeeds the payment intent still reads
        ``INITIATED``. Also call it for a paid checkout whose agent was never resumed.

        Args:
            payment_intent_id: The ``payment_intent_id`` from the checkout interrupt.
            client_token: Idempotency token. By default it is derived from the payment
                intent, so a retry doesn't authorize twice.
            user_id: The buyer's ``user_id``. Required when the config sets
                ``user_id_resolver``; otherwise the config's.

        Returns:
            ``paymentIntent`` and, for an ``INSTANT`` capture, ``capture``.

        Raises:
            ValueError: If ``user_id`` is whitespace-only, or is missing when the
                config sets ``user_id_resolver``.
        """
        buyer = _user_id_for_call(self.config, user_id)
        return self.payment_manager.authorize_payment_intent(
            payment_intent_id=payment_intent_id,
            user_id=buyer,
            client_token=client_token
            or _derive_client_token(
                self.config, payment_intent_id, "authorize", user_id=buyer
            ),
        )

    def capture_payment_intent(
        self,
        payment_intent_id: str,
        client_token: str | None = None,
        *,
        user_id: str | None = None,
    ) -> CapturePaymentIntentResult:
        """Capture the rest of a ``"FUTURE"`` checkout, for example when it ships.

        Captures the remaining authorized amount. If the intent is already fully
        captured, the last capture is returned without capturing again, so a retry
        after a capture that succeeded doesn't fail.

        Args:
            payment_intent_id: The ``payment_intent_id`` from the checkout interrupt.
            client_token: Idempotency token. By default it is derived from the payment
                intent and the captures it has finished, so retrying a pending capture
                reuses its token. Passing one also skips the already-captured check.
            user_id: The buyer's ``user_id``. Required when the config sets
                ``user_id_resolver``; otherwise the config's.

        Returns:
            ``paymentIntent`` and ``capture``. A ``CAPTURE_PENDING`` capture has not
            settled.

        Raises:
            ValueError: If ``user_id`` is whitespace-only, or is missing when the
                config sets ``user_id_resolver``.
        """
        buyer = _user_id_for_call(self.config, user_id)
        if client_token is None:
            intent = self.payment_manager.get_payment_intent(
                payment_intent_id=payment_intent_id, user_id=buyer
            )
            captures = intent.get("captures") or []
            if intent.get("status") == PaymentIntentStatus.CAPTURED.value and captures:
                return {"paymentIntent": intent, "capture": captures[-1]}
            client_token = _capture_token(self.config, intent, buyer)
        return self.payment_manager.capture_payment_intent(
            payment_intent_id=payment_intent_id,
            user_id=buyer,
            client_token=client_token,
        )
