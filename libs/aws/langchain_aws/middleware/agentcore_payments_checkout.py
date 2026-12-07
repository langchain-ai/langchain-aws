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
        lift_paid_hold,
        make_create_checkout_tool,
        make_get_payment_intent_tool,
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
        user_id: Buyer identity, fixed for this middleware, so create one per buyer.
            Required with IAM (SigV4) auth, where only the same ``user_id`` can read or
            act on a payment intent. Not sent with bearer auth, where the service reads
            the buyer from the token.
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
        if (
            not self.user_id
            and self.bearer_token is None
            and self.token_provider is None
        ):
            msg = (
                "user_id is required for SigV4 auth "
                "(when bearer_token/token_provider not set)"
            )
            raise ValueError(msg)
        if self.user_id and not self.user_id.strip():
            msg = "user_id cannot be whitespace-only"
            raise ValueError(msg)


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
    a checkpointer, because ``create_checkout`` pauses the run while the buyer pays.

    The tools create, read and cancel payment intents, and ``create_buyer_approval_url``
    creates approval URLs. Your backend starts, authorizes and captures payments with
    ``AgentCorePaymentsCheckoutBackend`` under a separate role.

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

    def create_buyer_approval_url(
        self,
        payment_intent_id: str,
        parent_origin: str,
        client_token: str | None = None,
    ) -> BuyerApprovalUrlResult:
        """Create a Buyer Approval URL for a paused checkout.

        Called by your backend, never exposed as a tool: the URL is a bearer credential
        meant only for the buyer's browser. Pass it to the Buyer Approval browser SDK on
        the page at ``parent_origin``; don't log or store it.

        Args:
            payment_intent_id: The ``payment_intent_id`` from the checkout interrupt.
            parent_origin: Origin of the checkout page that embeds the approval widget.
            client_token: Idempotency token. Each call returns a new URL unless you pass
                the same token.

        Returns:
            ``buyerApprovalUrl`` and ``expiresAt``.
        """
        return self.payment_manager.create_buyer_approval_url(
            payment_intent_id=payment_intent_id,
            parent_origin=parent_origin,
            user_id=self.config.user_id,
            client_token=client_token,
        )


@beta()
class AgentCorePaymentsCheckoutBackend:
    """Start, authorize and capture checkout payments from your backend.

    !!! warning "Beta"
        This class is in beta. Its interface may change in a future release.

    Initiating, authorizing and capturing move money, so these calls are not tools.
    AgentCore does not restrict them to your backend; your credentials do. Give this
    class credentials the agent can't use: a ``boto3_session`` for a backend IAM
    role, or with JWT auth its own ``bearer_token`` or ``token_provider`` (otherwise
    it uses the config's). Never expose its methods as tools, and never pass their
    results to the agent or log them.

    Example:
        ```python
        from langgraph.types import Command

        backend = AgentCorePaymentsCheckoutBackend(config, boto3_session=session)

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
                "agent may also use. Pass bearer_token or token_provider with token "
                "auth, or boto3_session with IAM auth, to give it a separate identity."
            )
        self.payment_manager = _make_payment_manager(
            config, boto3_session, bearer_token, token_provider
        )

    def initiate_payment_intent(
        self, payment_intent_id: str, client_token: str | None = None
    ) -> InitiatePaymentIntentResult:
        """Start the payment provider session after the buyer approves.

        Reads the payment intent first and refuses unless the buyer approved it, so a
        provider session never starts for an order the buyer didn't approve.

        Args:
            payment_intent_id: The ``payment_intent_id`` from the checkout interrupt.
            client_token: Idempotency token. By default it is derived from the payment
                intent, so a repeated call (for example, a page reload) returns the same
                provider session instead of starting a second one.

        Returns:
            ``partnerIntentData`` for the provider's browser widget (for Stripe,
            ``clientSecret`` and ``publishableKey``). Send it only to the buyer's
            browser.

        Raises:
            BuyerApprovalNotConfirmedError: If ``buyerApprovalStatus`` isn't
                ``BUYER_APPROVAL_CONFIRMED``.
        """
        intent = self.payment_manager.get_payment_intent(
            payment_intent_id=payment_intent_id, user_id=self.config.user_id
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
            user_id=self.config.user_id,
            client_token=client_token
            or _derive_client_token(self.config, payment_intent_id, "initiate"),
        )

    def authorize_payment_intent(
        self, payment_intent_id: str, client_token: str | None = None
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

        Returns:
            ``paymentIntent`` and, for an ``INSTANT`` capture, ``capture``.
        """
        return self.payment_manager.authorize_payment_intent(
            payment_intent_id=payment_intent_id,
            user_id=self.config.user_id,
            client_token=client_token
            or _derive_client_token(self.config, payment_intent_id, "authorize"),
        )

    def capture_payment_intent(
        self, payment_intent_id: str, client_token: str | None = None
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

        Returns:
            ``paymentIntent`` and ``capture``. A ``CAPTURE_PENDING`` capture has not
            settled.
        """
        if client_token is None:
            intent = self.payment_manager.get_payment_intent(
                payment_intent_id=payment_intent_id, user_id=self.config.user_id
            )
            captures = intent.get("captures") or []
            if intent.get("status") == PaymentIntentStatus.CAPTURED.value and captures:
                return {"paymentIntent": intent, "capture": captures[-1]}
            client_token = _capture_token(self.config, intent)
        return self.payment_manager.capture_payment_intent(
            payment_intent_id=payment_intent_id,
            user_id=self.config.user_id,
            client_token=client_token,
        )
