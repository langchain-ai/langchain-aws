"""Unit tests for the AgentCore Payments checkout middleware.

The agent-level tests run a real ``create_agent`` graph with a scripted model and an
in-memory checkpointer, so they exercise the interrupt and resume path end to end. Only
the AgentCore data-plane client is mocked.
"""

import pytest

# The middleware needs bedrock-agentcore 1.30.0 or later (the `payments` extra). Skip
# rather than fail on an older install, matching the toolkit test modules.
pytest.importorskip(
    "langchain_aws.middleware.agentcore_payments_checkout",
    reason="Requires langchain-aws[payments] with bedrock-agentcore>=1.30.0",
)

import functools  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
from collections.abc import Callable  # noqa: E402
from decimal import Decimal  # noqa: E402
from typing import Any  # noqa: E402
from unittest.mock import MagicMock, patch  # noqa: E402

from bedrock_agentcore.payments.constants import CaptureStrategy  # noqa: E402
from bedrock_agentcore.payments.manager import PaymentError  # noqa: E402
from botocore.exceptions import (  # noqa: E402
    ClientError,
    EndpointConnectionError,
    ParamValidationError,
    ReadTimeoutError,
)
from langchain.agents import create_agent  # noqa: E402
from langchain.agents.middleware import (  # noqa: E402
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.agents.structured_output import ToolStrategy  # noqa: E402
from langchain_core._api.deprecation import LangChainDeprecationWarning  # noqa: E402
from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import (  # noqa: E402
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.graph.message import REMOVE_ALL_MESSAGES  # noqa: E402
from langgraph.types import Command, interrupt  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from langchain_aws.middleware import (  # noqa: E402
    CHECKOUT_INTERRUPT_TYPE,
    AgentCorePaymentsCheckoutBackend,
    AgentCorePaymentsCheckoutConfig,
    AgentCorePaymentsCheckoutMiddleware,
    BuyerApprovalNotConfirmedError,
    CheckoutItem,
)
from langchain_aws.middleware import (  # noqa: E402
    _agentcore_payments_checkout_tools as checkout_tools,
)

MODULE = "langchain_aws.middleware.agentcore_payments_checkout"
ARN = (
    "arn:aws:bedrock-agentcore:us-east-1:123456789012:"
    "payment-manager/acme-store-a1b2c3d4e5"
)
CONNECTOR_ID = "stripe-connector-9z8y7x6w5v"
INTENT_ID = "payment-intent-Ab3Xy9Kd2Mn7Qp4"
OTHER_INTENT_ID = "payment-intent-Zz9Yy8Xx7Ww6Vv5"
CATALOG = {"SKU-TSHIRT": "25.00", "SKU-MUG": "12.50"}
SECRET = "pi_123_secret_SENTINEL"


def price_cart(items: list[CheckoutItem]) -> dict[str, Any]:
    lines, total = [], Decimal(0)
    for item in items:
        if item.sku not in CATALOG:
            msg = f"unknown SKU {item.sku}"
            raise ValueError(msg)
        # A line's amount is the price of one unit.
        total += Decimal(CATALOG[item.sku]) * item.quantity
        lines.append(
            {
                "sku": item.sku,
                "quantity": item.quantity,
                "amount": {"value": CATALOG[item.sku], "currency": "USD"},
            }
        )
    return {
        "lineItems": lines,
        "totalAmount": {"value": f"{total:.2f}", "currency": "USD"},
    }


def intent(
    status: str = "CREATED",
    approval: str = "BUYER_APPROVAL_REQUIRED",
    strategy: str = "INSTANT",
    **extra: Any,
) -> dict[str, Any]:
    return {
        "paymentIntentId": INTENT_ID,
        "paymentManagerArn": ARN,
        "paymentConnectorId": CONNECTOR_ID,
        "version": 1,
        "status": status,
        "buyerApprovalStatus": approval,
        "captureStrategy": strategy,
        "checkoutDetails": {
            "totalAmount": {"value": "50.00", "currency": "USD"},
            "lineItems": [
                {
                    "sku": "SKU-TSHIRT",
                    "quantity": 2,
                    "amount": {"value": "25.00", "currency": "USD"},
                }
            ],
            "merchant": {"name": "Acme Store"},
        },
        "partnerIntentReference": "pi_123_REF-SENTINEL",
        **extra,
    }


def service_error(
    code: str = "InternalServerException",
    message: str = "role arn:aws:iam::123456789012:role/secret-role denied",
) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": message}}, "Op")


# What the service returns when the provider's state rules out the call, for example
# cancelling a payment the buyer already paid.
PARTNER_CONFLICT = service_error(
    "ConflictException", "Payment partner reported a conflicting state."
)
CONNECTION_DOWN = EndpointConnectionError(
    endpoint_url="https://bedrock-agentcore.us-east-1.amazonaws.com"
)


class ScriptedModel(BaseChatModel):
    """Returns pre-scripted AI messages in order; supports tool binding."""

    responses: list[AIMessage]
    index: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":  # type: ignore[override]
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        message = self.responses[min(self.index, len(self.responses) - 1)]
        self.index += 1
        return ChatResult(generations=[ChatGeneration(message=message)])


def tool_call(name: str, args: dict[str, Any], call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


def _make_config(**overrides: Any) -> AgentCorePaymentsCheckoutConfig:
    values: dict[str, Any] = {
        "payment_manager_arn": ARN,
        "payment_connector_id": CONNECTOR_ID,
        "merchant_name": "Acme Store",
        "merchant_website": "https://acme.example.com",
        "price_resolver": price_cart,
        "user_id": "buyer-1",
        "region": "us-east-1",
    }
    values.update(overrides)
    return AgentCorePaymentsCheckoutConfig(**values)


@pytest.fixture
def client() -> MagicMock:
    return make_client()


def make_client() -> MagicMock:
    dp = MagicMock()
    dp.create_payment_intent.return_value = {"paymentIntent": intent()}
    dp.authorize_payment_intent.return_value = {
        "paymentIntent": intent(
            "CAPTURED",
            "BUYER_APPROVAL_CONFIRMED",
            capturedAmount={"value": "50.00", "currency": "USD"},
        ),
        "capture": {
            "captureId": "capture-Cq8Rt2Vw5Yz1Bd6",
            "captureAmount": {"value": "50.00", "currency": "USD"},
            "status": "CAPTURED",
        },
    }
    dp.get_payment_intent.return_value = {"paymentIntent": intent()}
    dp.cancel_payment_intent.return_value = {"paymentIntent": intent("CANCELLED")}
    return dp


def _with_client(client: MagicMock, factory: Callable[[], Any]) -> Any:
    with patch("bedrock_agentcore.payments.manager.boto3.Session") as session_cls:
        session = MagicMock()
        session.region_name = "us-east-1"
        session.client.return_value = client
        session_cls.return_value = session
        return factory()


def _make_middleware(
    client: MagicMock, **overrides: Any
) -> AgentCorePaymentsCheckoutMiddleware:
    return _with_client(
        client, lambda: AgentCorePaymentsCheckoutMiddleware(_make_config(**overrides))
    )


def _make_backend(
    client: MagicMock, **overrides: Any
) -> AgentCorePaymentsCheckoutBackend:
    return _with_client(
        client, lambda: AgentCorePaymentsCheckoutBackend(_make_config(**overrides))
    )


def _make_agent(
    middleware: AgentCorePaymentsCheckoutMiddleware, responses: list[AIMessage]
) -> Any:
    return create_agent(
        model=ScriptedModel(responses=responses),
        tools=[],
        middleware=[middleware],
        checkpointer=InMemorySaver(),
    )


def tool_result(out: dict[str, Any]) -> dict[str, Any]:
    message = next(m for m in reversed(out["messages"]) if isinstance(m, ToolMessage))
    content = message.content
    return json.loads(content) if isinstance(content, str) else content  # type: ignore[return-value]


CART = {"items": [{"sku": "SKU-TSHIRT", "quantity": 2}]}
THREAD: Any = {"configurable": {"thread_id": "thread-1"}}


@pytest.mark.parametrize(
    "cls", [AgentCorePaymentsCheckoutMiddleware, AgentCorePaymentsCheckoutBackend]
)
def test_not_marked_beta(cls: type) -> None:
    """The class no longer carries the beta marker."""
    assert ".. beta::" not in (cls.__doc__ or "")


class TestConfig:
    """Config validation."""

    def test_valid_config_defaults(self) -> None:
        assert _make_config().capture_strategy == "INSTANT"

    def test_enum_capture_strategy_is_normalized(self) -> None:
        config = _make_config(capture_strategy=CaptureStrategy.FUTURE)
        assert config.capture_strategy == "FUTURE"

    @pytest.mark.parametrize(
        ("overrides", "error"),
        [
            ({"payment_manager_arn": "not-an-arn"}, "payment_manager_arn"),
            ({"payment_connector_id": " "}, "payment_connector_id"),
            ({"merchant_name": ""}, "merchant_name"),
            ({"price_resolver": "nope"}, "price_resolver"),
            ({"capture_strategy": "SETUP"}, "capture_strategy"),
            (
                {"bearer_token": "a", "token_provider": lambda: "b"},
                "mutually exclusive",
            ),
            ({"token_provider": "nope", "user_id": None}, "token_provider"),
            ({"user_id": "   "}, "whitespace"),
            ({"user_id": None}, "user_id is required"),
            ({"user_id": ""}, "user_id is required"),
            ({"user_id_resolver": lambda context: "b"}, "mutually exclusive"),
            ({"user_id": None, "user_id_resolver": "nope"}, "user_id_resolver"),
        ],
    )
    def test_invalid_config(self, overrides: dict[str, Any], error: str) -> None:
        with pytest.raises(ValueError, match=error):
            _make_config(**overrides)

    def test_async_resolvers_are_rejected(self) -> None:
        async def resolver(items: list[CheckoutItem]) -> dict[str, Any]:
            return {}

        class AsyncResolver:
            async def __call__(self, items: list[CheckoutItem]) -> dict[str, Any]:
                return {}

        for candidate in (
            resolver,
            functools.partial(resolver),
            AsyncResolver(),
            functools.partial(AsyncResolver()),
        ):
            with pytest.raises(TypeError, match="price_resolver"):
                _make_config(price_resolver=candidate)

    def test_sync_callable_object_is_accepted(self) -> None:
        class Resolver:
            def __call__(self, items: list[CheckoutItem]) -> dict[str, Any]:
                return price_cart(items)

        _make_config(price_resolver=Resolver())
        _make_config(price_resolver=functools.partial(price_cart))

    def test_repr_hides_the_bearer_token(self) -> None:
        assert "secret-jwt" not in repr(_make_config(bearer_token="secret-jwt"))

    def test_user_id_resolver_replaces_user_id(self) -> None:
        config = _make_config(user_id=None, user_id_resolver=lambda context: "b")
        assert config.user_id is None

    def test_async_user_id_resolver_is_rejected(self) -> None:
        async def resolver(context: Any) -> str:
            return "b"

        with pytest.raises(TypeError, match="user_id_resolver"):
            _make_config(user_id=None, user_id_resolver=resolver)

    def test_user_id_is_optional_only_with_bearer_auth(self) -> None:
        # The service rejects SigV4 payment-intent calls that carry no userId.
        assert _make_config(user_id=None, bearer_token="jwt").user_id is None
        config = _make_config(user_id=None, token_provider=lambda: "jwt")
        assert config.user_id is None


class TestMiddleware:
    """Tool registration, pricing, and the approval URL method."""

    def test_tools(self, client: MagicMock) -> None:
        # No tool can start, authorize or capture a payment: those are backend
        # operations.
        names = [t.name for t in _make_middleware(client).tools]
        assert names == ["create_checkout", "get_payment_intent"]

    def test_model_never_sees_runtime_or_prices(self, client: MagicMock) -> None:
        tools = {t.name: t for t in _make_middleware(client).tools}
        schema = tools["create_checkout"].tool_call_schema.model_json_schema()  # type: ignore[union-attr]
        assert list(schema["properties"]) == ["items"]
        item_fields = schema["$defs"]["CheckoutItem"]["properties"]
        # No amount or price field for the model to fill.
        assert list(item_fields) == ["sku", "quantity"]

    def test_payment_manager_init_failure(self) -> None:
        with patch(f"{MODULE}.PaymentManager", side_effect=ValueError("boom")):
            with pytest.raises(RuntimeError, match="Failed to initialize"):
                AgentCorePaymentsCheckoutMiddleware(_make_config())

    def test_build_checkout_details_adds_merchant(self) -> None:
        details = checkout_tools._build_checkout_details(
            _make_config(), [CheckoutItem(sku="SKU-MUG", quantity=2)]
        )
        assert details["totalAmount"] == {"value": "25.00", "currency": "USD"}
        assert details["merchant"] == {
            "name": "Acme Store",
            "website": "https://acme.example.com",
        }

    @pytest.mark.parametrize(
        "priced",
        [
            "not a dict",
            {"lineItems": []},
            {"totalAmount": {"value": "0", "currency": "USD"}},
            {"totalAmount": {"value": "-5", "currency": "USD"}},
            {"totalAmount": {"value": "abc", "currency": "USD"}},
            {"totalAmount": {"value": "5.00"}},
        ],
    )
    def test_build_checkout_details_rejects_bad_resolver_output(
        self, priced: Any
    ) -> None:
        config = _make_config(price_resolver=lambda items: priced)
        with pytest.raises(TypeError):
            checkout_tools._build_checkout_details(config, [CheckoutItem(sku="X")])

    def test_approval_url_on_the_middleware_is_deprecated(
        self, client: MagicMock
    ) -> None:
        """It still works, but the agent's role shouldn't be able to create approval
        URLs: whoever can create one can approve the payment."""
        client.create_buyer_approval_url.return_value = {
            "buyerApprovalUrl": "https://approval.example/x"
        }
        middleware = _make_middleware(client)

        with pytest.warns(LangChainDeprecationWarning, match="Backend"):
            middleware.create_buyer_approval_url(
                INTENT_ID, "https://acme.example.com", client_token="t" * 40
            )

        sent = client.create_buyer_approval_url.call_args.kwargs
        assert sent["userId"] == "buyer-1"
        assert sent["parentOrigin"] == "https://acme.example.com"
        assert sent["clientToken"] == "t" * 40

    def test_backend_can_use_its_own_jwt(self) -> None:
        config = _make_config(user_id=None, bearer_token="agent-jwt")

        def provider() -> str:
            return "backend-jwt"

        with patch(f"{MODULE}.PaymentManager") as manager_cls:
            AgentCorePaymentsCheckoutBackend(config)
            AgentCorePaymentsCheckoutBackend(config, bearer_token="backend-jwt")
            AgentCorePaymentsCheckoutBackend(config, token_provider=provider)

        sent = [
            (call.kwargs["bearer_token"], call.kwargs["token_provider"])
            for call in manager_cls.call_args_list
        ]
        assert sent == [("agent-jwt", None), ("backend-jwt", None), (None, provider)]
        with pytest.raises(RuntimeError, match="mutually exclusive"):
            AgentCorePaymentsCheckoutBackend(
                config, bearer_token="a", token_provider=provider
            )

    def test_agent_and_backend_use_their_own_sessions(self) -> None:
        agent_session, backend_session = MagicMock(), MagicMock()
        with patch(f"{MODULE}.PaymentManager") as manager_cls:
            AgentCorePaymentsCheckoutMiddleware(
                _make_config(), boto3_session=agent_session
            )
            AgentCorePaymentsCheckoutBackend(
                _make_config(), boto3_session=backend_session
            )

        calls = manager_cls.call_args_list
        assert [call.kwargs["boto3_session"] for call in calls] == [
            agent_session,
            backend_session,
        ]
        assert all(call.kwargs["integration_source"] == "langchain" for call in calls)


class TestClientToken:
    """Idempotency token derivation."""

    def _runtime(
        self,
        tool_call_id: str = "call_1",
        thread: str | None = "t1",
        messages: list[BaseMessage] | None = None,
    ) -> MagicMock:
        runtime = MagicMock()
        runtime.tool_call_id = tool_call_id
        runtime.config = {"configurable": {"thread_id": thread}}
        runtime.state = {"messages": messages or []}
        return runtime

    def _token(self, step: str = "create", **runtime: Any) -> str:
        return checkout_tools._tool_call_token(
            _make_config(), self._runtime(**runtime), step
        )

    def test_stable_and_service_compatible(self) -> None:
        token = self._token()
        assert token == self._token()
        assert len(token) == 64 and token.isalnum()

    def test_differs_by_step_thread_call_and_message(self) -> None:
        base = self._token()
        assert base != self._token("authorize")
        assert base != self._token(thread="t2")
        assert base != self._token(tool_call_id="call_2")
        calls = [{"name": "x", "args": {}, "id": "call_1"}]
        first = AIMessage(content="", tool_calls=calls, id="ai-1")
        second = AIMessage(content="", tool_calls=calls, id="ai-2")
        assert self._token(messages=[first]) != self._token(messages=[first, second])

    def test_requires_thread_id(self) -> None:
        with pytest.raises(ValueError, match="thread_id"):
            self._token(thread=None)

    def test_capture_token_follows_intent_and_capture_count(self) -> None:
        config = _make_config()
        first = checkout_tools._capture_token(config, intent("AUTHORIZED"))
        # A retry reuses the token.
        assert first == checkout_tools._capture_token(config, intent("AUTHORIZED"))
        # Retrying a pending capture uses the same token.
        pending = intent(
            "AUTHORIZED", captures=[{"captureId": "c1", "status": "CAPTURE_PENDING"}]
        )
        assert first == checkout_tools._capture_token(config, pending)
        partly = intent(
            "PARTIALLY_CAPTURED", captures=[{"captureId": "c1", "status": "CAPTURED"}]
        )
        assert first != checkout_tools._capture_token(config, partly)
        other = intent("AUTHORIZED", paymentIntentId=OTHER_INTENT_ID)
        assert first != checkout_tools._capture_token(config, other)
        assert len(first) == 64

    def test_token_depends_on_manager_and_buyer(self) -> None:
        derive = checkout_tools._derive_client_token
        config = _make_config()
        token = derive(config, "a")
        assert token != derive(_make_config(user_id="buyer-2"), "a")
        other_manager = ARN.replace("acme-store", "other-store")
        assert token != derive(_make_config(payment_manager_arn=other_manager), "a")
        assert derive(config, "a|b", "c") != derive(config, "a", "b|c")

    def test_issuing_tool_calls(self) -> None:
        message = AIMessage(
            content="",
            tool_calls=[
                {"name": "create_checkout", "args": {}, "id": "call_1"},
                {"name": "create_checkout", "args": {}, "id": "call_2"},
                {"name": "get_payment_intent", "args": {}, "id": "call_3"},
            ],
        )
        calls = checkout_tools._issuing_tool_calls
        assert calls(self._runtime(messages=[message])) == [
            "create_checkout",
            "create_checkout",
            "get_payment_intent",
        ]
        assert calls(self._runtime(messages=[])) == []

    def test_refusal_applies_only_to_the_message_it_was_saved_for(self) -> None:
        message = AIMessage(
            content="",
            id="ai-2",
            tool_calls=[{"name": "create_checkout", "args": {}, "id": "call_1"}],
        )
        runtime = self._runtime(messages=[message])
        refused = {"errors": {"call_1": "refused"}}

        runtime.state[checkout_tools.REFUSED_STATE_KEY] = {
            "message_id": "ai-1",
            **refused,
        }
        assert checkout_tools._refusal(runtime) is None
        runtime.state[checkout_tools.REFUSED_STATE_KEY] = {
            "message_id": "ai-2",
            **refused,
        }
        assert checkout_tools._refusal(runtime) == "refused"


PAID = {"status": "CAPTURED", "approval": "BUYER_APPROVAL_CONFIRMED"}
# The buyer approved and the provider's payment form reached their browser. AgentCore
# keeps reporting this status after the buyer pays, until the backend's authorization
# succeeds.
AT_PAYMENT_FORM = {"status": "INITIATED", "approval": "BUYER_APPROVAL_CONFIRMED"}


def reads(client: MagicMock, **status: Any) -> None:
    client.get_payment_intent.return_value = {"paymentIntent": intent(**status)}


def reads_by_id(client: MagicMock, statuses: dict[str, dict[str, Any]]) -> None:
    """Read each payment intent with its own status."""

    def get_payment_intent(**kwargs: Any) -> dict[str, Any]:
        payment_intent_id = kwargs["paymentIntentId"]
        return {
            "paymentIntent": {
                **intent(**statuses[payment_intent_id]),
                "paymentIntentId": payment_intent_id,
            }
        }

    client.get_payment_intent.side_effect = get_payment_intent


def pause(agent: Any, thread: Any = None) -> dict[str, Any]:
    return agent.invoke(
        {"messages": [{"role": "user", "content": "buy"}]}, thread or THREAD
    )


def for_intent(value: Any = "completed", intent_id: str = INTENT_ID) -> dict[str, Any]:
    """The resume value a backend sends: the page's status and its payment intent."""
    if isinstance(value, dict):
        return {"payment_intent_id": intent_id, **value}
    return {"status": value, "payment_intent_id": intent_id}


def resume(
    agent: Any,
    value: Any = "completed",
    thread: Any = None,
    *,
    intent_id: str = INTENT_ID,
) -> dict[str, Any]:
    return tool_result(
        agent.invoke(Command(resume=for_intent(value, intent_id)), thread or THREAD)
    )


def checkout_agent(
    middleware: AgentCorePaymentsCheckoutMiddleware, call_id: str = "call_1"
) -> Any:
    return _make_agent(
        middleware,
        [tool_call("create_checkout", CART, call_id), AIMessage(content="ok")],
    )


@tool
def lookup_shipping() -> str:
    """Look up the shipping options."""
    return "standard"


def checkout_and_shipping(*, shipping_first: bool = False) -> AIMessage:
    """A model message that calls create_checkout and lookup_shipping."""
    calls = [
        {"name": "create_checkout", "args": CART, "id": "call_1"},
        {"name": "lookup_shipping", "args": {}, "id": "call_2"},
    ]
    return AIMessage(content="", tool_calls=calls[::-1] if shipping_first else calls)


def results_by_call(out: dict[str, Any]) -> dict[str, list[str]]:
    """Group the tool results in a run's messages by tool call ID."""
    results: dict[str, list[str]] = {}
    for m in out["messages"]:
        if isinstance(m, ToolMessage):
            results.setdefault(m.tool_call_id, []).append(str(m.content))
    return results


class TestCreateCheckoutFlow:
    """create_checkout through pause and resume, including every way a checkout ends.

    The tool never authorizes or captures: the backend does, before it resumes the run.
    The tool reads the payment intent and reports what AgentCore says, not what the
    page says.
    """

    def test_pauses_with_safe_payload_then_reports_authorization(
        self, client: MagicMock
    ) -> None:
        middleware = _make_middleware(client)
        agent = _make_agent(
            middleware,
            [tool_call("create_checkout", CART), AIMessage(content="Paid!")],
        )

        paused = pause(agent)

        interrupts = paused["__interrupt__"]
        assert len(interrupts) == 1
        payload = interrupts[0].value
        assert payload["type"] == CHECKOUT_INTERRUPT_TYPE
        assert payload["payment_intent_id"] == INTENT_ID
        assert payload["total_amount"] == {"value": "50.00", "currency": "USD"}
        assert payload["merchant"] == {
            "name": "Acme Store",
            "website": "https://acme.example.com",
        }
        dumped = json.dumps(payload).lower()
        assert "approval" not in dumped and "secret" not in dumped

        sent = client.create_payment_intent.call_args.kwargs
        assert sent["checkoutDetails"]["totalAmount"] == {
            "value": "50.00",
            "currency": "USD",
        }
        assert sent["captureStrategy"] == "INSTANT"
        assert sent["userId"] == "buyer-1"

        # The backend authorizes after the buyer pays, then resumes the run.
        reads(client, **PAID)
        done = agent.invoke(Command(resume=for_intent("completed")), THREAD)

        result = tool_result(done)
        assert result["outcome"] == "completed" and result["status"] == "CAPTURED"
        assert done["messages"][-1].content == "Paid!"
        assert client.get_payment_intent.call_args.kwargs["userId"] == "buyer-1"
        client.authorize_payment_intent.assert_not_called()
        client.capture_payment_intent.assert_not_called()
        client.initiate_payment_intent.assert_not_called()

    def test_intent_is_created_and_priced_once_when_the_tool_runs_again(
        self, client: MagicMock
    ) -> None:
        """A pause in the tools step after create_checkout ran, here from another
        middleware, runs the tool again on resume, as does a resume of a run paused by
        1.10.2. Pricing and creation are a durable step, so they run once."""
        priced = []

        def counting_resolver(items: list[CheckoutItem]) -> dict[str, Any]:
            priced.append(1)
            return price_cart(items)

        class ConfirmAfterTool(AgentMiddleware):
            def wrap_tool_call(
                self, request: Any, handler: Callable[[Any], Any]
            ) -> Any:
                result = handler(request)
                interrupt("confirm")
                return result

        agent = create_agent(
            model=ScriptedModel(
                responses=[tool_call("create_checkout", CART), AIMessage("ok")]
            ),
            tools=[],
            middleware=[
                ConfirmAfterTool(),
                _make_middleware(client, price_resolver=counting_resolver),
            ],
            checkpointer=InMemorySaver(),
        )

        assert pause(agent)["__interrupt__"][0].value == "confirm"
        paused = agent.invoke(Command(resume="ok"), THREAD)
        assert paused["__interrupt__"][0].value["payment_intent_id"] == INTENT_ID
        reads(client, **PAID)
        assert resume(agent)["outcome"] == "completed"

        assert client.create_payment_intent.call_count == 1
        assert len(priced) == 1
        # The token comes from the thread, the AI message and the tool call, so a
        # replayed step sends the same token.
        issuing = next(
            m
            for m in agent.get_state(THREAD).values["messages"]
            if getattr(m, "tool_calls", None)
        )
        expected = checkout_tools._derive_client_token(
            _make_config(), "thread-1", issuing.id, "call_1", "create"
        )
        sent = client.create_payment_intent.call_args.kwargs
        assert sent["clientToken"] == expected

    def test_same_tool_call_id_in_a_later_turn_is_a_new_checkout(
        self, client: MagicMock
    ) -> None:
        middleware = _make_middleware(client)
        agent = _make_agent(
            middleware,
            [
                tool_call("create_checkout", CART, "call_1"),
                AIMessage(content="ok"),
                # Some models reuse tool call IDs.
                tool_call("create_checkout", CART, "call_1"),
                AIMessage(content="ok"),
            ],
        )

        pause(agent)
        resume(agent)
        pause(agent)

        tokens = [
            call.kwargs["clientToken"]
            for call in client.create_payment_intent.call_args_list
        ]
        assert len(tokens) == 2 and tokens[0] != tokens[1]

    def test_two_checkouts_in_one_message_are_refused(self, client: MagicMock) -> None:
        middleware = _make_middleware(client)
        both = AIMessage(
            content="",
            tool_calls=[
                {"name": "create_checkout", "args": CART, "id": "call_1"},
                {"name": "create_checkout", "args": CART, "id": "call_2"},
            ],
        )
        agent = _make_agent(middleware, [both, AIMessage(content="ok")])

        out = pause(agent)

        assert "__interrupt__" not in out
        errors = [
            json.loads(str(m.content))["error"]
            for m in out["messages"]
            if isinstance(m, ToolMessage)
        ]
        assert len(errors) == 2 and all("one checkout" in e for e in errors)
        client.create_payment_intent.assert_not_called()

    def test_checkout_alongside_another_tool_call_is_refused(
        self, client: MagicMock
    ) -> None:
        """Another tool in the same step could pause the run before the checkout is
        saved, or end it before the buyer sees the checkout."""

        @tool
        def confirm_address(address: str) -> str:
            """Ask the buyer to confirm the shipping address."""
            return f"confirmed: {interrupt({'type': 'address'})}"

        both = AIMessage(
            content="",
            tool_calls=[
                {"name": "create_checkout", "args": CART, "id": "call_1"},
                {"name": "confirm_address", "args": {"address": "1 Main"}, "id": "c2"},
            ],
        )
        agent = create_agent(
            model=ScriptedModel(
                responses=[
                    both,
                    tool_call("create_checkout", CART, "call_3"),
                    AIMessage("ok"),
                ]
            ),
            tools=[confirm_address],
            middleware=[_make_middleware(client)],
            checkpointer=InMemorySaver(),
        )

        out = pause(agent)

        assert out["__interrupt__"][0].value == {"type": "address"}
        client.create_payment_intent.assert_not_called()
        done = agent.invoke(Command(resume="yes"), THREAD)
        refusal = next(
            m
            for m in done["messages"]
            if isinstance(m, ToolMessage) and m.tool_call_id == "call_1"
        )
        assert json.loads(str(refusal.content)) == {
            "error": checkout_tools._NOT_ALONE_MESSAGE
        }
        # The model calls create_checkout on its own, and the run pauses for it.
        assert done["__interrupt__"][0].value["payment_intent_id"] == INTENT_ID
        client.create_payment_intent.assert_called_once()

    async def test_checkout_alongside_another_tool_call_is_refused_async(
        self, client: MagicMock
    ) -> None:
        both = checkout_and_shipping()
        agent = create_agent(
            model=ScriptedModel(responses=[both, AIMessage("ok")]),
            tools=[lookup_shipping],
            middleware=[_make_middleware(client)],
            checkpointer=InMemorySaver(),
        )

        out = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "buy"}]}, THREAD
        )

        results = {
            m.tool_call_id: m.content
            for m in out["messages"]
            if isinstance(m, ToolMessage)
        }
        assert json.loads(str(results["call_1"])) == {
            "error": checkout_tools._NOT_ALONE_MESSAGE
        }
        assert results["call_2"] == "standard"
        client.create_payment_intent.assert_not_called()

    @pytest.mark.parametrize("hitl_first", [False, True])
    @pytest.mark.parametrize("decision", ["approve", "reject"])
    def test_human_review_of_a_refused_checkout_leaves_one_result(
        self, client: MagicMock, hitl_first: bool, decision: str
    ) -> None:
        """Model providers refuse two results for one tool call. Listed first, the
        human-review middleware reviews the call after it's refused, and its rejection
        is then the only result."""
        hitl = HumanInTheLoopMiddleware(interrupt_on={"create_checkout": True})
        checkout = _make_middleware(client)
        agent = create_agent(
            model=ScriptedModel(responses=[checkout_and_shipping(), AIMessage("ok")]),
            tools=[lookup_shipping],
            middleware=[hitl, checkout] if hitl_first else [checkout, hitl],
            checkpointer=InMemorySaver(),
        )
        pause(agent)
        answer = {"type": "approve"}
        if decision == "reject":
            answer = {"type": "reject", "message": "no"}

        done = agent.invoke(Command(resume={"decisions": [answer]}), THREAD)

        results = results_by_call(done)
        assert {call: len(found) for call, found in results.items()} == {
            "call_1": 1,
            "call_2": 1,
        }
        refused = {"error": checkout_tools._NOT_ALONE_MESSAGE}
        assert (results["call_1"][0] == json.dumps(refused)) == (decision == "approve")
        assert done["messages"][-1].content == "ok"
        client.create_payment_intent.assert_not_called()

    def test_tool_call_limit_leaves_one_result(self, client: MagicMock) -> None:
        """Listed first, the limit answers the checkout call after it's refused."""
        limit: Any = ToolCallLimitMiddleware(run_limit=1, exit_behavior="end")
        agent = create_agent(
            model=ScriptedModel(
                responses=[
                    checkout_and_shipping(shipping_first=True),
                    AIMessage("ok"),
                    AIMessage("ok"),
                ]
            ),
            tools=[lookup_shipping],
            middleware=[limit, _make_middleware(client)],
            checkpointer=InMemorySaver(),
        )

        out = pause(agent)

        assert "__interrupt__" not in out
        results = results_by_call(out)
        assert {call: len(found) for call, found in results.items()} == {
            "call_1": 1,
            "call_2": 1,
        }
        client.create_payment_intent.assert_not_called()

    def test_refusal_reaches_the_model_after_a_structured_response(
        self, client: MagicMock
    ) -> None:
        """A structured response from an earlier turn stays in state. The refusal still
        goes back to the model, which answers the buyer."""

        class Receipt(BaseModel):
            summary: str

        receipt = AIMessage(
            content="",
            tool_calls=[{"name": "Receipt", "args": {"summary": "x"}, "id": "r"}],
        )
        two = AIMessage(
            content="",
            tool_calls=[
                {"name": "create_checkout", "args": CART, "id": "call_1"},
                {"name": "create_checkout", "args": CART, "id": "call_2"},
            ],
        )
        model = ScriptedModel(responses=[receipt, two, AIMessage("One at a time.")])
        agent = create_agent(
            model=model,
            tools=[],
            middleware=[_make_middleware(client)],
            response_format=ToolStrategy(Receipt),
            checkpointer=InMemorySaver(),
        )
        pause(agent)

        out = pause(agent)

        assert out["messages"][-1].content == "One at a time."
        assert results_by_call(out)["call_1"] == [
            json.dumps({"error": checkout_tools._ONE_CHECKOUT_MESSAGE})
        ]
        client.create_payment_intent.assert_not_called()

    def test_later_checkout_reusing_a_refused_call_id_runs(
        self, client: MagicMock
    ) -> None:
        """Some models reuse tool call IDs across messages."""
        agent = _make_agent(
            _make_middleware(client),
            [
                checkout_and_shipping(),
                AIMessage("Calling it on its own next time."),
                tool_call("create_checkout", CART, "call_1"),
                AIMessage("ok"),
            ],
        )
        pause(agent)

        out = say(agent, "go ahead")

        assert out["__interrupt__"][0].value["payment_intent_id"] == INTENT_ID
        client.create_payment_intent.assert_called_once()

    def test_two_checkouts_are_refused_in_the_tool_too(self, client: MagicMock) -> None:
        """For a run where the refusal before tools didn't happen."""

        class WithoutTheHook(AgentCorePaymentsCheckoutMiddleware):
            def after_model(self, state: Any, runtime: Any) -> None:
                return None

        two = AIMessage(
            content="",
            tool_calls=[
                {"name": "create_checkout", "args": CART, "id": "call_1"},
                {"name": "create_checkout", "args": CART, "id": "call_2"},
            ],
        )
        middleware: Any = _with_client(client, lambda: WithoutTheHook(_make_config()))
        agent = _make_agent(middleware, [two, AIMessage("ok")])

        out = pause(agent)

        assert "__interrupt__" not in out
        refusals = [
            json.loads(str(m.content))
            for m in out["messages"]
            if isinstance(m, ToolMessage)
        ]
        assert refusals == [{"error": checkout_tools._ONE_CHECKOUT_MESSAGE}] * 2
        client.create_payment_intent.assert_not_called()

    @pytest.mark.parametrize(
        ("value", "outcome"),
        [
            ({"status": "cancelled"}, "cancelled"),
            ("rejected", "rejected"),
            ({"status": "EXPIRED"}, "expired"),
            ({"oops": 1}, "not_completed"),
            ("paid", "not_completed"),
        ],
    )
    def test_not_completed_is_cancelled(
        self, client: MagicMock, value: Any, outcome: str
    ) -> None:
        agent = checkout_agent(_make_middleware(client))

        pause(agent)
        result = resume(agent, value)

        assert result["outcome"] == outcome
        assert result["paymentIntentId"] == INTENT_ID
        assert "did not complete checkout" in result["error"]
        # The open payment is cancelled, so it can't be paid after the model hears it
        # wasn't.
        client.cancel_payment_intent.assert_called_once()
        assert result["status"] == "CANCELLED"

    def test_abandoned_at_payment_form_is_cancelled(self, client: MagicMock) -> None:
        reads(client, **AT_PAYMENT_FORM)
        middleware = _make_middleware(client)
        agent = checkout_agent(middleware)

        pause(agent)
        result = resume(agent, "cancelled")

        assert result["outcome"] == "cancelled" and result["status"] == "CANCELLED"
        sent = client.cancel_payment_intent.call_args.kwargs
        assert sent["paymentIntentId"] == INTENT_ID and sent["userId"] == "buyer-1"
        assert sent["clientToken"] == checkout_tools._derive_client_token(
            middleware.config, INTENT_ID, "cancel"
        )
        assert 33 <= len(sent["clientToken"]) <= 256

    @pytest.mark.parametrize(
        ("value", "status", "error"),
        [
            # The buyer paid in the browser.
            ("cancelled", "INITIATED", PARTNER_CONFLICT),
            ({"oops": 1}, "INITIATED", PARTNER_CONFLICT),
            ("cancelled", "INITIATED", service_error()),
            # Still open, so the buyer could still pay.
            ("cancelled", "CREATED", service_error()),
            ("completed", "CREATED", PARTNER_CONFLICT),
            ("cancelled", "CREATED", ReadTimeoutError(endpoint_url="https://example")),
        ],
    )
    def test_cancel_that_fails_is_unknown(
        self, client: MagicMock, value: Any, status: str, error: Exception
    ) -> None:
        """A failed cancel never tells the model the order is unpaid.

        Observed against the live service: after the buyer pays, the intent still reads
        INITIATED and cancelling it is refused. Only the backend can authorize it. Any
        other failed cancel leaves an intent the buyer may still pay.
        """
        reads(client, status=status, approval="BUYER_APPROVAL_CONFIRMED")
        client.cancel_payment_intent.side_effect = error
        agent = checkout_agent(_make_middleware(client))

        pause(agent)
        result = resume(agent, value)

        assert result["outcome"] == "unknown" and result["status"] == status
        assert "Do not start a new checkout" in result["error"]
        assert "store needs to confirm" in result["error"]
        assert "arn:aws" not in json.dumps(result)
        client.cancel_payment_intent.assert_called_once()

    @pytest.mark.parametrize(
        ("value", "outcome"), [("completed", "failed"), ("cancelled", "cancelled")]
    )
    def test_declined_payment_is_unpaid_without_a_cancel(
        self, client: MagicMock, value: str, outcome: str
    ) -> None:
        """PAYMENT_DECLINED is final and nothing was charged. AgentCore cancels only
        CREATED, INITIATED and AUTHORIZED intents, so cancelling it would be refused
        and leave the checkout unknown."""
        reads(client, status="PAYMENT_DECLINED", approval="BUYER_APPROVAL_CONFIRMED")
        agent = checkout_agent(_make_middleware(client))

        pause(agent)
        result = resume(agent, value)

        assert result["outcome"] == outcome and result["status"] == "PAYMENT_DECLINED"
        client.cancel_payment_intent.assert_not_called()
        checkouts = agent.get_state(THREAD).values["agentcore_payments_checkouts"]
        assert checkouts == {INTENT_ID: outcome}

    @pytest.mark.parametrize("value", ["completed", "cancelled"])
    @pytest.mark.parametrize("error", [service_error(), CONNECTION_DOWN])
    def test_read_that_fails_is_unknown(
        self, client: MagicMock, value: str, error: Exception
    ) -> None:
        agent = checkout_agent(_make_middleware(client))
        pause(agent)
        client.get_payment_intent.side_effect = error

        result = resume(agent, value)

        assert result["outcome"] == "unknown"
        assert result["paymentIntentId"] == INTENT_ID
        assert "Do not start a new checkout" in result["error"]
        # AWS error text never reaches the model.
        assert "arn:aws" not in json.dumps(result)
        client.cancel_payment_intent.assert_not_called()

    @pytest.mark.parametrize("status", ["CANCELLED", "FAILED"])
    def test_closed_payment_is_not_cancelled_again(
        self, client: MagicMock, status: str
    ) -> None:
        reads(client, status=status)
        agent = checkout_agent(_make_middleware(client))

        pause(agent)
        result = resume(agent, "cancelled")

        assert result["outcome"] == "cancelled" and result["status"] == status
        client.cancel_payment_intent.assert_not_called()

    @pytest.mark.parametrize("value", ["cancelled", "succeeded", {"status": "expired"}])
    def test_buyer_paid_but_backend_resumed_with_wrong_status(
        self, client: MagicMock, value: Any
    ) -> None:
        """Never tell the model a paid order wasn't paid."""
        reads(client, **PAID)
        agent = checkout_agent(_make_middleware(client))

        pause(agent)
        result = resume(agent, value)

        assert result["outcome"] == "completed" and result["status"] == "CAPTURED"
        assert "error" not in result
        client.cancel_payment_intent.assert_not_called()

    @pytest.mark.parametrize("value", ["completed", {"status": "completed"}])
    def test_page_says_paid_but_not_yet_authorized_is_unknown(
        self, client: MagicMock, value: Any
    ) -> None:
        """The backend's authorization failed or never ran.

        The buyer may have been charged: never cancel it and never suggest another
        checkout.
        """
        reads(client, **AT_PAYMENT_FORM)
        agent = checkout_agent(_make_middleware(client))

        pause(agent)
        result = resume(agent, value)

        assert result["outcome"] == "unknown" and result["status"] == "INITIATED"
        assert "Do not start a new checkout" in result["error"]
        client.cancel_payment_intent.assert_not_called()

    def test_page_says_paid_but_payment_never_started(self, client: MagicMock) -> None:
        agent = checkout_agent(_make_middleware(client))

        pause(agent)
        result = resume(agent)

        assert result["outcome"] == "failed" and result["status"] == "CANCELLED"
        assert "not completed" in result["error"]
        # The old intent can't be paid later.
        client.cancel_payment_intent.assert_called_once()

    def test_page_says_paid_but_payment_failed(self, client: MagicMock) -> None:
        reads(client, status="FAILED", approval="BUYER_APPROVAL_CONFIRMED")
        agent = checkout_agent(_make_middleware(client))

        pause(agent)
        result = resume(agent)

        assert result["outcome"] == "failed" and result["status"] == "FAILED"
        assert "FAILED" in result["error"]
        client.cancel_payment_intent.assert_not_called()

    @pytest.mark.parametrize("value", ["completed", "cancelled"])
    @pytest.mark.parametrize(
        "status", ["AUTHORIZED", "REAUTH_REQUIRED", "SOMETHING_NEW"]
    )
    def test_unexpected_status_is_unknown_and_left_alone(
        self, client: MagicMock, value: str, status: str
    ) -> None:
        """An INSTANT intent that holds funds, or an unknown status, is never unpaid.

        Reporting it as unpaid could make the model start a second checkout.
        """
        reads(client, status=status, approval="BUYER_APPROVAL_CONFIRMED")
        agent = checkout_agent(_make_middleware(client))

        pause(agent)
        result = resume(agent, value)

        assert result["outcome"] == "unknown" and result["status"] == status
        client.cancel_payment_intent.assert_not_called()

    def test_connection_error_at_create_does_not_crash_the_run(
        self, client: MagicMock
    ) -> None:
        client.create_payment_intent.side_effect = CONNECTION_DOWN

        result = tool_result(pause(checkout_agent(_make_middleware(client))))

        assert result["outcome"] == "failed"

    def test_future_capture_authorized_is_completed(self, client: MagicMock) -> None:
        reads(
            client,
            status="AUTHORIZED",
            approval="BUYER_APPROVAL_CONFIRMED",
            strategy="FUTURE",
        )
        agent = checkout_agent(_make_middleware(client, capture_strategy="FUTURE"))

        pause(agent)
        result = resume(agent)

        assert result["outcome"] == "completed" and result["status"] == "AUTHORIZED"
        sent = client.create_payment_intent.call_args.kwargs
        assert sent["captureStrategy"] == "FUTURE"

    def test_without_a_thread_nothing_is_created(self, client: MagicMock) -> None:
        """Without a checkpointer the checkout can never resume, so it is refused."""
        agent = create_agent(
            model=ScriptedModel(
                responses=[tool_call("create_checkout", CART), AIMessage("ok")]
            ),
            tools=[],
            middleware=[_make_middleware(client)],
        )

        out = agent.invoke({"messages": [{"role": "user", "content": "buy"}]})

        assert "__interrupt__" not in out
        assert "checkpointer" in tool_result(out)["error"]
        client.create_payment_intent.assert_not_called()

    def test_resolver_crash_is_logged_and_hidden_from_the_model(
        self, client: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        def resolver(items: list[CheckoutItem]) -> dict[str, Any]:
            msg = "connect failed: postgres://shop:hunter2@db.internal/catalog"
            raise RuntimeError(msg)

        agent = checkout_agent(_make_middleware(client, price_resolver=resolver))

        with caplog.at_level(logging.ERROR):
            result = tool_result(pause(agent))

        assert "store error" in result["error"]
        assert "hunter2" not in json.dumps(result)
        assert "hunter2" in caplog.text  # the operator can see why
        client.create_payment_intent.assert_not_called()

    def test_unknown_sku_returns_error_without_creating_intent(
        self, client: MagicMock
    ) -> None:
        middleware = _make_middleware(client)
        cart = {"items": [{"sku": "NOPE", "quantity": 1}]}
        agent = _make_agent(
            middleware, [tool_call("create_checkout", cart), AIMessage("ok")]
        )

        out = pause(agent)

        assert "__interrupt__" not in out
        assert "unknown SKU NOPE" in tool_result(out)["error"]
        client.create_payment_intent.assert_not_called()

    def test_empty_cart(self, client: MagicMock) -> None:
        agent = _make_agent(
            _make_middleware(client),
            [tool_call("create_checkout", {"items": []}), AIMessage("ok")],
        )

        assert "empty" in tool_result(pause(agent))["error"]

    def test_create_intent_failure_gives_fixed_message(
        self, client: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        client.create_payment_intent.side_effect = service_error(
            "AccessDeniedException"
        )
        agent = checkout_agent(_make_middleware(client))

        with caplog.at_level(logging.WARNING):
            out = pause(agent)
        result = tool_result(out)

        assert "__interrupt__" not in out
        assert result["outcome"] == "failed"
        assert "Nothing was charged" in result["error"]
        assert "arn:aws" not in json.dumps(result)
        assert "AccessDeniedException" in caplog.text  # the operator can see why

    def test_client_side_validation_error_does_not_crash_the_run(
        self, client: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        client.create_payment_intent.side_effect = ParamValidationError(
            report="Unknown parameter in lineItems"
        )
        agent = checkout_agent(_make_middleware(client))

        with caplog.at_level(logging.WARNING):
            result = tool_result(pause(agent))

        assert result["outcome"] == "failed"
        # A bad price_resolver result is diagnosable.
        assert "ParamValidationError" in caplog.text

    async def test_async_invocation(self, client: MagicMock) -> None:
        agent = checkout_agent(_make_middleware(client))

        await agent.ainvoke({"messages": [{"role": "user", "content": "buy"}]}, THREAD)
        reads(client, **PAID)
        done = await agent.ainvoke(Command(resume=for_intent("completed")), THREAD)

        assert tool_result(done)["outcome"] == "completed"
        assert client.create_payment_intent.call_count == 1

    def test_credentials_stay_out_of_state_and_logs(
        self, client: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        url = "https://bedrock-agentcore.us-east-1.amazonaws.com/approve/URL-SENTINEL"
        client.create_buyer_approval_url.return_value = {"buyerApprovalUrl": url}
        client.initiate_payment_intent.return_value = {
            "partnerIntentData": {"clientSecret": SECRET}
        }
        middleware, backend = _make_middleware(client), _make_backend(client)
        agent = checkout_agent(middleware)

        with caplog.at_level("DEBUG"):
            paused = pause(agent)
            # What the merchant backend does between pause and resume:
            approval = middleware.create_buyer_approval_url(
                INTENT_ID, "https://acme.example.com"
            )
            assert approval["buyerApprovalUrl"] == url
            reads(client, **AT_PAYMENT_FORM)
            payment = backend.initiate_payment_intent(INTENT_ID)
            assert payment["partnerIntentData"]["clientSecret"] == SECRET
            backend.authorize_payment_intent(INTENT_ID)
            reads(client, **PAID)
            done = agent.invoke(Command(resume=for_intent("completed")), THREAD)

        # The intents the tools read carry a provider reference with the sentinel too.
        assert "SENTINEL" in json.dumps(client.get_payment_intent.return_value)
        state = agent.get_state(THREAD)
        saved = json.dumps(
            [m.model_dump() for m in state.values["messages"]], default=str
        )
        interrupt_payload = json.dumps(paused["__interrupt__"][0].value)
        for haystack in (saved, interrupt_payload, caplog.text, str(done["messages"])):
            assert "SENTINEL" not in haystack


def next_create_returns(client: MagicMock, payment_intent_id: str) -> None:
    client.create_payment_intent.return_value = {
        "paymentIntent": {**intent(), "paymentIntentId": payment_intent_id}
    }


def say(agent: Any, text: str) -> dict[str, Any]:
    return agent.invoke({"messages": [{"role": "user", "content": text}]}, THREAD)


class TestRetryAfterUnknown:
    """After an unknown checkout, a new checkout waits until that payment is settled.

    Asking again after "the payment could not be confirmed" must not create a second
    payment intent the buyer could also pay.
    """

    def unknown_then_retry(
        self, client: MagicMock, retries: int = 1, reported: str = "completed"
    ) -> Any:
        """Run a checkout that ends unknown, then script ``retries`` more checkouts.

        With ``reported="completed"`` the page said the buyer paid, but AgentCore
        hasn't recorded it. Otherwise the page said the buyer left, but cancelling was
        refused while the buyer was paying.
        """
        responses = [tool_call("create_checkout", CART, "call_1"), AIMessage("ok")]
        for n in range(retries):
            responses += [
                tool_call("create_checkout", CART, f"call_{n + 2}"),
                AIMessage("ok"),
            ]
        agent = _make_agent(_make_middleware(client), responses)
        reads(client, **AT_PAYMENT_FORM)
        pause(agent)
        if reported != "completed":
            client.cancel_payment_intent.side_effect = PARTNER_CONFLICT
        assert resume(agent, reported)["outcome"] == "unknown"
        client.cancel_payment_intent.side_effect = None
        return agent

    def test_reported_paid_is_never_cancelled(self, client: MagicMock) -> None:
        """Until authorized, a paid intent reads INITIATED like an unpaid one."""
        agent = self.unknown_then_retry(client)

        out = say(agent, "try again")

        result = tool_result(out)
        assert "still unconfirmed" in result["error"]
        client.cancel_payment_intent.assert_not_called()
        client.create_payment_intent.assert_called_once()

    def test_still_unconfirmed_refuses_a_new_checkout(self, client: MagicMock) -> None:
        agent = self.unknown_then_retry(client, reported="cancelled")
        client.cancel_payment_intent.side_effect = PARTNER_CONFLICT  # buyer paid

        out = say(agent, "try again")

        result = tool_result(out)
        assert "still unconfirmed" in result["error"]
        assert result["earlierCheckout"]["paymentIntentId"] == INTENT_ID
        assert not out.get("__interrupt__")
        client.create_payment_intent.assert_called_once()

    def test_paid_since_stops_once_then_allows_a_new_checkout(
        self, client: MagicMock
    ) -> None:
        agent = self.unknown_then_retry(client, retries=2)
        next_create_returns(client, OTHER_INTENT_ID)
        reads(client, **PAID)  # the backend reconciled the payment

        result = tool_result(say(agent, "try again"))

        assert "has been paid" in result["error"]
        assert result["earlierCheckout"]["outcome"] == "completed"
        assert client.create_payment_intent.call_count == 1
        client.cancel_payment_intent.assert_not_called()

        # Settled, so the next checkout goes ahead.
        out = say(agent, "I want another one")
        assert out["__interrupt__"][0].value["payment_intent_id"] == OTHER_INTENT_ID
        assert client.create_payment_intent.call_count == 2

    def test_unpaid_and_open_is_cancelled_then_a_new_checkout_starts(
        self, client: MagicMock
    ) -> None:
        agent = self.unknown_then_retry(client, reported="cancelled")
        next_create_returns(client, OTHER_INTENT_ID)

        out = say(agent, "try again")  # the buyer didn't pay, so cancelling works

        assert client.cancel_payment_intent.call_count == 2
        sent = client.cancel_payment_intent.call_args.kwargs
        assert sent["paymentIntentId"] == INTENT_ID
        assert out["__interrupt__"][0].value["payment_intent_id"] == OTHER_INTENT_ID

    def test_declined_reported_paid_does_not_block_a_new_checkout(
        self, client: MagicMock
    ) -> None:
        """Authorize returns a decline rather than raising, and the backend may still
        resume with "completed". The checkout fails, and the next one can start."""
        responses = [
            tool_call("create_checkout", CART, "call_1"),
            AIMessage("ok"),
            tool_call("create_checkout", CART, "call_2"),
            AIMessage("ok"),
        ]
        agent = _make_agent(_make_middleware(client), responses)
        reads(client, status="PAYMENT_DECLINED", approval="BUYER_APPROVAL_CONFIRMED")
        pause(agent)
        assert resume(agent, "completed")["outcome"] == "failed"
        next_create_returns(client, OTHER_INTENT_ID)

        out = say(agent, "I'll try another card")

        assert out["__interrupt__"][0].value["payment_intent_id"] == OTHER_INTENT_ID

    def test_resuming_the_new_checkout_does_not_read_the_earlier_one_again(
        self, client: MagicMock
    ) -> None:
        agent = self.unknown_then_retry(client, reported="cancelled")
        next_create_returns(client, OTHER_INTENT_ID)
        say(agent, "try again")  # cancels the earlier intent, pauses the new one

        def get_payment_intent(**kwargs: Any) -> dict[str, Any]:
            if kwargs["paymentIntentId"] == INTENT_ID:
                raise service_error("ThrottlingException")
            return {
                "paymentIntent": {**intent(**PAID), "paymentIntentId": OTHER_INTENT_ID}
            }

        client.get_payment_intent.side_effect = get_payment_intent
        result = resume(agent, "completed", intent_id=OTHER_INTENT_ID)

        assert result["outcome"] == "completed"
        assert result["paymentIntentId"] == OTHER_INTENT_ID
        checkouts = agent.get_state(THREAD).values["agentcore_payments_checkouts"]
        assert checkouts == {INTENT_ID: "cancelled", OTHER_INTENT_ID: "completed"}

    @pytest.mark.parametrize("reported", ["completed", "cancelled"])
    @pytest.mark.parametrize("status", ["CANCELLED", "FAILED", "PAYMENT_DECLINED"])
    def test_closed_since_lets_a_new_checkout_start(
        self, client: MagicMock, status: str, reported: str
    ) -> None:
        agent = self.unknown_then_retry(client, reported=reported)
        client.cancel_payment_intent.reset_mock()
        next_create_returns(client, OTHER_INTENT_ID)
        reads(client, status=status)

        out = say(agent, "try again")

        client.cancel_payment_intent.assert_not_called()
        assert out["__interrupt__"][0].value["payment_intent_id"] == OTHER_INTENT_ID

    def test_error_reading_after_resume_is_unknown(self, client: MagicMock) -> None:
        agent = checkout_agent(_make_middleware(client))
        pause(agent)
        client.get_payment_intent.side_effect = RuntimeError("token_provider failed")

        result = resume(agent, "completed")

        assert result["outcome"] == "unknown"
        assert "Do not start a new checkout" in result["error"]


class TestNoSecondCheckoutForTheSameOrder:
    """The buyer isn't shown a second checkout for an order they already paid, and a
    result meant for one checkout is never applied to another."""

    def test_paid_checkout_blocks_another_in_the_same_run(
        self, client: MagicMock
    ) -> None:
        responses = [
            tool_call("create_checkout", CART, "call_1"),
            tool_call("create_checkout", CART, "call_2"),  # the model tries again
            AIMessage("ok"),
        ]
        agent = _make_agent(_make_middleware(client), responses)
        pause(agent)
        reads(client, **PAID)
        next_create_returns(client, OTHER_INTENT_ID)

        out = agent.invoke(Command(resume=for_intent("completed")), THREAD)

        assert not out.get("__interrupt__")
        assert "may have been paid" in tool_result(out)["error"]
        client.create_payment_intent.assert_called_once()

    def test_earlier_checkout_found_paid_blocks_a_retry_in_the_same_run(
        self, client: MagicMock
    ) -> None:
        responses = [
            tool_call("create_checkout", CART, "call_1"),
            AIMessage("ok"),
            tool_call("create_checkout", CART, "call_2"),
            tool_call("create_checkout", CART, "call_3"),  # retries after the stop
            AIMessage("ok"),
        ]
        agent = _make_agent(_make_middleware(client), responses)
        reads(client, **AT_PAYMENT_FORM)
        pause(agent)
        assert resume(agent, "completed")["outcome"] == "unknown"
        reads(client, **PAID)  # the backend reconciled the payment
        next_create_returns(client, OTHER_INTENT_ID)

        out = say(agent, "try again")

        assert not out.get("__interrupt__")
        assert "may have been paid" in tool_result(out)["error"]
        client.create_payment_intent.assert_called_once()

    def test_new_buyer_message_allows_another_checkout(self, client: MagicMock) -> None:
        responses = [
            tool_call("create_checkout", CART, "call_1"),
            AIMessage("Paid!"),
            tool_call("create_checkout", CART, "call_2"),
            AIMessage("ok"),
        ]
        agent = _make_agent(_make_middleware(client), responses)
        pause(agent)
        reads(client, **PAID)
        assert resume(agent, "completed")["outcome"] == "completed"
        next_create_returns(client, OTHER_INTENT_ID)

        out = say(agent, "I'd like one more")

        assert out["__interrupt__"][0].value["payment_intent_id"] == OTHER_INTENT_ID

    async def test_new_buyer_message_allows_another_checkout_async(
        self, client: MagicMock
    ) -> None:
        responses = [
            tool_call("create_checkout", CART, "call_1"),
            AIMessage("Paid!"),
            tool_call("create_checkout", CART, "call_2"),
            AIMessage("ok"),
        ]
        agent = _make_agent(_make_middleware(client), responses)
        await agent.ainvoke({"messages": [{"role": "user", "content": "buy"}]}, THREAD)
        reads(client, **PAID)
        await agent.ainvoke(Command(resume=for_intent("completed")), THREAD)
        next_create_returns(client, OTHER_INTENT_ID)

        out = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "one more"}]}, THREAD
        )

        assert out["__interrupt__"][0].value["payment_intent_id"] == OTHER_INTENT_ID

    def test_new_run_without_a_buyer_message_allows_another_checkout(
        self, client: MagicMock
    ) -> None:
        """For example, runs the app starts itself."""
        responses = [
            tool_call("create_checkout", CART, "call_1"),
            AIMessage("Paid!"),
            tool_call("create_checkout", CART, "call_2"),
            AIMessage("ok"),
        ]
        agent = _make_agent(_make_middleware(client), responses)
        app_input = {"messages": [{"role": "system", "content": "Check out the cart."}]}
        agent.invoke(app_input, THREAD)
        reads(client, **PAID)
        assert resume(agent, "completed")["outcome"] == "completed"
        next_create_returns(client, OTHER_INTENT_ID)

        out = agent.invoke(app_input, THREAD)

        assert out["__interrupt__"][0].value["payment_intent_id"] == OTHER_INTENT_ID

    def test_unpaid_checkout_allows_a_retry_in_the_same_run(
        self, client: MagicMock
    ) -> None:
        responses = [
            tool_call("create_checkout", CART, "call_1"),
            tool_call("create_checkout", CART, "call_2"),
            AIMessage("ok"),
        ]
        agent = _make_agent(_make_middleware(client), responses)
        pause(agent)
        next_create_returns(client, OTHER_INTENT_ID)

        out = agent.invoke(Command(resume=for_intent("cancelled")), THREAD)

        assert out["__interrupt__"][0].value["payment_intent_id"] == OTHER_INTENT_ID

    @pytest.mark.parametrize("payment_intent_id", [INTENT_ID, f" {INTENT_ID} "])
    def test_result_for_this_checkout_is_applied(
        self, client: MagicMock, payment_intent_id: str
    ) -> None:
        agent = checkout_agent(_make_middleware(client))
        pause(agent)
        reads(client, **PAID)

        result = resume(
            agent, {"status": "completed", "payment_intent_id": payment_intent_id}
        )

        assert result["outcome"] == "completed"

    @pytest.mark.parametrize("status", ["completed", "cancelled"])
    def test_result_for_another_checkout_pauses_again(
        self, client: MagicMock, status: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """For example, a repeated delivery of an earlier checkout's result. It can't
        cancel this checkout, which the buyer may be paying, or report it as paid, and
        this checkout's own result still applies when it arrives. The other ID may be
        from another thread, so it isn't recorded either."""
        agent = checkout_agent(_make_middleware(client))
        pause(agent)
        reads(client, **AT_PAYMENT_FORM)

        with caplog.at_level(logging.WARNING):
            out = agent.invoke(
                Command(
                    resume={"status": status, "payment_intent_id": OTHER_INTENT_ID}
                ),
                THREAD,
            )

        assert out["__interrupt__"][0].value["payment_intent_id"] == INTENT_ID
        assert "ignoring it and pausing again" in caplog.text
        client.get_payment_intent.assert_not_called()
        client.cancel_payment_intent.assert_not_called()
        values = agent.get_state(THREAD).values
        assert values["agentcore_payments_checkouts"] == {INTENT_ID: "awaiting_payment"}
        assert not values.get(checkout_tools.PAID_IN_RUN_STATE_KEY)

        reads(client, **PAID)
        assert resume(agent)["outcome"] == "completed"

    @pytest.mark.parametrize(
        "value",
        [
            "completed",
            {"status": "completed"},
            {"status": "completed", "payment_intent_id": ""},
            {"status": "completed", "payment_intent_id": None},
            "cancelled",
            {"status": "cancelled"},
        ],
    )
    def test_result_without_a_payment_intent_id_is_not_applied(
        self, client: MagicMock, value: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Without the ID, the result can't be tied to this checkout: it may be from a
        page left open after its own checkout ended."""
        agent = checkout_agent(_make_middleware(client))
        pause(agent)
        reads(client, **PAID)

        with caplog.at_level(logging.WARNING):
            result = tool_result(agent.invoke(Command(resume=value), THREAD))

        assert result["outcome"] == "unknown"
        assert result["paymentIntentId"] == INTENT_ID
        client.get_payment_intent.assert_not_called()
        client.cancel_payment_intent.assert_not_called()
        values = agent.get_state(THREAD).values
        reported_paid = "completed" in json.dumps(value)
        recorded = "unknown_after_payment" if reported_paid else "unknown"
        assert values["agentcore_payments_checkouts"] == {INTENT_ID: recorded}
        assert bool(values.get(checkout_tools.PAID_IN_RUN_STATE_KEY)) is reported_paid
        assert "without a payment_intent_id" in caplog.text

    async def test_result_for_another_checkout_pauses_again_async(
        self, client: MagicMock
    ) -> None:
        agent = checkout_agent(_make_middleware(client))
        await agent.ainvoke({"messages": [{"role": "user", "content": "buy"}]}, THREAD)

        out = await agent.ainvoke(
            Command(resume=for_intent("completed", OTHER_INTENT_ID)), THREAD
        )

        assert out["__interrupt__"][0].value["payment_intent_id"] == INTENT_ID
        client.get_payment_intent.assert_not_called()
        client.cancel_payment_intent.assert_not_called()
        reads(client, **PAID)
        done = await agent.ainvoke(Command(resume=for_intent("completed")), THREAD)
        assert tool_result(done)["outcome"] == "completed"

    async def test_result_without_a_payment_intent_id_is_not_applied_async(
        self, client: MagicMock
    ) -> None:
        agent = checkout_agent(_make_middleware(client))
        await agent.ainvoke({"messages": [{"role": "user", "content": "buy"}]}, THREAD)
        reads(client, **PAID)

        out = await agent.ainvoke(Command(resume={"status": "completed"}), THREAD)

        assert tool_result(out)["outcome"] == "unknown"
        client.get_payment_intent.assert_not_called()
        client.cancel_payment_intent.assert_not_called()
        values = (await agent.aget_state(THREAD)).values
        assert values["agentcore_payments_checkouts"] == {
            INTENT_ID: "unknown_after_payment"
        }
        assert values[checkout_tools.PAID_IN_RUN_STATE_KEY] is True

    @pytest.mark.parametrize(
        ("earlier", "starts"), [(AT_PAYMENT_FORM, False), ({"status": "CREATED"}, True)]
    )
    def test_paid_result_without_an_id_is_not_cancelled_while_initiated(
        self, client: MagicMock, earlier: dict[str, Any], starts: bool
    ) -> None:
        """A result without an ID may still be for the paused checkout. If it reported
        a payment, the next checkout doesn't cancel that payment intent while it reads
        INITIATED, as a paid but unrecorded one does. A CREATED one was never paid."""
        responses = [
            tool_call("create_checkout", CART, "call_1"),
            AIMessage("ok"),
            tool_call("create_checkout", CART, "call_2"),
            AIMessage("ok"),
        ]
        agent = _make_agent(_make_middleware(client), responses)
        pause(agent)
        agent.invoke(Command(resume={"status": "completed"}), THREAD)
        reads(client, **earlier)
        next_create_returns(client, OTHER_INTENT_ID)

        out = say(agent, "try again")

        client.get_payment_intent.assert_called_once()
        if starts:
            cancelled = client.cancel_payment_intent.call_args.kwargs
            assert cancelled["paymentIntentId"] == INTENT_ID
            assert out["__interrupt__"][0].value["payment_intent_id"] == OTHER_INTENT_ID
        else:
            assert "__interrupt__" not in out
            error = tool_result(out)["error"]
            assert error == checkout_tools._EARLIER_UNCONFIRMED_MESSAGE
            client.cancel_payment_intent.assert_not_called()
            client.create_payment_intent.assert_called_once()

    def test_repeated_result_for_an_earlier_checkout_is_ignored(
        self, client: MagicMock
    ) -> None:
        """A webhook can deliver a result twice. A repeat for a checkout that already
        ended doesn't settle the checkout that is paused now."""
        responses = [
            tool_call("create_checkout", CART, "call_1"),
            tool_call("create_checkout", CART, "call_2"),  # the buyer tries again
            AIMessage("ok"),
        ]
        agent = _make_agent(_make_middleware(client), responses)
        pause(agent)
        next_create_returns(client, OTHER_INTENT_ID)
        reads_by_id(client, {INTENT_ID: {"status": "CREATED"}, OTHER_INTENT_ID: PAID})
        earlier = {"status": "cancelled", "payment_intent_id": INTENT_ID}
        paused = agent.invoke(Command(resume=earlier), THREAD)
        assert paused["__interrupt__"][0].value["payment_intent_id"] == OTHER_INTENT_ID

        repeated = agent.invoke(Command(resume=earlier), THREAD)

        assert (
            repeated["__interrupt__"][0].value["payment_intent_id"] == OTHER_INTENT_ID
        )
        assert resume(agent, intent_id=OTHER_INTENT_ID)["outcome"] == "completed"
        checkouts = agent.get_state(THREAD).values["agentcore_payments_checkouts"]
        assert checkouts == {INTENT_ID: "cancelled", OTHER_INTENT_ID: "completed"}
        client.cancel_payment_intent.assert_called_once()

    def test_paused_checkout_is_read_before_a_new_one(self, client: MagicMock) -> None:
        """After a result without an ID, the paused checkout is read again before
        another one starts."""
        responses = [
            tool_call("create_checkout", CART, "call_1"),
            AIMessage("ok"),
            tool_call("create_checkout", CART, "call_2"),
            AIMessage("ok"),
        ]
        agent = _make_agent(_make_middleware(client), responses)
        pause(agent)
        agent.invoke(Command(resume={"status": "cancelled"}), THREAD)
        reads(client, **PAID)

        result = tool_result(say(agent, "did it go through?"))

        assert "has been paid" in result["error"]
        assert result["earlierCheckout"]["paymentIntentId"] == INTENT_ID
        client.get_payment_intent.assert_called_once()
        client.cancel_payment_intent.assert_not_called()
        client.create_payment_intent.assert_called_once()


def status_agent(client: MagicMock, *payment_intent_ids: str) -> Any:
    """An agent that checks out, then asks for the status of each payment ID."""
    responses = [tool_call("create_checkout", CART, "call_1"), AIMessage("ok")]
    for n, payment_intent_id in enumerate(payment_intent_ids):
        responses += [
            tool_call(
                "get_payment_intent",
                {"payment_intent_id": payment_intent_id},
                f"call_{n + 2}",
            ),
            AIMessage("ok"),
        ]
    agent = _make_agent(_make_middleware(client), responses)
    pause(agent)
    resume(agent, "cancelled")
    return agent


class TestGetPaymentIntent:
    """The read-only status tool."""

    def test_returns_summary(self, client: MagicMock) -> None:
        captures = [
            {
                "captureId": "capture-Lm2No4Pq6Rs8Tu0",
                "status": "CAPTURED",
                "partnerCaptureReference": "SENTINEL",
            }
        ]
        client.get_payment_intent.return_value = {
            "paymentIntent": intent("CAPTURED", strategy="FUTURE", captures=captures)
        }
        agent = status_agent(client, INTENT_ID)

        result = tool_result(say(agent, "status?"))

        assert result["status"] == "CAPTURED"
        assert result["lineItems"][0] == {
            "sku": "SKU-TSHIRT",
            "quantity": 2,
            "amount": {"value": "25.00", "currency": "USD"},
        }
        assert result["captures"] == [
            {
                "captureId": "capture-Lm2No4Pq6Rs8Tu0",
                "captureAmount": None,
                "status": "CAPTURED",
            }
        ]
        # Provider references never reach the model.
        assert "SENTINEL" not in json.dumps(result)
        assert client.get_payment_intent.call_args.kwargs["userId"] == "buyer-1"

    def test_payment_from_another_conversation_is_refused(
        self, client: MagicMock
    ) -> None:
        agent = status_agent(client, INTENT_ID)
        other_thread = {"configurable": {"thread_id": "thread-2"}}
        reads_before = client.get_payment_intent.call_count

        # The status question comes in a thread that didn't start this checkout.
        out = agent.invoke(
            {"messages": [{"role": "user", "content": "status?"}]}, other_thread
        )
        result = tool_result(out)

        assert "not started in this conversation" in result["error"]
        assert client.get_payment_intent.call_count == reads_before

    @pytest.mark.parametrize(
        "bad_id", ["pi_123", "", "payment-intent-short", INTENT_ID + "x"]
    )
    def test_malformed_id_never_reaches_aws(
        self, client: MagicMock, bad_id: str
    ) -> None:
        agent = status_agent(client, bad_id)
        reads_before = client.get_payment_intent.call_count

        result = tool_result(say(agent, "status?"))

        assert "not a valid payment_intent_id" in result["error"]
        assert client.get_payment_intent.call_count == reads_before

    def test_not_found_and_service_error_use_fixed_messages(
        self, client: MagicMock
    ) -> None:
        agent = status_agent(client, INTENT_ID, INTENT_ID)
        client.get_payment_intent.side_effect = [
            service_error("ResourceNotFoundException", "Payment intent not found"),
            service_error("ThrottlingException"),
        ]

        first = tool_result(say(agent, "status?"))
        assert "No payment was found" in first["error"]
        second = tool_result(say(agent, "status again?"))
        assert "payment service error" in second["error"]
        assert "arn:aws" not in second["error"]


class TestBackend:
    """Approve, initiate, authorize and capture from the merchant's backend."""

    def test_creates_the_approval_url(self, client: MagicMock) -> None:
        client.create_buyer_approval_url.return_value = {
            "buyerApprovalUrl": "https://approval.example/x"
        }

        _make_backend(client).create_buyer_approval_url(
            INTENT_ID, "https://acme.example.com", client_token="t" * 40
        )

        sent = client.create_buyer_approval_url.call_args.kwargs
        assert sent["paymentIntentId"] == INTENT_ID
        assert sent["userId"] == "buyer-1"
        assert sent["parentOrigin"] == "https://acme.example.com"
        assert sent["clientToken"] == "t" * 40

    def test_warns_without_its_own_credentials(
        self, client: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=MODULE):
            _make_backend(client)

        assert "no credentials of its own" in caplog.text
        assert "CUSTOM_JWT" in caplog.text

    def test_warns_when_its_session_would_send_the_configs_token(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            patch(f"{MODULE}.PaymentManager"),
            caplog.at_level(logging.WARNING, logger=MODULE),
        ):
            AgentCorePaymentsCheckoutBackend(
                _make_config(bearer_token="agent-jwt"), boto3_session=MagicMock()
            )

        assert "no credentials of its own" in caplog.text

    def test_own_session_does_not_warn(self, caplog: pytest.LogCaptureFixture) -> None:
        with (
            patch(f"{MODULE}.PaymentManager"),
            caplog.at_level(logging.WARNING, logger=MODULE),
        ):
            AgentCorePaymentsCheckoutBackend(_make_config(), boto3_session=MagicMock())

        assert "no credentials of its own" not in caplog.text

    def test_initiate_default_token_is_stable_per_intent(
        self, client: MagicMock
    ) -> None:
        """A page reload must not start a second provider session."""
        client.initiate_payment_intent.return_value = {
            "partnerIntentData": {"clientSecret": SECRET}
        }
        reads(client, status="CREATED", approval="BUYER_APPROVAL_CONFIRMED")
        backend = _make_backend(client)

        backend.initiate_payment_intent(INTENT_ID)
        backend.initiate_payment_intent(INTENT_ID)
        backend.initiate_payment_intent(OTHER_INTENT_ID)
        backend.initiate_payment_intent(INTENT_ID, client_token="u" * 40)

        sent = [call.kwargs for call in client.initiate_payment_intent.call_args_list]
        tokens = [kwargs["clientToken"] for kwargs in sent]
        assert tokens[0] == tokens[1] != tokens[2]
        assert len(tokens[0]) == 64 and tokens[3] == "u" * 40
        assert all(kwargs["userId"] == "buyer-1" for kwargs in sent)

    @pytest.mark.parametrize(
        "approval",
        [
            "BUYER_APPROVAL_REQUIRED",
            "BUYER_APPROVAL_IN_PROGRESS",
            "BUYER_APPROVAL_REJECTED",
            "BUYER_APPROVAL_EXPIRED",
            None,
        ],
    )
    def test_initiate_requires_buyer_approval(
        self, client: MagicMock, approval: str | None
    ) -> None:
        """The provider session never starts for an order the buyer didn't approve."""
        reads(client, status="CREATED", approval=approval)
        backend = _make_backend(client)

        with pytest.raises(BuyerApprovalNotConfirmedError) as raised:
            backend.initiate_payment_intent(INTENT_ID)

        assert isinstance(raised.value, PaymentError)
        assert raised.value.code == "BuyerApprovalNotConfirmed"
        assert str(approval) in str(raised.value)
        assert client.get_payment_intent.call_args.kwargs["userId"] == "buyer-1"
        client.initiate_payment_intent.assert_not_called()

    def test_initiate_after_approval_reads_then_starts(self, client: MagicMock) -> None:
        reads(client, status="CREATED", approval="BUYER_APPROVAL_CONFIRMED")
        client.initiate_payment_intent.return_value = {
            "partnerIntentData": {"clientSecret": SECRET}
        }

        result = _make_backend(client).initiate_payment_intent(INTENT_ID)

        assert result["partnerIntentData"]["clientSecret"] == SECRET
        client.get_payment_intent.assert_called_once()
        client.initiate_payment_intent.assert_called_once()

    def test_authorize_default_token_is_stable_per_intent(
        self, client: MagicMock
    ) -> None:
        """A retried authorization must not authorize twice."""
        backend = _make_backend(client)

        result = backend.authorize_payment_intent(INTENT_ID)
        backend.authorize_payment_intent(INTENT_ID)
        backend.authorize_payment_intent(OTHER_INTENT_ID)

        assert result["paymentIntent"]["status"] == "CAPTURED"
        assert result["capture"]["status"] == "CAPTURED"
        sent = [call.kwargs for call in client.authorize_payment_intent.call_args_list]
        assert sent[0]["clientToken"] == sent[1]["clientToken"]
        assert sent[0]["clientToken"] != sent[2]["clientToken"]
        initiate_token = checkout_tools._derive_client_token(
            _make_config(), INTENT_ID, "initiate"
        )
        assert sent[0]["clientToken"] != initiate_token
        assert sent[0]["userId"] == "buyer-1"

    def test_errors_reach_the_backend(self, client: MagicMock) -> None:
        client.authorize_payment_intent.side_effect = PARTNER_CONFLICT

        with pytest.raises(PaymentError) as raised:
            _make_backend(client).authorize_payment_intent(INTENT_ID)
        assert raised.value.code == "ConflictException"

    def _authorized(
        self, client: MagicMock, captures: list[dict[str, Any]] | None = None
    ) -> AgentCorePaymentsCheckoutBackend:
        held = intent(
            "AUTHORIZED",
            strategy="FUTURE",
            authorizedAmount={"value": "50.00", "currency": "USD"},
        )
        if captures is not None:
            held["captures"] = captures
        client.get_payment_intent.return_value = {"paymentIntent": held}
        client.capture_payment_intent.return_value = {
            "paymentIntent": intent("CAPTURED", strategy="FUTURE"),
            "capture": {
                "captureId": "capture-Lm2No4Pq6Rs8Tu0",
                "captureAmount": {"value": "50.00", "currency": "USD"},
                "status": "CAPTURED",
            },
        }
        return _make_backend(client, capture_strategy="FUTURE")

    def test_capture_takes_the_full_amount_with_a_retry_safe_token(
        self, client: MagicMock
    ) -> None:
        backend = self._authorized(client)

        result = backend.capture_payment_intent(INTENT_ID)
        backend.capture_payment_intent(INTENT_ID)  # a retry after an ambiguous error

        assert result["capture"]["status"] == "CAPTURED"
        sent = [call.kwargs for call in client.capture_payment_intent.call_args_list]
        assert "captureAmount" not in sent[0]  # the remaining authorized amount
        assert sent[0]["userId"] == "buyer-1"
        assert sent[0]["clientToken"] == sent[1]["clientToken"]
        held = client.get_payment_intent.return_value["paymentIntent"]
        expected = checkout_tools._capture_token(backend.config, held)
        assert sent[0]["clientToken"] == expected

    def test_retrying_a_pending_capture_reuses_its_token(
        self, client: MagicMock
    ) -> None:
        first = checkout_tools._capture_token(_make_config(), intent("AUTHORIZED"))
        backend = self._authorized(
            client, captures=[{"captureId": "c1", "status": "CAPTURE_PENDING"}]
        )

        backend.capture_payment_intent(INTENT_ID)

        sent = client.capture_payment_intent.call_args.kwargs
        assert sent["clientToken"] == first

    def test_retry_after_a_capture_succeeded_returns_it(
        self, client: MagicMock
    ) -> None:
        """A new token would ask AgentCore for a second capture, which it refuses."""
        done = {"captureId": "capture-Lm2No4Pq6Rs8Tu0", "status": "CAPTURED"}
        backend = self._authorized(client)
        client.get_payment_intent.return_value = {
            "paymentIntent": intent("CAPTURED", strategy="FUTURE", captures=[done])
        }

        result = backend.capture_payment_intent(INTENT_ID)

        assert result["capture"] == done
        assert result["paymentIntent"]["status"] == "CAPTURED"
        client.capture_payment_intent.assert_not_called()

    def test_capture_with_own_token_skips_the_read(self, client: MagicMock) -> None:
        backend = self._authorized(client)

        backend.capture_payment_intent(INTENT_ID, client_token="c" * 40)

        client.get_payment_intent.assert_not_called()
        sent = client.capture_payment_intent.call_args.kwargs
        assert sent["clientToken"] == "c" * 40


def limited_agent(client: MagicMock, **limit: int) -> Any:
    """An agent with a model call limit listed before the checkout middleware."""
    limiter: Any = ModelCallLimitMiddleware(**limit, exit_behavior="end")
    return create_agent(
        model=ScriptedModel(
            responses=[tool_call("create_checkout", CART), AIMessage("ok")]
        ),
        tools=[],
        middleware=[limiter, _make_middleware(client)],
        checkpointer=InMemorySaver(),
    )


class TestPauseAfterTheCheckoutIsSaved:
    """create_checkout records the checkout before the run pauses, so a new message
    while the buyer pays can't leave the payment intent untracked or start a second
    checkout."""

    def test_checkout_is_recorded_before_the_pause(self, client: MagicMock) -> None:
        agent = checkout_agent(_make_middleware(client))

        paused = pause(agent)

        assert paused["__interrupt__"][0].value["payment_intent_id"] == INTENT_ID
        values = agent.get_state(THREAD).values
        assert values["agentcore_payments_checkouts"] == {INTENT_ID: "awaiting_payment"}
        assert (
            values[checkout_tools.PENDING_STATE_KEY]["payment_intent_id"] == INTENT_ID
        )

    def test_new_message_while_paused_pauses_on_the_same_checkout(
        self, client: MagicMock
    ) -> None:
        model = ScriptedModel(
            responses=[tool_call("create_checkout", CART), AIMessage("Paid, thanks!")]
        )
        agent = create_agent(
            model=model,
            tools=[],
            middleware=[_make_middleware(client)],
            checkpointer=InMemorySaver(),
        )
        pause(agent)

        again = say(agent, "check out again")

        assert again["__interrupt__"][0].value["payment_intent_id"] == INTENT_ID
        assert model.index == 1  # the model didn't run, so it couldn't check out again
        client.create_payment_intent.assert_called_once()
        client.cancel_payment_intent.assert_not_called()

        reads(client, **PAID)
        done = agent.invoke(Command(resume=for_intent("completed")), THREAD)

        assert "__interrupt__" not in done
        assert done["messages"][-1].content == "Paid, thanks!"
        values = agent.get_state(THREAD).values
        assert values["agentcore_payments_checkouts"] == {INTENT_ID: "completed"}
        assert not values.get(checkout_tools.PENDING_STATE_KEY)
        client.create_payment_intent.assert_called_once()

    async def test_new_message_while_paused_pauses_on_the_same_checkout_async(
        self, client: MagicMock
    ) -> None:
        model = ScriptedModel(
            responses=[tool_call("create_checkout", CART), AIMessage("ok")]
        )
        agent: Any = create_agent(
            model=model,
            tools=[],
            middleware=[_make_middleware(client)],
            checkpointer=InMemorySaver(),
        )
        user = {"messages": [{"role": "user", "content": "buy"}]}
        await agent.ainvoke(user, THREAD)

        again = await agent.ainvoke(user, THREAD)

        assert again["__interrupt__"][0].value["payment_intent_id"] == INTENT_ID
        assert model.index == 1  # the model didn't run, so it couldn't check out again
        client.cancel_payment_intent.assert_not_called()
        reads(client, **PAID)
        done = await agent.ainvoke(Command(resume=for_intent("completed")), THREAD)
        assert tool_result(done)["outcome"] == "completed"
        client.create_payment_intent.assert_called_once()

    def test_subagent_with_its_own_checkpointer_pauses_on_the_same_checkout(
        self, client: MagicMock
    ) -> None:
        """A checkout agent called from another agent's tool keeps its checkouts
        between calls when compiled with ``checkpointer=True``."""
        child_model = ScriptedModel(
            responses=[tool_call("create_checkout", CART), AIMessage("Paid!")]
        )
        child: Any = create_agent(
            model=child_model,
            tools=[],
            middleware=[_make_middleware(client)],
            checkpointer=True,
        )

        @tool
        def shop(request: str) -> str:
            """Hand the purchase to the checkout agent."""
            out = child.invoke({"messages": [{"role": "user", "content": request}]})
            return str(out["messages"][-1].content)

        parent: Any = create_agent(
            model=ScriptedModel(
                responses=[
                    tool_call("shop", {"request": "buy"}, "p1"),
                    tool_call("shop", {"request": "buy again"}, "p2"),
                    AIMessage("Done."),
                ]
            ),
            tools=[shop],
            checkpointer=InMemorySaver(),
        )
        pause(parent)

        again = say(parent, "the page didn't load, try again")

        assert again["__interrupt__"][0].value["payment_intent_id"] == INTENT_ID
        assert child_model.index == 1  # the child's model didn't run again
        client.create_payment_intent.assert_called_once()
        reads(client, **PAID)
        done = parent.invoke(Command(resume=for_intent("completed")), THREAD)
        assert "__interrupt__" not in done
        assert done["messages"][-1].content == "Done."
        client.create_payment_intent.assert_called_once()
        client.cancel_payment_intent.assert_not_called()

    @pytest.mark.parametrize("limit", [{"run_limit": 1}, {"thread_limit": 1}])
    def test_pauses_when_another_middleware_ends_the_run(
        self, client: MagicMock, limit: dict[str, int]
    ) -> None:
        """A middleware listed first can end the run before the model runs again, so
        the pause before the model is skipped. The run pauses before it ends."""
        agent = limited_agent(client, **limit)

        paused = pause(agent)

        assert paused["__interrupt__"][0].value["payment_intent_id"] == INTENT_ID
        again = say(agent, "where is my payment page?")
        assert again["__interrupt__"][0].value["payment_intent_id"] == INTENT_ID
        reads(client, **PAID)
        done = agent.invoke(Command(resume=for_intent("completed")), THREAD)
        assert "__interrupt__" not in done
        assert tool_result(done)["outcome"] == "completed"
        values = agent.get_state(THREAD).values
        assert values["agentcore_payments_checkouts"] == {INTENT_ID: "completed"}
        assert not values.get(checkout_tools.PENDING_STATE_KEY)
        client.create_payment_intent.assert_called_once()

    async def test_pauses_when_another_middleware_ends_the_run_async(
        self, client: MagicMock
    ) -> None:
        agent = limited_agent(client, run_limit=1)
        user = {"messages": [{"role": "user", "content": "buy"}]}

        paused = await agent.ainvoke(user, THREAD)

        assert paused["__interrupt__"][0].value["payment_intent_id"] == INTENT_ID
        reads(client, **PAID)
        done = await agent.ainvoke(Command(resume=for_intent("completed")), THREAD)
        assert tool_result(done)["outcome"] == "completed"
        client.create_payment_intent.assert_called_once()

    @pytest.mark.parametrize("hitl_first", [False, True])
    def test_works_with_human_approval_of_the_checkout(
        self, client: MagicMock, hitl_first: bool
    ) -> None:
        hitl = HumanInTheLoopMiddleware(interrupt_on={"create_checkout": True})
        checkout = _make_middleware(client)
        middleware: list[Any] = [hitl, checkout] if hitl_first else [checkout, hitl]
        agent = create_agent(
            model=ScriptedModel(
                responses=[tool_call("create_checkout", CART), AIMessage("Paid!")]
            ),
            tools=[],
            middleware=middleware,
            checkpointer=InMemorySaver(),
        )
        pause(agent)  # the human reviews the tool call
        client.create_payment_intent.assert_not_called()

        paused = agent.invoke(
            Command(resume={"decisions": [{"type": "approve"}]}), THREAD
        )

        assert paused["__interrupt__"][0].value["payment_intent_id"] == INTENT_ID
        reads(client, **PAID)
        done = agent.invoke(Command(resume=for_intent("completed")), THREAD)
        assert tool_result(done)["outcome"] == "completed"
        assert done["messages"][-1].content == "Paid!"
        client.create_payment_intent.assert_called_once()

    def test_checkout_alongside_structured_output_is_refused(
        self, client: MagicMock
    ) -> None:
        """The structured response ends the run, so a checkout started in the same
        step wouldn't pause for the buyer."""

        class Receipt(BaseModel):
            summary: str

        both = AIMessage(
            content="",
            tool_calls=[
                {"name": "create_checkout", "args": CART, "id": "call_1"},
                {"name": "Receipt", "args": {"summary": "ok"}, "id": "call_2"},
            ],
        )
        agent = create_agent(
            model=ScriptedModel(responses=[both, AIMessage("ok")]),
            tools=[],
            middleware=[_make_middleware(client)],
            response_format=ToolStrategy(Receipt),
            checkpointer=InMemorySaver(),
        )

        out = pause(agent)

        assert "__interrupt__" not in out
        refusal = next(
            m
            for m in out["messages"]
            if isinstance(m, ToolMessage) and m.tool_call_id == "call_1"
        )
        assert json.loads(str(refusal.content)) == {
            "error": checkout_tools._NOT_ALONE_MESSAGE
        }
        client.create_payment_intent.assert_not_called()
        assert not agent.get_state(THREAD).values.get(checkout_tools.PENDING_STATE_KEY)

    async def test_pause_and_resume_when_streaming(self, client: MagicMock) -> None:
        agent = checkout_agent(_make_middleware(client))
        user = {"messages": [{"role": "user", "content": "buy"}]}

        async for _ in agent.astream(user, THREAD, stream_mode="updates"):
            pass

        state = await agent.aget_state(THREAD)
        assert state.interrupts[0].value["payment_intent_id"] == INTENT_ID
        reads(client, **PAID)
        resumed: Command[Any] = Command(resume=for_intent("completed"))
        async for _ in agent.astream(resumed, THREAD, stream_mode="updates"):
            pass
        state = await agent.aget_state(THREAD)
        assert not state.interrupts
        assert state.values["agentcore_payments_checkouts"] == {INTENT_ID: "completed"}

    def test_run_paused_in_the_tool_with_another_call_keeps_its_checkout(
        self, client: MagicMock
    ) -> None:
        """langchain-aws 1.10.2 paused inside create_checkout and allowed other tool
        calls in the same message. After an upgrade, the tool runs again on resume,
        reuses the payment intent it created, and the run pauses again on it."""

        class PausedInTheTool(AgentCorePaymentsCheckoutMiddleware):
            """Pauses where 1.10.2 did, and allows other calls as 1.10.2 did."""

            @property
            def name(self) -> str:
                return "AgentCorePaymentsCheckoutMiddleware"

            def after_model(self, state: Any, runtime: Any) -> None:
                return None

            def wrap_tool_call(
                self, request: Any, handler: Callable[[Any], Any]
            ) -> Any:
                result = handler(request)
                if request.tool_call["name"] == "create_checkout":
                    interrupt({"paused": "in the tool"})
                return result

        saver = InMemorySaver()
        both = checkout_and_shipping()
        old: Any = _with_client(client, lambda: PausedInTheTool(_make_config()))
        create_agent(
            model=ScriptedModel(responses=[both, AIMessage("ok")]),
            tools=[lookup_shipping],
            middleware=[old],
            checkpointer=saver,
        ).invoke({"messages": [{"role": "user", "content": "buy"}]}, THREAD)
        next_create_returns(client, OTHER_INTENT_ID)  # a second create would show
        upgraded = create_agent(
            model=ScriptedModel(responses=[AIMessage("Paid!")]),
            tools=[lookup_shipping],
            middleware=[_make_middleware(client)],
            checkpointer=saver,
        )
        reads(client, **PAID)

        first = upgraded.invoke(Command(resume=for_intent("completed")), THREAD)

        assert first["__interrupt__"][0].value["payment_intent_id"] == INTENT_ID
        done = upgraded.invoke(Command(resume=for_intent("completed")), THREAD)
        results = {
            m.tool_call_id: m.content
            for m in done["messages"]
            if isinstance(m, ToolMessage)
        }
        assert json.loads(str(results["call_1"]))["outcome"] == "completed"
        assert results["call_2"] == "standard"
        assert done["messages"][-1].content == "Paid!"
        client.create_payment_intent.assert_called_once()
        client.cancel_payment_intent.assert_not_called()

    @pytest.mark.parametrize("summarizes_first", [False, True])
    @pytest.mark.parametrize("use_async", [False, True])
    async def test_history_summarized_while_paused_keeps_the_call(
        self, client: MagicMock, summarizes_first: bool, use_async: bool
    ) -> None:
        """Listed first, a summarizing middleware can replace the checkout call and its
        waiting message while the run is paused. The outcome is added with its call,
        because model providers refuse a tool result without one."""

        class Summarizes(AgentMiddleware):
            """Keeps only the newest message after a summary, as
            SummarizationMiddleware does."""

            def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
                messages = state["messages"]
                if len(messages) < 4:
                    return None
                summary = HumanMessage("Summary: the buyer started a checkout.")
                return {
                    "messages": [
                        RemoveMessage(id=REMOVE_ALL_MESSAGES),
                        summary,
                        messages[-1],
                    ]
                }

        summarizes = Summarizes()
        checkout = _make_middleware(client)
        agent = create_agent(
            model=ScriptedModel(
                responses=[tool_call("create_checkout", CART), AIMessage("Paid!")]
            ),
            tools=[],
            middleware=[summarizes, checkout]
            if summarizes_first
            else [checkout, summarizes],
            checkpointer=InMemorySaver(),
        )

        async def invoke(value: Any) -> dict[str, Any]:
            if use_async:
                return await agent.ainvoke(value, THREAD)
            return agent.invoke(value, THREAD)

        await invoke({"messages": [{"role": "user", "content": "buy"}]})
        for text in ("hello?", "still there?"):
            await invoke({"messages": [{"role": "user", "content": text}]})
        reads(client, **PAID)

        done = await invoke(Command(resume=for_intent("completed")))

        calls = [
            str(c["id"])
            for m in done["messages"]
            if isinstance(m, AIMessage)
            for c in m.tool_calls
        ]
        results = [m for m in done["messages"] if isinstance(m, ToolMessage)]
        # Every call has one result and every result its call.
        assert sorted(m.tool_call_id for m in results) == sorted(calls)
        assert done["messages"][-1].content == "Paid!"
        client.create_payment_intent.assert_called_once()
        if summarizes_first:
            restored, outcome = done["messages"][-3:-1]
            assert restored.tool_calls[0]["args"] == CART
            assert json.loads(str(outcome.content))["outcome"] == "completed"

    def test_model_sees_only_the_outcome(self, client: MagicMock) -> None:
        """The tool message saved before the pause is replaced, not followed, by the
        outcome."""
        agent = checkout_agent(_make_middleware(client))
        pause(agent)
        say(agent, "is it done?")
        reads(client, **PAID)

        done = agent.invoke(Command(resume=for_intent("completed")), THREAD)

        kinds = [type(m).__name__ for m in done["messages"]]
        assert kinds == [
            "HumanMessage",
            "AIMessage",
            "ToolMessage",
            "HumanMessage",
            "AIMessage",
        ]
        tool_messages = [m for m in done["messages"] if isinstance(m, ToolMessage)]
        assert json.loads(tool_messages[0].content)["outcome"] == "completed"  # type: ignore[arg-type]
        assert tool_messages[0].tool_call_id == "call_1"

    @pytest.mark.parametrize(
        ("earlier", "starts"),
        [({"status": "CREATED"}, True), (AT_PAYMENT_FORM, True), (PAID, False)],
    )
    def test_checkout_left_waiting_is_read_before_a_new_one(
        self, client: MagicMock, earlier: dict[str, Any], starts: bool
    ) -> None:
        """If a checkout is still recorded as waiting, for example after the app moved
        the thread past the pause, the next checkout reads it first."""
        agent = checkout_agent(_make_middleware(client))
        # Saved as the model's step: private state isn't accepted as input.
        agent.update_state(
            THREAD,
            {
                "messages": [AIMessage("Anything else?")],
                "agentcore_payments_checkouts": {OTHER_INTENT_ID: "awaiting_payment"},
            },
            as_node="model",
        )

        def get_payment_intent(**kwargs: Any) -> dict[str, Any]:
            return {
                "paymentIntent": {
                    **intent(**earlier),
                    "paymentIntentId": kwargs["paymentIntentId"],
                }
            }

        client.get_payment_intent.side_effect = get_payment_intent

        out = pause(agent)

        assert (
            client.get_payment_intent.call_args_list[0].kwargs["paymentIntentId"]
            == OTHER_INTENT_ID
        )
        if starts:
            cancelled = client.cancel_payment_intent.call_args.kwargs
            assert cancelled["paymentIntentId"] == OTHER_INTENT_ID
            assert out["__interrupt__"][0].value["payment_intent_id"] == INTENT_ID
        else:
            assert "has been paid" in tool_result(out)["error"]
            client.create_payment_intent.assert_not_called()


class TestUserIdPerRun:
    """With user_id_resolver, one agent serves many buyers."""

    def resolver_agent(self, client: MagicMock) -> tuple[Any, Any]:
        middleware = _make_middleware(
            client, user_id=None, user_id_resolver=lambda context: context["user_id"]
        )
        return middleware, checkout_agent(middleware)

    def test_each_checkout_uses_the_runs_buyer(self, client: MagicMock) -> None:
        middleware, agent = self.resolver_agent(client)
        user = {"messages": [{"role": "user", "content": "buy"}]}

        agent.invoke(user, THREAD, context={"user_id": "buyer-a"})
        # The backend resumes without the buyer's context: the checkout keeps its buyer.
        reads(client, **AT_PAYMENT_FORM)
        resume(agent, "cancelled")

        assert client.create_payment_intent.call_args.kwargs["userId"] == "buyer-a"
        assert client.get_payment_intent.call_args.kwargs["userId"] == "buyer-a"
        cancelled = client.cancel_payment_intent.call_args.kwargs
        assert cancelled["userId"] == "buyer-a"
        assert cancelled["clientToken"] == checkout_tools._derive_client_token(
            middleware.config, INTENT_ID, "cancel", user_id="buyer-a"
        )

        other_thread: Any = {"configurable": {"thread_id": "thread-2"}}
        second = checkout_agent(middleware)
        second.invoke(user, other_thread, context={"user_id": "buyer-b"})
        assert client.create_payment_intent.call_args.kwargs["userId"] == "buyer-b"

    def test_status_reads_use_the_runs_buyer(self, client: MagicMock) -> None:
        middleware = _make_middleware(
            client, user_id=None, user_id_resolver=lambda context: context["user_id"]
        )
        agent = _make_agent(
            middleware,
            [
                tool_call("create_checkout", CART, "call_1"),
                AIMessage("ok"),
                tool_call("get_payment_intent", {"payment_intent_id": INTENT_ID}, "c2"),
                AIMessage("ok"),
            ],
        )
        context = {"user_id": "buyer-a"}
        agent.invoke(
            {"messages": [{"role": "user", "content": "buy"}]}, THREAD, context=context
        )
        resume(agent, "cancelled")
        client.get_payment_intent.reset_mock()

        agent.invoke(
            {"messages": [{"role": "user", "content": "status?"}]},
            THREAD,
            context=context,
        )

        assert client.get_payment_intent.call_args.kwargs["userId"] == "buyer-a"

    @pytest.mark.parametrize("resolved", [None, "", "  ", 42, RuntimeError("no user")])
    def test_resolver_failure_starts_nothing(
        self, client: MagicMock, resolved: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        def resolver(context: Any) -> Any:
            if isinstance(resolved, Exception):
                raise resolved
            return resolved

        agent = checkout_agent(
            _make_middleware(client, user_id=None, user_id_resolver=resolver)
        )

        with caplog.at_level(logging.ERROR):
            out = pause(agent)

        assert "store error" in tool_result(out)["error"]
        assert not out.get("__interrupt__")
        client.create_payment_intent.assert_not_called()
        assert "user_id_resolver failed" in caplog.text

    def test_backend_calls_take_the_buyer(self, client: MagicMock) -> None:
        backend = _make_backend(
            client, user_id=None, user_id_resolver=lambda context: "unused"
        )
        reads(client, status="CREATED", approval="BUYER_APPROVAL_CONFIRMED")
        client.initiate_payment_intent.return_value = {"partnerIntentData": {}}
        client.create_buyer_approval_url.return_value = {"buyerApprovalUrl": "u"}

        backend.create_buyer_approval_url(
            INTENT_ID, "https://acme.example.com", user_id="buyer-b"
        )
        backend.initiate_payment_intent(INTENT_ID, user_id="buyer-b")
        backend.authorize_payment_intent(INTENT_ID, user_id="buyer-b")
        backend.capture_payment_intent(INTENT_ID, user_id="buyer-b")

        for method in (
            client.create_buyer_approval_url,
            client.get_payment_intent,
            client.initiate_payment_intent,
            client.authorize_payment_intent,
            client.capture_payment_intent,
        ):
            assert method.call_args.kwargs["userId"] == "buyer-b"
        token = client.authorize_payment_intent.call_args.kwargs["clientToken"]
        assert token == checkout_tools._derive_client_token(
            backend.config, INTENT_ID, "authorize", user_id="buyer-b"
        )

    @pytest.mark.parametrize(
        ("user_id", "error"), [(None, "Pass the buyer's user_id"), ("  ", "whitespace")]
    )
    def test_backend_needs_the_buyer_with_a_resolver(
        self, client: MagicMock, user_id: str | None, error: str
    ) -> None:
        backend = _make_backend(
            client, user_id=None, user_id_resolver=lambda context: "unused"
        )

        for call in (
            lambda: backend.create_buyer_approval_url(
                INTENT_ID, "https://acme.example.com", user_id=user_id
            ),
            lambda: backend.initiate_payment_intent(INTENT_ID, user_id=user_id),
            lambda: backend.authorize_payment_intent(INTENT_ID, user_id=user_id),
            lambda: backend.capture_payment_intent(INTENT_ID, user_id=user_id),
        ):
            with pytest.raises(ValueError, match=error):
                call()
        client.get_payment_intent.assert_not_called()

    def test_token_for_a_buyer_matches_a_config_for_that_buyer(self) -> None:
        """Tokens don't change for apps that set user_id in the config."""
        derive = checkout_tools._derive_client_token
        assert derive(_make_config(), "a", user_id="buyer-2") == derive(
            _make_config(user_id="buyer-2"), "a"
        )
        assert derive(_make_config(), "a", user_id="buyer-2") != derive(
            _make_config(), "a"
        )

    def test_tokens_match_a_config_for_that_buyer(self) -> None:
        """Every token for a resolved buyer is the one a config with that fixed
        user_id sends, and differs for another buyer."""

        def sent_tokens(overrides: dict[str, Any], **call: Any) -> list[str]:
            dp = make_client()
            checkout = tool_call("create_checkout", CART)
            checkout.id = "ai-1"  # the create token covers the message that asked
            agent = _make_agent(
                _make_middleware(dp, **overrides), [checkout, AIMessage("ok")]
            )
            agent.invoke(
                {"messages": [{"role": "user", "content": "buy"}]},
                THREAD,
                context=call.get("context"),
            )
            backend = _make_backend(dp, **overrides)
            reads(dp, status="CREATED", approval="BUYER_APPROVAL_CONFIRMED")
            dp.initiate_payment_intent.return_value = {"partnerIntentData": {}}
            backend.initiate_payment_intent(INTENT_ID, user_id=call.get("user_id"))
            backend.authorize_payment_intent(INTENT_ID, user_id=call.get("user_id"))
            backend.capture_payment_intent(INTENT_ID, user_id=call.get("user_id"))
            return [
                method.call_args.kwargs["clientToken"]
                for method in (
                    dp.create_payment_intent,
                    dp.initiate_payment_intent,
                    dp.authorize_payment_intent,
                    dp.capture_payment_intent,
                )
            ]

        resolver = {"user_id": None, "user_id_resolver": lambda c: c["user_id"]}
        resolved = sent_tokens(
            resolver, context={"user_id": "buyer-a"}, user_id="buyer-a"
        )

        assert resolved == sent_tokens({"user_id": "buyer-a"})
        other = sent_tokens({"user_id": "buyer-b"})
        assert all(a != b for a, b in zip(resolved, other, strict=True))

    def test_earlier_checkout_is_read_as_the_runs_buyer(
        self, client: MagicMock
    ) -> None:
        middleware = _make_middleware(
            client, user_id=None, user_id_resolver=lambda context: context["user_id"]
        )
        agent = _make_agent(
            middleware,
            [
                tool_call("create_checkout", CART, "call_1"),
                AIMessage("ok"),
                tool_call("create_checkout", CART, "call_2"),
                AIMessage("ok"),
            ],
        )
        context = {"user_id": "buyer-a"}
        user = {"messages": [{"role": "user", "content": "buy"}]}
        agent.invoke(user, THREAD, context=context)
        agent.invoke(Command(resume={"status": "cancelled"}), THREAD, context=context)
        reads(client, **PAID)

        out = agent.invoke(user, THREAD, context=context)

        assert "has been paid" in tool_result(out)["error"]
        assert client.get_payment_intent.call_args.kwargs["userId"] == "buyer-a"

    def test_resolver_failure_fails_a_status_read_safely(
        self, client: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        """For example, an app that resumes or continues without the run's context."""
        middleware = _make_middleware(
            client, user_id=None, user_id_resolver=lambda context: context["user_id"]
        )
        agent = _make_agent(
            middleware,
            [
                tool_call("create_checkout", CART, "call_1"),
                AIMessage("ok"),
                tool_call("get_payment_intent", {"payment_intent_id": INTENT_ID}, "c2"),
                AIMessage("ok"),
            ],
        )
        agent.invoke(
            {"messages": [{"role": "user", "content": "buy"}]},
            THREAD,
            context={"user_id": "buyer-a"},
        )
        resume(agent, "cancelled")
        client.get_payment_intent.reset_mock()

        with caplog.at_level(logging.ERROR):
            out = say(agent, "status?")

        assert tool_result(out) == {"error": checkout_tools._READ_FAILED_MESSAGE}
        client.get_payment_intent.assert_not_called()
        assert "user_id_resolver failed" in caplog.text

    @pytest.mark.filterwarnings("ignore::DeprecationWarning")
    def test_deprecated_approval_url_takes_the_buyer(self, client: MagicMock) -> None:
        """The deprecation warning is tested once, because it's only emitted once."""
        middleware = _make_middleware(
            client, user_id=None, user_id_resolver=lambda context: "unused"
        )
        client.create_buyer_approval_url.return_value = {"buyerApprovalUrl": "u"}

        middleware.create_buyer_approval_url(
            INTENT_ID, "https://acme.example.com", user_id="buyer-b"
        )

        assert client.create_buyer_approval_url.call_args.kwargs["userId"] == "buyer-b"
        with pytest.raises(ValueError, match="Pass the buyer's user_id"):
            middleware.create_buyer_approval_url(INTENT_ID, "https://acme.example.com")
