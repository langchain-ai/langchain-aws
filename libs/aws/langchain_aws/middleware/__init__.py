"""Middleware for LangChain AWS integrations."""

from langchain_aws.middleware.prompt_caching import BedrockPromptCachingMiddleware

__all__ = [
    "BedrockPromptCachingMiddleware",
]

# AgentCore Payments checkout needs the `payments` extra (bedrock-agentcore 1.30.0 or
# later), so an install without it skips these exports, as in `langchain_aws.tools`.
try:
    from langchain_aws.middleware.agentcore_payments_checkout import (  # noqa: F401
        CHECKOUT_INTERRUPT_TYPE,
        AgentCorePaymentsCheckoutBackend,
        AgentCorePaymentsCheckoutConfig,
        AgentCorePaymentsCheckoutMiddleware,
        BuyerApprovalNotConfirmedError,
        CheckoutItem,
    )

    __all__.extend(
        [
            "CHECKOUT_INTERRUPT_TYPE",
            "AgentCorePaymentsCheckoutBackend",
            "AgentCorePaymentsCheckoutConfig",
            "AgentCorePaymentsCheckoutMiddleware",
            "BuyerApprovalNotConfirmedError",
            "CheckoutItem",
        ]
    )
except ImportError:
    pass
