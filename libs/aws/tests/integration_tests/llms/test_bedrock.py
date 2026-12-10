import pytest

from langchain_aws import BedrockLLM

MODELS = [
    "us.amazon.nova-2-lite-v1:0",
    "us.amazon.ergo-1.0",
    "openai.gpt-oss-120b-1:0",
    "qwen.qwen3-32b-v1:0",
]


@pytest.mark.parametrize("model", MODELS)
def test_bedrock_llm(model: str) -> None:
    llm = BedrockLLM(model=model, max_tokens=200)  # type: ignore[call-arg]
    response = llm.invoke("Hello")
    assert isinstance(response, str)
    assert len(response) > 0


@pytest.mark.parametrize("model", MODELS)
def test_bedrock_llm_stream(model: str) -> None:
    llm = BedrockLLM(model=model, max_tokens=200)  # type: ignore[call-arg]
    response = "".join(llm.stream("Hello"))
    assert len(response) > 0
