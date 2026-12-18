import json
import httpx
import pytest

from pydantic import SecretStr, ValidationError

from app.schemas.llm import (
    LLMMessage,
    LLMRequest,
    ToolDefinition,
    ToolCall,
    TokenUsage,
)
from app.services.llm_config import (
    LLMConfig,
    LLMConfigurationError,
    load_llm_config,
)
from app.services.llm_provider import (
    OpenAIHTTPProvider,
    LLMProviderError,
)


def config(**kwargs):
    return LLMConfig(
        model="test-model",
        api_key=SecretStr("test-secret"),
        **kwargs,
    )


def request(**kwargs):
    return LLMRequest(
        messages=(
            LLMMessage(role="user", content="Analyze sales"),
        ),
        **kwargs,
    )


def response(message=None, finish="stop"):
    return {
        "choices": [{
            "message": message or {
                "role": "assistant",
                "content": "Analysis complete",
            },
            "finish_reason": finish,
        }],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
    }


def provider(handler, **kwargs):
    return OpenAIHTTPProvider(
        config(**kwargs),
        transport=httpx.MockTransport(handler),
    )


def test_text_response():
    def handler(req):
        assert req.method == "POST"
        assert req.url.host == "api.openai.com"
        assert req.headers["Authorization"] == "Bearer test-secret"
        body = json.loads(req.content)
        assert body["model"] == "test-model"
        assert body["max_completion_tokens"] == 1024
        assert body["stream"] is False
        return httpx.Response(200, json=response())

    result = provider(handler).complete(request())
    assert result.message.content == "Analysis complete"
    assert result.usage.total_tokens == 15


def test_tool_call_response():
    tool = ToolDefinition(
        name="summarize",
        description="Summarize a numerical column",
        parameters_json='{"type":"object"}',
    )

    def handler(req):
        body = json.loads(req.content)
        assert body["tools"][0]["function"]["name"] == "summarize"
        return httpx.Response(200, json=response({
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "summarize",
                    "arguments": '{"column":"Sales"}',
                },
            }],
        }, "tool_calls"))

    result = provider(handler).complete(request(tools=(tool,)))
    call = result.message.tool_calls[0]
    assert call.parse_arguments() == {"column": "Sales"}


@pytest.mark.parametrize("code", [301, 400, 401, 403, 429, 500, 503])
def test_http_failure(code):
    def handler(req):
        return httpx.Response(code, text="private-provider-detail")

    with pytest.raises(LLMProviderError) as error:
        provider(handler).complete(request())

    assert str(code) in str(error.value)
    assert "private-provider-detail" not in str(error.value)
    assert "test-secret" not in str(error.value)


def test_timeout():
    def handler(req):
        raise httpx.ReadTimeout("private-detail")

    with pytest.raises(LLMProviderError, match="timed out"):
        provider(handler).complete(request())


def test_transport_error():
    def handler(req):
        raise httpx.ConnectError("private-detail")

    with pytest.raises(LLMProviderError, match="transport failure"):
        provider(handler).complete(request())


@pytest.mark.parametrize("payload", [
    b"not-json",
    b"[]",
    b'{"choices":[]}',
    b'{"choices":[],"choices":[]}',
    b'{"value":NaN}',
])
def test_invalid_response(payload):
    with pytest.raises(LLMProviderError, match="Invalid provider response"):
        provider(
            lambda req: httpx.Response(200, content=payload)
        ).complete(request())


def test_response_limit():
    with pytest.raises(LLMProviderError, match="Response exceeds"):
        provider(
            lambda req: httpx.Response(200, content=b"x" * 2048),
            max_response_bytes=1024,
        ).complete(request())


def test_request_limit():
    def handler(req):
        pytest.fail("Oversized request must not be sent")

    req = LLMRequest(messages=(
        LLMMessage(role="user", content="x" * 2048),
    ))

    with pytest.raises(LLMProviderError, match="Request exceeds"):
        provider(handler, max_request_bytes=1024).complete(req)


@pytest.mark.parametrize("arguments", [
    "[]",
    '{"a":1,"a":2}',
    '{"a":NaN}',
    '{"a":1e999}',
    "invalid",
])
def test_invalid_tool_arguments(arguments):
    call = ToolCall(
        id="call_1",
        name="summarize",
        arguments_json=arguments,
    )
    with pytest.raises(ValueError):
        call.parse_arguments()


def test_missing_configuration(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    with pytest.raises(LLMConfigurationError):
        load_llm_config(env_path=tmp_path / ".env")


def test_environment_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    result = load_llm_config(env_path=tmp_path / ".env")
    assert result.model == "test-model"
    assert "test-secret" not in repr(result)
    assert "test-secret" not in result.model_dump_json()


def test_invalid_usage():
    with pytest.raises(ValidationError):
        TokenUsage(
            input_tokens=10,
            output_tokens=5,
            total_tokens=99,
        )


def test_duplicate_tools():
    tool = ToolDefinition(
        name="summarize",
        description="Summarize",
        parameters_json='{"type":"object"}',
    )

    with pytest.raises(ValidationError):
        request(tools=(tool, tool))


def test_unresolved_tool_call():
    call = ToolCall(
        id="call_1",
        name="summarize",
        arguments_json="{}",
    )

    with pytest.raises(ValidationError):
        LLMRequest(messages=(
            LLMMessage(role="user", content="Analyze"),
            LLMMessage(role="assistant", tool_calls=(call,)),
            LLMMessage(role="user", content="Continue"),
        ))


def test_tool_result_round_trip():
    call = ToolCall(
        id="call_1",
        name="summarize",
        arguments_json="{}",
    )

    req = LLMRequest(messages=(
        LLMMessage(role="user", content="Analyze"),
        LLMMessage(role="assistant", tool_calls=(call,)),
        LLMMessage(
            role="tool",
            tool_call_id="call_1",
            content='{"total":258000}',
        ),
    ))

    def handler(http_request):
        messages = json.loads(http_request.content)["messages"]
        assert messages[-1]["tool_call_id"] == "call_1"
        assert messages[1]["tool_calls"][0]["id"] == "call_1"
        return httpx.Response(200, json=response())

    assert provider(handler).complete(req).finish_reason == "stop"
