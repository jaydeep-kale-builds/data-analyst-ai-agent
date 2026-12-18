import json
from typing import Protocol

import httpx

from app.schemas.llm import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    TokenUsage,
    ToolCall,
    strict_json_object,
)
from app.services.llm_config import LLMConfig


class LLMProviderError(RuntimeError):
    pass


class LLMProvider(Protocol):
    def complete(self, request: LLMRequest) -> LLMResponse:
        ...


def _message_payload(message):
    result = {"role": message.role, "content": message.content}

    if message.tool_calls:
        result["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.arguments_json,
                },
            }
            for call in message.tool_calls
        ]

    if message.tool_call_id is not None:
        result["tool_call_id"] = message.tool_call_id

    return result


def _parse_response(raw):
    try:
        data = strict_json_object(raw.decode("utf-8"))
        choices = data["choices"]

        if type(choices) is not list or len(choices) != 1:
            raise ValueError("Expected one response choice")

        choice = choices[0]
        message = choice["message"]

        calls = []
        for item in message.get("tool_calls") or []:
            if item["type"] != "function":
                raise ValueError("Unsupported tool call")

            calls.append(ToolCall(
                id=item["id"],
                name=item["function"]["name"],
                arguments_json=item["function"]["arguments"],
            ))

        usage = data.get("usage")
        parsed_usage = None

        if usage is not None:
            parsed_usage = TokenUsage(
                input_tokens=usage["prompt_tokens"],
                output_tokens=usage["completion_tokens"],
                total_tokens=usage["total_tokens"],
            )

        content = message.get("content")

        if content is None and not calls:
            content = ""

        return LLMResponse(
            message=LLMMessage(
                role=message["role"],
                content=content,
                tool_calls=tuple(calls),
            ),
            finish_reason=choice["finish_reason"],
            usage=parsed_usage,
        )

    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        UnicodeError,
        RecursionError,
    ):
        raise LLMProviderError(
            "Invalid provider response"
        ) from None


class OpenAIHTTPProvider:
    ENDPOINT = "https://api.openai.com/v1/chat/completions"

    def __init__(self, config, *, transport=None):
        if type(config) is not LLMConfig:
            raise TypeError("Expected LLMConfig")

        self._config = LLMConfig.model_validate(config)
        self._transport = transport

    def complete(self, request):
        if type(request) is not LLMRequest:
            raise TypeError("Expected LLMRequest")

        request = LLMRequest.model_validate(request)

        payload = {
            "model": self._config.model,
            "messages": [
                _message_payload(m) for m in request.messages
            ],
            "max_completion_tokens": request.max_output_tokens,
            "stream": False,
            "n": 1,
        }

        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": strict_json_object(
                            tool.parameters_json
                        ),
                    },
                }
                for tool in request.tools
            ]

        body = json.dumps(
            payload,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")

        if len(body) > self._config.max_request_bytes:
            raise LLMProviderError("Request exceeds size limit")

        headers = {
            "Authorization": (
                "Bearer "
                + self._config.api_key.get_secret_value()
            ),
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        try:
            with httpx.Client(
                timeout=self._config.timeout_seconds,
                transport=self._transport,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                with client.stream(
                    "POST",
                    self.ENDPOINT,
                    headers=headers,
                    content=body,
                ) as response:
                    code = response.status_code

                    if not 200 <= code < 300:
                        raise LLMProviderError(
                            f"Provider HTTP failure ({code})"
                        )

                    buffer = bytearray()

                    for chunk in response.iter_bytes():
                        if (
                            len(buffer) + len(chunk)
                            > self._config.max_response_bytes
                        ):
                            raise LLMProviderError(
                                "Response exceeds size limit"
                            )
                        buffer.extend(chunk)

        except httpx.TimeoutException:
            raise LLMProviderError(
                "Provider request timed out"
            ) from None

        except httpx.HTTPError:
            raise LLMProviderError(
                "Provider transport failure"
            ) from None

        return _parse_response(bytes(buffer))
