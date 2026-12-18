import json
import re
from typing import Literal, Annotated
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

Name = Annotated[
    str,
    Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"),
]

Identifier = Annotated[str, Field(min_length=1, max_length=256)]
Count = Annotated[int, Field(ge=0)]


class LLMSchema(BaseModel):
    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        revalidate_instances="always",
    )


def strict_json_object(value):
    def pairs(items):
        result = {}
        for key, item in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = item
        return result

    def invalid_constant(value):
        raise ValueError("Non-finite JSON constant")

    def finite_float(value):
        import math
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Non-finite JSON number")
        return number

    try:
        result = json.loads(
            value,
            object_pairs_hook=pairs,
            parse_constant=invalid_constant,
            parse_float=finite_float,
        )
    except RecursionError:
        raise ValueError("JSON nesting exceeds limit") from None

    if type(result) is not dict:
        raise ValueError("Expected JSON object")

    return result


class ToolDefinition(LLMSchema):
    name: Name
    description: Annotated[str, Field(min_length=1, max_length=2000)]
    parameters_json: Annotated[str, Field(min_length=2, max_length=16000)]

    @model_validator(mode="after")
    def validate_parameters(self):
        schema = strict_json_object(self.parameters_json)
        if schema.get("type") != "object":
            raise ValueError("Tool parameters must describe an object")
        return self


class ToolCall(LLMSchema):
    id: Identifier
    name: Name
    arguments_json: Annotated[str, Field(min_length=1, max_length=16000)]

    def parse_arguments(self):
        return strict_json_object(self.arguments_json)


class LLMMessage(LLMSchema):
    role: Literal["system", "user", "assistant", "tool"]
    content: Annotated[str, Field(max_length=100000)] | None = None
    tool_calls: Annotated[tuple[ToolCall, ...], Field(max_length=8)] = ()
    tool_call_id: Identifier | None = None

    @model_validator(mode="after")
    def validate_message(self):
        if self.role == "assistant":
            if self.tool_call_id is not None:
                raise ValueError("Invalid assistant tool result")
            if self.content is None and not self.tool_calls:
                raise ValueError("Empty assistant message")
            ids = [call.id for call in self.tool_calls]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate tool call IDs")
        elif self.role == "tool":
            if self.tool_call_id is None or self.content is None or self.tool_calls:
                raise ValueError("Invalid tool result message")
        elif (
            self.content is None
            or not self.content.strip()
            or self.tool_calls
            or self.tool_call_id is not None
        ):
            raise ValueError("Invalid system or user message")
        return self


class LLMRequest(LLMSchema):
    messages: Annotated[
        tuple[LLMMessage, ...],
        Field(min_length=1, max_length=64),
    ]
    tools: Annotated[
        tuple[ToolDefinition, ...],
        Field(max_length=20),
    ] = ()
    max_output_tokens: Annotated[int, Field(ge=1, le=8192)] = 1024

    @model_validator(mode="after")
    def validate_request(self):
        names = [tool.name for tool in self.tools]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate tool names")

        pending = set()
        seen = set()

        for message in self.messages:
            if message.role == "tool":
                if message.tool_call_id not in pending:
                    raise ValueError("Unexpected tool result")
                pending.remove(message.tool_call_id)
            else:
                if pending:
                    raise ValueError("Unresolved tool calls")
                for call in message.tool_calls:
                    if call.id in seen:
                        raise ValueError("Repeated tool call ID")
                    seen.add(call.id)
                    pending.add(call.id)

        if pending:
            raise ValueError("Unresolved tool calls")

        if self.messages[-1].role not in ("user", "tool"):
            raise ValueError("Request must end with user or tool result")

        return self


class TokenUsage(LLMSchema):
    input_tokens: Count
    output_tokens: Count
    total_tokens: Count

    @model_validator(mode="after")
    def reconcile(self):
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError("Inconsistent token usage")
        return self


class LLMResponse(LLMSchema):
    message: LLMMessage
    finish_reason: Literal[
        "stop", "tool_calls", "length", "content_filter"
    ]
    usage: TokenUsage | None = None

    @model_validator(mode="after")
    def validate_response(self):
        if self.message.role != "assistant":
            raise ValueError("Expected assistant response")

        if self.finish_reason == "tool_calls":
            if not self.message.tool_calls:
                raise ValueError("Missing tool calls")
        elif self.message.tool_calls:
            raise ValueError("Unexpected or incomplete tool calls")

        return self
