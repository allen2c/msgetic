import json
import re
import secrets
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class Function(BaseModel):
    """Function call specification (OpenAI-compatible format)."""

    name: str
    arguments: str  # JSON string format

    @field_validator("arguments", mode="before")
    @classmethod
    def validate_arguments(cls, v: Any) -> str:
        """Ensure arguments is a valid JSON string."""
        if isinstance(v, dict):
            return json.dumps(v)
        if isinstance(v, str):
            # Validate it's parseable JSON
            try:
                json.loads(v)
                return v
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in arguments: {e}")
        raise ValueError(f"Arguments must be dict or JSON string, got {type(v)}")


class ChatCompletionMessageFunctionToolCall(BaseModel):
    """Tool call representation (OpenAI-compatible format)."""

    id: str = Field(default_factory=lambda: f"tool_call_{secrets.token_urlsafe(8)}")
    function: Function
    type: Literal["function"] = "function"


class ChatCompletionMessage(BaseModel):
    """
    🚀 Chat completion message for inference output parsing.

    Includes reasoning_content field for convenient access to thinking.
    Note: This field is for inference only, not for training data.
    """

    role: str
    content: Optional[str] = None
    tool_calls: Optional[List[ChatCompletionMessageFunctionToolCall]] = None
    reasoning_content: Optional[str] = (
        None  # 🚀 Inference-only: extracted thinking content
    )

    @staticmethod
    def _parse_tool_calls_from_xml(
        text: str,
    ) -> "tuple[str, Optional[list[ChatCompletionMessageFunctionToolCall]]]":
        """
        Parse <tool_call> XML blocks from model output text.

        Model generates blocks like:
            <tool_call>
            <function=get_weather>
            <parameter=location>
            Taipei
            </parameter>
            </function>
            </tool_call>

        Returns (cleaned_text, tool_calls) where cleaned_text has tool_call blocks removed.
        """  # noqa: E501
        tool_calls: list[ChatCompletionMessageFunctionToolCall] = []

        tool_call_pattern = re.compile(
            r"<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>",
            re.DOTALL,
        )
        param_pattern = re.compile(
            r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>",
            re.DOTALL,
        )

        def _replace(match: re.Match) -> str:
            function_name = match.group(1).strip()
            params_text = match.group(2)

            arguments: dict = {}
            for pm in param_pattern.finditer(params_text):
                key = pm.group(1).strip()
                val = pm.group(2).strip()
                # Try JSON parse (numbers, booleans, nested objects); fall back to str
                try:
                    arguments[key] = json.loads(val)
                except (json.JSONDecodeError, ValueError):
                    arguments[key] = val

            tool_calls.append(
                ChatCompletionMessageFunctionToolCall(
                    function=Function(
                        name=function_name,
                        arguments=json.dumps(arguments, ensure_ascii=False),
                    )
                )
            )
            return ""

        cleaned = tool_call_pattern.sub(_replace, text).strip()
        return cleaned, tool_calls if tool_calls else None

    @classmethod
    def from_raw_output(
        cls,
        role: str,
        raw_text: str,
        auto_extract_thinking: bool = True,
    ) -> "ChatCompletionMessage":
        """
        🚀 Parse raw model inference output and extract thinking content and tool calls.

        Handles two thinking formats:
        - Complete tags: <think>content</think> (for history messages)
        - Closing tag only: content</think> (for newly generated content)

        Also parses <tool_call> XML blocks into structured tool_calls.
        """
        thinking: Optional[str] = None
        content: str = raw_text

        if auto_extract_thinking:
            # Case A: Complete <think>...</think> tags (for history)
            if "<think>" in raw_text and "</think>" in raw_text:
                think_pattern = r"<think>(.*?)</think>"
                match = re.search(think_pattern, raw_text, re.DOTALL)
                if match:
                    thinking = match.group(1).strip()
                    # Remove think tags from content
                    content = re.sub(
                        think_pattern, "", raw_text, flags=re.DOTALL
                    ).strip()

            # Case B: Only closing tag </think> (for new generation)
            elif "</think>" in raw_text and "<think>" not in raw_text:
                parts = raw_text.split("</think>", 1)
                thinking = parts[0].strip()
                content = parts[1].strip() if len(parts) > 1 else ""

        # Parse <tool_call> XML blocks out of content
        content, parsed_tool_calls = cls._parse_tool_calls_from_xml(content)

        # Clean up special tokens
        content = content.replace("<|im_end|>", "").strip()
        content = content if content else None

        return cls(
            role=role,
            content=content,
            tool_calls=parsed_tool_calls,
            reasoning_content=thinking,
        )

    def to_dict(self, include_reasoning: bool = True) -> Dict[str, Any]:
        """
        🚀 Convert to dictionary format for API responses.

        Note: reasoning_content is included only if include_reasoning=True.
        For training data format, use MessageBuilder instead.
        """
        result: Dict[str, Any] = {"role": self.role}

        if self.content is not None:
            result["content"] = self.content

        if self.tool_calls is not None:
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in self.tool_calls
            ]

        if include_reasoning and self.reasoning_content is not None:
            result["reasoning_content"] = self.reasoning_content

        return result
