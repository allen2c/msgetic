import json
from typing import Any, Dict, List, Optional


class MessageBuilder:
    """
    🏋️ Helper class to build training messages with automatic validation.

    Enforces NVIDIA official format rules and prevents common mistakes.
    Use this for preparing training datasets only.
    """

    def __init__(
        self,
        enable_thinking: bool = True,
        system_prompt: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ):
        """
        Initialize message builder.

        Args:
            enable_thinking: Whether to enable detailed thinking
            system_prompt: Custom system prompt (thinking control will be prepended)
            tools: Tool schemas in OpenAI format. Stored as top-level 'tools' field
                   in JSONL output — NeMo GPTSFTChatDataset passes this to
                   apply_chat_template(tools=...) automatically.
        """
        self.enable_thinking = enable_thinking
        self.base_system_prompt = system_prompt
        self.tools: Optional[List[Dict[str, Any]]] = tools
        self.messages: List[Dict[str, Any]] = []
        self._finalized = False

    def _build_system_message(self) -> str:
        """Build system message with thinking control."""
        thinking_control = (
            "detailed thinking on" if self.enable_thinking else "detailed thinking off"
        )

        if self.base_system_prompt:
            return f"{thinking_control}\n{self.base_system_prompt}"
        return thinking_control

    def reset(self) -> "MessageBuilder":
        """Reset builder to start a new conversation (preserves tools and settings)."""
        self.messages = []
        self._finalized = False
        return self

    def set_tools(self, tools: List[Dict[str, Any]]) -> "MessageBuilder":
        """
        Set tool schemas for this conversation.

        Args:
            tools: List of tool definitions in OpenAI format:
                   [{"type": "function", "function": {"name": ..., "parameters": ...}}]
                   Stored as top-level 'tools' in JSONL output.
        """
        self.tools = tools
        return self

    def add_system(self, content: Optional[str] = None) -> "MessageBuilder":
        """
        Add system message (automatically adds thinking control).

        Args:
            content: Additional system prompt content (optional)
        """
        if self.messages:
            raise ValueError("System message must be the first message")

        if content:
            self.base_system_prompt = content

        self.messages.append(
            {"role": "system", "content": self._build_system_message()}
        )
        return self

    def add_user(self, content: str) -> "MessageBuilder":
        """
        Add user message.

        Args:
            content: User message content
        """
        if self._finalized:
            raise ValueError("Cannot add messages after finalization")

        if not self.messages:
            # Auto-add system message if not present
            self.add_system()

        self.messages.append({"role": "user", "content": content})
        return self

    def add_assistant(
        self,
        content: str,
        thinking: Optional[str] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
    ) -> "MessageBuilder":
        """
        Add assistant message with explicit reasoning chain.

        Args:
            content: Final response visible to the user.
            thinking: Reasoning chain placed inside <think>...</think>.
                      Required when enable_thinking=True; must be None otherwise.
            tool_calls: Optional tool calls (must follow correct format).

        Raises:
            ValueError: If format is invalid or thinking rules are violated.
        """
        if self._finalized:
            raise ValueError("Cannot add messages after finalization")

        if not self.messages:
            raise ValueError("Cannot start with assistant message")

        # Validate last message is not assistant (unless there's a tool response)
        if self.messages[-1]["role"] == "assistant":
            raise ValueError(
                "Cannot have consecutive assistant messages without user/tool response"
            )

        # Enforce thinking rules so training data never produces empty <think></think>
        # when the intent is for the model to reason.
        if self.enable_thinking and thinking is None:
            raise ValueError(
                "thinking is required when enable_thinking=True. "
                "Provide the reasoning chain so the model learns to reason, not memorise. "  # noqa: E501
                "Use enable_thinking=False if this sample intentionally skips reasoning."  # noqa: E501
            )
        if not self.enable_thinking and thinking is not None:
            raise ValueError(
                "thinking must be None when enable_thinking=False. "
                "The chat template handles the empty <think></think> automatically."
            )

        # Build final content: wrap reasoning inside <think> block when provided.
        final_content: str = (
            f"<think>\n{thinking}\n</think>\n{content}"
            if thinking is not None
            else content
        )

        message: Dict[str, Any] = {"role": "assistant", "content": final_content}

        if tool_calls:
            # Validate and normalise tool_calls format
            normalised = []
            for tc in tool_calls:
                if "type" not in tc or tc["type"] != "function":
                    raise ValueError("tool_call must have type='function'")
                if "function" not in tc:
                    raise ValueError("tool_call must have 'function' field")
                if "name" not in tc["function"]:
                    raise ValueError("tool_call.function must have 'name' field")
                if "arguments" not in tc["function"]:
                    raise ValueError("tool_call.function must have 'arguments' field")

                # Auto-convert arguments: JSON string → dict
                # The Nemotron chat template uses Jinja |items on arguments,
                # which requires a mapping — JSON strings will crash apply_chat_template.  # noqa: E501
                args = tc["function"]["arguments"]
                if isinstance(args, str):
                    try:
                        tc = {
                            **tc,
                            "function": {
                                **tc["function"],
                                "arguments": json.loads(args),
                            },
                        }
                    except json.JSONDecodeError as e:
                        raise ValueError(
                            f"tool_call.function.arguments is not valid JSON: {e}"
                        )
                elif not isinstance(args, dict):
                    raise ValueError(
                        f"tool_call.function.arguments must be dict or JSON string, got {type(args)}"  # noqa: E501
                    )
                normalised.append(tc)

            message["tool_calls"] = normalised

        self.messages.append(message)
        return self

    def add_tool_response(self, tool_call_id: str, content: str) -> "MessageBuilder":
        """
        Add tool response message.

        Args:
            tool_call_id: ID matching the tool call
            content: Tool response content (should be JSON string)

        Raises:
            ValueError: If previous message doesn't have tool_calls
        """
        if self._finalized:
            raise ValueError("Cannot add messages after finalization")

        if not self.messages:
            raise ValueError("Cannot start with tool response")

        # Validate previous message has tool_calls
        prev_msg = self.messages[-1]
        if prev_msg["role"] != "assistant" or "tool_calls" not in prev_msg:
            raise ValueError(
                "Tool response must follow assistant message with tool_calls"
            )

        self.messages.append(
            {"role": "tool", "tool_call_id": tool_call_id, "content": content}
        )
        return self

    def build(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        🏋️ Build final training example with validation.

        Returns:
            Dictionary with 'messages' key in NVIDIA official training format.
            Does NOT include reasoning_content field (training data uses content only).

        Raises:
            ValueError: If format is invalid
        """
        if not self.messages:
            raise ValueError("Cannot build empty conversation")

        # Validate system message exists
        if self.messages[0]["role"] != "system":
            raise ValueError("First message must be system message")

        # Validate ends with assistant message
        if self.messages[-1]["role"] != "assistant":
            raise ValueError(
                "Conversation should end with assistant message for best training results"  # noqa: E501
            )

        # Validate no custom fields (only allow: role, content, tool_calls, tool_call_id)  # noqa: E501
        allowed_fields = {
            "role",
            "content",
            "tool_calls",
            "tool_call_id",
            "id",
            "type",
            "function",
            "name",
            "arguments",
        }
        for msg in self.messages:
            for key in msg.keys():
                if key not in allowed_fields:
                    raise ValueError(
                        f"Invalid field '{key}' in message. Only use: role, content, tool_calls, tool_call_id"  # noqa: E501
                    )

        self._finalized = True
        result: Dict[str, Any] = {"messages": self.messages}
        if self.tools:
            result["tools"] = self.tools
        return result

    def to_jsonl(self) -> str:
        """Convert to JSONL format (single line JSON)."""
        return json.dumps(self.build(), ensure_ascii=False)
