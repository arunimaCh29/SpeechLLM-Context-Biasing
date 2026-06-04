"""
CAMEL-AI ChatAgent wrappers that return **Pydantic-validated structured output**.

Each agent:
  1. Receives a system prompt tailored to its role.
  2. Takes a user message.
  3. Returns a **parsed Pydantic model** via `response_format`.

"""

import json
import logging
import re
from typing import Any, Optional, Type, TypeVar

from pydantic import BaseModel

from camel.agents import ChatAgent
from camel.messages import BaseMessage

from speech_data_gen.schema.schemas import RefinedSentence, JudgeEvaluation, GeneratedSentence
from speech_data_gen.logger import get_logger
logger = get_logger(__name__, "agents.log")

T = TypeVar("T", bound=BaseModel)


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _extract_json_object(content: str) -> Optional[str]:
    """Strip <think>…</think> reasoning and return the first balanced {…} object.

    The remote reasoning judge sometimes leaves its <think> block inline in the
    message content, so the raw text is '<think>…</think>{…json…}'. This recovers the trailing JSON object.
    """
    cleaned = _THINK_RE.sub("", content).strip()

    start = cleaned.find("{")
    if start == -1:
        return None

    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(cleaned)):
        c = cleaned[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return cleaned[start : i + 1]
    return None  # unbalanced → truncated JSON, unrecoverable


def call_agent_structured(
    model_backend: Any,
    system_prompt: str,
    user_message: str,
    response_schema: Type[T],
    agent_name: str = "Agent",
    timeout: int = 600,
    token_limit: int = 8192 
) -> tuple[T, str]:
    """
    Create a ChatAgent, send one message, and return structured output.

    Args:
        model_backend:  CAMEL ModelBackend (from ModelFactory).
        system_prompt:  System-level instructions for the agent.
        user_message:   The user turn content.
        response_schema: A Pydantic BaseModel **class** — the agent will
                         be constrained to return JSON matching this schema.
        agent_name:     Descriptive name for logging.

    Returns:
        (parsed_model_instance, raw_response_text)
    """
    # Build the system message
    sys_msg = BaseMessage.make_assistant_message(
        role_name=agent_name,
        content=system_prompt,
    )

    agent = ChatAgent(
        system_message=sys_msg,
        model=model_backend,
        message_window_size=None,
        token_limit=token_limit,
        step_timeout=timeout,
    )

    user_msg = BaseMessage.make_user_message(
        role_name="User",
        content=user_message,
    )

    agent.reset()
    response = agent.step(user_msg, response_format=response_schema)

    if not response or not response.msgs:
        raise ValueError(f"[{agent_name}] Empty response from model backend.")

    raw_text = response.msgs[0]
    msg: Optional[T] = response.msgs[0].parsed

 
    if msg is None:
        content = getattr(response.msgs[0], "content", "") or ""
        json_str = _extract_json_object(content)
        if json_str is not None:
            try:
                msg = response_schema.model_validate_json(json_str)
                logger.info("[%s] Recovered JSON after stripping <think> tags.", agent_name)
            except Exception as exc:
                logger.warning(
                    "[%s] JSON recovery failed after strip: %s | content[:500]=%r",
                    agent_name, exc, content[:500],
                )
        if msg is None:
            raise ValueError(
                f"[{agent_name}] Unparseable structured output (truncated or no JSON found)."
            )

    logger.debug("[%s] Structured output parsed successfully.", agent_name)
    return msg, raw_text

