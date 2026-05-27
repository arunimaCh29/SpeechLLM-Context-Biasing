"""
CAMEL-AI ChatAgent wrappers that return **Pydantic-validated structured output**.

Each agent:
  1. Receives a system prompt tailored to its role.
  2. Takes a user message.
  3. Returns a **parsed Pydantic model** via `response_format`.

"""

import logging
from typing import Any, Optional, Type, TypeVar

from pydantic import BaseModel

from camel.agents import ChatAgent
from camel.messages import BaseMessage
from camel.types import RoleType

from speech_data_gen.schema.schemas import RefinedSentence, JudgeEvaluation, GeneratedSentence
from speech_data_gen.logger import get_logger
logger = get_logger(__name__, "agents.log")

T = TypeVar("T", bound=BaseModel)



def call_agent_structured(
    model_backend: Any,
    system_prompt: str,
    user_message: str,
    response_schema: Type[T],
    agent_name: str = "Agent",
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
        token_limit=131072,
        step_timeout=600,
    )

    user_msg = BaseMessage.make_user_message(
        role_name="User",
        content=user_message,
    )

    agent.reset()
    response = agent.step(
        user_msg,
        response_format=response_schema,
    )

    raw_text = response.msgs[0]

    if response and response.msgs:
        msg : T = response.msgs[0].parsed
        logger.debug(
            "[%s] Structured output parsed successfully: %s",
            agent_name,
            msg,
        )
        return msg, raw_text

    parsed = response_schema.model_validate_json(response.msgs[0].parsed)
    return parsed, raw_text


def call_generator(
    model_backend: Any,
    system_prompt: str,
    user_message: str,
) -> tuple:
    """Call the Generator agent → returns GeneratedSentence."""

    return call_agent_structured(
        model_backend=model_backend,
        system_prompt=system_prompt,
        user_message=user_message,
        response_schema=GeneratedSentence,
        agent_name="Generator",
    )


def call_critic(
    model_backend: Any,
    system_prompt: str,
    user_message: str,
) -> tuple:
    """Call the Critic/Judge agent → returns JudgeEvaluation."""

    return call_agent_structured(
        model_backend=model_backend,
        system_prompt=system_prompt,
        user_message=user_message,
        response_schema=JudgeEvaluation,
        agent_name="Critic",
    )


def call_refiner(
    model_backend: Any,
    system_prompt: str,
    user_message: str,
) -> tuple:
    """Call the Refiner agent → returns RefinedSentence."""

    return call_agent_structured(
        model_backend=model_backend,
        system_prompt=system_prompt,
        user_message=user_message,
        response_schema=RefinedSentence,
        agent_name="Refiner",
    )