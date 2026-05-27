"""
Model factory — creates CAMEL-AI ModelBackend instances pointing at
vLLM OpenAI-compatible servers.

vLLM launch examples:
    # Generator
    python -m vllm.entrypoints.openai.api_server \
        --model gpt-oss-120b --port 8000 --tensor-parallel-size 4

    # Judge
    python -m vllm.entrypoints.openai.api_server \
        --model Qwen/Qwen3-235B --port 8001 --tensor-parallel-size 8
"""

from typing import Any, Tuple

from camel.configs import ChatGPTConfig
from camel.models import ModelFactory
from camel.types import ModelPlatformType

from speech_data_gen.config.config_loader import Config

from speech_data_gen.logger import get_logger
logger = get_logger(__name__, "model_factory.log")


def _create_vllm_model(
    model_name: str,
    api_key: str,
    api_base: str,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    top_p: float = 0.95,
) -> Any:
    """
    Create a CAMEL ModelBackend that talks to a vLLM server.

    vLLM exposes an OpenAI-compatible API, so we use
    ModelPlatformType.VLLM (or OPENAI_COMPATIBLE as fallback).
    """
    model_config = ChatGPTConfig(
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
    )

    model = ModelFactory.create(
        model_platform=ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
        model_type=model_name,
        model_config_dict=model_config.as_dict(),
        api_key=api_key,
        url=api_base,
    )
    logger.info(
        "Created CAMEL OpenAI-compatible model: %s @ %s", model_name, api_base
    )
    return model


def create_generator_model(config: Config) -> Any:
    """Create the text generation model (gpt-oss-20b via vLLM)."""
    gen_cfg = config.models["generator"]
    return _create_vllm_model(
        model_name=gen_cfg["name"],
        api_key=config.secrets["generator_api_key"],
        api_base=config.secrets["generator_api_base"],
        temperature=gen_cfg.get("temperature", 0.8),
        max_tokens=gen_cfg.get("max_tokens", 1024),
        top_p=gen_cfg.get("top_p", 0.95),
    )


def create_judge_model(config: Config) -> Any:
    """Create the judge/critic model (Qwen via vLLM)."""
    judge_cfg = config.models["judge"]
    api_key = config.secrets["judge_api_key"]
    api_base = config.secrets["judge_api_base"]
    
    
    model = _create_vllm_model(
        model_name=judge_cfg["name"],
        api_key=api_key,
        api_base=api_base,
        temperature=judge_cfg.get("temperature", 0.2),
        max_tokens=judge_cfg.get("max_tokens", 2048),
        top_p=judge_cfg.get("top_p", 0.9),
    )
    
    return model


def create_models(config: Config) -> Tuple[Any, Any]:
    """Return (generator_model, judge_model)."""
    return create_generator_model(config), create_judge_model(config)