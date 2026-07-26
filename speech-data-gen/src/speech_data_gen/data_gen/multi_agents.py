"""
Multi-agent text generation & judging loop.
"""

import json
from typing import Any, Dict, List, Optional, Tuple

from speech_data_gen.config.config_loader import Config
from speech_data_gen.data_gen.agents import call_agent_structured
from speech_data_gen.data_gen.persona_hub_loader import Persona
from speech_data_gen.logger import get_logger
from speech_data_gen.schema.schemas import (
    ConversationStep,
    GeneratedSentence,
    JudgeEvaluation,
    RefinedSentence,
)

logger = get_logger(__name__, "multi_agents.log")


def _format_prompt(template: str, **kwargs) -> str:
    """Safe format that ignores missing keys."""
    try:
        return template.format(**kwargs)
    except KeyError as e:
        logger.warning("Missing prompt variable: %s", e)
        return template


def run_multi_agent_loop(
    entity: str,
    entity_type: str,
    persona: Persona,
    target_language: str,
    generator_model: Any,
    judge_model: Any,
    config: Config,
) -> Tuple[
    str,
    Optional[GeneratedSentence],
    Optional[JudgeEvaluation],
    Optional[RefinedSentence],
    List[Dict],
]:
    """
    Run Generator → Critic → Refiner loop with structured output.
    All prompts loaded from config.prompts.

    Returns:
        (final_text, last_gen, last_judge, last_refine, conversation_history)
    """
    max_iterations = config.pipeline.get("max_agent_iterations", 3)
    min_score = config.pipeline.get("min_acceptable_score", 6)

    # Resolve language name from config
    lang_name = config.languages["language_names"][target_language]

    # Load prompt templates from config
    prompts = config.prompts

    # Format system prompts with known variables
    gen_system = _format_prompt(
        prompts["generator_system"],
        persona_name=persona.name,
        persona_description=persona.description,
        target_language=lang_name,
        entity=entity,
        entity_type=entity_type,
        schema=json.dumps(GeneratedSentence.model_json_schema(), indent=2),
    )
    critic_system = _format_prompt(
        prompts["critic_system"],
        target_language=lang_name,
        schema=json.dumps(JudgeEvaluation.model_json_schema(), indent=2),
    )
    refiner_system = _format_prompt(
        prompts["refiner_system"],
        entity=entity,
        target_language=lang_name,
        schema=json.dumps(RefinedSentence.model_json_schema(), indent=2),
    )

    history: List[Dict] = []
    current_text = ""
    last_gen: Optional[GeneratedSentence] = None
    last_judge: Optional[JudgeEvaluation] = None
    last_refine: Optional[RefinedSentence] = None

    for iteration in range(1, max_iterations + 1):
        logger.debug(
            "Iteration %d/%d | entity='%s' lang='%s'",
            iteration,
            max_iterations,
            entity,
            target_language,
        )

        # ── Step 1: Generate or Refine ──
        if iteration == 1:
            user_msg = _format_prompt(
                prompts["generator_user"],
                target_language=lang_name,
                entity=entity,
                entity_type=entity_type,
            )
            try:
                gen_output, raw = call_agent_structured(
                    model_backend=generator_model,
                    system_prompt=gen_system,
                    user_message=user_msg,
                    response_schema=GeneratedSentence,
                    agent_name="Generator",
                )
                current_text = gen_output.sentence
                last_gen = gen_output
                # Extract reasoning_content from BaseMessage for CoT
                cot = (
                    raw.reasoning_content
                    if hasattr(raw, "reasoning_content") and raw.reasoning_content
                    else ""
                )
                history.append(
                    ConversationStep(
                        iteration=iteration,
                        step="generation",
                        prompt=user_msg,
                        CoT=cot,
                        raw_response=raw,  # Save the full BaseMessage object
                        parsed_response=gen_output.model_dump(),
                    ).model_dump()
                )
            except Exception as exc:
                logger.error("Generator failed (iter %d): %s", iteration, exc)
                history.append(
                    ConversationStep(
                        iteration=iteration,
                        step="generation_error",
                        prompt=user_msg,
                        CoT="",
                        raw_response={"error": str(exc)},
                    ).model_dump()
                )
                break
        else:
            # Build refiner user message from config template + judge data
            user_msg = _format_prompt(
                prompts["refiner_user"],
                sentence=current_text,
                entity=entity,
                entity_type=entity_type,
                target_language=lang_name,
                grammar_correct=(
                    str(last_judge.grammar_analysis.is_correct) if last_judge else "N/A"
                ),
                grammar_errors=(
                    str(last_judge.grammar_analysis.errors_found)
                    if last_judge
                    else "[]"
                ),
                entity_preserved=(
                    str(last_judge.entity_analysis.entity_preserved_exactly)
                    if last_judge
                    else "N/A"
                ),
                relevance_score=str(last_judge.relevance_score) if last_judge else "0",
                relevance_notes=last_judge.relevance_notes if last_judge else "N/A",
                fluency_score=(
                    str(last_judge.sentence_analysis.fluency_score)
                    if last_judge
                    else "0"
                ),
                improvement_suggestions=(
                    last_judge.improvement_suggestions if last_judge else "N/A"
                ),
                overall_score=str(last_judge.overall_score) if last_judge else "0",
            )
            try:
                refine_output, raw = call_agent_structured(
                    model_backend=generator_model,
                    system_prompt=refiner_system,
                    user_message=user_msg,
                    response_schema=RefinedSentence,
                    agent_name="Refiner",
                    timeout=800,
                    token_limit=16384,
                )
                current_text = refine_output.refined_sentence
                last_refine = refine_output
                # Extract reasoning_content from BaseMessage for CoT
                cot = (
                    raw.reasoning_content
                    if hasattr(raw, "reasoning_content") and raw.reasoning_content
                    else ""
                )
                history.append(
                    ConversationStep(
                        iteration=iteration,
                        step="refinement",
                        prompt=user_msg,
                        CoT=cot,
                        raw_response=raw,  # Save the full BaseMessage object
                        parsed_response=refine_output.model_dump(),
                    ).model_dump()
                )
            except Exception as exc:
                logger.error("Refiner failed (iter %d): %s", iteration, exc)
                history.append(
                    ConversationStep(
                        iteration=iteration,
                        step="refinement_error",
                        prompt=user_msg,
                        CoT="",
                        raw_response={"error": str(exc)},
                    ).model_dump()
                )
                break

        # ── Step 2: Critique ──
        critic_msg = _format_prompt(
            prompts["critic_user"],
            entity=entity,
            entity_type=entity_type,
            target_language=lang_name,
            sentence=current_text,
        )
        try:
            judge_output, raw = call_agent_structured(
                model_backend=judge_model,
                system_prompt=critic_system,
                user_message=critic_msg,
                response_schema=JudgeEvaluation,
                agent_name="Critic",
                timeout=800,
            )
            logger.debug(judge_output)
            last_judge = judge_output
            # Extract reasoning_content from BaseMessage for CoT
            cot = raw.reasoning if hasattr(raw, "reasoning") and raw.reasoning else ""
            history.append(
                ConversationStep(
                    iteration=iteration,
                    step="critique",
                    prompt=critic_msg,
                    CoT=cot,
                    raw_response=raw,  # Save the full BaseMessage object
                    parsed_response=judge_output.model_dump(),
                ).model_dump()
            )
        except Exception as exc:
            logger.error("Critic failed (iter %d): %s", iteration, exc)
            history.append(
                ConversationStep(
                    iteration=iteration,
                    step="critique_error",
                    prompt=critic_msg,
                    CoT="",
                    raw_response={"error": str(exc)},
                ).model_dump()
            )
            break

        # ── Early exit if score is acceptable ──
        score = last_judge.overall_score if last_judge else 0
        logger.debug("  Score: %d (min: %d)", score, min_score)
        if score >= min_score:
            logger.info(
                "Accepted: entity='%s' lang='%s' score=%d iter=%d",
                entity,
                target_language,
                score,
                iteration,
            )
            break

    return current_text, last_gen, last_judge, last_refine, history
