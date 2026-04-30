"""
Ray-based Parallel Inference Engine for SpeechLLM

This module provides Ray-based parallel processing for audio transcription
using the SpeechLLM client. It supports distributed inference across
multiple workers with GPU acceleration.
"""

import base64
import json
import os
from typing import Any, Dict, List, Optional
import torch
import ray
from ray.util import ActorPool

from speechllm.config.config_loader import load_config
from speechllm.evaluation.jsonl_dataset import load_samples_from_jsonl
from speechllm.logger import get_logger
from speechllm.schema.schemas import AudioTranscription
from speechllm.speechllm_client import SpeechLLMClient

logger = get_logger(__name__, "ray_inference.log")


# Lazy import for retrieval to avoid circular imports
def _get_retriever(retrieval_config: dict, device: str):
    """Get the appropriate retriever based on config."""
    method = retrieval_config.get("method", "combined")
    
    if method == "none" or not retrieval_config.get("entity_file"):
        return None
    
    from speechllm.retrieval.combined_retriever import CombinedEntityRetriever
    from speechllm.retrieval.hybrid_retriever import HybridEntityRetriever
    from speechllm.retrieval.phonetic_embedding_retriever import PhoneticEmbeddingRetriever
    
    entity_file = retrieval_config.get("entity_file")
    reference_audio_dir = retrieval_config.get("reference_audio_dir")
    faiss_index_path = retrieval_config.get("faiss_index_path")
    audio_encoder_model = retrieval_config.get("audio_encoder_model", "facebook/wav2vec2-base")
    phoneme_model = retrieval_config.get("phoneme_model", "facebook/wav2vec2-lv-60-espeak-cv-ft")
    top_k = retrieval_config.get("top_k", 30)
    min_score = retrieval_config.get("min_score", 0.3)
    use_segments = retrieval_config.get("use_segments", True)
    segment_duration = retrieval_config.get("segment_duration", 5.0)
    embedding_weight = retrieval_config.get("embedding_weight", 0.6)
    phoneme_weight = retrieval_config.get("phoneme_weight", 0.4)
    
    if method == "embedding":
        return PhoneticEmbeddingRetriever(
            entity_file=entity_file,
            reference_audio_dir=reference_audio_dir,
            faiss_index_path=faiss_index_path,
            audio_encoder_model=audio_encoder_model,
            device=device,
            top_k=top_k,
            min_score=min_score,
        )
    elif method == "phoneme":
        return HybridEntityRetriever(
            entity_file=entity_file,
            phoneme_model=phoneme_model,
            device=device,
            top_k=top_k,
            min_score=min_score,
            use_segments=use_segments,
            segment_duration=segment_duration,
        )
    else:  # combined or default
        return CombinedEntityRetriever(
            entity_file=entity_file,
            reference_audio_dir=reference_audio_dir,
            faiss_index_path=faiss_index_path,
            audio_encoder_model=audio_encoder_model,
            phoneme_model=phoneme_model,
            device=device,
            top_k=top_k,
            min_score=min_score,
            embedding_weight=embedding_weight,
            phoneme_weight=phoneme_weight,
            use_segments=use_segments,
            segment_duration=segment_duration,
        )


@ray.remote(num_gpus=0)
class TranscriptionActor:
    """
    Ray Actor that maintains a persistent SpeechLLMClient.

    This actor creates the client once and reuses it for all transcriptions,
    avoiding the overhead of creating a new client for each task.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        context_entities: Optional[str] = None,
    ):
        """Initialize the actor with a persistent client."""
        # Client created ONCE when actor is initialized
        self.client = SpeechLLMClient(
            config_path=config_path,
        )

        # Load config for context prompts
        self.config = load_config(config_path)
        
        # Get no_json_output option (default: True for backward compatibility)
        self.no_json_output = self.config.get("evaluation", {}).get("no_json_output", False)
        
        # Get prompts based on no_json_output setting
        prompts_config = self.config.get("evaluation", {}).get("prompts", {})
        if self.no_json_output:
            self.default_prompt = prompts_config.get("default_no_json", prompts_config.get("default", ""))
        else:
            self.default_prompt = prompts_config.get("default", "")
        
        # Get context prompts based on no_json_output setting
        self.context_prompts = self.config.get("evaluation", {}).get("context_prompts", {})
        if self.no_json_output:
            # Create a merged dict with no_json variants
            self.context_prompts = {
                "default": self.context_prompts.get("default_no_json", self.context_prompts.get("default", "")),
                "with_phoneme": self.context_prompts.get("with_phoneme_no_json", self.context_prompts.get("with_phoneme", "")),
            }
        
        self.use_context = self.config.get("evaluation", {}).get("use_context", False)
        self.phoneme_prompt = self.config.get("evaluation", {}).get("phoneme_prompt", False)
        self.context_entities = context_entities
        
        # Initialize retrieval if configured
        retrieval_config = self.config.get("retrieval", {})
        self.use_retrieval = retrieval_config.get("method", "none") != "none"
        self.retriever = None
        if self.use_retrieval:
            # Determine device based on GPU availability
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.retriever = _get_retriever(retrieval_config, device)
            logger.info(f"Initialized retriever with method: {retrieval_config.get('method')}")
        
        # Initialize tool calling configuration
        speechllm_config = self.config.get("speechllm", {})
        self.enable_tool_calling = speechllm_config.get("enable_tool_calling", False)
        self.tool_choice = speechllm_config.get("tool_choice", None)
        self.tools = speechllm_config.get("tools", [])
        self.tool_prompt = speechllm_config.get("tool_prompt", "")
        
        logger.info(
            f"TranscriptionActor initialized (use_context={self.use_context}, phoneme_prompt={self.phoneme_prompt}, no_json_output={self.no_json_output}, use_retrieval={self.use_retrieval}, enable_tool_calling={self.enable_tool_calling})"
        )

    def transcribe(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """
        Transcribe a single audio sample using the persistent client.

        Args:
            sample: Dictionary containing audio metadata

        Returns:
            The same sample dict with added fields: predicted, predicted_language, audio_duration_ms, error
        """
        sample_id = sample.get("sample_id", "unknown")
        audio_path = sample.get("full_text_audio_path", "")
        language_code = sample.get("language_1", "en")

        sample.setdefault("predicted", "")
        sample.setdefault("predicted_language", "unknown")
        sample.setdefault("audio_duration_ms", 0.0)
        sample.setdefault("error", None)

        if not audio_path or not os.path.exists(audio_path):
            sample["error"] = f"Audio file not found: {audio_path}"
            logger.warning(f"Sample {sample_id}: {sample['error']}")
            return sample

        try:
            # Retrieve entities from audio if retrieval is configured
            retrieved_entities = None
            if self.use_retrieval and self.retriever is not None:
                try:
                    retrieval_result = self.retriever.retrieve(audio_path)
                    retrieved_entities = retrieval_result.retrieved_entities
                    logger.debug(f"Sample {sample_id}: Retrieved {len(retrieved_entities)} entities")
                except Exception as e:
                    logger.warning(f"Sample {sample_id}: Entity retrieval failed: {e}")
            
            # Determine which entities to use: retrieved or context_entities
            entities_to_use = None
            if self.use_context and self.context_entities:
                # Use pre-provided context entities
                entities_to_use = self.context_entities
            elif retrieved_entities:
                # Format retrieved entities for prompt
                lines = []
                for e in retrieved_entities:
                    if e.phonemes:
                        lines.append(f"{e.name}: {e.phonemes}")
                    else:
                        lines.append(e.name)
                entities_to_use = "\n".join(lines)
            
            # Build prompt based on available entities
            if entities_to_use:
                if self.phoneme_prompt:
                    prompt_template = self.context_prompts.get(
                        "with_phoneme", self.context_prompts.get("default", self.default_prompt)
                    )
                else:
                    prompt_template = self.context_prompts.get(
                        "default", self.default_prompt
                    )
                
                if self.no_json_output:
                    prompt = prompt_template.format(
                        named_entities=entities_to_use,
                        language=language_code
                    )
                else:
                    prompt = prompt_template.format(
                        named_entities=entities_to_use,
                        language=language_code,
                        schema=AudioTranscription.model_json_schema()
                    )
            else:
                if self.no_json_output:
                    prompt = self.default_prompt.format(language=language_code)
                else:
                    prompt = self.default_prompt.format(
                        language=language_code,
                        schema=AudioTranscription.model_json_schema()
                    )
            
            logger.debug(f"Prompt: {prompt}")
            
            # Use tool calling if enabled
            if self.enable_tool_calling and self.tools and self.tool_choice:
                # Format the tool prompt with bias list and language
                tool_prompt = self.tool_prompt.format(
                    bias_list=entities_to_use if entities_to_use else "[]",
                    language=language_code
                )
                logger.info(f"Using tool calling with tool: {self.tool_choice}")
                transcription = self.client.transcribe_with_chat_template(
                    audio_path=audio_path,
                    prompt=tool_prompt,
                    enable_tool_calling=True,
                    tools=self.tools,
                    tool_choice=self.tool_choice,
                )
            else:
                transcription = self.client.transcribe_with_chat_template(
                    audio_path=audio_path,
                    prompt=prompt,
                )
            duration_ms = self.client.get_audio_duration(audio_path)
            
            sample["predicted"] = transcription.text
            sample["predicted_language"] = transcription.language
            sample["audio_duration_ms"] = duration_ms

            if transcription.text == "":
                sample["error"] = "SpeechLLM client did not return a response"
                logger.error(f"Sample {sample_id}: SpeechLLM client did not return a response")

        except Exception as e:
            sample["error"] = str(e)
            logger.error(f"Sample {sample_id}: Transcription error: {e}")

        return sample


class RayInferenceEngine:
    """
    Ray-based parallel inference engine for SpeechLLM.

    This class manages Ray actors and tasks for distributed audio
    transcription. It provides both batch and streaming processing
    modes with progress tracking and error handling.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        num_workers: int = 4,
        num_gpus: int = 0,
        context_entities: Optional[str] = None,
    ):
        """
        Initialize the Ray inference engine.

        Args:
            model_name: Model name for SpeechLLM
            config_path: Path to config.yaml
            use_camel: Whether to use Camel AI ChatAgent
            num_workers: Number of Ray workers
            num_gpus: Number of GPUs to use (0 for CPU only)
        """
        self.config_path = config_path
        self.num_workers = num_workers
        self.num_gpus = num_gpus
        self._actors: ActorPool = None
        self.context_entities = context_entities

        # Load config for timeout and max_tasks settings
        self.config = load_config(config_path)
        self.timeout_s = self.config.get("speechllm", {}).get("timeout_s", 60)
        self.max_tasks_per_actor = self.config.get("speechllm", {}).get("max_tasks_per_actor", 50)

        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init(
                num_cpus=num_workers,
                num_gpus=num_gpus,
                ignore_reinit_error=True,
            )
            logger.info(f"Initialized Ray with {num_workers} workers, {num_gpus} GPUs")
        else:
            logger.info("Using existing Ray cluster")

    def _get_actors_pool(self) -> ActorPool:
        """Get or create the actor pool."""
        if self._actors is None:
            # Create actor pool - each actor has its own persistent client
            self._actors = ActorPool(
                [
                    TranscriptionActor.remote(
                        config_path=self.config_path,
                        context_entities=self.context_entities,
                    )
                    for _ in range(0,self.num_workers)
                ]
            )
            logger.info(f"Created {self.num_workers} TranscriptionActors")
        return self._actors

    def _append_result_to_jsonl(
        self,
        result: Dict[str, Any],
        output_path: str,
    ) -> None:
        """
        Append a single result to the output JSONL file (streaming write).

        Args:
            result: Single transcription result
            output_path: Path to the output JSONL file
        """
        with open(output_path, "a") as f:
            f.write(json.dumps(result) + "\n")

    def transcribe(
        self,
        input_path: Optional[str] = None,
        output_path: Optional[str] = None,
        samples: Optional[List[Dict[str, Any]]] = None,
        language_codes: Optional[List[str]] = None,
        max_samples: Optional[int] = None,
        batch_size: int = 8,
        progress_callback: Optional[callable] = None,
    ) -> List[Dict[str, Any]]:

        if input_path:
            samples = load_samples_from_jsonl(
                jsonl_path=input_path,
                language_codes=language_codes,
                max_samples=max_samples,
            )
        elif samples is None:
            raise ValueError("Either input_path or samples must be provided")

        total_samples = len(samples)
        logger.info(f"Processing {total_samples} samples with {self.num_workers} workers")

        if output_path and os.path.exists(output_path):
            os.remove(output_path)

        if not samples:
            return []

        TIMEOUT_S = self.timeout_s
        MAX_TASKS_PER_ACTOR = self.max_tasks_per_actor

        actors = [
            TranscriptionActor.remote(
                config_path=self.config_path,
                context_entities=self.context_entities,
            )
            for _ in range(self.num_workers)
        ]

        actor_task_count = {actor: 0 for actor in actors}
        pending_tasks = {}  # ref -> (actor, sample)

        sample_iter = iter(samples)

        successful = 0
        failed = 0
        completed = 0

        # Initial scheduling
        for actor in actors:
            try:
                sample = next(sample_iter)
            except StopIteration:
                break

            ref = actor.transcribe.remote(sample=sample)
            pending_tasks[ref] = (actor, sample)

        while pending_tasks:
            done, _ = ray.wait(
                list(pending_tasks.keys()),
                timeout=TIMEOUT_S,
                num_returns=1,
            )

            if not done:
                # Timeout: assume one task is stuck
                stuck_ref = list(pending_tasks.keys())[0]
                actor, sample = pending_tasks.pop(stuck_ref)

                logger.warning(
                    f"Timeout reached. Restarting actor for sample {sample.get('sample_id')}"
                )

                # Kill stuck actor
                ray.kill(actor)

                # Replace with new actor
                new_actor = TranscriptionActor.remote(
                    config_path=self.config_path,
                    context_entities=self.context_entities,
                )

                actors.append(new_actor)
                actor_task_count[new_actor] = 0

                failed += 1
                completed += 1

                if progress_callback:
                    progress_callback(completed, total_samples)

                continue

            ref = done[0]
            actor, sample = pending_tasks.pop(ref)

            try:
                result_data = ray.get(ref)

                self._append_result_to_jsonl(result_data, output_path)

                if result_data.get("error") is None:
                    successful += 1
                else:
                    failed += 1

            except Exception as e:
                logger.error(f"Error retrieving result: {e}")
                failed += 1

            completed += 1
            actor_task_count[actor] += 1

            # Recycle actor if needed
            if actor_task_count[actor] >= MAX_TASKS_PER_ACTOR:
                logger.info("Recycling actor to avoid memory or GPU issues")

                ray.kill(actor)

                new_actor = TranscriptionActor.remote(
                    config_path=self.config_path,
                    context_entities=self.context_entities,
                )

                actors.append(new_actor)
                actor_task_count[new_actor] = 0
                actor = new_actor

            # Assign next task
            try:
                next_sample = next(sample_iter)
                new_ref = actor.transcribe.remote(sample=next_sample)
                pending_tasks[new_ref] = (actor, next_sample)
            except StopIteration:
                pass

            if progress_callback:
                progress_callback(completed, total_samples)

            logger.info(f"Completed {completed}/{total_samples}")

        logger.info(f"Finished: {successful} successful, {failed} failed")

        results = []
        if output_path and os.path.exists(output_path):
            results = load_samples_from_jsonl(output_path)

        return results

    def shutdown(self):
        """Shutdown Ray cluster."""
        if ray.is_initialized():
            ray.shutdown()
            logger.info("Ray cluster shutdown")

