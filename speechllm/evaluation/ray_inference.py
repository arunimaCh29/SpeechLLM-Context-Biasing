"""
Ray-based Parallel Inference Engine for SpeechLLM

This module provides Ray-based parallel processing for audio transcription
using the SpeechLLM client. It supports distributed inference across
multiple workers with GPU acceleration.
"""

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import torch
import ray
from tqdm import tqdm

from speechllm.config.config_loader import load_config
from speechllm.evaluation.jsonl_dataset import load_samples_from_jsonl
from speechllm.logger import get_logger
from speechllm.schema.schemas import AudioTranscription
from speechllm.speechllm_client import SpeechLLMClient

logger = get_logger(__name__, "ray_inference.log")


# Lazy import for retrieval to avoid circular imports
def _get_retriever(retrieval_config: dict, device: str, config_path: Optional[str] = None):
    """Get the text-bias retriever from config.

    Loads the text index from ``text_index_path`` (falling back to the legacy
    ``faiss_index_path``) and queries it with the SONAR speech encoder + ``speech_proj``.
    """
    from speechllm.retrieval.phonetic_embedding_sonar import PhoneticEmbeddingRetriever

    faiss_index_path =retrieval_config.get("faiss_index_path")

    top_k = retrieval_config.get("top_k", 30)
    min_score = retrieval_config.get("min_score", 0.3)

    return PhoneticEmbeddingRetriever(
        faiss_index_path=faiss_index_path,
        config_path=config_path,
        device=device,
        top_k=top_k,
        min_score=min_score,
        projection_dir=retrieval_config.get("projection_dir"),
        nprobe=retrieval_config.get("nprobe", 16),
    )

@ray.remote(num_cpus=1)
class RetrievalActor:
    """GPU-resident SONAR encoder + projection heads + FAISS, shared by CPU workers.

    Created with ``.options(num_gpus=frac)`` so Ray exposes the GPU to it. A small
    pool of these serves many CPU-only ``TranscriptionActor`` workers, so the
    encoder is loaded once per pool member instead of once per worker.
    """

    def __init__(self, config_path: Optional[str] = None):
        retrieval_config = load_config(config_path).get("retrieval", {})
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.retriever = _get_retriever(retrieval_config, device, config_path=config_path)
        logger.info(f"RetrievalActor ready on {device}")

    def retrieve(self, audio_path: str, language_code: str = "en"):
        """Return the top-k retrieved entities for one utterance."""
        return self.retriever.retrieve(
            audio_path, language_code=language_code
        ).retrieved_entities


@ray.remote(num_cpus=1)
class TranscriptionActor:
    """
    Ray Actor that maintains a persistent SpeechLLMClient.

    This actor creates the client once and reuses it for all transcriptions,
    avoiding the overhead of creating a new client for each task. Retrieval is
    delegated to a GPU-resident ``RetrievalActor`` so this worker stays CPU-only.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        context_entities: Optional[str] = None,
        retrieval_actor=None,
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

        # Retrieval is delegated to a GPU-resident RetrievalActor (this worker is
        # CPU-only). The handle may be None when retrieval is disabled.
        retrieval_config = self.config.get("retrieval", {})
        self.use_retrieval = retrieval_config.get("use_retrieval", "False")
        self.retrieval_actor = retrieval_actor
        if self.use_retrieval and self.retrieval_actor is not None:
            # Set up retrieval log file
            self.retrieval_log_path = retrieval_config.get("retrieval_log_path", "data/generated/retrieval_log.jsonl")
            Path(self.retrieval_log_path).parent.mkdir(parents=True, exist_ok=True)

        # Initialize tool calling configuration
        speechllm_config = self.config.get("speechllm", {})
        
        logger.info(
            f"TranscriptionActor initialized (use_context={self.use_context}, phoneme_prompt={self.phoneme_prompt}, no_json_output={self.no_json_output}, use_retrieval={self.use_retrieval})"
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
        audio_path_local = os.path.join(self.config.paths.get('audio_dir'),sample.get("full_text_audio_path", ""))
        audio_path = os.path.join(self.config.paths.get('pod_path'),sample.get("full_text_audio_path", ""))
        language_code = sample.get("language_1", "en")

        sample.setdefault("predicted", "")
        sample.setdefault("predicted_language", "unknown")
        sample.setdefault("audio_duration_ms", 0.0)
        sample.setdefault("error", None)

        if not audio_path_local or not os.path.exists(audio_path_local):
            sample["error"] = f"Audio file not found: {audio_path_local}"
            logger.warning(f"Sample {sample_id}: {sample['error']}")
            return sample

        try:
            # Get audio duration from dataset if available (in seconds)
            audio_duration = sample.get("duration")
            
            # Retrieve entities from audio if retrieval is configured
            retrieved_entities = None
            if self.use_retrieval and self.retrieval_actor is not None:
                try:
                    retrieved_entities = ray.get(
                        self.retrieval_actor.retrieve.remote(
                            audio_path_local,
                            language_code,
                        )
                    )
                    logger.debug(f"Sample {sample_id}: Retrieved {len(retrieved_entities)} entities")
                    
                    # Log retrieved entities to file
                    if retrieved_entities and hasattr(self, 'retrieval_log_path'):
                        log_entry = {
                            "sample_id": sample_id,
                            "audio_path": audio_path_local,
                            "language_code": language_code,
                            "retrieved_entities": [
                                {
                                    "name": e.name,
                                    "phonemes": e.phonemes,
                                    "entity_type": e.entity_type,
                                    "similarity_score": e.similarity_score
                                }
                                for e in retrieved_entities
                            ],
                            "num_entities": len(retrieved_entities)
                        }
                        with open(self.retrieval_log_path, "a") as f:
                            f.write(json.dumps(log_entry) + "\n")
                except Exception as e:
                    logger.warning(f"Sample {sample_id}: Entity retrieval failed: {e}")
            
            # Determine which entities to use: per-sample override (e.g. replayed
            # from a retrieval log), the global context string, or live retrieval.
            entities_to_use = None
            sample_context_entities = sample.get("context_entities")
            if self.use_context and sample_context_entities:
                entities_to_use = sample_context_entities
            elif self.use_context and self.context_entities:
                # Use pre-provided context entities
                entities_to_use = self.context_entities
            elif retrieved_entities:
                # Format retrieved entities for prompt
                lines = []
                for e in retrieved_entities:
                    if self.phoneme_prompt:
                        lines.append(f"{e.name}: {e.phonemes}")
                    else:
                        lines.append(e.name)
                entities_to_use = ",".join(lines)
            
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
            
           
            transcription = self.client.transcribe_with_chat_template(
                    audio_path=audio_path,
                    prompt=prompt,
                )
            duration_ms = self.client.get_audio_duration(audio_path_local)
            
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
        sample_context_map: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize the Ray inference engine.

        Args:
            model_name: Model name for SpeechLLM
            config_path: Path to config.yaml
            use_camel: Whether to use Camel AI ChatAgent
            num_workers: Number of Ray workers
            num_gpus: Number of GPUs to use (0 for CPU only)
            context_entities: Single context string applied to every sample
            sample_context_map: Per-sample_id context override (takes precedence
                over context_entities); e.g. entities replayed from a retrieval log
        """
        self.config_path = config_path
        self.num_workers = num_workers
        self.num_gpus = num_gpus
        self.context_entities = context_entities
        self.sample_context_map = sample_context_map or {}

        # Load config for timeout and max_tasks settings
        self.config = load_config(config_path)
        self.timeout_s = self.config.get("speechllm", {}).get("timeout_s", 60)
        self.max_tasks_per_actor = self.config.get("speechllm", {}).get("max_tasks_per_actor", 100)
        # How often the scheduler wakes to reap finished tasks / check deadlines,
        # and how many times a timed-out sample is retried before it is recorded
        # as an error (instead of being silently dropped).
        self.poll_interval_s = self.config.get("speechllm", {}).get("poll_interval_s", 5)
        self.max_retries = self.config.get("speechllm", {}).get("max_retries", 2)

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

        # GPU-resident retrieval pool: SONAR encoder + heads + FAISS loaded once
        # per pool member and shared by all CPU-only TranscriptionActors. CPU
        # workers are round-robined across these handles via _new_actor().
        retrieval_config = self.config.get("retrieval", {})
        self.use_retrieval = retrieval_config.get("use_retrieval", False)
        self.num_retrieval_actors = retrieval_config.get("num_retrieval_actors", 2)
        self._retrieval_actors: List = []
        self._rr = 0
        if self.use_retrieval and num_gpus > 0:
            frac = num_gpus / self.num_retrieval_actors
            self._retrieval_actors = [
                RetrievalActor.options(num_gpus=frac).remote(config_path=self.config_path)
                for _ in range(self.num_retrieval_actors)
            ]
            logger.info(
                f"Created {self.num_retrieval_actors} RetrievalActors "
                f"({frac:.3f} GPU each)"
            )

    def _new_actor(self):
        """Create a CPU-only TranscriptionActor with a round-robin retrieval handle."""
        retrieval_actor = None
        if self._retrieval_actors:
            retrieval_actor = self._retrieval_actors[self._rr % len(self._retrieval_actors)]
            self._rr += 1
        return TranscriptionActor.remote(
            config_path=self.config_path,
            context_entities=self.context_entities,
            retrieval_actor=retrieval_actor,
        )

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

        if self.sample_context_map:
            matched = 0
            for sample in samples:
                ctx = self.sample_context_map.get(sample.get("sample_id"))
                if ctx:
                    sample["context_entities"] = ctx
                    matched += 1
            logger.info(
                f"Injected per-sample context for {matched}/{len(samples)} samples "
                f"from sample_context_map ({len(self.sample_context_map)} entries)"
            )

        total_samples = len(samples)
        logger.info(f"Processing {total_samples} samples with {self.num_workers} workers")

        if output_path and os.path.exists(output_path):
            os.remove(output_path)

        if not samples:
            return []

        TIMEOUT_S = self.timeout_s
        POLL_S = min(self.poll_interval_s, TIMEOUT_S)
        MAX_TASKS_PER_ACTOR = self.max_tasks_per_actor
        MAX_RETRIES = self.max_retries

        actors = [self._new_actor() for _ in range(self.num_workers)]
        actor_task_count = {actor: 0 for actor in actors}

        # ref -> (actor, sample, dispatched_at, attempts). One in-flight task per
        # actor, so an actor never appears under two refs.
        pending_tasks: Dict[Any, tuple] = {}
        sample_iter = iter(samples)

        successful = 0
        failed = 0
        completed = 0

        def dispatch(actor, sample, attempts):
            """Launch a transcription task, recording when and on which attempt."""
            ref = actor.transcribe.remote(sample=sample)
            pending_tasks[ref] = (actor, sample, time.monotonic(), attempts)

        def replace_actor(actor):
            """Kill ``actor``, drop it from tracking, and return a fresh one."""
            ray.kill(actor)
            if actor in actors:
                actors.remove(actor)
            actor_task_count.pop(actor, None)
            fresh = self._new_actor()
            actors.append(fresh)
            actor_task_count[fresh] = 0
            return fresh

        # Initial scheduling: one sample per actor.
        for actor in actors:
            try:
                dispatch(actor, next(sample_iter), attempts=0)
            except StopIteration:
                break

        pbar = tqdm(total=total_samples, desc="Transcribing", unit="sample")
        while pending_tasks:
            # Wake every POLL_S to reap finished work and check deadlines, instead
            # of blocking a full TIMEOUT_S when nothing has finished yet.
            done, _ = ray.wait(
                list(pending_tasks.keys()),
                timeout=POLL_S,
                num_returns=1,
            )

            # (a) Reap a finished task: record result, recycle the actor if it has
            #     hit its task cap, then hand it the next input sample.
            if done:
                ref = done[0]
                actor, sample, _, _ = pending_tasks.pop(ref)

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

                if actor_task_count[actor] >= MAX_TASKS_PER_ACTOR:
                    logger.info("Recycling actor to avoid memory or GPU issues")
                    actor = replace_actor(actor)

                try:
                    dispatch(actor, next(sample_iter), attempts=0)
                except StopIteration:
                    pass

                pbar.update(1)
                if progress_callback:
                    progress_callback(completed, total_samples)

            # (b) Kill only tasks past their OWN deadline and RETRY the sample on a
            #     fresh actor; record an error only after MAX_RETRIES. This stops
            #     the tail stragglers from each burning a full TIMEOUT_S and being
            #     dropped, and it kills the actually-overdue task (not an arbitrary
            #     one).
            now = time.monotonic()
            overdue = [
                (ref, meta)
                for ref, meta in pending_tasks.items()
                if now - meta[2] > TIMEOUT_S
            ]
            for ref, (actor, sample, _, attempts) in overdue:
                pending_tasks.pop(ref, None)
                fresh = replace_actor(actor)
                if attempts + 1 <= MAX_RETRIES:
                    logger.warning(
                        f"Timeout on sample {sample.get('sample_id')} "
                        f"(attempt {attempts + 1}/{MAX_RETRIES}); retrying"
                    )
                    dispatch(fresh, sample, attempts + 1)
                else:
                    logger.error(
                        f"Sample {sample.get('sample_id')} failed after "
                        f"{MAX_RETRIES} retries; recording error"
                    )
                    sample.setdefault("predicted", "")
                    sample.setdefault("predicted_language", "unknown")
                    sample.setdefault("audio_duration_ms", 0.0)
                    sample["error"] = f"timeout after {MAX_RETRIES} retries"
                    self._append_result_to_jsonl(sample, output_path)
                    failed += 1
                    completed += 1
                    pbar.update(1)
                    if progress_callback:
                        progress_callback(completed, total_samples)

        pbar.close()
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

