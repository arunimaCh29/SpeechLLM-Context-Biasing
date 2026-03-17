"""
SpeechLLM Inference Engine

This module provides a dedicated inference engine for SpeechLLM models,
separated from evaluation logic.
"""

import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from speechllm.inference_models import InferenceBatch, InferenceResult
from speechllm.logger import get_logger
from speechllm.speechllm_client import AudioTranscription, SpeechLLMClient

logger = get_logger(__name__, "inference_engine.log")


class SpeechLLMInferenceEngine:
    """Dedicated inference engine for SpeechLLM models."""
    
    LANG_NAMES = {
        "en": "English",
        "es": "Spanish", 
        "fr": "French",
        "de": "German",
        "it": "Italian",
    }
    
    def __init__(self, client: SpeechLLMClient, config: Optional[Dict] = None):
        """
        Initialize the inference engine.
        
        Args:
            client: SpeechLLM client for transcription
            config: Configuration dictionary containing prompts and settings
        """
        self.client = client
        self.config = config or {}
        
    def _build_prompt(
        self, 
        language_code: str, 
        use_context: bool = False, 
        context_entities: Optional[str] = None
    ) -> str:
        """
        Build prompt for inference based on configuration.
        
        Args:
            language_code: Language code for the audio
            use_context: Whether to use context in the prompt
            context_entities: Named entities to include in context
            
        Returns:
            Formatted prompt string
        """
        prompts_cfg = self.config.get("evaluation", {})
        
        if use_context and context_entities:
            prompt_template = prompts_cfg.get("context_prompts", {}).get("default", "")
            prompt = prompt_template.format(
                named_entities=context_entities,
                language=self.LANG_NAMES.get(language_code, language_code),
            )
        else:
            prompt_template = prompts_cfg.get("prompts", {}).get("default", "")
            prompt = prompt_template.format(
                language=self.LANG_NAMES.get(language_code, language_code)
            )
        
        return prompt
    
    def infer_single_sample(
        self,
        sample: Dict[str, Any],
        audio_col: str = "full_text_audio_path",
        use_context: bool = False,
        context_entities: Optional[str] = None,
    ) -> InferenceResult:
        """
        Perform inference on a single audio sample.
        
        Args:
            sample: Sample dictionary containing audio metadata
            audio_col: Column name for audio path in sample
            use_context: Whether to use context in the prompt
            context_entities: Named entities to include in context
            
        Returns:
            InferenceResult with transcription and metadata
        """
        sample_id = sample.get("sample_id", "unknown")
        ground_truth = sample.get("text", "")
        audio_path = sample.get(audio_col, "")
        language_code = sample.get("language_1", "en")
        named_entity = sample.get("named_entity")
        
        # Get audio duration
        audio_duration = self.client.get_audio_duration(audio_path)
        
        # Build prompt
        prompt = self._build_prompt(
            language_code=language_code,
            use_context=use_context,
            context_entities=context_entities
        )
        
        # Perform inference with timing
        start_time = time.time()
        try:
            transcription = self.client.transcribe_with_chat_template(
                audio_path=audio_path, 
                prompt=prompt
            )
            inference_time = (time.time() - start_time) * 1000  # Convert to milliseconds
            
            logger.debug(f"Sample {sample_id}: Transcribed '{transcription.text}'")
            
        except Exception as e:
            logger.error(f"Error transcribing {sample_id}: {e}")
            # Create empty transcription on error
            transcription = AudioTranscription(text="", language="unknown")
            inference_time = (time.time() - start_time) * 1000
        
        return InferenceResult(
            sample_id=sample_id,
            audio_path=audio_path,
            ground_truth=ground_truth,
            language_code=language_code,
            named_entity=named_entity,
            audio_duration_ms=audio_duration,
            transcription=transcription,
            prompt_used=prompt,
            inference_timestamp=datetime.utcnow().isoformat(),
            model_name=self.client.model_name,
            inference_time_ms=inference_time,
        )
    
    def infer_dataset(
        self,
        dataset: Any,
        max_samples: Optional[int] = None,
        use_context: bool = False,
        context_entities: Optional[str] = None,
        audio_col: str = "full_text_audio_path",
    ) -> InferenceBatch:
        """
        Perform inference on an entire dataset.
        
        Args:
            dataset: Dataset containing audio samples
            max_samples: Maximum number of samples to process
            use_context: Whether to use context in prompts
            context_entities: Named entities to include in context
            audio_col: Column name for audio path in samples
            
        Returns:
            InferenceBatch with all results
        """
        logger.info(f"Starting inference on dataset with model: {self.client.model_name}")
        
        batch = InferenceBatch(
            model_name=self.client.model_name,
            total_samples=0,
            successful_inferences=0,
            failed_inferences=0,
            batch_timestamp=datetime.utcnow().isoformat(),
        )
        
        n_samples = min(max_samples or len(dataset), len(dataset))
        
        for i in range(n_samples):
            sample = dataset[i]
            
            # Skip samples without audio
            if not sample.get(audio_col):
                logger.warning(f"Sample {i+1}/{n_samples}: No audio path found, skipping")
                continue
                
            result = self.infer_single_sample(
                sample=sample,
                audio_col=audio_col,
                use_context=use_context,
                context_entities=context_entities,
            )
            
            batch.add_result(result)
            
            # Log progress
            if (i + 1) % 10 == 0 or (i + 1) == n_samples:
                logger.info(
                    f"Processed {i + 1}/{n_samples} samples "
                    f"(Success rate: {batch.get_success_rate():.2%})"
                )
        
        logger.info(
            f"Inference completed: {batch.successful_inferences}/{batch.total_samples} successful "
            f"(Success rate: {batch.get_success_rate():.2%})"
        )
        
        return batch