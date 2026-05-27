"""
Approach A: Phonetic Embedding Similarity Retriever using SONAR

This approach creates a shared embedding space where both audio segments
and entity names are represented as vectors using META SONAR models.
- Speech embeddings: SONAR speech encoder for audio input
- Uses FAISS for fast similarity search
- Supports mel spectrogram pause detection for better audio segmentation
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import faiss
import numpy as np
import torch
import torchaudio

from speechllm.config.config_loader import load_config
from speechllm.logger import get_logger
from speechllm.retrieval.mel_pause_segmenter import MelPauseSegmenter, create_segmenter_from_config
from speechllm.schema.schemas import RetrievedEntity, RetrievalMethod, RetrievalResult

logger = get_logger(__name__, "phonetic_sonar.log")

# SONAR imports
from sonar.inference_pipelines.speech import SpeechToEmbeddingModelPipeline

# Language code to SONAR speech encoder mapping
SONAR_SPEECH_ENCODERS = {
    "de": "sonar_speech_encoder_deu",  # German
    "fr": "sonar_speech_encoder_fra",  # French
    "it": "sonar_speech_encoder_ita",  # Italian
    "es": "sonar_speech_encoder_spa",  # Spanish
}

DEFAULT_SONAR_ENCODER = "sonar_speech_encoder_deu"


def get_sonar_speech_encoder(language_code: str) -> str:
    """
    Get the appropriate SONAR speech encoder for a language code.
    
    Args:
        language_code: ISO 639-1 language code (e.g., 'de', 'fr', 'it', 'es', 'en')
        
    Returns:
        SONAR speech encoder name
    """

    return SONAR_SPEECH_ENCODERS.get(language_code, DEFAULT_SONAR_ENCODER)



class PhoneticEmbeddingRetriever:
    """
    Retrieves entities using phonetic embedding similarity with META SONAR.
    
    This retriever:
    1. Encodes entity names (named_entity column) into text embeddings using SONAR text encoder
    2. Builds a FAISS index for fast similarity search
    3. Encodes input audio using SONAR speech encoder
    4. Searches the text embedding index using speech embeddings
    """

    def __init__(
        self,
        faiss_index_path: Optional[str] = None,
        config_path: Optional[str] = None,
        device: str = "cuda",
        top_k: Optional[int] = None,
        min_score: float = 0.3,
    ):
        """
        Initialize the phonetic embedding retriever with META SONAR.
        
        Args:
            entity_file: Path to JSON file containing entity bias list (legacy format)
            dataset: List of dicts with 'named_entity' column for text embeddings
            named_entity_column: Column name for entity text in dataset
            faiss_index_path: Optional path to pre-built FAISS index
            config_path: Path to config file for SONAR settings
            device: Device for inference (cuda or cpu)
            top_k: Maximum entities to retrieve (from config if not provided)
            min_score: Minimum similarity threshold
        """

        self.config_path = config_path
        self.device = device if torch.cuda.is_available() else "cpu"
        self.min_score = min_score
        
        # Load config for settings
        self.config = load_config(config_path) if config_path else None
        retrieval_cfg = self.config.retrieval if self.config else {}
        sonar_cfg = retrieval_cfg.get("sonar", {}) if self.config else {}
        
        # Get top_k from config if not provided
        if top_k is None:
            top_k = sonar_cfg.get("num_entities", retrieval_cfg.get("top_k", 30))
        self.top_k = top_k
        
        # Get index output path from config (used for both FAISS index and entities JSON)
        self.index_output_path = sonar_cfg.get("index_output_path", "data/generated/sonar_faiss_index.bin")
        
        # Use faiss_index_path from param, or fall back to config
        self.faiss_index_path = faiss_index_path or self.index_output_path
        
        # Get auto-segment threshold
        self.auto_segment_threshold = retrieval_cfg.get("auto_segment_threshold", 10.0)
        self.segment_duration = retrieval_cfg.get("segment_duration", 10.0)
        
        # Get mel pause segmentation settings
        self.use_mel_pause_segmentation = retrieval_cfg.get("use_mel_pause_segmentation", False)
        logger.info(f"Config check: use_mel_pause_segmentation={self.use_mel_pause_segmentation}")
        # Initialize mel pause segmenter if enabled
        self.mel_pause_segmenter: Optional[MelPauseSegmenter] = None
        if self.use_mel_pause_segmentation:
            logger.info("Initializing Mel Pause Segmenter for audio segmentation")
            self.mel_pause_segmenter = create_segmenter_from_config(
                self.config.raw if self.config else {}
            )
        
        # Initialize SONAR encoders (lazy loading)
        self.speech_encoder = None
        self.faiss_index = None
        self.embedding_dim = None
        
        # Load entities from JSON file created by build_sonar_index.py
        self.entities = self._load_entities_from_index()
        
        logger.info(
            f"Initialized PhoneticEmbeddingRetriever with {len(self.entities)} entities using SONAR"
        )
    
    def _load_entities_from_index(self) -> List[Dict]:
        """
        Load entities from the JSON file created by build_sonar_index.py.
        
        The index builder saves entities to a JSON file with the same path as the
        FAISS index but with '_entities.json' suffix.
        
        Returns:
            List of entity dictionaries
        """
        # Determine the entities JSON path
        entities_path = None
        
        # First, try to get from faiss_index_path
        if self.faiss_index_path:
            entities_path = self.faiss_index_path.replace(".bin", "_entities.json")
        
        # If not found, try from config index_output_path
        if not entities_path or not Path(entities_path).exists():
            entities_path = self.index_output_path.replace(".bin", "_entities.json")
        
        # Try to load from the entities JSON file
        if entities_path and Path(entities_path).exists():
            logger.info(f"Loading entities from: {entities_path}")
            with open(entities_path, "r", encoding="utf-8") as f:
                entities = json.load(f)
            return entities

        
        logger.warning("No entities found - index may not be built yet")
        return []



    def _ensure_speech_encoder(self, language_code: str = "en"):
        """
        Lazy load SONAR speech encoder for the specified language.
        
        Args:
            language_code: ISO 639-1 language code (e.g., 'de', 'fr', 'it', 'es', 'en')
        """
        encoder_name = get_sonar_speech_encoder(language_code)

        # Check if we already have the right encoder loaded
        if self.speech_encoder is not None and getattr(self, '_current_encoder', None) == encoder_name:
            return
        
        logger.info(f"Loading SONAR speech encoder: {encoder_name} for language: {language_code}")
        self.speech_encoder = SpeechToEmbeddingModelPipeline(
            encoder=encoder_name,
            device=torch.device('cuda'),
        )
        # Store the current encoder name for future checks
        self._current_encoder = encoder_name
        logger.info(f"SONAR speech encoder loaded: {encoder_name}")

    def _ensure_faiss_index(self):
        """Initialize or load FAISS index."""
        if self.faiss_index is not None:
            return
            
        # Try to load pre-built index
        if self.faiss_index_path and Path(self.faiss_index_path).exists():
            logger.info(f"Loading FAISS index from {self.faiss_index_path}")
            self.faiss_index = faiss.read_index(self.faiss_index_path)
            return
        
        logger.warning(" Index not initialized or loaded")

    def _encode_audio(self, audio_path: str, language_code: str = "de") -> np.ndarray:
        """
        Encode audio file into embedding vector using SONAR speech encoder.
        
        Args:
            audio_path: Path to the audio file
            language_code: ISO 639-1 language code for selecting the encoder
        """
        self._ensure_speech_encoder(language_code)
        
        # SONAR speech encoder expects audio file path or waveform
        embedding = self.speech_encoder.predict([audio_path])
        
        if hasattr(embedding, 'cpu'):
            embedding = embedding.cpu().numpy()
        
        return embedding.squeeze().astype(np.float32)

    def _retrieve_with_segments(
        self,
        audio_path: str,
        segment_duration: float = 5.0,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        language_code: str = "en",
    ) -> RetrievalResult:
        """
        Retrieve entities by segmenting long audio (private method).
        
        Args:
            audio_path: Path to input audio file
            segment_duration: Duration of each segment in seconds
            top_k: Override default top_k
            min_score: Override default min_score
            language_code: ISO 639-1 language code for selecting the encoder
            
        Returns:
            RetrievalResult with aggregated entities
        """
        start_time = time.time()
        # top_k = top_k or self.top_k      # moved to ray_inference
        # min_score = min_score or self.min_score  # moved to ray_inference
        min_score = 0.005  # floor threshold; coarse filtering before ray_inference applies final top_k / min_score

        try:
            self._ensure_speech_encoder(language_code)
            self._ensure_faiss_index()

            # Load audio
            waveform, sr = torchaudio.load(audio_path)
            if sr != 16000:
                resampler = torchaudio.transforms.Resample(sr, 16000)
                waveform = resampler(waveform)

            total_samples = waveform.shape[1]
            total_duration = total_samples / 16000.0

            all_scores = {}

            # Determine segmentation approach
            if self.use_mel_pause_segmentation and self.mel_pause_segmenter is not None:
                # Use mel pause detection for intelligent segmentation
                logger.info(f"Using mel pause segmentation for {audio_path}")

                # Reuse the already-loaded waveform (both use 16000 Hz — no resampling needed)
                y_mono = waveform.mean(dim=0).numpy()  # mono float32 at 16000 Hz
                segments, _ = self.mel_pause_segmenter.process(audio_path, y=y_mono)
                logger.info(f"Mel pause segmentation created {len(segments)} segments")

                # Process each segment
                for seg in segments:
                    start_sample = int(seg.start_time * 16000)
                    end_sample = int(seg.end_time * 16000)
                    segment = waveform[:, start_sample:end_sample]

                    # Skip very short segments
                    if segment.shape[1] < 1600:  # Less than 0.1 seconds
                        continue

                    # Save segment to temp file for SONAR
                    import tempfile
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                        tmp_path = tmp.name
                        torchaudio.save(tmp_path, segment, 16000)

                    try:
                        emb = self._encode_audio(tmp_path, language_code).reshape(1, -1).astype(np.float32)
                        faiss.normalize_L2(emb)

                        # range_search returns all entities with similarity >= min_score
                        _, seg_scores, seg_indices = self.faiss_index.range_search(emb, min_score)

                        for score, idx in zip(seg_scores, seg_indices):
                            name = self.entities[idx].get("name", "")
                            # Max-pool scores across segments
                            all_scores[name] = max(all_scores.get(name, 0), float(score))
                    finally:
                        Path(tmp_path).unlink(missing_ok=True)
            else:
                # Use fixed-duration segmentation (original approach)
                logger.debug('Using fixed duration segmentation')
                segment_samples = int(segment_duration * 16000)

                for start in range(0, total_samples, segment_samples):
                    end = min(start + segment_samples, total_samples)
                    segment = waveform[:, start:end]

                    # Save segment to temp file for SONAR
                    import tempfile
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                        tmp_path = tmp.name
                        torchaudio.save(tmp_path, segment, 16000)

                    try:
                        emb = self._encode_audio(tmp_path, language_code).reshape(1, -1).astype(np.float32)
                        faiss.normalize_L2(emb)

                        # range_search returns all entities with similarity >= min_score
                        _, seg_scores, seg_indices = self.faiss_index.range_search(emb, min_score)

                        for score, idx in zip(seg_scores, seg_indices):
                            name = self.entities[idx].get("name", "")
                            all_scores[name] = max(all_scores.get(name, 0), float(score))
                    finally:
                        Path(tmp_path).unlink(missing_ok=True)

            # Sort descending; ray_inference applies final top_k / min_score filtering
            all_ranked = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
            # ranked = all_ranked[:top_k]   # moved to ray_inference
            retrieved_entities = [
                RetrievedEntity(
                    name=name,
                    phonemes=next((e for e in self.entities if e.get("name") == name), {}).get("phonemes", ""),
                    entity_type=next((e for e in self.entities if e.get("name") == name), {}).get("type", "UNKNOWN"),
                    similarity_score=score,
                )
                for name, score in all_ranked
            ]
            
            return RetrievalResult(
                audio_path=audio_path,
                retrieved_entities=retrieved_entities,
                num_entities_retrieved=len(retrieved_entities),
                method_used=RetrievalMethod.EMBEDDING,
                processing_time_ms=(time.time() - start_time) * 1000,
            )
            
        except Exception as e:
            logger.error(f"Segmented retrieval failed: {e}")
            return RetrievalResult(audio_path=audio_path, error=str(e), method_used=RetrievalMethod.EMBEDDING)

    def retrieve(
        self,
        audio_path: str,
        duration: Optional[float] = None,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        language_code: str = "en",
    ) -> RetrievalResult:
        """
        Retrieve relevant entities from audio using SONAR embeddings.
        
        Automatically segments audio if longer than auto_segment_threshold.
        
        Args:
            audio_path: Path to input audio file
            duration: Duration of audio in seconds (if known, avoids re-loading audio)
            top_k: Override default top_k
            min_score: Override default min_score
            language_code: ISO 639-1 language code (e.g., 'de', 'fr', 'it', 'es', 'en')
            
        Returns:
            RetrievalResult with retrieved entities
        """
        start_time = time.time()
        # top_k = top_k or self.top_k      # moved to ray_inference
        # min_score = min_score or self.min_score  # moved to ray_inference
        min_score = 0.005  # floor threshold; coarse filtering before ray_inference applies final top_k / min_score

        try:
            # Get duration if not provided
            if duration is None:
                waveform, sr = torchaudio.load(audio_path)
                duration = waveform.shape[1] / sr

            # Use segmented retrieval for long audio
            if duration > self.auto_segment_threshold:
                logger.info(f"Audio duration {duration:.1f}s > {self.auto_segment_threshold}s, using segmented retrieval")
                return self._retrieve_with_segments(
                    audio_path,
                    segment_duration=self.segment_duration,
                    language_code=language_code,
                )

            # Single encoding for short audio
            self._ensure_speech_encoder(language_code)
            self._ensure_faiss_index()

            # Encode input audio
            audio_embedding = self._encode_audio(audio_path, language_code).reshape(1, -1).astype(np.float32)
            faiss.normalize_L2(audio_embedding)

            # range_search returns all entities with similarity >= min_score
            _, scores, indices = self.faiss_index.range_search(audio_embedding, min_score)

            retrieved_entities = [
                RetrievedEntity(
                    name=self.entities[idx].get("name", ""),
                    phonemes=self.entities[idx].get("phonemes", ""),
                    entity_type=self.entities[idx].get("type", "UNKNOWN"),
                    similarity_score=float(score),
                )
                for score, idx in sorted(zip(scores, indices), key=lambda x: x[0], reverse=True)
            ]
            
            return RetrievalResult(
                audio_path=audio_path,
                retrieved_entities=retrieved_entities,
                num_entities_retrieved=len(retrieved_entities),
                method_used=RetrievalMethod.EMBEDDING,
                processing_time_ms=(time.time() - start_time) * 1000,
            )
            
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return RetrievalResult(audio_path=audio_path, error=str(e), method_used=RetrievalMethod.EMBEDDING)

    def save_index(self, index_path: Optional[str] = None):
        """Save FAISS index to file."""
        self._ensure_faiss_index()
        if self.faiss_index is None:
            logger.warning("No index to save")
            return
            
        save_path = index_path or self.index_output_path
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.faiss_index, save_path)
        logger.info(f"FAISS index saved to {save_path}")


