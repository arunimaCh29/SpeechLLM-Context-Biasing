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
from speechllm.retrieval.mel_pause_segmenter import OverlappingWindowSegmenter, create_segmenter_from_config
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
        
        
        # Get index output path from config (used for both FAISS index and entities JSON)
        self.index_output_path = sonar_cfg.get("index_output_path", "data/generated/sonar_faiss_index.bin")
        
        # Use faiss_index_path from param, or fall back to config
        self.faiss_index_path = faiss_index_path or self.index_output_path
        
        # Overlapping-window retrieval parameters
        self.window_k = sonar_cfg.get("window_k", 15)
        self.final_k = sonar_cfg.get("final_k", 30)

        # Always use overlapping window segmentation
        self.segmenter: OverlappingWindowSegmenter = create_segmenter_from_config(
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

        raise FileNotFoundError(
            f"FAISS index not found at '{self.faiss_index_path}'. Build it with "
            "speechllm/retrieval/build_sonar_index.py before running retrieval."
        )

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
        language_code: str = "en",
        transcript: Optional[str] = None,
        entity: Optional[str] = None,
    ) -> RetrievalResult:
        """
        Retrieve entities using overlapping windows across the full audio.

        For each window: encode → top-15 FAISS search (no threshold) → max-pool
        scores per entity across windows → softmax-normalize → return top-30.
        """
        

        start_time = time.time()

        try:
            self._ensure_speech_encoder(language_code)
            self._ensure_faiss_index()

            waveform, sr = torchaudio.load(audio_path)
            if sr != 16000:
                resampler = torchaudio.transforms.Resample(sr, 16000)
                waveform = resampler(waveform)

            y_mono = waveform.mean(dim=0).numpy()
            segments, _ = self.segmenter.process(
                audio_path, y=y_mono, transcript=transcript, entity=entity, language_code=language_code
            )
            logger.info(f"Overlapping window segmentation created {len(segments)} segments")

            # Per-window top-K search; max-pool scores across windows per entity
            all_scores: dict = {}
            import tempfile
            for seg in segments:
                start_sample = int(seg.start_time * 16000)
                end_sample = int(seg.end_time * 16000)
                segment = waveform[:, start_sample:end_sample]

                if segment.shape[1] < 1600:  # skip < 0.1s
                    continue

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp_path = tmp.name
                    torchaudio.save(tmp_path, segment, 16000)

                try:
                    emb = self._encode_audio(tmp_path, language_code).reshape(1, -1).astype(np.float32)
                    faiss.normalize_L2(emb)
                    seg_scores, seg_indices = self.faiss_index.search(emb, self.window_k)
                    for score, idx in zip(seg_scores[0], seg_indices[0]):
                        if idx == -1:  # FAISS sentinel for padding
                            continue
                        name = self.entities[idx].get("name", "")
                        all_scores[name] = max(all_scores.get(name, 0.0), float(score))
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
            

            all_ranked = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)[:self.final_k]

            entity_lookup = {e["name"]: e for e in self.entities}
            retrieved_entities = [
                RetrievedEntity(
                    name=name,
                    phonemes=entity_lookup.get(name, {}).get("phonemes", ""),
                    entity_type=entity_lookup.get(name, {}).get("type", "UNKNOWN"),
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
        language_code: str = "en",
        transcript: Optional[str] = None,
        entity: Optional[str] = None,
    ) -> RetrievalResult:
        """Retrieve relevant entities from audio using overlapping window segmentation."""
        return self._retrieve_with_segments(
            audio_path, language_code=language_code, transcript=transcript, entity=entity
        )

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


