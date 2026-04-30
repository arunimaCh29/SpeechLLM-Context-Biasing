"""
Approach D: Hybrid Phoneme Sequence Matching Retriever

This approach extracts a phoneme sequence directly from the input audio 
using a phoneme recognition model, then matches that sequence against 
the phoneme representations in the bias list using string similarity algorithms.

Uses wav2vec2 for phoneme recognition and Levenshtein distance for matching.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torchaudio

from speechllm.logger import get_logger
from speechllm.schema.schemas import RetrievedEntity, RetrievalMethod, RetrievalResult

logger = get_logger(__name__, "retrieval.log")

# Try to import Levenshtein, fallback to difflib if not available
try:
    from Levenshtein import ratio as levenshtein_ratio
    HAS_LEVENSHTEIN = True
except ImportError:
    from difflib import SequenceMatcher
    levenshtein_ratio = lambda s1, s2: SequenceMatcher(None, s1, s2).ratio()
    HAS_LEVENSHTEIN = False
    logger.warning("python-Levenshtein not installed, using difflib for similarity")


class PhonemeRecognizer:
    """
    Extracts phoneme sequences from audio using wav2vec2 fine-tuned for phoneme recognition.
    """

    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-lv-60-espeak-cv-ft",
        device: str = "cuda",
    ):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.processor = None
        self.model = None

    def _init(self):
        """Lazy initialization of the model."""
        if self.model is not None:
            return
        
        logger.info(f"Loading phoneme recognizer: {self.model_name}")
        from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
        
        self.processor = Wav2Vec2Processor.from_pretrained(self.model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(self.model_name).to(self.device)
        self.model.eval()
        logger.info(f"Phoneme recognizer loaded on {self.device}")

    def recognize(self, audio_path: str) -> str:
        """
        Extract phoneme sequence from audio file.
        
        Returns:
            String of space-separated phonemes (e.g., "ð ʌ s ɑː t j ʌ n ʌ d ɛ l ʌ")
        """
        self._init()
        
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # Resample to 16kHz
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
        
        inputs = self.processor(
            waveform.squeeze().numpy(),
            sampling_rate=16000,
            return_tensors="pt",
        ).to(self.device)
        
        with torch.no_grad():
            logits = self.model(**inputs).logits
        
        predicted_ids = torch.argmax(logits, dim=-1)
        phonemes = self.processor.batch_decode(predicted_ids)[0]
        
        return phonemes

    def recognize_segments(
        self, audio_path: str, segment_duration: float = 5.0
    ) -> List[str]:
        """
        Extract phonemes per segment for long audio.
        
        Returns:
            List of phoneme strings, one per segment
        """
        self._init()
        
        waveform, sample_rate = torchaudio.load(audio_path)
        
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
            sample_rate = 16000
        
        segment_samples = int(segment_duration * sample_rate)
        total_samples = waveform.shape[1]
        
        segments = []
        for start in range(0, total_samples, segment_samples):
            end = min(start + segment_samples, total_samples)
            segment = waveform[:, start:end]
            
            inputs = self.processor(
                segment.squeeze().numpy(),
                sampling_rate=16000,
                return_tensors="pt",
            ).to(self.device)
            
            with torch.no_grad():
                logits = self.model(**inputs).logits
            
            predicted_ids = torch.argmax(logits, dim=-1)
            phonemes = self.processor.batch_decode(predicted_ids)[0]
            segments.append(phonemes)
        
        return segments


class PhonemeMatcher:
    """
    Matches extracted audio phonemes against entity phonemes using sliding window
    and Levenshtein similarity.
    """

    def __init__(self, entities: List[Dict]):
        self.entities = entities
        
        # Pre-process entity phonemes for matching
        for entity in self.entities:
            entity["phonemes_normalized"] = self._normalize_phonemes(
                entity.get("phonemes", "")
            )

    def _normalize_phonemes(self, phonemes: str) -> str:
        """Normalize phonemes for matching."""
        if not phonemes:
            return ""
        # Remove common separators and normalize whitespace
        normalized = phonemes.replace("|", " ").replace(".", " ")
        normalized = " ".join(normalized.split())
        return normalized.lower()

    def match(
        self,
        audio_phonemes: str,
        top_k: int = 30,
        min_score: float = 0.4,
    ) -> List[Dict]:
        """
        Match audio phoneme sequence against all entities.
        
        Args:
            audio_phonemes: Phoneme string extracted from audio
            top_k: Maximum entities to return
            min_score: Minimum similarity threshold
            
        Returns:
            Ranked list of matching entities with scores
        """
        audio_normalized = self._normalize_phonemes(audio_phonemes)
        
        scored_entities = []
        
        for entity in self.entities:
            entity_phonemes = entity.get("phonemes_normalized", "")
            
            if not entity_phonemes:
                continue
            
            # Compute best match score using sliding window
            score = self._sliding_window_score(audio_normalized, entity_phonemes)
            
            if score >= min_score:
                scored_entities.append({
                    "name": entity.get("name", ""),
                    "phonemes": entity.get("phonemes", ""),
                    "type": entity.get("type", "UNKNOWN"),
                    "similarity_score": score,
                })
        
        # Sort by score descending
        scored_entities.sort(key=lambda x: x["similarity_score"], reverse=True)
        
        return scored_entities[:top_k]

    def _sliding_window_score(self, audio_phonemes: str, entity_phonemes: str) -> float:
        """
        Slide entity phoneme pattern over audio phonemes.
        Return the best Levenshtein ratio found.
        """
        entity_len = len(entity_phonemes)
        audio_len = len(audio_phonemes)
        
        if entity_len == 0:
            return 0.0
        
        if audio_len < entity_len:
            # Audio shorter than entity — compare directly
            return levenshtein_ratio(audio_phonemes, entity_phonemes)
        
        best_score = 0.0
        
        # Slide window of entity_len over audio
        # Use step size for efficiency with long audio
        step = max(1, entity_len // 4)
        
        for i in range(0, audio_len - entity_len + 1, step):
            window = audio_phonemes[i:i + entity_len]
            score = levenshtein_ratio(window, entity_phonemes)
            best_score = max(best_score, score)
            
            # Early exit if perfect match found
            if best_score >= 0.95:
                break
        
        return best_score

    def match_with_ngrams(
        self,
        audio_phonemes: str,
        top_k: int = 30,
        ngram_size: int = 3,
        min_score: float = 0.3,
    ) -> List[Dict]:
        """
        Alternative matching using phoneme n-gram overlap.
        Faster than sliding window for very long audio.
        """
        audio_normalized = self._normalize_phonemes(audio_phonemes)
        audio_ngrams = self._get_ngrams(audio_normalized, ngram_size)
        
        scored_entities = []
        
        for entity in self.entities:
            entity_phonemes = entity.get("phonemes_normalized", "")
            entity_ngrams = self._get_ngrams(entity_phonemes, ngram_size)
            
            if not entity_ngrams:
                continue
            
            # Jaccard-like overlap score
            overlap = len(audio_ngrams & entity_ngrams)
            score = overlap / len(entity_ngrams)
            
            if score >= min_score:
                scored_entities.append({
                    "name": entity.get("name", ""),
                    "phonemes": entity.get("phonemes", ""),
                    "type": entity.get("type", "UNKNOWN"),
                    "similarity_score": score,
                })
        
        scored_entities.sort(key=lambda x: x["similarity_score"], reverse=True)
        return scored_entities[:top_k]

    def _get_ngrams(self, text: str, n: int) -> set:
        """Extract character n-grams from text."""
        return set(text[i:i + n] for i in range(len(text) - n + 1))


class HybridEntityRetriever:
    """
    Complete hybrid pipeline: Audio → Phoneme Recognition → Phoneme Matching → Ranked Entities
    """

    def __init__(
        self,
        entity_file: str,
        phoneme_model: str = "facebook/wav2vec2-lv-60-espeak-cv-ft",
        device: str = "cuda",
        top_k: int = 30,
        min_score: float = 0.4,
        use_segments: bool = True,
        segment_duration: float = 5.0,
    ):
        """
        Initialize the hybrid entity retriever.
        
        Args:
            entity_file: Path to JSON file containing entity bias list
            phoneme_model: Phoneme recognition model name
            device: Device for inference
            top_k: Maximum entities to retrieve
            min_score: Minimum similarity threshold
            use_segments: Whether to segment long audio
            segment_duration: Duration of each segment in seconds
        """
        self.entity_file = entity_file
        self.phoneme_model = phoneme_model
        self.device = device if torch.cuda.is_available() else "cpu"
        self.top_k = top_k
        self.min_score = min_score
        self.use_segments = use_segments
        self.segment_duration = segment_duration
        
        # Load entities
        self.entities = self._load_entities()
        
        # Initialize components
        self.recognizer = PhonemeRecognizer(
            model_name=phoneme_model, 
            device=self.device
        )
        self.matcher = PhonemeMatcher(self.entities)
        
        logger.info(
            f"Initialized HybridEntityRetriever with {len(self.entities)} entities"
        )

    def _load_entities(self) -> List[Dict]:
        """Load entities from JSON file."""
        try:
            with open(self.entity_file, "r") as f:
                entities = json.load(f)
            logger.info(f"Loaded {len(entities)} entities from {self.entity_file}")
            return entities
        except FileNotFoundError:
            logger.error(f"Entity file not found: {self.entity_file}")
            return []
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in entity file: {e}")
            return []

    def retrieve(
        self,
        audio_path: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        use_segments: Optional[bool] = None,
        segment_duration: Optional[float] = None,
    ) -> RetrievalResult:
        """
        Retrieve relevant entities from audio.
        
        Args:
            audio_path: Path to input audio file
            top_k: Override default top_k
            min_score: Override default min_score
            use_segments: Override segment processing
            segment_duration: Override segment duration
            
        Returns:
            RetrievalResult with retrieved entities
        """
        start_time = time.time()
        
        top_k = top_k or self.top_k
        min_score = min_score or self.min_score
        use_segments = use_segments if use_segments is not None else self.use_segments
        segment_duration = segment_duration or self.segment_duration
        
        try:
            if use_segments:
                # Process audio in segments for better matching
                phoneme_segments = self.recognizer.recognize_segments(
                    audio_path, segment_duration=segment_duration
                )
                
                # Aggregate scores across segments
                entity_scores = {}
                
                for segment_phonemes in phoneme_segments:
                    matches = self.matcher.match(
                        audio_phonemes=segment_phonemes,
                        top_k=top_k * 2,  # get more candidates per segment
                        min_score=min_score,
                    )
                    
                    for match in matches:
                        name = match["name"]
                        # Keep maximum score across segments
                        if name not in entity_scores or match["similarity_score"] > entity_scores[name]["similarity_score"]:
                            entity_scores[name] = match
                
                # Sort and return top_k
                results = sorted(
                    entity_scores.values(),
                    key=lambda x: x["similarity_score"],
                    reverse=True,
                )
                retrieved = results[:top_k]
                
            else:
                # Process full audio at once
                audio_phonemes = self.recognizer.recognize(audio_path)
                matches = self.matcher.match(
                    audio_phonemes=audio_phonemes,
                    top_k=top_k,
                    min_score=min_score,
                )
                retrieved = matches
            
            # Convert to RetrievedEntity objects
            retrieved_entities = [
                RetrievedEntity(
                    name=m["name"],
                    phonemes=m["phonemes"],
                    entity_type=m["type"],
                    similarity_score=m["similarity_score"],
                )
                for m in retrieved
            ]
            
            processing_time = (time.time() - start_time) * 1000
            
            return RetrievalResult(
                audio_path=audio_path,
                retrieved_entities=retrieved_entities,
                num_entities_retrieved=len(retrieved_entities),
                method_used=RetrievalMethod.PHONEME,
                processing_time_ms=processing_time,
            )
            
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return RetrievalResult(
                audio_path=audio_path,
                error=str(e),
                method_used=RetrievalMethod.PHONEME,
            )

    def format_for_prompt(self, entities: List[RetrievedEntity]) -> str:
        """
        Format retrieved entities for SpeechLLM prompt.
        
        Args:
            entities: List of retrieved entities
            
        Returns:
            Formatted string for prompt injection
        """
        if not entities:
            return ""
        
        lines = []
        for e in entities:
            lines.append(f"{e.name} ({e.phonemes})")
        
        return (
            "The following named entities are likely present in this audio. "
            "Use them for accurate transcription:\n"
            + "\n".join(lines)
        )