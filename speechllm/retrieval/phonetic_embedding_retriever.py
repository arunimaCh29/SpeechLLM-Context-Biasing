"""
Approach A: Phonetic Embedding Similarity Retriever

This approach creates a shared embedding space where both audio segments 
and entity names are represented as vectors. By comparing the audio 
embedding against pre-computed entity embeddings, we can identify which 
entities are acoustically similar to what appears in the audio.

Uses FAISS for fast similarity search and wav2vec2 for audio encoding.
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


class PhoneticEmbeddingRetriever:
    """
    Retrieves entities using phonetic embedding similarity.
    
    This retriever:
    1. Encodes entity reference audio into embeddings using wav2vec2
    2. Builds a FAISS index for fast similarity search
    3. Encodes input audio and searches the index
    """

    def __init__(
        self,
        entity_file: str,
        reference_audio_dir: str,
        faiss_index_path: Optional[str] = None,
        audio_encoder_model: str = "facebook/wav2vec2-base",
        device: str = "cuda",
        top_k: int = 30,
        min_score: float = 0.3,
    ):
        """
        Initialize the phonetic embedding retriever.
        
        Args:
            entity_file: Path to JSON file containing entity bias list
            reference_audio_dir: Directory containing reference audio for entities
            faiss_index_path: Optional path to pre-built FAISS index
            audio_encoder_model: Wav2Vec2 model name for encoding
            device: Device for inference (cuda or cpu)
            top_k: Maximum entities to retrieve
            min_score: Minimum similarity threshold
        """
        self.entity_file = entity_file
        self.reference_audio_dir = Path(reference_audio_dir)
        self.faiss_index_path = faiss_index_path
        self.audio_encoder_model = audio_encoder_model
        self.device = device if torch.cuda.is_available() else "cpu"
        self.top_k = top_k
        self.min_score = min_score
        
        # Load entities
        self.entities = self._load_entities()
        
        # Initialize encoder
        self.processor = None
        self.model = None
        self.faiss_index = None
        
        logger.info(
            f"Initialized PhoneticEmbeddingRetriever with {len(self.entities)} entities"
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

    def _init_encoder(self):
        """Initialize the wav2vec2 encoder."""
        if self.model is not None:
            return
            
        logger.info(f"Loading audio encoder: {self.audio_encoder_model}")
        from transformers import Wav2Vec2Processor, Wav2Vec2Model
        
        self.processor = Wav2Vec2Processor.from_pretrained(self.audio_encoder_model)
        self.model = Wav2Vec2Model.from_pretrained(self.audio_encoder_model)
        self.model.to(self.device)
        self.model.eval()
        logger.info(f"Audio encoder loaded on {self.device}")

    def _init_faiss_index(self):
        """Initialize or load FAISS index."""
        # Try to load pre-built index
        if self.faiss_index_path and Path(self.faiss_index_path).exists():
            logger.info(f"Loading FAISS index from {self.faiss_index_path}")
            import faiss
            self.faiss_index = faiss.read_index(self.faiss_index_path)
            return
        
        # Build new index
        logger.info("Building FAISS index from entity embeddings...")
        self._init_encoder()
        
        embeddings = self._encode_all_entities()
        
        if len(embeddings) == 0:
            logger.warning("No embeddings generated, creating empty index")
            import faiss
            self.faiss_index = faiss.IndexFlatIP(768)
            return
            
        # Normalize for cosine similarity
        import faiss
        faiss.normalize_L2(embeddings)
        
        dim = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(embeddings)
        
        logger.info(f"FAISS index built with {self.faiss_index.ntotal} vectors")

    def _encode_all_entities(self) -> np.ndarray:
        """Encode all entity reference audio into embeddings."""
        embeddings = []
        
        for i, entity in enumerate(self.entities):
            # Try different audio file patterns
            audio_path = None
            for pattern in [
                self.reference_audio_dir / f"entity_{i}.wav",
                self.reference_audio_dir / f"{entity.get('name', f'entity_{i}')}.wav",
                self.reference_audio_dir / f"{entity.get('name', f'entity_{i}')}.mp3",
            ]:
                if pattern.exists():
                    audio_path = pattern
                    break
            
            if audio_path is None:
                logger.warning(f"No audio found for entity {i}: {entity.get('name', 'unknown')}")
                # Use zero embedding as placeholder
                embeddings.append(np.zeros(768, dtype=np.float32))
                continue
            
            try:
                embedding = self._encode_audio(str(audio_path))
                embeddings.append(embedding)
            except Exception as e:
                logger.warning(f"Failed to encode {audio_path}: {e}")
                embeddings.append(np.zeros(768, dtype=np.float32))
        
        return np.array(embeddings, dtype=np.float32)

    def _encode_audio(self, audio_path: str) -> np.ndarray:
        """
        Encode audio file into embedding vector.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Embedding vector of shape (embedding_dim,)
        """
        waveform, sr = torchaudio.load(audio_path)
        
        # Resample to 16kHz
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            waveform = resampler(waveform)
        
        inputs = self.processor(
            waveform.squeeze().numpy(),
            sampling_rate=16000,
            return_tensors="pt",
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Mean pooling over time dimension
        embedding = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
        
        return embedding.astype(np.float32)

    def retrieve(
        self,
        audio_path: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> RetrievalResult:
        """
        Retrieve relevant entities from audio.
        
        Args:
            audio_path: Path to input audio file
            top_k: Override default top_k
            min_score: Override default min_score
            
        Returns:
            RetrievalResult with retrieved entities
        """
        start_time = time.time()
        
        top_k = top_k or self.top_k
        min_score = min_score or self.min_score
        
        # Initialize if needed
        self._init_encoder()
        self._init_faiss_index()
        
        try:
            # Encode input audio
            audio_embedding = self._encode_audio(audio_path)
            audio_embedding = audio_embedding.reshape(1, -1).astype(np.float32)
            
            # Normalize for cosine similarity
            import faiss
            faiss.normalize_L2(audio_embedding)
            
            # Search index
            scores, indices = self.faiss_index.search(audio_embedding, top_k)
            
            # Build results
            retrieved_entities = []
            for score, idx in zip(scores[0], indices[0]):
                if idx >= 0 and score >= min_score:
                    entity = self.entities[idx]
                    retrieved_entities.append(
                        RetrievedEntity(
                            name=entity.get("name", ""),
                            phonemes=entity.get("phonemes", ""),
                            entity_type=entity.get("type", "UNKNOWN"),
                            similarity_score=float(score),
                        )
                    )
            
            processing_time = (time.time() - start_time) * 1000
            
            return RetrievalResult(
                audio_path=audio_path,
                retrieved_entities=retrieved_entities,
                num_entities_retrieved=len(retrieved_entities),
                method_used=RetrievalMethod.EMBEDDING,
                processing_time_ms=processing_time,
            )
            
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return RetrievalResult(
                audio_path=audio_path,
                error=str(e),
                method_used=RetrievalMethod.EMBEDDING,
            )

    def retrieve_with_segments(
        self,
        audio_path: str,
        segment_duration: float = 5.0,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> RetrievalResult:
        """
        Retrieve entities by segmenting long audio.
        
        For long audio files, segment the audio before encoding and 
        aggregate scores across segments.
        
        Args:
            audio_path: Path to input audio file
            segment_duration: Duration of each segment in seconds
            top_k: Override default top_k
            min_score: Override default min_score
            
        Returns:
            RetrievalResult with aggregated entities
        """
        start_time = time.time()
        
        top_k = top_k or self.top_k
        min_score = min_score or self.min_score
        
        # Initialize if needed
        self._init_encoder()
        self._init_faiss_index()
        
        try:
            # Load and segment audio
            waveform, sr = torchaudio.load(audio_path)
            if sr != 16000:
                resampler = torchaudio.transforms.Resample(sr, 16000)
                waveform = resampler(waveform)
                sr = 16000
            
            segment_samples = int(segment_duration * sr)
            total_samples = waveform.shape[1]
            
            all_scores = {}  # entity_name -> max_score
            
            for start in range(0, total_samples, segment_samples):
                end = min(start + segment_samples, total_samples)
                segment = waveform[:, start:end]
                
                # Encode segment
                inputs = self.processor(
                    segment.squeeze().numpy(),
                    sampling_rate=16000,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                
                emb = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
                emb = emb.reshape(1, -1).astype(np.float32)
                
                import faiss
                faiss.normalize_L2(emb)
                
                scores, indices = self.faiss_index.search(emb, top_k)
                
                for score, idx in zip(scores[0], indices[0]):
                    if idx >= 0:
                        name = self.entities[idx].get("name", "")
                        all_scores[name] = max(all_scores.get(name, 0), float(score))
            
            # Sort by score and get top entities
            ranked = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
            
            retrieved_entities = []
            for name, score in ranked:
                if score >= min_score:
                    entity = next(
                        (e for e in self.entities if e.get("name") == name), 
                        {}
                    )
                    retrieved_entities.append(
                        RetrievedEntity(
                            name=name,
                            phonemes=entity.get("phonemes", ""),
                            entity_type=entity.get("type", "UNKNOWN"),
                            similarity_score=score,
                        )
                    )
            
            processing_time = (time.time() - start_time) * 1000
            
            return RetrievalResult(
                audio_path=audio_path,
                retrieved_entities=retrieved_entities,
                num_entities_retrieved=len(retrieved_entities),
                method_used=RetrievalMethod.EMBEDDING,
                processing_time_ms=processing_time,
            )
            
        except Exception as e:
            logger.error(f"Segmented retrieval failed: {e}")
            return RetrievalResult(
                audio_path=audio_path,
                error=str(e),
                method_used=RetrievalMethod.EMBEDDING,
            )

    def save_index(self, index_path: str):
        """Save FAISS index to file."""
        if self.faiss_index is None:
            self._init_faiss_index()
        
        import faiss
        faiss.write_index(self.faiss_index, index_path)
        logger.info(f"FAISS index saved to {index_path}")