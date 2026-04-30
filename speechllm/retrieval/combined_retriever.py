"""
Combined Retriever: Approach A + D

Combines Approach A (embedding similarity) and Approach D (phoneme matching).
Uses score fusion to rank entities for maximum accuracy.
"""

import time
from typing import Optional

from speechllm.logger import get_logger
from speechllm.retrieval.phonetic_embedding_retriever import PhoneticEmbeddingRetriever
from speechllm.retrieval.hybrid_retriever import HybridEntityRetriever
from speechllm.schema.schemas import RetrievedEntity, RetrievalMethod, RetrievalResult

logger = get_logger(__name__, "retrieval.log")


class CombinedEntityRetriever:
    """
    Combines Approach A (embedding similarity) and Approach D (phoneme matching).
    
    Uses weighted score fusion to rank entities, providing maximum accuracy
    by leveraging both acoustic embedding matching and phoneme sequence matching.
    """

    def __init__(
        self,
        entity_file: str,
        reference_audio_dir: str,
        faiss_index_path: Optional[str] = None,
        audio_encoder_model: str = "facebook/wav2vec2-base",
        phoneme_model: str = "facebook/wav2vec2-lv-60-espeak-cv-ft",
        device: str = "cuda",
        top_k: int = 30,
        min_score: float = 0.3,
        embedding_weight: float = 0.6,
        phoneme_weight: float = 0.4,
        use_segments: bool = True,
        segment_duration: float = 5.0,
    ):
        """
        Initialize the combined entity retriever.
        
        Args:
            entity_file: Path to JSON file containing entity bias list
            reference_audio_dir: Directory containing reference audio for entities
            faiss_index_path: Optional path to pre-built FAISS index
            audio_encoder_model: Wav2Vec2 model for embedding approach
            phoneme_model: Phoneme recognition model
            device: Device for inference
            top_k: Maximum entities to retrieve
            min_score: Minimum similarity threshold
            embedding_weight: Weight for embedding approach in fusion
            phoneme_weight: Weight for phoneme approach in fusion
            use_segments: Whether to segment long audio
            segment_duration: Duration of each segment in seconds
        """
        self.entity_file = entity_file
        self.reference_audio_dir = reference_audio_dir
        self.faiss_index_path = faiss_index_path
        self.audio_encoder_model = audio_encoder_model
        self.phoneme_model = phoneme_model
        self.device = device
        self.top_k = top_k
        self.min_score = min_score
        self.embedding_weight = embedding_weight
        self.phoneme_weight = phoneme_weight
        self.use_segments = use_segments
        self.segment_duration = segment_duration
        
        # Initialize both retrievers
        self.embedding_retriever = PhoneticEmbeddingRetriever(
            entity_file=entity_file,
            reference_audio_dir=reference_audio_dir,
            faiss_index_path=faiss_index_path,
            audio_encoder_model=audio_encoder_model,
            device=device,
            top_k=top_k * 2,  # Get more candidates for fusion
            min_score=min_score,
        )
        
        self.phoneme_retriever = HybridEntityRetriever(
            entity_file=entity_file,
            phoneme_model=phoneme_model,
            device=device,
            top_k=top_k * 2,  # Get more candidates for fusion
            min_score=min_score,
            use_segments=use_segments,
            segment_duration=segment_duration,
        )
        
        logger.info(
            f"Initialized CombinedEntityRetriever with embedding_weight={embedding_weight}, "
            f"phoneme_weight={phoneme_weight}"
        )

    def retrieve(
        self,
        audio_path: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> RetrievalResult:
        """
        Retrieve using both approaches and fuse scores.
        
        Args:
            audio_path: Path to input audio file
            top_k: Override default top_k
            min_score: Override default min_score
            
        Returns:
            RetrievalResult with fused entity scores
        """
        start_time = time.time()
        
        top_k = top_k or self.top_k
        min_score = min_score or self.min_score
        
        try:
            # Get results from both approaches
            if self.use_segments:
                embedding_result = self.embedding_retriever.retrieve_with_segments(
                    audio_path, 
                    segment_duration=self.segment_duration,
                )
            else:
                embedding_result = self.embedding_retriever.retrieve(audio_path)
            
            phoneme_result = self.phoneme_retriever.retrieve(
                audio_path,
                use_segments=self.use_segments,
                segment_duration=self.segment_duration,
            )
            
            # Check for errors
            if embedding_result.error and phoneme_result.error:
                return RetrievalResult(
                    audio_path=audio_path,
                    error=f"Both retrievers failed: embedding={embedding_result.error}, "
                          f"phoneme={phoneme_result.error}",
                    method_used=RetrievalMethod.COMBINED,
                )
            
            # Build score dictionaries
            emb_scores = {e.name: e.similarity_score for e in embedding_result.retrieved_entities}
            phon_scores = {e.name: e.similarity_score for e in phoneme_result.retrieved_entities}
            
            # Normalize scores to [0, 1] range
            all_scores = list(emb_scores.values()) + list(phon_scores.values())
            if all_scores:
                max_score = max(all_scores)
                min_score_norm = min(all_scores)
                score_range = max_score - min_score_norm if max_score > min_score_norm else 1.0
                
                emb_scores = {k: v / score_range for k, v in emb_scores.items()}
                phon_scores = {k: v / score_range for k, v in phon_scores.items()}
            
            # Fuse scores (weighted combination)
            all_names = set(emb_scores.keys()) | set(phon_scores.keys())
            fused = []
            
            for name in all_names:
                emb_score = emb_scores.get(name, 0.0)
                phon_score = phon_scores.get(name, 0.0)
                combined_score = (
                    self.embedding_weight * emb_score + 
                    self.phoneme_weight * phon_score
                )
                
                # Find entity details from either result
                entity = None
                for e in embedding_result.retrieved_entities + phoneme_result.retrieved_entities:
                    if e.name == name:
                        entity = e
                        break
                
                if entity and combined_score >= min_score:
                    fused.append(
                        RetrievedEntity(
                            name=name,
                            phonemes=entity.phonemes,
                            entity_type=entity.entity_type,
                            similarity_score=combined_score,
                            embedding_score=emb_scores.get(name, 0.0),
                            phoneme_score=phon_scores.get(name, 0.0),
                        )
                    )
            
            # Sort by combined score and return top_k
            fused.sort(key=lambda x: x.similarity_score, reverse=True)
            retrieved_entities = fused[:top_k]
            
            processing_time = (time.time() - start_time) * 1000
            
            return RetrievalResult(
                audio_path=audio_path,
                retrieved_entities=retrieved_entities,
                num_entities_retrieved=len(retrieved_entities),
                method_used=RetrievalMethod.COMBINED,
                processing_time_ms=processing_time,
            )
            
        except Exception as e:
            logger.error(f"Combined retrieval failed: {e}")
            return RetrievalResult(
                audio_path=audio_path,
                error=str(e),
                method_used=RetrievalMethod.COMBINED,
            )

    def format_for_prompt(self, entities: list[RetrievedEntity]) -> str:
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