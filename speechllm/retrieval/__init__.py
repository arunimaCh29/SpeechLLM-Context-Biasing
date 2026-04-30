"""
SpeechLLM Entity Retrieval Module

This module provides tools for retrieving relevant named entities from a bias list
to improve ASR transcription accuracy with SpeechLLM.

Two approaches are implemented:
- Approach A: Phonetic Embedding Similarity (using FAISS + wav2vec2)
- Approach D: Hybrid Phoneme Sequence Matching (phoneme recognition + string matching)
"""

from speechllm.retrieval.phonetic_embedding_retriever import PhoneticEmbeddingRetriever
from speechllm.retrieval.hybrid_retriever import HybridEntityRetriever
from speechllm.retrieval.combined_retriever import CombinedEntityRetriever


__all__ = [
    "PhoneticEmbeddingRetriever",
    "HybridEntityRetriever",
    "CombinedEntityRetriever",
    "HybridBiasedTranscriber",
]