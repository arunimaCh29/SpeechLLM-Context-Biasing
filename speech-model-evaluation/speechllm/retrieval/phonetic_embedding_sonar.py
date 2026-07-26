"""
Bias-retrieval retriever (BR-ASR style) on SONAR + FAISS.

Single text bias index: keys = ``text_proj(SONAR_text(entity name))`` (built by
``build_sonar_index.py``). The query is the utterance audio encoded with the SONAR
speech encoder and projected by ``speech_proj`` — both heads share the contrastive
space, so a plain inner-product / cosine search retrieves the bias words.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

import faiss

from speechllm.config.config_loader import load_config
from speechllm.logger import get_logger
from speechllm.retrieval.sonar_model import (  # re-exported for backward compatibility
    DEFAULT_SONAR_ENCODER,
    SONAR_SPEECH_ENCODERS,
    SonarBiasModel,
    get_sonar_speech_encoder,
)
from speechllm.schema.schemas import RetrievedEntity, RetrievalMethod, RetrievalResult

logger = get_logger(__name__, "phonetic_sonar.log")


class PhoneticEmbeddingRetriever:
    """Retrieves bias entities for an utterance via SONAR speech embedding + trained head.

    1. Encode the full utterance with SONAR speech encoder (one vector, no segmentation).
    2. Project with ``speech_proj`` to the bias space, L2-normalize.
    3. Search the text bias FAISS index and return top-k entities.
    """

    def __init__(
        self,
        faiss_index_path: Optional[str] = None,
        config_path: Optional[str] = None,
        device: str = "cuda",
        top_k: Optional[int] = None,
        min_score: float = 0.3,
        projection_dir: Optional[str] = None,
        nprobe: int = 16,
    ):
        self.config_path = config_path
        self.device = device if torch.cuda.is_available() else "cpu"
        self.min_score = min_score
        self.nprobe = nprobe

        # Load config for settings
        self.config = load_config(config_path) if config_path else None
        retrieval_cfg = self.config.retrieval if self.config else {}
        sonar_cfg = retrieval_cfg.get("sonar", {}) if self.config else {}

        # Index path (param wins, else config default).
        self.index_output_path = sonar_cfg.get("index_output_path", "data/generated/sonar_faiss_index.bin")
        self.faiss_index_path = faiss_index_path or self.index_output_path

        # top_k (param wins, else config final_k / top_k).
        self.top_k = top_k or retrieval_cfg.get("top_k", sonar_cfg.get("final_k", 30))

        # Projection dir (param wins, else config).
        self.projection_dir = projection_dir or retrieval_cfg.get("projection_dir")

        # Frozen SONAR speech encoder + trained speech head, behind one model. The encoder
        # is loaded lazily on the first query; a missing head falls back to raw SONAR.
        self.model = SonarBiasModel.load(self.projection_dir, device=self.device)
        self.faiss_index = None

        # Entities sidecar produced by build_sonar_index.py.
        self.entities = self._load_entities_from_index()
        self._entity_lookup = {e["name"]: e for e in self.entities}

        logger.info(
            f"Initialized PhoneticEmbeddingRetriever (text index, "
            f"{len(self.entities)} entities, head={'yes' if self.model.speech_proj else 'no'})"
        )

    def _load_entities_from_index(self) -> List[Dict]:
        """Load the ``*_entities.json`` sidecar written next to the FAISS index."""
        entities_path = None
        if self.faiss_index_path:
            entities_path = self.faiss_index_path.replace(".bin", "_entities.json")
        if not entities_path or not Path(entities_path).exists():
            entities_path = self.index_output_path.replace(".bin", "_entities.json")

        if entities_path and Path(entities_path).exists():
            logger.info(f"Loading entities from: {entities_path}")
            with open(entities_path, "r", encoding="utf-8") as f:
                return json.load(f)

        logger.warning("No entities found - index may not be built yet")
        return []

    def _ensure_faiss_index(self):
        """Load the FAISS index once, and set nprobe for IVF indexes."""
        if self.faiss_index is not None:
            return
        if self.faiss_index_path and Path(self.faiss_index_path).exists():
            logger.info(f"Loading FAISS index from {self.faiss_index_path}")
            self.faiss_index = faiss.read_index(self.faiss_index_path)
            if hasattr(self.faiss_index, "nprobe"):
                self.faiss_index.nprobe = self.nprobe
            return
        logger.warning("Index not initialized or loaded")

    def retrieve(self, audio_path: str, language_code: str = "en") -> RetrievalResult:
        """Encode the full utterance once (SONAR speech + speech head) and return top-k entities."""
        start_time = time.time()
        method = RetrievalMethod.EMBEDDING
        try:
            self._ensure_faiss_index()
            if self.faiss_index is None:
                raise RuntimeError(f"FAISS index not available at {self.faiss_index_path}")

            # query_audio: SONAR speech encode -> speech_proj -> L2-normalized (raw if no head).
            q = self.model.query_audio(audio_path, language_code).reshape(1, -1).astype("float32")
            faiss.normalize_L2(q)  # already unit-norm; defensive (cosine == inner product)

            scores, indices = self.faiss_index.search(q, self.top_k)

            retrieved: List[RetrievedEntity] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx == -1 or idx >= len(self.entities):
                    continue
                ent = self.entities[idx]
                retrieved.append(
                    RetrievedEntity(
                        name=ent.get("name", ""),
                        phonemes=ent.get("phonemes", ""),
                        entity_type=ent.get("type", "UNKNOWN"),
                        similarity_score=float(score),
                    )
                )

            return RetrievalResult(
                audio_path=audio_path,
                retrieved_entities=retrieved,
                num_entities_retrieved=len(retrieved),
                method_used=method,
                processing_time_ms=(time.time() - start_time) * 1000,
            )

        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return RetrievalResult(audio_path=audio_path, error=str(e), method_used=method)

    def save_index(self, index_path: Optional[str] = None):
        """Save the loaded FAISS index to file."""
        self._ensure_faiss_index()
        if self.faiss_index is None:
            logger.warning("No index to save")
            return
        save_path = index_path or self.index_output_path
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.faiss_index, save_path)
        logger.info(f"FAISS index saved to {save_path}")
