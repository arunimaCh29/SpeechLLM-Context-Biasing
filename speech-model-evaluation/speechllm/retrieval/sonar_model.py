#!/usr/bin/env python3
"""
Single owner of the BR-ASR bias-retrieval model: frozen SONAR encoders + trained heads.

``SonarBiasModel`` bundles, behind one object:

  * **frozen** SONAR encoders -- a lazy per-language *speech* encoder pool and a lazy
    *text* encoder (loaded on first use, reused thereafter), and
  * the two **trainable** ``ProjectionHead`` modules ``speech_proj`` / ``text_proj``.

Every SONAR access in the project goes through this class, so there is exactly one
place that loads encoders and applies heads:

    cache build (train/val)   encode_speech / encode_text
    training                  project_speech / project_text   (on cached vectors)
    test index build          encode_text  -> project_text
    test query                query_audio  (encode_speech -> project_speech -> L2)

Heads are persisted as ``speech_proj.pt`` / ``text_proj.pt`` (see ``ProjectionHead``),
so a directory written by ``save`` is loadable by ``load`` and by the FAISS index
builder / runtime retriever.
"""

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from speechllm.logger import get_logger
from speechllm.retrieval.projection import ProjectionHead

from sonar.inference_pipelines.speech import SpeechToEmbeddingModelPipeline
from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline

logger = get_logger(__name__, "sonar_model.log")

# Language code -> SONAR speech encoder. Canonical home (re-exported by the retriever).
SONAR_SPEECH_ENCODERS = {
    "de": "sonar_speech_encoder_deu",  # German
    "fr": "sonar_speech_encoder_fra",  # French
    "it": "sonar_speech_encoder_ita",  # Italian
    "es": "sonar_speech_encoder_spa",  # Spanish
    "en": "sonar_speech_encoder_eng"
}
DEFAULT_SONAR_ENCODER = "sonar_speech_encoder_deu"

TEXT_ENCODER = "text_sonar_basic_encoder"
TEXT_SOURCE_LANG = "eng_Latn"  # entity names are English
SONAR_DIM = 1024


def get_sonar_speech_encoder(language_code: str) -> str:
    """Return the SONAR speech encoder name for a language code."""
    return SONAR_SPEECH_ENCODERS.get(language_code, DEFAULT_SONAR_ENCODER)


class SonarBiasModel:
    """Frozen SONAR encoders + trained projection heads (the whole bias-retrieval model).

    Encoders are loaded lazily, so a training run that only touches cached vectors
    never instantiates them, and a runtime query never loads the text encoder.
    """

    def __init__(
        self,
        device: str = "cuda",
        speech_proj: Optional[ProjectionHead] = None,
        text_proj: Optional[ProjectionHead] = None,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.speech_proj = speech_proj.to(self.device) if speech_proj is not None else None
        self.text_proj = text_proj.to(self.device) if text_proj is not None else None
        self._speech_pipelines = {}  # encoder name -> SpeechToEmbeddingModelPipeline
        self._text_pipeline: Optional[TextToEmbeddingModelPipeline] = None

    # ----------------------------------------------------------------- frozen encoders
    def _speech_pipeline(self, language_code: str) -> SpeechToEmbeddingModelPipeline:
        name = get_sonar_speech_encoder(language_code)
        if name not in self._speech_pipelines:
            logger.info(f"Loading SONAR speech encoder {name} (lang={language_code})")
            self._speech_pipelines[name] = SpeechToEmbeddingModelPipeline(
                encoder=name, device=self.device
            )
        return self._speech_pipelines[name]

    @torch.no_grad()
    def encode_speech(
        self, audio_paths: List[str], language_code: str, batch_size: int = 32
    ) -> np.ndarray:
        """Frozen SONAR speech embeddings for ``audio_paths`` -> (N, SONAR_DIM) float32."""
        emb = self._speech_pipeline(language_code).predict(audio_paths, batch_size=batch_size)
        if hasattr(emb, "cpu"):
            emb = emb.cpu().numpy()
        return np.asarray(emb, dtype=np.float32).reshape(len(audio_paths), -1)

    @torch.no_grad()
    def encode_text(
        self, names: List[str], source_lang: str = TEXT_SOURCE_LANG, batch_size: int = 64
    ) -> np.ndarray:
        """Frozen SONAR text embeddings for ``names`` -> (N, SONAR_DIM) float32."""
        if self._text_pipeline is None:
            logger.info(f"Loading SONAR text encoder {TEXT_ENCODER}")
            self._text_pipeline = TextToEmbeddingModelPipeline(
                encoder=TEXT_ENCODER, tokenizer=TEXT_ENCODER, device=self.device, dtype=torch.float16
            )
        emb = self._text_pipeline.predict(names, source_lang=source_lang, batch_size=batch_size)
        if hasattr(emb, "cpu"):
            emb = emb.cpu().numpy()
        return np.asarray(emb, dtype=np.float32).reshape(len(names), -1)

    # ------------------------------------------------------------------ trainable heads
    def init_heads(
        self, in_dim: int = SONAR_DIM, hidden: int = 512, out_dim: int = 256,
        num_layers: int = 1, dropout: float = 0.0,
    ):
        """Create fresh ``speech_proj`` / ``text_proj`` heads on ``device`` (for training)."""
        self.speech_proj = ProjectionHead(in_dim, hidden, out_dim, num_layers, dropout).to(self.device)
        self.text_proj = ProjectionHead(in_dim, hidden, out_dim, num_layers, dropout).to(self.device)
        return self.speech_proj, self.text_proj

    def head_parameters(self) -> list:
        """Trainable parameters of both heads (for the optimizer)."""
        return list(self.speech_proj.parameters()) + list(self.text_proj.parameters())

    def train_mode(self) -> None:
        self.speech_proj.train(); self.text_proj.train()

    def eval_mode(self) -> None:
        self.speech_proj.eval(); self.text_proj.eval()

    def _project_np(self, head: Optional[ProjectionHead], emb: np.ndarray, batch_size: int) -> np.ndarray:
        """Apply ``head`` to a numpy matrix in GPU batches; L2-normalize raw vectors if no head."""
        t = torch.from_numpy(np.ascontiguousarray(emb, dtype=np.float32))
        outs = []
        for i in range(0, len(t), batch_size):
            chunk = t[i : i + batch_size].to(self.device)
            out = head(chunk) if head is not None else torch.nn.functional.normalize(chunk, p=2, dim=-1)
            outs.append(out.cpu())
        return torch.cat(outs).numpy().astype(np.float32) if outs else np.empty((0, 0), np.float32)

    @torch.no_grad()
    def project_text_np(self, emb: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        """text_proj over a numpy matrix (raw L2-normalized SONAR if no head) -> (N, out_dim)."""
        return self._project_np(self.text_proj, emb, batch_size)

    @torch.no_grad()
    def project_speech_np(self, emb: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        """speech_proj over a numpy matrix (raw L2-normalized SONAR if no head) -> (N, out_dim)."""
        return self._project_np(self.speech_proj, emb, batch_size)

    @torch.no_grad()
    def query_audio(self, audio_path: str, language_code: str) -> np.ndarray:
        """Full query side: encode an utterance with SONAR + speech head -> L2-normalized (out_dim,).

        The returned vector lives in the contrastive space, so a cosine / inner-product
        search against a text-head index retrieves the bias entities.
        """
        emb = self.encode_speech([audio_path], language_code)  # (1, SONAR_DIM)
        return self.project_speech_np(emb)[0]

    # ------------------------------------------------------------------------- persist
    def save(self, out_dir: str) -> None:
        """Persist both heads as ``speech_proj.pt`` / ``text_proj.pt`` under ``out_dir``."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.speech_proj.save(str(out / "speech_proj.pt"))
        self.text_proj.save(str(out / "text_proj.pt"))
        logger.info(f"Saved heads to {out}")

    @classmethod
    def load(cls, proj_dir: Optional[str], device: str = "cuda") -> "SonarBiasModel":
        """Load a model from a heads dir. Missing heads stay None (raw-SONAR baseline)."""
        model = cls(device=device)
        if not proj_dir:
            logger.warning("No projection dir — model will use raw L2-normalized SONAR vectors")
            return model
        for attr, fname in (("speech_proj", "speech_proj.pt"), ("text_proj", "text_proj.pt")):
            path = Path(proj_dir) / fname
            if path.exists():
                setattr(model, attr, ProjectionHead.load(str(path), map_location=str(model.device)).to(model.device))
                logger.info(f"Loaded {attr} from {path}")
            else:
                logger.warning(f"{fname} not found at {path} — {attr} uses raw SONAR vectors")
        return model
