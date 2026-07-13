"""
Audio Segmentation Using Overlapping Windows
"""

import json
import os
import re
import numpy as np
import librosa
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torchaudio
import uroman
from speechllm.logger import get_logger

logger = get_logger(__name__, "mel_pause_segmenter.log")

# Sample rate expected by the MMS forced-alignment model
_ALIGN_SR = 16000


@dataclass
class Segment:
    start_time: float
    end_time: float
    duration: float
    split_reason: str


class OverlappingWindowSegmenter:
    """Segments audio into overlapping fixed-size windows."""

    def __init__(
        self,
        sr: int = 16000,
        overlap_window_size: float = 5.0,
        overlap_duration: float = 2.0,
        segment_stats_log: Optional[str] = None,
        baseline_forced_alignment: bool = False,
        alignment_device: str = "cuda",
    ):
        self.sr = sr
        self.overlap_window_size = overlap_window_size
        self.overlap_duration = overlap_duration
        self.segment_stats_log = segment_stats_log
        self.baseline_forced_alignment = baseline_forced_alignment
        self.alignment_device = alignment_device
        # Lazily initialized MMS forced-alignment components (see _ensure_aligner).
        self._align_model = None
        self._align_tokenizer = None
        self._align_aligner = None
        self._uroman = None
        self._UROMAN_LCODE = {"de": "deu", "fr": "fra", "it": "ita", "es": "spa", "en": "eng"}

    def _overlapping_window_segments(self, start: float, end: float) -> List[Segment]:
        # Sliding window with overlap; absorbs tiny trailing pieces into the last window
        segments = []
        hop = self.overlap_window_size - self.overlap_duration
        current = start
        while current < end:
            window_end = min(current + self.overlap_window_size, end)
            if end - window_end < self.overlap_duration:
                window_end = end
            segments.append(Segment(current, window_end, window_end - current, 'overlap_window'))
            if window_end >= end:
                break
            current += hop
        return segments

   
    

    def _ensure_aligner(self) -> None:
        """Lazily load the MMS forced-alignment model and the uroman romanizer."""
        if self._align_model is not None:
            return  

        device = self.alignment_device if torch.cuda.is_available() else "cpu"
        self.alignment_device = device
        bundle = torchaudio.pipelines.MMS_FA
        self._align_model = bundle.get_model().to(device).eval()
        self._align_tokenizer = bundle.get_tokenizer()
        self._align_aligner = bundle.get_aligner()
        self._uroman = uroman.Uroman()
        logger.info(f"Loaded MMS_FA forced aligner on {device}")

    def _romanize_words(self, text: str, language_code: Optional[str]) -> List[str]:
        """Romanize text with uroman, then reduce each token to the MMS
        alignment dictionary (lowercase, characters in [a-z']). Empty tokens
        (e.g. standalone digits/punctuation) are dropped."""
        lcode = self._UROMAN_LCODE.get((language_code or "").lower())
        romanized = self._uroman.romanize_string(text, lcode=lcode)
        words = []
        for token in romanized.split():
            cleaned = re.sub(r"[^a-z']", "", token.lower())
            if cleaned:
                words.append(cleaned)
        return words

    @staticmethod
    def _find_subsequence(words: List[str], entity_words: List[str]) -> Optional[Tuple[int, int]]:
        """Return (start_idx, end_idx) inclusive of the first contiguous match of
        entity_words within words, or None if not found."""
        if not entity_words:
            return None
        n, m = len(words), len(entity_words)
        for i in range(n - m + 1):
            if words[i:i + m] == entity_words:
                return i, i + m - 1
        return None

    def _locate_entity(self, words: List[str], entity_words: List[str]) -> Optional[Tuple[int, int]]:
        """Locate the entity's token span in the normalized transcript. Tries an
        exact token-subsequence match first, then falls back to a boundary-free
        substring match on the concatenated tokens so entities fused into compounds
        (e.g. 'pml' in 'pmlgenmutationen') or split differently ('t cell' vs 'tcell')
        still resolve to a span."""
        if not entity_words:
            return None
        match = self._find_subsequence(words, entity_words)
        if match is not None:
            return match
        joined = ""
        char_word = []
        for i, w in enumerate(words):
            joined += w
            char_word.extend([i] * len(w))
        needle = "".join(entity_words)
        pos = joined.find(needle)
        if pos < 0:
            return None
        return char_word[pos], char_word[pos + len(needle) - 1]

    def _oracle_entity_segment(
        self,
        y: np.ndarray,
        transcript: str,
        entity: str,
        total_duration: float,
        language_code: Optional[str],
    ) -> Optional[Segment]:
        """Forced-align the ground-truth transcript, locate the entity, and
        return a single window (length overlap_window_size) centered on the
        entity span. Returns None on any failure so the caller can fall back."""

        self._ensure_aligner()

        norm_words = self._romanize_words(transcript, language_code)
        entity_words = self._romanize_words(entity, language_code)
        match = self._locate_entity(norm_words, entity_words)
        if match is None:
            logger.warning(
                f"Baseline: entity '{entity}' not found in normalized transcript; "
                "falling back to overlapping windows"
            )
            return None

        # Forced alignment over the full transcript at 16 kHz mono.
        if self.sr != _ALIGN_SR:
            y = librosa.resample(y, orig_sr=self.sr, target_sr=_ALIGN_SR)
        waveform = torch.from_numpy(np.ascontiguousarray(y)).float().unsqueeze(0)
        with torch.inference_mode():
            emission, _ = self._align_model(waveform.to(self.alignment_device))
            token_spans = self._align_aligner(emission[0], self._align_tokenizer(norm_words))

        num_frames = emission.size(1)
        ratio = waveform.size(1) / num_frames / _ALIGN_SR  # frames -> seconds

        start_idx, end_idx = match
        entity_start = token_spans[start_idx][0].start * ratio
        entity_end = token_spans[end_idx][-1].end * ratio

        # Center a fixed-length window on the entity, shifting inward at the edges.
        win = self.overlap_window_size
        center = (entity_start + entity_end) / 2.0
        win_start = center - win / 2.0
        win_start = max(0.0, min(win_start, max(0.0, total_duration - win)))
        win_end = min(win_start + win, total_duration)

        logger.info(
            f" Baseline: entity '{entity}' aligned to "
            f"{entity_start:.2f}s-{entity_end:.2f}s -> window {win_start:.2f}s-{win_end:.2f}s"
        )
        return Segment(win_start, win_end, win_end - win_start, 'oracle_entity_window')

    def process(
        self,
        audio_path: str,
        y: np.ndarray = None,
        transcript: Optional[str] = None,
        entity: Optional[str] = None,
        language_code: Optional[str] = None,
    ) -> Tuple[List[Segment], dict]:
        if y is None:
            y, _ = librosa.load(audio_path, sr=self.sr)
        total_duration = len(y) / self.sr
        logger.info(f"Audio loaded: {total_duration:.1f}s ({len(y)} samples)")

        segments = None
        if self.baseline_forced_alignment and transcript and entity:
            try:
                oracle_seg = self._oracle_entity_segment(
                    y, transcript, entity, total_duration, language_code
                )
            except Exception as e:
                logger.warning(f"Oracle baseline forced alignment failed: {e}; falling back to overlapping windows")
                oracle_seg = None
            if oracle_seg is not None:
                segments = [oracle_seg]
        elif self.baseline_forced_alignment:
            logger.warning(
                "baseline_forced_alignment is enabled but transcript/entity were not provided; "
                "falling back to overlapping windows"
            )

        if segments is None:
            segments = self._overlapping_window_segments(0.0, total_duration)
            logger.info(f"Created {len(segments)} overlapping window segments")
        for i, seg in enumerate(segments):
            logger.debug(f"  [{i:02d}] {seg.start_time:7.2f}s - {seg.end_time:7.2f}s | duration: {seg.duration:5.1f}s")

        self._log_segment_stats(audio_path, total_duration, segments)

        return segments, {'y': y, 'total_duration': total_duration}

    def _log_segment_stats(self, audio_path: str, total_duration: float, segments: List[Segment]) -> None:
        durations = [s.duration for s in segments]
        record = {
            "audio_path": audio_path,
            "total_duration_s": round(total_duration, 3),
            "num_segments": len(segments),
            "segments_per_minute": round(len(segments) / (total_duration / 60), 3) if total_duration > 0 else 0,
            "avg_segment_duration_s": round(float(np.mean(durations)), 3) if durations else 0,
            "min_segment_duration_s": round(float(np.min(durations)), 3) if durations else 0,
            "max_segment_duration_s": round(float(np.max(durations)), 3) if durations else 0,
            "std_segment_duration_s": round(float(np.std(durations)), 3) if durations else 0,
            "segments": [
                {
                    "index": i,
                    "start_s": round(s.start_time, 3),
                    "end_s": round(s.end_time, 3),
                    "duration_s": round(s.duration, 3),
                }
                for i, s in enumerate(segments)
            ],
        }

        if not self.segment_stats_log:
            return
        os.makedirs(os.path.dirname(self.segment_stats_log), exist_ok=True)
        with open(self.segment_stats_log, "a") as f:
            f.write(json.dumps(record) + "\n")


def create_segmenter_from_config(config: dict) -> OverlappingWindowSegmenter:
    cfg = config.get('retrieval', {}).get('mel_pause_segmenter', {})
    valid_params = {'sr', 'overlap_window_size', 'overlap_duration', 'segment_stats_log',
                    'baseline_forced_alignment', 'alignment_device'}
    filtered_cfg = {k: v for k, v in cfg.items() if k in valid_params}
    return OverlappingWindowSegmenter(**filtered_cfg)
