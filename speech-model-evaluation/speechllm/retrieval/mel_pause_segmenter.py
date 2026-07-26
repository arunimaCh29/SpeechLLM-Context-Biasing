"""
Audio Segmentation Using Overlapping Windows
"""

import json
import os
import numpy as np
import librosa
from dataclasses import dataclass
from typing import List, Optional, Tuple

from speechllm.logger import get_logger

logger = get_logger(__name__, "mel_pause_segmenter.log")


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
    ):
        self.sr = sr
        self.overlap_window_size = overlap_window_size
        self.overlap_duration = overlap_duration
        self.segment_stats_log = segment_stats_log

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

    def process(self, audio_path: str, y: np.ndarray = None) -> Tuple[List[Segment], dict]:
        if y is None:
            y, _ = librosa.load(audio_path, sr=self.sr)
        total_duration = len(y) / self.sr
        logger.info(f"Audio loaded: {total_duration:.1f}s ({len(y)} samples)")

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
    valid_params = {'sr', 'overlap_window_size', 'overlap_duration', 'segment_stats_log'}
    filtered_cfg = {k: v for k, v in cfg.items() if k in valid_params}
    return OverlappingWindowSegmenter(**filtered_cfg)
