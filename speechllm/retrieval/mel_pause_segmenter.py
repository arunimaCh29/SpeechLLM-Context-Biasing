"""
Audio Segmentation Using Mel Spectrogram Pause Detection + Overlapping Windows

1. Compute mel spectrogram → energy per frame
2. Detect pauses (low-energy regions) via adaptive thresholding
3. Segment at pauses respecting min/max duration constraints
4. Fall back to overlapping windows for segments without good pauses
"""

import json
import os
import numpy as np
import librosa
from dataclasses import dataclass
from typing import List, Tuple

from scipy.ndimage import gaussian_filter1d, median_filter

from speechllm.logger import get_logger

logger = get_logger(__name__, "mel_pause_segmenter.log")

SEGMENT_STATS_LOG = os.path.join(os.path.dirname(__file__), "..", "..", "evaluation_results", "segment_stats.jsonl")


@dataclass
class Segment:
    start_time: float
    end_time: float
    duration: float
    split_reason: str  # 'pause', 'overlap_window', or 'end_of_audio'


class MelPauseSegmenter:
    """Signal processing based audio segmenter using mel spectrogram energy."""

    def __init__(
        self,
        sr: int = 16000,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 128,
        energy_threshold_percentile: float = 20,
        min_pause_duration: float = 0.3,
        energy_smoothing_sigma: float = 5,
        min_segment_duration: float = 5.0,
        max_segment_duration: float = 30.0,
        overlap_window_size: float = 20.0,
        overlap_duration: float = 5.0,
        pause_freq_low: int = 0,
        pause_freq_high: int = 40,
    ):
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.energy_threshold_percentile = energy_threshold_percentile
        self.min_pause_duration = min_pause_duration
        self.energy_smoothing_sigma = energy_smoothing_sigma
        self.min_segment_duration = min_segment_duration
        self.max_segment_duration = max_segment_duration
        self.overlap_window_size = overlap_window_size
        self.overlap_duration = overlap_duration
        self.pause_freq_low = pause_freq_low
        self.pause_freq_high = pause_freq_high

    def compute_frame_energy(self, mel_spec_db: np.ndarray) -> np.ndarray:
        # Extract speech-relevant frequency bands
        speech_band = mel_spec_db[self.pause_freq_low:self.pause_freq_high, :]
        # Shift to positive range (mel_spec_db has negative values), then average across mel bands
        frame_energy = np.mean(speech_band - speech_band.min(), axis=0)
        # Smooth to reduce noise
        return gaussian_filter1d(frame_energy, sigma=self.energy_smoothing_sigma)

    def detect_pauses(self, frame_energy: np.ndarray) -> List[dict]:
        # Adaptive threshold based on global energy distribution
        threshold = np.percentile(frame_energy, self.energy_threshold_percentile)
        # Local adaptive threshold: 40% of local median
        local_threshold = median_filter(frame_energy, size=101) * 0.4
        # Frame is "silent" if below both global and local threshold
        # Sentinel False at end ensures any trailing pause region is closed
        is_silent = np.append((frame_energy < threshold) & (frame_energy < local_threshold), False)

        min_pause_frames = int(self.min_pause_duration * self.sr / self.hop_length)
        max_pause_frames = int(2.0 * self.sr / self.hop_length)
        mean_energy = np.mean(frame_energy)
        frames_to_sec = self.hop_length / self.sr
        pauses, in_pause, pause_start = [], False, 0

        # Find contiguous silent regions
        for i, silent in enumerate(is_silent):
            if silent and not in_pause:
                pause_start, in_pause = i, True
            elif not silent and in_pause:
                length = i - pause_start
                if length >= min_pause_frames:
                    mid = (pause_start + i) // 2
                    # Pause quality: longer pauses and deeper energy drops score higher
                    length_score = min(length / max_pause_frames, 1.0)
                    depth_score = float(np.clip(
                        1.0 - np.mean(frame_energy[pause_start:i]) / (mean_energy + 1e-8), 0, 1
                    ))
                    pauses.append({
                        'start_frame': pause_start,
                        'end_frame': i,
                        'length_frames': length,
                        'midpoint_frame': mid,
                        'start_time': pause_start * frames_to_sec,
                        'end_time': i * frames_to_sec,
                        'midpoint_time': mid * frames_to_sec,
                        'duration': length * frames_to_sec,
                        'quality_score': 0.5 * length_score + 0.5 * depth_score,
                    })
                in_pause = False

        return pauses

    def segment_at_pauses(self, pauses: List[dict], total_duration: float) -> List[Segment]:
        if not pauses:
            return self._overlapping_window_segments(0.0, total_duration)

        pauses_sorted = sorted(pauses, key=lambda p: p['midpoint_time'])
        segments = []
        current_start = 0.0

        while current_start < total_duration - 0.1:
            # Find candidate pauses within [min_duration, max_duration] from current position
            candidates = [
                p for p in pauses_sorted
                if current_start + self.min_segment_duration <= p['midpoint_time'] <= current_start + self.max_segment_duration
            ]

            if candidates:
                # Split at the highest-quality pause
                split_time = max(candidates, key=lambda p: p['quality_score'])['midpoint_time']
                segments.append(Segment(current_start, split_time, split_time - current_start, 'pause'))
                current_start = split_time
            else:
                remaining = total_duration - current_start
                if remaining <= self.max_segment_duration:
                    # Remaining audio fits in one segment
                    segments.append(Segment(current_start, total_duration, remaining, 'end_of_audio'))
                    break
                # No pause in range — fall back to overlapping windows until next pause or end
                future_pauses = [p for p in pauses_sorted if p['midpoint_time'] > current_start + self.max_segment_duration]
                overlap_end = current_start + self.max_segment_duration if future_pauses else total_duration
                segments.extend(self._overlapping_window_segments(current_start, overlap_end))
                current_start = segments[-1].end_time

        return segments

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
        # Load audio (skipped if pre-loaded waveform at self.sr is provided)
        if y is None:
            y, _ = librosa.load(audio_path, sr=self.sr)
        total_duration = len(y) / self.sr
        logger.info(f"Audio loaded: {total_duration:.1f}s ({len(y)} samples)")

        # Compute mel spectrogram → per-frame energy
        mel_spec_db = librosa.power_to_db(
            librosa.feature.melspectrogram(
                y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length, n_mels=self.n_mels
            ),
            ref=np.max,
        )
        frame_energy = self.compute_frame_energy(mel_spec_db)

        pauses = self.detect_pauses(frame_energy)
        logger.info(f"Detected {len(pauses)} pauses")
        for p in pauses:
            logger.debug(f"  Pause at {p['start_time']:.2f}s - {p['end_time']:.2f}s (duration: {p['duration']:.2f}s, quality: {p['quality_score']:.3f})")

        segments = self.segment_at_pauses(pauses, total_duration)
        logger.info(f"Created {len(segments)} segments")
        for i, seg in enumerate(segments):
            logger.debug(f"  [{i:02d}] {seg.start_time:7.2f}s - {seg.end_time:7.2f}s | duration: {seg.duration:5.1f}s | reason: {seg.split_reason}")

        self._log_segment_stats(audio_path, total_duration, segments)

        return segments, {
            'y': y,
            'mel_spec_db': mel_spec_db,
            'frame_energy': frame_energy,
            'pauses': pauses,
            'total_duration': total_duration,
        }

    def _log_segment_stats(self, audio_path: str, total_duration: float, segments: List[Segment]) -> None:
        durations = [s.duration for s in segments]
        reason_counts = {}
        for s in segments:
            reason_counts[s.split_reason] = reason_counts.get(s.split_reason, 0) + 1

        record = {
            "audio_path": audio_path,
            "total_duration_s": round(total_duration, 3),
            "num_segments": len(segments),
            "segments_per_minute": round(len(segments) / (total_duration / 60), 3) if total_duration > 0 else 0,
            "avg_segment_duration_s": round(float(np.mean(durations)), 3) if durations else 0,
            "min_segment_duration_s": round(float(np.min(durations)), 3) if durations else 0,
            "max_segment_duration_s": round(float(np.max(durations)), 3) if durations else 0,
            "std_segment_duration_s": round(float(np.std(durations)), 3) if durations else 0,
            "split_reason_counts": reason_counts,
            "segments": [
                {
                    "index": i,
                    "start_s": round(s.start_time, 3),
                    "end_s": round(s.end_time, 3),
                    "duration_s": round(s.duration, 3),
                    "split_reason": s.split_reason,
                }
                for i, s in enumerate(segments)
            ],
        }

        os.makedirs(os.path.dirname(SEGMENT_STATS_LOG), exist_ok=True)
        with open(SEGMENT_STATS_LOG, "a") as f:
            f.write(json.dumps(record) + "\n")


def create_segmenter_from_config(config: dict) -> MelPauseSegmenter:
    cfg = config.get('retrieval', {}).get('mel_pause_segmenter', {})
    return MelPauseSegmenter(**cfg)
