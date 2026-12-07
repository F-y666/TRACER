from __future__ import annotations

from dataclasses import dataclass

from .core_indexed_frame import ParsedFrame
from .core_payload import DecodedPayloadResult


@dataclass
class AssemblyResult:
    ordered_frames: list[ParsedFrame | None]
    recovered_chunks: list[str]
    valid_frame_count: int
    duplicate_count: int
    missing_count: int
    chain_ok: bool


@dataclass
class DetectionScore:
    score: float
    frame_score: float
    chain_score: float
    ecc_score: float
    valid_frame_ratio: float
    is_watermarked: bool
    threshold: float


class MultiFrameDetector:
    def assemble_frames(
        self,
        parsed_frames: list[ParsedFrame],
        expected_frame_count: int,
        frame_data_bits: int,
    ) -> AssemblyResult:
        ordered_frames: list[ParsedFrame | None] = [None] * max(0, int(expected_frame_count))
        duplicate_count = 0
        for frame in parsed_frames:
            if frame.frame_index is None or not bool(frame.frame_ok):
                continue
            idx = int(frame.frame_index)
            if idx < 0 or idx >= len(ordered_frames):
                continue
            prev = ordered_frames[idx]
            if prev is None:
                ordered_frames[idx] = frame
                continue
            duplicate_count += 1
            if float(frame.quality_score) > float(prev.quality_score):
                ordered_frames[idx] = frame

        valid_frame_count = sum(1 for frame in ordered_frames if frame is not None and frame.frame_ok)
        missing_count = sum(1 for frame in ordered_frames if frame is None)
        chain_ok = bool(valid_frame_count > 0 and duplicate_count == 0)
        recovered_chunks = [
            frame.data_bits if frame is not None and frame.data_bits is not None else ""
            for frame in ordered_frames
        ]
        return AssemblyResult(
            ordered_frames=ordered_frames,
            recovered_chunks=recovered_chunks,
            valid_frame_count=int(valid_frame_count),
            duplicate_count=int(duplicate_count),
            missing_count=int(missing_count),
            chain_ok=bool(chain_ok),
        )

    def score_attempt(
        self,
        parsed_frames: list[ParsedFrame],
        assembly: AssemblyResult,
        decoded: DecodedPayloadResult,
        threshold: float,
    ) -> DetectionScore:
        frame_count = max(1, len(assembly.ordered_frames))
        del parsed_frames
        del decoded

        valid_frame_ratio = float(assembly.valid_frame_count / float(frame_count))
        frame_score = float(valid_frame_ratio)
        chain_score = 1.0 if (assembly.duplicate_count == 0 and assembly.missing_count == 0) else float(valid_frame_ratio)
        ecc_score = 0.0
        score = (0.7 * frame_score) + (0.3 * chain_score)
        return DetectionScore(
            score=float(score),
            frame_score=float(frame_score),
            chain_score=float(chain_score),
            ecc_score=float(ecc_score),
            valid_frame_ratio=float(valid_frame_ratio),
            is_watermarked=bool(score >= float(threshold)),
            threshold=float(threshold),
        )
