"""Frame-difference shot segmentation for the local MVP."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_MIN_SHOT_DURATION = 1.5
DEFAULT_MAX_SHOT_DURATION = 8.0
DEFAULT_DIFF_THRESHOLD = 0.28
FALLBACK_CHUNK_SECONDS = 4.0


def segment_shots(
    frames: List[Dict[str, Any]],
    media_info: Dict[str, Any],
    min_shot_duration: float = DEFAULT_MIN_SHOT_DURATION,
    max_shot_duration: float = DEFAULT_MAX_SHOT_DURATION,
    diff_threshold: float = DEFAULT_DIFF_THRESHOLD,
) -> Dict[str, Any]:
    duration = _duration_from_media_or_frames(media_info, frames)
    if duration <= 0:
        return {"status": "partial", "method": "frame_difference", "shot_count": 0, "shots": [], "reason": "missing_duration"}

    diffs = _frame_differences(frames)
    if not diffs:
        shots = fallback_shots(duration, frames, reason="no_frame_differences")
        return {"status": "success", "method": "frame_difference", "shot_count": len(shots), "shots": shots, "fallback_reason": "no_frame_differences"}

    boundaries = [0.0]
    boundary_confidence: Dict[float, float] = {}
    current_start = 0.0
    for diff in diffs:
        timestamp = float(diff["timestamp"])
        elapsed = timestamp - current_start
        if elapsed >= max_shot_duration:
            boundaries.append(timestamp)
            boundary_confidence[timestamp] = 0.5
            current_start = timestamp
        elif diff["score"] >= diff_threshold and elapsed >= min_shot_duration:
            boundaries.append(timestamp)
            boundary_confidence[timestamp] = min(0.95, 0.45 + diff["score"])
            current_start = timestamp

    if len(boundaries) == 1:
        shots = fallback_shots(duration, frames, reason="no_clear_cut")
        return {"status": "success", "method": "frame_difference", "shot_count": len(shots), "shots": shots, "fallback_reason": "no_clear_cut"}

    if boundaries[-1] < duration:
        boundaries.append(duration)

    shots = []
    for index in range(len(boundaries) - 1):
        start = round(boundaries[index], 2)
        end = round(min(boundaries[index + 1], duration), 2)
        if end <= start:
            continue
        confidence = boundary_confidence.get(start, 0.72 if index else 0.65)
        shots.append(_shot(index + 1, start, end, nearest_frame_path(frames, start), confidence))

    return {"status": "success", "method": "frame_difference", "shot_count": len(shots), "shots": shots}


def fallback_shots(duration: float, frames: Optional[List[Dict[str, Any]]] = None, reason: str = "timeline_fallback") -> List[Dict[str, Any]]:
    frames = frames or []
    if duration <= 0:
        return []
    boundaries = [0.0]
    current = 0.0
    while current < duration:
        current = min(duration, current + FALLBACK_CHUNK_SECONDS)
        if duration - current < DEFAULT_MIN_SHOT_DURATION and current != duration:
            current = duration
        boundaries.append(round(current, 2))
    shots = []
    for index in range(len(boundaries) - 1):
        start = round(boundaries[index], 2)
        end = round(boundaries[index + 1], 2)
        if end <= start:
            continue
        shots.append(_shot(index + 1, start, end, nearest_frame_path(frames, start), 0.38, reason))
    return shots


def nearest_frame_path(frames: List[Dict[str, Any]], timestamp: float) -> str:
    if not frames:
        return ""
    nearest = min(frames, key=lambda frame: abs(_float(frame.get("timestamp")) - timestamp))
    return str(nearest.get("path", ""))


def _frame_differences(frames: List[Dict[str, Any]]) -> List[Dict[str, float]]:
    if len(frames) < 2:
        return []
    try:
        import cv2  # type: ignore
    except ImportError:
        return []

    previous = _load_frame(cv2, frames[0].get("path"))
    if previous is None:
        return []

    diffs: List[Dict[str, float]] = []
    for frame in frames[1:]:
        current = _load_frame(cv2, frame.get("path"))
        if current is None:
            continue
        diff = cv2.absdiff(previous, current)
        score = float(diff.mean() / 255.0)
        diffs.append({"timestamp": _float(frame.get("timestamp")), "score": score})
        previous = current
    return diffs


def _load_frame(cv2: Any, path_value: Any) -> Any:
    if not path_value:
        return None
    path = Path(str(path_value))
    if not path.exists():
        return None
    image = cv2.imread(str(path))
    if image is None:
        return None
    image = cv2.resize(image, (96, 96))
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _duration_from_media_or_frames(media_info: Dict[str, Any], frames: List[Dict[str, Any]]) -> float:
    duration = _float(media_info.get("duration_seconds"))
    if duration > 0:
        return duration
    if frames:
        return max(_float(frame.get("timestamp")) for frame in frames) + 1.0
    return 0.0


def _shot(index: int, start: float, end: float, keyframe_path: str, confidence: float, reason: str = "") -> Dict[str, Any]:
    data = {
        "shot_id": f"Shot_{index:02d}",
        "start_time": start,
        "end_time": end,
        "duration": round(end - start, 2),
        "keyframe_path": keyframe_path,
        "confidence": round(confidence, 2),
    }
    if reason:
        data["fallback_reason"] = reason
    return data


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
