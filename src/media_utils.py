"""Local media helpers for the viral-video analysis MVP."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


FFMPEG_TIMEOUT_SECONDS = 180
FFPROBE_TIMEOUT_SECONDS = 30


def _float_or_none(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number):
        return None
    return number


def _fraction_or_none(value: Any) -> Optional[float]:
    if not value:
        return None
    text = str(value)
    if "/" not in text:
        return _float_or_none(text)
    numerator, denominator = text.split("/", 1)
    try:
        denominator_value = float(denominator)
        if denominator_value == 0:
            return None
        return float(numerator) / denominator_value
    except ValueError:
        return None


def _run(command: List[str], timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def probe_media_info(video_path: str | Path) -> Dict[str, Any]:
    path = Path(video_path)
    file_size = path.stat().st_size if path.exists() and path.is_file() else None
    base = {
        "status": "partial",
        "duration_seconds": None,
        "width": None,
        "height": None,
        "fps": None,
        "has_audio": None,
        "video_codec": "",
        "audio_codec": "",
        "file_size_bytes": file_size,
    }

    if not path.exists() or not path.is_file():
        return {**base, "status": "failed", "error_reason": "file_not_found"}

    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        command = [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,avg_frame_rate",
            "-of",
            "json",
            str(path),
        ]
        try:
            result = _run(command, FFPROBE_TIMEOUT_SECONDS)
            if result.returncode == 0:
                data = json.loads(result.stdout or "{}")
                streams = data.get("streams", [])
                video_stream = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
                audio_stream = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
                duration = _float_or_none(data.get("format", {}).get("duration"))
                return {
                    **base,
                    "status": "success" if video_stream else "partial",
                    "duration_seconds": duration,
                    "width": video_stream.get("width") if video_stream else None,
                    "height": video_stream.get("height") if video_stream else None,
                    "fps": _fraction_or_none(video_stream.get("avg_frame_rate")) if video_stream else None,
                    "has_audio": audio_stream is not None,
                    "video_codec": str(video_stream.get("codec_name", "")) if video_stream else "",
                    "audio_codec": str(audio_stream.get("codec_name", "")) if audio_stream else "",
                    "file_size_bytes": file_size,
                }
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
            pass

    cv_info = _probe_with_opencv(path, file_size)
    if cv_info:
        return cv_info
    return base


def _probe_with_opencv(path: Path, file_size: Optional[int]) -> Optional[Dict[str, Any]]:
    try:
        import cv2  # type: ignore
    except ImportError:
        return None

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None
        fps = _float_or_none(capture.get(cv2.CAP_PROP_FPS))
        frame_count = _float_or_none(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) or None
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) or None
        duration = frame_count / fps if fps and frame_count else None
        return {
            "status": "partial",
            "duration_seconds": duration,
            "width": width,
            "height": height,
            "fps": fps,
            "has_audio": None,
            "video_codec": "",
            "audio_codec": "",
            "file_size_bytes": file_size,
            "fallback": "opencv",
        }
    finally:
        capture.release()


def sample_frames(
    video_path: str | Path,
    frames_dir: str | Path,
    sample_fps: Optional[float] = None,
    duration_seconds: Optional[float] = None,
    log: Optional[Callable[[str], None]] = None,
    target_frame_count: Optional[int] = 5,
) -> Dict[str, Any]:
    path = Path(video_path)
    output_dir = Path(frames_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for existing in output_dir.glob("frame_*.jpg"):
        existing.unlink()

    if sample_fps is not None and sample_fps <= 0:
        return _frame_failure(output_dir, sample_fps, "sample_fps_must_be_positive")
    if sample_fps is None and (target_frame_count is None or target_frame_count <= 0):
        return _frame_failure(output_dir, sample_fps, "target_frame_count_must_be_positive")
    if not path.exists() or not path.is_file():
        return _frame_failure(output_dir, sample_fps, "video_file_not_found")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        if sample_fps is None:
            result = _sample_even_frames_with_ffmpeg(path, output_dir, int(target_frame_count or 0), duration_seconds, ffmpeg, log)
        else:
            result = _sample_frames_with_ffmpeg(path, output_dir, sample_fps, duration_seconds, ffmpeg, log)
        if result.get("status") == "success":
            return result
        if log:
            log(f"ffmpeg frame sampling failed: {result.get('error_reason', '')}")

    result = _sample_frames_with_opencv(path, output_dir, sample_fps, duration_seconds, target_frame_count)
    if result:
        return result
    return _frame_failure(output_dir, sample_fps, "frame_sampling_dependency_not_available")


def _sample_even_frames_with_ffmpeg(
    path: Path,
    output_dir: Path,
    target_frame_count: int,
    duration_seconds: Optional[float],
    ffmpeg: str,
    log: Optional[Callable[[str], None]],
) -> Dict[str, Any]:
    if duration_seconds is None or duration_seconds <= 0:
        return _frame_failure(output_dir, None, "duration_unavailable_for_even_sampling")

    sample_fps = target_frame_count / duration_seconds
    result = _sample_frames_with_ffmpeg(path, output_dir, sample_fps, duration_seconds, ffmpeg, log)
    result["sample_mode"] = "even_count"
    result["target_frame_count"] = target_frame_count
    result["effective_sample_fps"] = _clean_number(sample_fps)
    result["sample_fps"] = None
    return result


def _sample_frames_with_ffmpeg(
    path: Path,
    output_dir: Path,
    sample_fps: float,
    duration_seconds: Optional[float],
    ffmpeg: str,
    log: Optional[Callable[[str], None]],
) -> Dict[str, Any]:
    temp_pattern = output_dir / "frame_%06d.jpg"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(path),
        "-vf",
        f"fps={sample_fps}",
        "-q:v",
        "2",
        str(temp_pattern),
    ]
    try:
        result = _run(command, FFMPEG_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _frame_failure(output_dir, sample_fps, f"ffmpeg_failed: {exc}")
    if result.returncode != 0:
        return _frame_failure(output_dir, sample_fps, f"ffmpeg_failed: {result.stderr.strip()}")

    frames = _rename_sampled_frames(output_dir, sample_fps, duration_seconds)
    if log:
        log(f"sampled_frames={len(frames)}")
    return {
        "status": "success" if frames else "failed",
        "sample_fps": _clean_number(sample_fps),
        "frame_count": len(frames),
        "frames_dir": str(output_dir.resolve()),
        "frames": frames,
        **({} if frames else {"error_reason": "no_frames_generated"}),
    }


def _sample_frames_with_opencv(
    path: Path,
    output_dir: Path,
    sample_fps: Optional[float],
    duration_seconds: Optional[float],
    target_frame_count: Optional[int],
) -> Optional[Dict[str, Any]]:
    try:
        import cv2  # type: ignore
    except ImportError:
        return None

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return None
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 0
    if sample_fps is None:
        timestamps = _even_frame_timestamps(duration_seconds, int(target_frame_count or 0))
        if not timestamps or not source_fps:
            capture.release()
            return None
        frame_indexes = {max(0, int(round(timestamp * source_fps))) for timestamp in timestamps}
        interval = None
    else:
        frame_indexes = set()
        interval = max(1, int(round(source_fps / sample_fps))) if source_fps else 1
    frames: List[Dict[str, Any]] = []
    frame_index = 0
    sample_index = 1
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            should_sample = frame_index in frame_indexes if sample_fps is None else frame_index % int(interval or 1) == 0
            if should_sample:
                timestamp = frame_index / source_fps if source_fps else (sample_index - 1) / sample_fps
                if duration_seconds is not None and timestamp > duration_seconds + 0.1:
                    break
                target = output_dir / f"frame_{sample_index:06d}_{timestamp:.2f}s.jpg"
                cv2.imwrite(str(target), frame)
                frames.append({"frame_id": f"frame_{sample_index:06d}", "timestamp": round(timestamp, 2), "path": str(target.resolve())})
                sample_index += 1
            frame_index += 1
    finally:
        capture.release()

    return {
        "status": "success" if frames else "failed",
        "sample_mode": "even_count" if sample_fps is None else "fps",
        "sample_fps": _clean_number(sample_fps),
        **({"target_frame_count": target_frame_count} if sample_fps is None else {}),
        "frame_count": len(frames),
        "frames_dir": str(output_dir.resolve()),
        "frames": frames,
        "fallback": "opencv",
        **({} if frames else {"error_reason": "no_frames_generated"}),
    }


def _rename_sampled_frames(
    output_dir: Path,
    sample_fps: float,
    duration_seconds: Optional[float],
) -> List[Dict[str, Any]]:
    frames: List[Dict[str, Any]] = []
    for index, source in enumerate(sorted(output_dir.glob("frame_*.jpg")), start=1):
        timestamp = round((index - 1) / sample_fps, 2)
        if duration_seconds is not None and timestamp > duration_seconds + 0.1:
            source.unlink(missing_ok=True)
            continue
        target = output_dir / f"frame_{index:06d}_{timestamp:.2f}s.jpg"
        if source != target:
            source.replace(target)
        frames.append({"frame_id": f"frame_{index:06d}", "timestamp": timestamp, "path": str(target.resolve())})
    return frames


def _frame_failure(frames_dir: Path, sample_fps: Optional[float], reason: str) -> Dict[str, Any]:
    return {
        "status": "failed",
        "sample_fps": _clean_number(sample_fps),
        "frame_count": 0,
        "frames_dir": str(frames_dir.resolve()),
        "frames": [],
        "error_reason": reason,
    }


def extract_audio(
    video_path: str | Path,
    audio_dir: str | Path,
    has_audio: Optional[bool],
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    output_dir = Path(audio_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_path = output_dir / "audio.wav"
    if audio_path.exists():
        audio_path.unlink()

    if has_audio is False:
        return {"status": "skipped", "reason": "no_audio_track", "audio_path": "", "sample_rate": 16000, "channels": 1}

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return {"status": "failed", "reason": "ffmpeg_not_available", "audio_path": "", "sample_rate": 16000, "channels": 1}

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(audio_path),
    ]
    try:
        result = _run(command, FFMPEG_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "failed", "reason": f"ffmpeg_failed: {exc}", "audio_path": "", "sample_rate": 16000, "channels": 1}

    if result.returncode != 0 or not audio_path.exists() or audio_path.stat().st_size == 0:
        return {
            "status": "failed",
            "reason": f"ffmpeg_failed: {result.stderr.strip()}",
            "audio_path": "",
            "sample_rate": 16000,
            "channels": 1,
        }
    if log:
        log(f"audio_extracted={audio_path}")
    return {"status": "success", "audio_path": str(audio_path.resolve()), "sample_rate": 16000, "channels": 1}


def _clean_number(value: float) -> float | int:
    if value is None:
        return None
    return int(value) if float(value).is_integer() else value


def _even_frame_timestamps(duration_seconds: Optional[float], target_frame_count: int) -> List[float]:
    if duration_seconds is None or duration_seconds <= 0 or target_frame_count <= 0:
        return []
    if target_frame_count == 1:
        return [0.0]
    last_timestamp = max(0.0, duration_seconds - min(0.1, duration_seconds / 20))
    if last_timestamp <= 0:
        return [0.0]
    return [round(index * last_timestamp / (target_frame_count - 1), 3) for index in range(target_frame_count)]
