"""Rule-based analysis stages for the viral-video MVP."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    from ocr_runtime.ai import AIDecisionError, PaddleOCRButtonFinder, paddle_ocr_runtime_available
except Exception:  # noqa: BLE001
    AIDecisionError = RuntimeError  # type: ignore[assignment]
    PaddleOCRButtonFinder = None  # type: ignore[assignment]

    def paddle_ocr_runtime_available(paddle_config: Optional[Dict[str, Any]] = None) -> bool:  # type: ignore[no-redef]
        del paddle_config
        return False


EMOTIONAL_WORDS = {
    "wow",
    "omg",
    "ugh",
    "crazy",
    "amazing",
    "shocking",
    "free",
    "discount",
    "must",
    "best",
    "!",
    "？",
    "?",
    "震惊",
    "居然",
    "必看",
    "免费",
    "降价",
    "爆",
    "超",
    "为什么",
    "怎么",
}

DEFAULT_OCR_MAX_FRAMES = 30


def build_storyboard_script(shot_segmentation: Dict[str, Any], media_info: Dict[str, Any]) -> Dict[str, Any]:
    shots = []
    source_shots = shot_segmentation.get("shots", [])
    for index, shot in enumerate(source_shots, start=1):
        start = _float(shot.get("start_time"))
        end = _float(shot.get("end_time"))
        duration = _float(shot.get("duration")) or max(0.0, end - start)
        narrative_function = _timeline_function(start, _float(media_info.get("duration_seconds")))
        shots.append(
            {
                "shot_id": str(shot.get("shot_id") or f"Shot_{index:02d}"),
                "start_time": start,
                "end_time": end,
                "duration": round(duration, 2),
                "keyframe_path": str(shot.get("keyframe_path", "")),
                "shot_type": _shot_type(index, len(source_shots)),
                "scene_type": "unknown_scene",
                "visual_description": f"该镜头为视频第 {start:.1f}-{end:.1f} 秒片段，关键帧已保存，可用于后续视觉识别。",
                "action_description": "MVP规则分析暂未识别具体动作，需接入视觉模型后补充。",
                "subtitle_text": "",
                "voiceover_text": "",
                "narrative_function": narrative_function,
                "commercial_function": _commercial_function(narrative_function),
                "product_visible": False,
                "confidence": _float(shot.get("confidence")),
            }
        )
    return {"status": "success" if shots else "partial", "shots": shots}


def analyze_hook(item: Dict[str, Any], shot_segmentation: Dict[str, Any]) -> Dict[str, Any]:
    title = str(item.get("video_meta", {}).get("title", "") or "")
    title_lower = title.lower()
    first_shots = [shot for shot in shot_segmentation.get("shots", []) if _float(shot.get("start_time")) < 3]
    evidence: List[str] = []

    if any(word in title_lower or word in title for word in EMOTIONAL_WORDS):
        hook_type = "emotional_hook"
        strength = 7
        evidence.append("title_contains_emotional_or_question_word")
    elif len(first_shots) > 1 or any(_float(shot.get("confidence")) >= 0.7 for shot in first_shots):
        hook_type = "visual_hook"
        strength = 6
        evidence.append("first_3_seconds_has_visual_change")
    elif title:
        hook_type = "text_hook"
        strength = 4
        evidence.append("title_available")
    else:
        hook_type = "unknown_hook"
        strength = 2
        evidence.append("insufficient_hook_signal")

    return {
        "status": "success",
        "hook_start": 0,
        "hook_end": 3,
        "hook_type": hook_type,
        "hook_description": "基于标题和前3秒镜头变化的MVP规则识别。",
        "hook_strength": strength,
        "evidence": evidence,
    }


def analyze_product_exposure(item: Dict[str, Any], shot_segmentation: Dict[str, Any], media_info: Dict[str, Any]) -> Dict[str, Any]:
    product_name = str(item.get("product", {}).get("product_name", "") or "").strip()
    if not product_name:
        return {
            "status": "partial",
            "reason": "missing_product_name",
            "product_name": "",
            "first_appear_time": None,
            "total_exposure_time": None,
            "display_methods": [],
            "timeline": [],
        }

    duration = _float(media_info.get("duration_seconds"))
    shots = shot_segmentation.get("shots", [])
    candidates = [shot for shot in shots if _float(shot.get("start_time")) >= max(0.0, duration * 0.25)]
    if not candidates:
        candidates = shots[-2:] if shots else []
    timeline = [
        {
            "start_time": _float(shot.get("start_time")),
            "end_time": _float(shot.get("end_time")),
            "shot_id": shot.get("shot_id", ""),
            "evidence": "product_name_present_in_metadata",
        }
        for shot in candidates
    ]
    total = sum(max(0.0, item["end_time"] - item["start_time"]) for item in timeline)
    first = timeline[0]["start_time"] if timeline else None
    return {
        "status": "success",
        "product_name": product_name,
        "first_appear_time": first,
        "total_exposure_time": round(total, 2) if timeline else None,
        "display_methods": ["possible_visual_display"],
        "timeline": timeline,
    }


def subtitle_ocr_placeholder(language: str = "auto") -> Dict[str, Any]:
    if importlib.util.find_spec("easyocr") is None and importlib.util.find_spec("paddleocr") is None:
        return {"status": "skipped", "reason": "ocr_dependency_not_available", "language": language, "segments": []}
    return {"status": "skipped", "reason": "ocr_execution_not_enabled_in_mvp", "language": language, "segments": []}


def run_subtitle_ocr(
    frame_sampling: Dict[str, Any],
    analysis_config: Optional[Dict[str, Any]] = None,
    language: str = "auto",
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    config = analysis_config or {}
    if config.get("ocr_enabled") is False:
        return {"status": "skipped", "reason": "ocr_disabled", "language": language, "provider": "", "segments": []}
    if frame_sampling.get("status") != "success":
        return {
            "status": "skipped",
            "reason": frame_sampling.get("error_reason") or "frame_sampling_unavailable",
            "language": language,
            "provider": "",
            "segments": [],
        }

    frames = [frame for frame in frame_sampling.get("frames", []) if isinstance(frame, dict)]
    if not frames:
        return {"status": "skipped", "reason": "no_frames_for_ocr", "language": language, "provider": "", "segments": []}

    ocr_config = _ocr_config(config)
    provider = str(ocr_config.get("provider", "paddle_ocr") or "paddle_ocr").lower()
    if provider not in {"paddle_ocr", "paddle", "paddleocr", "paddle_vision"}:
        return {
            "status": "skipped",
            "reason": f"unsupported_ocr_provider:{provider}",
            "language": language,
            "provider": provider,
            "segments": [],
        }

    paddle_config = _paddle_config(ocr_config)
    if PaddleOCRButtonFinder is None:
        return {"status": "skipped", "reason": "ocr_runtime_import_failed", "language": language, "provider": provider, "segments": []}
    if not paddle_ocr_runtime_available(paddle_config):
        return {"status": "skipped", "reason": "ocr_dependency_not_available", "language": language, "provider": provider, "segments": []}

    selected_frames = _select_ocr_frames(frames, _int(ocr_config.get("max_frames"), DEFAULT_OCR_MAX_FRAMES))
    if log:
        log(f"subtitle_ocr_start provider={provider} frames={len(selected_frames)}")

    try:
        finder = PaddleOCRButtonFinder({"recognition": {"provider": "paddle_ocr", "paddle": paddle_config}})
    except Exception as exc:  # noqa: BLE001
        reason = f"ocr_runtime_initialization_failed: {exc}"
        if log:
            log(reason)
        return {"status": "skipped", "reason": reason, "language": language, "provider": provider, "segments": []}

    segments: List[Dict[str, Any]] = []
    errors: List[str] = []
    for frame in selected_frames:
        frame_path = Path(str(frame.get("path", "")))
        if not frame_path.exists():
            errors.append(f"{frame.get('frame_id', '')}:frame_file_not_found")
            continue
        try:
            candidates = finder._detect_candidates(frame_path)  # type: ignore[attr-defined]  # noqa: SLF001
        except Exception as exc:  # noqa: BLE001
            message = f"{frame.get('frame_id', '')}:ocr_failed:{exc}"
            errors.append(message)
            if log:
                log(message)
            continue

        texts = [_candidate_to_ocr_text(candidate) for candidate in candidates]
        texts = [text for text in texts if text["text"]]
        if not texts:
            continue
        segments.append(
            {
                "segment_id": f"ocr_{len(segments) + 1:04d}",
                "frame_id": str(frame.get("frame_id", "")),
                "timestamp": _float(frame.get("timestamp")),
                "frame_path": str(frame_path.resolve()),
                "text": "\n".join(text["text"] for text in texts),
                "texts": texts,
                "confidence": _average([text["confidence"] for text in texts]),
            }
        )

    status = "success"
    reason = ""
    if errors:
        status = "partial"
        reason = "ocr_frame_errors"
    if not segments and not errors:
        reason = "no_text_detected"
    if log:
        log(f"subtitle_ocr_end status={status} segments={len(segments)} errors={len(errors)}")

    return {
        "status": status,
        "reason": reason,
        "language": language,
        "provider": provider,
        "processed_frame_count": len(selected_frames),
        "segment_count": len(segments),
        "text_count": sum(len(segment.get("texts", [])) for segment in segments),
        "combined_text": _combined_ocr_text(segments),
        "segments": segments,
        "errors": errors,
    }


def run_voice_asr(
    audio_extraction: Dict[str, Any],
    language: str = "auto",
    analysis_config: Optional[Dict[str, Any]] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    config = analysis_config or {}
    if config.get("asr_enabled") is False:
        return {"status": "skipped", "reason": "asr_disabled", "language": language, "provider": "", "segments": [], "combined_text": ""}
    if audio_extraction.get("status") == "skipped":
        return {"status": "skipped", "reason": audio_extraction.get("reason", "no_audio_track"), "language": language, "provider": "", "segments": [], "combined_text": ""}
    if audio_extraction.get("status") != "success":
        return {"status": "skipped", "reason": audio_extraction.get("reason", "audio_extraction_unavailable"), "language": language, "provider": "", "segments": [], "combined_text": ""}

    audio_path = str(audio_extraction.get("audio_path", "") or "")
    if not audio_path or not Path(audio_path).is_file():
        return {"status": "skipped", "reason": "audio_file_not_found", "language": language, "provider": "", "segments": [], "combined_text": ""}

    asr_config = _asr_config(config)
    provider = str(asr_config.get("provider", "faster_whisper") or "faster_whisper").lower()
    if provider not in {"faster_whisper", "faster-whisper"}:
        return {"status": "skipped", "reason": f"unsupported_asr_provider:{provider}", "language": language, "provider": provider, "segments": [], "combined_text": ""}
    if importlib.util.find_spec("faster_whisper") is None:
        return {"status": "skipped", "reason": "asr_dependency_not_available", "language": language, "provider": provider, "segments": [], "combined_text": ""}

    if log:
        log(f"voice_asr_start provider={provider} model={asr_config.get('model', 'tiny')}")
    try:
        result = _transcribe_with_faster_whisper(Path(audio_path), asr_config, language)
    except Exception as exc:  # noqa: BLE001
        reason = f"asr_execution_failed: {exc}"
        if log:
            log(reason)
        return {"status": "skipped", "reason": reason, "language": language, "provider": provider, "segments": [], "combined_text": ""}

    if log:
        log(f"voice_asr_end status={result.get('status')} segments={result.get('segment_count', 0)}")
    return result


def voice_asr_placeholder(audio_extraction: Dict[str, Any], language: str = "auto") -> Dict[str, Any]:
    return run_voice_asr(audio_extraction, language)


def _asr_config(config: Dict[str, Any]) -> Dict[str, Any]:
    raw = config.get("voice_asr") or config.get("asr") or {}
    return dict(raw) if isinstance(raw, dict) else {}


def _transcribe_with_faster_whisper(audio_path: Path, asr_config: Dict[str, Any], language: str) -> Dict[str, Any]:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from faster_whisper import WhisperModel  # type: ignore

    model_name = str(asr_config.get("model", "tiny") or "tiny")
    device = str(asr_config.get("device", "cpu") or "cpu")
    compute_type = str(asr_config.get("compute_type", "int8") or "int8")
    cpu_threads = _int(asr_config.get("cpu_threads"), 0)
    model_kwargs: Dict[str, Any] = {"device": device, "compute_type": compute_type}
    if cpu_threads > 0:
        model_kwargs["cpu_threads"] = cpu_threads

    model = WhisperModel(model_name, **model_kwargs)
    transcribe_kwargs: Dict[str, Any] = {
        "beam_size": _int(asr_config.get("beam_size"), 5),
        "vad_filter": bool(asr_config.get("vad_filter", True)),
    }
    if language and language != "auto":
        transcribe_kwargs["language"] = language

    raw_segments, info = model.transcribe(str(audio_path), **transcribe_kwargs)
    segments = []
    for index, segment in enumerate(raw_segments, start=1):
        text = str(getattr(segment, "text", "") or "").strip()
        if not text:
            continue
        segments.append(
            {
                "segment_id": f"asr_{index:04d}",
                "start_time": round(_float(getattr(segment, "start", 0.0)), 2),
                "end_time": round(_float(getattr(segment, "end", 0.0)), 2),
                "text": text,
                "confidence": _asr_segment_confidence(segment),
            }
        )

    detected_language = str(getattr(info, "language", "") or language or "auto")
    language_probability = _float(getattr(info, "language_probability", 0.0))
    status = "success" if segments else "skipped"
    reason = "" if segments else "no_speech_detected"
    return {
        "status": status,
        "reason": reason,
        "provider": "faster_whisper",
        "model": model_name,
        "language": detected_language,
        "language_probability": round(language_probability, 4),
        "segment_count": len(segments),
        "combined_text": _combined_asr_text(segments),
        "segments": segments,
    }


def _asr_segment_confidence(segment: Any) -> float:
    avg_logprob = _float(getattr(segment, "avg_logprob", 0.0))
    no_speech_prob = _float(getattr(segment, "no_speech_prob", 0.0))
    confidence = max(0.0, min(1.0, (avg_logprob + 1.0) * (1.0 - no_speech_prob)))
    return round(confidence, 4)


def _combined_asr_text(segments: List[Dict[str, Any]]) -> str:
    return " ".join(str(segment.get("text", "")).strip() for segment in segments if str(segment.get("text", "")).strip())


def build_viral_structure(media_info: Dict[str, Any]) -> Dict[str, Any]:
    duration = _float(media_info.get("duration_seconds"))
    segments = [
        (0, 3, "hook", "开头吸引注意"),
        (3, 8, "product_intro / context_setup", "引入产品或使用场景"),
        (8, 15, "demo / selling_point", "展示使用过程或核心卖点"),
        (15, 20, "proof", "补充效果、背书或反应"),
        (20, duration, "cta / ending", "收口、行动引导或结尾"),
    ]
    timeline = []
    for start, end, function, description in segments:
        if duration and start >= duration:
            continue
        actual_end = min(end, duration) if duration else end
        if actual_end <= start:
            continue
        timeline.append({"time_range": f"{start:g}-{actual_end:g}s", "function": function, "description": description})
    return {"status": "success", "structure_type": "auto_timeline_structure", "timeline": timeline}


def build_template_candidate(viral_structure: Dict[str, Any], item: Dict[str, Any]) -> Dict[str, Any]:
    structure = viral_structure.get("timeline", [])
    category = str(item.get("creator", {}).get("category", "") or "")
    score = min(10, 5 + len(structure))
    return {
        "status": "success",
        "template_name": "自动识别模板",
        "template_type": "hook_product_demo_proof_cta",
        "suitable_categories": [category] if category else [],
        "replication_score": score,
        "structure": structure,
    }


def _timeline_function(start: float, duration: float) -> str:
    if start < 3:
        return "hook"
    if start < 8:
        return "context_setup"
    if start < 15:
        return "demo_or_selling_point"
    if start < 20:
        return "proof"
    if duration and start >= max(0, duration - 5):
        return "ending"
    return "development"


def _commercial_function(narrative_function: str) -> str:
    mapping = {
        "hook": "attention_capture",
        "context_setup": "need_or_scene_setup",
        "demo_or_selling_point": "product_demo",
        "proof": "trust_building",
        "ending": "cta_or_close",
    }
    return mapping.get(narrative_function, "content_development")


def _shot_type(index: int, total: int) -> str:
    if index == 1:
        return "opening"
    if index == total:
        return "ending"
    return "middle"


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _average(values: List[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)


def _ocr_config(config: Dict[str, Any]) -> Dict[str, Any]:
    raw = config.get("subtitle_ocr") or config.get("ocr") or {}
    if not isinstance(raw, dict):
        return {}
    if isinstance(raw.get("recognition"), dict):
        return dict(raw["recognition"])
    return dict(raw)


def _paddle_config(ocr_config: Dict[str, Any]) -> Dict[str, Any]:
    raw = ocr_config.get("paddle") or {}
    paddle_config = dict(raw) if isinstance(raw, dict) else {}
    for key in ("min_confidence", "use_angle_cls", "model_source", "external_python", "python_path", "max_side_len"):
        if key in ocr_config and key not in paddle_config:
            paddle_config[key] = ocr_config[key]
    return paddle_config


def _select_ocr_frames(frames: List[Dict[str, Any]], max_frames: int) -> List[Dict[str, Any]]:
    if max_frames <= 0 or len(frames) <= max_frames:
        return frames
    if max_frames == 1:
        return [frames[0]]
    indexes = sorted({round(index * (len(frames) - 1) / (max_frames - 1)) for index in range(max_frames)})
    return [frames[index] for index in indexes]


def _candidate_to_ocr_text(candidate: Any) -> Dict[str, Any]:
    return {
        "text": str(getattr(candidate, "text", "") or "").strip(),
        "confidence": round(_float(getattr(candidate, "confidence", 0.0)), 4),
        "bbox": {
            "left": int(_float(getattr(candidate, "left", 0))),
            "top": int(_float(getattr(candidate, "top", 0))),
            "right": int(_float(getattr(candidate, "right", 0))),
            "bottom": int(_float(getattr(candidate, "bottom", 0))),
        },
    }


def _combined_ocr_text(segments: List[Dict[str, Any]]) -> str:
    seen = set()
    lines: List[str] = []
    for segment in segments:
        for text in segment.get("texts", []):
            value = " ".join(str(text.get("text", "")).split())
            if value and value not in seen:
                seen.add(value)
                lines.append(value)
    return "\n".join(lines)
