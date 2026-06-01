"""Local viral-video analysis MVP runner."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from gemini_video_analyzer import DEFAULT_GEMINI_MODEL, DEFAULT_MAX_FRAMES as DEFAULT_GEMINI_MAX_FRAMES, analyze_video_with_gemini
from media_utils import extract_audio, probe_media_info, sample_frames
from shot_segmenter import segment_shots
from video_analyzer import (
    analyze_hook,
    analyze_product_exposure,
    build_storyboard_script,
    build_template_candidate,
    build_viral_structure,
    run_voice_asr,
)


DEFAULT_TARGET_FRAME_COUNT = 5
DIRECTOR_BOARD_SCHEMA_VERSION = "director_board_mvp_v1"
REQUIRED_RESULT_KEYS = [
    "analysis_task_id",
    "source_video",
    "analysis_meta",
    "creative_summary",
    "product_profile",
    "audience_profile",
    "viral_structure",
    "storyboard_script",
    "visual_style_profile",
    "character_profile",
    "scene_profile",
    "copywriting_profile",
    "template_candidate",
    "risks_and_warnings",
    "confidence",
]


class TaskLogger:
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.log_path.open("a", encoding="utf-8")

    def log(self, message: str) -> None:
        self._handle.write(f"{iso_now()} {message}\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "TaskLogger":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run local viral-video analysis from an input manifest.")
    parser.add_argument("--manifest", default="downloads/analysis_input_manifest.json", help="Path to analysis_input_manifest.json")
    parser.add_argument("--output", default="analysis", help="Output analysis directory")
    parser.add_argument("--limit", type=int, default=None, help="Only process first N ready items")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing analysis task directories")
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=None,
        help=f"Override frame sampling FPS. By default, sample {DEFAULT_TARGET_FRAME_COUNT} evenly spaced frames per video.",
    )
    parser.add_argument("--target-frames", type=int, default=DEFAULT_TARGET_FRAME_COUNT, help=f"Evenly spaced frames per video when --sample-fps is not set (default: {DEFAULT_TARGET_FRAME_COUNT})")
    parser.add_argument("--enable-gemini", action="store_true", help="Run optional Gemini video analysis with the full video, sampled frames, metadata, and local analysis context")
    parser.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL, help=f"Gemini model for --enable-gemini (default: {DEFAULT_GEMINI_MODEL})")
    parser.add_argument("--gemini-max-frames", type=int, default=DEFAULT_GEMINI_MAX_FRAMES, help=f"Max sampled frames sent to Gemini (default: {DEFAULT_GEMINI_MAX_FRAMES})")
    parser.add_argument("--asr-model", default="tiny", help="faster-whisper model for voice ASR when enabled by manifest config (default: tiny)")
    parser.add_argument("--asr-device", default="cpu", help="faster-whisper device (default: cpu)")
    parser.add_argument("--asr-compute-type", default="int8", help="faster-whisper compute type (default: int8)")
    parser.add_argument("--dry-run", action="store_true", help="Print selected tasks without writing outputs")
    return parser


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def load_manifest(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("manifest root must be an object")
    if not isinstance(data.get("items", []), list):
        raise ValueError("manifest.items must be a list")
    return data


def ready_items(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [item for item in manifest.get("items", []) if isinstance(item, dict) and item.get("status", {}).get("input_status") == "ready"]


def run_batch(args: argparse.Namespace) -> Dict[str, Any]:
    manifest_path = Path(args.manifest)
    output_dir = Path(args.output)
    manifest = load_manifest(manifest_path)
    items = ready_items(manifest)
    selected = items[: args.limit] if args.limit is not None else items

    print("Viral Analysis Runner")
    print(f"Manifest: {args.manifest}")
    print(f"Total ready items: {len(items)}")

    summary = {"total": len(selected), "completed": 0, "partial": 0, "failed": 0, "skipped": 0}
    results: List[Dict[str, Any]] = []

    if args.dry_run:
        for item in selected:
            print(f"[DRY-RUN] {item.get('analysis_task_id', '')}")
        summary["skipped"] = len(selected)
        batch = _batch_summary(args, summary, results, dry_run=True)
        print_summary(summary)
        return batch

    output_dir.mkdir(parents=True, exist_ok=True)
    for item in selected:
        task_id = str(item.get("analysis_task_id") or item.get("video_id") or "analysis_task_unknown")
        task_dir = output_dir / task_id
        if task_dir.exists() and not args.overwrite and (task_dir / "analysis_result.json").exists():
            print(f"[SKIP] {task_id} existing_result")
            summary["skipped"] += 1
            results.append({"analysis_task_id": task_id, "status": "skipped", "reason": "existing_result"})
            continue
        if task_dir.exists() and args.overwrite:
            _safe_rmtree(task_dir, output_dir)

        print(f"[START] {task_id}")
        target_frames = getattr(args, "target_frames", DEFAULT_TARGET_FRAME_COUNT)
        result = process_item(
            item,
            manifest_path,
            output_dir,
            args.sample_fps,
            target_frames,
            getattr(args, "enable_gemini", False),
            getattr(args, "gemini_model", DEFAULT_GEMINI_MODEL),
            getattr(args, "gemini_max_frames", DEFAULT_GEMINI_MAX_FRAMES),
            getattr(args, "asr_model", "tiny"),
            getattr(args, "asr_device", "cpu"),
            getattr(args, "asr_compute_type", "int8"),
        )
        status_info = result_status_info(result)
        status = status_info["status"]
        shot_count = len(result.get("storyboard_script", {}).get("shots", []))
        frame_count = result.get("analysis_meta", {}).get("pipeline", {}).get("frame_sampling", {}).get("frame_count", 0)
        if status == "completed":
            summary["completed"] += 1
            print(f"[DONE] {task_id} shots={shot_count} frames={frame_count}")
        elif status == "partial":
            summary["partial"] += 1
            print(f"[DONE] {task_id} partial shots={shot_count} frames={frame_count}")
        else:
            summary["failed"] += 1
            print(f"[FAILED] {task_id} {status_info.get('error_reason', '')}")
        results.append({"analysis_task_id": task_id, "status": status, "analysis_result_path": str((output_dir / task_id / "analysis_result.json").resolve())})

    batch = _batch_summary(args, summary, results, dry_run=False)
    write_json(output_dir / "batch_analysis_summary.json", batch)
    print_summary(summary)
    return batch


def process_item(
    item: Dict[str, Any],
    manifest_path: Path,
    output_dir: Path,
    sample_fps: Optional[float],
    target_frames: int = DEFAULT_TARGET_FRAME_COUNT,
    enable_gemini: bool = False,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    gemini_max_frames: int = DEFAULT_GEMINI_MAX_FRAMES,
    asr_model: str = "tiny",
    asr_device: str = "cpu",
    asr_compute_type: str = "int8",
) -> Dict[str, Any]:
    task_id = str(item.get("analysis_task_id") or item.get("video_id") or "analysis_task_unknown")
    video_id = str(item.get("video_id", ""))
    task_dir = output_dir / task_id
    frames_dir = task_dir / "frames"
    audio_dir = task_dir / "audio"
    logs_dir = task_dir / "logs"
    for directory in (frames_dir, audio_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    paths = {
        "task_dir": str(task_dir.resolve()),
        "frames_dir": str(frames_dir.resolve()),
        "audio_dir": str(audio_dir.resolve()),
        "logs_dir": str(logs_dir.resolve()),
        "analysis_result_path": str((task_dir / "analysis_result.json").resolve()),
    }
    task_record = build_analysis_task(item, manifest_path, paths, "partial", "started", 0, "")
    write_json(task_dir / "analysis_task.json", task_record)

    with TaskLogger(logs_dir / "runner.log") as logger:
        try:
            logger.log(f"task_start id={task_id}")
            result = analyze_ready_item(
                item,
                manifest_path,
                frames_dir,
                audio_dir,
                logger,
                sample_fps,
                target_frames,
                enable_gemini,
                gemini_model,
                gemini_max_frames,
                asr_model,
                asr_device,
                asr_compute_type,
            )
            write_json(task_dir / "analysis_result.json", result)
            status_info = result_status_info(result)
            status = status_info["status"]
            task_record = build_analysis_task(item, manifest_path, paths, status, "completed", 100, status_info.get("error_reason", ""))
            write_json(task_dir / "analysis_task.json", task_record)
            logger.log(f"task_end status={status}")
            return result
        except Exception as exc:
            logger.log(f"task_failed error={exc}")
            result = failed_result(item, str(exc))
            write_json(task_dir / "analysis_result.json", result)
            task_record = build_analysis_task(item, manifest_path, paths, "failed", "failed", 100, str(exc))
            write_json(task_dir / "analysis_task.json", task_record)
            return result


def analyze_ready_item(
    item: Dict[str, Any],
    manifest_path: Path,
    frames_dir: Path,
    audio_dir: Path,
    logger: TaskLogger,
    sample_fps: Optional[float],
    target_frames: int,
    enable_gemini: bool = False,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    gemini_max_frames: int = DEFAULT_GEMINI_MAX_FRAMES,
    asr_model: str = "tiny",
    asr_device: str = "cpu",
    asr_compute_type: str = "int8",
) -> Dict[str, Any]:
    video_path = Path(str(item.get("media", {}).get("local_video_path", "")))
    if not video_path.exists() or not video_path.is_file():
        return failed_result(item, "file_not_found")

    media_info = probe_media_info(video_path)
    logger.log(f"media_info_status={media_info.get('status')}")
    frame_sampling = sample_frames(video_path, frames_dir, sample_fps, _float_or_none(media_info.get("duration_seconds")), logger.log, target_frames)
    audio_extraction = extract_audio(video_path, audio_dir, media_info.get("has_audio"), logger.log)
    shot_segmentation = segment_shots(frame_sampling.get("frames", []), media_info)
    storyboard_script = build_storyboard_script(shot_segmentation, media_info)
    hook_analysis = analyze_hook(item, shot_segmentation)
    product_exposure = analyze_product_exposure(item, shot_segmentation, media_info)
    analysis_config = item.get("analysis_config", {})
    if not isinstance(analysis_config, dict):
        analysis_config = {}
    analysis_config = with_asr_runtime_config(analysis_config, asr_model, asr_device, asr_compute_type)
    language = analysis_config.get("language", "auto")
    subtitle_ocr = subtitle_ocr_disabled(language)
    voice_asr = run_voice_asr(audio_extraction, language, analysis_config, logger.log)
    logger.log(
        "subtitle_ocr_status="
        f"{subtitle_ocr.get('status')} reason={subtitle_ocr.get('reason', '')} "
        f"segments={subtitle_ocr.get('segment_count', len(subtitle_ocr.get('segments', [])))}"
    )
    logger.log(f"voice_asr_status={voice_asr.get('status')} reason={voice_asr.get('reason', '')}")
    viral_structure = build_viral_structure(media_info)
    template_candidate = build_template_candidate(viral_structure, item)
    local_analysis = build_gemini_local_analysis_context(
        media_info=media_info,
        frame_sampling=frame_sampling,
        audio_extraction=audio_extraction,
        subtitle_ocr=subtitle_ocr,
        voice_asr=voice_asr,
        shot_segmentation=shot_segmentation,
        storyboard_script=storyboard_script,
        hook_analysis=hook_analysis,
        product_exposure=product_exposure,
        viral_structure=viral_structure,
        template_candidate=template_candidate,
    )
    gemini_analysis = run_optional_gemini_analysis(
        enabled=enable_gemini,
        item=item,
        manifest_path=manifest_path,
        video_path=video_path,
        task_dir=frames_dir.parent,
        frame_sampling=frame_sampling,
        media_info=media_info,
        subtitle_ocr=subtitle_ocr,
        local_analysis=local_analysis,
        model=gemini_model,
        max_frames=gemini_max_frames,
        log=logger.log,
    )
    final_status = determine_final_status(
        item=item,
        media_info=media_info,
        frame_sampling=frame_sampling,
        shot_segmentation=shot_segmentation,
        audio_extraction=audio_extraction,
        subtitle_ocr=subtitle_ocr,
        voice_asr=voice_asr,
        gemini_analysis=gemini_analysis,
        storyboard_script=storyboard_script,
    )

    return build_director_board_result(
        item=item,
        manifest_path=manifest_path,
        video_path=video_path,
        media_info=media_info,
        frame_sampling=frame_sampling,
        audio_extraction=audio_extraction,
        subtitle_ocr=subtitle_ocr,
        voice_asr=voice_asr,
        gemini_analysis=gemini_analysis,
        shot_segmentation=shot_segmentation,
        storyboard_script=storyboard_script,
        hook_analysis=hook_analysis,
        product_exposure=product_exposure,
        viral_structure=viral_structure,
        template_candidate=template_candidate,
        final_status=final_status,
    )


def determine_final_status(
    item: Dict[str, Any],
    media_info: Dict[str, Any],
    frame_sampling: Dict[str, Any],
    shot_segmentation: Dict[str, Any],
    audio_extraction: Dict[str, Any],
    subtitle_ocr: Dict[str, Any],
    voice_asr: Dict[str, Any],
    gemini_analysis: Dict[str, Any],
    storyboard_script: Dict[str, Any],
) -> Dict[str, Any]:
    warnings = []
    for name, data in (
        ("media_info", media_info),
        ("frame_sampling", frame_sampling),
        ("audio_extraction", audio_extraction),
        ("subtitle_ocr", subtitle_ocr),
        ("voice_asr", voice_asr),
    ):
        status = data.get("status")
        if name == "subtitle_ocr" and data.get("reason") == "ocr_disabled_by_design":
            continue
        if status in {"failed", "partial", "skipped"}:
            reason = data.get("error_reason") or data.get("reason") or status
            warnings.append(f"{name}: {reason}")

    if media_info.get("status") == "failed":
        return {"status": "failed", "error_reason": media_info.get("error_reason", "media_info_failed"), "warnings": warnings}
    if shot_segmentation.get("shot_count", 0) == 0:
        return {"status": "failed", "error_reason": "shot_segmentation_empty", "warnings": warnings}
    if frame_sampling.get("status") != "success" or media_info.get("status") != "success" or audio_extraction.get("status") == "failed":
        return {"status": "partial", "error_reason": "", "warnings": warnings}
    reference_quality = assess_reference_quality(
        item=item,
        subtitle_ocr=subtitle_ocr,
        voice_asr=voice_asr,
        gemini_analysis=gemini_analysis,
        storyboard_script=storyboard_script,
    )
    if not reference_quality["is_reference_quality"]:
        warnings.append(f"reference_quality: {','.join(reference_quality['reasons'])}")
        return {"status": "partial", "error_reason": "low_reference_value", "warnings": warnings, "reference_quality": reference_quality}
    return {"status": "completed", "error_reason": "", "warnings": warnings, "reference_quality": reference_quality}


def assess_reference_quality(
    *,
    item: Dict[str, Any],
    subtitle_ocr: Dict[str, Any],
    voice_asr: Dict[str, Any],
    gemini_analysis: Dict[str, Any],
    storyboard_script: Dict[str, Any],
) -> Dict[str, Any]:
    """Business-facing quality gate: a runnable pipeline is not automatically a useful analysis."""
    reasons: List[str] = []
    gemini_success = gemini_analysis.get("status") == "success"
    gemini_payload = gemini_analysis.get("result") if gemini_success else {}
    if not isinstance(gemini_payload, dict):
        gemini_payload = {}
    gemini_product = ""
    gemini_profile = gemini_payload.get("product_profile")
    if isinstance(gemini_profile, dict):
        gemini_product = str(gemini_profile.get("product_name", "") or "").strip()
    gemini_summary = gemini_payload.get("creative_summary")
    if (not gemini_product or gemini_product.lower() == "unknown") and isinstance(gemini_summary, dict):
        gemini_product = str(gemini_summary.get("product", "") or "").strip()
    gemini_storyboard = gemini_payload.get("storyboard_script")
    gemini_shots = gemini_storyboard.get("shots", []) if isinstance(gemini_storyboard, dict) else []

    product_name = str(item.get("product", {}).get("product_name", "") or "").strip()
    product_known = product_name or (gemini_product and gemini_product.lower() != "unknown")
    if not gemini_success:
        reasons.append("gemini_not_success")
    if not product_known:
        reasons.append("missing_product_name")
    if not gemini_success and subtitle_ocr.get("status") != "success" and not str(subtitle_ocr.get("combined_text", "") or "").strip():
        reasons.append("no_subtitle_ocr")
    if not gemini_success and voice_asr.get("status") != "success" and not str(voice_asr.get("combined_text", "") or "").strip():
        reasons.append("no_voice_asr")
    placeholder_shots = [
        shot
        for shot in storyboard_script.get("shots", [])
        if isinstance(shot, dict)
        and (
            str(shot.get("visual_description", "")).lower().startswith("the shot covers")
            or "MVP" in str(shot.get("action_description", ""))
            or "规则" in str(shot.get("action_description", ""))
            or str(shot.get("visual_description", "")).startswith("该镜头为")
        )
    ]
    if not gemini_shots and storyboard_script.get("shots") and len(placeholder_shots) == len(storyboard_script.get("shots", [])):
        reasons.append("placeholder_storyboard")
    return {
        "is_reference_quality": not reasons,
        "reasons": reasons,
        "requires_gemini_for_visual_judgment": gemini_analysis.get("status") != "success",
    }


def subtitle_ocr_disabled(language: str) -> Dict[str, Any]:
    return {
        "status": "skipped",
        "reason": "ocr_disabled_by_design",
        "language": language,
        "provider": "",
        "processed_frame_count": 0,
        "segment_count": 0,
        "text_count": 0,
        "combined_text": "",
        "segments": [],
        "errors": [],
    }


def with_asr_runtime_config(
    analysis_config: Dict[str, Any],
    asr_model: str,
    asr_device: str,
    asr_compute_type: str,
) -> Dict[str, Any]:
    config = dict(analysis_config)
    raw_asr = config.get("voice_asr") or config.get("asr") or {}
    asr_config = dict(raw_asr) if isinstance(raw_asr, dict) else {}
    asr_config.setdefault("provider", "faster_whisper")
    asr_config.setdefault("model", asr_model)
    asr_config.setdefault("device", asr_device)
    asr_config.setdefault("compute_type", asr_compute_type)
    config["voice_asr"] = asr_config
    return config


def build_director_board_result(
    *,
    item: Dict[str, Any],
    manifest_path: Path,
    video_path: Path,
    media_info: Dict[str, Any],
    frame_sampling: Dict[str, Any],
    audio_extraction: Dict[str, Any],
    subtitle_ocr: Dict[str, Any],
    voice_asr: Dict[str, Any],
    gemini_analysis: Dict[str, Any],
    shot_segmentation: Dict[str, Any],
    storyboard_script: Dict[str, Any],
    hook_analysis: Dict[str, Any],
    product_exposure: Dict[str, Any],
    viral_structure: Dict[str, Any],
    template_candidate: Dict[str, Any],
    final_status: Dict[str, Any],
) -> Dict[str, Any]:
    gemini_payload = gemini_analysis.get("result") if gemini_analysis.get("status") == "success" else {}
    if not isinstance(gemini_payload, dict):
        gemini_payload = {}
    voiceover_quality = assess_voiceover_quality(voice_asr, media_info)

    result = {
        "analysis_task_id": item.get("analysis_task_id", ""),
        "source_video": build_source_video(item, video_path, media_info),
        "analysis_meta": build_analysis_meta(
            item=item,
            manifest_path=manifest_path,
            media_info=media_info,
            frame_sampling=frame_sampling,
            audio_extraction=audio_extraction,
            subtitle_ocr=subtitle_ocr,
            voice_asr=voice_asr,
            gemini_analysis=gemini_analysis,
            shot_segmentation=shot_segmentation,
            final_status=final_status,
        ),
        "creative_summary": build_creative_summary(item, hook_analysis, viral_structure, gemini_payload),
        "product_profile": build_product_profile(item, product_exposure, gemini_payload),
        "audience_profile": build_audience_profile(item),
        "viral_structure": build_director_viral_structure(viral_structure, gemini_payload),
        "storyboard_script": build_director_storyboard_script(storyboard_script, subtitle_ocr, voice_asr, gemini_payload, voiceover_quality),
        "visual_style_profile": build_visual_style_profile(media_info, shot_segmentation, gemini_payload),
        "character_profile": build_character_profile(item, gemini_payload),
        "scene_profile": build_scene_profile(gemini_payload),
        "copywriting_profile": build_copywriting_profile(item, subtitle_ocr, voice_asr, hook_analysis, gemini_payload, media_info, voiceover_quality),
        "template_candidate": build_director_template_candidate(template_candidate, hook_analysis, media_info, item, gemini_payload),
        "risks_and_warnings": collect_risks_and_warnings(
            final_status=final_status,
            item=item,
            media_info=media_info,
            frame_sampling=frame_sampling,
            subtitle_ocr=subtitle_ocr,
            voice_asr=voice_asr,
            voiceover_quality=voiceover_quality,
            gemini_analysis=gemini_analysis,
            storyboard_script=storyboard_script,
        ),
    }
    result["confidence"] = build_confidence(result, final_status, subtitle_ocr, voice_asr, gemini_analysis)
    return result


def build_source_video(item: Dict[str, Any], video_path: Path, media_info: Dict[str, Any]) -> Dict[str, Any]:
    source = item.get("source", {}) if isinstance(item.get("source"), dict) else {}
    media = item.get("media", {}) if isinstance(item.get("media"), dict) else {}
    creator = item.get("creator", {}) if isinstance(item.get("creator"), dict) else {}
    analysis_config = item.get("analysis_config", {}) if isinstance(item.get("analysis_config"), dict) else {}
    return {
        "video_id": item.get("video_id", ""),
        "platform": source.get("platform", "tiktok"),
        "url": source.get("original_url", ""),
        "local_file_path": str(media.get("local_video_path") or video_path),
        "duration_seconds": media_info.get("duration_seconds") or media.get("duration"),
        "language": analysis_config.get("language", "auto"),
        "country": creator.get("country", ""),
        "creator_nickname": creator.get("nickname", ""),
    }


def build_analysis_meta(
    *,
    item: Dict[str, Any],
    manifest_path: Path,
    media_info: Dict[str, Any],
    frame_sampling: Dict[str, Any],
    audio_extraction: Dict[str, Any],
    subtitle_ocr: Dict[str, Any],
    voice_asr: Dict[str, Any],
    gemini_analysis: Dict[str, Any],
    shot_segmentation: Dict[str, Any],
    final_status: Dict[str, Any],
) -> Dict[str, Any]:
    metadata_snapshot = load_raw_metadata_snapshot(item, manifest_path)
    return {
        "schema_version": DIRECTOR_BOARD_SCHEMA_VERSION,
        "analysis_version": "local_pipeline_2026_05_29",
        "analyzed_at": iso_now(),
        "manual_verified": False,
        "result_status": final_status.get("status", "failed"),
        "error_reason": final_status.get("error_reason", ""),
        "metadata_status": metadata_snapshot.get("status", ""),
        "reference_quality": final_status.get("reference_quality", {"is_reference_quality": False, "reasons": ["not_evaluated"]}),
        "pipeline": {
            "media_info": _stage_status(media_info),
            "frame_sampling": {
                "status": frame_sampling.get("status"),
                "sample_mode": frame_sampling.get("sample_mode"),
                "target_frame_count": frame_sampling.get("target_frame_count"),
                "frame_count": frame_sampling.get("frame_count", 0),
                "frames_dir": frame_sampling.get("frames_dir", ""),
            },
            "audio_extraction": _stage_status(audio_extraction),
            "subtitle_ocr": {
                "status": subtitle_ocr.get("status"),
                "reason": subtitle_ocr.get("reason", ""),
                "segment_count": subtitle_ocr.get("segment_count", len(subtitle_ocr.get("segments", []))),
            },
            "voice_asr": _voice_asr_stage_status(voice_asr),
            "gemini_analysis": {
                "status": gemini_analysis.get("status"),
                "reason": gemini_analysis.get("reason", ""),
                "model": gemini_analysis.get("model", ""),
                "frames_sent": gemini_analysis.get("frames_sent", 0),
                "raw_response_path": gemini_analysis.get("raw_response_path", ""),
            },
            "shot_segmentation": {
                "status": shot_segmentation.get("status"),
                "method": shot_segmentation.get("method", ""),
                "shot_count": shot_segmentation.get("shot_count", 0),
            },
        },
    }


def build_creative_summary(item: Dict[str, Any], hook_analysis: Dict[str, Any], viral_structure: Dict[str, Any], gemini_payload: Dict[str, Any]) -> Dict[str, Any]:
    gemini_summary = gemini_payload.get("creative_summary")
    if isinstance(gemini_summary, dict):
        return {
            "one_sentence": gemini_summary.get("one_sentence", ""),
            "product": gemini_summary.get("product", "unknown"),
            "pain_point": gemini_summary.get("pain_point", "unknown"),
            "conversion_logic": gemini_summary.get("conversion_logic", "unknown"),
            "source": "gemini_video",
        }

    title = str(item.get("video_meta", {}).get("title", "") or "").strip()
    product_name = str(item.get("product", {}).get("product_name", "") or "").strip() or "unknown product"
    hook_type = str(hook_analysis.get("hook_type", "unknown_hook"))
    structure = [str(segment.get("function", "")) for segment in viral_structure.get("timeline", []) if isinstance(segment, dict)]
    return {
        "one_sentence": f"{product_name} video uses {hook_type} and a {' > '.join(structure) or 'hook-demo-cta'} structure.",
        "product": product_name,
        "pain_point": "unknown",
        "conversion_logic": " > ".join(structure) if structure else "unknown",
        "source_title": title,
    }


def build_product_profile(item: Dict[str, Any], product_exposure: Dict[str, Any], gemini_payload: Dict[str, Any]) -> Dict[str, Any]:
    gemini_profile = gemini_payload.get("product_profile")
    if isinstance(gemini_profile, dict):
        return _with_product_defaults(gemini_profile, item)

    product = item.get("product", {}) if isinstance(item.get("product"), dict) else {}
    creator = item.get("creator", {}) if isinstance(item.get("creator"), dict) else {}
    title = str(item.get("video_meta", {}).get("title", "") or "")
    product_name = str(product.get("product_name", "") or product_exposure.get("product_name", "") or "").strip()
    product_category = str(product.get("product_category", "") or creator.get("category", "") or "").strip()
    return {
        "product_name": product_name or "unknown",
        "product_category": product_category or "unknown",
        "visual_identity": "unknown",
        "key_features": _keywords_from_text(title),
        "selling_points": [],
        "logo_visible": None,
        "packaging_notes": "unknown",
    }


def _with_product_defaults(profile: Dict[str, Any], item: Dict[str, Any]) -> Dict[str, Any]:
    product = item.get("product", {}) if isinstance(item.get("product"), dict) else {}
    return {
        "product_name": profile.get("product_name") or product.get("product_name") or "unknown",
        "product_category": profile.get("product_category") or product.get("product_category") or "unknown",
        "visual_identity": profile.get("visual_identity", "unknown"),
        "key_features": _list_value(profile.get("key_features")),
        "selling_points": _list_value(profile.get("selling_points")),
        "logo_visible": profile.get("logo_visible"),
        "packaging_notes": profile.get("packaging_notes", "unknown"),
    }


def build_audience_profile(item: Dict[str, Any]) -> Dict[str, Any]:
    creator = item.get("creator", {}) if isinstance(item.get("creator"), dict) else {}
    metrics = item.get("metrics", {}) if isinstance(item.get("metrics"), dict) else {}
    return {
        "region": creator.get("country", "") or "unknown",
        "creator_category": creator.get("category", "") or "unknown",
        "creator_followers": creator.get("followers"),
        "performance_signal": {
            "play_count": metrics.get("play_count"),
            "like_count": metrics.get("like_count"),
            "comment_count": metrics.get("comment_count"),
            "share_count": metrics.get("share_count"),
            "engagement_rate": metrics.get("engagement_rate"),
        },
    }


def build_director_viral_structure(viral_structure: Dict[str, Any], gemini_payload: Dict[str, Any]) -> Dict[str, Any]:
    gemini_storyboard = gemini_payload.get("storyboard_script")
    if isinstance(gemini_storyboard, dict) and isinstance(gemini_storyboard.get("shots"), list):
        timeline = []
        for shot in gemini_storyboard.get("shots", []):
            if not isinstance(shot, dict):
                continue
            timeline.append(
                {
                    "time_range": shot.get("time_range", ""),
                    "narrative_function": shot.get("narrative_function", "unknown"),
                    "commercial_function": shot.get("commercial_function", "unknown"),
                    "description": shot.get("visual_description", ""),
                }
            )
        if timeline:
            return {"status": "success", "structure_type": "gemini_storyboard_structure", "timeline": timeline}

    timeline = []
    for segment in viral_structure.get("timeline", []):
        if not isinstance(segment, dict):
            continue
        function = str(segment.get("function", "unknown"))
        timeline.append(
            {
                "time_range": segment.get("time_range", ""),
                "narrative_function": _normalize_narrative_function(function),
                "commercial_function": _commercial_function_from_timeline(function),
                "description": segment.get("description", ""),
            }
        )
    return {
        "status": viral_structure.get("status", "partial"),
        "structure_type": viral_structure.get("structure_type", "auto_timeline_structure"),
        "timeline": timeline,
    }


def build_director_storyboard_script(
    storyboard_script: Dict[str, Any],
    subtitle_ocr: Dict[str, Any],
    voice_asr: Dict[str, Any],
    gemini_payload: Dict[str, Any],
    voiceover_quality: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    gemini_storyboard = gemini_payload.get("storyboard_script")
    if isinstance(gemini_storyboard, dict) and isinstance(gemini_storyboard.get("shots"), list):
        return {"status": "success", "shots": [_normalize_director_shot(shot) for shot in gemini_storyboard.get("shots", []) if isinstance(shot, dict)]}

    gemini_shots = gemini_payload.get("shot_script")
    if isinstance(gemini_shots, list) and gemini_shots:
        return {"status": "success", "shots": [_normalize_gemini_shot(shot) for shot in gemini_shots if isinstance(shot, dict)]}

    shots = []
    for index, shot in enumerate(storyboard_script.get("shots", []), start=1):
        if not isinstance(shot, dict):
            continue
        start = _float_value(shot.get("start_time"))
        end = _float_value(shot.get("end_time"))
        duration = _float_value(shot.get("duration")) or max(0.0, end - start)
        subtitle = _text_for_range(subtitle_ocr, start, end)
        use_asr_voiceover = not voiceover_quality or bool(voiceover_quality.get("is_usable", True))
        voiceover = _voiceover_for_range(voice_asr, start, end) if use_asr_voiceover else ""
        shots.append(
            {
                "shot_id": shot.get("shot_id") or f"shot_{index:02d}",
                "time_range": f"{start:g}-{end:g}s",
                "start_time": start,
                "end_time": end,
                "duration": round(duration, 2),
                "narrative_function": shot.get("narrative_function", "unknown"),
                "commercial_function": shot.get("commercial_function", "unknown"),
                "visual_description": shot.get("visual_description", "unknown"),
                "action": shot.get("action_description", "unknown"),
                "shot_type": "unknown",
                "camera_movement": "unknown",
                "expression": "unknown",
                "product_visible": bool(shot.get("product_visible", False)),
                "voiceover": voiceover,
                "subtitle": subtitle,
                "reference_frame_path": shot.get("keyframe_path", ""),
                "confidence": shot.get("confidence", 0),
            }
        )
    return {"status": "success" if shots else "partial", "shots": shots}


def _normalize_director_shot(shot: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "shot_id": shot.get("shot_id", ""),
        "time_range": shot.get("time_range", ""),
        "start_time": shot.get("start_time"),
        "end_time": shot.get("end_time"),
        "duration": shot.get("duration"),
        "narrative_function": shot.get("narrative_function", "unknown"),
        "commercial_function": shot.get("commercial_function", "unknown"),
        "visual_description": shot.get("visual_description", "unknown"),
        "action": shot.get("action", "unknown"),
        "shot_type": shot.get("shot_type", "unknown"),
        "camera_movement": shot.get("camera_movement", "unknown"),
        "expression": shot.get("expression", "unknown"),
        "product_visible": bool(shot.get("product_visible", False)),
        "voiceover": shot.get("voiceover", ""),
        "subtitle": shot.get("subtitle", ""),
        "reference_frame_path": shot.get("reference_frame_path", ""),
        "confidence": shot.get("confidence", 0),
    }


def _normalize_gemini_shot(shot: Dict[str, Any]) -> Dict[str, Any]:
    start = _float_value(shot.get("start_time"))
    end = _float_value(shot.get("end_time"))
    return {
        "shot_id": shot.get("shot_id", ""),
        "time_range": shot.get("time_range") or f"{start:g}-{end:g}s",
        "start_time": start,
        "end_time": end,
        "duration": round(max(0.0, end - start), 2),
        "narrative_function": _normalize_narrative_function(str(shot.get("section_type", ""))),
        "commercial_function": shot.get("commercial_function", "unknown"),
        "visual_description": shot.get("visual_description", "unknown"),
        "action": "unknown",
        "shot_type": shot.get("shot_size", "unknown"),
        "camera_movement": "unknown",
        "expression": "unknown",
        "product_visible": bool(shot.get("product_visible", False)),
        "voiceover": shot.get("voiceover_transcript", ""),
        "subtitle": "\n".join(_list_value(shot.get("on_screen_text"))),
        "reference_frame_path": "",
        "confidence": shot.get("confidence", 0),
    }


def build_visual_style_profile(media_info: Dict[str, Any], shot_segmentation: Dict[str, Any], gemini_payload: Dict[str, Any]) -> Dict[str, Any]:
    gemini_profile = gemini_payload.get("visual_style_profile")
    if isinstance(gemini_profile, dict):
        return gemini_profile

    width = _float_or_none(media_info.get("width")) or 0
    height = _float_or_none(media_info.get("height")) or 0
    duration = _float_or_none(media_info.get("duration_seconds")) or 0
    shot_count = int(shot_segmentation.get("shot_count", 0) or 0)
    pace = "fast" if duration and shot_count / duration >= 0.5 else "moderate"
    return {
        "format": "vertical" if height > width else "horizontal" if width > height else "unknown",
        "shot_rhythm": pace,
        "camera_style": "ugc_or_screen_recording_unknown",
        "lighting": "unknown",
        "color_palette": "unknown",
        "visual_texture": "realistic_ugc",
        "is_ugc": True,
    }


def build_character_profile(item: Dict[str, Any], gemini_payload: Dict[str, Any]) -> Dict[str, Any]:
    gemini_profile = gemini_payload.get("character_profile")
    if isinstance(gemini_profile, dict):
        return gemini_profile

    creator = item.get("creator", {}) if isinstance(item.get("creator"), dict) else {}
    region = creator.get("country", "") or "unknown"
    return {
        "description": "unknown UGC creator",
        "gender": "unknown",
        "age_range": "unknown",
        "region": region,
        "appearance": "unknown",
        "clothing": "unknown",
        "expression_style": "unknown",
    }


def build_scene_profile(gemini_payload: Dict[str, Any]) -> Dict[str, Any]:
    gemini_profile = gemini_payload.get("scene_profile")
    if isinstance(gemini_profile, dict):
        return gemini_profile
    return {
        "main_scene": "unknown",
        "environment_description": "unknown",
        "lighting": "unknown",
        "props": [],
        "background_style": "realistic_ugc_unknown_scene",
    }


def build_copywriting_profile(
    item: Dict[str, Any],
    subtitle_ocr: Dict[str, Any],
    voice_asr: Dict[str, Any],
    hook_analysis: Dict[str, Any],
    gemini_payload: Dict[str, Any],
    media_info: Optional[Dict[str, Any]] = None,
    voiceover_quality: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    gemini_profile = gemini_payload.get("copywriting_profile")
    if isinstance(gemini_profile, dict):
        return normalize_gemini_copywriting_profile(gemini_profile, item)

    title = str(item.get("video_meta", {}).get("title", "") or "").strip()
    voiceover = _combined_voiceover(voice_asr)
    quality = voiceover_quality or assess_voiceover_quality(voice_asr, media_info or {})
    asr_usable = bool(quality.get("is_usable", False))
    source = "asr" if voiceover and asr_usable else "asr_low_confidence" if voiceover else "metadata_title" if title else "unknown"
    confidence = 0.6 if source == "asr" else 0.3 if source == "asr_low_confidence" else 0.25 if title else 0.1
    return {
        "language": item.get("analysis_config", {}).get("language", "auto") if isinstance(item.get("analysis_config"), dict) else "auto",
        "full_voiceover": voiceover,
        "hook": title or "unknown",
        "hook_type": hook_analysis.get("hook_type", "unknown_hook"),
        "subtitles": [],
        "voiceover": voiceover,
        "cta": "unknown",
        "selling_points": [],
        "keywords": _keywords_from_text(title),
        "source": source,
        "confidence": confidence,
        "voiceover_quality": quality,
    }


def normalize_gemini_copywriting_profile(profile: Dict[str, Any], item: Dict[str, Any]) -> Dict[str, Any]:
    title = str(item.get("video_meta", {}).get("title", "") or "").strip()
    full_voiceover = str(profile.get("full_voiceover") or profile.get("voiceover") or "").strip()
    keywords = _list_value(profile.get("keywords")) or _keywords_from_text(title)
    return {
        "language": profile.get("language", item.get("analysis_config", {}).get("language", "auto") if isinstance(item.get("analysis_config"), dict) else "auto"),
        "full_voiceover": full_voiceover,
        "hook": profile.get("hook") or title or "unknown",
        "hook_type": profile.get("hook_type", "unknown"),
        "subtitles": _list_value(profile.get("subtitles")),
        "voiceover": full_voiceover,
        "cta": profile.get("cta", "unknown"),
        "selling_points": _list_value(profile.get("selling_points")),
        "keywords": keywords,
        "source": "gemini_video",
        "confidence": profile.get("confidence", 0.75),
    }


def build_director_template_candidate(
    template_candidate: Dict[str, Any],
    hook_analysis: Dict[str, Any],
    media_info: Dict[str, Any],
    item: Dict[str, Any],
    gemini_payload: Dict[str, Any],
) -> Dict[str, Any]:
    gemini_template = gemini_payload.get("template_candidate")
    if isinstance(gemini_template, dict):
        return {
            "template_id": gemini_template.get("template_id", "unknown_template"),
            "title": gemini_template.get("title", "unknown"),
            "category": gemini_template.get("category", "unknown"),
            "hook_pattern": gemini_template.get("hook_pattern", "unknown"),
            "structure": _list_value(gemini_template.get("structure")),
            "tone": gemini_template.get("tone", "unknown"),
            "recommended_duration": gemini_template.get("recommended_duration", round(_float_value(media_info.get("duration_seconds")), 2)),
            "source": "gemini_video",
        }

    category = str(item.get("product", {}).get("product_category") or item.get("creator", {}).get("category") or "unknown")
    structure = [_normalize_narrative_function(str(segment.get("function", ""))) for segment in template_candidate.get("structure", []) if isinstance(segment, dict)]
    if not structure:
        structure = ["hook", "product_intro", "demo", "proof", "cta"]
    return {
        "template_id": _slugify(f"{template_candidate.get('template_type', 'hook_product_demo_proof_cta')}_{category}_001"),
        "title": template_candidate.get("template_name", "Problem-product-demo-proof-CTA"),
        "category": category,
        "hook_pattern": hook_analysis.get("hook_type", "unknown_hook"),
        "structure": structure,
        "tone": "unknown",
        "recommended_duration": round(_float_value(media_info.get("duration_seconds")), 2),
        "replication_score": template_candidate.get("replication_score", 0),
    }


def collect_risks_and_warnings(
    *,
    final_status: Dict[str, Any],
    item: Dict[str, Any],
    media_info: Dict[str, Any],
    frame_sampling: Dict[str, Any],
    subtitle_ocr: Dict[str, Any],
    voice_asr: Dict[str, Any],
    voiceover_quality: Optional[Dict[str, Any]] = None,
    gemini_analysis: Dict[str, Any],
    storyboard_script: Dict[str, Any],
) -> List[Dict[str, Any]]:
    warnings: List[Dict[str, Any]] = []
    for warning in final_status.get("warnings", []):
        warnings.append({"level": "warning", "code": "pipeline_warning", "message": str(warning)})
    if not str(item.get("product", {}).get("product_name", "") or "").strip():
        warnings.append({"level": "warning", "code": "missing_product_name", "message": "Product name is missing; product prompt will be generic."})
    if not storyboard_script.get("shots"):
        warnings.append({"level": "error", "code": "storyboard_empty", "message": "No storyboard shots were generated."})
    if frame_sampling.get("status") != "success":
        warnings.append({"level": "error", "code": "frame_sampling_unavailable", "message": str(frame_sampling.get("error_reason") or frame_sampling.get("reason") or "frame sampling failed")})
    if subtitle_ocr.get("status") in {"skipped", "failed"} and subtitle_ocr.get("reason") != "ocr_disabled_by_design":
        warnings.append({"level": "warning", "code": "subtitle_ocr_unavailable", "message": str(subtitle_ocr.get("reason") or subtitle_ocr.get("error_reason") or subtitle_ocr.get("status"))})
    if voice_asr.get("status") in {"skipped", "failed"}:
        warnings.append({"level": "warning", "code": "voice_asr_unavailable", "message": str(voice_asr.get("reason") or voice_asr.get("error_reason") or voice_asr.get("status"))})
    quality = voiceover_quality or assess_voiceover_quality(voice_asr, media_info)
    if voice_asr.get("status") == "success" and quality.get("is_usable") is False:
        warnings.append(
            {
                "level": "warning",
                "code": "voiceover_low_confidence",
                "message": "ASR voiceover was retained for review but withheld from storyboard shot voiceover fields.",
                "details": quality,
            }
        )
    if gemini_analysis.get("status") in {"skipped", "failed"}:
        warnings.append({"level": "info", "code": "gemini_not_used", "message": str(gemini_analysis.get("reason") or gemini_analysis.get("status"))})
    if media_info.get("status") != "success":
        warnings.append({"level": "warning", "code": "media_info_partial", "message": str(media_info.get("error_reason") or media_info.get("status"))})
    reference_quality = final_status.get("reference_quality")
    if isinstance(reference_quality, dict) and not reference_quality.get("is_reference_quality", False):
        warnings.append(
            {
                "level": "warning",
                "code": "low_reference_value",
                "message": "Pipeline produced technical artifacts, but the result is not reliable enough for business decisions without visual model analysis or stronger source evidence.",
                "details": reference_quality,
            }
        )
    return warnings


def build_confidence(
    result: Dict[str, Any],
    final_status: Dict[str, Any],
    subtitle_ocr: Dict[str, Any],
    voice_asr: Dict[str, Any],
    gemini_analysis: Dict[str, Any],
) -> Dict[str, Any]:
    shot_count = len(result.get("storyboard_script", {}).get("shots", []))
    product_known = result.get("product_profile", {}).get("product_name") not in {"", "unknown", None}
    gemini_success = gemini_analysis.get("status") == "success"
    copywriting_source = result.get("copywriting_profile", {}).get("source") if isinstance(result.get("copywriting_profile"), dict) else ""
    copywriting_confidence = 0.75 if gemini_success else 0.6 if copywriting_source == "asr" else 0.3 if copywriting_source == "asr_low_confidence" else 0.25
    return {
        "overall": 0.75 if final_status.get("status") == "completed" and gemini_success else 0.55 if shot_count else 0.1,
        "storyboard_script": 0.85 if gemini_success else 0.55 if shot_count else 0.0,
        "product_profile": 0.7 if product_known else 0.2,
        "character_profile": 0.75 if gemini_success else 0.15,
        "scene_profile": 0.75 if gemini_success else 0.15,
        "copywriting_profile": copywriting_confidence,
        "notes": "MVP confidence is based on pipeline availability, not a calibrated scoring model.",
    }


def result_status_info(result: Dict[str, Any]) -> Dict[str, Any]:
    analysis_meta = result.get("analysis_meta", {}) if isinstance(result.get("analysis_meta"), dict) else {}
    return {
        "status": analysis_meta.get("result_status", "failed"),
        "error_reason": analysis_meta.get("error_reason", ""),
    }


def failed_result(item: Dict[str, Any], reason: str) -> Dict[str, Any]:
    return build_director_board_result(
        item=item,
        manifest_path=Path("."),
        video_path=Path(str(item.get("media", {}).get("local_video_path", ""))),
        media_info={"status": "failed", "error_reason": reason, "duration_seconds": item.get("media", {}).get("duration")},
        frame_sampling={"status": "skipped", "reason": "task_failed", "sample_fps": None, "frame_count": 0, "frames_dir": "", "frames": []},
        audio_extraction={"status": "skipped", "reason": "task_failed", "audio_path": "", "sample_rate": 16000, "channels": 1},
        subtitle_ocr={"status": "skipped", "reason": "task_failed", "language": "auto", "segments": []},
        voice_asr={"status": "skipped", "reason": "task_failed", "language": "auto", "segments": []},
        gemini_analysis={"status": "skipped", "reason": "task_failed", "model": DEFAULT_GEMINI_MODEL, "frames_sent": 0, "raw_response_path": ""},
        shot_segmentation={"status": "failed", "method": "frame_difference", "shot_count": 0, "shots": []},
        storyboard_script={"status": "failed", "shots": []},
        hook_analysis={"status": "failed", "hook_start": 0, "hook_end": 3, "hook_type": "unknown_hook", "hook_description": "", "hook_strength": 0, "evidence": []},
        product_exposure={"status": "partial", "reason": "task_failed", "product_name": "", "first_appear_time": None, "total_exposure_time": None, "display_methods": [], "timeline": []},
        viral_structure={"status": "failed", "structure_type": "auto_timeline_structure", "timeline": []},
        template_candidate={"status": "failed", "template_name": "自动识别模板", "template_type": "hook_product_demo_proof_cta", "suitable_categories": [], "replication_score": 0, "structure": []},
        final_status={"status": "failed", "error_reason": reason, "warnings": [reason]},
    )


def build_analysis_task(
    item: Dict[str, Any],
    manifest_path: Path,
    paths: Dict[str, str],
    task_status: str,
    current_stage: str,
    progress: int,
    error_reason: str,
) -> Dict[str, Any]:
    now = iso_now()
    return {
        "analysis_task_id": item.get("analysis_task_id", ""),
        "video_id": item.get("video_id", ""),
        "status": {"task_status": task_status, "current_stage": current_stage, "progress": progress, "error_reason": error_reason},
        "input": {
            "manifest_source": str(manifest_path.resolve()),
            "local_video_path": item.get("media", {}).get("local_video_path", ""),
            "metadata_json_path": item.get("metadata_files", {}).get("metadata_json_path", ""),
            "creator": item.get("creator", {}),
            "video_meta": item.get("video_meta", {}),
            "metrics": item.get("metrics", {}),
            "product": item.get("product", {}),
        },
        "paths": paths,
        "created_at": now,
        "updated_at": now,
    }


def run_optional_gemini_analysis(
    *,
    enabled: bool,
    item: Dict[str, Any],
    manifest_path: Path,
    video_path: Path,
    task_dir: Path,
    frame_sampling: Dict[str, Any],
    media_info: Dict[str, Any],
    subtitle_ocr: Dict[str, Any],
    local_analysis: Dict[str, Any],
    model: str,
    max_frames: int,
    log: Any,
) -> Dict[str, Any]:
    if not enabled:
        return {"status": "skipped", "reason": "gemini_disabled", "model": model, "frames_sent": 0, "raw_response_path": ""}
    metadata = build_gemini_metadata(item, media_info, manifest_path, local_analysis)
    log(f"gemini_analysis_start model={model} max_frames={max_frames}")
    result = analyze_video_with_gemini(
        video_path=video_path,
        frames=frame_sampling.get("frames", []),
        output_dir=task_dir,
        metadata=metadata,
        ocr_text="",
        model=model,
        max_frames=max_frames,
    )
    log(f"gemini_analysis_status={result.get('status')} reason={result.get('reason', '')} frames_sent={result.get('frames_sent', 0)}")
    return result


def build_gemini_metadata(item: Dict[str, Any], media_info: Dict[str, Any], manifest_path: Path, local_analysis: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "video_id": item.get("video_id", ""),
        "analysis_task_id": item.get("analysis_task_id", ""),
        "duration_seconds": media_info.get("duration_seconds"),
        "title": item.get("video_meta", {}).get("title", ""),
        "creator": item.get("creator", {}).get("nickname", ""),
        "creator_id": item.get("creator", {}).get("creator_id", ""),
        "country": item.get("creator", {}).get("country", ""),
        "category": item.get("creator", {}).get("category", ""),
        "product_name": item.get("product", {}).get("product_name", "") or "unknown",
        "product_category": item.get("product", {}).get("product_category", "") or "unknown",
        "metrics": item.get("metrics", {}),
        "source": item.get("source", {}),
        "video_meta": item.get("video_meta", {}),
        "metadata_files": item.get("metadata_files", {}),
        "raw_metadata": load_raw_metadata_snapshot(item, manifest_path),
        "local_analysis": local_analysis,
    }


def build_gemini_local_analysis_context(
    *,
    media_info: Dict[str, Any],
    frame_sampling: Dict[str, Any],
    audio_extraction: Dict[str, Any],
    subtitle_ocr: Dict[str, Any],
    voice_asr: Dict[str, Any],
    shot_segmentation: Dict[str, Any],
    storyboard_script: Dict[str, Any],
    hook_analysis: Dict[str, Any],
    product_exposure: Dict[str, Any],
    viral_structure: Dict[str, Any],
    template_candidate: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "media_info": media_info,
        "frame_sampling": {
            "status": frame_sampling.get("status"),
            "sample_mode": frame_sampling.get("sample_mode"),
            "target_frame_count": frame_sampling.get("target_frame_count"),
            "frame_count": frame_sampling.get("frame_count"),
            "frames": [
                {
                    "frame_id": frame.get("frame_id", ""),
                    "timestamp": frame.get("timestamp"),
                    "path": frame.get("path", ""),
                }
                for frame in frame_sampling.get("frames", [])
                if isinstance(frame, dict)
            ],
        },
        "audio_extraction": {
            "status": audio_extraction.get("status"),
            "reason": audio_extraction.get("reason", ""),
            "audio_path": audio_extraction.get("audio_path", ""),
            "sample_rate": audio_extraction.get("sample_rate"),
            "channels": audio_extraction.get("channels"),
        },
        "subtitle_ocr": {
            "status": subtitle_ocr.get("status"),
            "reason": subtitle_ocr.get("reason", ""),
            "language": subtitle_ocr.get("language", ""),
            "segment_count": subtitle_ocr.get("segment_count", len(subtitle_ocr.get("segments", []))),
            "combined_text": subtitle_ocr.get("combined_text", ""),
            "segments": subtitle_ocr.get("segments", []),
        },
        "voice_asr": voice_asr,
        "shot_segmentation": shot_segmentation,
        "storyboard_script": storyboard_script,
        "hook_analysis": hook_analysis,
        "product_exposure": product_exposure,
        "viral_structure": viral_structure,
        "template_candidate": template_candidate,
    }


def load_raw_metadata_snapshot(item: Dict[str, Any], manifest_path: Path) -> Dict[str, Any]:
    metadata_files = item.get("metadata_files", {})
    if not isinstance(metadata_files, dict):
        metadata_files = {}
    metadata_json_path = str(metadata_files.get("metadata_json_path", "")).strip()
    if not metadata_json_path:
        return {"status": "missing_path", "path": "", "data": {}}

    path = Path(metadata_json_path.strip('"'))
    if not path.is_absolute():
        path = manifest_path.parent / path

    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return {"status": "missing_file", "path": str(path), "data": {}}
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return {"status": "read_failed", "path": str(path), "error": str(exc), "data": {}}

    if not isinstance(data, dict):
        return {"status": "invalid_json_root", "path": str(path), "data": {}}

    return {
        "status": "success",
        "path": str(path.resolve()),
        "metadata_csv_path": metadata_files.get("metadata_csv_path", ""),
        "source_file": data.get("source_file", ""),
        "link_column": data.get("link_column", ""),
        "group_dir": data.get("group_dir", ""),
        "source_row": data.get("source_row", {}) if isinstance(data.get("source_row"), dict) else {},
        "standard_fields": data.get("standard_fields", {}) if isinstance(data.get("standard_fields"), dict) else {},
        "download": data.get("download", {}) if isinstance(data.get("download"), dict) else {},
    }


def _stage_status(data: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "status": data.get("status", ""),
        "reason": data.get("reason", data.get("error_reason", "")),
    }


def _voice_asr_stage_status(data: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "status": data.get("status", ""),
        "reason": data.get("reason", data.get("error_reason", "")),
        "provider": data.get("provider", ""),
        "model": data.get("model", ""),
        "language": data.get("language", ""),
        "language_probability": data.get("language_probability", 0),
        "segment_count": data.get("segment_count", len(data.get("segments", []))),
        "text_char_count": len(str(data.get("combined_text", "") or "")),
    }


def assess_voiceover_quality(voice_asr: Dict[str, Any], media_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    text = _combined_voiceover(voice_asr)
    tokens = _voiceover_tokens(text)
    segment_count = _int_value(voice_asr.get("segment_count", len(voice_asr.get("segments", []))))
    duration = _float_value((media_info or {}).get("duration_seconds"))
    reasons: List[str] = []

    repetition_ratio = 1.0
    top_repeated_ngram_count = 0
    if len(tokens) >= 30:
        repetition_ratio, top_repeated_ngram_count = _ngram_repetition_metrics(tokens, 3)
        if repetition_ratio < 0.45 or top_repeated_ngram_count >= 6:
            reasons.append("repetitive_asr_text")

    if text and len(tokens) < 4:
        reasons.append("very_short_voiceover")
    if text and duration >= 15 and segment_count <= 1 and len(tokens) < 20:
        reasons.append("single_short_asr_segment_for_video_duration")

    return {
        "is_usable": bool(text) and not reasons,
        "reasons": reasons,
        "word_count": len(tokens),
        "segment_count": segment_count,
        "duration_seconds": round(duration, 2),
        "repetition_3gram_unique_ratio": round(repetition_ratio, 4),
        "top_repeated_3gram_count": top_repeated_ngram_count,
    }


def _voiceover_tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[\u00c0-\u024f]+|[\u4e00-\u9fff]", text.lower())


def _ngram_repetition_metrics(tokens: List[str], ngram_size: int) -> tuple[float, int]:
    if len(tokens) < ngram_size:
        return 1.0, 0
    counts: Dict[tuple[str, ...], int] = {}
    total = len(tokens) - ngram_size + 1
    for index in range(total):
        ngram = tuple(tokens[index : index + ngram_size])
        counts[ngram] = counts.get(ngram, 0) + 1
    return len(counts) / total, max(counts.values()) if counts else 0


def _int_value(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _keywords_from_text(text: str) -> List[str]:
    hashtags = re.findall(r"#([\w\u4e00-\u9fff-]+)", text)
    if hashtags:
        return _dedupe([tag.strip() for tag in hashtags if tag.strip()])[:12]
    words = re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", text.lower())
    stopwords = {"the", "and", "for", "with", "this", "that", "you", "your", "from", "video", "product"}
    return _dedupe([word for word in words if word not in stopwords])[:12]


def _dedupe(values: List[str]) -> List[str]:
    seen = set()
    result = []
    for value in values:
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result


def _list_value(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if value in (None, ""):
        return []
    return [value]


def _float_value(value: Any) -> float:
    number = _float_or_none(value)
    return float(number) if number is not None else 0.0


def _text_for_range(subtitle_ocr: Dict[str, Any], start: float, end: float) -> str:
    lines = []
    for segment in subtitle_ocr.get("segments", []):
        if not isinstance(segment, dict):
            continue
        timestamp = _float_value(segment.get("timestamp"))
        if start <= timestamp <= end:
            text = str(segment.get("text", "") or "").strip()
            if text:
                lines.append(text)
    return "\n".join(_dedupe(lines))


def _voiceover_for_range(voice_asr: Dict[str, Any], start: float, end: float) -> str:
    lines = []
    for segment in voice_asr.get("segments", []):
        if not isinstance(segment, dict):
            continue
        segment_start = _float_value(segment.get("start_time", segment.get("start", 0)))
        segment_end = _float_value(segment.get("end_time", segment.get("end", segment_start)))
        if segment_end >= start and segment_start <= end:
            text = str(segment.get("text", "") or "").strip()
            if text:
                lines.append(text)
    return "\n".join(_dedupe(lines))


def _combined_voiceover(voice_asr: Dict[str, Any]) -> str:
    lines = []
    for segment in voice_asr.get("segments", []):
        if isinstance(segment, dict):
            text = str(segment.get("text", "") or "").strip()
            if text:
                lines.append(text)
    return "\n".join(_dedupe(lines))


def _normalize_narrative_function(value: str) -> str:
    text = value.lower()
    if "hook" in text or "黄金" in value or "开场" in value:
        return "hook"
    if "problem" in text or "pain" in text or "痛点" in value:
        return "problem"
    if "intro" in text or "context" in text or "商品" in value:
        return "product_intro"
    if "demo" in text or "selling" in text or "卖点" in value or "展示" in value:
        return "demo"
    if "proof" in text or "trust" in text or "社会证明" in value:
        return "proof"
    if "cta" in text or "ending" in text or "行动" in value:
        return "cta"
    return text.replace(" ", "_").replace("/", "_") or "unknown"


def _commercial_function_from_timeline(value: str) -> str:
    function = _normalize_narrative_function(value)
    mapping = {
        "hook": "attention_capture",
        "problem": "pain_point",
        "product_intro": "product_context",
        "demo": "feature_demo",
        "proof": "trust_building",
        "cta": "cta",
    }
    return mapping.get(function, "content_development")


def _slugify(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", value.lower()).strip("_")
    return text or "template_001"


def _batch_summary(args: argparse.Namespace, summary: Dict[str, int], results: List[Dict[str, Any]], dry_run: bool) -> Dict[str, Any]:
    status = "completed"
    if summary["failed"] > 0 or summary.get("partial", 0) > 0:
        status = "partial"
    return {
        "status": status,
        "dry_run": dry_run,
        "created_at": iso_now(),
        "manifest": str(Path(args.manifest).resolve()),
        "output_dir": str(Path(args.output).resolve()),
        "summary": summary,
        "results": results,
    }


def print_summary(summary: Dict[str, int]) -> None:
    print("")
    print("Summary:")
    print(f"total={summary['total']}")
    print(f"completed={summary['completed']}")
    print(f"partial={summary['partial']}")
    print(f"failed={summary['failed']}")
    if summary.get("skipped"):
        print(f"skipped={summary['skipped']}")


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def iso_now() -> str:
    return datetime.now().astimezone().replace(microsecond=0).isoformat()


def _safe_rmtree(target: Path, root: Path) -> None:
    target_resolved = target.resolve()
    root_resolved = root.resolve()
    if os.path.commonpath([str(target_resolved), str(root_resolved)]) != str(root_resolved):
        raise ValueError(f"refusing to delete outside output root: {target}")
    shutil.rmtree(target_resolved)


def _float_or_none(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.sample_fps is not None and args.sample_fps <= 0:
        print("--sample-fps must be positive")
        return 2
    target_frames = getattr(args, "target_frames", DEFAULT_TARGET_FRAME_COUNT)
    if target_frames < 1:
        print("--target-frames must be at least 1")
        return 2
    if args.limit is not None and args.limit < 1:
        print("--limit must be at least 1")
        return 2
    result = run_batch(args)
    return 0 if result["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
