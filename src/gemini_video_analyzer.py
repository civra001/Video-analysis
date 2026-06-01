"""Gemini multimodal video analysis with soft dependency handling."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

try:
    from google import genai  # type: ignore
    from google.genai import types  # type: ignore
except ImportError:  # pragma: no cover - exercised through monkeypatch tests.
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]


DEFAULT_GEMINI_MODEL = "gemini-3.1-pro-preview"
DEFAULT_MAX_FRAMES = 5
DEFAULT_GEMINI_TIMEOUT = 120


GEMINI_PROMPT = """
你是一个 TikTok / 短视频带货内容分析专家。

你的任务是基于完整视频、按时长均匀抽取的 5 张关键帧、平台元数据和本地综合分析数据，生成一份可直接服务 director_board_engine 的结构化素材拆解结果。

分析原则：
1. 完整视频是主要依据，5 张抽帧只是视觉锚点；不要只根据抽帧判断全部内容。
2. platform/raw metadata 可用于识别标题、达人、发布时间、播放量、互动率、商品线索和来源链接；不要把平台表现数据写成画面事实。
3. local_analysis 是本地管线给出的结构化证据，包括媒体信息、抽帧时间、初步分镜、hook、产品露出、viral structure 和模板候选；可以参考，但如果与完整视频冲突，以完整视频为准。
4. 分镜按内容功能切分，不要机械按 5 张图切成 5 段。
5. 时间段必须覆盖视频主要内容，尽量无明显空档。
6. voiceover_transcript 必须尽量逐字还原原视频口播，保持原语言，不要改写成总结。
7. 如果听不清，写 "[听不清]"；如果没有口播，写 "[无口播]"；不要编造台词。
8. 不要编造品牌、价格、优惠、库存、销量、官方店铺等信息；只有画面、口播或元数据明确出现时才写。
9. 如果信息不确定，写 "unknown"，并在 warnings 中说明。
10. 输出重点是导演板、分镜和图片 prompt 所需信息；不要生成完整视频理解报告或泛化营销长文。
11. 只输出合法 JSON，不要 Markdown，不要解释。

JSON schema:
{
  "status": "success",
  "creative_summary": {
    "one_sentence": "中文一句话说明卖什么、打什么痛点、怎么转化。",
    "product": "unknown",
    "pain_point": "unknown",
    "conversion_logic": "hook > problem > demo > proof > cta"
  },
  "product_profile": {
    "product_name": "unknown",
    "product_category": "unknown",
    "visual_identity": "Use English. Product appearance for image prompt.",
    "key_features": [],
    "selling_points": [],
    "logo_visible": null,
    "packaging_notes": "unknown"
  },
  "character_profile": {
    "description": "Use English. Character identity and visual consistency prompt.",
    "gender": "unknown",
    "age_range": "unknown",
    "region": "unknown",
    "appearance": "unknown",
    "clothing": "unknown",
    "expression_style": "unknown"
  },
  "scene_profile": {
    "main_scene": "unknown",
    "environment_description": "Use English. Scene consistency prompt.",
    "lighting": "unknown",
    "props": [],
    "background_style": "unknown"
  },
  "visual_style_profile": {
    "format": "vertical | horizontal | square | unknown",
    "shot_rhythm": "fast | moderate | slow | unknown",
    "camera_style": "UGC, handheld, POV, screen recording, tripod, etc.",
    "lighting": "unknown",
    "color_palette": "unknown",
    "visual_texture": "realistic_ugc",
    "is_ugc": true
  },
  "copywriting_profile": {
    "language": "auto",
    "full_voiceover": "完整口播稿。必须尽量逐字还原原视频口播，保持原语言；听不清写 [听不清]，无口播写 [无口播]。",
    "hook": "original hook text or unknown",
    "hook_type": "problem | curiosity | discount | proof | emotional | unknown",
    "subtitles": [],
    "voiceover": "同 full_voiceover，用于兼容旧消费者。",
    "cta": "unknown",
    "selling_points": [],
    "keywords": [],
    "source": "gemini_video",
    "confidence": 0.0
  },
  "storyboard_script": {
    "shots": [
      {
        "shot_id": "shot_01",
        "time_range": "0-3s",
        "start_time": 0.0,
        "end_time": 3.0,
        "duration": 3.0,
        "narrative_function": "hook | problem | product_intro | demo | proof | cta | transition | other",
        "commercial_function": "attention_capture | pain_point | feature_demo | proof | price_anchor | trust_building | urgency | cta | transition",
        "visual_description": "Use English. Describe the visible scene, subject, action, camera, product placement, environment, and on-screen text.",
        "action": "Use English. Main physical action.",
        "shot_type": "wide | medium | close_up | extreme_close_up | pov | screen_recording | mixed | unknown",
        "camera_movement": "static | handheld | pan | tilt | push_in | pull_out | screen_recording | unknown",
        "expression": "unknown",
        "product_visible": false,
        "voiceover": "该分镜对应的原始口播；听不清写 [听不清]，无口播写 [无口播]",
        "subtitle": "",
        "confidence": 0.0
      }
    ]
  },
  "template_candidate": {
    "template_id": "short_slug",
    "title": "Problem-agitation-product-demo-CTA",
    "category": "unknown",
    "hook_pattern": "unknown",
    "structure": ["hook", "problem", "demo", "proof", "cta"],
    "tone": "unknown",
    "recommended_duration": 20
  },
  "warnings": []
}
"""
# Override the legacy prompt above. The previous prompt text was saved with a
# broken encoding and polluted model output with mojibake. Keep the effective
# prompt compact and business-facing.
GEMINI_PROMPT = """
You are a TikTok short-video commerce analyst. Analyze the full video, sampled
frames, platform metadata, OCR text, ASR text, and local pipeline context.

Use the full video as primary evidence. Use sampled frames only as visual
anchors. Do not invent brand, price, discount, inventory, sales, store, or claim
details that are not visible, spoken, written on screen, or present in metadata.
If a fact is uncertain, write "unknown" and add a warning.

Return only valid JSON. No Markdown.

Required JSON schema:
{
  "status": "success",
  "creative_summary": {
    "one_sentence": "One concise Chinese sentence: product, pain point, and conversion mechanism.",
    "product": "unknown",
    "pain_point": "unknown",
    "conversion_logic": "hook > problem > demo > proof > cta"
  },
  "product_profile": {
    "product_name": "unknown",
    "product_category": "unknown",
    "visual_identity": "English visual prompt for product appearance.",
    "key_features": [],
    "selling_points": [],
    "logo_visible": null,
    "packaging_notes": "unknown"
  },
  "character_profile": {
    "description": "English prompt for consistent character identity.",
    "gender": "unknown",
    "age_range": "unknown",
    "region": "unknown",
    "appearance": "unknown",
    "clothing": "unknown",
    "expression_style": "unknown"
  },
  "scene_profile": {
    "main_scene": "unknown",
    "environment_description": "English prompt for scene consistency.",
    "lighting": "unknown",
    "props": [],
    "background_style": "unknown"
  },
  "visual_style_profile": {
    "format": "vertical | horizontal | square | unknown",
    "shot_rhythm": "fast | moderate | slow | unknown",
    "camera_style": "UGC, handheld, POV, screen recording, tripod, etc.",
    "lighting": "unknown",
    "color_palette": "unknown",
    "visual_texture": "realistic_ugc",
    "is_ugc": true
  },
  "copywriting_profile": {
    "language": "auto",
    "full_voiceover": "Original voiceover transcript as closely as possible. Use [unclear] or [no voiceover] when needed.",
    "hook": "original hook text or unknown",
    "hook_type": "problem | curiosity | discount | proof | emotional | unknown",
    "subtitles": [],
    "voiceover": "same as full_voiceover",
    "cta": "unknown",
    "selling_points": [],
    "keywords": [],
    "source": "gemini_video",
    "confidence": 0.0
  },
  "storyboard_script": {
    "shots": [
      {
        "shot_id": "shot_01",
        "time_range": "0-3s",
        "start_time": 0.0,
        "end_time": 3.0,
        "duration": 3.0,
        "narrative_function": "hook | problem | product_intro | demo | proof | cta | transition | other",
        "commercial_function": "attention_capture | pain_point | feature_demo | proof | price_anchor | trust_building | urgency | cta | transition",
        "visual_description": "English description of visible scene, subject, action, product placement, environment, and on-screen text.",
        "action": "English main physical action.",
        "shot_type": "wide | medium | close_up | extreme_close_up | pov | screen_recording | mixed | unknown",
        "camera_movement": "static | handheld | pan | tilt | push_in | pull_out | screen_recording | unknown",
        "expression": "unknown",
        "product_visible": false,
        "voiceover": "voiceover in this shot, [unclear], or [no voiceover]",
        "subtitle": "",
        "confidence": 0.0
      }
    ]
  },
  "template_candidate": {
    "template_id": "short_slug",
    "title": "Problem-agitation-product-demo-CTA",
    "category": "unknown",
    "hook_pattern": "unknown",
    "structure": ["hook", "problem", "demo", "proof", "cta"],
    "tone": "unknown",
    "recommended_duration": 20
  },
  "warnings": []
}
"""


def select_frames_for_gemini(frames: List[Dict[str, Any]], max_frames: int = DEFAULT_MAX_FRAMES) -> List[Dict[str, Any]]:
    """Return all frames when small, otherwise uniformly sample max_frames."""
    if max_frames <= 0:
        return []
    if len(frames) <= max_frames:
        return list(frames)
    if max_frames == 1:
        return [frames[0]]

    last_index = len(frames) - 1
    selected: List[Dict[str, Any]] = []
    used_indexes = set()
    for position in range(max_frames):
        index = round(position * last_index / (max_frames - 1))
        if index in used_indexes:
            continue
        used_indexes.add(index)
        selected.append(frames[index])
    return selected


def analyze_frames_with_gemini(
    frames: List[Dict[str, Any]],
    output_dir: str | Path,
    model: str = DEFAULT_GEMINI_MODEL,
    max_frames: int = DEFAULT_MAX_FRAMES,
    timeout: int = DEFAULT_GEMINI_TIMEOUT,
    api_key: str | None = None,
) -> Dict[str, Any]:
    """Analyze frames with Gemini and return a non-throwing status object."""
    return analyze_video_with_gemini(
        video_path=None,
        frames=frames,
        output_dir=output_dir,
        metadata={},
        ocr_text="",
        model=model,
        max_frames=max_frames,
        timeout=timeout,
        api_key=api_key,
    )


def analyze_video_with_gemini(
    video_path: str | Path | None,
    frames: List[Dict[str, Any]],
    output_dir: str | Path,
    metadata: Dict[str, Any] | None = None,
    ocr_text: str = "",
    model: str = DEFAULT_GEMINI_MODEL,
    max_frames: int = DEFAULT_MAX_FRAMES,
    timeout: int = DEFAULT_GEMINI_TIMEOUT,
    api_key: str | None = None,
) -> Dict[str, Any]:
    """Analyze a video plus evenly sampled frames with Gemini."""
    output_path = Path(output_dir)
    logs_dir = output_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    raw_response_path = logs_dir / "gemini_raw_response.json"

    selected_frames = select_frames_for_gemini(frames, max_frames=max_frames)
    frames_sent = len(selected_frames)
    resolved_video = Path(video_path) if video_path else None
    video_sent = bool(resolved_video and resolved_video.exists() and resolved_video.is_file())

    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return _status("skipped", model=model, frames_sent=0, reason="missing_gemini_api_key", raw_response_path="")
    if genai is None:
        return _status("skipped", model=model, frames_sent=0, reason="google_genai_not_installed", raw_response_path="")
    if not selected_frames and not video_sent:
        return _status("skipped", model=model, frames_sent=0, reason="no_video_or_frames_to_analyze", raw_response_path="")

    try:
        client = _create_client(api_key, timeout)
        contents = _build_contents(resolved_video if video_sent else None, selected_frames, metadata or {}, ocr_text)
        response = _generate_content(client, model, contents)
        raw_text = _response_text(response)
        raw_response_path.write_text(raw_text, encoding="utf-8")

        parsed = _parse_json_response(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError("Gemini response JSON root is not an object.")
        parsed.setdefault("status", "success")

        result = _status(
            "success",
            model=model,
            frames_sent=frames_sent,
            reason="",
            raw_response_path=str(raw_response_path.resolve()),
        )
        result["video_sent"] = video_sent
        result["result"] = parsed
        return result
    except json.JSONDecodeError:
        return _status(
            "failed",
            model=model,
            frames_sent=frames_sent,
            reason="non_json_response",
            raw_response_path=str(raw_response_path.resolve()) if raw_response_path.exists() else "",
        )
    except Exception as exc:
        return _status(
            "failed",
            model=model,
            frames_sent=frames_sent,
            reason=str(exc) or exc.__class__.__name__,
            raw_response_path=str(raw_response_path.resolve()) if raw_response_path.exists() else "",
        )


def _status(status: str, model: str, frames_sent: int, reason: str, raw_response_path: str) -> Dict[str, Any]:
    return {
        "status": status,
        "model": model,
        "frames_sent": frames_sent,
        "reason": reason,
        "raw_response_path": raw_response_path,
    }


def _create_client(api_key: str, timeout: int) -> Any:
    if types is not None and hasattr(types, "HttpOptions"):
        try:
            return genai.Client(  # type: ignore[union-attr]
                api_key=api_key,
                http_options=types.HttpOptions(timeout=timeout * 1000),
            )
        except TypeError:
            pass
    return genai.Client(api_key=api_key)  # type: ignore[union-attr]


def _build_contents(
    video_path: Path | None,
    frames: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    ocr_text: str,
) -> List[Any]:
    del ocr_text
    contents: List[Any] = [
        GEMINI_PROMPT,
        "Video metadata and local analysis JSON:",
        json.dumps(metadata, ensure_ascii=False, indent=2),
    ]
    if video_path is not None:
        contents.append(f"Complete video file: {video_path.name}")
        contents.append(_media_part(video_path, _mime_type(video_path)))
    contents.append("Evenly sampled frames are provided in timestamp order.")
    for frame in frames:
        timestamp = _float_value(frame.get("timestamp"))
        frame_id = str(frame.get("frame_id", "unknown"))
        path = Path(str(frame.get("path", "")))
        contents.append(f"{frame_id} timestamp={timestamp:.2f}s")
        contents.append(_media_part(path, "image/jpeg"))
    return contents


def _media_part(path: Path, mime_type: str) -> Any:
    media_bytes = path.read_bytes()
    if types is not None and hasattr(types, "Part"):
        part = getattr(types, "Part")
        if hasattr(part, "from_bytes"):
            return part.from_bytes(data=media_bytes, mime_type=mime_type)
    return {"mime_type": mime_type, "data": media_bytes}


def _generate_content(client: Any, model: str, contents: List[Any]) -> Any:
    kwargs: Dict[str, Any] = {"model": model, "contents": contents}
    config = _response_config()
    if config is not None:
        kwargs["config"] = config
    try:
        return client.models.generate_content(**kwargs)
    except TypeError:
        kwargs.pop("config", None)
        return client.models.generate_content(**kwargs)


def _response_config() -> Any:
    if types is None or not hasattr(types, "GenerateContentConfig"):
        return None
    try:
        return types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        )
    except TypeError:
        return None


def _response_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if text is not None:
        return str(text).strip()
    if isinstance(response, str):
        return response.strip()
    return json.dumps(response, ensure_ascii=False)


def _parse_json_response(raw_text: str) -> Dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return json.loads(text)


def _mime_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".mov":
        return "video/quicktime"
    if suffix == ".webm":
        return "video/webm"
    return "video/mp4"


def _float_value(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
