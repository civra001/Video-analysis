"""Normalize downloaded viral-video records into analysis input manifests."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}
AUDIO_ONLY_EXTENSIONS = {".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg"}
MEDIA_PROBE_TIMEOUT_SECONDS = 10

CSV_FIELD_MAP = {
    "原始链接": ("source", "original_url"),
    "标题": ("video_meta", "title"),
    "达人昵称": ("creator", "nickname"),
    "商品名称": ("product", "product_name"),
    "发布时间": ("video_meta", "publish_time"),
    "播放量": ("metrics", "play_count"),
    "点赞数": ("metrics", "like_count"),
    "评论数": ("metrics", "comment_count"),
    "分享数": ("metrics", "share_count"),
    "下载状态": ("media", "download_status"),
    "本地视频路径": ("media", "local_video_path"),
    "分组目录": ("metadata_files", "group_dir"),
    "元数据JSON路径": ("metadata_files", "metadata_json_path"),
    "元数据CSV路径": ("metadata_files", "metadata_csv_path"),
    "错误原因": ("status", "error_reason"),
}

SOURCE_ROW_FIELD_MAP = {
    "视频标题": ("video_meta", "title"),
    "视频时长": ("video_meta", "video_duration_raw"),
    "达人头像": ("creator", "avatar_url"),
    "达人昵称": ("creator", "nickname"),
    "国家/地区": ("creator", "country"),
    "达人ID": ("creator", "creator_id"),
    "达人分类": ("creator", "category"),
    "达人粉丝数": ("creator", "followers"),
    "发布时间": ("video_meta", "publish_time"),
    "播放量": ("metrics", "play_count"),
    "点赞数": ("metrics", "like_count"),
    "评论数": ("metrics", "comment_count"),
    "互动率": ("metrics", "engagement_rate"),
    "FastMoss达人详情页": ("video_meta", "fastmoss_creator_url"),
    "TikTok官网达人主页": ("creator", "profile_url"),
    "TikTok官网视频主页": ("source", "original_url"),
    "FastMoss视频详情页": ("video_meta", "fastmoss_video_url"),
}

STANDARD_FIELD_MAP = {
    "原始链接": ("source", "original_url"),
    "标题": ("video_meta", "title"),
    "达人昵称": ("creator", "nickname"),
    "商品名称": ("product", "product_name"),
    "发布时间": ("video_meta", "publish_time"),
    "播放量": ("metrics", "play_count"),
    "点赞数": ("metrics", "like_count"),
    "评论数": ("metrics", "comment_count"),
    "分享数": ("metrics", "share_count"),
}

DOWNLOAD_FIELD_MAP = {
    "下载状态": ("media", "download_status"),
    "本地视频路径": ("media", "local_video_path"),
    "错误原因": ("status", "error_reason"),
}

NUMERIC_FIELDS = {
    ("metrics", "play_count"),
    ("metrics", "like_count"),
    ("metrics", "comment_count"),
    ("metrics", "share_count"),
    ("metrics", "engagement_rate"),
    ("creator", "followers"),
}


def empty_item(row_number: int, width: int, index_csv_path: str) -> Dict[str, Any]:
    serial = str(row_number).zfill(width)
    return {
        "analysis_task_id": f"analysis_task_{serial}",
        "video_id": f"video_{serial}",
        "source": {
            "platform": "tiktok",
            "original_url": "",
            "source_type": "local_file",
            "source_file": "",
            "source_row_index": row_number,
        },
        "media": {
            "local_video_path": "",
            "media_type": "video",
            "download_status": "",
            "duration": None,
            "resolution": None,
            "fps": None,
            "has_audio": None,
        },
        "creator": {
            "nickname": "",
            "creator_id": "",
            "profile_url": "",
            "avatar_url": "",
            "country": "",
            "category": "",
            "followers": None,
        },
        "video_meta": {
            "title": "",
            "publish_time": "",
            "video_duration_raw": "",
            "fastmoss_video_url": "",
            "fastmoss_creator_url": "",
        },
        "metrics": {
            "play_count": None,
            "like_count": None,
            "comment_count": None,
            "share_count": None,
            "engagement_rate": None,
        },
        "product": {
            "product_name": "",
            "product_category": "",
            "product_keywords": [],
        },
        "metadata_files": {
            "group_dir": "",
            "metadata_json_path": "",
            "metadata_csv_path": "",
            "index_csv_path": index_csv_path,
        },
        "analysis_config": {
            "language": "auto",
            "ocr_enabled": False,
            "asr_enabled": True,
            "shot_segmentation_enabled": True,
            "product_detection_enabled": True,
            "hook_detection_enabled": True,
            "target_output": "creative_analysis",
        },
        "status": {
            "input_status": "analysis_skipped",
            "error_reason": "",
            "skip_reason": "",
        },
    }


def set_nested(item: Dict[str, Any], path: Tuple[str, str], value: Any) -> None:
    section, key = path
    if value is None:
        return
    if isinstance(value, str):
        value = value.strip()
    if value == "":
        return
    item[section][key] = value


def apply_mapping(item: Dict[str, Any], data: Dict[str, Any], mapping: Dict[str, Tuple[str, str]]) -> None:
    for source_key, target_path in mapping.items():
        if source_key in data:
            set_nested(item, target_path, data.get(source_key))


def parse_number(value: Any) -> Optional[float | int]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return value

    text = str(value).strip()
    if not text or text.lower() in {"na", "n/a", "none", "null", "-", "--"}:
        return None

    text = text.replace(",", "").replace("，", "").replace(" ", "")
    text = text.replace("+", "")
    is_percent = text.endswith("%") or text.endswith("％")
    if is_percent:
        text = text[:-1]

    multiplier = 1.0
    unit_multipliers = [
        ("万", 10_000),
        ("w", 10_000),
        ("W", 10_000),
        ("亿", 100_000_000),
        ("k", 1_000),
        ("K", 1_000),
        ("m", 1_000_000),
        ("M", 1_000_000),
        ("b", 1_000_000_000),
        ("B", 1_000_000_000),
    ]
    for unit, factor in unit_multipliers:
        if text.endswith(unit):
            multiplier = factor
            text = text[: -len(unit)]
            break

    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None

    try:
        number = float(match.group(0)) * multiplier
    except ValueError:
        return None

    if is_percent:
        number = number / 100

    if number.is_integer() and not is_percent:
        return int(number)
    return number


def clean_numeric_fields(item: Dict[str, Any]) -> None:
    for section, key in NUMERIC_FIELDS:
        item[section][key] = parse_number(item[section].get(key))


def read_csv_rows(index_path: Path) -> List[Dict[str, Any]]:
    last_error: Optional[Exception] = None
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            with index_path.open("r", encoding=encoding, newline="") as handle:
                return list(csv.DictReader(handle))
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error:
        raise last_error
    return []


def resolve_path(path_value: str, base_dir: Path) -> Path:
    path = Path(path_value.strip().strip('"'))
    if path.is_absolute():
        return path
    return base_dir / path


def load_metadata(metadata_path: str, base_dir: Path) -> Tuple[Dict[str, Any], str]:
    if not metadata_path:
        return {}, ""

    resolved = resolve_path(metadata_path, base_dir)
    try:
        with resolved.open("r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return {}, "metadata_json_not_object"
        return data, ""
    except FileNotFoundError:
        return {}, "metadata_json_missing"
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}, "metadata_json_read_failed"


def apply_metadata(item: Dict[str, Any], metadata: Dict[str, Any]) -> None:
    source_file = metadata.get("source_file")
    if source_file:
        set_nested(item, ("source", "source_file"), source_file)

    group_dir = metadata.get("group_dir")
    if group_dir:
        set_nested(item, ("metadata_files", "group_dir"), group_dir)

    standard_fields = metadata.get("standard_fields")
    if isinstance(standard_fields, dict):
        apply_mapping(item, standard_fields, STANDARD_FIELD_MAP)

    source_row = metadata.get("source_row")
    if isinstance(source_row, dict):
        apply_mapping(item, source_row, SOURCE_ROW_FIELD_MAP)

    download = metadata.get("download")
    if isinstance(download, dict):
        apply_mapping(item, download, DOWNLOAD_FIELD_MAP)
        updated_at = download.get("updated_at")
        if updated_at:
            item["status"]["updated_at"] = str(updated_at).strip()


def infer_metadata_json_path(item: Dict[str, Any]) -> str:
    metadata_json_path = item["metadata_files"].get("metadata_json_path", "")
    if metadata_json_path:
        return metadata_json_path

    group_dir = item["metadata_files"].get("group_dir", "")
    if not group_dir:
        return ""
    return str(Path(group_dir) / "metadata.json")


def parse_fraction(value: Any) -> Optional[float]:
    if not value:
        return None
    text = str(value)
    if "/" not in text:
        return parse_number(text)
    numerator, denominator = text.split("/", 1)
    try:
        denominator_value = float(denominator)
        if denominator_value == 0:
            return None
        return float(numerator) / denominator_value
    except ValueError:
        return None


def probe_media(path: Path) -> Optional[Dict[str, Any]]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None

    command = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height,avg_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=MEDIA_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    if result.returncode != 0:
        return None

    try:
        data = json.loads(result.stdout or "{}")
    except json.JSONDecodeError:
        return None

    streams = data.get("streams")
    if not isinstance(streams, list):
        return None

    video_stream = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    has_audio = any(stream.get("codec_type") == "audio" for stream in streams)
    probe = {
        "has_video": video_stream is not None,
        "has_audio": has_audio,
        "duration": None,
        "resolution": None,
        "fps": None,
    }

    duration = data.get("format", {}).get("duration")
    if duration is not None:
        probe["duration"] = parse_number(duration)

    if video_stream:
        width = video_stream.get("width")
        height = video_stream.get("height")
        if width and height:
            probe["resolution"] = f"{width}x{height}"
        probe["fps"] = parse_fraction(video_stream.get("avg_frame_rate"))

    return probe


def apply_media_probe(item: Dict[str, Any], probe: Optional[Dict[str, Any]]) -> None:
    if not probe:
        return
    item["media"]["has_audio"] = bool(probe.get("has_audio"))
    if probe.get("duration") is not None:
        item["media"]["duration"] = probe["duration"]
    if probe.get("resolution"):
        item["media"]["resolution"] = probe["resolution"]
    if probe.get("fps") is not None:
        item["media"]["fps"] = probe["fps"]


def validate_media(item: Dict[str, Any], base_dir: Path) -> None:
    download_status = str(item["media"].get("download_status", "")).strip().lower()
    local_video_path = str(item["media"].get("local_video_path", "")).strip()

    skip_reason = ""
    if download_status != "success":
        skip_reason = "download_failed"
    elif not local_video_path:
        skip_reason = "missing_local_video_path"
    else:
        resolved_video_path = resolve_path(local_video_path, base_dir)
        suffix = resolved_video_path.suffix.lower()
        if not resolved_video_path.exists():
            skip_reason = "file_not_found"
        elif not resolved_video_path.is_file():
            skip_reason = "file_not_found"
        elif resolved_video_path.stat().st_size <= 0:
            skip_reason = "empty_file"
        else:
            probe = probe_media(resolved_video_path)
            apply_media_probe(item, probe)
            if probe and not probe.get("has_video"):
                skip_reason = "audio_only_no_video" if probe.get("has_audio") else "unsupported_media_format"
            elif probe and suffix not in SUPPORTED_VIDEO_EXTENSIONS:
                skip_reason = "unsupported_media_format"
            elif not probe and suffix in AUDIO_ONLY_EXTENSIONS:
                skip_reason = "audio_only_no_video"
            elif not probe and suffix not in SUPPORTED_VIDEO_EXTENSIONS:
                skip_reason = "unsupported_media_format"

    if skip_reason:
        item["status"]["input_status"] = "analysis_skipped"
        item["status"]["skip_reason"] = skip_reason
        if not item["status"].get("error_reason"):
            item["status"]["error_reason"] = skip_reason
    else:
        item["status"]["input_status"] = "ready"
        item["status"]["skip_reason"] = ""


def normalize_row(
    row: Dict[str, Any],
    row_number: int,
    total_width: int,
    index_csv_label: str,
    base_dir: Path,
) -> Tuple[Dict[str, Any], bool]:
    item = empty_item(row_number, total_width, index_csv_label)

    apply_mapping(item, row, CSV_FIELD_MAP)
    metadata_json_path = infer_metadata_json_path(item)
    if metadata_json_path:
        item["metadata_files"]["metadata_json_path"] = metadata_json_path

    metadata, metadata_error = load_metadata(metadata_json_path, base_dir)
    metadata_loaded = bool(metadata)
    if metadata_loaded:
        apply_metadata(item, metadata)

    clean_numeric_fields(item)
    validate_media(item, base_dir)

    if metadata_error and not item["status"].get("metadata_error"):
        item["status"]["metadata_error"] = metadata_error

    return item, metadata_loaded


def build_manifest(
    rows: Iterable[Dict[str, Any]],
    index_csv_label: str,
    output_path: Path,
    download_root: str,
    base_dir: Path,
) -> Dict[str, Any]:
    rows_list = list(rows)
    now = datetime.now().astimezone().replace(microsecond=0)
    total_width = max(3, len(str(len(rows_list))))
    items: List[Dict[str, Any]] = []
    failed = 0

    for row_number, row in enumerate(rows_list, start=1):
        try:
            item, _ = normalize_row(row, row_number, total_width, index_csv_label, base_dir)
        except Exception as exc:  # Keep a bad row from breaking the whole batch.
            failed += 1
            item = empty_item(row_number, total_width, index_csv_label)
            item["status"]["input_status"] = "analysis_skipped"
            item["status"]["skip_reason"] = "normalization_failed"
            item["status"]["error_reason"] = f"normalization_failed: {exc}"
        items.append(item)

    ready = sum(1 for item in items if item["status"]["input_status"] == "ready")
    skipped = sum(1 for item in items if item["status"]["input_status"] == "analysis_skipped")

    return {
        "batch_id": f"batch_{now.strftime('%Y%m%d_%H%M%S')}",
        "created_at": now.isoformat(),
        "source": {
            "index_csv_path": index_csv_label,
            "download_root": download_root,
        },
        "summary": {
            "total": len(items),
            "ready": ready,
            "skipped": skipped,
            "failed": failed,
        },
        "items": items,
    }


def normalize_index(index_path: str, output_path: str, download_root: str = "downloads/videos") -> Dict[str, Any]:
    index = Path(index_path)
    output = Path(output_path)
    base_dir = index.parent if index.parent != Path("") else Path(".")

    rows = read_csv_rows(index)
    manifest = build_manifest(rows, index_path, output, download_root, base_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize downloaded videos into analysis input manifest.")
    parser.add_argument("--index", default="download_result.csv", help="Path to download_result.csv")
    parser.add_argument(
        "--output",
        default="downloads/analysis_input_manifest.json",
        help="Output manifest JSON path",
    )
    parser.add_argument("--download-root", default="downloads/videos", help="Download root recorded in manifest")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print("Normalize analysis input")
    print(f"Index: {args.index}")

    try:
        manifest = normalize_index(args.index, args.output, args.download_root)
    except FileNotFoundError:
        print(f"Error: index CSV not found: {args.index}")
        return 1
    except OSError as exc:
        print(f"Error: {exc}")
        return 1

    summary = manifest["summary"]
    print(f"Total: {summary['total']}")
    print(f"Ready: {summary['ready']}")
    print(f"Skipped: {summary['skipped']}")
    if summary["failed"]:
        print(f"Failed: {summary['failed']}")
    print(f"Output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
