import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from input_normalizer import normalize_index, parse_number  # noqa: E402


CSV_FIELDS = [
    "原始链接",
    "标题",
    "达人昵称",
    "商品名称",
    "发布时间",
    "播放量",
    "点赞数",
    "评论数",
    "分享数",
    "下载状态",
    "本地视频路径",
    "分组目录",
    "元数据JSON路径",
    "元数据CSV路径",
    "错误原因",
]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


class InputNormalizerTests(unittest.TestCase):
    def test_success_video_uses_metadata_first(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            group_dir = root / "downloads" / "videos" / "001_demo"
            group_dir.mkdir(parents=True)
            video_path = group_dir / "001_demo.mp4"
            video_path.write_bytes(b"video")
            metadata_path = group_dir / "metadata.json"
            metadata_path.write_text(
                json.dumps(
                    {
                        "source_file": "source.xlsx",
                        "group_dir": "downloads/videos/001_demo",
                        "source_row": {
                            "视频标题": "metadata title",
                            "达人昵称": "metadata creator",
                            "达人粉丝数": "1.2万",
                            "互动率": "8.5%",
                            "TikTok官网视频主页": "https://tiktok.example/video",
                        },
                        "download": {
                            "下载状态": "success",
                            "本地视频路径": "downloads/videos/001_demo/001_demo.mp4",
                            "错误原因": "",
                            "updated_at": "2026-05-21T05:27:34",
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            index_path = root / "download_result.csv"
            output_path = root / "downloads" / "analysis_input_manifest.json"
            write_csv(
                index_path,
                [
                    {
                        "原始链接": "csv-url",
                        "标题": "csv title",
                        "达人昵称": "csv creator",
                        "下载状态": "success",
                        "本地视频路径": "downloads/videos/001_demo/001_demo.mp4",
                        "分组目录": "downloads/videos/001_demo",
                        "元数据JSON路径": "downloads/videos/001_demo/metadata.json",
                    }
                ],
            )

            manifest = normalize_index(str(index_path), str(output_path))
            item = manifest["items"][0]

            self.assertEqual(manifest["summary"]["ready"], 1)
            self.assertEqual(item["status"]["input_status"], "ready")
            self.assertEqual(item["video_meta"]["title"], "metadata title")
            self.assertEqual(item["creator"]["nickname"], "metadata creator")
            self.assertEqual(item["creator"]["followers"], 12000)
            self.assertEqual(item["metrics"]["engagement_rate"], 0.085)
            self.assertEqual(item["source"]["source_file"], "source.xlsx")
            self.assertEqual(item["status"]["updated_at"], "2026-05-21T05:27:34")

    def test_download_failed_is_skipped(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            index_path = root / "download_result.csv"
            output_path = root / "downloads" / "analysis_input_manifest.json"
            write_csv(
                index_path,
                [
                    {
                        "标题": "failed",
                        "下载状态": "failed",
                        "错误原因": "network error",
                    }
                ],
            )

            manifest = normalize_index(str(index_path), str(output_path))
            item = manifest["items"][0]

            self.assertEqual(manifest["summary"]["ready"], 0)
            self.assertEqual(manifest["summary"]["skipped"], 1)
            self.assertEqual(item["status"]["input_status"], "analysis_skipped")
            self.assertEqual(item["status"]["skip_reason"], "download_failed")
            self.assertEqual(item["status"]["error_reason"], "network error")

    def test_missing_local_file_is_skipped(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            index_path = root / "download_result.csv"
            output_path = root / "downloads" / "analysis_input_manifest.json"
            write_csv(
                index_path,
                [
                    {
                        "标题": "missing",
                        "下载状态": "success",
                        "本地视频路径": "downloads/videos/missing.mp4",
                    }
                ],
            )

            manifest = normalize_index(str(index_path), str(output_path))
            item = manifest["items"][0]

            self.assertEqual(item["status"]["input_status"], "analysis_skipped")
            self.assertEqual(item["status"]["skip_reason"], "file_not_found")

    def test_audio_only_mp3_is_skipped(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            group_dir = root / "downloads" / "videos" / "001_audio_only"
            group_dir.mkdir(parents=True)
            audio_path = group_dir / "001_audio_only.mp3"
            audio_path.write_bytes(b"audio")
            index_path = root / "download_result.csv"
            output_path = root / "downloads" / "analysis_input_manifest.json"
            write_csv(
                index_path,
                [
                    {
                        "标题": "audio only",
                        "下载状态": "success",
                        "本地视频路径": "downloads/videos/001_audio_only/001_audio_only.mp3",
                        "分组目录": "downloads/videos/001_audio_only",
                    }
                ],
            )

            manifest = normalize_index(str(index_path), str(output_path))
            item = manifest["items"][0]

            self.assertEqual(manifest["summary"]["ready"], 0)
            self.assertEqual(manifest["summary"]["skipped"], 1)
            self.assertEqual(item["status"]["input_status"], "analysis_skipped")
            self.assertEqual(item["status"]["skip_reason"], "audio_only_no_video")

    def test_video_stream_with_unsupported_extension_is_skipped_as_format(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            group_dir = root / "downloads" / "videos" / "001_video_mkv"
            group_dir.mkdir(parents=True)
            video_path = group_dir / "001_video_mkv.mkv"
            video_path.write_bytes(b"video")
            index_path = root / "download_result.csv"
            output_path = root / "downloads" / "analysis_input_manifest.json"
            write_csv(
                index_path,
                [
                    {
                        "标题": "unsupported container",
                        "下载状态": "success",
                        "本地视频路径": "downloads/videos/001_video_mkv/001_video_mkv.mkv",
                        "分组目录": "downloads/videos/001_video_mkv",
                    }
                ],
            )

            with patch(
                "input_normalizer.probe_media",
                return_value={
                    "has_video": True,
                    "has_audio": True,
                    "duration": 10,
                    "resolution": "1080x1920",
                    "fps": 30,
                },
            ):
                manifest = normalize_index(str(index_path), str(output_path))
            item = manifest["items"][0]

            self.assertEqual(manifest["summary"]["ready"], 0)
            self.assertEqual(manifest["summary"]["skipped"], 1)
            self.assertEqual(item["status"]["input_status"], "analysis_skipped")
            self.assertEqual(item["status"]["skip_reason"], "unsupported_media_format")
            self.assertEqual(item["media"]["has_audio"], True)
            self.assertEqual(item["media"]["resolution"], "1080x1920")

    def test_number_formats(self):
        self.assertEqual(parse_number("85M"), 85000000)
        self.assertEqual(parse_number("1.2万"), 12000)
        self.assertEqual(parse_number("8.5%"), 0.085)
        self.assertEqual(parse_number("85,000"), 85000)

    def test_missing_metadata_json_does_not_block_ready_item(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            group_dir = root / "downloads" / "videos" / "001_demo"
            group_dir.mkdir(parents=True)
            video_path = group_dir / "001_demo.mp4"
            video_path.write_bytes(b"video")
            index_path = root / "download_result.csv"
            output_path = root / "downloads" / "analysis_input_manifest.json"
            write_csv(
                index_path,
                [
                    {
                        "标题": "csv title",
                        "达人昵称": "csv creator",
                        "下载状态": "success",
                        "本地视频路径": "downloads/videos/001_demo/001_demo.mp4",
                        "元数据JSON路径": "downloads/videos/001_demo/missing_metadata.json",
                    }
                ],
            )

            manifest = normalize_index(str(index_path), str(output_path))
            item = manifest["items"][0]

            self.assertEqual(item["status"]["input_status"], "ready")
            self.assertEqual(item["video_meta"]["title"], "csv title")
            self.assertEqual(item["status"]["metadata_error"], "metadata_json_missing")


if __name__ == "__main__":
    unittest.main()
