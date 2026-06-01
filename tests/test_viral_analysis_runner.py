import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import viral_analysis_runner as runner  # noqa: E402
from shot_segmenter import fallback_shots  # noqa: E402


def make_item(task_id, video_path, status="ready", ocr_enabled=False, asr_enabled=False):
    return {
        "analysis_task_id": task_id,
        "video_id": task_id.replace("analysis_task", "video"),
        "source": {"original_url": "https://example.test/video"},
        "media": {"local_video_path": str(video_path), "download_status": "success"},
        "creator": {"nickname": "creator", "category": "beauty"},
        "video_meta": {"title": "wow product demo"},
        "metrics": {"play_count": 1000},
        "product": {"product_name": ""},
        "metadata_files": {"metadata_json_path": "metadata.json"},
        "analysis_config": {"language": "auto", "ocr_enabled": ocr_enabled, "asr_enabled": asr_enabled},
        "status": {"input_status": status, "skip_reason": "" if status == "ready" else "audio_only_no_video"},
    }


def write_manifest(path, items):
    data = {"batch_id": "batch_test", "created_at": "2026-05-21T00:00:00", "source": {}, "summary": {}, "items": items}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def make_test_video(path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise unittest.SkipTest("ffmpeg not available")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=160x120:rate=10",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=channel_layout=mono:sample_rate=16000",
        "-t",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-shortest",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise unittest.SkipTest(f"ffmpeg test video generation failed: {result.stderr}")


class ViralAnalysisRunnerTests(unittest.TestCase):
    def test_manifest_reading(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = Path(temp_dir) / "manifest.json"
            write_manifest(manifest_path, [])

            manifest = runner.load_manifest(manifest_path)

            self.assertEqual(manifest["batch_id"], "batch_test")
            self.assertEqual(runner.ready_items(manifest), [])

    def test_skipped_item_is_not_processed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest_path = root / "manifest.json"
            output_dir = root / "analysis"
            write_manifest(manifest_path, [make_item("analysis_task_001", root / "video.mp4", status="analysis_skipped")])
            args = Namespace(manifest=str(manifest_path), output=str(output_dir), limit=None, overwrite=False, sample_fps=1, dry_run=False)

            batch = runner.run_batch(args)

            self.assertEqual(batch["summary"]["total"], 0)
            self.assertFalse((output_dir / "analysis_task_001").exists())

    def test_file_not_found_task_failed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest_path = root / "manifest.json"
            output_dir = root / "analysis"
            write_manifest(manifest_path, [make_item("analysis_task_001", root / "missing.mp4")])
            args = Namespace(manifest=str(manifest_path), output=str(output_dir), limit=None, overwrite=True, sample_fps=1, dry_run=False)

            batch = runner.run_batch(args)
            result = json.loads((output_dir / "analysis_task_001" / "analysis_result.json").read_text(encoding="utf-8"))

            self.assertEqual(batch["summary"]["failed"], 1)
            self.assertEqual(result["analysis_meta"]["result_status"], "failed")
            self.assertEqual(result["analysis_meta"]["error_reason"], "file_not_found")

    def test_analysis_task_and_result_json_created(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "video.mp4"
            make_test_video(video_path)
            manifest_path = root / "manifest.json"
            output_dir = root / "analysis"
            write_manifest(manifest_path, [make_item("analysis_task_001", video_path)])
            args = Namespace(manifest=str(manifest_path), output=str(output_dir), limit=None, overwrite=True, sample_fps=1, dry_run=False)

            runner.run_batch(args)
            task_path = output_dir / "analysis_task_001" / "analysis_task.json"
            result_path = output_dir / "analysis_task_001" / "analysis_result.json"
            result = json.loads(result_path.read_text(encoding="utf-8"))

            self.assertTrue(task_path.exists())
            self.assertTrue(result_path.exists())
            for key in runner.REQUIRED_RESULT_KEYS:
                self.assertIn(key, result)
            self.assertEqual(result["analysis_meta"]["schema_version"], runner.DIRECTOR_BOARD_SCHEMA_VERSION)
            self.assertEqual(result["analysis_meta"]["pipeline"]["gemini_analysis"]["status"], "skipped")
            self.assertEqual(result["analysis_meta"]["pipeline"]["gemini_analysis"]["reason"], "gemini_disabled")
            self.assertIn(result["analysis_meta"]["result_status"], {"completed", "partial"})
            self.assertIn("shots", result["storyboard_script"])
            self.assertIn("product_name", result["product_profile"])
            self.assertIn("main_scene", result["scene_profile"])

    def test_default_sampling_uses_5_even_frames(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "video.mp4"
            make_test_video(video_path)
            manifest_path = root / "manifest.json"
            output_dir = root / "analysis"
            write_manifest(manifest_path, [make_item("analysis_task_001", video_path)])
            args = runner.parse_args(["--manifest", str(manifest_path), "--output", str(output_dir), "--overwrite"])

            runner.run_batch(args)
            result = json.loads((output_dir / "analysis_task_001" / "analysis_result.json").read_text(encoding="utf-8"))

            self.assertIsNone(args.sample_fps)
            self.assertEqual(args.target_frames, 5)
            frame_sampling = result["analysis_meta"]["pipeline"]["frame_sampling"]
            self.assertEqual(frame_sampling["sample_mode"], "even_count")
            self.assertEqual(frame_sampling["target_frame_count"], 5)
            self.assertEqual(frame_sampling["frame_count"], 5)

    def test_shot_segmentation_fallback_generates_shots(self):
        shots = fallback_shots(12.0, [])

        self.assertGreaterEqual(len(shots), 3)
        self.assertEqual(shots[0]["start_time"], 0.0)
        self.assertEqual(shots[-1]["end_time"], 12.0)

    def test_ocr_disabled_by_design_does_not_fail(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "video.mp4"
            make_test_video(video_path)
            manifest_path = root / "manifest.json"
            output_dir = root / "analysis"
            write_manifest(manifest_path, [make_item("analysis_task_001", video_path, ocr_enabled=True)])
            args = Namespace(manifest=str(manifest_path), output=str(output_dir), limit=None, overwrite=True, sample_fps=1, dry_run=False)

            runner.run_batch(args)
            result = json.loads((output_dir / "analysis_task_001" / "analysis_result.json").read_text(encoding="utf-8"))

            self.assertEqual(result["analysis_meta"]["pipeline"]["subtitle_ocr"]["status"], "skipped")
            self.assertEqual(result["analysis_meta"]["pipeline"]["subtitle_ocr"]["reason"], "ocr_disabled_by_design")
            self.assertEqual(result["analysis_meta"]["pipeline"]["voice_asr"]["status"], "skipped")
            self.assertIn(result["analysis_meta"]["result_status"], {"completed", "partial"})

    def test_ocr_runtime_available_still_does_not_write_subtitles(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "video.mp4"
            make_test_video(video_path)
            manifest_path = root / "manifest.json"
            output_dir = root / "analysis"
            write_manifest(manifest_path, [make_item("analysis_task_001", video_path, ocr_enabled=True)])
            args = Namespace(manifest=str(manifest_path), output=str(output_dir), limit=None, overwrite=True, sample_fps=1, dry_run=False)

            with patch("video_analyzer.paddle_ocr_runtime_available", return_value=True):
                runner.run_batch(args)
            result = json.loads((output_dir / "analysis_task_001" / "analysis_result.json").read_text(encoding="utf-8"))

            self.assertEqual(result["analysis_meta"]["pipeline"]["subtitle_ocr"]["status"], "skipped")
            self.assertEqual(result["analysis_meta"]["pipeline"]["subtitle_ocr"]["segment_count"], 0)
            self.assertEqual(result["copywriting_profile"]["subtitles"], [])

    def test_voice_asr_populates_copywriting_and_shot_voiceover(self):
        fake_asr = {
            "status": "success",
            "reason": "",
            "provider": "faster_whisper",
            "model": "tiny",
            "language": "en",
            "segment_count": 1,
            "combined_text": "This is the product hook.",
            "segments": [
                {
                    "segment_id": "asr_0001",
                    "start_time": 0.0,
                    "end_time": 1.0,
                    "text": "This is the product hook.",
                    "confidence": 0.9,
                }
            ],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "video.mp4"
            make_test_video(video_path)
            manifest_path = root / "manifest.json"
            output_dir = root / "analysis"
            write_manifest(manifest_path, [make_item("analysis_task_001", video_path, asr_enabled=True)])
            args = runner.parse_args(["--manifest", str(manifest_path), "--output", str(output_dir), "--overwrite", "--asr-model", "tiny"])

            with patch.object(runner, "run_voice_asr", return_value=fake_asr):
                runner.run_batch(args)
            result = json.loads((output_dir / "analysis_task_001" / "analysis_result.json").read_text(encoding="utf-8"))

            self.assertEqual(result["analysis_meta"]["pipeline"]["voice_asr"]["status"], "success")
            self.assertEqual(result["analysis_meta"]["pipeline"]["voice_asr"]["provider"], "faster_whisper")
            self.assertEqual(result["analysis_meta"]["pipeline"]["voice_asr"]["model"], "tiny")
            self.assertEqual(result["analysis_meta"]["pipeline"]["voice_asr"]["language"], "en")
            self.assertEqual(result["analysis_meta"]["pipeline"]["voice_asr"]["segment_count"], 1)
            self.assertEqual(result["analysis_meta"]["pipeline"]["voice_asr"]["text_char_count"], 25)
            self.assertEqual(result["copywriting_profile"]["source"], "asr")
            self.assertEqual(result["copywriting_profile"]["full_voiceover"], "This is the product hook.")
            self.assertEqual(result["storyboard_script"]["shots"][0]["voiceover"], "This is the product hook.")

    def test_low_confidence_asr_is_withheld_from_storyboard_voiceover(self):
        repeated_text = " ".join(["I don't want this I don't want this"] * 12)
        fake_asr = {
            "status": "success",
            "reason": "",
            "provider": "faster_whisper",
            "model": "tiny.en",
            "language": "en",
            "segment_count": 1,
            "combined_text": repeated_text,
            "segments": [
                {
                    "segment_id": "asr_0001",
                    "start_time": 0.0,
                    "end_time": 1.0,
                    "text": repeated_text,
                    "confidence": 0.8,
                }
            ],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "video.mp4"
            make_test_video(video_path)
            manifest_path = root / "manifest.json"
            output_dir = root / "analysis"
            write_manifest(manifest_path, [make_item("analysis_task_001", video_path, asr_enabled=True)])
            args = runner.parse_args(["--manifest", str(manifest_path), "--output", str(output_dir), "--overwrite", "--asr-model", "tiny.en"])

            with patch.object(runner, "run_voice_asr", return_value=fake_asr):
                runner.run_batch(args)
            result = json.loads((output_dir / "analysis_task_001" / "analysis_result.json").read_text(encoding="utf-8"))

            warning_codes = [warning["code"] for warning in result["risks_and_warnings"]]
            self.assertEqual(result["copywriting_profile"]["source"], "asr_low_confidence")
            self.assertEqual(result["copywriting_profile"]["full_voiceover"], repeated_text)
            self.assertFalse(result["copywriting_profile"]["voiceover_quality"]["is_usable"])
            self.assertIn("repetitive_asr_text", result["copywriting_profile"]["voiceover_quality"]["reasons"])
            self.assertEqual(result["storyboard_script"]["shots"][0]["voiceover"], "")
            self.assertIn("voiceover_low_confidence", warning_codes)

    def test_limit_is_applied_to_ready_items(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "video.mp4"
            make_test_video(video_path)
            manifest_path = root / "manifest.json"
            output_dir = root / "analysis"
            write_manifest(
                manifest_path,
                [
                    make_item("analysis_task_001", video_path),
                    make_item("analysis_task_002", video_path),
                    make_item("analysis_task_003", video_path, status="analysis_skipped"),
                ],
            )
            args = Namespace(manifest=str(manifest_path), output=str(output_dir), limit=1, overwrite=True, sample_fps=1, dry_run=False)

            batch = runner.run_batch(args)

            self.assertEqual(batch["summary"]["total"], 1)
            self.assertTrue((output_dir / "analysis_task_001").exists())
            self.assertFalse((output_dir / "analysis_task_002").exists())

    def test_enabled_gemini_missing_key_does_not_fail_task(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "video.mp4"
            make_test_video(video_path)
            manifest_path = root / "manifest.json"
            output_dir = root / "analysis"
            write_manifest(manifest_path, [make_item("analysis_task_001", video_path)])
            args = runner.parse_args(
                [
                    "--manifest",
                    str(manifest_path),
                    "--output",
                    str(output_dir),
                    "--overwrite",
                    "--enable-gemini",
                ]
            )

            with patch.dict(os.environ, {}, clear=True):
                batch = runner.run_batch(args)
            result = json.loads((output_dir / "analysis_task_001" / "analysis_result.json").read_text(encoding="utf-8"))

            self.assertEqual(batch["summary"]["failed"], 0)
            self.assertEqual(result["analysis_meta"]["pipeline"]["gemini_analysis"]["status"], "skipped")
            self.assertEqual(result["analysis_meta"]["pipeline"]["gemini_analysis"]["reason"], "missing_gemini_api_key")
            self.assertIn(result["analysis_meta"]["result_status"], {"completed", "partial"})

    def test_enabled_gemini_receives_raw_metadata_and_local_analysis(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "video.mp4"
            make_test_video(video_path)
            metadata_path = root / "metadata.json"
            metadata_path.write_text(
                json.dumps(
                    {
                        "source_file": "hot_video.xlsx",
                        "link_column": "TikTok官网视频主页",
                        "group_dir": str(root),
                        "source_row": {
                            "视频标题": "metadata title",
                            "达人昵称": "metadata creator",
                            "播放量": "309",
                            "互动率": "1.61%",
                        },
                        "standard_fields": {
                            "原始链接": "https://example.test/video",
                            "标题": "metadata title",
                        },
                        "download": {
                            "下载状态": "success",
                            "本地视频路径": str(video_path),
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            item = make_item("analysis_task_001", video_path)
            item["metadata_files"]["metadata_json_path"] = str(metadata_path)
            item["metadata_files"]["metadata_csv_path"] = str(root / "metadata.csv")
            manifest_path = root / "manifest.json"
            output_dir = root / "analysis"
            write_manifest(manifest_path, [item])
            args = runner.parse_args(
                [
                    "--manifest",
                    str(manifest_path),
                    "--output",
                    str(output_dir),
                    "--overwrite",
                    "--enable-gemini",
                ]
            )
            captured = {}

            def fake_analyze_video_with_gemini(**kwargs):
                captured["metadata"] = kwargs["metadata"]
                return {
                    "status": "success",
                    "model": kwargs["model"],
                    "frames_sent": len(kwargs["frames"]),
                    "reason": "",
                    "raw_response_path": "",
                    "result": {"status": "success", "shot_script": []},
                }

            with patch.object(runner, "analyze_video_with_gemini", fake_analyze_video_with_gemini):
                batch = runner.run_batch(args)

            metadata = captured["metadata"]
            raw_metadata = metadata["raw_metadata"]
            local_analysis = metadata["local_analysis"]

            self.assertEqual(batch["summary"]["failed"], 0)
            self.assertEqual(raw_metadata["status"], "success")
            self.assertEqual(raw_metadata["source_row"]["视频标题"], "metadata title")
            self.assertEqual(raw_metadata["metadata_csv_path"], str(root / "metadata.csv"))
            for key in (
                "media_info",
                "frame_sampling",
                "subtitle_ocr",
                "shot_segmentation",
                "storyboard_script",
                "hook_analysis",
                "product_exposure",
                "viral_structure",
                "template_candidate",
            ):
                self.assertIn(key, local_analysis)

    def test_local_only_result_is_marked_low_reference_value(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "video.mp4"
            make_test_video(video_path)
            manifest_path = root / "manifest.json"
            output_dir = root / "analysis"
            write_manifest(manifest_path, [make_item("analysis_task_001", video_path)])
            args = runner.parse_args(["--manifest", str(manifest_path), "--output", str(output_dir), "--overwrite"])

            batch = runner.run_batch(args)
            result = json.loads((output_dir / "analysis_task_001" / "analysis_result.json").read_text(encoding="utf-8"))
            warning_codes = [warning["code"] for warning in result["risks_and_warnings"]]

            self.assertEqual(batch["status"], "partial")
            self.assertEqual(result["analysis_meta"]["result_status"], "partial")
            self.assertEqual(result["analysis_meta"]["error_reason"], "low_reference_value")
            self.assertFalse(result["analysis_meta"]["reference_quality"]["is_reference_quality"])
            self.assertIn("low_reference_value", warning_codes)

    def test_gemini_payload_overrides_business_fields(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "video.mp4"
            make_test_video(video_path)
            manifest_path = root / "manifest.json"
            output_dir = root / "analysis"
            write_manifest(manifest_path, [make_item("analysis_task_001", video_path)])
            args = runner.parse_args(["--manifest", str(manifest_path), "--output", str(output_dir), "--overwrite", "--enable-gemini"])

            def fake_analyze_video_with_gemini(**kwargs):
                return {
                    "status": "success",
                    "model": kwargs["model"],
                    "frames_sent": len(kwargs["frames"]),
                    "reason": "",
                    "raw_response_path": "",
                    "result": {
                        "status": "success",
                        "creative_summary": {
                            "one_sentence": "这条视频用口腔护理误区做开场，再引出口腔产品解决方案。",
                            "product": "mouthwash",
                            "pain_point": "wrong brushing and rinsing routine",
                            "conversion_logic": "problem > education > product demo > cta",
                        },
                        "storyboard_script": {
                            "shots": [
                                {
                                    "shot_id": "shot_01",
                                    "time_range": "0-3s",
                                    "start_time": 0.0,
                                    "end_time": 3.0,
                                    "duration": 3.0,
                                    "narrative_function": "problem",
                                    "commercial_function": "pain_point",
                                    "visual_description": "Creator speaks to camera holding the product.",
                                    "action": "Creator introduces a dental routine mistake.",
                                    "shot_type": "medium",
                                    "camera_movement": "static",
                                    "expression": "concerned",
                                    "product_visible": True,
                                    "voiceover": "Most people do this wrong.",
                                    "subtitle": "",
                                    "confidence": 0.9,
                                }
                            ]
                        },
                        "template_candidate": {
                            "template_id": "dental_problem_demo",
                            "title": "Problem education product demo",
                            "category": "oral_care",
                            "hook_pattern": "problem",
                            "structure": ["problem", "education", "demo", "cta"],
                            "tone": "educational",
                            "recommended_duration": 25,
                        },
                    },
                }

            with patch.object(runner, "analyze_video_with_gemini", fake_analyze_video_with_gemini):
                runner.run_batch(args)
            result = json.loads((output_dir / "analysis_task_001" / "analysis_result.json").read_text(encoding="utf-8"))

            self.assertEqual(result["creative_summary"]["source"], "gemini_video")
            self.assertEqual(result["analysis_meta"]["result_status"], "completed")
            self.assertTrue(result["analysis_meta"]["reference_quality"]["is_reference_quality"])
            self.assertEqual(result["creative_summary"]["product"], "mouthwash")
            self.assertEqual(result["viral_structure"]["structure_type"], "gemini_storyboard_structure")
            self.assertEqual(result["template_candidate"]["source"], "gemini_video")
            self.assertEqual(result["template_candidate"]["template_id"], "dental_problem_demo")

    def test_reference_quality_uses_creative_summary_product_when_profile_unknown(self):
        item = make_item("analysis_task_001", Path("video.mp4"))
        final_status = runner.determine_final_status(
            item=item,
            media_info={"status": "success"},
            frame_sampling={"status": "success"},
            shot_segmentation={"shot_count": 1},
            audio_extraction={"status": "success"},
            subtitle_ocr={"status": "skipped", "reason": "ocr_disabled_by_design", "combined_text": ""},
            voice_asr={"status": "skipped", "combined_text": ""},
            gemini_analysis={
                "status": "success",
                "result": {
                    "product_profile": {"product_name": "unknown"},
                    "creative_summary": {"product": "Curling iron and hair rollers"},
                    "storyboard_script": {"shots": [{"shot_id": "shot_01"}]},
                },
            },
            storyboard_script={"shots": [{"visual_description": "该镜头为0-3秒片段", "action_description": "MVP规则分析"}]},
        )

        self.assertEqual(final_status["status"], "completed")
        self.assertTrue(final_status["reference_quality"]["is_reference_quality"])


if __name__ == "__main__":
    unittest.main()
