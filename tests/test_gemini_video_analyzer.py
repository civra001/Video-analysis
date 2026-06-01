import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gemini_video_analyzer as analyzer  # noqa: E402


def make_frames(root: Path, count: int):
    frames = []
    for index in range(count):
        path = root / f"frame_{index + 1:06d}_{index / 10:.2f}s.jpg"
        path.write_bytes(b"fake-jpeg")
        frames.append(
            {
                "frame_id": f"frame_{index + 1:06d}",
                "timestamp": index / 10,
                "path": str(path),
            }
        )
    return frames


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def __init__(self, text):
        self.text = text

    def generate_content(self, **kwargs):
        return FakeResponse(self.text)


class FakeClient:
    def __init__(self, text):
        self.models = FakeModels(text)


class FakeGenAI:
    def __init__(self, text):
        self.text = text

    def Client(self, **kwargs):
        return FakeClient(self.text)


class GeminiVideoAnalyzerTests(unittest.TestCase):
    def test_default_model_is_gemini_31_pro_preview(self):
        self.assertEqual(analyzer.DEFAULT_GEMINI_MODEL, "gemini-3.1-pro-preview")

    def test_max_frames_limit_uses_uniform_sampling(self):
        frames = [{"frame_id": str(i), "timestamp": i, "path": f"{i}.jpg"} for i in range(10)]

        selected = analyzer.select_frames_for_gemini(frames, max_frames=3)

        self.assertEqual([frame["timestamp"] for frame in selected], [0, 4, 9])

    def test_missing_gemini_api_key_is_skipped(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(os.environ, {}, clear=True):
                result = analyzer.analyze_frames_with_gemini([], temp_dir)

        self.assertEqual(result["status"], "skipped")
        self.assertEqual(result["reason"], "missing_gemini_api_key")

    def test_google_genai_not_installed_is_skipped(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
                with patch.object(analyzer, "genai", None):
                    result = analyzer.analyze_frames_with_gemini([], temp_dir)

        self.assertEqual(result["status"], "skipped")
        self.assertEqual(result["reason"], "google_genai_not_installed")

    def test_non_json_response_is_failed_without_raising(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            frames = make_frames(root, 1)
            with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
                with patch.object(analyzer, "genai", FakeGenAI("not-json")):
                    result = analyzer.analyze_frames_with_gemini(frames, root)

            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["reason"], "non_json_response")
            self.assertTrue(Path(result["raw_response_path"]).exists())

    def test_successful_response_returns_parsed_result(self):
        payload = {
            "status": "success",
            "shot_segmentation": {"shots": []},
            "warnings": [],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            frames = make_frames(root, 2)
            with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
                with patch.object(analyzer, "genai", FakeGenAI(json.dumps(payload))):
                    result = analyzer.analyze_frames_with_gemini(frames, root, max_frames=1)

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["frames_sent"], 1)
        self.assertEqual(result["result"]["shot_segmentation"], {"shots": []})


if __name__ == "__main__":
    unittest.main()
