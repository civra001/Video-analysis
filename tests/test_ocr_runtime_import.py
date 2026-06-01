import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class OcrRuntimeImportTests(unittest.TestCase):
    def test_copied_ocr_runtime_imports_locally(self):
        from ocr_runtime.ai import (  # noqa: PLC0415
            PADDLE_OCR_WORKER,
            PROJECT_ROOT,
            TextCandidate,
            paddle_ocr_runtime_available,
        )

        candidate = TextCandidate(
            text="hello",
            x=10,
            y=20,
            left=1,
            top=2,
            right=30,
            bottom=40,
            confidence=0.9,
            source="ocr",
        )

        self.assertEqual(candidate.text, "hello")
        self.assertEqual(PROJECT_ROOT, ROOT)
        self.assertTrue(PADDLE_OCR_WORKER.exists())
        self.assertIsInstance(paddle_ocr_runtime_available(), bool)


if __name__ == "__main__":
    unittest.main()
