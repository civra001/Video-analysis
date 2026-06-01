# OCR Runtime

This module is copied from `D:\Automation\group_control_system` so the video
analysis project can own its OCR integration code locally.

Copied files:

- `ai.py`: OCR providers, PaddleOCR runtime setup, OCR candidate parsing, and
  `TextCandidate`.
- `adb.py`: provides `UINode`, which `ai.py` imports for UI/OCR compatibility.
- `paddle_ocr_worker.py`: subprocess entrypoint for external PaddleOCR runtime.

Current use in this project:

1. `video_analyzer.run_subtitle_ocr()` runs OCR on extracted video frames.
2. `TextCandidate` objects are converted into `subtitle_ocr.segments`.
3. OCR remains optional. If PaddleOCR dependencies or models are unavailable, the
   analysis task should remain completed or partial instead of failing.

Do not use the ADB tapping workflow in this project. It is copied only because
the OCR code imports shared UI types.
