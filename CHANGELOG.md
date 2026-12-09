# Changelog

## 2026-12-09 — Algorithms/modules/engines foundation

- Added `engines/` placement: pure algorithms, module contracts, engine registry, ordered fallback/execution.
- Detection module: YOLOv10n ONNX primary + OpenCV contour fallback (generic boxes, no semantic classes). Forced fallback verified with the model temporarily unavailable: primary fails, contour succeeds, `fallback_used` and attempts recorded.
- Reasoning module: deterministic planning algorithm (model-backed reasoning is an extension point, not claimed).
- Added `main.py engines detect|plan` CLI and `tests/test_engines.py` (8 tests: ordered fallback, all-fail actionable, non-local skip, fake rejection, invalid params, real reasoning with/without detections, real detection output).
- 24 tests pass. The real detection test skips when `test.jpg` is absent.
- Added `docs/engines-modules.md`; updated README/plan/checkpoint.
- Limits: contour fallback is generic and may be empty/noisy; reasoning is deterministic; detector SHA256 still missing; broad studio remains a prototype.

## 2026-12-09 — Evaluation harness and manifest module steps

- Added `engines/evaluation.py`: semantic/availability cases, primary requirement gate, engine/fallback/attempt/latency records, report writer.
- Real evaluation: 3/3 normal; with the model temporarily unavailable 2/3 — semantic detection fails on contour fallback, availability passes, reasoning passes. The fallback is not accepted as a semantic equivalent.
- Manifest module steps: `build_module_manifest`, `validate_manifest(..., engine_registry=...)`, `execute_manifest(..., engine_registry=...)`, and `main.py detect-engine-manifest`. Module step records include engine/fallback/attempts.
- Real manifest: primary YOLO; forced fallback contour with `fallback_used: true`; model restored.
- Added `tests/test_manifest_engines.py` (6) and `tests/test_evaluation.py` (2); 32 tests pass.
- Limits: default evaluation suite uses `test.jpg`; custom cases/CI and evaluation-report wiring next; reasoning deterministic; contour fallback generic; detector SHA256 still missing; broad studio prototype.
